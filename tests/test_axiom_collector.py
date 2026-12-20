import json
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from occnet.route import collector
from occnet.route.gateway import inspect_log

HELLO = {
    "type": "hello",
    "name": "seatalk",
    "proto": 1,
    "fw": "2026.11.05",
    "via": "sta",
    "raw": False,
    "id": "abcdef",
}
ACK = {"type": "raw", "on": True}
FRAME = Path(__file__).parent / "fixtures/axiom-synthetic.jsonl"


def wire(*rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


class TestCollector(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def gateway(self, data, *, close=True):
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(peer.close)
        peer.settimeout(1)
        peer.sendall(data)
        if close:
            peer.shutdown(socket.SHUT_WR)
        return client, peer

    def test_boot_disconnect_changed_ip_and_reconnect(self):
        fixture = [json.loads(line) for line in FRAME.read_text().splitlines()]
        # The first connection drops halfway through 129284. Discard the fragments.
        a, peer1 = self.gateway(wire(HELLO, ACK, *fixture[8:11]))
        b, peer2 = self.gateway(wire(HELLO, ACK, *fixture))
        waits = []

        class Done(Exception):
            pass

        def wait(delay):
            waits.append(delay)
            self.assertEqual(collector.status(self.root)["status"], "waiting")
            if len(waits) == 3:
                raise Done

        with (
            patch(
                "socket.gethostbyname",
                side_effect=[socket.gaierror("off"), "192.168.1.2", "192.168.1.3"],
            ) as lookup,
            patch("socket.create_connection", side_effect=[a, b]) as connect,
            self.assertRaises(Done),
        ):
            collector.run(self.root, "abcdef", wait=wait)
        self.assertEqual(waits, [2, 4, 8])
        self.assertEqual(lookup.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in connect.call_args_list],
            [("192.168.1.2", 11050), ("192.168.1.3", 11050)],
        )
        for peer in (peer1, peer2):
            self.assertEqual(peer.recv(100), b"RAW ON\n")
        files = sorted(self.root.glob("*/gateway.jsonl"))
        self.assertEqual(len(files), 2)
        self.assertNotIn("abcdef", files[1].read_text())
        with files[0].open() as f:
            self.assertEqual(inspect_log(f)["incomplete"], 1)
        with files[1].open() as f:
            summary = inspect_log(f)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["sources"][9]["switches"], 1)
        records = [
            json.loads(line)
            for line in files[1].with_name("navigation.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [r["pgn"] for r in records], [129283, 129285, 129284, 129284, 129283]
        )
        self.assertTrue(records[-1]["terminated"])

    def test_wrong_gateway_never_receives_raw_request(self):
        sock, peer = self.gateway(wire(HELLO))
        with self.assertRaises(ConnectionError):
            collector.capture(sock, self.root, "012345")
        sock.close()
        self.assertEqual(peer.recv(100), b"")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_silent_socket_times_out_and_raw_off_disconnects(self):
        sock, _ = self.gateway(wire(HELLO, ACK), close=False)
        with patch.object(collector, "TIMEOUT", 0.1), self.assertRaises(TimeoutError):
            collector.capture(sock, self.root, "abcdef")
        self.assertEqual(collector.status(self.root)["status"], "recording")
        sock, _ = self.gateway(wire(HELLO, {"type": "raw", "on": False}))
        with self.assertRaisesRegex(ConnectionError, "RAW"):
            collector.capture(sock, self.root, "abcdef")

    def test_backoff_caps_and_stale_status(self):
        waits = []

        def wait(delay):
            waits.append(delay)
            if len(waits) == 7:
                raise KeyboardInterrupt

        with (
            patch.object(collector, "connect", side_effect=ConnectionRefusedError()),
            self.assertRaises(KeyboardInterrupt),
        ):
            collector.run(self.root, "abcdef", wait=wait)
        self.assertEqual(waits, [2, 4, 8, 16, 30, 30, 30])
        with patch.object(time, "time", return_value=time.time() + 120):
            self.assertEqual(collector.status(self.root), {"status": "stale"})

    def test_public_address_and_low_disk_space(self):
        with (
            patch("socket.gethostbyname", return_value="8.8.8.8"),
            self.assertRaises(ConnectionError),
        ):
            collector.connect()
        with patch("shutil.disk_usage") as usage, self.assertRaises(OSError):
            usage.return_value.free = 1024
            collector.check_space(self.root)
