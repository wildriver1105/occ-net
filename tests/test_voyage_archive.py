from contextlib import ExitStack
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from occnet.route.archive import Archive
from occnet.route.collector import capture


class VoyageTests(unittest.TestCase):
    def test_unfiltered_telemetry_and_credentials(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            client, peer = [stack.enter_context(s) for s in socket.socketpair()]
            hello = {
                "type": "hello",
                "proto": 1,
                "id": "secret",
                "name": "seatalk",
                "raw": False,
            }
            data = [
                hello,
                {"type": "raw", "on": True},
                {"type": "auth", "token": "secret"},
                {"type": "heading", "src": 201, "heading_deg": 283.5},
                {"type": "heading", "src": 204, "heading_deg": 290.5},
                {"type": "product", "src": 204, "serial": "secret", "model": "EV"},
                {"type": "n2k_raw", "pgn": 130900, "hex": "abba"},
                {"type": "ais_raw", "src": 1, "hex": "cc"},
            ]
            peer.sendall(b"".join(json.dumps(row).encode() + b"\n" for row in data))
            peer.shutdown(socket.SHUT_WR)
            with self.assertRaises(ConnectionError):
                capture(client, Path(temp), "secret")
            self.assertEqual(peer.recv(30), b"RAW ON\n")
            log = next(Path(temp).glob("*/seatalk-*.jsonl")).read_text()
            self.assertNotIn("secret", log)
            rows = list(map(json.loads, log.splitlines()))
            self.assertEqual([r["sequence"] for r in rows], list(range(6)))
            self.assertEqual(
                [r["src"] for r in rows if r["type"] == "heading"], [201, 204]
            )
            self.assertEqual(rows[-2]["hex"], "abba")

    def test_roll_and_telemetry_age(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with (
                Archive(folder, {}) as archive,
                patch("time.monotonic", side_effect=[10, 11, 311]),
            ):
                archive.record({"type": "wind", "src": 105}, 1000)
                archive.record({"type": "heading", "heading_deg": float("nan")}, 1001)
                archive.record(
                    {"type": "canhealth", "rxFrames": 456, "netDrops": 1}, 1301
                )
                self.assertEqual(archive.written, 2)
                self.assertEqual(archive.rejected, 1)
                self.assertEqual(archive.health["rxFrames"], 456)
                self.assertEqual(archive.last_data, 1000)
            self.assertEqual(len(list(folder.glob("seatalk-*.jsonl"))), 2)
