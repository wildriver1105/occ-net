import io
import json
import socket
import struct
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard
from occnet.route.axiom import Navigation
from occnet.route.cli import save_messages
from occnet.route.gateway import inspect_log, messages
from occnet.route.resonance import destination

HELLO = {
    "type": "hello",
    "name": "seatalk",
    "proto": 1,
    "fw": "2026.11.05",
    "raw": False,
    "via": "sta",
}


def lines(*rows):
    return io.BytesIO(b"".join(json.dumps(row).encode() + b"\n" for row in rows))


def frames(payload, src=9, pgn=129284, t=10):
    buf = bytes([len(payload)]) + payload
    for i in range(0, len(buf), 7):
        frame = bytes([0x40 + i // 7]) + buf[i : i + 7].ljust(7, b"\xff")
        yield {
            "type": "n2k_raw",
            "src": src,
            "dst": 255,
            "pgn": pgn,
            "timestamp": t,
            "hex": frame.hex(),
        }


def leg(wid=7):
    return struct.pack(
        "<BIBIHHHIIiih",
        1,
        1234,
        1,
        0,
        0,
        0,
        15708,
        6,
        wid,
        350010000,
        1290000000 + wid,
        30,
    )


def xte(stop=False):
    return {
        "type": "n2k_raw",
        "src": 9,
        "pgn": 129283,
        "timestamp": 10,
        "hex": "014030A9FFFFFFFF" if stop else "010030A9FFFFFFFF",
    }


class AxiomTest(unittest.TestCase):
    def test_sources_switch_stop_expire(self):
        nav = Navigation(9)
        nav.ingest(xte())
        for a, b in zip(frames(leg()), frames(leg(8), src=8)):
            nav.ingest(a)
            nav.ingest(b)
        state, goal = nav.snapshot(11)
        self.assertEqual(goal, (35.001, 129.0000007))
        report = state["sources"][1]
        self.assertAlmostEqual(report["xte"]["xte_m"], -222.24)
        self.assertEqual(report["leg"]["distance_m"], 12.34)
        self.assertEqual(report["leg"]["reference"], "magnetic")
        self.assertAlmostEqual(report["leg"]["bearing_deg"], 90, places=2)
        for row in frames(leg(10)):
            nav.ingest(row)
        self.assertEqual(nav.snapshot(12)[1], (35.001, 129.000001))
        nav.ingest(xte(True))
        for row in frames(leg()):
            nav.ingest(row)
        self.assertIsNone(nav.snapshot(12)[1])
        nav.ingest(xte())
        for row in frames(leg()):
            nav.ingest(row)
        self.assertIsNotNone(nav.snapshot(12)[1])
        self.assertIsNone(nav.snapshot(16)[1])

    def test_invalid_fix_clears_previous_leg(self):
        nav = Navigation(9)
        for row in frames(leg()):
            nav.ingest(row)
        self.assertIsNotNone(nav.snapshot(11)[1])
        invalid = bytearray(leg())
        struct.pack_into("<i", invalid, 24, 0x7FFFFFFF)
        for row in frames(invalid, t=11):
            nav.ingest(row)
        self.assertIsNone(nav.snapshot(11)[1])
        self.assertEqual(nav.errors, 1)

    def test_route_page_does_not_activate(self):
        nav = Navigation(9)
        page = struct.pack("<HHHHB", 3, 1, 2, 4, 0) + b"\x03\x01A\xff"
        page += (
            b"\x07\x00\x04\x00"
            + "항".encode("utf-16-le")
            + struct.pack("<ii", 350000000, -1290000000)
        )
        for row in frames(page, pgn=129285):
            nav.ingest(row)
        state, goal = nav.snapshot(11)
        self.assertIsNone(goal)
        page = state["sources"][0]["last_route_page"]
        self.assertEqual(page["start"], 3)
        self.assertEqual(
            page["waypoints"], [{"id": 7, "name": "항", "latlon": (35, -129)}]
        )

    def test_corrupt_missing_and_delayed(self):
        for bad in ("zz", "", "ffff"):
            nav = Navigation(9)
            nav.ingest(dict(xte(), hex=bad))
            self.assertTrue(nav.errors)
        for drop in (True, False):
            nav = Navigation(9)
            for i, row in enumerate(frames(leg())):
                if drop and i == 1:
                    continue
                nav.ingest(dict(row, timestamp=10 if i == 0 or drop else 12))
            self.assertIsNone(nav.snapshot(13)[1])
            self.assertTrue(nav.errors)

    def test_resonance(self):
        data = {"active": True, "route": [[128, 35], [129, 36]], "pointIndex": 1}
        self.assertEqual(destination(data)["latlon"], (36, 129))
        self.assertEqual(destination(dict(data, arrivedAt=123))["status"], "inactive")
        with self.assertRaises(ValueError):
            destination(dict(data, pointIndex=-1))
        self.assertEqual(
            destination({"active": True, "destLat": 35, "destLon": 129})["latlon"],
            (35, 129),
        )

    def test_gateway_handshake(self):
        for row in (
            {"type": "busy"},
            dict(HELLO, via="bridge"),
            dict(HELLO, proto=2),
            dict(HELLO, name="other"),
            dict(HELLO, raw=None),
        ):
            sock = Mock()
            with self.assertRaises(ConnectionError):
                list(messages(lines(row), sock))
            sock.sendall.assert_not_called()

    def test_record_and_inspect(self):
        output = io.StringIO()
        sock = Mock()
        save_messages(
            lines(
                dict(HELLO, id="private"),
                {"type": "raw", "on": True},
                {"type": "pgnseen", "pgns": [129284, 129025]},
                {"type": "n2k_raw", "pgn": 130316},
                {"type": "product", "src": 9, "model": "MFD", "serial": "private"},
                xte(),
                *frames(leg()),
            ),
            output,
            sock,
        )
        sock.sendall.assert_called_once_with(b"RAW ON\n")
        self.assertNotIn("private", output.getvalue())
        self.assertNotIn("130316", output.getvalue())
        output.seek(0)
        report = inspect_log(output)
        self.assertTrue(report["raw"])
        self.assertEqual(report["gateway"]["seen_since_boot"], [129284])
        self.assertEqual(report["sources"][9]["messages"], {129283: 1, 129284: 1})

    def test_independent_encoder_capture(self):
        # Generated with Resonance OpenCPN N2KParser and seatalk n2k::rawJson.
        fixture = Path(__file__).parent / "fixtures" / "axiom-synthetic.jsonl"
        with fixture.open() as stream:
            report = inspect_log(stream)
        src = report["sources"][9]
        self.assertEqual(
            (src["switches"], src["stops"], src["last_page_size"]), (1, 1, 2)
        )
        self.assertEqual((report["errors"], report["incomplete"]), (0, 0))
        nav = Navigation(9)
        events = [
            nav.ingest(json.loads(line)) for line in fixture.read_text().splitlines()
        ]
        xte1, page, first, second, stop = [event for event in events if event]
        self.assertEqual(xte1["xte_m"], -12.34)
        self.assertEqual(page["name"], "Test")
        self.assertEqual(
            [p["latlon"] for p in page["waypoints"]],
            [(35.001, 129.002), (35.003, 129.004)],
        )
        self.assertEqual(
            [first["latlon"], second["latlon"]],
            [p["latlon"] for p in page["waypoints"]],
        )
        self.assertEqual(first["distance_m"], 123.45)
        self.assertTrue(stop["terminated"])
        self.assertIsNone(nav.snapshot(4)[1])

    def test_gateway_health_is_not_navigation(self):
        nav = Navigation(9)
        nav.ingest({"type": "pgnseen", "pgns": [129284]})
        self.assertIsNone(nav.snapshot(1)[1])
        for t in (1, 6):
            nav.ingest(
                {
                    "type": "canhealth",
                    "state": "running",
                    "rxFrames": 52,
                    "timestamp": t,
                }
            )
        self.assertFalse(nav.snapshot(6)[0]["gateway"]["health"]["receiving"])
        nav.ingest({"type": "product", "src": 9, "modelVer": "MFD"})
        for row in frames(leg()):
            nav.ingest(row)
        self.assertEqual(nav.snapshot(10)[0]["sources"][0]["product"], "MFD")
        nav.ingest({"type": "canhealth", "state": "bus_off", "timestamp": 11})
        self.assertIsNone(nav.snapshot(11)[1])

    def test_monitor_continues_on_ambiguous_gps(self):
        from occnet.farms.stream import Receiver
        from occnet.route.navigation import Unavailable

        receiver = Receiver(Profile.load(Path("configs/vessel.yaml")).settings("bow"))
        receiver.navigation = Navigation()
        for src in (1, 2):
            receiver.append(
                {
                    "type": "position",
                    "timestamp": src,
                    "src": src,
                    "lat": 35,
                    "lon": 129,
                }
            )
        with self.assertRaisesRegex(Unavailable, "Select one position"):
            receiver.timeline()

    def test_gateway_dashboard(self):
        client, peer = socket.socketpair()
        with (
            TemporaryDirectory() as folder,
            client,
            peer,
            patch("occnet.farms.stream.socket.create_connection", return_value=client),
        ):
            app = Dashboard(Profile.load(Path("configs/vessel.yaml")), Path(folder))
            app.axiom, app.axiom_src = True, 9
            try:
                with patch(
                    "occnet.bev.server.socket.gethostbyname", return_value="127.0.0.1"
                ):
                    app.control(
                        {"mode": "sensor", "host": "seatalk.local", "port": 11050}
                    )
                peer.settimeout(3)
                peer.sendall(lines(HELLO).getvalue())
                self.assertEqual(peer.recv(32), b"RAW ON\n")
                rows = [{"type": "raw", "on": True}, *frames(leg())]
                peer.sendall(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
                for _ in range(55):
                    for row in [
                        {"type": "position", "lat": 35, "lon": 129},
                        {"type": "heading", "heading_deg": 45, "ref": "True"},
                        {"type": "attitude", "pitch_deg": 0, "roll_deg": 0},
                    ]:
                        peer.sendall(json.dumps(row).encode() + b"\n")
                    time.sleep(0.05)
                    state = json.loads(app.snapshot())
                    if state.get("destination"):
                        break
                self.assertEqual(state.get("status"), "ok", state.get("message"))
                self.assertTrue(state["axiom"]["raw"])
                self.assertEqual(state["destination"]["latlon"], [35.001, 129.0000007])
                self.assertEqual(len(state["route"]), 2)
                self.assertIn(
                    "n2k_raw", next(Path(folder).glob("*/gateway.jsonl")).read_text()
                )
            finally:
                app.close()
                app.radar.close()
