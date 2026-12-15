"""Calibrated reef positions, timing, raw stream isolation and failure modes."""

from dataclasses import replace
import io
import json
from pathlib import Path
import socket
import threading
import unittest

from occnet.bev.profile import Profile
from occnet.bev.reef_position import Positions, validate_positions
from occnet.bev.server import latest
from occnet.farms.stream import Receiver
from occnet.route.navigation import Timeline

HAL = "main.halyardPosition"
LINE = "main.reefLineLength"


def packet(t, value, name=HAL, **fields):
    return dict(
        dict(timestamp=t, type="trim", name=name, value=value, unit="mm", src="mast"),
        **fields,
    )


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(
            Path(__file__).resolve().parents[1] / "configs/vessel.yaml"
        )
        self.cfg = self.profile.settings("bow")
        self.config = {HAL: dict(marks=[0, 500, 1000], tolerance=25)}

    def timeline(self, rows):
        base = dict(
            timestamp=0,
            lat=0,
            lon=0,
            heading_deg=0,
            ref="True",
            pitch_deg=0,
            roll_deg=0,
        )
        return Timeline(None, self.cfg, rows=[base, *rows])

    def run_series(self, values):
        detector = Positions(self.config)
        timeline = self.timeline([packet(i, x) for i, x in enumerate(values)])
        return [detector.update(timeline, i) for i in range(len(values))]

    def test_stability_noise_and_reacquire(self):
        values = [0] * 5 + [30, -29, 0, 501] + [2] * 6
        events = self.run_series(values)
        self.assertEqual(events[0]["status"], "confirming")
        self.assertEqual(events[5]["stage"], 0)
        self.assertIsNone(events[8]["stage"])
        self.assertEqual(events[-1]["stage"], 0)
        self.assertFalse(any(e.get("event", {}).get("eligible") for e in events))
        held = self.timeline([packet(0, 0), packet(2, 0), packet(4, 0)])
        detector = Positions(self.config)
        for i in range(61):
            self.assertIsNone(detector.update(held, i / 10)["stage"])

    def test_direction_jumps_and_skips(self):
        for seq in (
            [0] * 5 + [500] * 6,
            [500] * 5 + [240, 90] + [0] * 6,
            [0] * 5 + [150, 490, 740] + [1000] * 6,
        ):
            events = [e["event"] for e in self.run_series(seq) if "event" in e]
            self.assertEqual(len(events), 1)
            self.assertFalse(events[0]["eligible"])
        self.config = {LINE: dict(marks=[10, 100], tolerance=5)}
        records = [
            packet(i, v, LINE) for i, v in enumerate([10] * 6 + [35, 64] + [100] * 6)
        ]
        detector = Positions(self.config)
        timeline = self.timeline(records)
        self.assertTrue(
            any(
                detector.update(timeline, i).get("event", {}).get("eligible")
                for i in range(len(records))
            )
        )

    def test_zero_unit_source_and_age(self):
        for fields in [
            dict(zero_valid=False),
            dict(valid=False),
            dict(value=float("nan")),
            dict(value=None),
            dict(unit="kg"),
            dict(src="other"),
            dict(zero_id="new"),
        ]:
            final = packet(5, 0)
            final.update(fields)
            timeline = self.timeline([packet(i, 0) for i in range(5)] + [final])
            detector = Positions(self.config)
            results = [detector.update(timeline, t) for t in range(6)]
            self.assertEqual(results[4]["stage"], 0)
            self.assertIsNone(results[5]["stage"])
        detector = Positions(self.config)
        missing = self.timeline([packet(i, 0) for i in range(5)])
        self.assertEqual(
            [detector.update(missing, t) for t in range(8)][-1]["status"], "missing"
        )
        pct = {HAL: dict(marks=[98, 70], unit="pct", tolerance=2, zero_id="v1")}
        self.assertEqual(
            Positions(pct).update(self.timeline([packet(0, 98, unit="pct")]), 0)[
                "status"
            ],
            "invalid",
        )
        self.assertEqual(
            Positions(pct).update(
                self.timeline([packet(0, 98, unit="pct", zero_id="v1")]), 0
            )["candidate"],
            0,
        )

    def test_calibration_and_conflicting_channels(self):
        for spec in [
            {HAL: dict(marks=[1, 10, 6], tolerance=1)},
            {HAL: dict(marks=[0, 1], tolerance=2)},
            {"main.halyard": dict(marks=[0, 120], tolerance=10)},
            {HAL: dict(marks=[0, 1], tolerance=0)},
        ]:
            with self.assertRaises(ValueError):
                replace(self.profile.vessel, reef_sensors=spec)
        multi = {
            "main.reef1Length": dict(marks=[0, 500, 0], tolerance=30),
            "main.reef2Length": dict(marks=[0, 0, 500], tolerance=30),
        }
        validate_positions(multi)
        detector = Positions(multi)
        timeline = self.timeline(
            [packet(i, 500, key) for i in range(10) for key in multi]
        )
        self.assertIsNone(
            [detector.update(timeline, t) for t in range(10)][-1]["stage"]
        )

    def test_two_tcp_readers_never_merge_trim_sources(self):
        receiver = Receiver(self.cfg)
        receiver.separate_trim = True
        log = io.StringIO()
        navigation = [
            dict(type="heading", heading_deg=0, ref="True"),
            dict(type="position", lat=0, lon=0),
            dict(type="attitude", roll_deg=0, pitch_deg=0),
        ]
        sockets = []
        for is_trim, rows in [
            (False, navigation + [packet(1, 400)]),
            (
                True,
                [
                    packet(1, 10),
                    packet(1, 100, LINE),
                    dict(type="position", lat=12, lon=11),
                ],
            ),
        ]:
            a, b = socket.socketpair()
            sockets.append((a, b))
            reader = threading.Thread(target=receiver.receive, args=(a, log, is_trim))
            reader.start()
            b.sendall("".join(json.dumps(r) + "\n" for r in rows).encode())
            b.shutdown(socket.SHUT_WR)
            reader.join(1)
            a.close()
            b.close()
        saved = [json.loads(s) for s in log.getvalue().splitlines()]
        self.assertEqual(len(saved), 5)
        self.assertEqual([r["value"] for r in saved if r["type"] == "trim"], [10, 100])
        self.assertEqual(latest(receiver, 0)["trim/" + LINE]["value"], 100)
        self.assertEqual(receiver.trim_failure, "trim_disconnected")
