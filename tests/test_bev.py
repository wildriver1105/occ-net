"""Geometry, time alignment, loss of inputs, and dashboard controls."""

from dataclasses import asdict
from pathlib import Path
import io
import json
import math
import tempfile
import unittest

import numpy as np

from occnet.bev.engine import Engine, Exposure, vessel_frame
from occnet.bev.demo import simulated
from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard, gateway, latest
from occnet.farms.detect import Contact
from occnet.geometry import CameraModel
from occnet.farms.stream import Receiver
from occnet.route.navigation import Local, Pose, Timeline, Unavailable, ecef
from occnet.route.projection import Settings, View

PROFILE = Path(__file__).resolve().parents[1] / "configs/vessel.yaml"


def row(t, **kw):
    return dict(
        dict(
            timestamp=t,
            lat=0,
            lon=0,
            heading_deg=0,
            ref="True",
            pitch_deg=0,
            roll_deg=0,
        ),
        **kw,
    )


class BevTests(unittest.TestCase):
    def setUp(self):
        self.p = Profile.load(PROFILE)
        self.cfg = self.p.settings("bow")

    def test_arm_and_height_at_30_degrees(self):
        self.p.vessel.gnss_frd_m = [0, 0, -2]
        self.p.cameras["bow"].position_frd_m = [0, 0, -10]
        cfg = self.p.settings("bow")
        pose = Pose(0, 0, 0, 0, 30)
        view = View(pose, cfg.camera(640, 360), cfg)
        np.testing.assert_allclose(view.eye, [0, 4, -math.sqrt(75)], atol=1e-9)
        center = vessel_frame(pose, self.p.vessel)
        np.testing.assert_allclose(Local(0, 0).ne(ecef(center)), [0, -1], atol=1e-6)

    def test_multiple_observations_one_cell_across_moving_poses(self):
        self.p.cameras["starboard"].yaw_deg = 26
        first = row(0, heading_deg=359, roll_deg=-17, pitch_deg=4)
        end = row(0.1, heading_deg=1, roll_deg=-14, pitch_deg=5, lat=1e-5)
        timeline = Timeline(None, self.cfg, rows=[first, end])
        ref = timeline.pose(0.1)
        center = Local(*vessel_frame(ref, self.p.vessel))
        point = ecef(center.latlon(np.array([22.0, 6.0])))
        frames = []
        for name, t in (("bow", 0), ("starboard", 0.1)):
            cfg = Settings.load(PROFILE, name)
            cfg.yaw_deg = self.p.cameras[name].yaw_deg
            view = View(timeline.pose(t), cfg.camera(640, 360), cfg)
            u, v = view.project(np.array([[*view.local.ne(point), 0]]))[0]
            frames.append(
                Exposure(
                    name,
                    t,
                    np.zeros((360, 640, 3), np.uint8),
                    [Contact(u, v, 0.95, 0.91)],
                )
            )
        engine = Engine(self.p)
        state = engine.process(frames, timeline, 0.1)
        self.assertEqual(len(state["cells"]), 1)
        cell = state["cells"][0]
        self.assertEqual(cell["sources"], ["bow", "starboard"])
        self.assertEqual((cell["forward_m"], cell["right_m"]), (22, 6))
        self.assertFalse(engine.process(frames, timeline, 0.1)["cells"])

    def test_demo_and_skew(self):
        frames, timeline = simulated(self.p, 3.0)
        frames[1].time -= 0.21
        state = Engine(self.p).process(frames, timeline, 3.0)
        self.assertEqual(state["cameras"]["starboard"]["status"], "out_of_sync")
        self.assertTrue(state["areas"])
        self.assertNotEqual(
            state["cameras"]["bow"]["raw"], state["cameras"]["bow"]["level"]
        )
        bad = Engine(self.p).process(frames, timeline, 4.0)
        self.assertNotIn("pose", bad)
        self.assertFalse(bad["cells"])

    def test_magnetic_wrap_gap_and_spike(self):
        rows = [
            dict(type="variation", timestamp=0, var_deg=-5),
            row(0, heading_deg=4, ref="Magnetic"),
            row(0.2, heading_deg=6, ref="Magnetic"),
        ]
        pose = Timeline(None, self.cfg, rows=rows).pose(0.1)
        self.assertAlmostEqual(pose.heading % 360, 0, places=6)
        with self.assertRaisesRegex(Unavailable, "missing_variation"):
            Timeline(None, self.cfg, rows=rows[1:]).pose(0.1)
        for second, reason in [
            (row(0.8), "gap_heading"),
            (row(0.1, roll_deg=45), "jump_roll"),
        ]:
            with self.assertRaisesRegex(Unavailable, reason):
                Timeline(None, self.cfg, rows=[row(0), second]).pose(0.05)

    def test_gateway_packets_visible_when_unaligned(self):
        r = Receiver(self.cfg)
        r.append(
            dict(type="attitude", pgn=127257, timestamp=10, pitch_deg=3, roll_deg=8)
        )
        r.append(
            dict(type="heading", pgn=127250, timestamp=10, heading_deg=35, ref="True")
        )
        state = Engine(self.p).process([], r, 10)
        self.assertEqual(state["status"], "waiting_for_sensors")
        self.assertEqual(latest(r, 10)["attitude"]["roll_deg"], 8)
        r.failure = "gateway_disconnected"
        self.assertEqual(
            Engine(self.p).process([], r, 10)["status"], "gateway_disconnected"
        )

    def test_invalid_installations(self):
        for attr, value in [
            ("position_frd_m", [0, 0, 0]),
            ("yaw_deg", 400),
            ("device", 0),
            ("offset_s", float("nan")),
        ]:
            data = asdict(self.p)
            data["cameras"]["starboard"][attr] = value
            with self.assertRaises(ValueError):
                Profile.parse(data)
        with self.assertRaises(ValueError):
            gateway("8.8.8.8", 11050)
        self.assertEqual(gateway("192.168.1.50", 11050)[1], 11050)

    def test_measured_lens_and_aspect(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bow.json"
            CameraModel.guess("bow", 800, 600, 90).save(path)
            bow = self.p.cameras["bow"]
            bow.intrinsics = str(path)
            bow.hfov_deg = None
            corners = self.p.lens_corners()["bow"]
            np.testing.assert_allclose(corners[0], [1, -1, -0.75])
            frames, timeline = simulated(self.p, 1.0)
            state = Engine(self.p).process(frames, timeline, 1.0)
            self.assertEqual(state["cameras"]["bow"]["lens"], "calibrated")
            with self.assertRaisesRegex(ValueError, "aspect ratio"):
                self.p.settings("bow").camera(640, 360)

    def test_sensor_delay_and_async_pose(self):
        rows = []
        for i in range(3):
            t = i * 0.2
            rows.extend(
                [
                    dict(type="position", timestamp=t, lat=35, lon=129),
                    dict(
                        type="heading",
                        timestamp=t + 0.03,
                        heading_deg=350 + 10 * t,
                        ref="True",
                    ),
                    dict(
                        type="attitude",
                        timestamp=t + 0.01,
                        roll_deg=25 + t,
                        pitch_deg=-5 + t,
                    ),
                ]
            )
        pose = Timeline(None, self.cfg, rows=rows).pose(0.12)
        self.assertAlmostEqual(pose.heading, 350.9, places=2)
        self.assertAlmostEqual(pose.roll, 25.11, places=2)
        self.assertAlmostEqual(pose.pitch, -4.89, places=2)

    def test_configuration_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = Dashboard(self.p, root)
            data = asdict(self.p)
            for name in ("a", "b"):
                data["vessel"]["name"] = name
                app.control(dict(mode="stop", profile=data))
            self.assertEqual(Profile.load(root / "vessel.yaml").vessel.name, "b")
            self.assertEqual(Profile.load(next(root.glob("prior-*"))).vessel.name, "a")
            fp = io.BytesIO()
            app.update(Engine(self.p), *simulated(self.p, 4.0), 4.0, fp)
            self.assertNotIn("raw", json.loads(fp.getvalue())["cameras"]["bow"])
            self.assertIn("raw", json.loads(app.snapshot())["cameras"]["bow"])
            app.close()
            self.assertEqual(json.loads(app.snapshot())["status"], "stopped")
