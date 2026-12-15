"""Motion checks with independent lens rotations, sensor times and known heights."""

from dataclasses import asdict
import math
from pathlib import Path
import unittest

import cv2
import numpy as np

from occnet.bev.engine import Engine, Exposure
from occnet.bev.motion import heave, horizon
from occnet.bev.profile import Profile
from occnet.farms.detect import Contact
from occnet.farms.stream import Receiver
from occnet.geometry import FISHEYE
from occnet.route.navigation import Timeline, Unavailable
from occnet.route.projection import rotation, View


def row(t, **fields):
    return dict(
        dict(
            timestamp=t,
            lat=35,
            lon=129,
            roll_deg=0,
            pitch_deg=0,
            heading_deg=0,
            ref="True",
        ),
        **fields,
    )


def mast(name, t, yaw=0, pitch=0, roll=0):
    return dict(
        type="mast",
        camera=name,
        timestamp=t,
        delta_yaw_deg=yaw,
        delta_pitch_deg=pitch,
        delta_roll_deg=roll,
    )


def edge(cam, basis):
    # Independent ray casting at every pixel including lens distortion.
    pixels = np.indices((cam.height, cam.width))[::-1].reshape(2, -1).T.astype(float)
    undistort = (
        cv2.fisheye.undistortPoints if cam.model == FISHEYE else cv2.undistortPoints
    )
    xy = undistort(pixels.reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)
    ground = (xy @ basis[2, :2] + basis[2, 2]).reshape(cam.height, cam.width) > 0
    return np.uint8(np.where(ground[:, :, None], [116, 91, 60], [236, 221, 200]))


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(
            Path(__file__).resolve().parents[1] / "configs/vessel.yaml"
        )
        self.vessel = self.profile.vessel
        self.cfg = self.profile.settings("bow")
        self.blank = np.zeros((360, 640, 3), np.uint8)

    def timeline(self, rows):
        return Timeline(None, self.cfg, rows=rows)

    def test_direct_height_time_and_bad_packets(self):
        timeline = self.timeline([row(3, heave_m=0.1), row(3.2, heave_m=0.5)])
        frame = Exposure("bow", 3.1, self.blank, [])
        s = Engine(self.profile).process([frame], timeline, 3.2)
        self.assertAlmostEqual(s["heave"]["up_m"], 0.5)
        self.assertAlmostEqual(s["cameras"]["bow"]["height_m"], 4.3)
        for value in ("invalid", None, 2.9, 10, float("nan")):
            bad = self.timeline([row(3, heave_m=0.1), row(3.2, heave_m=value)])
            self.assertIsNone(heave(bad, 3.1, self.vessel)["up_m"])
        self.assertIsNone(heave(timeline, 3.3, self.vessel)["up_m"])

    def test_antenna_lever_arm_and_automatic_baseline(self):
        rows = []
        for i in range(111):
            t = i / 10
            roll = math.radians(30 * math.sin(t))
            # A starboard antenna descends as the starboard side drops.
            height = 2 * math.cos(roll) - 0.4 * math.sin(roll)
            rows.append(
                row(
                    t,
                    roll_deg=math.degrees(roll),
                    alt_m=123 + height + 0.4 * math.sin(math.pi * t),
                    fix="RTK fixed",
                    hdop=0.8,
                )
            )
        timeline = self.timeline(rows)
        self.assertEqual(heave(timeline, 2, self.vessel)["reason"], "warming")
        self.assertAlmostEqual(
            heave(timeline, 10.5, self.vessel)["up_m"], 0.4, delta=0.03
        )
        for r in rows:
            r["fix"] = "GNSS fix"
        self.assertIsNone(heave(self.timeline(rows), 10.5, self.vessel)["up_m"])
        self.vessel.heave_mode = "gnss"
        self.assertAlmostEqual(
            heave(self.timeline(rows), 10.5, self.vessel)["up_m"], 0.4, delta=0.03
        )
        rows[105]["hdop"] = 4
        self.assertIsNone(heave(self.timeline(rows), 10.5, self.vessel)["up_m"])
        rows[105].update(alt_m=142, hdop=0.8)
        self.assertEqual(
            heave(self.timeline(rows), 10.5, self.vessel)["reason"], "jump"
        )

    def test_rolled_horizon_both_lenses(self):
        pose = self.timeline([row(0, roll_deg=22, pitch_deg=3, heading_deg=78)]).pose(0)
        for fisheye in (False, True):
            cam = self.cfg.camera(640, 360)
            if fisheye:
                cam.model = FISHEYE
                cam.dist = np.zeros(4)
            view = View(pose, cam, self.cfg)
            delta = rotation(0, 1.3, -1.9)
            actual = (view.basis[:, [2, 0, 1]] @ delta)[:, [1, 2, 0]]
            image = edge(cam, actual)
            image[:, 280:320] = 36
            estimated, inliers = horizon(view, image)
            self.assertGreater(inliers, 46)
            np.testing.assert_allclose(estimated, delta, atol=0.002)
            with self.assertRaises(Unavailable):
                horizon(view, self.blank)

    def test_visual_confirmation_drop_and_reacquisition(self):
        timeline = self.timeline([row(t) for t in np.arange(0, 1.1, 0.1)])
        eng = Engine(self.profile)
        cam = self.cfg.camera(640, 360)
        truth = View(timeline.pose(0), cam, self.cfg)
        truth.basis = (truth.basis[:, [2, 0, 1]] @ rotation(0, 2, 0))[:, [1, 2, 0]]
        image = edge(cam, truth.basis)
        u, v = truth.project(np.array([[32, 4, 0]]))[0]

        def observe(t, img):
            return eng.process(
                [Exposure("bow", t, img, [Contact(u, v, 0.9, 0.9)])], timeline, t
            )

        first = observe(0, image)
        second = observe(0.2, image)
        self.assertNotEqual(first["cells"], second["cells"])
        # The reference point is 32 m from the antenna, which is 3 m aft.
        self.assertEqual(second["cells"][0]["forward_m"], 29)
        self.assertEqual(second["cameras"]["bow"]["flex"]["source"], "horizon")
        lost = observe(0.4, self.blank)
        self.assertEqual(
            lost["cameras"]["bow"]["flex"]["delta_ypr_deg"], [0.0, 0.0, 0.0]
        )
        self.assertEqual(
            observe(0.6, image)["cameras"]["bow"]["flex"]["reason"], "confirming"
        )

    def test_live_named_cameras_pivot_and_no_persistence(self):
        camera = self.profile.cameras["bow"]
        camera.pitch_deg = 0
        camera.pivot_frd_m = [2, 0, 0]
        before = asdict(self.profile)
        receiver = Receiver(self.profile.settings("bow"))
        for t in (3.0, 3.2):
            for r in [
                dict(type="position", lat=35, lon=129),
                dict(type="attitude", pitch_deg=0, roll_deg=0),
                dict(type="heading", heading_deg=0, ref="True"),
                dict(type="heave", heave_m=0.25),
                mast("bow", t, roll=5),
                mast("starboard", t, yaw=-2),
            ]:
                receiver.append(dict(r, timestamp=t))
        frames = [Exposure(n, 3.1, self.blank, []) for n in self.profile.cameras]
        st = Engine(self.profile).process(frames, receiver, 3.1)
        bow = st["cameras"]["bow"]
        self.assertAlmostEqual(bow["height_m"], 0.25 + 4 * math.cos(math.radians(5)))
        self.assertAlmostEqual(bow["right_m"], 4 * math.sin(math.radians(5)), places=4)
        # The two degree twist is about the tilted mount's local down axis.
        heading = 85 - math.degrees(
            math.atan(math.tan(math.radians(2)) / math.cos(math.radians(10)))
        )
        self.assertAlmostEqual(st["cameras"]["starboard"]["heading_deg"], heading)
        self.assertEqual(asdict(self.profile), before)

    def test_modes_and_dropout(self):
        with self.assertRaises(ValueError):
            Profile.parse(
                dict(
                    asdict(self.profile),
                    vessel=dict(asdict(self.vessel), heave_mode="bogus"),
                )
            )
        self.vessel.heave_mode = "off"
        self.profile.cameras["bow"].flex_mode = "off"
        rows = [
            row(0, heave_m=0.1),
            mast("bow", 0, 2),
            row(0.2, heave_m=0.2),
            mast("bow", 0.2, 2),
        ]
        frame = Exposure("bow", 0.1, self.blank, [])
        s = Engine(self.profile).process([frame], self.timeline(rows), 0.1)
        self.assertEqual(s["heave"]["source"], "off")
        self.assertEqual(s["cameras"]["bow"]["flex"]["source"], "off")
        self.assertAlmostEqual(s["cameras"]["bow"]["height_m"], 4)
