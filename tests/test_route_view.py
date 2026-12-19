"""Navigation visibility, mounting and automatic camera selection."""

from pathlib import Path
import unittest

import numpy as np
from occnet.bev.profile import Profile
from occnet.bev.engine import Engine, Exposure
from occnet.bev.route_view import CameraChoice
from occnet.farms.detect import Contact
from occnet.route.navigation import Local, Timeline, ecef


class RouteViewTest(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(
            Path(__file__).resolve().parents[1] / "configs/vessel.yaml"
        )
        self.origin = Local(35, 129)
        self.image = np.zeros((360, 640, 3), np.uint8)
        self.timeline = Timeline(
            None,
            self.profile.settings("bow"),
            rows=[
                dict(
                    timestamp=t,
                    lat=35,
                    lon=129,
                    heading_deg=0,
                    ref="True",
                    pitch_deg=0,
                    roll_deg=0,
                )
                for t in (0, 0.1, 0.2, 0.3, 0.4, 0.5)
            ],
        )

    def engine(self, points):
        return Engine(
            self.profile, route=ecef([self.origin.latlon(np.array(p)) for p in points])
        )

    def state(self, engine, t=0):
        return engine.process(
            [Exposure(n, t, self.image, []) for n in self.profile.cameras],
            self.timeline,
            t,
        )

    def test_forward_turn_side_and_past(self):
        test = self.state(self.engine([(-50, 0), (90, 0)]))
        self.assertEqual(test["route_camera"], dict(raw="bow", level="bow"))
        self.assertFalse(test["cameras"]["starboard"]["plan"]["raw"])
        turn = self.state(self.engine([(-50, 0), (0, 0), (0, 90)]))
        self.assertEqual(turn["route_camera"], dict(raw="starboard", level="starboard"))
        self.assertEqual(
            self.state(self.engine([(-50, 0), (-20, 0)]))["route_camera"],
            dict(raw=None, level=None),
        )
        self.assertEqual(
            self.state(Engine(self.profile))["cameras"]["bow"]["plan"]["status"],
            "no_plan",
        )
        self.assertNotIn("route_camera", self.state(self.engine([(0, 0), (40, 0)]), 5))

    def test_mount_not_name_and_timing(self):
        self.profile.cameras["bow"].yaw_deg = 90
        self.profile.cameras["starboard"].yaw_deg = 0
        engine = self.engine([(0, 0), (100, 0)])
        self.assertEqual(self.state(engine)["route_camera"]["level"], "starboard")
        self.assertIsNone(self.state(engine)["route_camera"]["level"])

    def test_hysteresis_but_no_stale_view(self):
        choice = CameraChoice()
        self.assertEqual(choice.select(dict(a=0.4, b=0.2)), "a")
        for _ in range(5):
            self.assertEqual(choice.select(dict(a=0.4, b=0.45)), "a")
        for _ in range(2):
            self.assertEqual(choice.select(dict(a=0.4, b=0.6)), "a")
        self.assertEqual(choice.select(dict(a=0.4, b=0.6)), "b")
        self.assertEqual(choice.select(dict(a=0.1, b=0)), "a")
        self.assertIsNone(choice.select({}))

    def test_real_detector_path_masks_contacts_and_plan(self):
        class TestScene:
            def predict(self, image):
                m = np.zeros((360, 640, 4), np.uint8)
                m[140:, :, 3] = 255
                return m

        class TestDetector:
            def predict(self, image):
                return [Contact(320.0, 270.0, 1.0, 1.0)]

        engine = self.engine([(0, 0), (100, 0)])
        engine.scene, engine.detector = TestScene(), TestDetector()
        for t in (0, 0.1, 0.2):
            state = engine.process([Exposure("bow", t, self.image)], self.timeline, t)
            self.assertIsNone(state["route_camera"]["raw"])
        self.assertEqual(state["cameras"]["bow"]["ignored_buoy_hits"], 1)
        self.assertFalse(state["cells"])
