from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.destination import WaterTrack
from occnet.bev.maneuver import MotionInput
from occnet.bev.occupancy import Field, StereoReplay, columns, stereo_depth
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View


class OccupancyTest(unittest.TestCase):
    def setUp(self):
        cfg = Settings(height_m=1, hfov_deg=100)
        self.view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        self.mask = np.zeros((360, 640), bool)
        self.maps = np.zeros((360, 640, 4), np.uint8)
        self.maps[:, :, 0] = 255

    def test_calibrated_depth_unknown_and_self_occlusion(self):
        left = np.random.default_rng(43).integers(0, 256, (180, 320), dtype=np.uint8)
        right = np.roll(left, -10, axis=1)
        d = stereo_depth(left, right, 200, 0.25)
        self.assertAlmostEqual(float(np.median(d[80:140, 90:210])), 5.0, places=1)
        self.assertTrue(len(columns(self.view, d, self.maps, self.mask)[0]))
        self.assertFalse(len(columns(self.view, d, self.maps, ~self.mask)[0]))
        blank = np.zeros_like(left)
        unknown = stereo_depth(blank, blank, 200, 0.25)
        self.assertFalse(unknown.any())
        hazards, info = Field().estimate(
            0, self.view, 0, *columns(self.view, unknown, self.maps, self.mask)
        )
        self.assertIsNone(hazards)
        self.assertEqual(info["status"], "unknown")

    def test_pair_loss_and_reversed_baseline(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            m = np.eye(4)
            m[0, 3] = -0.24
            np.savetxt(p / "T_cam_left_cam_right.txt", m)
            with self.assertRaises(ValueError):
                StereoReplay(p)
            m[0, 3] = 0.24
            np.savetxt(p / "T_cam_left_cam_right.txt", m)
            replay = StereoReplay(p)
            replay.field.last = (0, [])
            reading = SimpleNamespace(utc_us=123, view=self.view)
            _, info = replay.update(reading, None, self.maps, self.mask)
            self.assertEqual(info["status"], "missing_pair")
            self.assertIsNone(replay.field.last)

    def test_raised_face_from_registered_depth(self):
        depth = np.zeros((360, 640), np.float32)
        depth[193:207, 310:330] = 10
        self.maps[193:207, 310:330, 0] = 0
        f = Field()
        data = columns(self.view, depth, self.maps, self.mask)
        f.estimate(0, self.view, 0, *data)
        hazards, info = f.estimate(0.1, self.view, 0, *data)
        self.assertIsNotNone(hazards)
        self.assertAlmostEqual(info["nearest_solid"]["distance_m"], 10, delta=0.22)
        self.assertGreater(info["nearest_solid"]["height_m"], 0.25)

    def test_common_datum_shift_is_not_a_crest(self):
        f = Field()
        ne = np.indices((8, 8)).reshape(2, -1).T * 0.3
        for t in [0, 0.1]:
            hazards, info = f.estimate(
                t,
                self.view,
                0,
                ne,
                *[np.full(64, x) for x in (0.19, 0.22, 0.24, 0.99, 32)],
            )
            self.assertIsNone(hazards)
            self.assertTrue(info["relative"])
            self.assertEqual(info["water_cells"], 64)

    def predict(self, field, t, kind, dist=11.0, offset=0):
        ne = np.array([[dist, offset], [dist + 0.3, offset], [dist, offset + 0.3]])
        lo, mid, hi, w = {
            "solid": (0.03, 0.32, 0.62, 0.04),
            "crest": (0.4, 0.45, 0.5, 0.98),
            "ripple": (0.0, 0.05, 0.1, 0.97),
        }[kind]
        return field.estimate(
            t, self.view, 0, ne, *[np.full(3, x) for x in (lo, mid, hi, w, 32)]
        )

    def test_require_persistence_and_clear_after_gap(self):
        f = Field()
        for t in [0, 0.8]:
            self.assertIsNone(self.predict(f, t, "solid")[0])
        self.assertIsNone(self.predict(f, 0.9, "solid", offset=3)[0])
        h, i = self.predict(f, 1, "solid", offset=3)
        self.assertIsNotNone(h)
        self.assertAlmostEqual(
            i["nearest_solid"]["distance_m"], np.hypot(11, 3), places=2
        )
        self.assertEqual(i["crest_cells"], 0)
        for t in [1.1, 1.2]:
            self.assertIsNone(self.predict(f, t, "ripple")[0])

    def route(self, polar, hazards):
        goal = ecef(self.view.local.latlon(np.array([24.0, 0.0])))
        motion = MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
        return WaterTrack().update(
            0,
            self.view,
            np.zeros(2),
            goal,
            self.mask,
            1.2,
            2,
            heading=0,
            motion=motion,
            polar=polar,
            hazards=hazards,
        )

    def test_projections_constrain_both_modes_including_bow(self):
        for polar in [None, TEST_POLAR]:
            self.assertIsNotNone(self.route(polar, None))
            f = Field()
            self.predict(f, 0, "solid", 2)
            hazards, _ = self.predict(f, 0.1, "solid", 2)
            self.assertIsNone(self.route(polar, hazards))
            self.predict(f, 0.2, "solid")
            hazards, _ = self.predict(f, 0.3, "solid")
            route = self.route(polar, hazards)
            self.assertIsNotNone(route)
            self.assertGreater(route["offset_m"], 1.5)
            self.assertIsNotNone(hazards.assess(route["ne"], 1.2, 2))

    def test_crest_is_a_cost_and_not_a_wall(self):
        for polar in [None, TEST_POLAR]:
            f = Field()
            self.predict(f, 0, "crest", 2)
            hazards, i = self.predict(f, 0.1, "crest", 2)
            self.assertEqual(i["crest_cells"], 3)
            self.assertEqual(i["solid_cells"], 0)
            route = self.route(polar, hazards)
            self.assertGreater(route["maneuver"]["crest_m"], 0.3)
            self.predict(f, 0.2, "crest", offset=1)
            hazards, _ = self.predict(f, 0.3, "crest", offset=1)
            route = self.route(polar, hazards)
            self.assertIsNotNone(route)
            direct = self.route(polar, None)
            self.assertGreater(hazards.assess(direct["ne"], 1.2, 2), 0)
            self.assertEqual(route["maneuver"]["crest_m"], 0)
