"""Controlled water-plane and temporal object tests with no model downloads."""

import unittest
import cv2
import numpy as np

from occnet.bev.canoe import Calculation, Reading, canoe_occlusion
from occnet.bev.surface import (
    BUOY,
    FLOAT,
    UNKNOWN,
    Candidate,
    SurfaceTracker,
    measure,
    quality,
)
from occnet.route.navigation import Pose
from occnet.route.projection import Settings, View


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        cfg = Settings(height_m=1, hfov_deg=90)
        self.pose = Pose(35, 129, 0, 0, 0)
        self.view = View(self.pose, cfg.camera(640, 360), cfg)
        self.track = SurfaceTracker()
        self.maps = np.zeros((360, 640, 4), np.uint8)
        self.maps[181:, :, 0] = 255
        self.hidden = np.zeros((360, 640), bool)
        water = np.random.default_rng(31).integers(82, 122, (360, 640), dtype=np.uint8)
        self.im = cv2.cvtColor(water, cv2.COLOR_GRAY2BGR)
        self.blank = self.im.copy()

    def sample(self, t, hits=()):
        return self.track.update(self.view, t, self.im, self.maps, self.hidden, hits)

    def test_project_metric_width_and_contact(self):
        # f=320 px, 1 m high, contact 64 pixels below the horizon.
        c = Candidate(UNKNOWN, (312, 230, 16, 15), (320, 244))
        [(obj, _, distance, error, width)] = measure(self.view, [c])
        self.assertIs(c, obj)
        self.assertAlmostEqual(distance, 5.0, places=1)
        self.assertAlmostEqual(width, 0.25, places=2)
        self.assertGreater(error, 0)
        for v in [150, 180, 181, 183]:
            c.contact = (320, v)
            self.assertFalse(measure(self.view, [c]))

    def test_buoy_requires_contact_size_and_repetition(self):
        self.hidden = canoe_occlusion()
        cv2.rectangle(self.im, (308, 229), (332, 244), (0, 48, 245), -1)
        hits = [(15, 339), (297, 141), (320, 244), (355, 271)]
        for i in range(3):
            mask, kept, result = self.sample(i * 0.1, hits)
            self.assertEqual(result["rejected_buoys"], 3)
            self.assertEqual(kept, [2] if i == 2 else [])
            self.assertEqual(mask[244, 320], BUOY if i == 2 else UNKNOWN)
        [o] = result["objects"]
        self.assertEqual(o["hits"], 3)
        self.assertGreater(o["width_m"], 0)
        self.assertEqual(o["status"], "obstacle")

    def test_small_white_float_needs_water_behind_it(self):
        self.im[242:244, 318:323] = 240
        for i in range(3):
            mask, kept, result = self.sample(i / 10, [(320, 244)])
        self.assertEqual(kept, [0])
        self.assertAlmostEqual(result["objects"][0]["width_m"], 5 / 64, places=2)
        self.assertEqual(mask[244, 328], BUOY)
        self.assertEqual(mask[244, 329], 0)
        self.maps[:243, :, 0] = 0
        for i in range(3, 7):
            mask, kept, result = self.sample(i / 10, [(320, 244)])
        self.assertFalse(kept)
        self.assertEqual(mask[244, 320], UNKNOWN)
        self.assertEqual(result["objects"][0]["status"], "uncertain")

    def test_no_size_from_point_or_noisy_water(self):
        for i in range(5):
            _, kept, result = self.sample(0.1 * i, [(320, 244)])
            self.assertFalse(kept)
            [obj] = result["objects"]
            self.assertIsNone(obj["width_m"])
            self.assertEqual(obj["status"], "uncertain")

    def test_two_classes_one_to_one_and_temporary_loss(self):
        cv2.rectangle(self.im, (307, 229), (333, 244), (0, 100, 250), -1)
        cv2.rectangle(self.im, (405, 225), (433, 244), (10, 10, 10), -1)
        for i in range(4):
            mask, _, result = self.sample(i * 0.1)
        by_kind = {o["kind"]: o for o in result["objects"]}
        self.assertEqual(set(by_kind), {"floating", "unknown"})
        for o in by_kind.values():
            self.assertEqual(o["status"], "obstacle")
            self.assertEqual(o["hits"], 4)
        self.assertEqual(mask[244, 320], FLOAT)
        self.assertEqual(mask[240, 415], UNKNOWN)
        saved = self.im
        self.im = self.blank
        mask, _, result = self.sample(0.4)
        self.assertTrue(mask[244, 320])
        self.assertTrue(
            all(
                o["status"] == "lost" and o["distance_m"] is None
                for o in result["objects"]
            )
        )
        self.im = saved
        _, _, result = self.sample(0.5)
        for o in result["objects"]:
            self.assertEqual(o["id"], by_kind[o["kind"]]["id"])
        _, _, result = self.sample(1.2)
        for o in result["objects"]:
            self.assertEqual(o["hits"], 1)
            self.assertNotEqual(o["id"], by_kind[o["kind"]]["id"])
        _, _, result = self.sample(1.1)
        self.assertTrue(all(o["hits"] == 1 for o in result["objects"]))

    def test_contact_stays_in_world_when_camera_yaws(self):
        cfg = Settings(height_m=1, hfov_deg=90)
        target = np.array([[5.0, 0.0, 0.0]])
        for i, heading in enumerate((0, 12, 24)):
            pose = Pose(35, 129, heading, 0, 0)
            self.view = View(pose, cfg.camera(640, 360), cfg)
            x, y = map(round, self.view.project(target)[0])
            self.im = self.blank.copy()
            cv2.rectangle(self.im, (x - 11, y - 13), (x + 11, y), (0, 85, 238), -1)
            _, _, result = self.sample(i * 0.1)
            [o] = result["objects"]
            self.assertEqual(o["id"], 1)
            self.assertEqual(o["hits"], i + 1)
            self.assertAlmostEqual(o["distance_m"], 5.0, delta=0.08)
        self.assertEqual(o["status"], "obstacle")

    def test_low_visibility_suppresses_route_and_previous_line(self):
        for value, status in [(10, "dark"), (255, "glare"), (110, "low_contrast")]:
            self.assertEqual(
                quality(np.full((360, 640), value, np.uint8), ~self.hidden), status
            )
        reading = Reading(0, self.pose, self.view, np.zeros(2))
        goal = self.view.local.latlon(np.array([30.0, 0.0]))
        calc = Calculation(reading, goal)
        normal, _ = calc.update(0, reading, self.im, self.maps, [])
        self.assertTrue(normal["pixels"])
        later = Reading(100000, self.pose, self.view, np.zeros(2))
        bad, _ = calc.update(1, later, self.blank * 0, self.maps, [])
        self.assertEqual(bad["visibility"], "dark")
        self.assertFalse(bad["pixels"])
        self.assertIsNone(calc.track.previous)
