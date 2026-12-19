"""Regression tests at the same image scale as the side-view experiment."""

from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visual_route_trial import evaluate, Corridor, RailTracker


class TrialTest(unittest.TestCase):
    def setUp(self):
        self.maps = np.zeros((360, 640, 4), np.uint8)
        self.maps[160:, :, 0] = 255
        self.tracker, self.corridor = RailTracker(), Corridor()
        self.t = 0.0

    def frame(self, points=(), image=None):
        self.t += 1 / 30
        return evaluate(self.maps, points, self.tracker, self.corridor, self.t, image)[
            0
        ]

    def test_wait_then_withdraw_without_coasting(self):
        for _ in range(4):
            self.assertEqual(self.frame()["status"], "confirming")
        self.assertTrue(self.frame()["polygon"])
        self.maps[180:205, 315:326, 1] = 255
        held = self.frame()
        self.assertFalse(held["polygon"])
        self.assertEqual(held["vessel_regions"], 1)
        self.assertFalse(self.corridor.history)
        for _ in range(5):
            row = self.frame()
        self.assertTrue(row["detour"])
        self.maps[190:215, :, 1] = 255
        for _ in range(8):
            self.assertFalse(self.frame()["polygon"])

    def test_foreground_requires_persistence_and_never_clears_water(self):
        self.maps[240:340, :, 3] = 230
        self.maps[175:190, 10:400, 3] = 180  # unrelated fence
        pts = [(320, 250), (320, 210), (120, 180)]
        for _ in range(2):
            self.assertEqual(self.frame(pts)["ignored_buoy_hits"], 0)
        for _ in range(6):
            r = self.frame(pts)
            self.assertEqual(r["retained_buoys"], pts[1:])
        self.assertTrue(r["polygon"])
        self.assertLess(max(y for x, y in r["polygon"]), 240)
        self.maps[250, 320, 1] = 110
        self.assertEqual(self.frame(pts)["ignored_buoy_hits"], 0)
        self.maps[250, 320, 1] = 0
        self.t += 1
        self.assertEqual(self.frame(pts)["ignored_buoy_hits"], 0)
        self.maps.fill(0)
        self.assertEqual(self.frame()["status"], "insufficient_water")

    def test_spans_need_connected_posts(self):
        image = np.zeros((360, 640, 3), np.uint8)
        cv2.line(image, (105, 220), (535, 220), (255, 255, 255), 2)
        self.maps[210:340, 95:115, 3] = 200
        self.maps[210:340, 525:545, 3] = 200
        self.maps[320:340, 95:545, 3] = 200
        for _ in range(4):
            r = self.frame([[300, 220], [300, 190]], image)
        self.assertEqual(r["retained_buoys"], [(300, 190)])
        self.maps[:, :, 3] = 0
        self.assertEqual(self.frame([[300, 220]], image)["ignored_buoy_hits"], 0)

    def test_curved_ribbon_clearance_and_slew(self):
        self.maps[240:, :, 3] = 255
        self.maps[185:202, 300:327, 1] = 255
        last = None
        for i in range(45):
            if i == 10:
                self.maps[:, :, 1] = 0
            r = self.frame()
            if i < 4:
                continue
            line = np.array(r["line"])
            self.assertTrue(len(line))
            if i == 5:
                self.assertTrue(r["detour"])
                self.assertGreater(np.ptp(line[:, 0]), 5)
                footprint = cv2.fillPoly(
                    np.zeros((360, 640), np.uint8),
                    [np.array(r["polygon"], np.int32)],
                    1,
                )
                self.assertFalse(footprint[185:202, 281:346].any())
            if last is not None:
                self.assertLessEqual(np.abs(line - last).max(), 2)
            last = line
        self.assertLessEqual(r["offset_px"], 1)
        self.maps[175:183, 315:325, 0] = 0
        self.assertFalse(self.frame()["polygon"])
