"""Regression checks for the offline ferry recording, without downloading it."""

from collections import deque
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visual_route_trial import evaluate


class TrialTest(unittest.TestCase):
    def setUp(self):
        self.maps = np.zeros((360, 640, 3), np.uint8)
        self.maps[160:, :, 0] = 255
        self.history = deque(maxlen=7)

    def frame(self, points=(), previous=None):
        return evaluate(self.maps, points, self.history, previous=previous)[0]

    def test_wait_then_withdraw_without_coasting(self):
        for _ in range(4):
            self.assertEqual(self.frame()["status"], "confirming")
        prev = self.frame()["polygon"]
        self.assertTrue(prev)
        self.maps[180:205, 315:326, 1] = 255
        held = self.frame(previous=prev)
        self.assertFalse(held["polygon"])
        self.assertEqual(held["status"], "obstacle")
        self.assertEqual(held["vessel_regions"], 1)
        self.assertFalse(self.history)

    def test_rail_exclusion_and_visible_hit(self):
        self.assertEqual(self.frame([[320, 250]])["ignored_buoy_hits"], 1)
        self.assertEqual(self.frame([[320, 200]])["status"], "obstacle")
        self.maps.fill(0)
        self.assertEqual(self.frame()["status"], "insufficient_water")

    def test_exclude_stale_projection(self):
        for _ in range(5):
            prev = self.frame()["polygon"]
        self.maps[175:183, 315:325, 0] = 0
        self.assertFalse(self.frame(previous=prev)["polygon"])
