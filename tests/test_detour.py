"""Detour planning must preserve the full beam and never carry over free water."""

import unittest

import cv2
import numpy as np

from occnet.bev.destination import WaterTrack, water_path
from occnet.bev.detour import risk_level
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View


def floating(**fields):
    return (
        dict(
            kind="floating",
            status="watch",
            width_m=0.1,
            distance_m=5,
            hits=4,
            blocked=False,
            box=(317, 274, 6, 6),
        )
        | fields
    )


class DetourTest(unittest.TestCase):
    def setUp(self):
        cfg = Settings(height_m=1, hfov_deg=95)
        self.view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        self.goal = ecef(self.view.local.latlon(np.array([30.0, 0.0])))
        self.mask = np.zeros((360, 640), bool)
        self.track = WaterTrack()
        self.args = (self.view, np.zeros(2), self.goal, self.mask, 1.2, 2.0)

    def test_priority_changes_with_size_proximity_and_observation(self):
        self.assertEqual(risk_level(floating()), "watch")
        self.assertEqual(risk_level(floating(hits=1)), "caution")
        self.assertEqual(risk_level(floating(), True), "caution")
        obj = floating(blocked=True, status="obstacle", width_m=0.2)
        self.assertEqual(risk_level(obj), "caution")
        self.assertEqual(risk_level(obj, True), "high")
        self.assertEqual(risk_level(obj | dict(distance_m=2)), "high")
        self.assertEqual(risk_level(obj | dict(width_m=0.6)), "high")
        self.assertEqual(risk_level(obj | dict(status="lost")), "unknown")
        self.assertEqual(risk_level(obj | dict(width_m=None)), "unknown")

    def test_new_obstacle_forces_a_change_of_side(self):
        obj = floating(status="obstacle", width_m=0.3, blocked=True)
        self.mask[274:280, 317:323] = True
        self.assertIsNone(water_path(*self.args))
        for i, side in enumerate(("port", "starboard")):
            self.mask[263:285, :310] = i == 1
            self.mask[263:285, 330:] = i == 0
            path = self.track.update(0.1 * i, *self.args, objects=[obj], heading=0)
            self.assertTrue(obj["in_corridor"])
            self.assertEqual(obj["risk"], "high")
            self.assertEqual(self.track.method, "replan")
            self.assertEqual(path["side"], side)
            self.assertTrue(np.all(np.diff(path["ne"][:, 0]) > 0))
            band = np.zeros(self.mask.shape, np.uint8)
            a, b = path["outer"]
            cv2.fillPoly(band, [np.floor(np.vstack([a, b[::-1]])).astype(np.int32)], 1)
            self.assertFalse(band[self.mask].any())
        self.mask[263:285, :] = True
        self.assertIsNone(self.track.update(0.2, *self.args))
        self.assertEqual(self.track.method, "no_clearance")
        self.assertIsNone(self.track.previous)

    def test_rejoin_when_clear_and_reset_on_stale_data(self):
        self.mask[274:280, 317:323] = True
        initial = self.track.update(0, *self.args)
        self.mask[:] = False
        second = self.track.update(0.1, *self.args)
        self.assertLess(second["offset_m"], initial["offset_m"])
        self.assertGreater(second["offset_m"], 0)
        self.assertFalse(self.track.update(1, *self.args)["detour"])

    def test_reject_blind_lead_in_and_hidden_water(self):
        self.mask[274:280, 317:323] = True
        self.mask[294:299, :] = True
        self.assertIsNone(self.track.update(0, *self.args))
        self.mask[:] = True
        self.assertIsNone(self.track.update(0.1, *self.args))
        self.assertEqual(self.track.method, "no_water")

    def test_priority_can_move_a_route_without_changing_the_mask(self):
        obj = floating(box=(396, 271, 4, 5), width_m=0.25, status="pending", hits=1)
        path = self.track.update(0, *self.args, objects=[obj])
        self.assertTrue(obj["in_corridor"])
        self.assertEqual(path["side"], "port")
        self.assertFalse(self.mask.any())
