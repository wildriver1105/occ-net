"""Sailing envelopes and independent motor/sail previews."""

from dataclasses import replace
import unittest

import numpy as np

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.destination import WaterTrack
from occnet.bev.maneuver import KNOT, MotionInput
from occnet.bev.sailing import crossings, legs, rollouts, valid_end
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View


class SailingRoutes(unittest.TestCase):
    def setUp(self):
        limits = replace(
            Scenario().limits,
            radius_m=2,
            yaw_dps=24,
            yaw_accel_dps2=15,
            lateral_mps2=0.5,
        )
        self.motion = MotionInput(limits, 0.8, 0, 6, 0, 0, 0, "test")
        self.track = WaterTrack()
        self.mask = np.zeros((360, 640), bool)

    def route(self, heading, motion, polar=TEST_POLAR):
        cfg = Settings(height_m=1, hfov_deg=135)
        v = View(Pose(35, 129, heading, 0, 0), cfg.camera(640, 360), cfg)
        goal = ecef(v.local.latlon(np.array([24.0, 0.0])))
        return self.track.update(
            0,
            v,
            np.zeros(2),
            goal,
            self.mask,
            1.2,
            2,
            heading=heading,
            motion=motion,
            polar=polar,
        )

    def test_polar_validation_interpolation_without_extrapolation(self):
        self.assertIsNone(TEST_POLAR.curve(2))
        self.assertIsNone(TEST_POLAR.curve(22))
        self.assertAlmostEqual(TEST_POLAR.curve(8)[0], KNOT * (1.05 + 1.4) / 2)
        for kw in [
            dict(tws_kn=[3, 6, 6, 12]),
            dict(twa_deg=[50, 100]),
            dict(boat_kn=[[1]]),
            dict(gybe_s=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                replace(TEST_POLAR, **kw)

    def test_wrap_and_incomplete_transitions(self):
        trace = np.radians(
            [[359, 361, 370], [178, 181, 182], [1, -1, -3], [-179, -181, -185]]
        )
        np.testing.assert_array_equal(crossings(trace, 0)[:, 0], [1, -1, 1, -1])
        angles = np.radians([40, 180])
        self.assertEqual(
            valid_end(np.radians([50, 30, -10]), np.array([0, 1]), angles), 1
        )
        self.assertEqual(
            valid_end(np.radians([50, 30, -10, -48]), np.array([0, 1, 0]), angles), 4
        )

    def test_tack_and_gybe_are_inside_visible_checked_prefix(self):
        for heading, wind, action in [(45, 0, "tack"), (10, 180, "gybe")]:
            m = replace(self.motion, wind_from_deg=wind)
            path = self.route(heading, m)
            turn = path["sailing"]
            self.assertEqual(turn["action"], action)
            self.assertGreaterEqual(
                path["maneuver"]["min_radius_m"], m.limits.radius_m - 1e-8
            )
            self.assertGreater(turn["switch_s"], path["maneuver"]["start_s"])
            self.assertLessEqual(
                turn["switch_s"] + turn["loss_s"], path["maneuver"]["end_s"]
            )
            x, y = path["pixels"][turn["switch_index"]].astype(int)
            self.mask[y - 1 : y + 2, x - 1 : x + 2] = True
            new = self.route(heading, m)
            if new:
                self.assertFalse(
                    np.any(np.all(new["pixels"].astype(int) == [x, y], axis=1))
                )
            self.mask[:] = False

    def test_no_fallback_to_power(self):
        self.assertIsNotNone(self.route(0, self.motion, None))
        self.assertIsNone(self.route(0, self.motion))
        self.assertEqual(self.track.method, "polar_angle")
        self.assertIsNone(self.route(45, replace(self.motion, wind_kn=0)))
        self.assertEqual(self.track.method, "polar_wind")
        self.assertIsNone(
            self.route(45, replace(self.motion, current_kn=6, current_to_deg=180))
        )
        self.assertEqual(self.track.method, "no_vmg")
        self.mask[:] = True
        self.assertIsNone(self.route(45, self.motion))
        self.assertEqual(self.track.method, "no_water")

    def test_speed_reacts_to_polar_and_drops_during_turn(self):
        self.motion = replace(self.motion, speed_mps=0.64)
        a = np.radians(TEST_POLAR.twa_deg)
        c = TEST_POLAR.curve(6)
        opts = legs(np.array([24.0, 0.0]), self.motion, a, c)
        ne, h, r, u, t, ok = rollouts(45, self.motion, TEST_POLAR, a, c, opts, 21)
        self.assertTrue(np.any(u[:, -1] > 0.64))
        self.assertTrue(np.any(u[:, -1] < 0.64))
        self.assertTrue(np.all(abs(r[ok]) <= u[ok] / 2 + 1e-8))
        self.assertTrue(np.all(abs(np.diff(r, axis=1)) <= np.radians(15) * t[1] + 1e-8))
