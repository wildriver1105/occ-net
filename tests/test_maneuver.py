"""Independent checks on motion bounds, environmental conventions and clearance."""

from dataclasses import replace
import math
import unittest

import numpy as np

from occnet.bev.destination import WaterTrack
from occnet.bev.maneuver import Limits, MotionInput, trajectories, KNOT, sweep
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View

LIMITS = Limits(4, 12, 6, 0.22, 0.5, 0.015)
CALM = MotionInput(LIMITS, 0.7, 0, 0, 0, 0, 0, "test")


class ManeuverTest(unittest.TestCase):
    def test_power_rejoins_direct_course_after_obstacle_clears(self):
        cfg = Settings(height_m=1, hfov_deg=95)
        view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        goal = ecef(view.local.latlon(np.array([24.0, 0.0])))
        mask = np.zeros((360, 640), bool)
        mask[204:208, 318:323] = True
        track = WaterTrack()

        def run(i):
            return track.update(
                i / 10, view, np.zeros(2), goal, mask, 1.2, 2, heading=0, motion=CALM
            )

        initial = run(0)
        self.assertTrue(initial["detour"])
        self.assertGreater(initial["reach_m"], 20)
        mask[:] = False
        offsets = [initial["offset_m"]] + [run(i)["offset_m"] for i in range(1, 13)]
        self.assertTrue(np.all(np.diff(offsets) <= 1e-7))
        self.assertGreater(offsets[1], 0.1)
        self.assertLess(offsets[-1], 1e-6)
        self.assertEqual(track.method, "direct")
        # A reappearing obstruction must invalidate the direct preference.
        mask[204:208, 318:323] = True
        self.assertTrue(run(13)["detour"])

    def test_correcting_for_current_is_not_avoidance(self):
        cfg = Settings(height_m=1, hfov_deg=95)
        view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        target = ecef(view.local.latlon(np.array([16.0, 0.0])))
        motion = replace(CALM, current_kn=0.25, current_to_deg=90)
        path = WaterTrack().update(
            0,
            view,
            np.zeros(2),
            target,
            np.zeros((360, 640), bool),
            1.2,
            2,
            heading=0,
            motion=motion,
        )
        self.assertFalse(path["detour"])
        self.assertGreater(path["offset_m"], 0.1)
        self.assertEqual(path["maneuver"]["course_bias_deg"], 0)
        self.assertLess(path["maneuver"]["first_turn_deg"], 0)

    def test_rollouts_obey_speed_turn_radius_rate_acceleration_and_delay(self):
        for speed in (0.5, 1.5, 4.0):
            ne, yaw, rate, t = trajectories(
                0, np.array([24.0, 0.0]), replace(CALM, speed_mps=speed), 20
            )
            dt = t[1]
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(ne, axis=1), axis=2), speed * dt
            )
            self.assertTrue(np.all(yaw[:, t <= LIMITS.delay_s] == 0))
            self.assertGreater(np.max(rate), 0)
            self.assertLessEqual(
                np.max(abs(rate)), min(speed / 4, math.radians(12), 0.22 / speed) + 1e-9
            )
            self.assertLessEqual(
                np.max(abs(np.diff(rate, axis=1))) / dt, math.radians(6) + 1e-9
            )
            np.testing.assert_allclose(
                ne[12, t * speed <= 20, 0], t[t * speed <= 20] * speed, atol=1e-8
            )

    def test_wind_from_west_and_current_to_east(self):
        m = replace(
            CALM, wind_kn=10, wind_from_deg=270, current_kn=0.3, current_to_deg=90
        )
        ne, yaw, _, t = trajectories(0, np.array([20.0, 0.0]), m, 16.0)
        self.assertAlmostEqual(ne[12, 1, 1] / t[1], (0.3 + 0.015 * 10) * KNOT)
        self.assertLess(yaw[12, 12], 0)

    def test_no_geometric_fallback_when_physics_rules_out_route(self):
        cfg = Settings(height_m=1, hfov_deg=95)
        v = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        track = WaterTrack()
        target = ecef(v.local.latlon(np.array([24.0, 0.0])))
        layer = np.zeros((360, 640), bool)

        def run(t, m):
            return track.update(
                t, v, np.zeros(2), target, layer, 1.2, 2, heading=0, motion=m
            )

        self.assertIsNotNone(run(0, CALM))
        for i, (data, reason) in enumerate(
            [
                (dict(yaw_dps=30), "turn_limit"),
                (dict(speed_mps=0.1), "slow"),
                (dict(current_kn=3, current_to_deg=180), "no_maneuver"),
            ]
        ):
            self.assertIsNone(run(0.1 + i * 0.1, replace(CALM, **data)))
            self.assertEqual(track.method, reason)
            self.assertIsNone(track.previous)
        layer[225:240, :] = True
        self.assertIsNone(run(0.5, CALM))
        self.assertEqual(track.method, "no_maneuver")

    def test_corner_sweep_catches_obstacle_between_positions(self):
        uv = np.array([[[10, 10], [10, 18]]] * 9, float)
        uv[5:, 0] = [[8, 8], [12, 8], [8, 12], [12, 12]]
        uv[5:, 1] = [[8, 16], [12, 16], [8, 20], [12, 20]]
        mask = np.zeros((30, 30), np.uint8)
        self.assertEqual(sweep(uv, mask, None, 1, 1)[0], 2)
        mask[14, 12] = 1
        self.assertEqual(sweep(uv, mask, None, 1, 1)[0], 0)

    def test_invalid_configuration(self):
        for values in (
            dict(radius_m=0),
            dict(delay_s=-1),
            dict(yaw_dps=float("nan")),
            dict(windage=1),
        ):
            with self.assertRaises(ValueError):
                replace(LIMITS, **values)
