"""Gateway units and source, direction and freshness checks."""

from dataclasses import asdict
from pathlib import Path
import unittest

from occnet.bev.demo import sample
from occnet.bev.maneuver import Limits, KNOT
from occnet.bev.maneuver_sensors import at_exposure
from occnet.bev.profile import Profile
from occnet.route.navigation import Timeline, Unavailable
from occnet.route.projection import Settings


class ManeuverSensorTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(height_m=1, hfov_deg=95, variation_deg=-8)
        self.limits = Limits(12, 8, 4, 0.4, 1, 0.02)
        self.rows = [
            sample(1),
            dict(type="stw", timestamp=1, stw_kn=4),
            dict(type="rot", timestamp=1, rot_degmin=-60),
            dict(
                type="wind", timestamp=1, ref="True(water)", speed_kn=10, angle_deg=-90
            ),
        ]
        self.flow = dict(
            type="current", timestamp=1, set_deg=98, drift_kn=1.5, ref="Magnetic"
        )

    def inputs(self, *rows):
        timeline = Timeline(None, self.cfg, rows=[*self.rows, *rows])
        return at_exposure(timeline, 1, 0, self.limits)

    def test_gateway_directions_units_and_time(self):
        m = self.inputs(self.flow, dict(self.flow, timestamp=1.1, drift_kn=2.5))
        self.assertEqual(m.source, "current")
        self.assertEqual(m.yaw_dps, -1)
        self.assertEqual(m.speed_mps, 4 * KNOT)
        self.assertEqual(m.wind_from_deg, 270)
        self.assertEqual(m.current_to_deg, 90)
        self.assertEqual(m.current_kn, 1.5)

    def test_estimated_current_does_not_double_count_wind(self):
        m = self.inputs(
            dict(type="cogsog", timestamp=1, ref="True", cog_deg=0, sog_kn=4)
        )
        self.assertEqual(m.source, "estimated")
        self.assertAlmostEqual(m.current_kn, 0.2)
        self.assertAlmostEqual(m.current_to_deg, 270)
        self.assertAlmostEqual(m.drift[1] + m.current[1], 0.0)

    def test_apparent_conversion(self):
        self.rows[-1].update(ref="Apparent", angle_deg=0, speed_kn=12)
        self.assertAlmostEqual(self.inputs(self.flow).wind_kn, 8)

    def test_stale_ambiguous_or_missing_data_does_not_imply_calm_water(self):
        for rows in (
            [dict(self.flow, timestamp=-1)],
            [dict(self.flow, ref="Unknown")],
            [self.flow, dict(self.flow, src=99, timestamp=0.9)],
            [dict(self.flow, drift_kn=None)],
            [dict(type="cogsog", timestamp=1, ref="True", cog_deg=0, sog_kn=0.1)],
        ):
            with self.assertRaises(Unavailable):
                self.inputs(*rows)

    def test_limits_round_trip_and_incomplete_settings(self):
        p = Profile.load(Path("configs/vessel.yaml"))
        self.assertIsNone(p.vessel.maneuver)
        raw = asdict(p)
        raw["vessel"]["maneuver"] = asdict(self.limits)
        self.assertEqual(Profile.parse(raw).vessel.maneuver, self.limits)
        del raw["vessel"]["maneuver"]["delay_s"]
        with self.assertRaises(ValueError):
            Profile.parse(raw)
