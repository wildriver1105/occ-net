"""Geometric checks separate from visual confidence and helming decisions."""

import json
from pathlib import Path
import unittest
import numpy as np

from occnet.bev import demo
from occnet.bev.destination import direct, shortest, water_path, WaterTrack
from occnet.bev.engine import Engine
from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard
from occnet.route.navigation import Local, Pose, ecef
from occnet.route.projection import Settings, View


class DestinationTest(unittest.TestCase):
    def setUp(self):
        self.start = Local(35, 129)
        self.goal = self.start.latlon(np.array([30.0, 0.0]))
        cfg = Settings(height_m=1, hfov_deg=95)
        self.view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        self.clear = np.zeros((360, 640), bool)

    def test_goal_remains_fixed_and_closes_as_vessel_moves(self):
        a, r = direct(self.start, 359, self.goal)
        b, q = direct(Local(*self.start.latlon(np.array([10.0, 10.0]))), 0, self.goal)
        self.assertAlmostEqual(a["relative_deg"], 1, places=4)
        self.assertAlmostEqual(b["relative_deg"], -26.565, places=2)
        self.assertLess(b["distance_m"], a["distance_m"])
        np.testing.assert_allclose(r[-1], q[-1])
        self.assertIsNone(direct(Local(*self.goal), 1, self.goal)[1])
        self.assertIsNone(direct(self.start, 0, (-35, -51))[1])

    def test_width_projects_with_distance_and_rejects_narrow_gap(self):
        def run(beam):
            return water_path(
                self.view, np.zeros(2), ecef(self.goal), self.clear, beam, 2
            )

        narrow = run(1.0)
        wide = run(2.0)
        self.assertFalse(narrow["detour"])

        def widths(result):
            return np.linalg.norm(np.diff(result["edges"], axis=0)[0], axis=1)

        np.testing.assert_allclose(widths(wide), 2 * widths(narrow))
        self.assertGreater(widths(narrow)[0], widths(narrow)[-1])
        self.clear[:, 435:] = True
        self.assertIsNotNone(run(1.0))
        self.assertIsNone(run(3.0))

    def test_monotone_detour_cannot_cross_blocked_rows_or_cut_corners(self):
        valid = np.ones((24, 11), bool)
        valid[9:12, 5] = False
        idx = shortest(valid, 0.25, 0)
        self.assertEqual(idx[-1], 5)
        self.assertTrue(valid[np.arange(len(idx)), idx].all())
        valid[15] = False
        self.assertEqual(len(shortest(valid, 0.25, 0)), 15)
        valid[0, 5] = False
        self.assertIsNone(shortest(valid, 0.25, 0))

    def test_occlusion_withdraws_smoothed_candidate(self):
        track = WaterTrack()
        args = (self.view, np.zeros(2), ecef(self.goal), self.clear, 1.0, 2.0)
        self.assertIsNotNone(track.update(0.0, *args))
        self.clear[:] = True
        self.assertIsNone(track.update(0.1, *args))
        self.assertIsNone(track.previous)

    def test_dashboard_session_and_fixed_plan(self):
        p = Profile.load(Path("configs/vessel.yaml"))
        app = Dashboard(p, Path("out"))
        app.mode = "demo"
        app.session = "test"
        engine = Engine(p, route=demo.COURSE, demo=True)
        app.update(engine, *demo.simulated(p, 1.0), 1.0)
        request = dict(session="test", lat=self.goal[0], lon=self.goal[1])
        app.set_destination(request)
        app.update(engine, *demo.simulated(p, 1.2), 1.2)
        s = json.loads(app.snapshot())
        self.assertEqual(s["destination"]["status"], "tracking")
        self.assertEqual(s["route_camera"]["raw"], "bow")
        self.assertEqual(len(s["route"]), 2)
        self.assertEqual(len(engine.route), 4)
        app.set_destination(dict(session="test", clear=True))
        self.assertIsNone(app.destination)
        for values in [dict(lat=90), dict(lon=127), dict(session="previous")]:
            with self.assertRaises(ValueError):
                app.set_destination(request | values)
        app.mode = "replay"
        app.route = demo.COURSE
        with self.assertRaises(ValueError):
            app.set_destination(request)
