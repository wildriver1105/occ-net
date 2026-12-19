"""No network or weights needed for material, coverage and routing checks."""

from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from occnet.bev.canoe import TEST_POLAR, Scenario
from occnet.bev.debris import Debris, connected, exclude, footprint, policy, zones
from occnet.bev.destination import WaterTrack
from occnet.bev.maneuver import MotionInput
from occnet.bev.material import PROMPTS, classify
from occnet.bev.surface import Candidate, FLOAT, UNKNOWN, SurfaceTracker, distinct_patch
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View


class DebrisTest(TestCase):
    def setUp(self):
        cfg = Settings(height_m=1, hfov_deg=90)
        self.view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
        self.water = np.zeros((360, 640), bool)

    def test_holes_and_scale(self):
        support = np.ones((10, 20), bool)
        support[:, 5:15] = False
        hull, occupied = footprint(self.view, (310, 240, 20, 10), support)
        # Similar triangles. Bounds are at ranges 320/60 and 320/70.
        area = 10 * (1 / 60 + 1 / 70) * (320 / 60 - 320 / 70)
        self.assertAlmostEqual(cv2.contourArea(hull), area, places=5)
        self.assertAlmostEqual(occupied / area, 0.50, places=5)
        self.assertIsNone(footprint(self.view, (310, 178, 20, 10), support))
        self.assertIsNone(footprint(self.view, (0, 240, 20, 10), support))

    def test_metric_edges_and_transitivity(self):
        def patch(x, y, w, h):
            return (
                None,
                np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32),
                0,
            )

        p = [
            patch(0, 0, 2, 1),
            patch(0.8, 1.2, 0.1, 0.1),
            patch(0.8, 1.6, 0.1, 0.1),
            patch(4, 0, 0.1, 0.1),
        ]
        self.assertEqual(sorted(map(len, connected(p))), [1, 3])

    def test_green_wave_trough_and_solid_debris(self):
        ycc = np.full((360, 640, 3), 128, np.uint8)
        ycc[:, :, 0] = 105
        ycc[240:248, 310:330, 0] = 86
        support = np.ones((8, 20), bool)
        p = Candidate(FLOAT, (310, 240, 20, 8), (320, 247), support=support)
        support[:, ::2] = False
        self.assertFalse(distinct_patch(p, ycc, ~self.water))
        ycc[240:248, 310:330, 2] = 85
        self.assertTrue(distinct_patch(p, ycc, ~self.water))
        support[:] = True
        for light in (30, 192):
            ycc[240:248, 310:330] = (light, 128, 128)
            p.kind = UNKNOWN
            self.assertTrue(distinct_patch(p, ycc, ~self.water))

    def test_wave_edge_keeps_collision_and_net_evidence(self):
        ycc = np.full((360, 640, 3), 128, np.uint8)
        ycc[230:240, 310:330, 0] = 224
        ycc[240:248, 310:330, 0] = 90
        p = Candidate(
            UNKNOWN, (310, 240, 20, 8), (320, 247), support=np.ones((8, 20), bool)
        )
        self.assertTrue(distinct_patch(p, ycc, ~self.water))
        self.assertTrue(p.wave_edge)
        obj = dict(
            id=1, hits=3, box=p.box, distance_m=5, width_m=0.3, sensitivity_m=0.05
        )
        self.water[245, 320] = True
        for material in ("reflection", "line_net", "film", "vegetation"):
            model = Mock()
            logits = np.zeros((1, len(PROMPTS)))
            if material != "reflection":
                logits[0, list(PROMPTS).index(material)] = 3
            model.predict.return_value = logits
            groups = Debris(model).update(self.view, 0, None, [(obj.copy(), p)], {1})
            self.assertEqual(groups[0]["material"], material)
            for mode in ("power", "sail"):
                self.assertTrue(exclude(self.water, groups, mode)[245, 320])
                self.assertEqual(
                    groups[0][mode]["margin_m"] == 0, material == "reflection"
                )

    def test_uncertainty_and_kind(self):
        self.assertEqual(classify(np.zeros(len(PROMPTS)))[0], "unknown")
        self.assertEqual(classify(None)[0], "unknown")
        for kind in [
            "vegetation",
            "line_net",
            "film",
            "wood",
            "litter",
            "leaves",
            "reflection",
        ]:
            scores = np.zeros(len(PROMPTS))
            scores[list(PROMPTS).index(kind)] = 2
            self.assertEqual(classify(scores)[0], kind)
        self.assertEqual(policy("leaves", 0.002, 0.8, 1, 0.1)[0][1], 0)
        self.assertEqual(policy("line_net", 0.002, 0.8, 1, 0.1)[1][0], "high")
        self.assertGreater(
            policy("unknown", 0.2, 0.5, 1, 0.5)[0][1],
            policy("unknown", 0.2, 0.1, 1, 0.5)[0][1],
        )

    def test_track_cluster_and_lost(self):
        model = Mock()
        model.predict.side_effect = lambda im, boxes: np.tile(
            [4] + [0] * (len(PROMPTS) - 1), (len(boxes), 1)
        )
        tracker = SurfaceTracker(model)
        maps = np.zeros((360, 640, 4), np.uint8)
        maps[181:, :, 0] = 255
        raw = np.random.default_rng(42).integers(85, 120, (360, 640), dtype=np.uint8)
        clean = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        image = clean.copy()
        for x in [294, 312, 330]:
            image[240:247, x : x + 8] = (26, 172, 28)

        def frame(t, im):
            return tracker.update(self.view, t, im, maps, self.water, [])[2]["clusters"]

        self.assertFalse(frame(0, image))
        [z] = frame(0.1, image)
        self.assertEqual(len(z["ids"]), 3)
        self.assertEqual(z["material"], "vegetation")
        self.assertGreater(z["area_m2"], z["occupied_m2"])
        self.assertLess(z["density"], 0.8)
        self.assertTrue(frame(0.2, clean)[0]["held"])
        self.assertFalse(frame(0.6, clean))
        self.assertFalse(frame(0.05, image))

    def test_exclusion_and_replan(self):
        p = np.array([[7, 0.94], [7.3, 0.94], [7.3, 1.12], [7, 1.12]], np.float32)
        [(z, _)] = zones(self.view, [(dict(id=1, material="vegetation"), p, 0.05)])
        self.water[10, 10] = True
        power = exclude(self.water, [z], "power")
        sail = exclude(self.water, [z], "sail")
        self.assertGreater(power.sum(), sail.sum())
        self.assertTrue(sail[10, 10])
        self.assertEqual(self.water.sum(), 1)
        goal = ecef(self.view.local.latlon(np.array([27.0, 0.0])))
        motion = MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
        for polar, layer in [(None, power), (TEST_POLAR, sail)]:

            def route(clusters):
                return WaterTrack().update(
                    0,
                    self.view,
                    np.zeros(2),
                    goal,
                    self.water,
                    1.2,
                    2.0,
                    clusters=clusters,
                    motion=motion,
                    heading=0,
                    polar=polar,
                )

            path = route([z])
            self.assertIsNotNone(path)
            self.assertGreater(path["offset_m"], route([])["offset_m"])
            a, b = path["outer"]
            drawn = np.zeros_like(layer, np.uint8)
            cv2.fillPoly(drawn, [np.floor(np.vstack((a, b[::-1]))).astype(np.int32)], 1)
            self.assertFalse(drawn[layer].any())

    def test_roll_pitch_with_known_water_plane(self):
        cfg = Settings(height_m=1.2, hfov_deg=90)
        motion = MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
        uv = np.indices((360, 640))[::-1].reshape(2, -1).T
        routes = [WaterTrack(), WaterTrack()]
        tracker = SurfaceTracker()
        for i, t in enumerate(np.linspace(0, 2 * np.pi, 32, endpoint=False)):
            pose = Pose(35, 129, 0, 5 * np.sin(t * 2), 20 * np.sin(t))
            view = View(pose, cfg.camera(640, 360), cfg)
            goal = ecef(view.local.latlon(np.array([27.0, 0.0])))
            mask = (view.rays(uv) @ view.basis.T)[:, 2].reshape(360, 640) > 0.002
            maps = np.zeros((360, 640, 4), np.uint8)
            maps[:, :, 0] = mask * 255
            im = np.random.default_rng(i).integers(80, 120, (360, 640), dtype=np.uint8)
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            obstacle, _, meta = tracker.update(view, i / 10, im, maps, ~mask, [])
            self.assertEqual(meta["visibility"], "ok")
            for route, polar in zip(routes, [None, TEST_POLAR]):
                path = route.update(
                    i / 10,
                    view,
                    np.zeros(2),
                    goal,
                    ~mask | (obstacle > 0),
                    1.2,
                    2.0,
                    heading=0,
                    motion=motion,
                    polar=polar,
                )
                self.assertIsNotNone(path)
                a, b = path["outer"]
                drawn = np.zeros_like(mask, np.uint8)
                cv2.fillPoly(
                    drawn, [np.floor(np.vstack((a, b[::-1]))).astype(np.int32)], 1
                )
                self.assertFalse(drawn[~mask].any())
