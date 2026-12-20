"""A visible near-field width reference must not extend the verified route."""

import json
import unittest

import cv2
import numpy as np

from occnet.bev.canoe import Calculation, Reading, Scenario, TEST_POLAR
from occnet.bev.destination import WaterTrack, paint_band
from occnet.bev.maneuver import MotionInput
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View


class BowGuideTest(unittest.TestCase):
    def setUp(self):
        cfg = Settings(height_m=1, hfov_deg=90)
        self.pose = Pose(35, 129, 0, 0, 0)
        self.view = View(self.pose, cfg.camera(640, 360), cfg)
        self.goal = self.view.local.latlon(np.array([28.0, 0.0]))
        self.hidden = np.zeros((360, 640), bool)
        self.motion = MotionInput(Scenario().limits, 0.8, 0, 6, 180, 0, 0, "test")

    def route(self, mode="power", beam=1.2, clusters=()):
        return WaterTrack().update(
            0,
            self.view,
            np.zeros(2),
            ecef(self.goal),
            self.hidden,
            beam,
            2.0,
            heading=0,
            motion=None if mode == "grid" else self.motion,
            polar=TEST_POLAR if mode == "sail" else None,
            clusters=clusters,
        )

    def test_projected_seam_and_width(self):
        for mode in ("power", "sail", "grid"):
            path = self.route(mode)
            guide = path["guide"]
            json.dumps(guide, allow_nan=False)
            self.assertGreater(guide["pixels"][0][1], path["pixels"][0, 1] + 50)
            np.testing.assert_array_equal(guide["pixels"][-1], path["pixels"][0])
            for key in ["outer", "edges"]:
                edges = np.asarray(guide[key])
                np.testing.assert_array_equal(edges[:, -1], path[key][:, 0])
                self.assertTrue((edges[:, :, 1] < 360).all())
                self.assertGreater(
                    np.linalg.norm(edges[1, 0] - edges[0, 0]),
                    np.linalg.norm(edges[1, -1] - edges[0, -1]),
                )
            # fx = fy = 320 px, height = 1 m, yaw = 0 on a calm direct leg.
            if mode == "power":
                width = np.diff(guide["edges"], axis=0)[0, :, 0]
                np.testing.assert_allclose(
                    width, 1.2 * (np.array(guide["pixels"])[:, 1] - 180)
                )
                wider = self.route(beam=1.8)
                np.testing.assert_allclose(
                    np.diff(wider["guide"]["edges"], axis=0)[0, :, 0], width * 1.5
                )
            image = np.zeros((360, 640, 3), np.uint8)
            paint_band(
                image, path["edges"], path["outer"], guide=guide, sailing=mode == "sail"
            )
            self.assertTrue(image[310:].any())

    def test_stop_at_first_exclusion_even_at_outer_margin(self):
        clear = self.route()
        # Obstruction at the right-hand clearance edge only.
        self.hidden[315:319, 425:431] = True
        path = self.route()
        np.testing.assert_array_equal(path["ne"], clear["ne"])
        guide = path["guide"]
        self.assertGreater(guide["bow_gap_m"], clear["guide"]["bow_gap_m"])
        self.assertLess(guide["pixels"][0][1], 315)
        a, b = np.array(guide["outer"])
        area = np.zeros_like(self.hidden, np.uint8)
        cv2.fillPoly(area, [np.floor(np.vstack((a, b[::-1]))).astype(np.int32)], 1)
        self.assertFalse(area[self.hidden].any())
        self.hidden[:] = True
        self.assertIsNone(self.route())

    def test_mode_specific_mask_and_missing_guide(self):
        zones = [
            dict(
                power=dict(polygon=[[310, 325], [330, 325], [330, 335], [310, 335]]),
                sail=dict(polygon=[]),
            )
        ]
        self.assertLess(self.route(clusters=zones)["guide"]["pixels"][0][1], 325)
        self.assertGreater(
            self.route("sail", clusters=zones)["guide"]["pixels"][0][1], 335
        )
        self.hidden[287:] = True
        self.assertIsNone(self.route("grid")["guide"])

    def test_replay_serializes_both_modes(self):
        reading = Reading(
            0, self.pose, self.view, np.zeros(2), ground_ne=np.array([0.8, 0.0])
        )
        maps = np.zeros((360, 640, 4), np.uint8)
        maps[:, :, 0] = 255
        calc = Calculation(reading, self.goal, Scenario(wind_from_deg=90), TEST_POLAR)
        info, _ = calc.update(0, reading, None, maps, [])
        for route in (info, info["sail"]):
            self.assertEqual(route["guide"]["pixels"][-1], route["pixels"][0])
        json.dumps(info, allow_nan=False)
