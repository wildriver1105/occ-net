"""Regression checks for the image-space route and training masks."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from buoy_areas import BUFFER, CLUSTER, FARM, UNKNOWN, derive, groups
from train_farms import area_loss


class BuoyAreaTest(unittest.TestCase):
    def setUp(self):
        self.scene = np.ones((360, 640), np.uint8)
        self.terrain = np.zeros_like(self.scene)
        self.ribbon = "6 0.48 0.50 0.52 0.50 0.52 0.90 0.48 0.90"
        self.row = [(x, 220) for x in range(295, 346, 10)]
        self.rect = [[275, 200], [360, 200], [360, 240], [275, 240]]

    def test_separate_rows_and_sparse_contacts(self):
        points = self.row + [(x + 150, y) for x, y in self.row]
        mask = groups(points, self.scene.shape)
        self.assertTrue(mask[220, 295:346].all())
        self.assertFalse(mask[:, 395].any())
        self.assertFalse(groups(self.row[:5] * 3, self.scene.shape).any())
        self.assertFalse(
            groups([(x, 150) for x in range(10, 640, 70)], self.scene.shape).any()
        )

    def test_area_inside_rows_and_buffer(self):
        points = [(x, y) for x in (200, 220, 240) for y in (215, 235, 255)]
        self.assertTrue(groups(points, self.scene.shape)[225, 210])
        # Only the port edge of this ribbon touches the margin.
        area, scene, free, info = derive(
            [self.ribbon],
            self.scene,
            self.terrain,
            [],
            {"cluster": [[[262, 200], [298, 200], [298, 240], [262, 240]]]},
        )
        self.assertEqual(area[218, 285], CLUSTER)
        self.assertEqual(scene[218, 285], 5)
        self.assertEqual(area[218, 307], BUFFER)
        self.assertTrue(free[218, 320])
        self.assertIn("area_or_buffer", info["reasons"])

    def test_land_island_sky_and_own_vessel(self):
        self.scene[200:215, 313:325] = 2
        self.scene[215:220, 313:325] = 4
        self.scene[220:225, 313:325] = 0
        self.terrain[233, 320] = 223
        self.terrain[290, 300] = 190
        self.terrain[217, 315] = 255
        area, scene, free, info = derive(
            [self.ribbon], self.scene, self.terrain, [], {"cluster": [self.rect]}
        )
        self.assertEqual(scene[205, 320], 2)
        self.assertEqual(scene[217, 315], 4)
        self.assertEqual(scene[221, 320], 0)
        self.assertEqual(scene[233, 320], 2)
        self.assertFalse(area[200:225, 320].any())
        self.assertFalse(free[290, 309])
        self.assertIn("land_or_coast_margin", info["reasons"])

    def test_uncertain_detection_is_never_positive(self):
        area, scene, free, info = derive(
            [self.ribbon], self.scene, self.terrain, self.row, {}
        )
        self.assertEqual(area[220, 320], UNKNOWN)
        self.assertEqual(scene[220, 320], 255)
        self.assertFalse(free[220, 320])
        self.assertFalse(info["cluster"])
        self.assertTrue(info["reasons"])

    def test_review_overrides_geometry_but_never_opens_old_land(self):
        self.scene[210:230, 280:355] = 2
        edits = {
            "exclude_false_land": [self.rect],
            "unknown": [self.rect],
            "cluster": [self.rect],
        }
        area, scene, free, info = derive([], self.scene, self.terrain, [], edits)
        self.assertEqual(area[220, 320], UNKNOWN)
        self.assertFalse(free[220, 320])
        self.assertEqual(scene[220, 320], 255)
        self.assertFalse(info["reasons"])

    def test_explicit_area_and_occlusion(self):
        farm = "1 0.45 0.45 0.55 0.45 0.55 0.90 0.45 0.90"
        ship = "3 0.47 0.52 0.53 0.52 0.53 0.59 0.47 0.59"
        self.scene[198, 320] = 3
        area, scene, free, _ = derive(
            [farm, ship], self.scene, self.terrain, [], {"cluster": [self.rect]}
        )
        self.assertEqual(area[220, 320], FARM)
        self.assertEqual(scene[220, 320], 6)
        self.assertEqual(area[198, 320], 0)
        self.assertEqual(scene[198, 320], 3)
        self.assertFalse(free[198, 320])

    def test_training_ignores_uncertainty(self):
        logits = torch.zeros(3, requires_grad=True)
        area_loss(logits, torch.tensor([0.0, 1.0, -1.0])).backward()
        self.assertEqual(logits.grad.tolist(), [0.25, -0.25, 0.0])
        self.assertEqual(area_loss(logits, torch.full((3,), -1.0)).item(), 0)
