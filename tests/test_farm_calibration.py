"""Recovery, holdout and persistence tests for independent farm passes."""

import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from typer.testing import CliRunner

from occnet.cli import app
from occnet.farms.calibration import parameters, vector
from occnet.farms.detect import Contact
from occnet.farms.fusion import Limits, project_contacts
from occnet.farms.profile import update, apply_profile
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from farm_calibration_demo import make, TRUTH


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root / "profile"

    def register(self, runs):
        dest, status = update(self.profile, [(r, 0, None) for r in runs])
        return json.loads((dest / "report.json").read_text()), status

    def test_incremental_and_recovery(self):
        runs = make(self.root / "data", headings=(0, 90, 180, 270, 135))
        for i in range(3):
            report, status = self.register([runs[i]])
            self.assertEqual(status, "need_four_passes")
            self.assertFalse(report["accepted"])
            self.assertEqual(len(report["before"]), i * (i + 1) // 2)
        report, status = self.register([runs[3]])
        self.assertEqual(status, "accepted")
        self.assertTrue(report["absolute_range_checked"])
        self.assertEqual(report["holdout"], "P04")
        self.assertLess(report["passes"][-1]["range_after"]["mae_m"], 0.2)
        self.assertEqual(len(report["after"]), 6)
        self.assertTrue(all(pair["iou"] > 0.9 for pair in report["after"]))
        for k, truth in TRUTH.items():
            self.assertAlmostEqual(
                report["active"][k], truth, delta=0.05 if k != "range_scale" else 0.01
            )
        before = (self.profile / "v0004/report.json").read_bytes()
        ElementTree.parse(self.profile / "v0004/comparison.svg")
        cfg = Settings(**json.loads((runs[0] / "summary.json").read_text())["settings"])
        corrected = apply_profile(self.profile, "bow", cfg)
        self.assertEqual(parameters(vector(corrected)), report["active"])
        restored = Settings.load(self.profile / "v0004/camera.yaml")
        self.assertEqual(parameters(vector(restored)), report["active"])
        with self.assertRaises(ValueError):
            apply_profile(self.profile, "stern", cfg)
        with self.assertRaises(ValueError):
            apply_profile(self.profile, "bow", replace(cfg, height_m=7))
        self.assertEqual(self.register([runs[3]])[1], "duplicate")
        next_report, _ = self.register([runs[4]])
        self.assertEqual(next_report["current"], report["active"])
        self.assertEqual(next_report["holdout"], "P05")
        self.assertEqual((self.profile / "v0004/report.json").read_bytes(), before)

    def test_no_markers_relative_only(self):
        report, status = self.register(make(self.root / "data", survey=False))
        self.assertEqual(status, "accepted")
        self.assertFalse(report["absolute_range_checked"])
        self.assertIsNone(report["passes"][-1]["range_after"])
        self.assertAlmostEqual(
            report["active"]["range_scale"], TRUTH["range_scale"], delta=0.015
        )

    def test_inconsistent_holdout_not_adopted(self):
        runs = make(self.root / "data")
        # The held out landmarks were incorrectly surveyed. They must not move
        # the fitted parameters, and must block deployment.
        marks = runs[-1] / "marks.csv"
        rows = marks.read_text().splitlines()
        for i in range(1, len(rows)):
            fields = rows[i].split(",")
            fields[3] = str(float(fields[3]) + 22)
            rows[i] = ",".join(fields)
        marks.write_text("\n".join(rows) + "\n")
        report, status = self.register(runs)
        self.assertEqual(status, "survey_error_increased")
        self.assertEqual(report["current"], report["active"])
        self.assertAlmostEqual(
            report["candidate"]["yaw_deg"], TRUTH["yaw_deg"], delta=0.05
        )

    def test_repeated_headings(self):
        report, status = self.register(make(self.root / "data", headings=(0, 1, 2, 3)))
        self.assertEqual(status, "insufficient_heading_diversity")
        self.assertFalse(report["accepted"])

    def test_duplicates_overlap_and_bad_input(self):
        runs = make(self.root / "data", headings=(0, 90))
        self.register([runs[0]])
        copy = self.root / "copy"
        shutil.copytree(runs[0], copy)
        previous = (self.profile / "state.json").read_bytes()
        self.assertEqual(self.register([copy])[1], "duplicate")
        with self.assertRaisesRegex(ValueError, "overlap"):
            update(self.profile, [(copy, 2, 9)])
        file = runs[1] / "observations.jsonl"
        file.write_text(file.read_text().replace('"camera": "bow"', '"camera": "aft"'))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.register([runs[1]])
        self.assertEqual((self.profile / "state.json").read_bytes(), previous)

    def test_csv_pass_windows(self):
        make(self.root / "data", headings=(0, 90))
        csv = self.root / "passes.csv"
        csv.write_text(
            "run,first,last\ndata/pass-1,0,4\ndata/pass-1,5,10\ndata/pass-2,1,10\n"
        )
        result = CliRunner().invoke(
            app, ["farms", "calibrate", str(csv), "--profile", str(self.profile)]
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            len(json.loads((self.profile / "state.json").read_text())["runs"]), 3
        )

    def test_forward_inverse_and_contact_scale(self):
        cfg = Settings(
            height_m=3, hfov_deg=80, range_scale=1.1, offset_frd_m=(1, -0.5, -1)
        )
        view = View(Pose(35, 129, 25, 4, -7), cfg.camera(640, 360), cfg)
        point = np.array([[22, 10, 0.0]])
        pixel = view.project(point)[0]
        lat, lon, distance = view.water_point(*pixel)
        np.testing.assert_allclose(
            view.local.ne(ecef([lat, lon])), point[0, :2], atol=1e-5
        )
        self.assertAlmostEqual(distance, np.linalg.norm(point[0, :2] - view.eye[:2]))
        contact = project_contacts(view, [Contact(*pixel, 0.85, 0.95)], Limits())[0]
        np.testing.assert_allclose([contact["lat"], contact["lon"]], [lat, lon])


if __name__ == "__main__":
    unittest.main()
