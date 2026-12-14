"""Fixed chart targets, automatic pixel matching and guarded scale updates."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from occnet.landmarks.calibration import Sample, fit, measure
from occnet.landmarks.catalog import catalog, match, template, Landmark
from occnet.landmarks.tracker import Tracker
from occnet.route.navigation import Pose, Unavailable
from occnet.route.projection import Settings, View
from occnet.route.replay import replay
from scripts.check_landmarks import check
from scripts.landmark_demo import make, patch, SCALE


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.demo = self.path / "input"
        self.chart = self.demo / "chart.geojson"
        self.cfg = Settings(
            height_m=5,
            hfov_deg=70,
            offset_frd_m=(0.6, -0.8, 1),
            yaw_deg=2,
            range_scale=1.05,
        )
        self.cam = self.cfg.camera(640, 360)
        self.pose = Pose(35, 129, 27, 3, -7)
        self.view = View(self.pose, self.cam, self.cfg)

    def test_projection_elevated_and_waterline(self):
        for height in (0, 13):
            ne = np.array([40, 19])
            point = self.view.project(np.array([[*ne, -height]]))[0]
            target = Landmark(
                "A", "lighthouse", *self.view.local.latlon(ne), height, 0.2, []
            )
            sample = measure(self.view, target, point, 0)
            np.testing.assert_allclose(sample.chart, sample.measured * 1.05, atol=1e-5)
            with self.assertRaises(Unavailable):
                measure(self.view, replace(target, height=-self.view.eye[2]), point, 0)

    def test_duplicate_peaks_and_blank(self):
        crop, anchor = patch("L1")
        patches = template(crop, [0, 0, 35, 45], anchor)
        img = np.zeros((180, 180, 3), np.uint8)
        center = np.array([90, 90])
        self.assertEqual(match(img, patches, center, 85)[1], "weak")
        img[50:95, 20:55] = crop
        found, _ = match(img, patches, center, 85)
        np.testing.assert_allclose(found[0], [37, 62])
        img[50:95, 120:155] = crop
        self.assertEqual(match(img, patches, center, 85)[1], "ambiguous")

    def test_catalog_requires_verified_coordinate_and_explicit_end(self):
        make(self.demo, seconds=0)
        doc = json.loads(self.chart.read_text())
        item = doc["features"][1]
        item["geometry"] = dict(type="LineString", coordinates=[[129, 35], [128, 34]])
        self.chart.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            catalog(self.chart)
        item["properties"]["end"] = "last"
        self.chart.write_text(json.dumps(doc))
        self.assertEqual(catalog(self.chart)[0]["B1"].lat, 34)
        item["properties"]["verified"] = False
        self.chart.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            catalog(self.chart)

    def samples(self):
        return [
            Sample(
                t,
                str(e),
                np.array([40, e - t]),
                np.array([40, e - t]) * 1.05 + [2, -1],
                0.2,
                np.array([t, 0, 0]),
            )
            for t in np.arange(0, 6.1, 0.5)
            for e in (-14, 12, 24)
        ]

    def test_validation_excludes_corrupt_late_observations(self):
        samples = self.samples()
        active = np.array([0.0, 0.0, 1.0])
        decision = fit(samples, active, 1)
        self.assertEqual(decision["status"], "accepted")
        np.testing.assert_allclose(decision["proposal"], [2, -1, 1.05])
        self.assertLessEqual(np.linalg.norm(decision["next"][:2]), 1.000001)
        for s in samples:
            if s.t >= 4 and s.name == "12":
                s.chart += np.array([2.0, 7.0])
        decision = fit(samples, active, 1)
        self.assertEqual(decision["status"], "inconsistent_landmark")
        np.testing.assert_allclose(decision["proposal"], [2, -1, 1.05])
        self.assertNotIn("next", decision)

    def test_observability_and_bounds(self):
        samples = self.samples()
        initial = np.array([0.0, 0.0, 1.0])
        self.assertEqual(
            fit(samples[::3], initial, 1)["status"], "insufficient_support"
        )
        static = [replace(s, origin=np.zeros(3)) for s in samples]
        self.assertEqual(fit(static, initial, 1)["status"], "insufficient_motion")
        narrow = [replace(s, chart=np.array([40, 5])) for s in samples]
        self.assertEqual(fit(narrow, initial, 1)["status"], "poor_geometry")
        wrong = [replace(s, chart=s.chart + 20) for s in samples]
        self.assertEqual(fit(wrong, initial, 1)["status"], "outside_limits")

    def test_tracking_timeout_no_fix_and_shared_pixel(self):
        make(self.demo, seconds=0)
        tracker = Tracker(self.chart, None, self.path, "bow", self.cfg, self.cam)
        self.addCleanup(tracker.finish)
        lat, lon = self.view.local.latlon(np.array([40, 19]))
        target = replace(tracker.marks["L1"], lat=lat, lon=lon)
        tracker.marks = {"X": target, "Y": target}
        u, v = np.rint(self.view.marker(lat, lon, target.height)).astype(int)
        frame = np.zeros((360, 640, 3), np.uint8)
        frame[v - 12 : v + 33, u - 17 : u + 18] = patch("L1")[0]
        rows, samples = tracker.detect(frame, self.view, 0)
        self.assertEqual(rows["X"]["status"], "conflict")
        self.assertFalse(samples)
        tracker.active[:2] = [2, 1]
        tracker.last_support = 0
        pose, _ = tracker.process(frame, 1, 2.1, self.pose)
        self.assertEqual(pose, self.pose)
        tracker.active[:] = [1, 2, 1.07]
        tracker.missing(2, 2.3, "no_fix")
        np.testing.assert_allclose(tracker.active, [0, 0, self.cfg.range_scale])

    def test_video_recovery_persistence_and_independent_score(self):
        make(self.demo, seconds=22)
        p = self.demo
        profile = self.path / "learned.json"
        out = self.path / "replay"
        replay(
            p / "input.mp4",
            p / "sensor.csv",
            p / "plan.csv",
            p / "camera.yaml",
            out,
            landmarks=self.chart,
            landmark_profile=profile,
        )
        scores = check(out, p / "truth.csv", first=80)
        for field in ("position_m", "range_m"):
            self.assertGreater(scores[field]["raw"]["median"], 2)
            self.assertLess(scores[field]["corrected"]["median"], 0.65)
        cfg = Settings.load(p / "camera.yaml")
        cam = cfg.camera(640, 360)
        with self.assertRaises(ValueError):
            Tracker(self.chart, profile, self.path, "stern", cfg, cam)
        tracker = Tracker(self.chart, profile, self.path, "bow", cfg, cam)
        self.addCleanup(tracker.finish)
        np.testing.assert_allclose(tracker.active, [0, 0, SCALE], atol=0.015)

    def test_extract_multiple_viewpoints_from_clicks(self):
        from occnet.landmarks.catalog import references

        make(self.demo, seconds=1)
        doc = json.loads(self.chart.read_text())
        doc["features"] = doc["features"][1:2]
        del doc["features"][0]["properties"]["templates"]
        self.chart.write_text(json.dumps(doc))
        clicks = self.path / "clicks.csv"
        clicks.write_text("frame,id,u,v\n0,B1,377,245\n4,B1,373,250\n")
        output = references(
            self.demo / "input.mp4", self.chart, clicks, self.path / "local", 28
        )
        items, _ = catalog(output)
        self.assertEqual(len(items["B1"].templates), 14)
