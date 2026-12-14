"""Independent viewpoint tests, without a physical camera or boat."""

from dataclasses import replace
from pathlib import Path
import json
import time
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from occnet.farms.detect import Contact
from occnet.farms.fusion import FarmMap, Limits, project_contacts, triangles
from occnet.farms.mapper import Mapper
from occnet.farms.stream import Receiver, live_frames
from occnet.route.navigation import Pose, Unavailable, Local, ecef
from occnet.route.projection import Settings, View

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from farm_demo import make


class FakeDetector:
    threshold = 0.35
    sha256 = "fixture"

    def __init__(self, points):
        self.points = points

    def predict(self, image):
        return self.points


class FarmTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(height_m=3, hfov_deg=80)
        self.cam = self.cfg.camera(640, 360)
        self.origin = Local(35, 129)
        self.limits = Limits()
        self.m = FarmMap()
        self.grid = np.array([(n, e) for n in (20, 25, 30) for e in (-5, 0, 5)])

    def view(self, east):
        return View(
            Pose(*self.origin.latlon(np.array([0, east])), 0, 0, 0), self.cam, self.cfg
        )

    def points(self, grid):
        return [
            dict(zip(("lat", "lon"), self.origin.latlon(p)), context=0.9) for p in grid
        ]

    def observe(self, t, east, grid=None, name="bow"):
        return self.m.observe(
            t, name, self.view(east), self.points(self.grid if grid is None else grid)
        )

    def layers(self):
        return self.m.layers(np.zeros(2))

    def test_baseline_and_expiry(self):
        self.assertTrue(self.observe(0, 0))
        self.assertFalse(self.observe(1, 0))
        self.assertFalse(self.observe(2, 1, name="mast"))
        self.assertFalse(self.layers()[2].any())
        self.assertTrue(self.observe(3, 6))
        self.assertTrue(self.observe(4, 12))
        self.assertTrue(self.layers()[2].any())
        self.m.expire(122.5)
        self.assertFalse(self.layers()[2].any())
        self.m.expire(125)
        self.assertFalse(self.m.samples)
        with self.assertRaises(ValueError):
            self.m.expire(124)

    def test_revisiting_refreshes_only_visible_cells(self):
        self.observe(0, 0, np.vstack([self.grid, self.grid + [0, 40]]))
        self.assertFalse(self.observe(100, 0))
        self.m.expire(121)
        low, votes, _ = self.layers()
        self.assertEqual(votes[tuple([25, 0] - low)], 1)
        self.assertEqual(votes[tuple([25, 40] - low)], 0)

    def test_camera_worker_shutdown(self):
        with patch("occnet.capture.open_source") as source:

            def read():
                time.sleep(0.005)
                return np.zeros((16, 16, 3), np.uint8)

            source.return_value.read.side_effect = read
            stream = live_frames(Receiver(self.cfg), 0, "bow", 4, 0.05, 0)
            try:
                self.assertEqual(next(stream)[0].shape, (16, 16, 3))
            finally:
                stream.close()
            source.return_value.release.assert_called_once()

    def test_bundled_model_end_to_end(self):
        from typer.testing import CliRunner
        from occnet.cli import app

        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder) / "inputs"
            make(d)
            out = Path(folder) / "outputs"
            result = CliRunner().invoke(
                app,
                [
                    "farms",
                    "map",
                    "--video",
                    str(d / "input.mp4"),
                    "--log",
                    str(d / "sensor.csv"),
                    "--config",
                    str(d / "camera.yaml"),
                    "--rate",
                    "5",
                    "-o",
                    str(out),
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["aligned"], 61)
            state = json.loads((out / "farms.geojson").read_text())
            self.assertGreaterEqual(state["views"], 3)
            repeated = [
                f["properties"]
                for f in state["features"]
                if f["properties"]["support"] == "multi_view"
            ]
            self.assertTrue(repeated)
            best = max(repeated, key=lambda r: r["area_cells_m2"])
            center = Local(0, 0).ne(ecef(best["center_lonlat"][::-1]))
            self.assertLess(np.linalg.norm(center - [32, 0]), 6)

    def test_consensus_cuts_single_outlier(self):
        self.observe(0, 0, np.vstack((self.grid, [25, 14])))
        self.observe(1, 6)
        self.observe(2, 12)
        low, votes, repeat = self.layers()
        self.assertEqual(votes[tuple([25, 12] - low)], 1)
        self.assertFalse(repeat[tuple([25, 12] - low)])
        features = self.m.features(low, votes, repeat)
        self.assertEqual(len(features), 2)
        known = features[1]["properties"]
        self.assertEqual(known["support"], "multi_view")
        self.assertFalse(known["verified"])
        center = self.origin.ne(ecef(known["center_lonlat"][::-1]))
        np.testing.assert_allclose(center, [25, 0], atol=0.1)
        line = features[1]["geometry"]["coordinates"][0]
        self.assertEqual(line[0], line[-1])
        self.assertEqual(known["min_views"], 3)

    def test_unrelated_clusters_and_degenerate_points(self):
        self.assertFalse(triangles(self.grid, np.zeros(9), self.limits))
        self.assertFalse(
            triangles(np.array([[x, 0] for x in range(9)]), np.ones(9), self.limits)
        )
        self.observe(0, 0, np.vstack([self.grid, self.grid + [0, 40]]))
        low, votes, repeat = self.layers()
        self.assertEqual(votes[tuple([25, 20] - low)], 0)
        self.assertEqual(len(self.m.features(low, votes, repeat)), 2)

    def test_projection_uncertainty_and_rays(self):
        view = self.view(0)
        pixels = view.project(np.array([[25, 4, 0], [110, 5, 0]]))
        raw = [Contact(*p, 0.91, 0.95) for p in pixels] + [Contact(320, 10, 0.9, 0.95)]
        contacts = project_contacts(view, raw, self.limits)
        self.assertEqual(len(contacts), 1)
        contact = contacts[0]
        self.assertAlmostEqual(np.linalg.norm(contact["ray_ned"]), 1)
        np.testing.assert_allclose(
            self.origin.ne(ecef([contact["lat"], contact["lon"]])), [25, 4], atol=1e-5
        )
        self.assertFalse(project_contacts(view, raw, replace(self.limits, range_m=20)))

    def test_unavailable_sensors_no_new_detection(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            image = np.zeros((360, 640, 3), np.uint8)
            receiver = Receiver(self.cfg)
            mapper = Mapper(
                self.cfg,
                FakeDetector([Contact(1, 1, 0.9, 0.9)]),
                self.limits,
                folder,
                "live",
            )
            with (folder / "observations.jsonl").open("wb") as log:
                mapper.process(image, 0, 1, receiver, "cam", log)
            state = json.loads((folder / "farms.geojson").read_text())
            self.assertEqual(state["status"], "waiting_for_sensors")
            self.assertFalse(state["features"])
            mapper.finish()
            self.assertEqual(
                json.loads((folder / "farms.geojson").read_text())["status"], "stopped"
            )

    def test_delayed_variation_and_expired_fix(self):
        receiver = Receiver(self.cfg)
        for t in range(14):
            receiver.append(dict(type="variation", timestamp=t, var_deg=-5 + t / 10))
            receiver.append(
                dict(type="heading", timestamp=t, heading_deg=5, ref="Magnetic")
            )
            receiver.append(dict(type="position", timestamp=t, lat=0, lon=0))
            receiver.append(dict(type="attitude", timestamp=t, pitch_deg=0, roll_deg=0))
            if not t:
                receiver.append(dict(type="gnss", timestamp=t, fix="GNSS fix"))
            if t == 3:
                self.assertAlmostEqual(receiver.pose(1.5).heading, 0.15)
        with self.assertRaisesRegex(Unavailable, "missing_fix"):
            receiver.pose(11.5)

    def test_live_buffer(self):
        rec = Receiver(self.cfg)
        rec.anchor = 100
        rec.rows.extend(
            [
                dict(
                    timestamp=100 + i,
                    lat=0,
                    lon=0,
                    heading_deg=0,
                    ref="True",
                    roll_deg=0,
                    pitch_deg=0,
                )
                for i in (0, 1)
            ]
        )
        self.assertEqual(rec.pose(100.5).heading, 0)
        with self.assertRaises(Unavailable):
            rec.pose(102)
        from occnet.capture import Frame

        with (
            patch("occnet.farms.stream.CameraRig") as rig,
            patch(
                "occnet.farms.stream.time.monotonic",
                side_effect=[0, 0, 0, 0.3, 0.3, 0.6, 0.6],
            ),
        ):
            rig.return_value.__enter__.return_value.read.side_effect = [
                {"bow": Frame(np.zeros((2, 2, 3)), t, i, "bow")}
                for i, t in enumerate([0, 0.3, 0.6])
            ]
            stream = live_frames(rec, 0, "bow", 4, 0.5, 0.03)
            _, index, t, _ = next(stream)
            self.assertEqual(index, 0)
            self.assertEqual(t, 100.03)
            stream.close()


if __name__ == "__main__":
    unittest.main()
