"""Offline tests. Coordinates and pixels are synthetic, not a chart."""

import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from occnet.geometry import FISHEYE
from occnet.route.cli import pick, save_messages
from occnet.route.navigation import (
    Pose,
    Timeline,
    Unavailable,
    ecef,
    read_route,
    timestamp,
)
from occnet.route.projection import Settings, View
from occnet.route.replay import replay

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from route_demo import ll, make


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = Settings(height_m=2, hfov_deg=90)

    def timeline(self, rows):
        src = self.root / "gateway.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return Timeline(src, self.cfg)

    @staticmethod
    def rows():
        return [
            dict(
                timestamp=i,
                lat=0,
                lon=0,
                ref="True",
                heading_deg=a,
                pitch_deg=2 * i,
                roll_deg=-2 * i,
            )
            for i, a in enumerate((359, 1, 3))
        ]

    def test_asynchronous_and_magnetic(self):
        rows = [dict(timestamp=0, type="variation", var_deg=-5)]
        for t in (0, 1, 2):
            rows.extend(
                [
                    dict(type="position", timestamp=t, lat=1e-5 * t, lon=0),
                    dict(
                        type="heading",
                        timestamp=t + 0.1,
                        heading_deg=4 + 2 * t,
                        ref="Magnetic",
                    ),
                    dict(
                        type="attitude",
                        timestamp=t + 0.2,
                        pitch_deg=2 * t,
                        roll_deg=-2 * t,
                    ),
                ]
            )
        timeline = self.timeline(rows)
        pose = timeline.pose(0.6)
        self.assertAlmostEqual(pose.heading, 0)
        self.assertAlmostEqual(pose.pitch, 0.8)
        self.assertAlmostEqual(pose.lat, 6e-6)
        with self.assertRaisesRegex(Unavailable, "missing_variation"):
            self.timeline(rows[1:]).pose(0.6)
        with self.assertRaisesRegex(Unavailable, "outside"):
            timeline.pose(2.5)

    def test_faults(self):
        for key, value, reason in [
            ("lat", 1, "jump_position"),
            ("heading_deg", 180, "jump_heading"),
            ("roll_deg", 100, "jump_roll"),
        ]:
            rows = self.rows()
            rows[1][key] = value
            timeline = self.timeline(rows)
            for t in (0.5, 1, 1.5):
                with self.assertRaisesRegex(Unavailable, reason):
                    timeline.pose(t)
        rows = self.rows()
        rows[1]["fix"] = "no fix"
        rows[0]["fix"] = rows[2]["fix"] = "GNSS fix"
        with self.assertRaisesRegex(Unavailable, "no_fix"):
            self.timeline(rows).pose(1)
        with self.assertRaisesRegex(Unavailable, "gap_position"):
            self.timeline(self.rows()[::2]).pose(1)

    def test_csv_and_time(self):
        src = self.root / "combined.csv"
        src.write_text(
            "timestamp,lat,lon,heading_deg,ref,pitch_deg,roll_deg\n"
            "2026-12-14T09:00:00+09:00,0,179.99999,359,True,0,0\n"
            "2026-12-14T00:00:01Z,0,-179.99999,1,True,2,4\n"
        )
        pose = Timeline(src, self.cfg).pose(timestamp("2026-12-14T00:00:00.500Z"))
        self.assertAlmostEqual(pose.heading, 0)
        self.assertAlmostEqual(abs(pose.lon), 180)
        self.assertEqual(pose.roll, 2)
        with self.assertRaises(ValueError):
            timestamp("2026-12-14T00:00:00")

    def test_source_selection_and_recording(self):
        stream = io.BytesIO(
            b'{"type":"position","lat":1,"lon":2}\n{"type":"unknown"}\ninvalid\n'
        )
        out = io.StringIO()
        save_messages(stream, out)
        self.assertGreater(json.loads(out.getvalue())["timestamp"], 0)
        rows = self.rows() + [
            dict(type="position", timestamp=1, src=i, lat=0, lon=0) for i in [1, 2]
        ]
        with self.assertRaisesRegex(ValueError, "Select one"):
            self.timeline(rows)
        self.cfg.sources = {"position": 1}
        self.timeline(rows).pose(1)

    def test_camera_pose_and_contact(self):
        cam = self.cfg.camera(640, 360)
        # Facing east, 1 m forward and 1 m to starboard of the antenna.
        self.cfg.offset_frd_m = (1, 1, 0)
        view = View(Pose(0, 0, 90, 0, 0), cam, self.cfg)
        np.testing.assert_allclose(view.marker(*ll(-2, 21), 0), [336, 212], atol=1e-6)
        self.assertTrue(np.isnan(view.marker(*ll(0, -20), 0)).all())
        with self.assertRaisesRegex(Unavailable, "above_horizon"):
            view.water_point(320, 170)
        with self.assertRaisesRegex(Unavailable, "beyond_range"):
            view.water_point(320, 181)
        self.cfg.yaw_deg = 7
        self.cfg.roll_deg = 2
        for fisheye in [False, True]:
            if fisheye:
                cam.model = FISHEYE
                cam.dist = np.zeros(4)
            view = View(Pose(0, 0, 12, -4, 9), cam, self.cfg)
            xy = view.marker(*ll(20, 10), 0)
            lat, lon, _ = view.water_point(*xy)
            np.testing.assert_allclose((lat, lon), ll(20, 10), atol=1e-9)

    def test_gpx_and_finite_leg(self):
        path = self.root / "route.gpx"
        path.write_text(
            '<gpx xmlns="http://www.topografix.com/GPX/1/1"><rte>'
            '<rtept lat="0.0001" lon="0"/><rtept lat="0.0002" lon="0"/></rte></gpx>'
        )
        points = read_route(path)
        view = View(Pose(0, 0, 180, 0, 0), self.cfg.camera(640, 360), self.cfg)
        leg, xte, distance, paths = view.plan(ecef(points))
        self.assertEqual(leg, 1)
        self.assertAlmostEqual(xte, 0)
        self.assertAlmostEqual(distance, 11.0574, places=3)
        self.assertFalse(paths)
        path.write_text("<gpx><trk/></gpx>")
        with self.assertRaises(ValueError):
            read_route(path)

    def test_video_replay(self):
        d = self.root / "demo"
        make(d, frames=100)
        out = d / "render"
        args = (
            d / "input.mp4",
            d / "gateway.jsonl",
            d / "plan.csv",
            d / "camera.yaml",
            out,
        )
        result = replay(*args, marks=d / "marks.csv", sightings=d / "contacts.csv")
        self.assertEqual(result["status"], {"visible": 84, "gap_pitch": 16})
        self.assertAlmostEqual(result["distance_to_plan_m"]["median"], 2)
        self.assertAlmostEqual(result["reprojection_px"]["p95"], 5)
        self.assertEqual(result["reprojection_px"]["n"], 8)
        self.assertEqual(result["rejected_contacts"], {"gap_pitch": 2})
        features = json.loads((out / "observations.geojson").read_text())["features"]
        self.assertEqual(len(features), 8)
        for f in features:
            np.testing.assert_allclose(
                f["geometry"]["coordinates"], ll(32, -4)[::-1], atol=1e-8
            )
        cap = cv2.VideoCapture(str(out / "overlay.mp4"))
        self.addCleanup(cap.release)
        self.assertTrue(cap.isOpened())
        self.assertEqual(sum(1 for _ in iter(cap.grab, False)), 100)
        with self.assertRaises(FileExistsError):
            replay(*args)

    def test_landmark_clicks(self):
        d = self.root / "demo"
        make(d, frames=4)

        def click(title, callback):
            callback(cv2.EVENT_LBUTTONDOWN, 300, 201, None, None)

        with patch.multiple(
            cv2,
            namedWindow=lambda _: None,
            imshow=lambda *args: None,
            setMouseCallback=click,
            waitKey=lambda _: 13,
            destroyWindow=lambda _: None,
        ):
            output = d / "clicked.csv"
            for i in (0, 3):
                pick(d / "input.mp4", i, "post", output, 1, 2, 0)
            with output.open() as stream:
                data = list(csv.DictReader(stream))
            self.assertEqual([row["frame"] for row in data], ["0", "3"])
            self.assertEqual(data[1]["u"], "300.0")

    def test_frame_table_offset(self):
        d = self.root / "demo"
        make(d, frames=4)
        times = d / "times.csv"
        times.write_text("frame,timestamp\n0,10\n1,10.025\n2,10.075\n3,10.125\n")
        result = replay(
            d / "input.mp4",
            d / "gateway.jsonl",
            d / "plan.csv",
            d / "camera.yaml",
            d / "out",
            frame_times=times,
            offset_s=-10,
        )
        self.assertIsNone(result["reprojection_px"])
        with (d / "out/frames.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertAlmostEqual(float(rows[1]["timestamp"]), 0.025)
        self.assertAlmostEqual(float(rows[1]["lat"]), ll(0.05, 0)[0])


if __name__ == "__main__":
    unittest.main()
