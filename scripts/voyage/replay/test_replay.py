"""Small synthetic fixtures only. No private voyage, model or network required."""

import struct
import unittest

import numpy as np

from scripts.voyage.replay import align, quantum, serve


class ReplayTest(unittest.TestCase):
    def test_rotation_and_packet_validation(self):
        payload = bytes([1, 92, 3, 8])
        head = struct.pack("<II6H", 0x280003, 0, 4, 250, 0, 4, 126, len(payload))
        self.assertEqual(
            quantum.spoke(head + payload), (1, 250, 4, bytes([1, 8, 8, 8]))
        )
        self.assertIsNone(quantum.spoke(head + payload[:-1]))
        self.assertIsNone(quantum.spoke(head + bytes([1, 92, 6, 8])))
        status = bytearray(228)
        status[:5] = bytes([2, 0, 40, 0, 1])
        struct.pack_into("<I", status, 148, 1000)
        self.assertAlmostEqual(quantum.report(status), 1852)
        self.assertIsNone(quantum.report(status[:145]))

    def test_bearing_wrap_and_flat_background(self):
        t = np.arange(700)
        angle = np.cumsum(np.random.default_rng(12).normal(0, 3, len(t)))
        samples = np.column_stack((t, t, t, angle % 360))
        flow = np.diff(angle[120:520])
        result = align.estimate(t[180:580], flow, samples)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["shift"], -60)
        self.assertIsNone(align.estimate(t[180:580], flow * 0, samples))

    def test_video_seeking(self):
        self.assertEqual(serve.byte_range("bytes=-10", 100), (90, 99))
        self.assertEqual(serve.byte_range("bytes=80-150", 100), (80, 99))
        with self.assertRaises(ValueError):
            serve.byte_range("bytes=100-", 100)


class LocalReviewTest(unittest.TestCase):
    def test_island_and_mainland_are_not_water(self):
        from scripts.voyage.replay.osm_coast import geom, water_faces

        bounds = geom.box(0, 0, 10, 10)
        mainland = geom.LineString([(0, 2), (10, 2)])
        island = geom.LineString([(3, 4), (3, 5), (4, 5), (4, 4), (3, 4)])
        (water,) = water_faces(bounds, [mainland, island])
        self.assertTrue(water.contains(geom.Point(5, 6)))
        self.assertFalse(water.contains(geom.Point(3.5, 4.5)))
        self.assertFalse(water.contains(geom.Point(1, 1)))
        with self.assertRaises(ValueError):
            water_faces(bounds, [mainland, geom.LineString([(3, 4), (3, 5)])])
        with self.assertRaises(ValueError):
            water_faces(bounds, [mainland, geom.reverse(island)])

    def test_refuse_misaligned_samples(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.voyage.replay.review import samples

        with TemporaryDirectory() as root:
            folder = Path(root) / "data"
            folder.mkdir()
            (folder / "farmnet-0.json").write_text("[[0,[[12,34,0.7,0.3]]]]")
            dest = Path(root) / "results"
            dest.mkdir()
            (dest / "sensor-pts.csv").write_text(
                "clip,frame,pts_s,unix,corrected_radar_hits\n1,0,0,100,0\n"
            )
            clip = dict(start=100, end=101, frames=20)
            self.assertEqual(samples(folder, {"clips": [clip]})[0][0][2], 0)
            clip["start"] = 99.9
            with self.assertRaises(ValueError):
                samples(folder, {"clips": [clip]})

    def test_horizon_fit_and_limited_hold(self):
        from scripts.voyage.replay.horizon import Filter, estimate

        frame = np.zeros((270, 480, 3), np.uint8)
        self.assertIsNone(estimate(frame))
        y, x = np.indices((270, 480))
        frame[y >= 150 + (x - 240) * 0.05] = 160
        boundary, angle, _ = estimate(frame)
        self.assertAlmostEqual(boundary, 300, delta=3)
        self.assertAlmostEqual(angle, 2.86, delta=0.5)
        f = Filter()
        self.assertEqual(f.step(0, (300, 2, 0.8))[-1], "fit")
        self.assertIsNone(f.step(0.5, (355, 3, 0.9)))
        self.assertEqual(f.step(1, (354, 3, 0.9))[0], 354)
        self.assertEqual(f.step(1.5, None)[-1], "held")
        self.assertIsNone(f.step(2.2, None))

    def test_import_ship_frames(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.voyage.replay.review import attach
        import json

        s = dict(clips=[dict(name="clip", start=100)], inputs={"clip": "test"})
        with TemporaryDirectory() as root:
            folder = Path(root) / "data"
            folder.mkdir()
            (folder / "session.json").write_text(json.dumps(s))
            (folder / "horizon-0.json").write_text(
                json.dumps(dict(name="clip", frames=[[0, [320, 1, 0.7, "fit"]]]))
            )
            b = [2, 0.85, 33, 150, 50, 170]
            video = folder / "vision-0.json"
            video.write_text(
                json.dumps(dict(name="clip", start=100, frames=[[0, [b], 14]]))
            )
            rows = [[[0, [], 0]]]
            self.assertTrue(attach(rows, s, folder, Path(root)))
            self.assertEqual(rows[0][0][3][0], 320)
            self.assertEqual(rows[0][0][4], [b])
            with self.assertRaises(ValueError):
                attach([[[0.2, [], 0]]], s, folder, Path(root))
            video.write_text(
                json.dumps(dict(name="clip", start=100, frames=[[0.5, [b], 14]]))
            )
            with self.assertRaises(ValueError):
                attach([[[0, [], 0]]], s, folder, Path(root))

    def test_csv_boxes_grouped_by_original_frame(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.voyage.replay.review import attach

        s = dict(clips=[dict(start=100, name="clip")])
        with TemporaryDirectory() as root:
            f = Path(root) / "Fusion.csv"
            h = [""] * 37
            h[14:20] = ["모델후보", "신뢰도", "왼쪽px", "위px", "오른쪽px", "아래px"]
            r = [""] * 37
            r[:4] = ["1", "0", "0", "1970-01-01T00:01:40+00:00"]
            r[14:20] = ["buoy", "0.8", "20", "10", "50", "30"]
            r[25] = "좌현 후보"
            f.write_text(",".join(h) + "\n" + ",".join(r) + "\n" + ",".join(r) + "\n")
            rows = [[[0, [], 0]]]
            attach(rows, s, Path(root), f)
            self.assertEqual(len(rows[0][0][4]), 2)
            self.assertEqual(rows[0][0][5], "좌현 후보")
            with self.assertRaises(ValueError):
                attach([[[0, [], 0], [0.5, [], 0]]], s, Path(root), f)

    def test_online_tiles_are_opt_in_and_limited_to_map_hosts(self):
        offline = serve.replay_policy()
        online = serve.replay_policy(True)
        self.assertNotIn("https:", offline)
        directives = {k: set(v) for k, *v in (x.split() for x in online.split(";"))}
        self.assertEqual(
            directives["connect-src"],
            {
                "'self'",
                "https://tile.openstreetmap.org",
                "https://tiles.openseamap.org/seamark/",
            },
        )
        self.assertEqual(directives["default-src"], {"'self'"})
        self.assertEqual(directives["frame-ancestors"], {"'none'"})
