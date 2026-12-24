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
