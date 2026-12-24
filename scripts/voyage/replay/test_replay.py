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
