"""Online CANOE replay without a model download or recorded route."""

from types import SimpleNamespace
import base64
import threading
import cv2
import unittest
from unittest.mock import Mock, patch

import numpy as np

from occnet.bev.canoe import (
    BUOY,
    CONFLICT,
    RAIL,
    SKY,
    UNCERTAIN,
    VESSEL,
    WATER,
    Calculation,
    Reading,
    classify,
)
from occnet.bev.realtime import Latest, Replay, produce, summary, infer, pack
from occnet.route.navigation import Pose
from occnet.route.projection import Settings, View


class CanoeTest(unittest.TestCase):
    def test_clock_and_skipping_keep_pose_paired(self):
        readings = [SimpleNamespace(utc_us=t) for t in [100, 100110, 200080]]
        cap = Mock()
        cap.read.side_effect = [
            (True, SimpleNamespace(shape=(1152, 2048, 3), n=i)) for i in range(3)
        ]
        latest = Latest()
        stop = Mock()
        stop.wait.return_value = False
        with patch("occnet.bev.realtime.time.monotonic", return_value=10):
            produce(cap, readings, 10, stop, latest)
        np.testing.assert_allclose(
            [c.args[0] for c in stop.wait.call_args_list], [0, 0.10001, 0.19998]
        )
        [(i, pose, img, due, _, _)] = list(latest)
        self.assertIs(pose, readings[i])
        self.assertEqual(i, 2)
        self.assertEqual(img.n, i)
        self.assertAlmostEqual(due, 10.19998)

    def test_failed_decode_propagates(self):
        cap = Mock()
        cap.read.return_value = (False, None)
        channel = Latest()
        produce(cap, [SimpleNamespace(utc_us=0)], 0, threading.Event(), channel)
        with self.assertRaisesRegex(ValueError, "프레임 0"):
            list(channel)

    def test_abort_releases_exclusive_replay(self):
        replay = Replay.__new__(Replay)
        replay.lock = threading.Lock()
        with self.assertRaises(ValueError):
            next(replay.stream(lambda: False))
        stream = replay.stream(lambda: True)
        self.assertEqual(next(stream)["type"], "loading")
        with self.assertRaises(ValueError):
            next(replay.stream(lambda: True))
        stream.close()
        self.assertFalse(replay.lock.locked())

    def test_labels_explain_exact_input_exclusions(self):
        maps = np.zeros((30, 60, 4), np.uint8)
        maps[:, :, 0] = 220
        maps[1, 1, 0] = 219
        maps[1, 2, 1] = 48
        maps[1, 3, :3] = [0, 0, 200]
        own = np.zeros(maps.shape[:2], bool)
        hidden = own.copy()
        own[21, 4] = hidden[21, 4] = True
        result = classify(maps, own, hidden, [(4, 21), (30, 21)])
        self.assertEqual(result[1, :4].tolist(), [WATER, UNCERTAIN, VESSEL, SKY])
        self.assertEqual(result[21, 4], RAIL)
        self.assertEqual(result[21, 5], WATER)
        self.assertEqual(result[21, 38], BUOY)
        self.assertEqual(result[21, 39], WATER)

    def test_only_overlap_with_straight_strip_is_highlighted(self):
        cfg = Settings(height_m=1, hfov_deg=95)
        pose = Pose(35, 129, 0, 0, 0)
        view = View(pose, cfg.camera(640, 360), cfg)
        goal = view.local.latlon(np.array([30.0, 0.0]))
        reading = Reading(500000, pose, view, np.zeros(2))
        calc = Calculation(reading, goal)
        maps = np.zeros((360, 640, 4), np.uint8)
        maps[:, :, 0] = 255
        maps[210, [10, 320], 0] = 219
        info, labels = calc.update(0, reading, None, maps, [])
        self.assertEqual(labels[210, 10], UNCERTAIN)
        self.assertEqual(labels[210, 320], UNCERTAIN | CONFLICT)
        self.assertEqual(info["conflicts"][UNCERTAIN], 1)
        self.assertEqual(info["t_s"], 0)
        self.assertTrue(info["pixels"])

    def test_inference_preserves_identity_and_reports_failure(self):
        frames, results = Latest(), Latest()
        reading, im = object(), object()
        frames.put((17, reading, im, 3, 4, 5))
        frames.finish()
        with patch(
            "occnet.bev.realtime.predict", return_value=("maps", "buoys")
        ) as prediction:
            infer(frames, results, threading.Event(), None, None, None)
            prediction.assert_called_once_with(None, None, None, im)
        [packet] = list(results)
        self.assertEqual(packet[:6], (17, reading, im, 3, 4, 5))
        self.assertEqual(packet[7:9], ("maps", "buoys"))
        frames, results = Latest(), Latest()
        frames.put((18, reading, im, 3, 4, 5))
        frames.finish()
        with patch("occnet.bev.realtime.predict", side_effect=ValueError("failure")):
            infer(frames, results, threading.Event(), None, None, None)
        with self.assertRaisesRegex(ValueError, "failure"):
            list(results)

    def test_probe_scores_survive_lossless_transport(self):
        bgr = np.array([[[0, 219, UNCERTAIN], [48, 10, VESSEL | CONFLICT]]], np.uint8)
        data = np.frombuffer(base64.b64decode(pack(".png", bgr)), np.uint8)
        np.testing.assert_array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR), bgr)

    def test_timings_include_skips(self):
        rows = [
            dict(
                pixels=[1],
                detour=False,
                decode_ms=1,
                wait_ms=1,
                ai_ms=50,
                route_ms=3,
                pack_ms=2,
                server_ms=v,
            )
            for v in [60, 100]
        ]
        report = summary(rows, 4, 0.4)
        self.assertEqual(report["fps"], 5)
        self.assertEqual(report["skipped"], 2)
        self.assertEqual(report["timing"]["server_ms"]["p95"], 98)
