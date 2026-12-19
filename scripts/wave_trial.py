"""Isolate wave responses in the fixed water crops in destination-trial.ko.md.

Camera pose, field of view, water mask and motion are test fixtures.
Counts describe detector behaviour, not safe navigation or ground truth.
"""

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

from occnet.bev.surface import SurfaceTracker
from occnet.bev.material import MaterialModel
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import Settings, View
from occnet.bev.destination import WaterTrack
from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.maneuver import MotionInput


def trial(clip, model):
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 10:
        raise ValueError("Expected a 10 Hz water clip")
    cfg = Settings(height_m=1.0, hfov_deg=90)
    view = View(Pose(35, 129, 0, 0, 0), cfg.camera(640, 360), cfg)
    vis = np.zeros((360, 640, 4), np.uint8)
    vis[185:, 205:480, 0] = 255
    water = vis[:, :, 0] > 0
    tracker = SurfaceTracker(model)
    routes = [WaterTrack(), WaterTrack()]
    goal = ecef(view.local.latlon(np.array([27.0, 0.0])))
    motion = MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
    stats = collections.Counter()
    for frame in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, im = cap.read()
        if not ok or im.shape[:2] != (360, 640):
            raise ValueError(f"Missing or malformed frame {frame}")
        mask, _, meta = tracker.update(view, frame / 10, im, vis, ~water, [])
        stats["frames"] += 1
        stats[meta["visibility"]] += 1
        groups = [g for g in meta["clusters"] if not g["held"]]
        stats["clusters"] += bool(groups)
        stats["motor_high"] += any(g["power"]["risk"] == "high" for g in groups)
        stats["blocked"] += bool(mask.any())
        stats.update(g["material"] for g in groups)
        if meta["visibility"] == "ok":
            for mode, route, polar in zip(
                ["power", "sail"], routes, [None, TEST_POLAR]
            ):
                p = route.update(
                    frame / 10,
                    view,
                    np.zeros(2),
                    goal,
                    ~water | (mask != 0),
                    1.2,
                    2.0,
                    objects=meta["objects"],
                    clusters=meta["clusters"],
                    motion=motion,
                    heading=0,
                    polar=polar,
                )
                stats[mode] += p is not None
    cap.release()
    if not stats["frames"]:
        raise ValueError("Empty trial")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--debris-model", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = MaterialModel(args.debris_model) if args.debris_model else None
    for clip in args.clips:
        print(json.dumps({"clip": str(clip), **trial(clip, model)}), flush=True)
