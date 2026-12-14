"""Evaluate on a held-out split. Empty labels are not proof of empty water."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from occnet.farms.detect import Detector
from occnet.farms.fusion import CORE_CONTEXT, Limits
from train_farms import examples, read


def evaluate(args):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net = Detector(args.weights, min(args.thresholds))
    files = examples(args.data, args.split, args.count, 17)
    # At most one association per label within four pixels, at width 640.
    results = {
        q: dict(
            matched=0,
            predictions=0,
            labels=0,
            explicit_detected=0,
            explicit=0,
            empty_flagged=0,
            empty=0,
            dense_detected=0,
            dense=0,
        )
        for q in args.thresholds
    }
    for path in files:
        image, targets, _, farm, points = read(args.data, path)
        contacts = sorted(net.predict(image), key=lambda c: -c.score)
        if points:
            tree = cKDTree(2 * np.array(points) + 1)
        for q, r in results.items():
            selected = [p for p in contacts if p.score >= q]
            # A 2-D proxy only. Final boundaries require metric geometry and poses.
            clustered = (
                sum(p.context >= CORE_CONTEXT for p in selected)
                >= Limits().min_contacts
            )
            if farm:
                r["explicit"] += 1
                r["explicit_detected"] += int(clustered)
            if len(points) >= 15:
                r["dense"] += 1
                r["dense_detected"] += int(clustered)
            if not points and not farm and not targets[1].any():
                r["empty"] += 1
                r["empty_flagged"] += int(clustered)
            if not points or farm:
                continue
            r["predictions"] += len(selected)
            r["labels"] += len(points)
            if selected:
                dist, idx = tree.query([[p.u, p.v] for p in selected])
                r["matched"] += len(set(idx[dist <= 4]))
    print(
        json.dumps(dict(split=args.split, frames=len(files), scores=results), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/buoy_routes"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--count", type=int, default=0)
    p.add_argument(
        "--thresholds", nargs="+", type=float, default=[0.30, 0.35, 0.4, 0.45, 0.50]
    )
    evaluate(p.parse_args())
