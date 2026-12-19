"""Reproduce full CANOE replay checks and short, controlled visibility trials."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from destination_trial import analyze
from occnet.bev.canoe import Calculation, samples
from occnet.bev.foreground import Scene, RailTracker
from occnet.bev.realtime import predict, predict_buoys, surface_summary
from occnet.bev.surface import proposals
from occnet.farms.detect import Detector


def report(rows):
    return dict(
        frames=len(rows),
        routes=sum(bool(r["pixels"]) for r in rows),
        visibility=dict(Counter(r["visibility"] for r in rows)),
        **surface_summary(rows),
    )


def stress(folder, model):
    # Re-run both networks on each modified input. No labels or cached
    # detections are copied from the undisturbed exposures.
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    scene, detector = Scene(model), Detector()
    readings = samples(folder)
    variants = {
        "original": lambda x: x,
        "dim": lambda x: cv2.convertScaleAbs(x, alpha=0.40),
        "haze": lambda x: cv2.convertScaleAbs(x, alpha=0.23, beta=135),
        "blur": lambda x: cv2.GaussianBlur(x, (41, 41), 10),
        "glare": lambda x: cv2.convertScaleAbs(x, alpha=1.6, beta=162),
    }
    cap = cv2.VideoCapture(str(folder / "cam.mp4"))
    rows = {name: [] for name in variants}
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            for start in (96, 236, 386):
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                calculators = {
                    name: Calculation(readings[0], readings[-1].position)
                    for name in variants
                }
                for i in range(start, start + 12):
                    ok, im = cap.read()
                    if not ok:
                        raise ValueError(f"Missing frame {i}")
                    for name, transform in variants.items():
                        frame = transform(im)
                        maps, buoys = predict(executor, scene, detector, frame)
                        info, _ = calculators[name].update(
                            i, readings[i], frame, maps, buoys
                        )
                        rows[name].append(info)
    finally:
        cap.release()
    return rows


def labelled_points(root, model):
    """Count raw centres inside expanded buoy boxes, not object recall."""
    torch.set_num_threads(2)
    scene = Scene(model)
    detector = Detector()
    paths = [
        p
        for p in sorted((root / "labels/test").glob("*.txt"))
        if any(line.startswith("0 ") for line in p.read_text().splitlines())
    ][::10]
    counter = Counter()
    for p in paths:
        im = cv2.imread(str(root / "images/test" / (p.stem + ".jpg")))
        small = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
        maps = cv2.resize(scene.predict(im), (640, 360))
        _, hidden = RailTracker().update(maps, 0, im)
        points = predict_buoys(detector, im)
        cand, status = proposals(small, maps, hidden, points)
        hits = set()
        for line in p.read_text().splitlines():
            if not line.startswith("0 "):
                continue
            xy = np.array(line.split()[1:], float).reshape(-1, 2) * [640, 360]
            a = xy.min(0) - 2
            b = xy.max(0) + 2
            for j, (x, y) in enumerate(points):
                if a[0] <= x <= b[0] and a[1] <= y <= b[1]:
                    hits.add(j)
        board = {c.buoy for c in cand if c.buoy is not None}
        width = {c.buoy for c in cand if c.buoy is not None and c.measured}
        counter.update(
            dict(
                frames=1,
                hits=len(hits),
                water=len(hits & board),
                width=len(hits & width),
                frames_with_width=int(bool(hits & width)),
                total=len(points),
                passed=len(board),
                visible=int(status == "ok"),
            )
        )
    return dict(counter)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("out/destination-trial"))
    parser.add_argument("--model", type=Path, default=Path("out/upernet-convnext-tiny"))
    parser.add_argument("--out", type=Path, default=Path("out/surface-trial"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--labelled",
        type=Path,
        help="Check point retention on every tenth buoy-positive still",
    )
    mode.add_argument(
        "--stress",
        action="store_true",
        help="Re-run inference on visibility variants instead of the complete cached sequence",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.labelled:
        results = labelled_points(args.labelled, args.model)
        print(results)
        (args.out / "labelled.json").write_text(json.dumps(results, indent=2))
        return
    groups = (
        stress(args.folder, args.model)
        if args.stress
        else {"cached": analyze(args.folder)}
    )
    for name, rows in groups.items():
        with (args.out / f"{name}.jsonl").open("w") as fp:
            for r in rows:
                fp.write(json.dumps(r, allow_nan=False) + "\n")
        summary = report(rows)
        print(name, summary)
        (args.out / f"{name}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
