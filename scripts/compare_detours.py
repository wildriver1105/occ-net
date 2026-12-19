"""Compare the same CANOE samples, preserving the baseline's frame skips."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from occnet.bev.canoe import Calculation, WATER, samples


def compare(folder, baseline):
    video = folder / "cam.mp4"
    cache = folder / "detection"
    data = json.loads((cache / "inference.json").read_text())
    report = json.loads((baseline / "summary.json").read_text())
    if (
        not report["sha256"]
        == data["sha256"]
        == hashlib.sha256(video.read_bytes()).hexdigest()
    ):
        raise ValueError("Video mismatch")
    readings = samples(folder)
    calc = Calculation(readings[0], readings[-1].position)
    previous = -1
    result = Counter()
    methods = Counter()
    gained, lost = [], []
    cap = cv2.VideoCapture(str(video))
    try:
        with (baseline / "frames.jsonl").open() as records:
            for line in records:
                old = json.loads(line)
                i = old["frame"]
                if (
                    not previous < i < len(readings)
                    or old["utc_us"] != readings[i].utc_us
                ):
                    raise ValueError(f"Out-of-order or unsynchronised frame {i}")
                for _ in range(i - previous):
                    if not cap.grab():
                        raise ValueError(f"Missing video frame {i}")
                previous = i
                ok, image = cap.retrieve()
                det = data["frames"][i]
                if not ok or det["frame"] != i or image.shape[:2] != (1152, 2048):
                    raise ValueError(f"Invalid frame {i}")
                maps = cv2.resize(
                    cv2.imread(str(cache / f"{i:05}.png"), -1), (640, 360)
                )
                new, labels = calc.update(i, readings[i], image, maps, det["buoys"])
                if list(new["latlon"]) != old["latlon"]:
                    raise ValueError("Destination mismatch")
                before, after = bool(old["pixels"]), bool(new["pixels"])
                result["processed"] += 1
                result["before"] += before
                result["after"] += after
                methods[new["method"]] += 1
                if before != after:
                    (gained if after else lost).append(i)
                if not after:
                    continue
                a, b = np.array(new["outer"])
                poly = np.floor(np.vstack((a, b[::-1])) * 640 / 2048).astype(np.int32)
                footprint = np.zeros_like(labels)
                cv2.fillPoly(footprint, [poly], 1)
                if np.any(labels[footprint != 0] != WATER):
                    raise ValueError(f"Clearance violation at frame {i}")
    finally:
        cap.release()
    if (
        result["processed"] != report["processed"]
        or result["before"] != report["routes"]
    ):
        raise ValueError("Incomplete baseline")
    return dict(result, methods=methods, gained=gained, lost=lost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="A completed out/bev/canoe-* run")
    parser.add_argument("--folder", type=Path, default=Path("out/destination-trial"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(compare(args.folder, args.baseline)))
