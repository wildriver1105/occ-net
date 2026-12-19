"""Compare the same CANOE samples, preserving the baseline's frame skips."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import math
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from occnet.bev.canoe import Calculation, Scenario, WATER, samples


def compare(folder, baseline, scenario=Scenario()):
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
    calc = Calculation(readings[0], readings[-1].position, scenario)
    previous = -1
    sample = {}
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
                details = new["maneuver"]
                if details:
                    rate = math.radians(details["peak_yaw_dps"])
                    limit = scenario.limits.rate_limit(new["motion"]["speed_mps"])
                    if rate > limit + 1e-9:
                        raise ValueError(f"Turn limit violation at frame {i}")
                if 470 <= i <= 475 and not sample:
                    sample = {
                        k: new[k]
                        for k in ("frame", "side", "reach_m", "offset_m", "maneuver")
                    }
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
    return dict(
        result,
        scenario=asdict(scenario) if scenario else None,
        methods=methods,
        gained=gained,
        lost=lost,
        sample=sample,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="A completed out/bev/canoe-* run")
    parser.add_argument("--folder", type=Path, default=Path("out/destination-trial"))
    defaults = Scenario()
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--radius-m", type=float, default=defaults.limits.radius_m)
    parser.add_argument("--wind-kn", type=float, default=defaults.wind_kn)
    parser.add_argument("--wind-from-deg", type=float, default=defaults.wind_from_deg)
    parser.add_argument("--current-kn", type=float, default=defaults.current_kn)
    parser.add_argument("--current-to-deg", type=float, default=defaults.current_to_deg)
    args = parser.parse_args()
    scenario = (
        None
        if args.geometry_only
        else Scenario(
            limits=replace(defaults.limits, radius_m=args.radius_m),
            wind_kn=args.wind_kn,
            wind_from_deg=args.wind_from_deg,
            current_kn=args.current_kn,
            current_to_deg=args.current_to_deg,
        )
    )
    cv2.setNumThreads(1)
    print(json.dumps(compare(args.folder, args.baseline, scenario)))
