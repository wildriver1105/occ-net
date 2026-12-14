"""Score a completed run against frame-aligned, independent GNSS and ranges."""

import argparse
import json
from pathlib import Path

import numpy as np

from occnet.route.navigation import coordinates, delta, ecef, number, read_csv
from occnet.route.replay import stats


def check(folder, truth, first=0):
    reference = {}
    for row in read_csv(truth):
        i = int(row["frame"])
        if i in reference or i < 0:
            raise ValueError("Invalid or duplicate reference frame")
        reference[i] = row
    raw, adjusted, ranges, scaled = [], [], [], []
    heading, corrected = [], []
    with (folder / "landmarks.jsonl").open() as stream:
        for line in stream:
            frame = json.loads(line)
            i = frame["frame"]
            if i < first or i not in reference or "pose" not in frame:
                continue
            target = reference[i]
            xyz = ecef(coordinates(target))
            for key, dest in (("raw", raw), ("pose", adjusted)):
                dest.append(float(np.linalg.norm(ecef(coordinates(frame[key])) - xyz)))
            if target.get("heading_deg"):
                for key, dest in (("raw", heading), ("pose", corrected)):
                    dest.append(
                        abs(delta(frame[key]["heading"], number(target["heading_deg"])))
                    )
            for name, hit in frame["observations"].items():
                if hit["status"] != "confirmed" or not target.get(name):
                    continue
                expected = number(target[name])
                if expected <= 0:
                    raise ValueError("Expected positive reference distances")
                ranges.append(abs(hit["raw_measured_range_m"] - expected))
                scaled.append(abs(hit["measured_range_m"] - expected))
    if not raw:
        raise ValueError("No common frames with valid positioning")
    return dict(
        first=first,
        reference_frames=sum(i >= first for i in reference),
        heading_deg=dict(raw=stats(heading), corrected=stats(corrected)),
        position_m=dict(raw=stats(raw), corrected=stats(adjusted)),
        range_m=dict(raw=stats(ranges), corrected=stats(scaled)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(check(args.run, args.truth, args.first), indent=2))
