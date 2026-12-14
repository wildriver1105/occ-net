"""Known-error synthetic multidirectional observations in the farms map format."""

import csv
import json
import math
import sys
from pathlib import Path
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from occnet.farms.fusion import Limits
from occnet.route.projection import Settings

TRUTH = dict(yaw_deg=1.2, pitch_deg=-0.45, roll_deg=0.7, range_scale=1.045)


def ll(ne):
    return math.degrees(ne[0] / 6335439.3273), math.degrees(ne[1] / 6378137)


def make(root, survey=True, headings=(0, 90, 180, 270), truth=TRUTH):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(814)
    cfg = Settings(height_m=4, hfov_deg=80)
    cam = cfg.camera(1280, 720)
    mount = Rotation.from_euler(
        "ZYX", [truth[k] for k in ("yaw_deg", "pitch_deg", "roll_deg")], degrees=True
    ).as_matrix()
    field = np.array(
        [[n, e] for n in range(-9, 10, 3) for e in range(-12, 13, 3)], float
    )
    field += rng.normal(0, 0.24, field.shape)
    fixed = np.array([[-8, 9], [6, -9], [0, 5]])
    runs = []
    for i, heading in enumerate(headings):
        path = root / f"pass-{i + 1}"
        path.mkdir()
        runs.append(path)
        meta = dict(
            camera=cam.to_dict(),
            settings=asdict(cfg),
            limits=asdict(Limits()),
            mode="replay",
        )
        (path / "summary.json").write_text(json.dumps(meta))
        direction = np.array(
            [math.cos(math.radians(heading)), math.sin(math.radians(heading))]
        )
        with (path / "observations.jsonl").open("w") as stream:
            marks = []
            for j in range(11):
                pos = -(32 + 3 * (i % 3)) * direction + (j - 5) * 1.4 * np.array(
                    [-direction[1], direction[0]]
                )
                lat, lon = ll(pos)
                pitch = -6 + math.cos(j)
                roll = 4 * math.sin(j)
                yaw = heading + 0.7 * (5 - j)
                pose = dict(lat=lat, lon=lon, heading=yaw % 360, pitch=pitch, roll=roll)
                orientation = (
                    Rotation.from_euler(
                        "ZYX", [yaw, pitch, roll], degrees=True
                    ).as_matrix()
                    @ mount
                )

                def pixels(points):
                    camera = (
                        np.column_stack(
                            (
                                (points - pos) / truth["range_scale"],
                                np.full(len(points), 4),
                            )
                        )
                        @ orientation
                    )
                    return (
                        camera[:, 1:] / camera[:, 0, None] * cam.fx
                        + [640, 360]
                        + rng.normal(0, 0.32, (len(points), 2))
                    )

                contacts = [
                    dict(u=u, v=v, score=0.88, context=0.95)
                    for u, v in pixels(field)
                    if rng.random() > 0.12 and 0 < u < 1280 and 0 < v < 720
                ]
                row = dict(
                    frame=j,
                    timestamp=i * 120 + j,
                    camera="bow",
                    pose=pose,
                    contacts=contacts,
                )
                print(json.dumps(row), file=stream)
                if j % 5 == 0:
                    for k, (u, v) in enumerate(pixels(fixed)):
                        marks.append([j, k, u, v, *ll(fixed[k]), 0])
            if survey:
                with (path / "marks.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow("frame id u v lat lon height_m".split())
                    writer.writerows(marks)
    return runs


if __name__ == "__main__":
    make(Path(sys.argv[1]))
