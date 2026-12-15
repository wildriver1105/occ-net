"""Reproducible synthetic sea trial. The renderer does not use the runtime projection."""

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from occnet.route.navigation import Local

POINTS = [("L1", 44, -19, 11), ("B1", 35, 0, 0), ("L2", 57, 24, 14)]
BIAS = np.array([1.8, -1.4])
SCALE = 1.06


def patch(name):
    sky = (236, 210, 177)
    red = (58, 53, 195)
    dark = (67, 54, 40)
    white = (241, 247, 251)
    p = np.full((45, 35, 3), sky, np.uint8)
    if name == "B1":
        p[:] = (138, 110, 67)
        cv2.fillConvexPoly(
            p, np.array([[0, 5], [24, 5], [33, 31], [0, 31]]), (152, 164, 169)
        )
        for i in range(0, 29, 7):
            cv2.line(p, (i, 9), (i + 4, 30), dark, 1)
        cv2.rectangle(p, (0, 3), (24, 9), white, -1)
        cv2.line(p, (0, 32), (33, 32), dark, 2)
        return p, [17, 32]
    color = red if name == "L1" else (87, 66, 26)
    cv2.fillConvexPoly(p, np.array([[12, 14], [22, 14], [26, 44], [8, 44]]), color)
    cv2.rectangle(p, (11, 8), (23, 16), dark, -1)
    cv2.rectangle(p, (13, 10), (21, 14), (78, 215, 250), -1)
    cv2.fillConvexPoly(p, np.array([[17, 2], [7, 8], [27, 8]]), color)
    cv2.rectangle(p, (7, 16), (27, 19), color, -1)
    if name == "L2":
        cv2.rectangle(p, (11, 22), (23, 28), white, -1)
        cv2.rectangle(p, (9, 35), (25, 40), white, -1)
    return p, [17, 12]


def make(root, seconds=32, *, automatic=False, heading_bias=0.0, position_bias=BIAS):
    root.mkdir(parents=True, exist_ok=False)
    origin = Local(35, 129)
    f = 460
    (root / "camera.yaml").write_text(
        f"height_m: 5\nhfov_deg: {math.degrees(2 * math.atan(320 / f))}\n"
    )
    features = []
    patches = {}
    for name, n, e, h in POINTS:
        p, anchor = patch(name)
        patches[name] = (p, anchor)
        if not automatic:
            cv2.imwrite(str(root / f"{name}.png"), p)
        lat, lon = origin.latlon(np.array([n, e]))
        props = dict(
            id=name,
            kind="lighthouse" if h else "breakwater_end",
            verified=True,
            accuracy_m=0.15,
            height_m=h,
            templates=[dict(image=f"{name}.png", box=[0, 0, 35, 45], anchor=anchor)],
        )
        if automatic:
            del props["templates"]
        features.append(
            dict(
                type="Feature",
                properties=props,
                geometry=dict(type="Point", coordinates=[lon, lat]),
            )
        )
    (root / "chart.geojson").write_text(
        json.dumps(dict(type="FeatureCollection", features=features), indent=2)
    )
    with (root / "plan.csv").open("x") as dest:
        plan = csv.writer(dest)
        plan.writerow(["lat", "lon"])
        for n, e in ((-2, -9), (15, -7), (58, 14)):
            plan.writerow(origin.latlon(np.array([n, e])))
    video = cv2.VideoWriter(
        str(root / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (640, 360)
    )
    if not video.isOpened():
        raise RuntimeError("MP4 codec unavailable")
    rng = np.random.default_rng(35)
    try:
        with (
            (root / "sensor.csv").open("x") as sensor,
            (root / "truth.csv").open("x") as truth,
        ):
            log = csv.writer(sensor)
            log.writerow(
                "timestamp lat lon heading_deg ref pitch_deg roll_deg fix".split()
            )
            actual = csv.writer(truth)
            actual.writerow("frame lat lon heading_deg L1 B1 L2".split())
            y, x = np.indices((360, 640))
            for i in range(seconds * 4 + 1):
                t = i / 4
                east = t * 0.62 - 10
                north = 0.5 * math.sin(t * 0.5)
                yaw = -east * 0.95
                pitch = 1.7 * math.sin(t * 0.8)
                roll = 2 * math.cos(t)
                ne = np.array([north, east])
                log.writerow(
                    [
                        t,
                        *origin.latlon(ne + position_bias + rng.normal(0, 0.03, 2)),
                        (yaw + heading_bias) % 360,
                        "True",
                        pitch,
                        roll,
                        "GNSS fix",
                    ]
                )
                a, b, c = map(math.radians, (yaw, pitch, roll))
                water = y - 180 - f * math.tan(b) + math.tan(c) * (x - 320)
                frame = np.uint8(
                    np.where((water > 0)[:, :, None], [138, 110, 67], [236, 210, 177])
                    + rng.normal(0, 3, (360, 640, 1))
                )
                ranges = []
                for name, n, e, h in POINTS:
                    ranges.append(math.hypot(n - north, e - east))
                    along = (
                        (n - north) * math.cos(a) + (e - east) * math.sin(a)
                    ) / SCALE
                    right = (
                        (e - east) * math.cos(a) - (n - north) * math.sin(a)
                    ) / SCALE
                    depth = along * math.cos(b) - (5 - h) * math.sin(b)
                    down = along * math.sin(b) + (5 - h) * math.cos(b)
                    u = 320 + f * (right * math.cos(c) + down * math.sin(c)) / depth
                    v = 180 + f * (down * math.cos(c) - right * math.sin(c)) / depth
                    p, anchor = patches[name]
                    m = cv2.getRotationMatrix2D(tuple(anchor), roll, n / depth / SCALE)
                    m[:, 2] += [u - anchor[0], v - anchor[1]]
                    if h:
                        cv2.line(
                            frame,
                            (round(u), round(v + 18)),
                            (round(u), round(v + f * h / depth)),
                            tuple(map(int, p[-1, 17])),
                            15,
                        )
                    else:
                        cv2.rectangle(
                            frame,
                            (round(u) - 80, round(v) - 22),
                            (round(u), round(v)),
                            (151, 158, 167),
                            -1,
                        )
                    cv2.warpAffine(
                        p, m, (640, 360), dst=frame, borderMode=cv2.BORDER_TRANSPARENT
                    )
                actual.writerow([i, *origin.latlon(ne), yaw % 360, *ranges])
                cv2.putText(
                    frame,
                    "SYNTHETIC    /    CHART TRIAL",
                    (15, 340),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (229, 243, 247),
                    1,
                    cv2.LINE_AA,
                )
                video.write(frame)
    finally:
        video.release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--heading-bias", type=float, default=0.0)
    args = parser.parse_args()
    make(args.root, automatic=args.automatic, heading_bias=args.heading_bias)
