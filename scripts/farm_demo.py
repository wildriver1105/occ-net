"""A synthetic, moving monocular camera looking at a fixed 12-by-9 array."""

import csv
import math
from pathlib import Path
import sys

import cv2
import numpy as np


def make(root):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(12)
    f = 440
    (root / "camera.yaml").write_text(
        f"height_m: 4\nhfov_deg: {math.degrees(2 * math.atan(320 / f))}\n"
    )
    clip = cv2.VideoWriter(
        str(root / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360)
    )
    if not clip.isOpened():
        raise RuntimeError("MP4 codec unavailable")
    objects = [
        (n, e, rng.random()) for n in range(44, 19, -3) for e in range(-11, 12, 2)
    ]
    try:
        with (root / "sensor.csv").open("x", newline="") as stream:
            log = csv.writer(stream)
            log.writerow("timestamp lat lon heading_deg ref pitch_deg roll_deg".split())
            for i in range(121):
                t = i / 10
                east = 2 * t - 12
                yaw = -east * 0.9
                pitch = -4 + math.sin(t)
                roll = 3 * math.cos(t)
                log.writerow(
                    [t, 0, math.degrees(east / 6378137), yaw % 360, "True", pitch, roll]
                )
                a, b, c = map(math.radians, (yaw, pitch, roll))

                def project(n, e, z):
                    along = n * math.cos(a) + (e - east) * math.sin(a)
                    right = (e - east) * math.cos(a) - n * math.sin(a)
                    depth = along * math.cos(b) - (4 - z) * math.sin(b)
                    down = along * math.sin(b) + (4 - z) * math.cos(b)
                    return round(
                        320 + f * (right * math.cos(c) + down * math.sin(c)) / depth
                    ), round(
                        180 + f * (down * math.cos(c) - right * math.sin(c)) / depth
                    )

                y, x = np.indices((360, 640))
                d = y - 180 - math.tan(b) * f + math.tan(c) * (x - 320)
                water = rng.normal(0, 9, d.shape).astype(np.float32)
                v = cv2.GaussianBlur(water, (7, 1), 2) + np.clip(45 - d * 0.3, -30, 40)
                bg = np.where(
                    (d > 0)[:, :, None], v[:, :, None] + [124, 105, 82], [220, 196, 168]
                )
                frame = np.uint8(bg)
                for n, e, shade in objects:
                    u, v = project(n, e, 0)
                    r = max(2, round(f * 0.19 / n))
                    cv2.ellipse(
                        frame,
                        (u, v + 2),
                        (r + 1, 2),
                        0,
                        0,
                        360,
                        (74, 60, 50),
                        -1,
                        cv2.LINE_AA,
                    )
                    color = (71, 54, 190) if shade < 0.55 else (222, 232, 230)
                    cv2.circle(frame, (u, v - r), r, color, -1, cv2.LINE_AA)
                    cv2.circle(
                        frame, (u - 1, v - r - 1), 1, (231, 224, 216), -1, cv2.LINE_AA
                    )
                cv2.putText(
                    frame,
                    "SYNTHETIC  /  12 x 9",
                    (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (52, 44, 29),
                    1,
                    cv2.LINE_AA,
                )
                clip.write(frame)
    finally:
        clip.release()


if __name__ == "__main__":
    make(Path(sys.argv[1]))
