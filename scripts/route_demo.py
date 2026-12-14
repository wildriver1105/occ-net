"""Make a synthetic input fixture with an independent pinhole projection.

The boat moves north at 2 m/s, 2 m east of the first leg. Landmark clicks
have an intentional (+3,+4) pixel offset. No real navigation data is used.
"""

import csv
import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np


def ll(north, east):
    # Metres per radian at the equator on WGS84.
    return math.degrees(north / 6335439.3273), math.degrees(east / 6378137)


def make(root, frames=160):
    root.mkdir(parents=True, exist_ok=False)
    w, h, f = 960, 540, 600
    (root / "camera.yaml").write_text(
        f"height_m: 2\nhfov_deg: {math.degrees(2 * math.atan(480 / f))}\nmax_gap_s: 0.35\n"
    )
    with ExitStack() as stack:

        def table(name, cols):
            writer = csv.writer(
                stack.enter_context((root / name).open("x", newline=""))
            )
            writer.writerow(cols.split())
            return writer

        route = table("plan.csv", "lat lon")
        for pt in [(-5, 0), (34, 0), (57, 13), (105, 14)]:
            route.writerow(ll(*pt))
        marks = table("marks.csv", "frame id u v lat lon height_m")
        water = table("contacts.csv", "frame id u v")
        log = stack.enter_context((root / "gateway.jsonl").open("x"))
        clip = cv2.VideoWriter(
            str(root / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h)
        )
        stack.callback(clip.release)
        if not clip.isOpened():
            raise RuntimeError("Cannot create demo video")
        for i in range(frames):
            t = i / 20
            yaw, pitch, roll = (
                7 * math.sin(1.1 * t),
                -7 + 2 * math.sin(2 * t),
                9 * math.sin(t),
            )

            def emit(kind, **fields):
                print(json.dumps(dict(timestamp=t, type=kind, **fields)), file=log)

            if i == 0:
                emit("variation", var_deg=-5)
            emit("position", lat=ll(2 * t, 2)[0], lon=ll(2 * t, 2)[1])
            emit("heading", heading_deg=(yaw + 5) % 360, ref="Magnetic")
            if not 80 <= i < 96:
                emit("attitude", pitch_deg=pitch, roll_deg=roll)

            # Independent scalar world-to-camera transform.
            def pixel(n, e, height=0):
                a, b, c = map(math.radians, (yaw, pitch, roll))
                dn, de, dz = n - 2 * t, e - 2, 2 - height
                along = dn * math.cos(a) + de * math.sin(a)
                right = de * math.cos(a) - dn * math.sin(a)
                z = along * math.cos(b) - dz * math.sin(b)
                down = along * math.sin(b) + dz * math.cos(b)
                return np.array(
                    [
                        480 + f * (right * math.cos(c) + down * math.sin(c)) / z,
                        270 + f * (down * math.cos(c) - right * math.sin(c)) / z,
                    ]
                )

            def point(*args):
                return tuple(np.rint(pixel(*args)).astype(int))

            img = np.empty((h, w, 3), np.uint8)
            img[:] = (54, 37, 19)
            corners = np.array(
                [
                    point(2 * t + n, e)
                    for n, e in [(2, -200), (500, -500), (500, 500), (2, 200)]
                ]
            )
            cv2.fillConvexPoly(img, corners, (70, 57, 24))
            for e in range(-70, 71, 5):
                cv2.line(
                    img,
                    point(2 * t + 2, e),
                    point(300, e),
                    (91, 78, 39),
                    1,
                    cv2.LINE_AA,
                )
            for n in range(5, 121, 5):
                if n > 2 * t + 2:
                    cv2.line(
                        img, point(n, -120), point(n, 120), (98, 86, 48), 1, cv2.LINE_AA
                    )
            u, v = pixel(30, 8) + [3, 4]
            base = (round(u), round(v))
            cv2.line(img, base, (base[0], base[1] - 42), (242, 239, 210), 3)
            cv2.circle(img, (base[0], base[1] - 42), 6, (87, 156, 255), -1)
            cv2.circle(img, point(32, -4), 6, (123, 222, 106), -1, cv2.LINE_AA)
            if i % 10 == 0:
                marks.writerow([i, "post", u, v, *ll(30, 8), 0])
                water.writerow([i, "test-float", *pixel(32, -4)])
            cv2.putText(
                img,
                "SYNTHETIC   /   5 m GRID",
                (w - 268, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (212, 222, 198),
                1,
                cv2.LINE_AA,
            )
            clip.write(img)


if __name__ == "__main__":
    make(Path(sys.argv[1]))
