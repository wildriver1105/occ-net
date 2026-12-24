"""Estimate a visual sea boundary for replay. No absolute attitude calibration."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

# Signed slope of the horizon in image coordinates. The intercept and roll are
# searched jointly so isolated masts, reflections and waves get limited votes.
X = np.arange(24, 456, 6)
SLOPES = np.arange(-24, 25) / 240
HEIGHTS = np.arange(80, 195)
Y = np.rint(HEIGHTS[None, :, None] + SLOPES[:, None, None] * (X - 240)).astype(int)


def estimate(frame):
    if frame.shape != (270, 480, 3):
        raise ValueError("Expected a 480x270 BGR frame")
    smooth = cv2.blur(frame, (7, 3)).astype(np.float32)
    # Local vertical colour change, normalized by roughness either side.
    edge = np.abs(smooth[4:] - smooth[:-4]).mean(axis=2)
    noise = cv2.blur(edge, (7, 23))
    weight = np.clip((edge - 5) / (noise + 6), 0, 2)
    weight = cv2.blur(weight, (1, 3))
    votes = weight[Y - 2, X]
    score = votes.mean(axis=2)
    a, b = np.unravel_index(score.argmax(), score.shape)
    strength = score[a, b]
    y = HEIGHTS[b]
    support = votes[a, b] > 0.55
    other = score[:, np.abs(HEIGHTS - y) > 8].max(initial=0)
    if (
        strength < 0.46
        or support.sum() < 23
        or min(support[:32].sum(), support[-32:].sum()) < 6
        or other > strength * 0.88
        or a in (0, len(SLOPES) - 1)
        or b in (0, len(HEIGHTS) - 1)
    ):
        return None
    return (
        float(y * 2),
        float(math.degrees(math.atan(SLOPES[a]))),
        round(float(support.mean()), 3),
    )


class Filter:
    def __init__(self):
        self.lock = self.pending = None

    def step(self, t, obs, frame=None):
        # Short dropouts hold the last measurement. Large jumps require
        # two agreeing observations. Never extend a held fix by holding again.
        if self.lock and t - self.lock[0] > 1.1:
            self.lock = None
        if obs is not None:
            y, roll, quality = obs
            if self.lock:
                _, prev, angle, _ = self.lock
                if abs(y - prev) > 14 or abs(roll - angle) > 1.8:
                    if (
                        self.pending is None
                        or abs(y - self.pending[0]) > 6
                        or abs(roll - self.pending[1]) > 0.8
                    ):
                        self.pending = obs
                        return None
                else:
                    y = 0.6 * y + 0.4 * prev
                    roll = 0.45 * roll + 0.55 * angle
            self.lock = (t, round(y, 3), round(roll, 3), quality)
        self.pending = None
        if obs is None and self.lock and frame is not None:
            # Retain an ambiguous fit only if the old line still has contrast.
            _, prev, angle, _ = self.lock
            line = np.rint(prev / 2 + np.tan(np.deg2rad(angle)) * (X - 240)).astype(int)
            smooth = cv2.blur(frame, (7, 3)).astype(np.float32)
            contrast = np.abs(smooth[line + 2, X] - smooth[line - 2, X]).mean(axis=1)
            if (contrast > 12).sum() < 23:
                return None
        return self.held() if obs is None else [*self.lock[1:], "fit"]

    def held(self):
        return [*self.lock[1:], "held"] if self.lock else None


def scan(folder, cache=None):
    session = json.loads((folder / "session.json").read_text())
    for i, c in enumerate(session["clips"]):
        times = json.loads((folder / f"pts-{i}.json").read_text())[::30]
        video = folder / (Path(c["name"]).stem + ".mp4")
        args = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "6",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-filter_threads",
            "2",
            "-vf",
            r"select=not(mod(n\,30)),scale=480:270",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
        filt = Filter()
        rows = []
        with (
            open(cache / f"{i}.bgr", "rb")
            if cache
            else subprocess.Popen(args, stdout=subprocess.PIPE)
        ) as src:
            stream = src if cache else src.stdout
            for t in times:
                raw = stream.read(480 * 270 * 3)
                if len(raw) != 480 * 270 * 3:
                    raise ValueError("Incomplete frame")
                im = np.frombuffer(raw, np.uint8).reshape(270, 480, 3)
                rows.append([t, filt.step(t, estimate(im), im)])
            if stream.read(1) or (not cache and src.wait()):
                raise ValueError("Unexpected frame count")
        path = folder / f"horizon-{i}.json"
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(dict(name=c["name"], frames=rows), allow_nan=False))
        tmp.replace(path)
        ok = [r for t, r in rows if r]
        print(
            i,
            len(rows),
            len(ok),
            sum(r[-1] == "held" for r in ok),
            np.percentile([r[0] for r in ok], [0, 5, 50, 95, 100]) if ok else None,
            flush=True,
        )


if __name__ == "__main__":
    os.umask(0o077)
    scan(Path(sys.argv[1]))
