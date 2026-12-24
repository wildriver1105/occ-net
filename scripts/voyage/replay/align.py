"""Estimate an independent clock correction from background motion and heading per video."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def motion(video):
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,flags",
            "-of",
            "csv=p=0",
            str(video),
        ],
        text=True,
    )
    pts = np.array(
        [
            float(a[0])
            for a in (s.split(",") for s in output.splitlines())
            if len(a) > 1 and "K" in a[1]
        ]
    )
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "5",
        "-skip_frame",
        "nokey",
        "-i",
        str(video),
        "-filter_threads",
        "1",
        "-vf",
        "scale=480:270,format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    ]
    prev = None
    flow = []
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        while True:
            buf = proc.stdout.read(480 * 270)
            if not buf:
                break
            im = np.frombuffer(buf, "u1").reshape(270, 480)
            if prev is not None:
                pts0 = cv2.goodFeaturesToTrack(prev[:155], 200, 0.005, 7)
                shift = 0.0
                if pts0 is not None and len(pts0) > 8:
                    u, st, err = cv2.calcOpticalFlowPyrLK(
                        prev, im, pts0, None, winSize=(19, 19), maxLevel=3
                    )
                    ix = np.flatnonzero((st == 1) & (err < 25))
                    if ix.size > 8:
                        matrix, mask = cv2.estimateAffinePartial2D(
                            pts0[ix], u[ix], ransacReprojThreshold=1.5
                        )
                        if matrix is not None and mask.sum() > 6:
                            shift = 240 - (matrix @ np.array([240, 140, 1]))[0]
                flow.append(shift)
            prev = im
        if proc.wait() or len(pts) != len(flow) + 1:
            raise ValueError("Keyframe PTS mismatch")
    return pts, np.array(flow)


def estimate(t, flow, meters):
    valid = np.isfinite(meters[:, 3])
    times = meters[valid, 0]
    angles = np.degrees(np.unwrap(np.radians(meters[valid, 3])))
    if len(t) < 100 or len(times) < 100:
        return None
    dt = np.median(np.diff(t))
    size = max(4, round(20 / dt))
    if size >= len(flow):
        return None
    u = np.convolve(np.clip(flow, -30, 30), np.ones(size), "valid")
    if np.std(u) < 3:
        return None

    def score(lag):
        v = np.interp(t + lag, times, angles, left=np.nan, right=np.nan)
        v = v[size:] - v[:-size]
        sel = np.isfinite(v)
        if sel.mean() < 0.9 or np.std(v[sel]) < 2:
            return -1.0
        return float(np.corrcoef(u[sel], v[sel])[0, 1])

    # Search the observation, not a fixed offset from a particular camera.
    scores = [
        (score(lag), lag)
        for lag in range(int(times[0] - t[0]), int(times[-1] - t[-1]) + 1)
    ]
    if not scores:
        return None
    _, peak = max(scores)
    fit, lag = max(
        (score(k / 10), k / 10) for k in range(peak * 10 - 10, peak * 10 + 11)
    )
    alt = max((q for q, l in scores if abs(l - lag) > 30), default=-1)
    return {
        "shift": lag,
        "score": round(fit, 4),
        "zero": round(score(0), 4),
        "other": round(alt, 4),
        "accepted": bool(fit > 0.65 and fit - alt > 0.12),
    }


def align(folder, reuse=False):
    s = json.loads((folder / "session.json").read_text())
    m = np.array(
        json.loads(gzip.decompress((folder / "instruments.json.gz").read_bytes())),
        float,
    )
    for i, c in enumerate(s["clips"]):
        raw = c.setdefault("metadataStart", c["start"])
        if not reuse:
            pts, flow = motion(folder / (Path(c["name"]).stem + ".mp4"))
            c["alignment"] = estimate(raw + pts, flow, m)
        print(i, c["alignment"], flush=True)
    independent = [
        c["alignment"]["shift"]
        for c in s["clips"]
        if c.get("alignment")
        and c["alignment"]["accepted"]
        and not c["alignment"].get("consensus")
    ]
    for c in s["clips"]:
        fit = c["alignment"]
        raw = c["metadataStart"]
        if (
            fit
            and not fit["accepted"]
            and fit["score"] >= 0.85
            and sum(abs(l - fit["shift"]) <= 5 for l in independent) >= 2
        ):
            fit["accepted"] = True
            fit["consensus"] = True
        c["end"] = raw + (c["end"] - c["start"])
        c["start"] = raw
        if fit and fit["accepted"]:
            c["start"] += fit["shift"]
            c["end"] += fit["shift"]
        c["offset"] = round(c["start"] - s["start"], 6)
        mid = (c["start"] + c["end"]) / 2
        c["leg"] = min(
            range(len(s["tracks"])),
            key=lambda i: max(
                0,
                s["tracks"][i]["points"][0]["time"] - mid,
                mid - s["tracks"][i]["points"][-1]["time"],
            ),
        )
    if any(a["end"] > b["start"] for a, b in zip(s["clips"], s["clips"][1:])):
        raise ValueError("Overlap after clock alignment")
    temp = folder / "session.part"
    temp.write_text(
        json.dumps(s, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )
    temp.replace(folder / "session.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    align(args.folder, args.reuse)
