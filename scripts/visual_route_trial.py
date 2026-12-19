"""Offline visual corridor experiment. No GPS, steering commands or metric distances."""

import argparse
from collections import Counter, deque
from contextlib import contextmanager
from functools import lru_cache
import subprocess
from PIL import Image, ImageDraw, ImageFont
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from occnet.bev.foreground import RailTracker, Scene

from buoy_areas import expand, groups
from occnet.farms.detect import Detector


@torch.inference_mode()
def infer(video, model, out):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    scene = Scene(model)
    detector = Detector()
    cap = cv2.VideoCapture(str(video))
    frames = []
    out.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            maps = scene.predict(frame)
            detections = detector.predict(image)
            number = len(frames)
            if not cv2.imwrite(str(out / f"{number:05d}.png"), maps):
                raise OSError(out)
            frames.append(
                dict(
                    frame=number,
                    time=cap.get(cv2.CAP_PROP_POS_MSEC) / 1000,
                    buoys=[[round(hit.u), round(hit.v)] for hit in detections],
                )
            )
            if number % 50 == 0:
                print(
                    scene.device,
                    number,
                    round(float(maps[:, :, 1].max()), 2),
                    len(detections),
                    flush=True,
                )
        if not frames:
            raise ValueError("No frames")
        metadata = dict(
            sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            fps=cap.get(cv2.CAP_PROP_FPS),
            detector=detector.sha256,
            frames=frames,
        )
        (out / "inference.json").write_text(json.dumps(metadata))
    finally:
        cap.release()


SOURCE_SHA = "57ef78450dc5ac47c315c65df44e7be140e7ec13907777b9fa777eff7965586f"
SOURCE = "https://commons.wikimedia.org/wiki/File:Ferry_from_Bainbridge_Island_to_Seattle_-_20180805123748.webm"
CREDIT = (
    "Sikander Iqbal / CC BY-SA 4.0 / https://creativecommons.org/licenses/by-sa/4.0/"
)


# All margins below are image pixels on the 640 x 360 analysis grid.
T = np.linspace(0, 1, 41)
RADIUS = np.rint(10 - 6 * T).astype(int)
OFFSETS = np.arange(0, 151, 6)[:, None] * np.array([1, -1])
# Offset entry when the near centre itself is obstructed, bend around the
# obstruction, and converge towards the centre as far as visibility allows.
CURVES = np.array(
    [
        d * (start * (1 - T) + end * T + bend * 4 * T * (1 - T))
        for d in OFFSETS.ravel()
        for start, end, bend in (
            (0.65, 0.15, 0.62),
            (0.8, 0.55, 0.45),
            (1, 1, 0.45),
            (0.1, 0.4, 0.85),
            (0.8, 0, 0.25),
        )
    ]
)


def ribbon(line):
    delta = np.column_stack([RADIUS, np.zeros_like(RADIUS)])
    return np.concatenate([line - delta, (line + delta)[::-1]]).astype(np.int32)


def smooth_display(line, safe, previous):
    # Fit in analysis space before rasterisation. Test the replacement
    # footprint, including the tapered edges, against this frame's mask.
    x = np.polynomial.Polynomial.fit(T, line[:, 0], 2)(T)
    y = np.linspace(line[0, 1], line[-1, 1], len(T))
    spine = np.column_stack([x, y])
    if previous is not None:
        delta = spine - previous
        spine = previous + delta * (2 / max(2.0, np.abs(delta).max()))
    width = np.column_stack([10.0 - 6 * T, np.zeros_like(T)])
    poly = np.concatenate([spine - width, (spine + width)[::-1]])
    mask = cv2.fillPoly(
        np.zeros(safe.shape, np.uint8),
        [np.rint(poly * 256).astype(np.int32)],
        1,
        shift=8,
    )
    if (mask & ~safe).any():
        return None
    return spine, poly


def fits(line, safe):
    poly = ribbon(line)
    if (poly < 0).any() or (poly >= safe.shape[::-1]).any():
        return False
    area = cv2.fillPoly(np.zeros(safe.shape, np.uint8), [poly], 1)
    return not np.any(area & ~safe)


class Corridor:
    def __init__(self):
        self.history = deque(maxlen=7)
        self.last = None
        self.spine = None
        self.time = None

    def clear(self, status):
        self.history.clear()
        self.last = None
        self.spine = None
        return dict(status=status, polygon=[], line=[], detour=False)

    def search(self, free, blocked, occluded, timestamp):
        if self.time is not None and not 0 < timestamp - self.time <= 0.15:
            self.clear("confirming")
        self.time = timestamp
        h, w = free.shape
        mid = w // 2
        cols = slice(w // 4, 3 * w // 4)
        water = free[:, cols]
        enough = water.any(0)
        if enough.mean() < 0.5:
            return self.clear("insufficient_water")
        upper = int(np.median(water.argmax(0)[enough]))
        floor = np.where(occluded[:, cols].any(0), occluded[:, cols].argmax(0), h)
        lower = int(np.percentile(floor, 25))
        far, near = upper + 10, lower - 10
        if near - far < 24:
            return self.clear("insufficient_water")
        safe = expand((~free).astype(np.uint8), 4) == 0
        yy = np.rint(near + T * (far - near)).astype(np.int32)
        xx = np.rint(mid + CURVES).astype(np.int32)
        # Check the actual horizontal extent at every sampled row.
        prefix = np.pad(np.cumsum(~safe, axis=1), ((0, 0), (1, 0)))
        valid = (prefix[yy, xx + RADIUS + 1] == prefix[yy, xx - RADIUS]).all(1)
        straight = np.column_stack([np.full_like(yy, mid), yy])
        direct = fits(straight, safe)
        score = np.abs(CURVES).mean(1)
        if self.last is not None:
            score += 0.45 * np.abs(xx - self.last[:, 0]).mean(1)
        best = None
        for i in np.argsort(np.where(valid, score, np.inf), kind="stable"):
            if not valid[i]:
                break
            line = np.column_stack([xx[i], yy])
            if fits(line, safe):
                best = line
                break
        if best is None:
            return self.clear(
                "obstacle" if blocked[far : near + 1].any() else "insufficient_water"
            )
        if (
            self.last is None
            and self.history
            and np.abs(self.history[-1] - best).max() > 12
        ):
            self.history.clear()
        self.history.append(best)
        if len(self.history) < 5:
            return dict(status="confirming", polygon=[], line=[], detour=False)
        line = np.rint(np.median(self.history, axis=0)).astype(np.int32)
        if self.last is not None:
            change = line - self.last
            line = self.last + np.where(np.abs(change) <= 1, 0, np.clip(change, -2, 2))
        # Smoothing can cut a corner or retain a newly obstructed pixel.
        if not fits(line, safe):
            return self.clear("obstacle" if not direct else "insufficient_water")
        display = smooth_display(line, safe, self.spine)
        if display is None:
            return self.clear("insufficient_water")
        spine, poly = display
        self.spine = spine
        self.last = line
        return dict(
            status="candidate",
            polygon=poly.tolist(),
            line=spine.tolist(),
            detour=not direct,
            offset_px=int(np.max(np.abs(line[:, 0] - mid))),
        )


def evaluate(maps, buoys, tracker, corridor, timestamp, image=None):
    water, boat, _, _ = cv2.split(maps)
    own, occluded = tracker.update(maps, timestamp, image)
    vessels = (boat >= 48).astype(np.uint8)
    visible = [(x, y) for x, y in buoys if not own[y, x]]
    obstacles = groups(visible, water.shape)
    for point in visible:
        cv2.circle(obstacles, point, 5, 1, -1)
    blocked = expand(obstacles | vessels, 15) > 0
    free = (water >= 220) & ~blocked & ~occluded
    result = corridor.search(free, blocked, occluded, timestamp)
    outlines = cv2.findContours(vessels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    outlines = [p for p in outlines if cv2.contourArea(p) >= 18]
    result.update(
        vessel_regions=len(outlines),
        ignored_buoy_hits=len(buoys) - len(visible),
        retained_buoys=visible,
        own_pixels=int(own.sum()),
    )
    return result, outlines, own


def analyze(cache, cap):
    data = json.loads((cache / "inference.json").read_text())
    if data["sha256"] != SOURCE_SHA or len(data["frames"]) != 311:
        raise ValueError("Wrong recording for the Seattle comparison")
    tracker, corridor = RailTracker(), Corridor()
    for record in data["frames"]:
        maps = cv2.imread(
            str(cache / f"{record['frame']:05d}.png"), cv2.IMREAD_UNCHANGED
        )
        if maps is None or maps.shape[-1] != 4:
            raise ValueError("Rebuild scene probabilities with the rail channel")
        maps = cv2.resize(maps, (640, 360))
        ok, frame = cap.read()
        if (
            not ok
            or abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - record["time"]) > 0.002
        ):
            raise ValueError("Timing mismatch")
        result, contours, own = evaluate(
            maps, record["buoys"], tracker, corridor, record["time"], frame
        )
        record.update(result)
        yield record, contours, own, frame


@lru_cache
def font(size, weight=4):
    return ImageFont.truetype(
        "/System/Library/Fonts/AppleSDGothicNeo.ttc", size, index=weight
    )


def draw(frame, record, contours, own):
    amber = (64, 180, 255)
    magenta = (174, 69, 255)
    layer = frame.copy()
    mask = cv2.resize(
        own.astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST
    )
    layer[mask > 0] = (255, 157, 66)
    cv2.drawContours(
        frame,
        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        -1,
        (255, 181, 90),
        2,
        cv2.LINE_AA,
    )
    for x, y in record["retained_buoys"]:
        cv2.circle(frame, (x * 2, y * 2), 5, amber, 2, cv2.LINE_AA)
    for contour in contours:
        shape = contour * 2
        cv2.drawContours(layer, [shape], -1, amber, -1)
        cv2.drawContours(frame, [shape], -1, amber, 3, cv2.LINE_AA)
    if record["polygon"]:
        # Antialias at 4x output size inside a local bounding box.
        poly = np.array(record["polygon"]) * 2
        spine = np.array(record["line"]) * 2
        x, y, w, h = cv2.boundingRect(poly.astype(np.float32))
        x, y = max(0, x - 7), max(0, y - 7)
        crop = frame[y : y + h + 14, x : x + w + 14]
        hi = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

        def fixed(points):
            return np.rint((points - [x, y]) * 4 * 16).astype(np.int32)

        fill = hi.copy()
        cv2.fillPoly(fill, [fixed(poly)], magenta, cv2.LINE_AA, shift=4)
        cv2.addWeighted(fill, 0.29, hi, 0.71, 0, hi)
        for pts, closed, weight in [(poly, True, 1.7), (spine, False, 3.5)]:
            for color, extra in [((44, 10, 37), 1.8), (magenta, 0)]:
                cv2.polylines(
                    hi,
                    [fixed(pts)],
                    closed,
                    color,
                    round(4 * (weight + extra)),
                    cv2.LINE_AA,
                    shift=4,
                )
        crop[:] = cv2.resize(hi, crop.shape[1::-1], interpolation=cv2.INTER_AREA)
        layer[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
    cv2.addWeighted(layer, 0.26, frame, 0.74, 0, frame)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(image, "RGBA")
    ink = (6, 24, 37, 230)
    status = record["status"]
    msg = {
        "candidate": "측면 수면 · 우회 후보"
        if record["detour"]
        else "측면 수면 · 통로 후보",
        "confirming": "연속 관측 확인 중",
        "obstacle": "우회 공간 부족 · 보류",
        "insufficient_water": "수면 근거 부족 · 표시 보류",
    }[status]
    accent = magenta[::-1] if record["polygon"] else amber[::-1]
    pen.rounded_rectangle((25, 24, 346, 80), radius=12, fill=ink)
    pen.text((45, 52), "OCC NET", font=font(23, 6), anchor="lm", fill=magenta[::-1])
    pen.text((169, 52), "영상 항로 테스트", font=font(21), anchor="lm", fill="white")
    pen.rounded_rectangle((932, 24, 1255, 80), radius=12, fill=ink)
    pen.ellipse((953, 46, 965, 58), fill=accent)
    pen.text((984, 52), msg, font=font(22, 6), anchor="lm", fill=accent)
    pen.rectangle((0, 626, 1280, 720), fill=ink)
    pen.text(
        (32, 655),
        "측면 영상    /    파랑  선체 추정     주황  장애물 추정     분홍  수면 후보    ·    항해용 아님",
        font=font(21),
        anchor="lm",
        fill="white",
    )
    pen.text(
        (32, 692),
        "Video by Sikander Iqbal   ·   CC BY-SA 4.0   ·   Modified with AI overlays   ·   creativecommons.org/licenses/by-sa/4.0/",
        font=font(16, 0),
        anchor="lm",
        fill="#b8ccdc",
    )
    pen.text(
        (1245, 656),
        f"{record['time']:05.2f} s     /     {record['frame'] + 1:03d} of 311",
        font=font(22),
        anchor="rm",
        fill="white",
    )
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


@contextmanager
def encoder(path):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x720",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        f"comment={SOURCE} | {CREDIT} | resized, muted, test annotations on review",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Could not encode video")


def render(video, cache, out):
    if hashlib.sha256(video.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Wrong video for this comparison")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    cap = cv2.VideoCapture(str(video))
    try:
        with (
            encoder(out / "source.mp4") as original,
            encoder(out / "review.mp4") as marked,
        ):
            for record, contours, own, frame in analyze(cache, cap):
                frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                raw = frame.tobytes()
                annotated = draw(frame, record, contours, own)
                # Preserve the source's initial two-tick frame when encoding at 30 fps.
                for _ in range(2 if record["frame"] == 0 else 1):
                    original.write(raw)
                    marked.write(annotated.tobytes())
                records.append(record)
    finally:
        cap.release()
    report = dict(
        source=SOURCE,
        credit=CREDIT,
        sha256=SOURCE_SHA,
        frames=len(records),
        foreground="semantic_temporal",
        color="magenta",
        view="side",
        navigation_overlay=False,
        detours=sum(r["detour"] for r in records),
        rail_frames=sum(r["own_pixels"] > 0 for r in records),
        max_step_px=max(
            (
                round(float(np.abs(np.subtract(a["line"], b["line"])).max()), 3)
                for a, b in zip(records, records[1:])
                if a["line"] and b["line"]
            ),
            default=None,
        ),
        analysis_size=[640, 360],
        statuses=Counter(r["status"] for r in records),
        vessel_frames=sum(r["vessel_regions"] > 0 for r in records),
        ignored_buoy_hits=sum(r["ignored_buoy_hits"] for r in records),
        buoy_hits=sum(len(r["buoys"]) for r in records),
    )
    print(report)
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("out/upernet-convnext-tiny"))
    parser.add_argument("--out", type=Path, default=Path("out/visual-trial-auto"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    cache = args.out / "detection"
    if not args.reuse:
        infer(args.video, args.model, cache)
    render(args.video, cache, args.out)
