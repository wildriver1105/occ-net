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
from transformers import UperNetForSemanticSegmentation

from buoy_areas import expand, groups
from buoy_routes import passage
from occnet.farms.detect import Detector


@torch.inference_mode()
def infer(video, model, out):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    net = (
        UperNetForSemanticSegmentation.from_pretrained(
            model, local_files_only=True, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    if device == "mps":
        net.half()
    ids = net.config.label2id
    water = [ids[k] for k in ("water", "sea", "river", "lake")]
    boat = [ids[k] for k in ("boat", "ship")]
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
            rgb = cv2.resize(frame, (768, 384), interpolation=cv2.INTER_AREA)[
                :, :, ::-1
            ]
            x = (rgb.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [
                0.229,
                0.224,
                0.225,
            ]
            x = torch.from_numpy(x).permute(2, 0, 1)[None].to(device, net.dtype)
            logits = net.decode_head(net.backbone(x).feature_maps)
            prob = logits.float().softmax(1)[0]
            maps = (
                torch.stack(
                    [prob[water].sum(0), prob[boat].sum(0), prob[ids["sky"]]], -1
                )
                .cpu()
                .numpy()
            )
            if not np.isfinite(maps).all():
                raise ValueError("Invalid probabilities")
            detections = detector.predict(image)
            number = len(frames)
            if not cv2.imwrite(
                str(out / f"{number:05d}.png"), np.rint(maps * 255).astype(np.uint8)
            ):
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
                    device,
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


# Hand-marked field of view for this specific clip, in 640x360 analysis pixels.
# The rail is below this band. The right edge has a fixed deck fitting.
TOP, BOTTOM, RIGHT = 130, 212, 600
SOURCE_SHA = "57ef78450dc5ac47c315c65df44e7be140e7ec13907777b9fa777eff7965586f"
SOURCE = "https://commons.wikimedia.org/wiki/File:Ferry_from_Bainbridge_Island_to_Seattle_-_20180805123748.webm"
CREDIT = (
    "Sikander Iqbal / CC BY-SA 4.0 / https://creativecommons.org/licenses/by-sa/4.0/"
)


def evaluate(maps, buoys, history, width=480, previous=None):
    water, boat, _ = cv2.split(maps)
    roi = np.zeros_like(water)
    roi[TOP:BOTTOM, :RIGHT] = 1
    vessels = ((boat >= 48) & (roi == 1)).astype(np.uint8)
    obstacles = groups(buoys, water.shape)
    for point in buoys:
        cv2.circle(obstacles, tuple(point), 5, 1, -1)
    blocked = expand(obstacles | vessels, 15) > 0
    free = (water >= 220) & ~blocked & (roi == 1)
    left = (640 - width) // 2
    trial = passage(free[TOP:BOTTOM, left : left + width])
    # Do not jump sideways to a ribbon that starts beyond the central approach.
    near = blocked[BOTTOM - 20 : BOTTOM, 290:350].any()
    reason = (
        "obstacle" if near else "insufficient_water" if trial is None else "candidate"
    )
    polygon = []
    if reason == "candidate":
        pixels = np.rint(trial[0] * [width - 1, BOTTOM - TOP - 1] + [left, TOP]).astype(
            np.int32
        )
        history.append(pixels)
        if len(history) < 5:
            reason = "confirming"
        else:
            smooth = np.rint(np.median(history, axis=0)).astype(np.int32)
            # Prefer a straight, centered ribbon of the same extent when the
            # entire footprint plus margin is visible. Never coast through a gap.
            safe = expand((~free).astype(np.uint8), 4) == 0
            centered = smooth.copy()
            for i, j in [(0, 3), (1, 2)]:
                centered[[i, j], 0] += 320 - int(centered[[i, j], 0].mean())
            footprint = cv2.fillPoly(np.zeros_like(water), [centered], 1)
            if not (footprint.astype(bool) & ~safe).any():
                smooth = centered
            if previous:
                last = np.array(previous, dtype=np.int32)
                smooth = last + np.clip(smooth - last, -2, 2)
            area = cv2.fillPoly(np.zeros_like(water), [smooth], 1)
            if (area.astype(bool) & ~safe).any():
                reason = "insufficient_water"
                history.clear()
            else:
                polygon = smooth.tolist()
    else:
        history.clear()
    outlines = cv2.findContours(vessels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    outlines = [p for p in outlines if cv2.contourArea(p) >= 18]
    result = dict(
        status=reason,
        polygon=polygon,
        vessel_regions=len(outlines),
        ignored_buoy_hits=sum(not int(roi[y, x]) for x, y in buoys),
    )
    return result, outlines


def analyze(cache):
    data = json.loads((cache / "inference.json").read_text())
    if data["sha256"] != SOURCE_SHA or len(data["frames"]) != 311:
        raise ValueError("The exclusion mask is only for the Seattle fixture")
    full, central = deque(maxlen=7), deque(maxlen=7)
    previous = None
    for record in data["frames"]:
        maps = cv2.imread(str(cache / f"{record['frame']:05d}.png"))
        if maps is None:
            raise ValueError("Missing scene probabilities")
        maps = cv2.resize(maps, (640, 360))
        baseline, _ = evaluate(maps, record["buoys"], full, 640)
        record["full_width_status"] = baseline["status"]
        result, contours = evaluate(maps, record["buoys"], central, previous=previous)
        previous = result["polygon"]
        record.update(result)
        yield record, contours


@lru_cache
def font(size, weight=4):
    return ImageFont.truetype(
        "/System/Library/Fonts/AppleSDGothicNeo.ttc", size, index=weight
    )


def draw(frame, record, contours):
    amber = (64, 180, 255)
    mint = (205, 246, 78)
    layer = frame.copy()
    for contour in contours:
        shape = contour * 2
        cv2.drawContours(layer, [shape], -1, amber, -1)
        cv2.drawContours(frame, [shape], -1, amber, 3, cv2.LINE_AA)
    if record["polygon"]:
        pts = np.array(record["polygon"], np.int32) * 2
        cv2.fillConvexPoly(layer, pts, mint)
        cv2.polylines(frame, [pts], True, mint, 2, cv2.LINE_AA)
        near = (pts[0] + pts[3]) // 2
        far = (pts[1] + pts[2]) // 2
        for color, weight in [((60, 70, 35), 5), ((245, 255, 245), 2)]:
            cv2.line(frame, near, far, color, weight, cv2.LINE_AA)
        for x, y in (np.int32(near * (1 - t) + far * t) for t in (0.21, 0.54, 0.84)):
            cv2.polylines(
                frame,
                [np.array([[x - 8, y + 5], [x, y - 2], [x + 8, y + 5]])],
                False,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
    cv2.addWeighted(layer, 0.26, frame, 0.74, 0, frame)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(image, "RGBA")
    ink = (6, 24, 37, 230)
    status = record["status"]
    msg = {
        "candidate": "가시 수면 · 통로 후보",
        "confirming": "연속 관측 확인 중",
        "obstacle": "중앙 장애물 · 표시 보류",
        "insufficient_water": "수면 근거 부족 · 표시 보류",
    }[status]
    accent = mint[::-1] if record["polygon"] else amber[::-1]
    pen.rounded_rectangle((25, 24, 346, 80), radius=12, fill=ink)
    pen.text((45, 52), "OCC NET", font=font(23, 6), anchor="lm", fill=mint[::-1])
    pen.text((169, 52), "영상 항로 테스트", font=font(21), anchor="lm", fill="white")
    pen.rounded_rectangle((932, 24, 1255, 80), radius=12, fill=ink)
    pen.ellipse((953, 46, 965, 58), fill=accent)
    pen.text((984, 52), msg, font=font(22, 6), anchor="lm", fill=accent)
    pen.rectangle((0, 626, 1280, 720), fill=ink)
    pen.text(
        (32, 655),
        "시애틀행 페리    /    영상 좌표만 사용    ·    항해용 아님",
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
        raise ValueError("Wrong video for this camera mask")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    cap = cv2.VideoCapture(str(video))
    try:
        with (
            encoder(out / "source.mp4") as original,
            encoder(out / "review.mp4") as marked,
        ):
            for record, contours in analyze(cache):
                ok, frame = cap.read()
                if (
                    not ok
                    or abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - record["time"])
                    > 0.002
                ):
                    raise ValueError("Timing mismatch")
                frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                raw = frame.tobytes()
                annotated = draw(frame, record, contours)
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
        roi=[0, TOP, RIGHT, BOTTOM],
        search_width=480,
        analysis_size=[640, 360],
        statuses=Counter(r["status"] for r in records),
        full_width=Counter(r["full_width_status"] for r in records),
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
    parser.add_argument("--out", type=Path, default=Path("out/visual-trial"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    cache = args.out / "detection"
    if not args.reuse:
        infer(args.video, args.model, cache)
    render(args.video, cache, args.out)
