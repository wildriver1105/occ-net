"""Replay CANOE's synchronized sample against a single fixed test destination."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from occnet.bev.destination import direct, WaterTrack, paint_band
from occnet.bev.foreground import RailTracker
from occnet.geometry import CameraModel
from occnet.route.navigation import Pose, ecef
from occnet.route.projection import View, Settings

SOURCE = "https://canoe-data.s3.amazonaws.com/canoe-2025-08-21-19-16/"
CREDIT = "CANOE · ASRL, University of Toronto · CC BY 4.0 · retimed, scaled, annotated"
# Estimate the water plane 15 cm below the median boat origin, not the GNSS altitude.
FREEBOARD = 0.15


def samples(folder):
    def read(name):
        return np.loadtxt(folder / (name + "_poses.csv"), skiprows=1, delimiter=",")

    cam, boat, nav = map(read, ("cam_left", "boat", "novatel"))
    if len(cam) != 720 or not np.all(
        (np.diff(cam[:, 0]) > 95000) & (np.diff(cam[:, 0]) < 105000)
    ):
        raise ValueError("Expected the 10 Hz CANOE sample")

    def sync(rows):
        if (
            rows[0, 0] > cam[0, 0]
            or rows[-1, 0] < cam[-1, 0]
            or np.any(np.diff(rows[:, 0]) <= 0)
        ):
            raise ValueError("Navigation timestamps do not cover this clip")
        return np.stack(
            [np.interp(cam[:, 0], rows[:, 0], col) for col in rows.T], axis=1
        )

    gps = np.degrees(sync(nav)[:, -3:-1])
    hull = sync(boat)

    # CANOE uses passive C1 @ C2 @ C3. Independently check with measured velocities.
    def orientation(data):
        basis = Rotation.from_euler("XYZ", -data[:, 4:7]).as_matrix()
        error = np.linalg.norm(
            (basis @ data[:, 13:16, None])[:, :, 0] - data[:, 7:10], axis=1
        )
        if error.max() > 0.01:
            raise ValueError("Unexpected pose convention")
        return basis

    basis = orientation(cam)
    forward = orientation(hull)[:, :, 0]
    heading = np.degrees(np.arctan2(forward[:, 0], forward[:, 1])) % 360
    lens = CameraModel(
        "left", 2048, 1152, np.loadtxt(folder / "P_cam.txt")[:3, :3], np.zeros(5)
    )
    water = np.median(hull[:, 3]) - FREEBOARD
    cfg = Settings(height_m=1, hfov_deg=lens.hfov_deg)
    views = []
    for i, (lat, lon) in enumerate(gps):
        v = View(Pose(lat, lon, heading[i], 0, 0), lens, cfg)
        v.basis = basis[i, [1, 0, 2]].copy()
        v.basis[2] *= -1
        v.eye = np.r_[cam[i, [2, 1]] - hull[i, [2, 1]], water - cam[i, 3]]
        views.append(v)
    return cam[:, 0], gps, hull[:, [2, 1]], heading, views


def analyze(folder):
    cache = folder / "detection"
    data = json.loads((cache / "inference.json").read_text())
    stamps, gps, ne, head, views = samples(folder)
    if data["sha256"] != hashlib.sha256((folder / "cam.mp4").read_bytes()).hexdigest():
        raise ValueError("Camera recording mismatch")
    destination = tuple(gps[-1])
    initial = views[0].local
    tracker = RailTracker()
    track = WaterTrack()
    records = []
    cap = cv2.VideoCapture(str(folder / "cam.mp4"))
    try:
        for i, (view, det) in enumerate(zip(views, data["frames"], strict=True)):
            ok, im = cap.read()
            if not ok or det["frame"] != i or im.shape[:2] != (1152, 2048):
                raise ValueError("Wrong frame or lens")
            maps = cv2.resize(cv2.imread(str(cache / f"{i:05}.png"), -1), (640, 360))
            own, hidden = tracker.update(maps, stamps[i] / 1e6, im)
            hidden |= (maps[:, :, 0] < 220) | (maps[:, :, 1] >= 48)
            mask = hidden.astype(np.uint8)
            for x, y in det["buoys"]:
                if not own[y, x]:
                    cv2.circle(mask, (x, y), 8, 1, -1)
            info, route = direct(view.local, head[i], destination)
            target = view.local.ne(ecef(destination))
            pos = initial.ne(view.local.origin)
            info.update(
                frame=i,
                t_s=(stamps[i] - stamps[0]) / 1e6,
                utc_us=int(stamps[i]),
                heading_deg=head[i],
                position=gps[i].tolist(),
                track_ne=pos.tolist(),
                eye_height_m=-view.eye[2],
                vector_error_m=float(np.linalg.norm(target - (ne[-1] - ne[i]))),
                pixels=[],
                detour=False,
            )
            if route is not None:
                uv = view.project(np.array([[*target, 0.0]]))[0]
                if np.isfinite(uv).all():
                    info["aim"] = uv.tolist()
                path = track.update(
                    info["t_s"], view, np.zeros(2), route[1], mask > 0, 1.2, 2.0
                )
                if path:
                    info.update(
                        pixels=path["pixels"].tolist(),
                        edges=path["edges"].tolist(),
                        outer=path["outer"].tolist(),
                        reach_m=path["reach_m"],
                        offset_m=path["offset_m"],
                        detour=path["detour"],
                    )
            records.append(info)
    finally:
        cap.release()
    return records


@lru_cache
def font(size, weight=5):
    return ImageFont.truetype(
        "/System/Library/Fonts/AppleSDGothicNeo.ttc", size, index=weight
    )


def draw(frame, r, trace):
    image = cv2.resize(frame, (1088, 612), interpolation=cv2.INTER_AREA)
    if r["pixels"]:
        paint_band(
            image,
            np.array(r["edges"]) * 1088 / 2048,
            np.array(r["outer"]) * 1088 / 2048,
        )
        pts = np.rint(np.array(r["pixels"]) * 1088 / 2048 * 16).astype(np.int32)
        for color, width in [((41, 13, 32), 7), ((174, 69, 255), 4)]:
            cv2.polylines(image, [pts], False, color, width, cv2.LINE_AA, shift=4)
    canvas = Image.new("RGB", (1440, 720), "#081823")
    canvas.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    d = ImageDraw.Draw(canvas, "RGBA")
    white, pink, muted, mint = "#f2f6fb", "#ff59b8", "#99b3c6", "#59e2c6"

    def label(x, y, s, size=21, c=white, anchor="lm"):
        d.text((x, y), s, fill=c, font=font(size), anchor=anchor)

    d.rounded_rectangle((20, 18, 358, 69), radius=12, fill=(4, 19, 33, 232))
    label(39, 43, "CANOE   /   전방 영상   ·   GNSS / INS", 20)
    d.rounded_rectangle((876, 18, 1067, 69), radius=12, fill=(4, 19, 33, 232))
    label(971, 43, f"{r['t_s']:05.1f}  /  72.0 s", 21, white, "mm")
    if "aim" in r:
        x, y = np.rint(np.array(r["aim"]) * 1088 / 2048).astype(int)
        d.rounded_rectangle(
            (x - 61, y - 78, x + 61, y - 42), radius=8, fill=(20, 11, 33, 225)
        )
        label(x, y - 60, "목적지 방향", 17, pink, "mm")
        d.line([(x, y - 42), (x, y - 12)], fill=pink, width=2)
        for color, rad in [("#210d20", 12), (pink, 10)]:
            d.ellipse((x - rad, y - rad, x + rad, y + rad), outline=color, width=3)
    status = (
        "목적지 반경 3 m 이내"
        if r["status"] == "arrived"
        else ("수면 후보 · 우회" if r["detour"] else "수면 후보 · 직진")
        if r["pixels"]
        else "수면 확인 범위 부족 · 표시 보류"
    )
    label(26, 645, status, 24, pink if r["pixels"] else white)
    label(
        1060,
        645,
        "가정 선폭 1.2 m   ·   양쪽 각 0.25 m 여유    /    조타용 아님",
        19,
        muted,
        "rm",
    )
    label(26, 688, CREDIT + "   ·   creativecommons.org/licenses/by/4.0/", 16, muted)
    label(1114, 43, "고정 목적지", 26)
    label(1410, 42, "진북 ↑", 18, muted, "rm")
    d.rounded_rectangle((1108, 79, 1420, 422), radius=12, fill="#102b39")

    def xy(ne):
        n, e = ne
        return (int(1319 + e * 6.6), int(112 - n * 6.6))

    for i in range(-3, 2):
        x = xy((0, i * 10))[0]
        d.line([(x, 85), (x, 414)], fill="#244252")
    for i in range(5):
        y = xy((-10 * i, 0))[1]
        d.line([(1113, y), (1415, y)], fill="#244252")
    start, goal, here = xy(trace[0]), xy(trace[-1]), xy(r["track_ne"])
    for i in range(0, 40, 2):
        d.line(
            [
                tuple(np.array(start) + (np.subtract(goal, start) * j / 40))
                for j in (i, i + 1)
            ],
            fill=muted,
            width=2,
        )
    if r["frame"] > 0:
        d.line([xy(n) for n in trace[: r["frame"] + 1]], fill=mint, width=3)
    d.line([here, goal], fill=pink, width=3)
    x, y = goal
    d.ellipse((x - 7, y - 7, x + 7, y + 7), outline=white, width=2, fill=pink)
    label(x + 18, y, "목적지", 17)
    x, y = here
    theta = math.radians(r["heading_deg"])
    d.polygon(
        [
            (x + length * math.sin(theta + a), y - length * math.cos(theta + a))
            for a, length in [(0, 14), (2.45, 10), (math.pi, 5), (-2.45, 10)]
        ],
        fill=white,
        outline="#142436",
    )
    label(1124, 105, "10 m", 15, muted)
    label(1114, 448, "실제 항적", 16, mint)
    label(1223, 448, "현재 직선", 16, pink)
    label(1331, 448, "초기 직선", 16, muted)
    for i, (title, value) in enumerate(
        [
            ("남은 직선거리", f"{r['distance_m']:.1f} m"),
            ("선수 방위", f"{r['heading_deg']:.1f}°"),
            ("목적지 방위", f"{r['bearing_deg']:.1f}°" if "bearing_deg" in r else "—"),
            (
                "선수 기준",
                ("우현" if r.get("relative_deg", 0) > 0 else "좌현")
                + f" {abs(r['relative_deg']):.1f}°"
                if "relative_deg" in r
                else "도착 반경",
            ),
        ]
    ):
        y = 505 + 54 * i
        label(1114, y, title, 19, muted)
        label(1410, y, value, 24, white if i != 3 else pink, "rm")
    return canvas


def render(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    records = analyze(folder)
    trace = [r["track_ne"] for r in records]
    report = dict(
        beam_m=1.2,
        side_margin_m=0.25,
        estimated_freeboard_m=FREEBOARD,
        source=SOURCE,
        credit=CREDIT,
        goal=records[0]["latlon"],
        frames=len(records),
        initial_m=records[0]["distance_m"],
        last_m=records[-1]["distance_m"],
        track_m=float(np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()),
        arrivals=sum(r["status"] == "arrived" for r in records),
        candidates=sum(bool(r["pixels"]) for r in records),
        detours=sum(r["detour"] for r in records),
        max_vector_error_m=max(r["vector_error_m"] for r in records),
    )
    print(report, flush=True)
    (out / "destination.json").write_text(json.dumps(report, indent=2))
    (out / "destination.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    cap = cv2.VideoCapture(str(folder / "cam.mp4"))
    try:
        with subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1440x720",
                "-r",
                "10",
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=" + SOURCE + " | " + CREDIT,
                str(out / "destination.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as proc:
            for r in records:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Incomplete video")
                proc.stdin.write(draw(frame, r, trace).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("out/destination-trial"))
    parser.add_argument("--out", type=Path, default=Path("out/route-suite"))
    parser.add_argument("--model", type=Path, default=Path("out/upernet-convnext-tiny"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        from visual_route_trial import infer

        infer(args.folder / "cam.mp4", args.model, args.folder / "detection")
    render(args.folder, args.out)
