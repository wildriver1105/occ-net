"""Replay a planned route against video exposures, logging alignment diagnostics."""

import csv
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .navigation import (
    Timeline,
    Unavailable,
    coordinates,
    ecef,
    number,
    read_csv,
    read_route,
    timestamp,
)
from .projection import Settings, View


def observations(path, width, height, fixed):
    by_frame = defaultdict(list)
    if path:
        for row in read_csv(path):
            i = int(row["frame"])
            u, v = number(row["u"]), number(row["v"])
            if i < 0 or not (0 <= u < width and 0 <= v < height):
                raise ValueError(f"Point outside recording at frame {i}")
            if fixed:
                coordinates(row)
                number(row.get("height_m") or 0)
            by_frame[i].append((row, u, v))
    return by_frame


def stats(values):
    if not values:
        return None
    data = np.asarray(values)
    return dict(
        n=len(data),
        median=float(np.median(data)),
        p95=float(np.percentile(data, 95)),
        rms=float(np.sqrt(np.mean(data**2))),
        max=float(data.max()),
    )


def frame_clock(cap, index, times):
    if times is not None:
        row = next(times, None)
        if row is None or int(row["frame"]) != index:
            raise ValueError(f"Expected frame {index} in frame times CSV")
        return timestamp(row["timestamp"])
    pts = number(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
    if pts < 0:
        raise ValueError("Invalid PTS. Supply --frame-times")
    return pts


def draw(img, index, status, estimated, xte, paths, dots):
    w = img.shape[1]
    thick = max(2, round(w / 380))
    for color, stroke in (((48, 34, 13), thick + 4), ((255, 175, 24), thick)):
        cv2.polylines(img, paths, False, color, stroke, cv2.LINE_AA)
    for actual, predicted in dots:
        cv2.drawMarker(
            img, actual, (45, 218, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA
        )
        if predicted is not None:
            cv2.line(img, actual, predicted, (212, 234, 255), 1, cv2.LINE_AA)
            cv2.circle(img, predicted, 7, (224, 84, 249), 2, cv2.LINE_AA)
    scale = max(0.38, min(w / 1450, 1.1))
    label = f"REPLAY   #{index}   PLAN"
    if estimated:
        label += "   EST. LENS"
    info = f"XTE {xte:+.2f} m    " if xte is not None else ""
    info += status.upper().replace("_", " ")
    for n, line in enumerate((label, info)):
        pos = (12, round((32 + 34 * n) * scale) + 6)
        color = (248, 248, 248) if n == 0 or paths else (49, 193, 255)
        cv2.putText(
            img,
            line,
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (15, 22, 30),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img, line, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
        )


def replay(
    video: Path,
    log: Path,
    route: Path,
    config: Path,
    out: Path,
    *,
    start=None,
    offset_s=0,
    frame_times=None,
    marks=None,
    sightings=None,
    landmarks=None,
    landmark_profile=None,
    camera="bow",
):
    if landmark_profile and not landmarks:
        raise ValueError("--landmark-profile requires --landmarks")
    cfg = Settings.load(config, camera)
    timeline = Timeline(log, cfg)
    plan = ecef(read_route(route))
    if frame_times and start is not None:
        raise ValueError("Use --start or --frame-times, not both")
    if not frame_times and start is None and timeline.times["position"][0] > 1e9:
        raise ValueError("Absolute sensor clock requires --start or --frame-times")
    start = timestamp(start) if start is not None else 0.0
    offset_s = number(offset_s) + cfg.offset_s
    counts = Counter()
    distances, errors, features = [], [], []
    rejected = Counter()
    with ExitStack() as stack:
        times = read_csv(frame_times) if frame_times else None
        if times is not None:
            stack.callback(times.close)
        cap = cv2.VideoCapture(str(video))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {video}")
        w, h = (
            int(cap.get(prop))
            for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        fps = number(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or min(w, h) <= 0 or w % 2 or h % 2:
            raise ValueError("Expected even video dimensions and positive FPS")
        cam = cfg.camera(w, h)
        known = observations(marks, w, h, True)
        contacts = observations(sightings, w, h, False)
        out.mkdir(parents=True, exist_ok=False)
        tracker = None
        if landmarks:
            from ..landmarks.tracker import Tracker

            tracker = Tracker(landmarks, landmark_profile, out, camera, cfg, cam)
            stack.callback(tracker.finish)
        writer = cv2.VideoWriter(
            str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
        stack.callback(writer.release)
        if not writer.isOpened():
            raise ValueError("Cannot create MP4 output")

        def table(name, fields):
            handle = stack.enter_context((out / name).open("x", newline=""))
            result = csv.writer(handle)
            result.writerow(fields.split())
            return result

        frames = table(
            "frames.csv",
            "frame timestamp status lat lon heading_true_deg pitch_deg roll_deg leg xte_m distance_m",
        )
        residuals = table(
            "residuals.csv",
            "frame timestamp id status u v predicted_u predicted_v du_px dv_px error_px",
        )
        index = 0
        previous = None
        base = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            raw = frame_clock(cap, index, times)
            if index == 0 and times is None:
                base = start - raw
            t = raw + base + offset_s
            if previous is not None and t <= previous:
                raise ValueError(
                    f"Non-increasing video time at frame {index}. Supply --frame-times"
                )
            previous = t
            pose = view = leg = xte = distance = None
            paths, dots = [], []
            try:
                pose = timeline.pose(t)
                if tracker:
                    pose, view = tracker.process(img, index, t, pose)
                else:
                    view = View(pose, cam, cfg)
                leg, xte, distance, paths = view.plan(plan)
                distances.append(distance)
                status = "visible" if paths else "out_of_view"
            except Unavailable as exc:
                status = str(exc)
                if tracker and view is None:
                    tracker.missing(index, t, status)
                view = None
            for row, u, v in known.pop(index, []):
                predicted = None
                result = [None] * 5
                reason = status
                if view:
                    pixel = view.marker(
                        *coordinates(row), number(row.get("height_m") or 0)
                    )
                    reason = "not_visible"
                    if np.isfinite(pixel).all():
                        du, dv = pixel - [u, v]
                        error = float(np.hypot(du, dv))
                        errors.append(error)
                        predicted = tuple(np.rint(pixel).astype(int))
                        result = [*pixel, du, dv, error]
                        reason = "measured"
                residuals.writerow([index, t, row.get("id", ""), reason, u, v, *result])
                dots.append(((round(u), round(v)), predicted))
            for row, u, v in contacts.pop(index, []):
                try:
                    if view is None:
                        raise Unavailable(status)
                    lat, lon, rng = view.water_point(u, v)
                    features.append(
                        dict(
                            type="Feature",
                            geometry=dict(type="Point", coordinates=[lon, lat]),
                            properties=dict(
                                frame=index,
                                timestamp=t,
                                id=row.get("id", ""),
                                range_m=rng,
                                u=u,
                                v=v,
                                status="unverified",
                                method="water_plane",
                            ),
                        )
                    )
                except Unavailable as exc:
                    rejected[str(exc)] += 1
            counts[status] += 1
            frames.writerow(
                [
                    index,
                    t,
                    status,
                    *(asdict(pose).values() if pose else [None] * 5),
                    leg,
                    xte,
                    distance,
                ]
            )
            draw(img, index, status, not cfg.intrinsics, xte, paths, dots)
            writer.write(img)
            index += 1
        if (
            not index
            or known
            or contacts
            or (times is not None and next(times, None) is not None)
        ):
            raise ValueError(
                "Empty recording or frame indices do not match video length"
            )
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected > index:
            raise ValueError(
                f"Decoder stopped after {index} of {expected} reported frames"
            )
    report = dict(
        frames=index,
        status=dict(counts),
        visible_fraction=counts["visible"] / index,
        distance_to_plan_m=stats(distances),
        reprojection_px=stats(errors),
        water_contacts=len(features),
        rejected_contacts=dict(rejected),
        offset_s=offset_s,
        first_frame_s=start if frame_times is None else None,
        settings=asdict(cfg),
        camera=cam.to_dict(),
        inputs={
            k: str(v)
            for k, v in dict(
                video=video,
                log=log,
                route=route,
                frame_times=frame_times,
                marks=marks,
                sightings=sightings,
                landmarks=landmarks,
                landmark_profile=landmark_profile,
            ).items()
            if v
        },
    )
    for name, data in (
        ("observations.geojson", dict(type="FeatureCollection", features=features)),
        ("summary.json", report),
    ):
        (out / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    return report
