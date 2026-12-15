"""Render fixed buoys from cameras moving with hull heave and mast flex."""

import math
import cv2
import numpy as np

from ..farms.detect import Contact
from ..geometry import CameraModel
from ..route.navigation import Local, Timeline, ecef
from ..route.projection import View, rotation
from .engine import Exposure

ORIGIN = Local(35, 129)
BUOYS = np.array(
    [(n, e) for n in range(26, 46, 5) for e in range(-24, -8, 4)]
    + [(n, e) for e in range(25, 45, 5) for n in range(3, 20, 4)]
    + [(20, 9), (41, 14), (12, -7)]
)
COURSE = ecef(
    [ORIGIN.latlon(np.array(p)) for p in [(-24, 0), (6, 0), (32, 5), (65, 5)]]
)


def sample(t):
    lat, lon = ORIGIN.latlon(np.array([3 * math.sin(t / 7), 1.5 * math.sin(t / 6)]))
    return dict(
        timestamp=t,
        lat=lat,
        lon=lon,
        heading_deg=(8 + 12 * math.sin(t / 8)) % 360,
        ref="True",
        roll_deg=26 * math.sin(t / 4),
        pitch_deg=4 * math.sin(t / 2),
        heave_m=0.42 * math.sin(1.25 * t),
    )


def render(view, t):
    # Sky and sea are synthetic, with the true horizon of the moving camera.
    h, w = view.cam.height, view.cam.width
    y, x = np.indices((h, w))
    rays = view.rays(np.column_stack([x[::4, ::4].ravel(), y[::4, ::4].ravel()]) + 1.5)
    d = cv2.resize((rays @ view.basis[2]).reshape(y[::4, ::4].shape), (w, h))
    water = np.clip(d * 3, 0, 1)
    sky = np.clip(-d * 2.5, 0, 1)
    waves = (np.sin(y * 1.7 + x * 0.06 + t) + np.cos(x * 0.12 + y * 2.7 - t)) * 6
    sea = (
        np.array([156, 134, 66]) - water[:, :, None] * [70, 83, 51] + waves[:, :, None]
    )
    frame = np.where(
        (d > 0)[:, :, None], sea, [238, 232, 213] - sky[:, :, None] * [35, 82, 124]
    )
    frame = np.uint8(frame)
    ne = view.local.ne(ORIGIN.origin) + BUOYS
    pixels = view.project(np.column_stack([ne, np.zeros(len(ne))]))
    hits = []
    for (u, v), point in zip(pixels, ne, strict=True):
        if not np.isfinite(u):
            continue
        r = max(2, round(100 / np.linalg.norm(point)))
        cv2.circle(frame, (round(u), round(v) - r), r, (19, 107, 246), -1, cv2.LINE_AA)
        hits.append(Contact(float(u), float(v), 1.0, 0.92))
    return frame, hits


def simulated(profile, t):
    rows = [sample(t + i / 10) for i in range(-2, 3)]
    for name, spec in profile.vessel.reef_sensors.items():
        # Simulated travel is generated only for configured channels. The detector
        # receives the same individual trim packets as on a live TCP connection.
        step = (t / 60) % (2 * (len(spec["marks"]) - 1))
        step = min(step, 2 * (len(spec["marks"]) - 1) - step)
        a = min(int(step), len(spec["marks"]) - 2)
        fraction = min(1, max(0, (step - a - 0.75) * 5))
        lo, hi = spec["marks"][a : a + 2]
        rows.append(
            dict(
                type="trim",
                name=name,
                timestamp=t,
                unit=spec.get("unit", "mm"),
                src=profile.sensors.get("sources", {}).get("trim/" + name, "demo"),
                zero_id=spec.get("zero_id", ""),
                value=lo + (hi - lo) * fraction,
            )
        )
    rows.extend(
        [
            dict(type="stw", timestamp=t, stw_kn=6.4 + 0.4 * math.sin(t / 8)),
            dict(type="rudder", timestamp=t, angle_deg=4 + 2 * math.sin(t / 3)),
            dict(type="wave", timestamp=t, hs_m=0.8 + 0.15 * math.cos(t / 10)),
        ]
    )
    for i in range(24):
        stamp = t - i / 2
        rows.append(
            dict(
                type="wind",
                timestamp=stamp,
                ref="True(water)",
                speed_kn=17 + 7 * math.sin(stamp / 16),
                angle_deg=45,
            )
        )
    timeline = Timeline(None, profile.settings(next(iter(profile.cameras))), rows=rows)
    frames = []
    for idx, name in enumerate(profile.cameras):
        cfg = profile.settings(name)
        if cfg.intrinsics:
            lens = CameraModel.load(cfg.intrinsics)
            divisor = math.gcd(lens.width, lens.height)
            multiple = max(1, round(640 * divisor / lens.width))
            cam = lens.scaled(
                lens.width // divisor * multiple, lens.height // divisor * multiple
            )
        else:
            cam = cfg.camera(640, 360)
        view = View(timeline.pose(t), cam, cfg)
        # Independent physical motion. The estimator only sees the resulting pixels.
        view.eye[2] -= sample(t)["heave_m"]
        # A calm departure interval before the oscillations grow.
        gain = min(1.0, max(0.0, (t - 5) / 2))
        flex = rotation(
            0,
            gain * 1.4 * math.sin(t * 1.8 + idx),
            gain * 1.7 * math.cos(t * 1.4 + idx),
        )
        view.basis = (view.basis[:, [2, 0, 1]] @ flex)[:, [1, 2, 0]]
        model = profile.cameras[name]
        if model.pivot_frd_m is not None:
            pose = timeline.pose(t)
            arm = np.subtract(model.position_frd_m, model.pivot_frd_m)
            mount = rotation(cfg.yaw_deg, cfg.pitch_deg, cfg.roll_deg)
            moved = mount @ flex @ mount.T @ arm
            view.eye += rotation(pose.heading, pose.pitch, pose.roll) @ (moved - arm)
        frames.append(Exposure(name, t, *render(view, t)))
    return frames, timeline
