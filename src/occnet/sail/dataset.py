"""Synthetic training data for the YOLO stripe detector, and the training call.

Each image is a randomised sail (size, shape, cloth, sky, lighting, stripe
count, colour and width) seen from a randomised deck camera. Every stripe is
one YOLO pose instance of class 0 with K keypoints at equal chord fractions,
luff first. Ground truth (camera, pose, sail parameters, true metrics) is
written next to every label so the detector can be scored end to end, not just
on keypoint error.

Synthetic data only gets a detector started. Real footage differs in ways a
renderer does not capture (creases, reflections, battens, crew), so add real
labelled frames in the same YOLO pose format to ``images/`` and ``labels/``
and fine-tune.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..geometry import CameraModel
from .model import SailShape, StripeSpec, look_at
from .render import STRIPE_BGR, RenderStyle, render_sail

N_KEYPOINTS = 11
SIZES = [(960, 720), (1280, 720), (1024, 768), (720, 960)]


def random_scene(rng: np.random.Generator):
    shape = SailShape.random(rng)
    n = int(rng.integers(3, 6))
    fr = np.sort(rng.uniform(0.12, 0.9, n))
    fr = fr[np.concatenate([[True], np.diff(fr) > 0.08])]
    if rng.random() < 0.6:  # most real sails: every stripe the same colour
        colors = [str(rng.choice(list(STRIPE_BGR)))] * len(fr)
    else:
        colors = [str(c) for c in rng.choice(list(STRIPE_BGR), len(fr))]
    width = rng.uniform(0.025, 0.08)
    stripes = [StripeSpec(f"s{i}", float(f * shape.luff_m), c, width) for i, (f, c) in enumerate(zip(fr, colors))]

    w, h = SIZES[int(rng.integers(len(SIZES)))]
    cam = CameraModel.guess("synth", w, h, hfov_deg=float(rng.uniform(65, 115)))
    f, lw = shape.foot_chord_m, shape.leeward
    eye = np.array([rng.uniform(-0.1, 0.5) * f, -rng.uniform(0.3, 0.9) * f * lw, rng.uniform(-1.2, 0.2)])
    if rng.random() < 0.25:  # some cameras on the leeward side
        eye[1] *= -1
    target = np.array([rng.uniform(0.25, 0.55) * f, rng.uniform(-0.2, 0.5) * lw,
                       rng.uniform(0.3, 0.6) * shape.luff_m])
    roll = rng.uniform(0, 2 * np.pi)
    up = np.array([np.cos(roll), np.sin(roll) * 0.3, np.sin(roll)])
    try:
        T = look_at(eye, target, up=up)
    except ValueError:
        T = look_at(eye, target, up=(1.0, 0.0, 0.0))
    return shape, stripes, cam, T


def yolo_line(kp: np.ndarray, vis: np.ndarray, w: int, h: int, pad: float) -> str | None:
    if vis.sum() < 4:
        return None
    v = kp[vis]
    x0, y0 = np.clip(v.min(0) - pad, 0, [w - 1, h - 1])
    x1, y1 = np.clip(v.max(0) + pad, 0, [w - 1, h - 1])
    if (x1 - x0) * (y1 - y0) < 64:
        return None
    parts = [0, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
    for (x, y), ok in zip(kp, vis):
        parts += [x / w, y / h, 2] if ok else [0.0, 0.0, 0]
    return " ".join(str(p) if isinstance(p, int) else f"{p:.6f}" for p in parts)


def _make_one(args) -> int:
    out, split, i, seed = args
    rng = np.random.default_rng(seed)
    shape, stripes, cam, T = random_scene(rng)
    r = render_sail(shape, stripes, cam, T, style=RenderStyle.random(rng), rng=rng, n_keypoints=N_KEYPOINTS)
    lines, truth = [], []
    for s in r.stripes:
        line = yolo_line(s.keypoints_px, s.visible, cam.width, cam.height, pad=max(4.0, s.thickness_px))
        if line:
            lines.append(line)
            truth.append({"name": s.name, "keypoints_px": s.keypoints_px.tolist(), **s.truth})
    stem = f"{i:06d}"
    cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), r.image,
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    (out / "truth" / split / f"{stem}.json").write_text(json.dumps({
        "camera": cam.to_dict(), "T_boat_cam": T.tolist(),
        "shape": {k: (list(v) if isinstance(v, tuple) else v) for k, v in shape.__dict__.items()},
        "stripes": [s.to_dict() for s in stripes], "truth": truth,
    }))
    return len(lines)


def write_dataset(out: str | Path, n_train: int = 3000, n_val: int = 300, seed: int = 0,
                  workers: int | None = None) -> Path:
    out = Path(out)
    for split in ("train", "val"):
        for sub in ("images", "labels", "truth"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
    jobs = [(out, "train", i, seed * 1_000_003 + i) for i in range(n_train)]
    jobs += [(out, "val", i, seed * 1_000_003 + 10_000_000 + i) for i in range(n_val)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        n_inst = sum(ex.map(_make_one, jobs, chunksize=16))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"kpt_shape: [{N_KEYPOINTS}, 3]\n"
        # Mirroring an image keeps luff as luff, so keypoints map to themselves.
        f"flip_idx: {list(range(N_KEYPOINTS))}\n"
        "names:\n  0: stripe\n"
    )
    print(f"wrote {n_train} train + {n_val} val images, {n_inst} stripe instances -> {out}")
    return out / "data.yaml"


def train(data_yaml: str | Path, model: str = "yolo11n-pose.pt", epochs: int = 40, imgsz: int = 640,
          batch: int = 16, device: str | None = None, project: str = "out/sail_yolo",
          name: str = "stripes"):
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("training needs ultralytics: uv sync --extra sail-yolo") from exc
    if device is None:
        import torch

        device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(model)
    return yolo.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                      project=str(Path(project).resolve()), name=name, exist_ok=True,
                      degrees=10.0, fliplr=0.5, mosaic=0.5, hsv_h=0.02, plots=True)
