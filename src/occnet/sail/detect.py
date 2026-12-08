"""Find draft stripes in an image and name them.

Two detectors share one output type, :class:`StripeDetection` — an ordered
polyline in pixels:

* :class:`ColorStripeDetector` — HSV thresholding plus a skeleton walk. No
  training, works on clean, distinctly coloured stripes.
* :class:`YoloStripeDetector` — a YOLO pose model that predicts K keypoints
  per stripe. Survives glare, shadows, creases and wet cloth, at the cost of
  training data (``occnet sail synth`` / ``occnet sail train``).

Neither detector knows *which* stripe it found. :func:`assign_stripes` does
that afterwards from geometry: the luff end of every stripe touches the mast,
so the end nearest the projected mast is the luff, and where that ray meets the
mast gives the stripe's height, which is matched against the configured
heights. That works the same for same-coloured stripes, which most real sails
have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..geometry import CameraModel
from .model import MastLine, StripeSpec

# HSV ranges (OpenCV: H 0-180). Red wraps around 0, so it has two.
COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 90, 60), (10, 255, 255)), ((168, 90, 60), (180, 255, 255))],
    "orange": [((10, 120, 90), (22, 255, 255))],
    "yellow": [((22, 90, 90), (36, 255, 255))],
    "green": [((38, 70, 40), (88, 255, 255))],
    "blue": [((95, 160, 40), (130, 255, 255))],
    "black": [((0, 0, 0), (180, 90, 55))],
}


@dataclass
class StripeDetection:
    points_px: np.ndarray  # (N,2) ordered along the stripe; luff first once assigned
    confidence: float = 1.0
    color: str | None = None
    name: str | None = None  # configured stripe this was matched to
    height_est_m: float | None = None
    source: str = "color"
    extra: dict = field(default_factory=dict)


def resample_polyline(pts: np.ndarray, n: int) -> np.ndarray:
    """``n`` points evenly spaced by arc length along a polyline."""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(pts[:1], n, axis=0)
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], axis=1)


def _longest_skeleton_path(skel: np.ndarray) -> np.ndarray | None:
    """Ordered (x, y) pixels along the longest path through a skeleton."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    ys, xs = np.nonzero(skel)
    if len(xs) < 3:
        return None
    idx = -np.ones(skel.shape, dtype=np.int64)
    idx[ys, xs] = np.arange(len(xs))
    rows, cols, wts = [], [], []
    h, w = skel.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
        nb = np.full(len(xs), -1)
        nb[ok] = idx[y2[ok], x2[ok]]
        m = nb >= 0
        rows.append(np.arange(len(xs))[m])
        cols.append(nb[m])
        wts.append(np.full(m.sum(), np.hypot(dy, dx)))
    r, c, wt = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
    g = coo_matrix((np.concatenate([wt, wt]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                   shape=(len(xs), len(xs))).tocsr()
    # Double sweep: farthest node from anywhere, then farthest from that.
    d0 = dijkstra(g, indices=0)
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    da, pred = dijkstra(g, indices=a, return_predecessors=True)
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return np.stack([xs[path], ys[path]], axis=1).astype(np.float64)


def _smooth(pts: np.ndarray, window: int) -> np.ndarray:
    if len(pts) < window * 2 + 1 or window < 1:
        return pts
    k = np.ones(2 * window + 1) / (2 * window + 1)
    pad = np.pad(pts, ((window, window), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(2)], axis=1)
    out[0], out[-1] = pts[0], pts[-1]
    return out


class ColorStripeDetector:
    """Stripes as thin, elongated blobs of a known colour."""

    def __init__(self, colors: list[str], n_points: int = 40, min_length_px: float = 25.0,
                 min_elongation: float = 4.0):
        unknown = [c for c in colors if c not in COLOR_RANGES]
        if unknown:
            raise ValueError(f"unknown stripe colour(s) {unknown}; known: {sorted(COLOR_RANGES)}")
        self.colors = list(dict.fromkeys(colors))
        self.n_points = n_points
        self.min_length_px = min_length_px
        self.min_elongation = min_elongation

    def mask(self, image: np.ndarray, color: str) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        m = np.zeros(image.shape[:2], np.uint8)
        for lo, hi in COLOR_RANGES[color]:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def detect(self, image: np.ndarray) -> list[StripeDetection]:
        from skimage.morphology import skeletonize

        out: list[StripeDetection] = []
        for color in self.colors:
            m = self.mask(image, color)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if max(w, h) < self.min_length_px:
                    continue
                comp = labels[y:y + h, x:x + w] == i
                path = _longest_skeleton_path(skeletonize(comp))
                if path is None:
                    continue
                length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                width = area / max(length, 1.0)
                if length < self.min_length_px or length / max(width, 1.0) < self.min_elongation:
                    continue
                path += [x, y]
                path = _smooth(path, window=max(1, int(width)))
                out.append(StripeDetection(
                    points_px=resample_polyline(path, self.n_points),
                    confidence=1.0, color=color, source="color",
                    extra={"width_px": float(width), "length_px": length},
                ))
        return out


class YoloStripeDetector:
    """Stripes as YOLO pose instances: one box plus K luff->leech keypoints.

    Needs the optional ``ultralytics`` dependency (AGPL-3.0):
    ``uv sync --extra sail-yolo``.
    """

    def __init__(self, weights: str | Path, conf: float = 0.25, kp_conf: float = 0.3,
                 device: str | None = None, imgsz: int = 640):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "the YOLO stripe detector needs ultralytics: uv sync --extra sail-yolo"
            ) from exc
        self.model = YOLO(str(weights))
        self.conf = conf
        self.kp_conf = kp_conf
        self.device = device
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[StripeDetection]:
        res = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, device=self.device,
                                 verbose=False)[0]
        out: list[StripeDetection] = []
        if res.keypoints is None or len(res.boxes) == 0:
            return out
        kxy = res.keypoints.xy.cpu().numpy()
        kcf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
        bconf = res.boxes.conf.cpu().numpy()
        for pts, cf, bc in zip(kxy, kcf, bconf):
            keep = cf >= self.kp_conf
            if keep.sum() < 5:
                continue
            out.append(StripeDetection(points_px=pts[keep].astype(np.float64), confidence=float(bc),
                                       source="yolo", extra={"kp_conf": cf[keep]}))
        return out


def make_detector(kind: str, stripes: list[StripeSpec], weights: str | Path | None = None,
                  device: str | None = None):
    if kind == "color":
        return ColorStripeDetector([s.color for s in stripes if s.color != "any"])
    if kind == "yolo":
        if not weights:
            raise ValueError("--detector yolo needs --weights (train one with `occnet sail train`)")
        return YoloStripeDetector(weights, device=device)
    raise ValueError(f"unknown detector {kind!r}; use 'color' or 'yolo'")


# ---------------------------------------------------------------- assignment

def pixel_rays(cam: CameraModel, T_boat_cam: np.ndarray, px: np.ndarray):
    """Camera centre and unit ray directions (boat frame) through pixels."""
    pts = np.asarray(px, np.float64).reshape(-1, 1, 2)
    if cam.model == "fisheye":
        norm = cv2.fisheye.undistortPoints(pts, cam.K, cam.dist[:4]).reshape(-1, 2)
    else:
        norm = cv2.undistortPoints(pts, cam.K, cam.dist).reshape(-1, 2)
    d_cam = np.concatenate([norm, np.ones((len(norm), 1))], axis=1)
    d = d_cam @ T_boat_cam[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return T_boat_cam[:3, 3].copy(), d


def _ray_line_closest(o: np.ndarray, d: np.ndarray, p: np.ndarray, u: np.ndarray):
    """Closest points between ray o + s d and line p + t u. Returns (point_on_line, gap)."""
    u = u / np.linalg.norm(u)
    w0 = o - p
    a, b, c = d @ d, d @ u, u @ u
    dd, e = d @ w0, u @ w0
    den = a * c - b * b
    if abs(den) < 1e-12:
        return p, float("inf")
    s = (b * e - c * dd) / den
    t = (a * e - b * dd) / den
    return p + t * u, float(np.linalg.norm((o + s * d) - (p + t * u)))


def assign_stripes(
    dets: list[StripeDetection],
    stripes: list[StripeSpec],
    cam: CameraModel,
    T_boat_cam: np.ndarray,
    mast: MastLine,
    max_height_error_m: float | None = None,
) -> list[StripeDetection]:
    """Orient each detection luff-first and match it to a configured stripe.

    Returns only the detections that were matched, each with ``name`` set.
    """
    from scipy.optimize import linear_sum_assignment

    from .render import project

    if not dets or not stripes:
        return []
    zs = np.linspace(mast.base[2], mast.top[2], 200)
    mast_px, mast_z = project(cam, T_boat_cam, np.stack([mast.point_at(z) for z in zs]))
    front = mast_z > 0.05
    mast_px = mast_px[front]
    u = mast.top - mast.base

    heights = []
    for det in dets:
        ends = det.points_px[[0, -1]]
        if len(mast_px):
            dist = [np.min(np.linalg.norm(mast_px - e, axis=1)) for e in ends]
            if dist[1] < dist[0]:
                det.points_px = det.points_px[::-1].copy()
        o, d = pixel_rays(cam, T_boat_cam, det.points_px[:1])
        on_mast, _ = _ray_line_closest(o, d[0], mast.base, u)
        det.height_est_m = float(on_mast[2])
        heights.append(det.height_est_m)

    hs = np.array([s.height_m for s in stripes])
    if max_height_error_m is None:
        gaps = np.diff(np.sort(hs))
        max_height_error_m = max(0.5, 0.45 * float(gaps.min())) if len(gaps) else 2.0
    cost = np.abs(np.array(heights)[:, None] - hs[None, :])
    for i, det in enumerate(dets):
        for j, s in enumerate(stripes):
            if s.color != "any" and det.color is not None and det.color != s.color:
                cost[i, j] += 1e6
    rows, cols = linear_sum_assignment(cost)
    out = []
    for i, j in zip(rows, cols):
        if cost[i, j] <= max_height_error_m:
            dets[i].name = stripes[j].name
            out.append(dets[i])
    return sorted(out, key=lambda d: [s.name for s in stripes].index(d.name))
