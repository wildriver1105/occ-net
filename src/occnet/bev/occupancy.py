"""Sparse conditional occupancy field for rectified stereo replay.

Metric observations select horizontal columns. A small trained decoder queries
height within each column. Missing evidence is never a free-space observation.
"""

from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

CELL = 0.3
HEIGHTS = np.arange(-6, 31, dtype=np.float32) * 0.05
WEIGHTS = Path(__file__).with_name("occupancy_v1.npz")


def features(low, mid, high, water, query):
    return np.stack(
        np.broadcast_arrays(
            query, query - mid, query - low, query - high, mid, high - low, water
        ),
        axis=-1,
    ).astype(np.float32)


class Decoder:
    def __init__(self):
        with np.load(WEIGHTS, allow_pickle=False) as data:
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]

    def __call__(self, low, mid, high, water):
        x = features(low[:, None], mid[:, None], high[:, None], water[:, None], HEIGHTS)
        for i, (w, b) in enumerate(self.layers):
            if i:
                np.maximum(x, 0, out=x)
            x = x @ w.T + b
        p = np.exp(x - x.max(axis=-1, keepdims=True))
        return p / p.sum(axis=-1, keepdims=True)


def stereo_depth(left, right, fx, baseline, *, max_depth=14):
    """Half-resolution, left-registered optical Z in metres. Zero means unknown."""
    if (
        left.shape != right.shape
        or left.ndim != 2
        or left.dtype != np.uint8
        or right.dtype != np.uint8
        or not np.isfinite([fx, baseline]).all()
        or min(fx, baseline) <= 0
    ):
        raise ValueError("Need a calibrated rectified grayscale pair")
    h, w = left.shape
    matcher = cv2.StereoSGBM_create(
        numDisparities=64,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=12,
        speckleWindowSize=60,
        speckleRange=1,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    # Ignore upper sky and the bottom instrument strip.
    band = slice(h // 3, 7 * h // 8)
    left_roi, right_roi = left[band], right[band]
    d = matcher.compute(left_roi, right_roi).astype(np.float32) / 16
    rev = matcher.compute(right_roi[:, ::-1], left_roi[:, ::-1])[:, ::-1] / 16
    xr = np.clip(np.arange(w) - np.rint(d).astype(int), 0, w - 1)
    err = abs(np.take_along_axis(rev, xr, axis=1) - d)
    img = left_roi.astype(np.float32)
    variance = cv2.blur(img**2, (7, 7)) - cv2.blur(img, (7, 7)) ** 2
    ok = (
        (d > 0)
        & (err <= 0.75)
        & (variance >= 16)
        & (abs(d - cv2.medianBlur(d, 5)) <= 0.75)
    )
    depth = np.zeros_like(left, np.float32)
    np.divide(fx * baseline, d, out=depth[band], where=ok)
    depth[(depth < 1.5) | (depth > max_depth)] = 0
    return depth


def columns(view, depth, maps, hidden):
    """Lift rectified depths and robustly pool surface observations in N/E."""
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    cam = view.cam
    u = (x + 0.5) * cam.width / depth.shape[1]
    v = (y + 0.5) * cam.height / depth.shape[0]
    iy = (v * hidden.shape[0] / cam.height).astype(int)
    ix = (u * hidden.shape[1] / cam.width).astype(int)
    xyz = np.column_stack(
        ((u - 0.5 - cam.K[0, 2]) * z / cam.fx, (v - 0.5 - cam.K[1, 2]) * z / cam.fy, z)
    )
    ned = xyz @ view.basis.T + view.eye
    h = -ned[:, 2]
    valid = (
        (~hidden[iy, ix])
        & (maps[iy, ix, 2] < 128)
        & (h >= -0.35)
        & (h <= 1.6)
        & (np.sum(ned[:, :2] ** 2, axis=1) <= 14**2)
    )
    ne = ned[valid, :2]
    height = h[valid]
    water = maps[iy[valid], ix[valid], 0] / 255
    grid = np.floor(ne / CELL).astype(int)
    key = grid[:, 0] * 128 + grid[:, 1]
    idx = np.lexsort((height, key))
    _, start, n = np.unique(key[idx], return_index=True, return_counts=True)
    keep = n >= 12
    start, n = start[keep], n[keep]
    center = (grid[idx[start]] + 0.5) * CELL
    lo, med, hi = [
        height[idx[start + np.floor((n - 1) * q).astype(int)]] for q in (0.1, 0.5, 0.9)
    ]
    # Mean semantic confidence, using the same selected points in each cell.
    cs = np.r_[0, np.cumsum(water[idx])]
    return center, lo, med, hi, (cs[start + n] - cs[start]) / n, n


class Hazards:
    """Extra constraints in local NE, independent of the image water mask."""

    def __init__(self, solids, crests, heights):
        self.solids = cKDTree(solids) if len(solids) else None
        self.crests = cKDTree(crests) if len(crests) else None
        self.heights = heights

    @classmethod
    def fuse(cls, visual, radar_ne):
        """Late fusion. Radar supports a column but provides no vertical extent."""
        if not len(radar_ne):
            return visual
        result = cls([], [], []) if visual is None else cls([], [], visual.heights)
        if visual is not None:
            result.crests = visual.crests
            if visual.solids is not None:
                radar_ne = np.vstack((visual.solids.data, radar_ne))
        result.solids = cKDTree(radar_ne)
        return result

    def assess(self, path, beam, length):
        # Circumscribe the turning hull plus half a cell diagonal. Include
        # the approach before the first visible station and between samples.
        step = np.linalg.norm(np.diff(path, axis=0), axis=1).max(initial=0)
        radius = np.hypot(length / 2, beam / 2 + 0.25) + CELL / np.sqrt(2) + step / 2
        if self.solids is not None and (self.solids.query(path)[0] <= radius).any():
            return None
        if self.crests is None:
            return 0.0
        ids = self.crests.query_ball_point(path, radius, return_sorted=False)
        hits = [j for row in ids for j in row]
        return float(max(self.heights[hits])) if hits else 0.0


class Field:
    """Per-stream temporal confirmation in Earth coordinates."""

    def __init__(self):
        self.model = Decoder()
        self.last = None

    def estimate(self, t, view, heading, ne, lo, mid, hi, water, n):
        # Robust local datum compensates for waterline bias and heave.
        anchor = (water >= 0.9) & (hi - lo < 0.15) & (abs(mid) < 0.3)
        datum = (
            float(np.clip(np.median(mid[anchor]), -0.2, 0.2))
            if anchor.sum() >= 40
            else 0.0
        )
        lo, mid, hi = lo - datum, mid - datum, hi - datum
        p = self.model(lo, mid, hi, water)
        wet = (p[:, :, 1].max(axis=1) >= 0.6) & (water >= 0.65)
        height = HEIGHTS[p[:, :, 1].argmax(axis=1)]
        hard = (p[:, :, 2] > 0.85) & (HEIGHTS >= 0.10)
        solid = (hard.sum(axis=1) >= 2) & (hi >= 0.2) & (n >= 16)
        crest = wet & (height >= 0.2) & (hi - lo < 0.2) & (n >= 16)
        # Require neighbouring surface cells for a crest, unlike a thin post.
        if crest.any():
            crest[crest] = (
                cKDTree(ne[crest]).query_ball_point(ne[crest], 0.55, return_length=True)
                >= 3
            )
        current = []
        confirmed = []
        for k, mask in enumerate([solid, crest]):
            world = view.local.origin + ne[mask] @ view.local.axes
            current.append(cKDTree(world))
            keep = np.zeros_like(mask)
            if self.last is not None and 0 < t - self.last[0] <= 0.45:
                radius = 0.55 if k == 0 else 0.55 + 2 * (t - self.last[0])
                keep[mask] = self.last[1][k].query(world)[0] <= radius
            confirmed.append(keep)
        self.last = (t, current)
        blocked, waves = confirmed
        hazards = (
            Hazards(ne[blocked], ne[waves], height[waves])
            if blocked.any() or waves.any()
            else None
        )
        a = np.radians(heading)
        fr = ne @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        top = np.where(solid, np.max(np.where(hard, HEIGHTS, 0), axis=1), height)

        def contact(mask):
            if not mask.any():
                return None
            i = np.flatnonzero(mask)[np.argmin(np.linalg.norm(ne[mask], axis=1))]
            return dict(
                forward_m=round(float(fr[i, 0]), 2),
                right_m=round(float(fr[i, 1]), 2),
                distance_m=round(float(np.linalg.norm(ne[i])), 2),
                height_m=round(float(top[i]), 2),
            )

        # Compact top surface for replay, in cm. Unknown cells are omitted.
        known = wet | solid
        kind = np.select([blocked, waves, solid, crest], [2, 1, 3, 4], default=0)
        cells = np.column_stack((np.rint(fr * 100), np.rint(top * 100), kind)).astype(
            int
        )
        info = dict(
            status="ok" if known.any() else "unknown",
            water_cells=int(wet.sum()),
            solid_cells=int(blocked.sum()),
            crest_cells=int(waves.sum()),
            datum_m=round(datum, 3),
            relative=bool(anchor.sum() >= 40),
            nearest_solid=contact(blocked),
            nearest_crest=contact(waves),
            surface_p90_m=round(float(np.percentile(height[wet], 90)), 2)
            if wet.any()
            else None,
            cells=cells[known].tolist(),
        )
        return hazards, info


class StereoReplay:
    """Exact exposure pairing only. A dropout resets temporal evidence."""

    def __init__(self, folder):
        self.folder = folder
        transform = np.loadtxt(folder / "T_cam_left_cam_right.txt")
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Invalid stereo calibration")
        self.baseline = transform[0, 3]
        expected = np.eye(4)
        expected[0, 3] = self.baseline
        if self.baseline <= 0 or not np.allclose(transform, expected, atol=1e-6):
            raise ValueError("Expected rectified horizontal CANOE stereo")
        self.field = Field()

    def measure(self, reading, image):
        """Stateless stereo can run alongside semantic inference."""
        start = time.monotonic()
        view = reading.view
        size = (view.cam.width // 2, view.cam.height // 2)
        path = self.folder / f"{reading.utc_us}.png"
        cached = self.folder / "half" / path.name
        pair = cached if cached.is_file() else path
        right = cv2.imread(str(pair), 0) if pair.is_file() else None
        expected = size[::-1] if pair == cached else (view.cam.height, view.cam.width)
        if (
            right is None
            or right.shape != expected
            or image is None
            or image.shape[:2] != (view.cam.height, view.cam.width)
            or np.any(view.cam.dist)
        ):
            return reading.utc_us, None, 0.0
        left = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2GRAY)
        depth = stereo_depth(
            left, cv2.resize(right, size), view.cam.fx / 2, self.baseline
        )
        return reading.utc_us, depth, time.monotonic() - start

    def update(self, reading, image, maps, hidden, measurement=None):
        stamp, depth, elapsed = (
            measurement if measurement is not None else self.measure(reading, image)
        )
        if stamp != reading.utc_us or depth is None:
            self.field.last = None
            return None, dict(status="missing_pair")
        start = time.monotonic()
        view = reading.view
        hazards, info = self.field.estimate(
            reading.utc_us / 1e6,
            view,
            reading.pose.heading,
            *columns(view, depth, maps, hidden),
        )
        info["stereo_ms"] = round(1000 * elapsed, 2)
        info["ms"] = round(1000 * (elapsed + time.monotonic() - start), 2)
        return hazards, info
