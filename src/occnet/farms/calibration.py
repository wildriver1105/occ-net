"""Compare independent passes in a common metric frame and fit a rigid mount.

Fix the selected contact pixels and the triangle connectivity before fitting.
A trial correction cannot win by hiding difficult detections below the horizon.
"""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..geometry import CameraModel
from ..route.navigation import Local, Pose, delta, ecef
from ..route.projection import View, rotation
from .fusion import Limits, triangles

PARAMETERS = ("yaw_deg", "pitch_deg", "roll_deg", "range_scale")
GRID = 0.25
# Search bounds relative to the originally measured installation.
BOUND = np.array([4.0, 2.0, 3.0, 0.12])
DIRECTIONS = np.column_stack(
    (np.cos(np.arange(12) * np.pi / 12), np.sin(np.arange(12) * np.pi / 12))
)


def vector(cfg):
    return np.array([getattr(cfg, k) for k in PARAMETERS], float)


def parameters(x):
    return dict(zip(PARAMETERS, x.tolist()))


def project(rays, boats, eyes, x):
    """Camera rays in FRD order, rotated into NED and intersected with water."""
    world = np.einsum("nij,nj->ni", boats, rays @ rotation(*x[:3]).T)
    # Keep residuals finite during a trial step. Reject invalid final geometry.
    down = world[:, 2]
    ne = eyes[:, :2] - eyes[:, 2, None] * x[3] * world[:, :2] / np.maximum(
        down[:, None], 0.001
    )
    return ne, down


class Passage:
    def __init__(self, record, origin, baseline):
        self.name = record["name"]
        camera = CameraModel.from_dict(record["camera"])
        limits = Limits(**record["limits"])
        self.max_range = min(baseline.range_m, limits.range_m)
        rays, boats, eyes, indices, known = [], [], [], [], []
        poses = []
        for frame in record["frames"]:
            pose = Pose(**frame["pose"])
            view = View(pose, camera, baseline)
            offset = origin.ne(view.local.origin)
            if np.linalg.norm(view.local.origin - origin.origin) > 2000:
                raise ValueError("Passes must cover one local site within 2 km")
            eye = view.eye.copy()
            eye[:2] += offset
            boat = rotation(pose.heading, pose.pitch, pose.roll)

            def add(pixels):
                r = view.rays(pixels)[:, [2, 0, 1]]
                start = len(rays)
                rays.extend(r)
                boats.extend([boat] * len(r))
                eyes.extend([eye] * len(r))
                return start

            for mark in frame["marks"]:
                idx = add([mark[:2]])
                target = ecef(mark[2:])
                if np.linalg.norm(
                    target - view.local.origin
                ) > baseline.range_m + np.linalg.norm(eye[:2] - offset):
                    raise ValueError("Surveyed reference outside camera range")
                known.append((idx, origin.ne(target)))
            pixels = np.array(frame["contacts"])
            if len(pixels) < limits.min_contacts:
                continue
            start = add(pixels[:, :2])
            pts, down = project(
                np.array(rays[start:]),
                np.array(boats[start:]),
                np.array(eyes[start:]),
                vector(baseline),
            )
            valid = (down > 0) & (
                np.linalg.norm(pts - eye[:2], axis=1) <= self.max_range
            )
            mesh = triangles(pts[valid], pixels[valid, 2], limits)
            if not mesh:
                continue
            faces = cKDTree(pts).query(np.array(mesh))[1]
            indices.extend(start + faces)
            poses.append((offset, pose.heading))
        if not indices:
            raise ValueError(f"{self.name}: no usable buoy cluster in selected frames")
        self.faces = np.asarray(indices)
        self.ids = np.unique(self.faces)
        self.refs = np.array([i for i, _ in known], dtype=int)
        self.targets = np.array([p for _, p in known]).reshape(-1, 2)
        self.rays, self.boats, self.eyes = map(np.asarray, (rays, boats, eyes))
        self.frames = len(poses)
        positions = np.array([p for p, _ in poses])
        self.travel = float(
            np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=2))
        )
        headings = np.array([h for _, h in poses])
        self.heading = float(
            np.degrees(np.angle(np.mean(np.exp(1j * np.radians(headings))))) % 360
        )
        self.spread = float(np.max(np.abs(delta(headings, self.heading))))
        self.sample = self.ids[
            np.linspace(0, len(self.ids) - 1, min(400, len(self.ids)), dtype=int)
        ]

    def points(self, x):
        return project(self.rays, self.boats, self.eyes, x)[0]

    def check(self, x):
        points, down = project(self.rays, self.boats, self.eyes, x)
        used = np.r_[self.ids, self.refs]
        r = np.linalg.norm(points - self.eyes[:, :2], axis=1)
        if (
            np.any(down[used] <= 0)
            or np.any(r[self.ids] > self.max_range)
            or not np.isfinite(points[used]).all()
        ):
            raise ValueError("candidate_out_of_view")
        return points

    def reference_errors(self, points):
        if not self.refs.size:
            return None
        eye = self.eyes[self.refs, :2]
        r = np.linalg.norm(points[self.refs] - eye, axis=1)
        truth = np.linalg.norm(self.targets - eye, axis=1)
        diff = r - truth
        return dict(
            n=len(diff),
            bias_m=float(diff.mean()),
            mae_m=float(abs(diff).mean()),
            p95_m=float(np.percentile(abs(diff), 95)),
            position_mae_m=float(
                np.mean(np.linalg.norm(points[self.refs] - self.targets, axis=1))
            ),
        )


@dataclass
class Shape:
    cells: np.ndarray
    edge: np.ndarray
    center: np.ndarray
    contours: list
    ranges: dict | None


def shape(passage, x):
    points = passage.check(x)
    mesh = np.rint(points[passage.faces] / GRID).astype(np.int32)
    low = mesh.min(axis=(0, 1)) - 1
    size = mesh.max(axis=(0, 1)) - low + 2
    if max(size) > 4096:
        raise ValueError("Select a shorter window around a single farm")
    mask = np.zeros(tuple(size), np.uint8)
    for tri in mesh - low:
        cv2.fillConvexPoly(mask, tri[:, ::-1].copy(), 1)
    contour, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    edge = np.argwhere(mask - cv2.erode(mask, np.ones((3, 3), np.uint8))) + low
    xy = np.argwhere(mask) + low
    # Signed local north/east grid coordinates, packed for sparse intersection.
    keys = xy[:, 0] * 100000 + xy[:, 1]
    return Shape(
        keys,
        edge * GRID,
        xy.mean(0) * GRID,
        [(p[:, 0, ::-1] + low) * GRID for p in contour],
        passage.reference_errors(points),
    )


def compare(a, b):
    both = len(np.intersect1d(a.cells, b.cells, assume_unique=True))
    distances = np.r_[
        cKDTree(a.edge).query(b.edge)[0], cKDTree(b.edge).query(a.edge)[0]
    ]
    return dict(
        iou=both / (len(a.cells) + len(b.cells) - both),
        center_m=float(np.linalg.norm(a.center - b.center)),
        boundary_mean_m=float(distances.mean()),
        boundary_p95_m=float(np.percentile(distances, 95)),
    )


def comparisons(passes, x):
    shapes = [shape(p, x) for p in passes]
    pairs = [
        dict(
            a=passes[i].name,
            b=passes[j].name,
            validation=j == len(passes) - 1,
            **compare(shapes[i], shapes[j]),
        )
        for i, j in combinations(range(len(passes)), 2)
    ]
    return shapes, pairs


def fit(train, current, base):
    # Coarse alignment by robust directional quantiles before closest-point
    # refinement. Equal-sized samples keep dense video runs from dominating.
    lower = np.maximum(base - BOUND, [-np.inf, -np.inf, -np.inf, 0.75])
    upper = np.minimum(base + BOUND, [np.inf, np.inf, np.inf, 1.25])

    def residual(x, refine):
        all_points = [p.points(x) for p in train]
        samples = [v[p.sample] for v, p in zip(all_points, train)]
        profiles = [
            np.quantile(s @ DIRECTIONS.T, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
            for s in samples
        ]
        if refine:
            trees = [cKDTree(v[p.ids]) for v, p in zip(all_points, train)]
        errors = []
        for i, j in combinations(range(len(train)), 2):
            errors.extend(
                ((profiles[i] - profiles[j]) * (0.45 if refine else 1)).ravel()
            )
            if refine:
                for src, dst in ((i, j), (j, i)):
                    source = samples[src]
                    nearest = trees[dst].query(source)[1]
                    errors.extend(
                        (
                            (source - trees[dst].data[nearest])
                            * np.sqrt(80 / len(source))
                        ).ravel()
                    )
        for p, points in zip(train, all_points):
            if len(p.refs):
                diffs = points[p.refs] - p.targets
                errors.extend((diffs * 2).ravel())
                # Balance sparse surveyed markers against hundreds of contacts.
                errors.extend(np.tile(np.median(diffs, axis=0), 20))
        errors.extend((x - current) / BOUND)
        return np.array(errors)

    x = current
    for fine in (False, True):
        result = least_squares(
            residual,
            x,
            args=(fine,),
            bounds=(lower, upper),
            x_scale=BOUND,
            loss="soft_l1",
            f_scale=0.6,
            max_nfev=45,
        )
        x = result.x
    condition = float(np.linalg.cond(result.jac[:-4] * BOUND))
    return x, condition, result.success


def decision(before, after, old, new):
    """Require improvement both on the training comparisons and unseen pass."""
    for hold in (False, True):

        def values(rows, key):
            return np.array([r[key] for r in rows if r["validation"] == hold])

        iou = values(after, "iou")
        edge = values(after, "boundary_mean_m")
        previous = values(before, "boundary_mean_m")
        if (
            iou.mean() < values(before, "iou").mean() + 0.005
            or edge.mean() > previous.mean() * 0.95
            or np.any(iou < values(before, "iou") - 0.02)
            or np.any(
                values(after, "boundary_p95_m")
                > values(before, "boundary_p95_m") + 0.25
            )
        ):
            return "validation_not_improved" if hold else "fit_not_improved"
    for a, b in zip(old, new):
        if not 0.75 <= len(b.cells) / len(a.cells) <= 1.33:
            return "area_changed"
        if a.ranges and (
            b.ranges["mae_m"] > a.ranges["mae_m"] + 0.01
            or b.ranges["position_mae_m"] > a.ranges["position_mae_m"] + 0.01
        ):
            return "survey_error_increased"
    return "accepted"


def evaluate(records, baseline, current):
    first = records[0]["frames"][0]["pose"]
    origin = Local(first["lat"], first["lon"])
    passes = [Passage(r, origin, baseline) for r in records]
    old, before = comparisons(passes, current)
    details = [
        dict(
            name=p.name,
            heading_deg=p.heading,
            heading_spread_deg=p.spread,
            travel_m=p.travel,
            frames=p.frames,
            area_m2=len(a.cells) * GRID**2,
            range_before=a.ranges,
        )
        for p, a in zip(passes, old)
    ]
    report = dict(
        passes=details,
        before=before,
        current=parameters(current),
        grid_m=GRID,
        holdout=passes[-1].name,
        absolute_range_checked=False,
    )

    def finish(reason):
        report["reason"] = reason
        report["accepted"] = reason == "accepted"
        report["active"] = (
            report["candidate"] if report["accepted"] else report["current"]
        )
        if reason in ("survey_error_increased", "validation_not_improved"):
            report["excluded"].append(passes[-1].name)
        report["validation"] = {}
        for stage in ("before", "after"):
            pairs = [r for r in report.get(stage, []) if r["validation"]]
            if pairs:
                report["validation"][stage] = {
                    key: float(np.mean([p[key] for p in pairs]))
                    for key in ("iou", "center_m", "boundary_mean_m", "boundary_p95_m")
                }
        return report, old, new

    new = None
    report["excluded"] = [
        p.name for p in passes if p.frames < 3 or p.travel < 3 or p.spread > 60
    ]
    if report["excluded"]:
        return finish("short_or_turning_pass")
    for pair in before:
        if pair["iou"] < 0.25 and pair["b"] not in report["excluded"]:
            report["excluded"].append(pair["b"])
    if report["excluded"]:
        return finish("insufficient_common_coverage")
    if len(passes) < 4:
        return finish("need_four_passes")
    train = passes[:-1]
    if (
        max(abs(delta(a.heading, b.heading)) for a, b in combinations(train, 2)) < 50
        or max(abs(delta(p.heading, passes[-1].heading)) for p in train) < 50
    ):
        return finish("insufficient_heading_diversity")
    base = vector(baseline)
    candidate, condition, success = fit(train, current, base)
    report["condition"] = condition if np.isfinite(condition) else None
    if not success or not np.isfinite(condition) or condition > 150:
        return finish("ill_conditioned_fit")
    if np.any(abs(candidate - base) >= BOUND * 0.99):
        return finish("fit_hit_limit")
    # Limit each accepted step, independently of the absolute installation bounds.
    change = candidate - current
    step = max(1, float(np.max(abs(change) / [1.5, 0.8, 1.5, 0.06])))
    candidate = current + change / step
    report["candidate"] = parameters(candidate)
    try:
        new, after = comparisons(passes, candidate)
    except ValueError as exc:
        if str(exc) != "candidate_out_of_view":
            raise
        return finish(str(exc))
    report["after"] = after
    for info, s in zip(details, new):
        info.update(range_after=s.ranges, area_after_m2=len(s.cells) * GRID**2)
    report["absolute_range_checked"] = bool(new[-1].ranges)
    return finish(decision(before, after, old, new))
