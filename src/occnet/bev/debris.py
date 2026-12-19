"""Surface-cover estimates and propulsion-specific exclusion zones for previews."""

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .material import classify

GRID = (640, 360)
DIRECTIONS = np.stack(
    (np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)), axis=1
)


def hull(points):
    return cv2.convexHull(np.asarray(points, np.float32).reshape(-1, 2)).reshape(-1, 2)


def footprint(view, box, support):
    """Integrate projected pixel runs, excluding holes filled by patch detection."""
    x, y, w, h = box
    if support is None or x <= 0 or x + w >= GRID[0] or not support.any():
        return None
    rows, ends = np.nonzero(np.diff(np.pad(support, ((0, 0), (1, 1))), axis=1))
    left, right = ends.reshape(-1, 2).T + x
    top = rows[::2] + y
    uv = np.stack(
        (
            np.stack([left, right, right, left], 1),
            np.stack([top, top, top + 1, top + 1], 1),
        ),
        2,
    ).reshape(-1, 2)
    scale = np.array([view.cam.width, view.cam.height]) / GRID
    rays = view.rays(uv * scale) @ view.basis.T
    if not np.isfinite(rays).all() or np.min(rays[:, 2]) <= 0 or view.eye[2] >= 0:
        return None
    delta = -view.eye[2] * view.range_scale * rays[:, :2] / rays[:, 2, None]
    if np.linalg.norm(delta, axis=1).max() > min(30, view.limit):
        return None
    points = delta + view.eye[:2]
    back = view.project(np.column_stack((points, np.zeros(len(points)))))
    if (
        not np.isfinite(back).all()
        or np.max(np.linalg.norm(back - uv * scale, axis=1)) > 1
    ):
        return None
    a, b, c, d = points.reshape(-1, 4, 2).transpose(1, 0, 2)
    u, v = c - a, d - b
    occupied = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2
    return hull(points), float(occupied)


def connected(patches, gap=0.35):
    """Link adjacent surface patches in metres. Never use screen proximity."""

    def nearby(a, b):
        if cv2.intersectConvexConvex(a, b)[0] > 0:
            return True
        # The nearest point may lie halfway along a long edge.
        return any(
            cv2.pointPolygonTest(poly, tuple(pt), True) >= -gap
            for poly, points in ((a, b), (b, a))
            for pt in points
        )

    groups = []
    for i, (_, p, _) in enumerate(patches):
        merged = [i]
        for group in groups.copy():
            if any(nearby(p, patches[j][1]) for j in group):
                merged.extend(group)
                groups.remove(group)
        groups.append(merged)
    return groups


def policy(kind, area, density, count, span):
    """Return power/sail entanglement priority and extra clearance in metres.

    Experimental thresholds for camera trials, independent of collision masks.
    No positive identification is required for a physical patch to block.
    """
    # A reflection-only group has no evidence of entangling material.
    # Its original physical collision mask remains in force.
    if kind == "reflection":
        return ("unknown", 0.0), ("unknown", 0.0)
    dense = density >= 0.20 and (area >= 0.18 or count >= 3)
    broad = area >= 0.40 or (count >= 3 and span >= 0.60)
    if kind == "line_net":
        return ("high", 0.60), ("high", 0.45)
    if kind == "film" or (kind == "vegetation" and (dense or broad)):
        return ("high", 0.45), ("high", 0.25)
    if (
        dense
        or broad
        or kind == "vegetation"
        or (span >= 0.55 and kind != "wood")
    ):
        return ("high", 0.32), ("caution", 0.10)
    if kind == "litter" or count >= 2 or area >= 0.05:
        return ("caution", 0.12), ("watch", 0.0)
    if kind == "unknown":
        return ("unknown", 0.0), ("unknown", 0.0)
    return ("watch", 0.0), ("watch", 0.0)


def polygon(view, points, margin=0):
    if margin:
        points = hull(points[:, None] + DIRECTIONS[None] * margin)
    uv = view.project(np.column_stack((points, np.zeros(len(points)))))
    # Where a buffer crosses the lens edge, retain at least the observed hull.
    valid = np.isfinite(uv).all(1)
    return np.floor(
        uv[valid] * (np.array(GRID) / [view.cam.width, view.cam.height])
    ).astype(np.int32)


def zones(view, patches):
    result = []
    for group in connected(patches):
        members = [patches[i][0] for i in group]
        outline = hull(np.vstack([patches[i][1] for i in group]))
        area = cv2.contourArea(outline)
        if area < 1e-6:
            continue
        occupied = min(area, sum(patches[i][2] for i in group))
        density = occupied / area
        span = float(cdist(outline, outline).max())
        kinds = {o["material"] for o in members}
        kind = next(
            k
            for k in (
                "line_net",
                "film",
                "vegetation",
                "wood",
                "litter",
                "leaves",
                "unknown",
                "reflection",
            )
            if k in kinds
        )
        base = polygon(view, outline)
        if len(base) < 3:
            continue
        z = dict(
            ids=[o["id"] for o in members],
            material=kind,
            area_m2=round(area, 4),
            occupied_m2=round(occupied, 4),
            density=round(density, 3),
            span_m=round(span, 3),
            polygon=base.tolist(),
            held=False,
        )
        for mode, (risk, margin) in zip(
            ("power", "sail"), policy(kind, area, density, len(members), span)
        ):
            boundary = (
                hull(np.vstack([base, polygon(view, outline, margin)]))
                .astype(int)
                .tolist()
                if margin
                else []
            )
            z[mode] = dict(risk=risk, margin_m=margin, polygon=boundary)
        result.append((z, outline))
    return result


def exclude(hidden, groups, mode):
    """Union, never subtract. Keep motor and sail calculations independent."""
    if not groups:
        return hidden
    mask = hidden.astype(np.uint8)
    for group in groups:
        poly = group[mode]["polygon"]
        if poly:
            cv2.fillConvexPoly(mask, np.array(poly, np.int32), 1)
    return mask.astype(bool)


class Debris:
    def __init__(self, model=None):
        self.model = model
        self.scores = {}
        self.previous = []

    def update(self, view, now, image, candidates, active_ids):
        self.scores = {k: v for k, v in self.scores.items() if k in active_ids}
        eligible = [
            o
            for o, _ in candidates
            if o["hits"] >= 2
            and o["box"][2] * o["box"][3] >= 32
            and now - self.scores.get(o["id"], (-np.inf,))[0] >= 0.45
        ]
        eligible.sort(
            key=lambda o: (
                self.scores.get(o["id"], (-np.inf,))[0],
                -o["box"][2] * o["box"][3],
            )
        )
        if self.model is not None and eligible:
            batch = eligible[:3]
            for o, raw in zip(
                batch, self.model.predict(image, [o["box"] for o in batch])
            ):
                key = o["id"]
                if key in self.scores:
                    raw = 0.55 * self.scores[key][1] + 0.45 * raw
                self.scores[key] = (now, raw)
        patches = []
        for o, c in candidates:
            scores = self.scores.get(o["id"])
            o["material"], o["score_gap"] = classify(scores[1] if scores else None)
            if c.wave_edge and o["material"] == "unknown":
                o["material"] = "reflection"
                o["wave_edge"] = True
            if (
                o["hits"] < 2
                or o["width_m"] is None
                or o["sensitivity_m"] > 0.20 * o["distance_m"]
            ):
                continue
            surface = footprint(view, c.box, c.support)
            if surface:
                patches.append((o, *surface))
        groups = []
        saved = []
        for z, outline in zones(view, patches):
            groups.append(z)
            if z["power"]["polygon"]:
                saved.append((now, z, view.local.origin + outline @ view.local.axes))
        # Propagate a missed cluster briefly, without manufacturing observations.
        measured = {i for z in groups for i in z["ids"]}
        for t, z, world in self.previous:
            if not 0 < now - t <= 0.45 or set(z["ids"]) <= measured:
                continue
            saved.append((t, z, world))
            outline = view.local.ne(world)
            base = polygon(view, outline)
            if len(base) < 3:
                continue
            old = dict(z, held=True, polygon=base.tolist())
            for mode in ("power", "sail"):
                margin = z[mode]["margin_m"]
                boundary = (
                    hull(np.vstack([base, polygon(view, outline, margin)]))
                    .astype(int)
                    .tolist()
                    if margin
                    else []
                )
                old[mode] = dict(z[mode], polygon=boundary)
            groups.append(old)
        self.previous = saved
        return groups
