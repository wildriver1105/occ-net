"""Camera-limited alternatives to a direct-to route, for display only."""

import math

import cv2
import numpy as np


def risk_level(obj, overlap=False):
    """Relative avoidance priority, not a material or navigability classifier."""
    if (
        obj["status"] in ("lost", "uncertain")
        or obj["width_m"] is None
        or obj["distance_m"] is None
    ):
        return "unknown"
    if obj["kind"] != "floating":
        return "high" if obj["blocked"] else "unknown"
    width = obj["width_m"]
    if obj["blocked"] and (overlap or width >= 0.5 or obj["distance_m"] <= 3):
        return "high"
    if obj["blocked"] or width >= 0.18 or overlap or obj["hits"] < 3:
        return "caution"
    return "watch"


def straight_strip(view, ref, goal, start, end, beam, shape):
    """Straight reference shared by the risk ranking and the conflict display."""
    mask = np.zeros(shape, np.uint8)
    if end - start < 1.5:
        return mask
    axis = (goal - ref) / np.linalg.norm(goal - ref)
    side = np.array([-axis[1], axis[0]])
    centres = ref + np.linspace(start, end, 73)[:, None] * axis
    edges = centres[None] + np.array([-1, 1])[:, None, None] * (beam / 2 + 0.25) * side
    uv = view.project(
        np.column_stack((edges.reshape(-1, 2), np.zeros(2 * len(centres))))
    ).reshape(edges.shape)
    scale = np.array([shape[1] / view.cam.width, shape[0] / view.cam.height])
    valid = np.isfinite(uv).all(axis=(0, 2))
    stops = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for a, b in stops.reshape(-1, 2):
        if b - a >= 2:
            cv2.fillPoly(mask, [strip_pixels(uv[:, a:b], scale)], 1)
    return mask


def priority_map(objects, straight):
    """Charge for approaching tracks without ever clearing hard exclusions."""
    priority = np.zeros_like(straight, np.uint8)
    for obj in objects:
        x, y, w, h = obj["box"]
        pad = 8 if obj["kind"] == "buoy" else 1

        def region(extra):
            return np.s_[
                max(0, y - extra) : max(0, y + h + extra),
                max(0, x - extra) : max(0, x + w + extra),
            ]

        overlap = bool(straight[region(pad)].any())
        obj["in_corridor"] = overlap
        level = obj["risk"] = risk_level(obj, overlap)
        weight = {"watch": 1, "caution": 2, "unknown": 3, "high": 4}[level]
        roi = priority[region(pad + weight)]
        np.maximum(roi, weight, out=roi)
    return priority


def strip_pixels(outer, scale):
    return np.floor(np.concatenate((outer[0], outer[1, ::-1])) * scale).astype(np.int32)


def peak(layer, poly):
    """Rasterise the whole strip, including both boundaries, in a small ROI."""
    x, y, w, h = cv2.boundingRect(poly)
    local = np.zeros((h, w), np.uint8)
    cv2.fillPoly(local, [poly], 1, offset=(-x, -y))
    return cv2.minMaxLoc(layer[y : y + h, x : x + w], mask=local)[1]


def alternatives(view, ref, goal, beam, start, end, heading, previous_offset):
    """A family of continuous arcs from the reference point back to the goal.

    The extra half metre before the displayed start must also be clear.
    No sampling resumes beyond a gap. Nearer blind water remains unmodelled.
    """
    vec = goal - ref
    distance = np.linalg.norm(vec)
    axis = vec / distance
    side = np.array([-axis[1], axis[0]])
    slopes = np.arange(-12, 13) * 0.04
    turn = min(distance, 24.0)
    if previous_offset is not None:
        # Fine adjustment around the previous approach avoids jumping between
        # coarse samples. Each of these candidates must pass the same checks.
        slope = previous_offset / (start * (1 - start / turn) ** 2)
        slopes = np.unique(
            np.r_[slopes, np.clip(slope + np.arange(-2, 3) * 0.01, -0.48, 0.48)]
        )
    if heading is not None:
        yaw = math.atan2(axis[1], axis[0]) + np.arctan(slopes) - math.radians(heading)
        slopes = slopes[np.cos(yaw) >= math.cos(math.radians(30))]
    if not len(slopes):
        return
    stations = np.linspace(start, end, math.ceil((end - start) / 0.2) + 1)
    along = np.r_[start - 0.50, start - 0.25, stations]
    # Zero offset and zero lateral slope at rejoin. For long legs aim to
    # return within 24 m, keeping excursions bounded in the local preview.
    profile = along * np.maximum(0, 1 - along / turn) ** 2
    lateral = slopes[:, None] * profile
    ne = ref + axis * along[:, None] + lateral[:, :, None] * side
    tangent = np.gradient(ne, along, axis=1)
    normal = np.stack([-tangent[:, :, 1], tangent[:, :, 0]], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    widths = np.array([-beam / 2 - 0.25, beam / 2 + 0.25, -beam / 2, beam / 2, 0.0])
    strips = ne[:, None] + normal[:, None] * widths[None, :, None, None]
    xyz = np.zeros((*strips.shape[:-1], 3))
    xyz[:, :, :, :2] = strips
    pixels = view.project(xyz.reshape(-1, 3)).reshape(strips.shape)
    for i, uv in enumerate(pixels):
        yield ne[i], along, lateral[i], uv


def verified_prefix(hidden, uv, along, scale):
    valid = np.isfinite(uv).all(axis=(0, 2))
    last = int(np.argmin(valid)) if not valid.all() else len(valid)
    first = int(np.searchsorted(along, along[2] + 1.5)) + 1
    if last < first:
        return 0

    def clear(n):
        # Also verify the displayed sub-polygon independently of the lead-in.
        return not peak(hidden, strip_pixels(uv[:2, :n], scale))

    if not clear(first):
        return 0
    if not clear(last):
        low, high = first, last
        while low + 1 < high:
            middle = (low + high) // 2
            if clear(middle):
                low = middle
            else:
                high = middle
        last = low
    if peak(hidden, strip_pixels(uv[:2, 2:last], scale)):
        return 0
    return last


def choose(
    view,
    ref,
    target,
    hidden,
    beam,
    length,
    previous,
    primary,
    objects,
    heading,
):
    goal = view.local.ne(target)
    distance = np.linalg.norm(goal - ref)
    start = max(3.0, length / 2 + 1)
    end = min(distance, start + 18.0, view.limit)
    if end - start < 1.5:
        return None, "near_goal" if distance < start + 1.5 else "limited_view"
    axis = (goal - ref) / distance
    side = np.array([-axis[1], axis[0]])
    scale = np.array(
        [hidden.shape[1] / view.cam.width, hidden.shape[0] / view.cam.height]
    )
    layer = hidden.astype(np.uint8)
    if layer.all():
        return None, "no_water"
    if objects:
        straight = straight_strip(view, ref, goal, start, end, beam, layer.shape)
        priority = priority_map(objects, straight)
    best = primary
    prior = view.local.ne(previous) - ref if previous is not None else None
    old_offset = None
    if prior is not None and np.all(np.diff(prior @ axis) > 0):
        old_offset = np.interp(start, prior @ axis, prior @ side)

    def score(points, reach, offset, exposure):
        # Prefer verified progress, small offsets and continuity of the next
        # few metres. The old route contributes cost only, never free space.
        change = 0
        if old_offset is not None:
            station = min(start + 2.0, reach)
            old = np.interp(station, prior @ axis, prior @ side)
            new = np.interp(station, (points - ref) @ axis, (points - ref) @ side)
            change = (
                min(2.0, abs(old - new)) ** 2
                + 7 * abs(old_offset - (points[0] - ref) @ side) ** 2
            )
        return reach - 0.65 * offset - 1.8 * change - 0.32 * max(0, exposure - 1)

    best_score = -math.inf
    if primary is not None:
        exposure = (
            peak(priority, strip_pixels(primary["outer"], scale)) if objects else 0
        )
        if (
            (old_offset is None or abs(old_offset) < 0.04)
            and exposure <= 1
            and primary["reach_m"] >= min(start + 6.0, end - 0.25)
        ):
            return primary, "grid"
        best_score = score(
            primary["ne"], primary["reach_m"], primary["offset_m"], exposure
        )
        best_score += 0.08
    for ne, along, lateral, uv in alternatives(
        view, ref, goal, beam, start, end, heading, old_offset
    ):
        count = verified_prefix(layer, uv, along, scale)
        if not count:
            continue
        points = ne[2:count]
        reach = float(along[count - 1])
        offset = float(np.abs(lateral[2:count]).max())
        band = uv[:, 2:count]
        exposure = peak(priority, strip_pixels(band[:2], scale)) if objects else 0
        value = score(points, reach, offset, exposure)
        if value > best_score:
            best_score = value
            best = dict(
                pixels=band[4],
                edges=band[2:4],
                outer=band[:2],
                ne=points,
                detour=offset > 0.1,
                reach_m=reach,
                offset_m=offset,
            )
    if best is None:
        return None, "no_clearance"
    return best, "grid" if best is primary else "replan"
