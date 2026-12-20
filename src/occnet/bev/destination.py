"""Local direct-to reference and a camera-limited water corridor. Display only."""

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..route.navigation import ecef
from .detour import choose
from .debris import exclude
from .maneuver import bow_guide, plan
from .sailing import plan_sail

MAX_DISTANCE = 20000.0
ARRIVAL = 3.0


def direct(origin, heading, destination):
    """Shortest unconstrained segment on the local tangent plane."""
    target = ecef(destination)
    delta = target - origin.origin
    if np.linalg.norm(delta) > MAX_DISTANCE:
        return dict(status="out_of_range", latlon=destination), None
    n, e = origin.ne(target)
    distance = math.hypot(n, e)
    report = dict(status="arrived", latlon=destination, distance_m=distance)
    if distance <= ARRIVAL:
        return report, None
    bearing = math.degrees(math.atan2(e, n)) % 360
    report.update(
        status="tracking",
        bearing_deg=bearing,
        relative_deg=(bearing - heading + 180) % 360 - 180,
    )
    return report, np.stack([origin.origin, target])


def shortest(valid, step, remaining):
    """Monotone 8-connected shortest path with straight-line cost to go.

    A row is one step further toward the goal. No diagonal corner cutting.
    Truncate at the first unreachable row, never bridge an occlusion.
    """
    if remaining < 1e-6:
        valid = valid.copy()
        valid[-1, np.arange(valid.shape[1]) != valid.shape[1] // 2] = False
    width = valid.shape[1]
    mid = width // 2
    if not valid[0, mid]:
        return None
    cost = np.full(width, np.inf)
    cost[mid] = 0.0
    parents = []
    for index, (prev, row) in enumerate(zip(valid, valid[1:])):
        pair = prev[:-1] & prev[1:] & row[:-1] & row[1:]
        # Disallow a 45 degree sidestep right at the bow. Limit lateral
        # travel to one cell per three forward cells in the search graph.
        if index % 3 != 1:
            pair[:] = False
        left = np.r_[np.inf, np.where(pair, cost[:-1] + math.sqrt(2) * step, np.inf)]
        right = np.r_[np.where(pair, cost[1:] + math.sqrt(2) * step, np.inf), np.inf]
        moves = np.array([cost + step, left, right])
        updated = np.where(row, moves.min(0), np.inf)
        if not np.isfinite(updated).any():
            break
        parents.append(np.choose(moves.argmin(0), [0, -1, 1]))
        cost = updated
    if not parents:
        return None
    lateral = (np.arange(width) - mid) * step
    rest = remaining + (len(valid) - 1 - len(parents)) * step
    # Require the centre column to actually reach a visible terminal waypoint.
    if rest < 1e-6 and not np.isfinite(cost[mid]):
        return None
    col = mid if rest < 1e-6 else int(np.argmin(cost + np.hypot(rest, lateral)))
    path = [col]
    for parent in reversed(parents):
        col += parent[col]
        path.append(col)
    return np.asarray(path[::-1])


def cross_sections(view, points, half_width):
    """Project left and right edges perpendicular to the local course."""
    tangent = np.gradient(points, axis=0)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.maximum(1.0e-9, np.linalg.norm(normal, axis=1, keepdims=True))
    band = np.concatenate([points - half_width * normal, points + half_width * normal])
    return view.project(np.column_stack([band, np.zeros(len(band))])).reshape(2, -1, 2)


def paint_band(image, edges, outer=None, *, sailing=False, guide=None):
    """Use subpixel coordinates for the beam strip and its clearance limits."""

    def fixed(p):
        return np.rint(p * 256).astype(np.int32)

    poly = np.concatenate([edges[0], edges[1, ::-1]])
    ink = (212, 240, 65) if sailing else (174, 69, 255)
    rim = (234, 250, 166) if sailing else (214, 162, 255)
    if guide:
        # Leave this out of the central route mask and camera ranking.
        near = np.asarray(guide["edges"])
        near_outer = np.asarray(guide["outer"])
        centre = np.asarray(guide["pixels"])
        underlay = image.copy()
        cv2.fillPoly(
            image,
            [fixed(np.vstack((near[0], near[1, ::-1])))],
            ink,
            cv2.LINE_AA,
            shift=8,
        )
        cv2.addWeighted(underlay, 0.88, image, 0.12, 0, image)
        width = max(1, round(image.shape[1] / 750))
        for edge in near:
            cv2.polylines(image, [fixed(edge)], False, ink, width, cv2.LINE_AA, shift=8)
        for line in (*near_outer, centre):
            for k in range(0, len(line) - 1, 5):
                cv2.polylines(
                    image,
                    [fixed(line[k : k + 3])],
                    False,
                    ink if line is centre else rim,
                    width * 2 if line is centre else width,
                    cv2.LINE_AA,
                    shift=8,
                )
    tint = image.copy()
    cv2.fillPoly(tint, [fixed(poly)], ink, cv2.LINE_AA, shift=8)
    cv2.addWeighted(image, 0.74, tint, 0.26, 0, image)
    for lines, color in [(outer, rim), (edges, ink)]:
        if lines is not None:
            for line in lines:
                cv2.polylines(
                    image,
                    [fixed(line)],
                    False,
                    color,
                    max(1, round(image.shape[1] / 850)),
                    cv2.LINE_AA,
                    shift=8,
                )


def water_path(view, ref, target, hidden, beam, length, previous=None):
    """Search in metres along the destination bearing, using this exposure only."""
    goal = view.local.ne(target)
    vec = goal - ref
    distance = np.linalg.norm(vec)
    # Leave the unobserved near field blank, including the vessel's footprint.
    start = max(3.0, length / 2 + 1.0)
    end = min(distance, start + 18.0, view.limit)
    if end - start < 1.5:
        return None
    axis = vec / distance
    side = np.array([-axis[1], axis[0]])
    along = np.linspace(start, end, math.ceil((end - start) / 0.25) + 1)
    step = along[1] - along[0]
    margin = math.ceil((beam / 2 + 0.25) / step)
    mid = math.ceil(5 / step) + margin
    across = np.arange(-mid, mid + 1) * step
    grid = ref + along[:, None, None] * axis + across[None, :, None] * side
    xyz = np.column_stack(
        [grid.reshape(-1, 2), np.zeros(grid.shape[0] * grid.shape[1])]
    )
    uv = view.project(xyz).reshape(*grid.shape[:2], 2)
    h, w = hidden.shape
    pix = np.floor(
        np.nan_to_num(uv, nan=-1) * [w / view.cam.width, h / view.cam.height]
    ).astype(int)
    x, y = pix.transpose(2, 0, 1)
    clear = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    clear[clear] = ~hidden[y[clear], x[clear]]
    # Include half-beam on each side and a margin for sampling error.
    valid = cv2.erode(
        clear.astype(np.uint8),
        np.ones((1, 2 * margin + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    prior = None
    if previous is not None:
        old = view.local.ne(previous) - ref
        progress = old @ axis
        if np.all(np.diff(progress) > 0):
            prior = np.interp(
                along, progress, old @ side, left=0.0, right=old[-1] @ side
            )
            prior[0] = 0.0
            # Recede or shorten instead of switching sides across an obstacle.
            valid &= np.abs(across[None, :] - prior[:, None]) <= 0.32
    indices = shortest(valid, step, distance - end)
    if indices is None or step * (len(indices) - 1) < 1.5:
        return None
    # Smooth lateral offsets in the world frame, not on screen. Reproject
    # the complete beam and reject any shortcut into current occlusions.
    offsets = across[indices]
    distances = along[: len(indices)]
    candidates = []
    if prior is not None:
        candidates.append((0.72 * prior[: len(indices)] + 0.28 * offsets, 3.0))
    candidates.extend([(offsets, 3.0), (offsets, 1.5)])
    longest = None
    for raw, sigma in candidates:
        lateral = gaussian_filter1d(raw, sigma, mode="nearest")
        lateral *= np.minimum(1.0, (distances - start) / 1.5)
        if distance - distances[-1] < 1e-6:
            lateral *= np.minimum(1.0, (distance - distances) / 1.5)
        if prior is not None:
            lateral = np.clip(
                lateral, prior[: len(indices)] - 0.08, prior[: len(indices)] + 0.08
            )
        points = ref + distances[:, None] * axis + lateral[:, None] * side
        # Draw exactly the configured beam. Validate a wider envelope.
        outer = cross_sections(view, points, beam / 2 + 0.25)
        edges = cross_sections(view, points, beam / 2)
        center = view.project(np.column_stack([points, np.zeros(len(points))]))
        uv = np.concatenate([outer, edges, center[None]])
        # Keep only the contiguous verified prefix. Do not restore a stale
        # line, or jump around a new gap to a different branch.
        count = len(indices)
        while count > 1 and distances[count - 1] - start >= 1.5:
            bounds = np.concatenate([outer[0, :count], outer[1, :count][::-1]])
            if np.isfinite(uv[:, :count]).all():
                footprint = np.zeros_like(hidden, np.uint8)
                cv2.fillPoly(
                    footprint,
                    [
                        np.floor(
                            bounds * [w / view.cam.width, h / view.cam.height]
                        ).astype(np.int32)
                    ],
                    1,
                )
                if not (footprint & hidden).any():
                    offset = float(np.abs(lateral[:count]).max())
                    if longest is None or count > len(longest["ne"]):
                        longest = dict(
                            pixels=center[:count],
                            edges=edges[:, :count],
                            outer=outer[:, :count],
                            ne=points[:count],
                            detour=offset > 0.1,
                            reach_m=float(distances[count - 1]),
                            offset_m=offset,
                        )
                    break
            count -= 1
        if longest and len(longest["ne"]) == len(indices):
            break
    return longest


class WaterTrack:
    def __init__(self):
        self.previous = None
        self.time = None
        self.target = None
        self.method = "idle"

    def update(
        self,
        t,
        view,
        ref,
        target,
        hidden,
        beam,
        length,
        *,
        objects=(),
        clusters=(),
        heading=None,
        motion=None,
        polar=None,
        hazards=None,
        traffic=None,
        chart=None,
    ):
        if (
            self.time is None
            or not 0 < t - self.time <= 0.6
            or not np.array_equal(target, self.target)
        ):
            self.previous = None
        hidden = exclude(hidden, clusters, "sail" if polar is not None else "power")
        if polar is not None:
            if motion is None or heading is None:
                path, self.method = None, "missing_motion"
            else:
                path, self.method = plan_sail(
                    view,
                    ref,
                    target,
                    hidden,
                    beam,
                    length,
                    self.previous,
                    objects,
                    heading,
                    motion,
                    polar,
                    hazards,
                    traffic,
                    chart,
                )
        elif motion is not None:
            path, self.method = plan(
                view,
                ref,
                target,
                hidden,
                beam,
                length,
                self.previous,
                objects,
                heading,
                motion,
                hazards,
                traffic,
                chart,
            )
        elif chart is not None:
            path, self.method = None, "missing_motion"
        elif traffic is not None and any(
            s.info["alert"] or s.info["range_m"] <= s.radius + view.limit
            for s in traffic.ships
        ):
            path, self.method = None, "ais_missing_motion"
        else:
            if hazards is not None and hazards.solids is not None:
                # Geometry-only profiles still need to seek an alternative.
                ne = hazards.solids.data
                uv = view.project(np.column_stack((ne, np.zeros(len(ne)))))
                scale = np.array(
                    [
                        hidden.shape[1] / view.cam.width,
                        hidden.shape[0] / view.cam.height,
                    ]
                )
                mask = hidden.astype(np.uint8)
                for pixel in uv[np.isfinite(uv).all(axis=1)]:
                    cv2.circle(mask, tuple((pixel * scale).astype(int)), 2, 1, -1)
                hidden = mask.astype(bool)
            path = water_path(view, ref, target, hidden, beam, length, self.previous)
            path, self.method = choose(
                view,
                ref,
                target,
                hidden,
                beam,
                length,
                self.previous,
                path,
                objects,
                heading,
            )
            # A constraint from the last path can also hide a valid new grid branch.
            if self.method == "no_clearance" and self.previous is not None:
                path = water_path(view, ref, target, hidden, beam, length)
                if path is not None:
                    self.method = "replan"
            if path is not None and hazards is not None:
                start = path["ne"][0]
                stations = np.linspace(
                    ref, start, 1 + math.ceil(np.linalg.norm(start - ref) / 0.2)
                )
                if (
                    hazards.assess(np.vstack((stations, path["ne"])), beam, length)
                    is None
                ):
                    path, self.method = None, "occupied"
            if path is not None and heading is not None:
                # Geometry-only mode has no timed manoeuvre. Join the bow to
                # the first visible section without extending the route itself.
                tangent = path["ne"][1] - path["ne"][0]
                yaw = np.array(
                    [math.radians(heading), math.atan2(tangent[1], tangent[0])]
                )
                path["guide"] = bow_guide(
                    view,
                    ref,
                    np.stack([ref, path["ne"][0]]),
                    yaw,
                    length,
                    beam,
                    hidden,
                    path,
                )
        if path is not None and path["detour"]:
            axis = view.local.ne(target) - ref
            lateral = (path["ne"] - ref) @ np.array([-axis[1], axis[0]])
            path["side"] = (
                "starboard" if lateral[np.argmax(abs(lateral))] > 0 else "port"
            )
        self.previous = (
            None if path is None else view.local.origin + path["ne"] @ view.local.axes
        )
        self.time = t
        self.target = target
        return path
