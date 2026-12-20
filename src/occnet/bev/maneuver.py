"""Short-horizon, constant-through-water-speed manoeuvre previews in local N/E metres.

The turn limits describe heading change through water. The camera only verifies
the visible suffix of a rollout. Nothing here is a command to the autopilot.
"""

from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np

from .detour import peak, priority_map, straight_strip, strip_pixels

KNOT = 1852 / 3600
COURSE_OFFSETS = tuple(range(-36, 37, 3))


@dataclass(frozen=True)
class Limits:
    radius_m: float
    yaw_dps: float
    yaw_accel_dps2: float
    lateral_mps2: float
    delay_s: float
    windage: float

    def __post_init__(self):
        for (key, value), maximum in zip(
            asdict(self).items(), (5000, 90, 180, 10, 15, 0.25), strict=True
        ):
            if (
                type(value) not in (int, float)
                or not 0 <= value <= maximum
                or (value == 0 and key not in ("windage", "delay_s"))
            ):
                raise ValueError(f"Invalid manoeuvre setting: {key}")

    def rate_limit(self, speed):
        return min(
            math.radians(self.yaw_dps), speed / self.radius_m, self.lateral_mps2 / speed
        )


def unit(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


@dataclass(frozen=True)
class MotionInput:
    limits: Limits
    speed_mps: float  # forward component through water
    yaw_dps: float  # positive clockwise
    wind_kn: float
    wind_from_deg: float
    current_kn: float
    current_to_deg: float
    source: str

    def __post_init__(self):
        if not all(
            math.isfinite(x)
            for x in (
                self.speed_mps,
                self.yaw_dps,
                self.wind_kn,
                self.wind_from_deg,
                self.current_kn,
                self.current_to_deg,
            )
        ) or not (
            0 <= self.wind_kn <= 150
            and 0 <= self.current_kn <= 20
            and 0 <= self.speed_mps <= 60 * KNOT
        ):
            raise ValueError("Invalid motion input")

    @property
    def current(self):
        return self.current_kn * KNOT * unit(math.radians(self.current_to_deg))

    @property
    def drift(self):
        # Downwind velocity before projecting onto the moving transverse axis.
        return (
            -self.limits.windage
            * self.wind_kn
            * KNOT
            * unit(math.radians(self.wind_from_deg))
        )


def trajectories(heading, goal, motion, end, offsets_deg=COURSE_OFFSETS):
    """Simulate a fan of turn-and-return manoeuvres, including initial lag."""
    speed, limits = motion.speed_mps, motion.limits
    rate_max = limits.rate_limit(speed)
    accel = math.radians(limits.yaw_accel_dps2)
    current, drift = motion.current, motion.drift
    vmax = speed + np.linalg.norm(current) + np.linalg.norm(drift)
    # Bound translation and rotation per swept hull sample.
    dt = min(0.35, 0.25 / vmax, math.radians(4) / rate_max)
    steps = min(220, math.ceil(min(40.0, 1.45 * end / speed + limits.delay_s) / dt))
    offsets = np.radians(offsets_deg)
    # A moving ship may cross after an ordinary early return to course.
    # The second fan sustains its bias through most of the visible horizon.
    leg = np.full(len(offsets), 3.5)
    leg[len(COURSE_OFFSETS) :] = max(3.5, end * 0.8)
    shape = len(offsets), steps + 1
    ne = np.zeros((*shape, 2))
    yaw = np.full(shape, math.radians(heading))
    rate = np.full(shape, math.radians(motion.yaw_dps))
    times = np.arange(steps + 1) * dt
    for k, t in enumerate(times[:-1]):
        h = yaw[:, k]
        r = rate[:, k]
        remaining = goal - ne[:, k]
        # Bias the first leg, then aim back at the fixed goal. Compensate
        # the cross-set relative to the desired ground track.
        bias = np.clip(2 - (t - limits.delay_s) * speed / leg, 0, 1)
        course = np.arctan2(remaining[:, 1], remaining[:, 0]) + offsets * bias
        cross = unit(course + math.pi / 2) @ (current + drift)
        demand = course - np.arcsin(np.clip(cross / speed, -1, 1))
        error = (demand - h + math.pi) % (2 * math.pi) - math.pi
        desired = np.clip(error / 1.2, -rate_max, rate_max)
        # Round reaction time up to the next integration step.
        dr = accel * dt if t >= limits.delay_s else 0.0
        rate[:, k + 1] = r + np.clip(desired - r, -dr, dr)
        yaw[:, k + 1] = h + dt * (r + rate[:, k + 1]) / 2
        mid = (h + yaw[:, k + 1]) / 2
        right = unit(mid + math.pi / 2)
        velocity = speed * unit(mid) + current + right * (right @ drift)[:, None]
        ne[:, k + 1] = ne[:, k] + dt * velocity
    return ne, yaw, rate, times


def visible_band(view, ne, yaw, length, beam):
    """Centre, beam edges, clearance edges and four rotating hull corners."""
    forward = unit(yaw)
    right = unit(yaw + math.pi / 2)
    side = right * (beam / 2 + 0.25)
    arm = forward * (length / 2)
    edges = right * (beam / 2)
    bands = np.stack(
        (
            ne,
            ne - edges,
            ne + edges,
            ne - side,
            ne + side,
            ne - arm - side,
            ne - arm + side,
            ne + arm - side,
            ne + arm + side,
        ),
        axis=1,
    )
    xyz = np.zeros((*bands.shape[:-1], 3))
    xyz[..., :2] = bands
    return view.project(xyz.reshape(-1, 3)).reshape(bands.shape)


def bow_guide(view, ref, ne, yaw, length, beam, hidden, path):
    """Display only the contiguous visible approach to the selected path.

    The centre and both beam edges can be visible before the stern corners
    enter the image. This is not a swept-hull clearance or a new waypoint.
    """
    forward = unit(yaw[0])
    along = (ne - ref) @ forward
    if len(ne) < 2 or along[-1] <= length / 2 or np.any(np.diff(along) <= 0):
        return None
    # Densify in metres, then project through this exposure's calibrated lens.
    # Keep rollout stations so that the turn and drift survive interpolation.
    start = max(length / 2, along[0])
    n = min(256, math.ceil((along[-1] - start) / 0.04))
    stations = np.union1d(np.linspace(start, along[-1], n + 1), along[along > start])
    points = np.column_stack([np.interp(stations, along, axis) for axis in ne.T])
    angles = np.interp(stations, along, np.unwrap(yaw))
    band = visible_band(view, points[None], angles[None], length, beam)[0, :5]
    # Match the already selected seam exactly, including geometric routes.
    band[0, -1] = path["pixels"][0]
    band[1:3, -1] = path["edges"][:, 0]
    band[3:5, -1] = path["outer"][:, 0]
    invalid = np.flatnonzero(~np.isfinite(band).all(axis=(0, 2)))
    first = int(invalid[-1] + 1) if len(invalid) else 0
    if first >= len(stations) - 1:
        return None
    # Walk back from the seam, stopping at the first occlusion or exclusion.
    # Check filled strips, including both propulsion-specific safety margins.
    h, w = hidden.shape
    scale = np.array([w / view.cam.width, h / view.cam.height])
    layer = hidden.astype(np.uint8, copy=False)
    last = len(stations) - 1

    def blocked(j):
        return peak(layer, strip_pixels(band[3:5, j:], scale))

    if blocked(first):
        lo, hi = first, last
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if blocked(mid):
                lo = mid
            else:
                hi = mid
        first = hi
    if first == last:
        return None
    return dict(
        pixels=band[0, first:].tolist(),
        edges=band[1:3, first:].tolist(),
        outer=band[3:5, first:].tolist(),
        bow_gap_m=round(float(stations[first] - length / 2), 3),
    )


def visible_start(band, a, b, layer, scale):
    """A high bow camera can see the bow before it sees both stern corners."""
    if not a or b <= a + 1 or np.isfinite(band[:, a]).all():
        return a
    # Only allow initial near-field truncation. Never restart across a
    # visibility gap or skip a visible obstruction before the first full hull.
    visible = np.isfinite(band[:, a:b]).all(axis=2)
    full = np.flatnonzero(visible.all(axis=0))
    if not len(full) or not visible[7:, : full[0]].all():
        return 0
    first = a + full[0]
    prefix = band[:, : first + 1].reshape(-1, 2)
    pixels = prefix[np.isfinite(prefix).all(axis=1)]
    hull = cv2.convexHull(np.floor(pixels * scale).astype(np.int32))
    return 0 if peak(layer, hull) else first


def sweep(uv, layer, priority, scale, stride):
    """Overlapping convex hulls include bow/stern swing between samples."""
    points = np.floor(uv[5:] * scale).astype(np.int32)
    risk = 0
    last = 0
    while last + 1 < points.shape[1]:
        stop = min(last + stride, points.shape[1] - 1)
        poly = cv2.convexHull(points[:, last : stop + 1].reshape(-1, 2))
        if peak(layer, poly):
            break
        if priority is not None:
            risk = max(risk, peak(priority, poly))
        last = stop
    if not last or peak(layer, strip_pixels(uv[3:5, : last + 1], scale)):
        return 0, 0
    return last + 1, risk


def plan(
    view,
    ref,
    target,
    hidden,
    beam,
    length,
    previous,
    objects,
    heading,
    motion,
    hazards=None,
    traffic=None,
    chart=None,
):
    """Only return a new trajectory satisfying the configured motion model."""
    goal = view.local.ne(target) - ref
    distance = np.linalg.norm(goal)
    start = max(3.0, length / 2 + 2.5)
    end = min(distance, start + 18.0, view.limit)
    if end - start < 1.5:
        return None, "near_goal" if distance < start + 1.5 else "limited_view"
    priority = None
    if objects:
        strip = straight_strip(
            view, ref, goal + ref, max(3.0, length / 2 + 1), end, beam, hidden.shape
        )
        priority = priority_map(objects, strip)
    if hidden.all():
        return None, "no_water"
    speed = motion.speed_mps
    if speed < 0.15:
        return None, "slow"
    if abs(math.radians(motion.yaw_dps)) > motion.limits.rate_limit(speed) + 1e-9:
        return None, "turn_limit"
    axis = goal / distance
    side = np.array([-axis[1], axis[0]])
    offsets = COURSE_OFFSETS
    if traffic is not None or chart is not None:
        offsets += tuple(x for x in COURSE_OFFSETS if x)
    ne, yaw, rate, times = trajectories(heading, goal, motion, end, offsets)
    progress = ne @ axis
    along = np.diff(progress, axis=1)
    valid = (along > 0) & (progress[:, 1:] <= end)
    last = np.cumprod(valid, axis=1).sum(axis=1) + 1
    starts = np.argmax(progress >= start, axis=1)
    uv = visible_band(view, ne + ref, yaw, length, beam)
    scale = np.array(
        [hidden.shape[1] / view.cam.width, hidden.shape[0] / view.cam.height]
    )
    layer = hidden.astype(np.uint8)
    prior = view.local.ne(previous) - ref if previous is not None else None
    stride = max(1, int(0.65 / (times[1] * speed)))
    blocked = False
    chart_blocked = False
    best, score = None, -math.inf
    # Check the destination course before biased alternatives.
    # This still simulates yaw, reaction time, wind and current.
    direct = COURSE_OFFSETS.index(0)
    clear_course = None
    for i in (direct, *range(direct), *range(direct + 1, len(last))):
        b = last[i]
        a = visible_start(uv[i], starts[i], b, layer, scale)
        if a == 0 or b <= a + 1:
            continue
        band = uv[i, :, a:b]
        valid = np.isfinite(band).all(axis=(0, 2))
        if not valid.all():
            band = band[:, : np.argmin(valid)]
        count, risk = sweep(band, layer, priority, scale, stride)
        b = a + count
        if (
            not count
            or progress[i, b - 1] - progress[i, a] < 1.5
            or times[b - 1] <= motion.limits.delay_s
        ):
            continue
        crest = 0.0
        if hazards is not None:
            crest = hazards.assess(ne[i, :b] + ref, beam, length)
            if crest is None:
                continue
        penalty, encounter = 0.0, None
        if traffic is not None:
            check = traffic.assess(
                ne[i, :b], times[:b], goal, mode="power", yaw=yaw[i, :b]
            )
            if check is None:
                blocked = True
                continue
            penalty, encounter = check
        if chart is not None:
            chart_cost = chart.assess(ne[i, :b], yaw[i, :b], goal, "power", times[:b])
            if chart_cost is None:
                chart_blocked = True
                continue
            penalty += chart_cost
        points = ne[i, a:b]
        lateral = points @ side
        # A short clear prefix is not a clear course. Require the simulated
        # hull to have passed every check up to the local planning horizon.
        if (
            i == direct
            and risk <= 1
            and not crest
            and not penalty
            and b == last[i]
            and b < len(times)
            and progress[i, b] > end
        ):
            clear_course = progress[i, a:b], lateral
        change = 0.0
        if prior is not None and np.all(np.diff(prior @ axis) > 0):
            check = min(b - 1, a + int(2 / (speed * times[1])))
            stations = progress[i, [a, check]]
            old = np.interp(stations, prior @ axis, prior @ side)
            if clear_course is not None:
                # Move the continuity reference back towards the unblocked
                # trajectory instead of perpetuating the last avoidance turn.
                reconnect = np.interp(stations, *clear_course) - old
                old += reconnect * (0.1 / max(0.1, math.hypot(*reconnect)))
            change = math.hypot(*(lateral[[0, check - a]] - old))
        offset = float(np.max(abs(lateral)))
        gain = distance - np.linalg.norm(goal - points[-1])
        # Ignore tiny differences between exposures. Resist larger jumps,
        # but never let an old detour carry an unlimited cost to leave it.
        turn = np.sum(abs(np.diff(yaw[i, :b])))
        value = (
            gain
            - 0.65 * offset
            - min(6.0, 10 * max(0, change - 0.05) ** 2)
            - 0.32 * max(0, risk - 1)
            - penalty
            - 8 * crest
            - 0.5 * turn
            - 0.02 * abs(offsets[i])
        )
        if value <= score or gain <= 0:
            continue
        score = value
        winner = i, a
        peak_rate = float(np.max(abs(rate[i, :b])))
        best = dict(
            ne=points + ref,
            pixels=band[0, :count],
            edges=band[1:3, :count],
            outer=band[3:5, :count],
            offset_m=offset,
            reach_m=float(progress[i, b - 1]),
            detour=i != direct and offset > 0.1,
            maneuver=dict(
                course_bias_deg=offsets[i],
                peak_yaw_dps=math.degrees(peak_rate),
                crest_m=crest,
                encounter=encounter,
                min_radius_m=speed / peak_rate if peak_rate > 1e-7 else None,
                end_s=float(times[b - 1]),
                start_s=float(times[a]),
                first_turn_deg=math.degrees(yaw[i, a] - yaw[i, 0]),
            ),
        )
        if i == direct and clear_course is not None and change <= 0.05:
            break
    if best is None and blocked and "power" in traffic.refused:
        return None, "colregs_hold"
    if best is None and chart_blocked:
        return None, "chart_hold"
    if best is not None:
        i, a = winner
        best["guide"] = bow_guide(
            view, ref, ne[i, : a + 1] + ref, yaw[i, : a + 1], length, beam, layer, best
        )
    return (
        (best, "replan" if best["detour"] else "direct")
        if best
        else (None, "ais_conflict" if blocked else "no_maneuver")
    )
