"""Wind-relative, short-horizon sailing candidates. Never sends helm commands."""

from dataclasses import dataclass
import math

import numpy as np

from .detour import peak, priority_map, straight_strip, strip_pixels
from .maneuver import KNOT, bow_guide, unit, visible_band, visible_start, sweep


@dataclass(frozen=True)
class Polar:
    """Rows by true wind speed, columns by absolute true wind angle."""

    tws_kn: list[float]
    twa_deg: list[float]
    boat_kn: list[list[float]]
    tack_s: float
    gybe_s: float
    response_s: float
    coast_s: float

    def __post_init__(self):
        def positive(x, limit):
            return type(x) in (float, int) and 0 < x <= limit

        def axis(xs, limit):
            return (
                isinstance(xs, list)
                and 2 <= len(xs) <= 100
                and all(positive(x, limit) for x in xs)
                and all(a < b for a, b in zip(xs, xs[1:]))
            )

        if (
            not axis(self.tws_kn, 150)
            or not axis(self.twa_deg, 180)
            or not self.twa_deg[0] < 90 < self.twa_deg[-1]
            or not isinstance(self.boat_kn, list)
            or len(self.boat_kn) != len(self.tws_kn)
            or not all(
                isinstance(row, list)
                and len(row) == len(self.twa_deg)
                and all(positive(x, 60) for x in row)
                for row in self.boat_kn
            )
            or not all(
                positive(x, 300)
                for x in (self.tack_s, self.gybe_s, self.response_s, self.coast_s)
            )
        ):
            raise ValueError(
                "폴라의 풍속·풍각 순서, 양수 선속, 행렬 크기와 시간을 확인하세요."
            )

    def curve(self, tws):
        if not self.tws_kn[0] <= tws <= self.tws_kn[-1]:
            return None
        j = max(1, int(np.searchsorted(self.tws_kn, tws)))
        a, b = self.tws_kn[j - 1 : j + 1]
        f = (tws - a) / (b - a)
        return KNOT * (
            (1 - f) * np.array(self.boat_kn[j - 1]) + f * np.array(self.boat_kn[j])
        )


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def crossings(yaw, wind):
    """Signed event code per interval, +1 through the bow, -1 through the stern.

    Continuous headings distinguish a gybe at ±180 from a tack at zero.
    """
    zones = np.floor((yaw - wind) / np.pi).astype(int)
    edges = np.maximum(zones[..., 1:], zones[..., :-1])
    return np.where(np.diff(zones) == 0, 0, np.where(edges % 2, -1, 1))


def legs(goal, motion, angles, curve):
    """Sample balanced two-leg solutions in the ground velocity plane.

    Solve v1*t1 + v2*t2 = goal with nonnegative leg times. Include both
    orders, direct sailing, several switch points, and obstacle detours.
    """
    wind = math.radians(motion.wind_from_deg)
    course = math.atan2(goal[1], goal[0])
    grid = np.unique(np.r_[angles, np.linspace(angles[0], angles[-1], 49)])
    relative = np.r_[-grid[::-1], grid]
    headings = wind + relative
    right = unit(headings + np.pi / 2)
    velocities = (
        unit(headings) * np.interp(abs(relative), angles, curve)[:, None]
        + motion.current
        + right * (right @ motion.drift)[:, None]
    )
    axis = unit(course)
    f = velocities @ axis
    x = velocities @ unit(course + np.pi / 2)
    det = f[:, None] * x[None, :] - x[:, None] * f[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = x[None, :] / det
        b = -x[:, None] / det
        duration = np.where((a >= 0) & (b >= 0) & (abs(det) > 1e-9), a + b, np.inf)
    fastest = np.min(duration)
    if not np.isfinite(fastest):
        return None
    # Nearby alternative headings on each board, including the VMG extrema.
    direct = wrap(course - wind)
    prefs = np.clip(
        abs(direct) + np.radians(np.arange(-36, 37, 4)), angles[0], angles[-1]
    )
    prefs = np.unique(
        np.r_[
            prefs,
            angles[0],
            angles[-1],
            grid[np.argmax(np.interp(grid, angles, curve) * np.cos(grid))],
            grid[np.argmax(-np.interp(grid, angles, curve) * np.cos(grid))],
        ]
    )
    candidates = [(h, h, np.inf) for h in np.r_[-prefs, prefs]]
    # Best opposing-board combination, including early/late manoeuvres.
    n = len(grid)
    pair = duration[:n, n:]
    if np.isfinite(pair).any():
        i, j = np.unravel_index(pair.argmin(), pair.shape)
        j += n
        for u, v in [(i, j), (j, i)]:
            for t in [
                0.0,
                3.5 / motion.speed_mps,
                6.0 / motion.speed_mps,
                a[u, v] * np.linalg.norm(goal),
            ]:
                candidates.append((relative[u], relative[v], t))
    # A local obstruction may require a change of board even on a reach.
    for sign in (-1, 1):
        for theta in (angles[0], min(angles[-1], math.radians(155))):
            for dist in (3.5, 6.0):
                candidates.append(
                    (sign * theta, -sign * theta, dist / motion.speed_mps)
                )
    first, second, switch = np.array(candidates).T
    return first + wind, second + wind, switch, float(1 / fastest)


def rollouts(heading, motion, polar, angles, curve, options, end):
    first, second, switch, _ = options
    limits = motion.limits
    current, drift = motion.current, motion.drift
    wind = math.radians(motion.wind_from_deg)
    max_speed = max(curve.max(), motion.speed_mps)
    dt = min(
        0.4,
        0.30 / (max_speed + np.linalg.norm(current) + np.linalg.norm(drift)),
        5 / limits.yaw_dps,
    )
    steps = min(
        260, math.ceil(min(55, 1.6 * end / motion.speed_mps + limits.delay_s) / dt)
    )
    times = np.arange(steps + 1) * dt
    shape = (len(first), steps + 1)
    ne = np.zeros((*shape, 2))
    yaw = np.full(shape, math.radians(heading))
    speed = np.full(shape, motion.speed_mps, dtype=float)
    rate = np.full(shape, math.radians(motion.yaw_dps))
    legal = np.ones(shape, bool)
    accel = math.radians(limits.yaw_accel_dps2)
    rate_max = math.radians(limits.yaw_dps)
    recover = np.zeros(len(first))
    for k, t in enumerate(times[:-1]):
        h, r, u = yaw[:, k], rate[:, k], speed[:, k]
        demand = np.where(t < switch, first, second)
        err = wrap(demand - h)
        target = np.interp(abs(wrap(h - wind)), angles, curve, left=0.0, right=0.0)
        # While the sail is being reset the hull coasts. The same durations
        # enter the ranking as a crew workload penalty, not an extra time step.
        target[t < recover] = 0.0
        tau = np.where(target > 0, polar.response_s, polar.coast_s)
        unew = speed[:, k + 1] = u + (target - u) * (-np.expm1(-dt / tau))
        cap = np.minimum(
            rate_max,
            np.minimum(
                np.minimum(u, unew) / limits.radius_m,
                limits.lateral_mps2 / np.maximum(u, unew),
            ),
        )
        # Anticipate deceleration before reaching the new heading.
        desired = np.clip(
            np.sign(err) * np.minimum(abs(err) / 0.85, np.sqrt(1.5 * accel * abs(err))),
            -cap,
            cap,
        )
        dr = dt * accel if t >= limits.delay_s else 0.0
        rn = rate[:, k + 1] = r + np.clip(desired - r, -dr, dr)
        legal[:, k + 1] = (abs(rn) <= cap + 1e-9) & (unew >= 0.15)
        hn = yaw[:, k + 1] = h + dt * (r + rn) / 2
        changed = np.floor((h - wind) / np.pi) != np.floor((hn - wind) / np.pi)
        recover[changed] = (
            t + dt + np.where(np.cos(h[changed] - wind) > 0, polar.tack_s, polar.gybe_s)
        )
        mid = (h + hn) / 2
        right = unit(mid + np.pi / 2)
        ne[:, k + 1] = ne[:, k] + dt * (
            unit(mid) * ((u + unew) / 2)[:, None]
            + current
            + right * (right @ drift)[:, None]
        )
    return ne, yaw, rate, speed, times, legal


def valid_end(relative, events, angles):
    """Never terminate a preview in irons or drift through a forbidden sector."""
    outside = (abs(relative) < angles[0] - 1e-8) | (abs(relative) > angles[-1] + 1e-8)
    borders = np.flatnonzero(np.diff(np.r_[False, outside, False])).reshape(-1, 2)
    for a, b in borders:
        if not a or b == len(relative) or np.count_nonzero(events[a - 1 : b]) != 1:
            return a
    return len(relative)


def plan_sail(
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
    polar,
    hazards=None,
    traffic=None,
    chart=None,
):
    goal = view.local.ne(target) - ref
    distance = np.linalg.norm(goal)
    start = max(3.0, length / 2 + 2.5)
    end = min(distance, start + 18.0, view.limit)
    if end - start < 1.5:
        return None, "near_goal" if distance < start + 1.5 else "limited_view"
    if hidden.all():
        return None, "no_water"
    curve = polar.curve(motion.wind_kn)
    if curve is None:
        return None, "polar_wind"
    if motion.speed_mps < 0.15:
        return None, "slow"
    if (
        abs(math.radians(motion.yaw_dps))
        > motion.limits.rate_limit(motion.speed_mps) + 1e-9
    ):
        return None, "turn_limit"
    angles = np.radians(polar.twa_deg)
    wind = math.radians(motion.wind_from_deg)
    twa = abs(wrap(math.radians(heading) - wind))
    if not angles[0] - 1e-8 <= twa <= angles[-1] + 1e-8:
        return None, "polar_angle"
    options = legs(goal, motion, angles, curve)
    if options is None:
        return None, "no_vmg"
    ne, yaw, rate, speed, times, legal = rollouts(
        heading, motion, polar, angles, curve, options, end
    )
    axis = goal / distance
    side = np.array([-axis[1], axis[0]])
    progress = ne @ axis
    legal[:, 1:] &= (np.diff(progress, axis=1) > 0) & (progress[:, 1:] <= end)
    last = np.cumprod(legal, axis=1).sum(axis=1)
    starts = np.argmax(progress >= start, axis=1)
    uv = visible_band(view, ne + ref, yaw, length, beam)
    scale = np.array(
        [hidden.shape[1] / view.cam.width, hidden.shape[0] / view.cam.height]
    )
    layer = hidden.astype(np.uint8)
    priority = None
    if objects:
        strip = straight_strip(
            view, ref, goal + ref, max(3.0, length / 2 + 1), end, beam, hidden.shape
        )
        priority = priority_map(objects, strip)
    prior = view.local.ne(previous) - ref if previous is not None else None
    events = crossings(yaw, wind)
    relative = wrap(yaw - wind)
    blocked = False
    chart_blocked = False
    best, cost = None, math.inf
    for i, (a, b) in enumerate(zip(starts, last)):
        a = visible_start(uv[i], a, b, layer, scale)
        if not a or b <= a + 1 or events[i, :a].any():
            continue
        band = uv[i, :, a:b]
        valid = np.isfinite(band).all(axis=(0, 2))
        if not valid.all():
            band = band[:, : np.argmin(valid)]
        count, risk = sweep(band, layer, priority, scale, 3)
        b = valid_end(relative[i, : a + count], events[i, : a + count - 1], angles)
        if (
            b <= a + 1
            or progress[i, b - 1] - progress[i, a] < 1.5
            or times[b - 1] <= motion.limits.delay_s
        ):
            continue
        if b != a + count and peak(layer, strip_pixels(band[3:5, : b - a], scale)):
            continue
        changes = np.flatnonzero(events[i, : b - 1])
        if len(changes) > 1:
            continue
        event = int(events[i, changes[0]]) if len(changes) else 0
        if event and b - 1 - changes[0] < 2:
            continue
        loss = {0: 0.0, 1: polar.tack_s, -1: polar.gybe_s}[event]
        if event and times[b - 1] - times[changes[0] + 1] < loss:
            continue
        crest = 0.0
        if hazards is not None:
            crest = hazards.assess(ne[i, :b] + ref, beam, length)
            if crest is None:
                continue
        penalty, encounter = 0.0, None
        if traffic is not None:
            check = traffic.assess(
                ne[i, :b], times[:b], goal, mode="sail", yaw=yaw[i, :b]
            )
            if check is None:
                blocked = True
                continue
            penalty, encounter = check
        if chart is not None:
            chart_cost = chart.assess(ne[i, :b], yaw[i, :b], goal, "sail", times[:b])
            if chart_cost is None:
                chart_blocked = True
                continue
            penalty += chart_cost
        points = ne[i, a:b]
        remaining = np.linalg.norm(goal - points[-1])
        gain = distance - remaining
        if gain <= 0:
            continue
        lateral = points @ side
        change = 0.0
        if prior is not None and np.all(np.diff(prior @ axis) > 0):
            change = abs(
                lateral[0] - np.interp(progress[i, a], prior @ axis, prior @ side)
            )
        offset = float(np.max(abs(lateral)))
        # Time to the last verified station + optimistic steady-state tail.
        # Reward longer verified prefixes rather than stopping at a hazard.
        eta = times[b - 1] + remaining / options[3]
        score = (
            eta
            + loss
            + 0.45 * offset
            + 3 * change
            + max(0, risk - 1)
            + (8 * crest + penalty) / options[3]
            - gain / options[3]
        )
        if score >= cost:
            continue
        cost = score
        winner = i, a
        peak_rate = float(np.max(abs(rate[i, :b])))
        radii = speed[i, :b] / np.maximum(1e-12, abs(rate[i, :b]))
        detail = dict(
            action={0: "hold", 1: "tack", -1: "gybe"}[event],
            switch_s=float(times[changes[0] + 1]) if event else None,
            switch_index=int(changes[0] + 1 - a) if event else None,
            loss_s=loss,
            eta_s=float(eta),
            vmg_kn=float(gain / times[b - 1] / KNOT),
            twa_deg=float(np.degrees(abs(relative[i, b - 1]))),
            target_kn=float(np.interp(abs(relative[i, b - 1]), angles, curve) / KNOT),
            end_kn=float(speed[i, b - 1] / KNOT),
            end_heading_deg=float(np.degrees(yaw[i, b - 1]) % 360),
        )
        best = dict(
            ne=points + ref,
            pixels=band[0, : b - a],
            edges=band[1:3, : b - a],
            outer=band[3:5, : b - a],
            offset_m=offset,
            reach_m=float(progress[i, b - 1]),
            detour=offset > 0.1,
            sailing=detail,
            maneuver=dict(
                peak_yaw_dps=math.degrees(peak_rate),
                crest_m=crest,
                encounter=encounter,
                min_radius_m=float(radii.min()) if peak_rate > 1e-7 else None,
                end_s=float(times[b - 1]),
                start_s=float(times[a]),
            ),
        )
    if best is None and blocked and "sail" in traffic.refused:
        return None, "colregs_hold"
    if best is None and chart_blocked:
        return None, "chart_hold"
    if best is not None:
        i, a = winner
        best["guide"] = bow_guide(
            view, ref, ne[i, : a + 1] + ref, yaw[i, : a + 1], length, beam, layer, best
        )
    return (best, "sail") if best else (None, "ais_conflict" if blocked else "no_sail")
