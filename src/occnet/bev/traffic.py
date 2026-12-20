"""Read-only ship association and multi-hypothesis encounter screening."""

from bisect import bisect_right
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..route.ais import TTL
from ..route.navigation import Unavailable, ecef
from .colregs import permits
from .prediction import Forecast, forecast, projected_cpa, check_forecasts
from .maneuver import KNOT, unit
from .maneuver_sensors import vector
from .reef_trial import channel


def closest(r, relative):
    """Future CPA, signed time to the line minimum. No unique time for parallel drift."""
    speed2 = float(relative @ relative)
    if speed2 < 1e-8:
        return math.hypot(*r), None
    seconds = -float(r @ relative) / speed2
    return math.hypot(*(r + max(0, seconds) * relative)), seconds


def ground(timeline, t):
    try:
        if channel(timeline, "cogsog", t)[0] == 0:
            return np.zeros(2)
        speed, cog = vector(timeline, "cogsog", t)
        return speed * KNOT * unit(math.radians(cog))
    except Unavailable:
        return None


@dataclass
class Ship:
    mmsi: str
    ne: np.ndarray
    velocity: np.ndarray | None
    radius: float
    info: dict
    forecast: Forecast | None = None
    min_range: float = 0.0


class Traffic:
    """One causal snapshot. Position and velocity are north/east from hull centre."""

    def __init__(self, timeline, t, origin, vessel):
        self.ships = []
        self.changing = []
        self.obligations = []
        self.refused = set()
        self.horizon = vessel.ais_horizon_s
        self.own = None
        self.expired = 0
        if not getattr(timeline, "ais", None):
            return
        self.own = ground(timeline, t)
        for key, reports in timeline.ais.items():
            if key == vessel.own_mmsi:
                continue
            index = bisect_right(reports, t, key=lambda r: r.time) - 1
            if index < 0:
                continue
            p = reports[index]
            age = t - p.time
            if age > TTL:
                self.expired += age <= TTL + 5
                continue

            # A single implausible jump must not move a nearby exclusion
            # offshore. Permit returning to the pre-spike track immediately.
            def consistent(old):
                dt = p.time - old.time
                return (
                    dt <= TTL
                    and math.dist(ecef([p.lat, p.lon]), ecef([old.lat, old.lon]))
                    <= 25 + dt * 55
                )

            jump = (
                index > 0
                and t - reports[index - 1].time <= TTL
                and not any(
                    consistent(old) for old in reports[max(0, index - 2) : index]
                )
            )
            if jump:
                p = reports[index - 1]
                age = t - p.time
            xyz = ecef([p.lat, p.lon])
            if np.linalg.norm(xyz - origin.origin) > 12 * 1852:
                continue
            ne = origin.ne(xyz)
            path = None if jump else forecast(reports, index, age, ne)
            velocity = None
            if p.sog is not None and (p.cog is not None or p.sog == 0):
                velocity = p.sog * unit(math.radians(p.cog or 0))
                ne += velocity * age
            distance = math.hypot(*ne)
            # Configured centre separation is a floor, not a measured target size.
            radius = max(
                vessel.ais_clearance_m, math.hypot(vessel.length_m, vessel.beam_m) / 2
            )
            radius += (0 if p.accurate else 10) + 0.25 * age
            cpa = tcpa = None
            alert = distance <= radius
            if velocity is not None and self.own is not None:
                cpa, tcpa = closest(ne, velocity - self.own)
                alert |= (
                    tcpa is not None and 0 <= tcpa <= self.horizon and cpa <= radius
                )
            info = dict(
                mmsi=key,
                age_s=age,
                range_m=distance,
                cog_deg=p.cog,
                heading_deg=p.heading,
                nav_status=p.status,
                rot_dps=p.rot_dps,
                sog_kn=None if p.sog is None else p.sog / KNOT,
                cpa_m=cpa,
                tcpa_s=tcpa,
                alert=alert,
                clearance_m=radius,
                jump=jump,
                accurate=p.accurate,
                radar=False,
                cameras=[],
            )
            ship = Ship(key, ne, velocity, radius, info, path)
            self.ships.append(ship)
            if path is not None:
                ship.min_range = path.min_range()
                self.changing.append(ship)
                trend = info["forecast"] = dict(
                    turn_dps=path.turn, accel_mps2=path.acceleration
                )
                if self.own is not None:
                    d, sec = projected_cpa(path, self.own, self.horizon)
                    trend.update(cpa_m=d, tcpa_s=sec)
                    info["alert"] |= d <= radius
        self.ships.sort(key=lambda s: (not s.info["alert"], s.info["range_m"]))
        if self.ships:
            self.positions = np.array([s.ne for s in self.ships])
            # Missing motion is excluded at the last location. Do not derive a CPA.
            self.velocities = np.array(
                [
                    s.velocity if s.velocity is not None else (0.0, 0.0)
                    for s in self.ships
                ]
            )
            self.radii = np.array([s.radius for s in self.ships])
            denom = np.einsum("ij,ij->i", self.velocities, self.velocities)
            self.approach = -np.einsum(
                "ij,ij->i", self.positions, self.velocities
            ) / np.maximum(denom, 1e-12)

    def report(self, body):
        for ship in self.ships:
            if ship.forecast is not None:
                ship.info["forecast"]["fr"] = (
                    ship.forecast.at(np.r_[0:9, 60]) @ body
                ).tolist()
            ship.info["fr"] = (ship.ne @ body).tolist()
            if ship.velocity is not None:
                ship.info["velocity_fr"] = (ship.velocity @ body).tolist()
        return dict(
            targets=[s.info for s in self.ships],
            horizon_s=self.horizon,
            expired=self.expired,
            own_motion=self.own is not None,
        )

    def radar(self, layer, body):
        """Evaluate echoes at sweep time. Discard shared gates and opposite Doppler."""
        if not self.ships or layer is None or not layer.accept:
            return
        echoes = layer.returns[layer.used]
        if not len(echoes):
            return
        tree = cKDTree(echoes[:, :2])
        max_age = echoes[:, 6].max()
        matches = []
        owners = np.zeros(len(echoes), int)
        for s in self.ships:
            if s.velocity is None:
                continue
            fr = s.ne @ body
            velocity = s.velocity @ body
            gate = min(15.0, 4.0 + 0.02 * s.info["range_m"])
            nearby = tree.query_ball_point(fr, gate + math.hypot(*velocity) * max_age)
            if not nearby:
                continue
            points = echoes[nearby]
            residual = np.linalg.norm(
                points[:, :2] + points[:, 6, None] * velocity - fr, axis=1
            )
            ok = residual <= gate
            if self.own is not None:
                closing = (self.own - s.velocity) @ s.ne / max(0.1, s.info["range_m"])
                ok &= points[:, 3] * closing >= -0.5
            ids = np.asarray(nearby)[ok]
            owners[ids] += 1
            if len(ids):
                matches.append((s, ids, float(residual[ok].min())))
        for s, ids, error in matches:
            if np.all(owners[ids] == 1):
                s.info.update(radar=True, radar_error_m=error)

    def camera(self, name, view, ref, maps, hidden, image):
        """Require a distinct water-adjacent ship component, never a buoy hit."""
        if not self.ships:
            return
        mask = (maps[:, :, 1] >= 48) & ~hidden
        stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
        boxes = [
            (x, y, w, h)
            for x, y, w, h, n in stats
            if n >= 10 and (maps[y + h : y + h + 6, x : x + w, 0] >= 180).any()
        ]
        if not boxes:
            return
        scale = np.array([view.cam.width / 640, view.cam.height / 360])
        uv = view.project(np.array([(*(s.ne + ref), 0.0) for s in self.ships])) / scale
        pairs = []
        for i, (u, v) in enumerate(uv):
            if not math.isfinite(u) or self.ships[i].velocity is None:
                continue
            for j, (x, y, w, h) in enumerate(boxes):
                if abs(u - x - w / 2) <= w / 2 + 10 and abs(v - y - h) <= min(
                    22, 8 + 0.25 * h
                ):
                    pairs.append((i, j))
        for i, j in pairs:
            if any((i == a) != (j == b) for a, b in pairs):
                continue
            ship = self.ships[i]
            ship.info["cameras"].append(name)
            x, y, w, h = boxes[j]
            anchor = (int(x * scale[0]), max(16, int(y * scale[1]) - 4))
            for color, thick in (((10, 20, 30), 3), ((255, 232, 110), 1)):
                cv2.putText(
                    image,
                    ship.mmsi,
                    anchor,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.45, view.cam.width / 1600),
                    color,
                    thick,
                    cv2.LINE_AA,
                )

    def assess(self, ne, times, goal, *, mode=None, yaw=None):
        """Minimise relative separation inside every timed leg, including reaction delay.

        Continue at terminal ground velocity only for AIS screening, at most
        to the remaining destination distance. This is never a rendered leg.
        """
        speed = (ne[-1] - ne[-2]) / (times[-1] - times[-2])
        tail = min(
            self.horizon - times[-1],
            math.hypot(*(goal - ne[-1])) / max(0.01, math.hypot(*speed)),
        )
        last = times[-1]
        if tail > 0:
            times = np.append(times, last + tail)
            ne = np.vstack([ne, ne[-1] + speed * tail])
        if not self.ships:
            return 0.0, None
        if mode and not permits(self.obligations, mode, ne, times, yaw, self.own):
            self.refused.add(mode)
            return None
        margin, nearest = check_forecasts(self.changing, ne, times, last)
        if margin <= 0:
            return None
        straight = self._straight(ne, times, last)
        if straight is None:
            return None
        if straight[0] < margin:
            margin, nearest = straight
        return max(0.0, 3.0 - margin), nearest

    def _straight(self, ne, times, last):
        # Cull only when the entire target segment stays outside the disc
        # containing this rollout, the clearance radius and the soft margin.
        nearest = (
            self.positions
            + self.velocities * np.clip(self.approach, 0, times[-1])[:, None]
        )
        limit = np.linalg.norm(ne, axis=1).max() + self.radii + 3.0
        ids = np.flatnonzero(np.linalg.norm(nearest, axis=1) <= limit)
        if not len(ids):
            return math.inf, None
        delta = (
            self.positions[ids, None, :]
            - ne
            + times[:, None] * self.velocities[ids, None, :]
        )
        step = np.diff(delta, axis=1)
        fraction = np.clip(
            -np.einsum("ijk,ijk->ij", delta[:, :-1], step)
            / np.maximum(1e-12, np.einsum("ijk,ijk->ij", step, step)),
            0,
            1,
        )
        distances = np.linalg.norm(delta[:, :-1] + step * fraction[:, :, None], axis=2)
        margins = distances - self.radii[ids, None]
        i, k = np.unravel_index(margins.argmin(), margins.shape)
        margin = float(margins[i, k])
        if margin <= 0:
            return None
        s = self.ships[ids[i]]
        sec = float(times[k] + fraction[i, k] * (times[k + 1] - times[k]))
        return margin, dict(
            mmsi=s.mmsi,
            separation_m=float(distances[i, k]),
            time_s=sec,
            projected=bool(sec > last),
            motion=s.velocity is not None,
        )
