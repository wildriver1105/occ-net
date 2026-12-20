"""Short, bounded manoeuvre hypothesis alongside unchanged AIS ground motion."""

from dataclasses import dataclass
import math

import numpy as np

from ..route.navigation import delta, ecef
from .maneuver import unit


@dataclass
class Forecast:
    times: np.ndarray
    points: np.ndarray
    velocity: np.ndarray
    turn: float
    acceleration: float

    def min_range(self):
        """Distance from origin to the curved prefix or any point on its final ray."""
        p = self.points[-1]
        t = max(
            0.0,
            -float(p @ self.velocity)
            / max(1e-12, float(self.velocity @ self.velocity)),
        )
        d = math.hypot(*(p + self.velocity * t))
        if len(self.times) > 1:
            d = min(d, separation(self.points, self.times)[0])
        return d

    def at(self, seconds):
        return (
            np.column_stack(
                [np.interp(seconds, self.times, col) for col in self.points.T]
            )
            + np.maximum(0, seconds - self.times[-1])[:, None] * self.velocity
        )


def forecast(reports, index, age, ne):
    """COG change and AIS ROT describe different quantities. Prefer ground track."""
    p = reports[index]
    if age >= 20 or p.sog is None or p.cog is None or p.sog <= 0.05:
        return None
    turn = acc = 0.0
    for prev in reversed(reports[max(0, index - 12) : index]):
        dt = p.time - prev.time
        if dt < 0.5:
            continue
        if dt > 20 or prev.sog is None or prev.cog is None:
            break
        if math.dist(ecef([p.lat, p.lon]), ecef([prev.lat, prev.lon])) > 25 + dt * 55:
            break
        if min(p.sog, prev.sog) >= 0.5:
            angle = delta(p.cog, prev.cog)
            if abs(angle) >= 3 and abs(angle / dt) >= 0.25:
                turn = angle / dt
        change = p.sog - prev.sog
        if abs(change) >= 0.25 and abs(change / dt) >= 0.04:
            acc = change / dt
        break
    if not turn and p.sog >= 0.5 and 0.5 <= abs(p.rot_dps or 0) <= 15:
        turn = p.rot_dps
    if not turn and not acc:
        return None
    turn = float(np.clip(turn, -10, 10))
    acc = float(np.clip(acc, -1.5, 1.5))

    # Integrate from report time, including its age. Stop accelerating/turning
    # after 8 seconds and continue along the resulting tangent.
    def velocity(t):
        speed = np.clip(p.sog + acc * t, 0, 52.6)
        return speed[..., None] * unit(np.radians(p.cog + turn * t))

    times = np.unique(np.r_[np.arange(0.0, 8.5, 0.5), age])
    steps = np.diff(times)
    moves = steps[:, None] * velocity(np.minimum(8.0, times[:-1] + steps / 2))
    points = ne + np.vstack([np.zeros(2), np.cumsum(moves, axis=0)])
    keep = times >= age
    return Forecast(times[keep] - age, points[keep], velocity(8.0), turn, acc)


def separation(relative, times):
    """Minimum over all segments, including closest passes between samples."""
    step = np.diff(relative, axis=0)
    fraction = np.clip(
        -np.einsum("ij,ij->i", relative[:-1], step)
        / np.maximum(1e-12, np.einsum("ij,ij->i", step, step)),
        0,
        1,
    )
    dist = np.linalg.norm(relative[:-1] + step * fraction[:, None], axis=1)
    k = dist.argmin()
    return float(dist[k]), float(times[k] + fraction[k] * (times[k + 1] - times[k]))


def projected_cpa(path, own, horizon):
    times = np.unique(np.r_[path.times[path.times < horizon], horizon])
    return separation(path.at(times) - own * times[:, None], times)


def check_forecasts(ships, ne, times, last):
    margin, nearest = math.inf, None
    if not ships:
        return margin, nearest
    reach = float(np.linalg.norm(ne, axis=1).max()) + 3.0
    for ship in ships:
        if ship.min_range > reach + ship.radius:
            continue
        path = ship.forecast
        grid = np.union1d(times, path.times[path.times < times[-1]])
        own = np.column_stack([np.interp(grid, times, col) for col in ne.T])
        d, sec = separation(path.at(grid) - own, grid)
        if d - ship.radius < margin:
            margin = d - ship.radius
            nearest = dict(
                mmsi=ship.mmsi,
                separation_m=d,
                time_s=sec,
                projected=bool(sec > last),
                motion=True,
                changing=True,
            )
    return margin, nearest
