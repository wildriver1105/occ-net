"""Conditional open-water COLREGs screening. No command or right-of-way grant."""

import math

import numpy as np

from ..route.navigation import Unavailable, delta
from .maneuver import unit
from .reef_trial import channel
from .prediction import separation

KINDS = {
    0: "power",
    1: "anchor",
    2: "nuc",
    3: "ram",
    4: "draught",
    5: "moored",
    6: "aground",
    7: "fishing",
    8: "sail",
}
FIELDS = {
    "sight": ("unknown", "visual", "restricted", "special"),
    "kind": ("auto", *KINDS.values()),
    "own_tack": ("unknown", "port", "starboard"),
    "target_tack": ("unknown", "port", "starboard"),
}
OBS_TTL = 120.0


def observation(req, t):
    values = {key: req.get(key, options[0]) for key, options in FIELDS.items()}
    inaction = req.get("inaction", False)
    emergency = req.get("emergency", False)
    if (
        any(values[k] not in options for k, options in FIELDS.items())
        or type(inaction) is not bool
        or type(emergency) is not bool
        or ((inaction or emergency) and values["sight"] != "visual")
    ):
        raise ValueError("시인 상태, 항행 상태와 바람 방향을 확인하세요.")
    return dict(**values, inaction=inaction, emergency=emergency, time=t)


def bearing(ne):
    return math.degrees(math.atan2(ne[1], ne[0])) % 360


def wind_at(timeline, t, heading):
    try:
        speed, angle, _ = channel(timeline, "wind/True(water)", t)
        if (
            speed is not None
            and 0.5 <= speed <= 150
            and angle is not None
            and -180 <= angle <= 360
        ):
            return (heading + angle) % 360
    except Unavailable:
        pass
    return None


class Watch:
    """Remember Rule 13 while passing, even when the bearing changes."""

    def __init__(self):
        self.passing = {}

    def evaluate(self, traffic, t, heading, timeline, observations, *, commit=True):
        wind = wind_at(timeline, t, heading)
        active = {}
        for s in traffic.ships:
            info = s.info
            obs = observations.get(s.mmsi, {})
            if not obs or not 0 <= t - obs["time"] <= OBS_TTL:
                obs = observation({}, t)
            else:
                info["observation"] = obs
            kind = (
                KINDS.get(info["nav_status"], "unknown")
                if obs["kind"] == "auto"
                else obs["kind"]
            )
            rel = delta(bearing(s.ne), heading)
            info.update(relative_deg=rel, kind=kind)
            passed = self.passing.get(s.mmsi)
            if passed and not 0 <= t - passed[0] <= 45:
                passed = None
            encounter = passed[1] if passed else None
            if s.velocity is not None and traffic.own is not None:
                v = s.velocity - traffic.own
                closing = float(s.ne @ v) < 0
                course = info["heading_deg"]
                if course is None or (
                    info["cog_deg"] is not None
                    and abs(delta(course, info["cog_deg"])) > 45
                ):
                    course = info["cog_deg"]
                    info["aspect_estimated"] = True
                if course is not None and kind not in ("anchor", "moored", "aground"):
                    astern = abs(delta(bearing(-s.ne), course))
                    gaining = float(-v @ unit(math.radians(course))) > 0
                    if encounter and not closing and info["range_m"] > 2 * s.radius:
                        if (encounter == "overtaking" and astern < 90) or (
                            encounter == "overtaken" and abs(rel) < 90
                        ):
                            encounter = None
                    if not encounter and closing and info["alert"]:
                        if astern >= 110 and gaining:
                            encounter = "overtaking"
                        elif (
                            abs(rel) > 112.5
                            and float(v @ unit(math.radians(heading))) > 0
                        ):
                            encounter = "overtaken"
            if encounter:
                active[s.mmsi] = (t, encounter)
            info["rules"] = {
                mode: classify(mode, s, obs, heading, wind, encounter)
                for mode in ("power", "sail")
            }
            if info["alert"] or encounter:
                traffic.obligations.append(s)
        traffic.passing = active
        if commit:
            self.passing = active


def classify(mode, ship, obs, heading, wind, passing):
    s = ship.info
    sight = obs["sight"]
    kind = s["kind"]
    rel = s["relative_deg"]
    conditional = (
        sight == "unknown" or obs["kind"] == "auto" or s.get("aspect_estimated", False)
    )

    def result(rule, case, duty, action="clearance"):
        return dict(
            rule=rule, case=case, duty=duty, action=action, conditional=conditional
        )

    def stand(rule, case):
        if sight == "unknown":
            # Unverified visibility never authorizes relying on the other vessel.
            return result(
                rule,
                case,
                "review",
                "no_port" if case == "port_crossing" else "clearance",
            )
        if obs["emergency"] and sight == "visual":
            return result("17(b)", case, "assist", "assist")
        if obs["inaction"] and sight == "visual":
            return result(
                rule,
                case,
                "stand_on",
                "no_port" if case == "port_crossing" else "assist",
            )
        return result(rule, case, "stand_on", "maintain")

    if not s["alert"] and not passing:
        return result("7", "monitor", "monitor")
    if sight == "special":
        return result("9/10", "special", "review", "hold")
    if sight == "restricted":
        if not s["radar"]:
            return result("19", "restricted", "review", "hold")
        if abs(rel) < 90:
            return result(
                "19",
                "restricted",
                "avoid",
                "clearance" if passing == "overtaking" else "no_port",
            )
        return result(
            "19", "restricted", "avoid", "no_starboard" if rel > 0 else "no_port"
        )
    if kind in ("anchor", "moored", "aground"):
        return result("2/8", "fixed", "avoid")
    if passing == "overtaking":
        return result("13", "overtaking", "give_way")
    if passing == "overtaken":
        return stand("13/17", "overtaken")
    if kind in ("nuc", "ram", "fishing"):
        return result("18", "priority", "give_way")
    if kind == "draught":
        return result("18", "draught", "avoid")
    if kind == "unknown":
        return result("7", "unknown", "review")
    if mode == "power" and kind == "sail":
        return result("18", "sailing", "give_way")
    if mode == "sail" and kind == "power":
        return stand("18/17", "sailing")
    if mode == "sail":
        own, other = obs["own_tack"], obs["target_tack"]
        if own == "unknown" and wind is not None:
            angle = delta(wind, heading)
            if 5 < abs(angle) < 175:
                own = "port" if angle < 0 else "starboard"
                conditional = True
        if own != "unknown" and other != "unknown" and own != other:
            return (
                result("12", "opposite", "give_way")
                if own == "port"
                else stand("12/17", "opposite")
            )
        if own != "unknown" and wind is not None:
            upwind = float(ship.ne @ unit(math.radians(wind)))
            if own == other and abs(upwind) > 1:
                return (
                    result("12", "same", "give_way")
                    if upwind < 0
                    else stand("12/17", "same")
                )
            if own == "port" and upwind > 1 and other == "unknown":
                return result("12", "uncertain_tack", "give_way")
        return result("12", "unknown_tack", "review", "hold")
    cog = s["cog_deg"]
    if cog is None or not s["sog_kn"] or s["cpa_m"] is None:
        return result("7", "unknown", "review")
    if abs(rel) <= 10 and abs(delta(cog, heading + 180)) <= 20:
        return result("14", "head_on", "both", "starboard")
    if 0 < rel <= 112.5:
        return result("15/16", "starboard_crossing", "give_way", "astern")
    if -112.5 <= rel < 0:
        return stand("15/17", "port_crossing")
    return result("7", "unknown", "review")


def crosses_ahead(relative, direction):
    """Detect crossing the forward ray of a moving vessel between stations."""
    along = relative @ direction
    side = relative @ np.array([-direction[1], direction[0]])
    ids = np.flatnonzero(side[:-1] * side[1:] <= 0)
    if not len(ids):
        return False
    a, b = abs(side[ids]), abs(side[ids + 1])
    if np.any(((a + b) == 0) & (np.maximum(along[ids], along[ids + 1]) > 0)):
        return True
    return bool(np.any(along[ids] * b + along[ids + 1] * a > 0))


def permits(ships, mode, ne, times, yaw, own):
    """Screen complete candidate against every active obligation, never relax CPA."""
    if not ships:
        return True
    turn = np.degrees(np.unwrap(yaw) - yaw[0])
    for s in ships:
        decision = s.info["rules"][mode]
        action = decision["action"]
        if action == "hold":
            return False
        if action == "maintain":
            if own is None or np.max(abs(turn)) > 3:
                return False
            velocities = np.diff(ne, axis=0) / np.diff(times)[:, None]
            if np.max(np.linalg.norm(velocities - own, axis=1)) > max(
                0.1, 0.1 * math.hypot(*own)
            ):
                return False
        if action == "no_port" and turn.min() < -1:
            return False
        if action == "starboard":
            # Screen the pass itself. A return to course after passing is allowed.
            relative = s.ne + times[:, None] * s.velocity - ne
            _, sec = separation(relative, times)
            first_leg = turn[times[: len(turn)] <= sec]
            at_cpa = np.array([np.interp(sec, times, col) for col in relative.T])
            if (
                first_leg.max() < 5
                or first_leg.min() < -1
                or at_cpa @ unit(yaw[0] + math.pi / 2) >= 0
            ):
                return False
        if action == "no_starboard" and turn.max() > 1:
            return False
        if action == "astern":
            if s.velocity is None or crosses_ahead(
                ne - s.ne - times[:, None] * s.velocity, s.velocity
            ):
                return False
            if s.forecast is not None:
                grid = np.union1d(times, s.forecast.times[s.forecast.times < times[-1]])
                points = s.forecast.at(grid)
                own_at = np.column_stack([np.interp(grid, times, col) for col in ne.T])
                # In each constant-velocity sub-leg the target course is fixed.
                # Check the entire crossing, including the tangent beyond the turn.
                direction = np.diff(points, axis=0)
                side = np.column_stack([-direction[:, 1], direction[:, 0]])
                rel = own_at - points
                a, b = (
                    np.einsum("ij,ij->i", rel[:-1], side),
                    np.einsum("ij,ij->i", rel[1:], side),
                )
                ahead = np.einsum(
                    "ij,ij->i",
                    rel[:-1] * abs(b[:, None]) + rel[1:] * abs(a[:, None]),
                    direction,
                )
                if np.any((a * b <= 0) & (ahead > 0)):
                    return False
    return True
