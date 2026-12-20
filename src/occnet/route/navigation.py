"""Timestamped gateway samples and WGS84 coordinates for short coastal replays."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .ais import decode


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite number, got {value}")
    return result


def timestamp(value):
    try:
        return number(value)
    except ValueError:
        dt = datetime.fromisoformat(value)
        if dt.utcoffset() is None:
            raise ValueError("Timestamp requires a UTC offset or Z")
        return dt.timestamp()


def coordinates(row):
    lat, lon = number(row["lat"]), number(row["lon"])
    if not (-90 < lat < 90 and -180 <= lon <= 180):
        raise ValueError("Invalid WGS84 coordinates")
    return lat, lon


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def read_route(path: Path):
    if path.suffix.lower() == ".gpx":
        routes = ElementTree.parse(path).findall("{*}rte")
        if len(routes) != 1:
            raise ValueError("Expected one GPX route (rte), not a recorded track")
        rows = (point.attrib for point in routes[0].findall("{*}rtept"))
    else:
        rows = read_csv(path)
    points = np.array([coordinates(row) for row in rows])
    if len(points) < 2:
        raise ValueError("Plan requires at least two waypoints")
    legs = np.linalg.norm(np.diff(ecef(points), axis=0), axis=1)
    if np.any((legs < 0.01) | (legs > 50000)):
        raise ValueError("Use distinct coastal waypoints no more than 50 km apart")
    return points


# Ellipsoid surface coordinates, with the instantaneous local water plane as zero.
A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def ecef(points):
    lat, lon = np.radians(np.asarray(points)).T
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.stack(
        (
            n * np.cos(lat) * np.cos(lon),
            n * np.cos(lat) * np.sin(lon),
            n * (1 - E2) * np.sin(lat),
        ),
        axis=-1,
    )


class Local:
    """North and east in metres relative to the GNSS antenna."""

    def __init__(self, lat, lon):
        self.origin = ecef([lat, lon])
        p, lam = np.radians([lat, lon])
        self.axes = np.array(
            [
                [-np.sin(p) * np.cos(lam), -np.sin(p) * np.sin(lam), np.cos(p)],
                [-np.sin(lam), np.cos(lam), 0.0],
            ]
        )

    def ne(self, xyz):
        return (xyz - self.origin) @ self.axes.T

    def latlon(self, ne):
        x, y, z = self.origin + ne @ self.axes
        r = math.hypot(x, y)
        p = math.atan2(z, r * (1 - E2))
        for _ in range(4):
            n = A / math.sqrt(1 - E2 * math.sin(p) ** 2)
            p = math.atan2(z + E2 * n * math.sin(p), r)
        return math.degrees(p), math.degrees(math.atan2(y, x))


@dataclass(frozen=True)
class Pose:
    lat: float
    lon: float
    heading: float
    pitch: float
    roll: float


class Unavailable(Exception):
    """Suppress the overlay for this exposure."""


def delta(end, start):
    return (end - start + 180) % 360 - 180


def messages(path):
    if path.suffix.lower() == ".csv":
        yield from read_csv(path)
    else:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def optional_measurement(row, key):
    """Retain an invalid observation as a gap instead of bridging over it."""
    try:
        return number(row.get(key))
    except (TypeError, ValueError):
        return None


SAILING_FIELDS = {
    "wind": "speed_kn",
    "stw": "stw_kn",
    "rot": "rot_degmin",
    "cogsog": "sog_kn",
    "current": "drift_kn",
    "rudder": "angle_deg",
    "rudder_load": "load_pct",
    "wave": "hs_m",
    "engine": "rpm",
}


class Timeline:
    """Independent channels. Never extrapolate position, heading or attitude."""

    def __init__(self, path, cfg, *, rows=None):
        self.cfg = cfg
        self.ais = defaultdict(list)
        samples = defaultdict(dict)
        sources = defaultdict(set)
        for row in messages(path) if rows is None else rows:
            kind = row.get("type", "combined")
            if kind == "ais_raw":
                if kind in cfg.sources and str(row.get("src")) != str(
                    cfg.sources[kind]
                ):
                    continue
                try:
                    report = decode(row, timestamp(row["timestamp"]))
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if report is not None:
                    self.ais[report.mmsi].append(report)
                continue
            if kind == "trim":
                name = row.get("name")
                if not isinstance(name, str) or not name.startswith("main."):
                    continue
                key = "trim/" + name
                src = str(row.get("src", ""))
                if key in cfg.sources and str(cfg.sources[key]) != src:
                    continue
                try:
                    t = timestamp(row["timestamp"])
                except (KeyError, TypeError, ValueError):
                    continue
                value = optional_measurement(row, "value")
                if (
                    row.get("valid", True) is not True
                    or row.get("zero_valid", True) is not True
                    or isinstance(row.get("value"), bool)
                    or t in samples[key]
                ):
                    value = None
                samples[key][t] = (
                    value,
                    row.get("unit"),
                    src,
                    str(row.get("zero_id", "")),
                )
                continue
            if isinstance(kind, str) and kind in SAILING_FIELDS:
                if kind in cfg.sources and str(row.get("src")) != str(
                    cfg.sources[kind]
                ):
                    continue
                key = kind
                if kind == "wind":
                    key = "wind/" + str(row.get("ref"))
                if kind == "wind" and key not in (
                    "wind/True(water)",
                    "wind/True(boat)",
                    "wind/Apparent",
                ):
                    continue
                try:
                    t = timestamp(row["timestamp"])
                except (KeyError, TypeError, ValueError):
                    continue
                measurement = optional_measurement(row, SAILING_FIELDS[kind])
                src = str(row.get("src", ""))
                if kind == "engine":
                    if "rpm" not in row:
                        continue
                    key = f"engine/{src}/{row.get('instance', 0)}"
                if kind == "rudder" and "angle_deg" not in row:
                    continue
                if t in samples[key] and samples[key][t][2] != src:
                    measurement = None
                    src = None
                if kind in ("cogsog", "current"):
                    direction = "set_deg" if kind == "current" else "cog_deg"
                    samples[key][t] = (
                        measurement,
                        optional_measurement(row, direction),
                        src,
                        row.get("ref"),
                    )
                    continue
                samples[key][t] = (
                    measurement,
                    optional_measurement(row, "angle_deg"),
                    src,
                )
                continue
            if kind not in (
                "position",
                "gnss",
                "heading",
                "attitude",
                "variation",
                "combined",
                "heave",
                "mast",
            ):
                continue
            if kind == "mast":
                if not isinstance(row.get("camera"), str):
                    continue
                kind = "mast/" + row["camera"]
            if kind in cfg.sources and str(row.get("src")) != str(cfg.sources[kind]):
                continue
            if "src" in row:
                sources[kind].add(row["src"])
            t = timestamp(row["timestamp"])
            if kind.startswith("mast/"):
                samples[kind][t] = tuple(
                    optional_measurement(row, "delta_" + axis + "_deg")
                    for axis in ("yaw", "pitch", "roll")
                )
                continue
            if kind == "heave" or (
                kind in ("combined", "attitude") and "heave_m" in row
            ):
                samples["heave"][t] = optional_measurement(row, "heave_m")
            if kind in ("gnss", "combined") and "alt_m" in row:
                samples["altitude"][t] = (
                    optional_measurement(row, "alt_m"),
                    row.get("fix"),
                    optional_measurement(row, "hdop"),
                )
            if kind in ("position", "gnss", "combined"):
                if kind == "gnss" or row.get("fix"):
                    samples["fix"][t] = row.get("fix") in (
                        "GNSS fix",
                        "DGNSS",
                        "Precise",
                        "RTK fixed",
                        "RTK float",
                    )
                if row.get("lat") not in ("", None) and row.get("lon") not in (
                    "",
                    None,
                ):
                    samples["gnss" if kind == "gnss" else "position"][t] = coordinates(
                        row
                    )
            if kind in ("variation", "combined") and row.get("var_deg") not in (
                "",
                None,
            ):
                variation = number(row["var_deg"])
                if abs(variation) > 180:
                    raise ValueError("Invalid magnetic variation")
                samples["variation"][t] = variation
            if kind in ("heading", "combined") and row.get("heading_deg") not in (
                "",
                None,
            ):
                angle = number(row["heading_deg"])
                if not 0 <= angle <= 360:
                    raise ValueError("Invalid heading")
                samples["heading"][t] = (angle, row["ref"])
            if kind in ("attitude", "combined"):
                for axis in ("pitch", "roll"):
                    value = row.get(axis + "_deg")
                    if value not in ("", None):
                        a = number(value)
                        if abs(a) > (90 if axis == "pitch" else 180):
                            raise ValueError(f"Invalid {axis}")
                        samples[axis][t] = a
        for reports in self.ais.values():
            reports.sort(key=lambda report: report.time)
        for kind, ids in sources.items():
            if len(ids) > 1:
                raise ValueError(f"Select one {kind} src in config sources: {ids}")
        if not samples["position"]:
            samples["position"] = samples.pop("gnss", {})
        for kind in ("position", "pitch", "roll", "heading"):
            if not samples[kind]:
                raise ValueError(
                    f"Missing {kind} samples, check timestamps and sources"
                )
        self.samples = samples
        self.times = {k: sorted(v) for k, v in samples.items()}

    def held(self, kind, t, ttl):
        times = self.times.get(kind, [])
        i = bisect_right(times, t) - 1
        if i < 0 or t - times[i] > ttl:
            raise Unavailable("missing_" + kind)
        return self.samples[kind][times[i]]

    def heading(self, t):
        deg, ref = self.samples["heading"][t]
        if ref == "True":
            return deg
        if ref != "Magnetic":
            raise Unavailable("unknown_heading_reference")
        var = self.cfg.variation_deg
        if var is None:
            var = self.held("variation", t, self.cfg.variation_ttl_s)
        return (deg + var) % 360

    def interpolate(self, kind, t):
        ts = self.times[kind]
        i = bisect_right(ts, t) - 1
        if i < 0 or t > ts[-1]:
            raise Unavailable("outside_" + kind)
        a = ts[i]
        b = ts[i + 1] if t > a else a
        # Also gate a spike landing exactly on the exposure timestamp.
        if a == b and i and a - ts[i - 1] <= self.cfg.max_gap_s:
            a = ts[i - 1]
        dt = b - a
        gap = self.cfg.max_gap_s
        if kind != "position" and self.cfg.attitude_gap_s is not None:
            gap = min(gap, self.cfg.attitude_gap_s)
        if dt > gap:
            raise Unavailable("gap_" + kind)
        f = (t - a) / dt if dt else 0
        values = self.samples[kind]
        if kind == "position":
            if "fix" in self.times and not all(
                self.held("fix", endpoint, self.cfg.fix_ttl_s) for endpoint in (a, b)
            ):
                raise Unavailable("no_fix")
            lat, lon = values[a]
            dy, dx = values[b][0] - lat, delta(values[b][1], lon)
            if (
                dt
                and math.dist(ecef(values[a]), ecef(values[b]))
                > self.cfg.gps_noise_m + self.cfg.max_speed_mps * dt
            ):
                raise Unavailable("jump_position")
            return lat + f * dy, (lon + f * dx + 180) % 360 - 180
        start, end = (
            (self.heading(a), self.heading(b))
            if kind == "heading"
            else (values[a], values[b])
        )
        diff = delta(end, start)
        if abs(diff) > self.cfg.max_rate_dps * dt:
            raise Unavailable("jump_" + kind)
        return start + f * diff

    def attitude(self, t):
        # Intersect the valid time brackets of three asynchronous channels.
        # Resolve magnetic variation and reject outliers before SLERP.
        axes = ("heading", "pitch", "roll")
        angles = [self.interpolate(k, t) for k in axes]
        if self.cfg.attitude_gap_s is not None:
            from scipy.spatial.transform import Rotation, Slerp

            starts, ends = [], []
            for k in axes:
                times = self.times[k]
                i = bisect_right(times, t) - 1
                if times[i] == t:
                    break
                starts.append(times[i])
                ends.append(times[i + 1])
            else:
                a, b = max(starts), min(ends)
                frames = Rotation.from_euler(
                    "ZYX",
                    [[self.interpolate(k, x) for k in axes] for x in (a, b)],
                    degrees=True,
                )
                angles = Slerp([a, b], frames)(t).as_euler("ZYX", degrees=True)
        return float(angles[0]) % 360, float(angles[1]), float(angles[2])

    def pose(self, t):
        if "fix" in self.times and not self.held("fix", t, self.cfg.fix_ttl_s):
            raise Unavailable("no_fix")
        return Pose(
            *self.interpolate("position", t),
            *self.attitude(t),
        )
