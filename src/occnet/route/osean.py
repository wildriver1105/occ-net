"""Read Osean's boat telemetry and saved route plans. No device commands."""

from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPSConnection, HTTPException
import json
import math
import os
from pathlib import Path
import re
import threading
import time

import numpy as np

from .navigation import coordinates, ecef

HOST = "api.osean.life"
LIMIT = 8 * 1024 * 1024
POLL_S = 5
MAX_AGE_S = 120
MAX_XTE_M = 100
ARRIVAL_M = 6


class Hold(Exception):
    """Only fixed status codes may cross into the dashboard."""


def identifier(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key):
        raise ValueError("Invalid Osean ID")
    return key


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Invalid number")
    return float(x)


def point(lat, lon):
    return coordinates(dict(lat=number(lat), lon=number(lon)))


@dataclass(frozen=True)
class Config:
    device: str
    plan: str | None = None
    token_file: Path | None = None
    boat: str | None = None

    def __post_init__(self):
        identifier(self.device)
        if self.device.startswith("osd_"):
            raise ValueError("Use the device ID, never the device key")
        if self.boat is not None:
            identifier(self.boat)
        if self.plan is not None:
            identifier(self.plan)

    @classmethod
    def from_link(cls, path, plan, token_file):
        # Explicitly supplied boat_maintenance data/osean.json. Never use its key.
        data = json.loads(path.read_text())
        if (
            not isinstance(data, dict)
            or data.get("status") != "active"
            or data.get("access") == "off"
        ):
            raise ValueError("오씨안에 연결된 선박 설정이 필요합니다.")
        return cls(
            identifier(data.get("deviceId")),
            plan,
            token_file,
            identifier(data.get("boatId")),
        )

    def token(self):
        value = (
            self.token_file.read_text()
            if self.token_file
            else os.getenv("OSEAN_ID_TOKEN", "")
        ).strip()
        if value.startswith("osd_") or not re.fullmatch(
            r"[a-zA-Z0-9._-]{1,8192}", value
        ):
            raise Hold("auth")
        return value


def request(token, path, body=None):
    # Fixed origin, no redirects, no secrets in URLs or error messages.
    with closing(HTTPSConnection(HOST, timeout=2)) as conn:
        conn.request(
            "GET" if body is None else "POST",
            path,
            body=None if body is None else json.dumps(body),
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status in (401, 403):
            raise Hold("auth")
        if response.status == 404:
            raise Hold("inactive")
        if response.status != 200:
            raise Hold("unavailable")
        raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise Hold("oversize")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise Hold("invalid")
        return data


def gps(data):
    # /latest is per field. Never join latitude and longitude from different samples.
    rows = {}
    for row in data["values"]:
        key = row["path"]
        if key not in ("nav/0/lat", "nav/0/lon"):
            continue
        if key in rows:
            raise Hold("bad_fix")
        rows[key] = row
    if len(rows) != 2:
        raise Hold("no_fix")
    lat, lon = rows["nav/0/lat"], rows["nav/0/lon"]
    stamp = datetime.fromisoformat(lat["ts"])
    if stamp.utcoffset() is None or stamp != datetime.fromisoformat(lon["ts"]):
        raise Hold("bad_fix")
    return stamp.timestamp(), point(lat["value"], lon["value"])


def model_key(result):
    if result.get("compare"):
        return "motor"
    return "alt" if result.get("alt") else result["model"]


@dataclass(frozen=True)
class Plan:
    key: str
    name: str
    model: str
    points: tuple

    @classmethod
    def parse(cls, key, boat, data):
        if data.get("isArchived") or data.get("deletedAt") is not None:
            raise Hold("inactive")
        if data.get("boatId", boat) != boat or data.get("id", key) != key:
            raise Hold("wrong_boat")
        valid = [
            r
            for r in data.get("results", [])
            if r.get("ok") is True and r.get("summary")
        ]
        if not valid:
            raise Hold("no_route")
        # Same preference as Osean navigation/plans.py best().
        chosen = next(
            (r for r in valid if data.get("pick") and model_key(r) == data["pick"]),
            None,
        )
        if chosen is None:
            primary = [
                r for r in valid if not r.get("compare") and not r.get("alt")
            ] or valid
            chosen = min(
                primary, key=lambda r: number(r["summary"].get("hours") or 1e9)
            )
        return cls.from_path(
            key, str(data.get("name") or key), str(model_key(chosen)), chosen["path"]
        )

    @classmethod
    def from_path(cls, key, name, model, path):
        lats, lons = path["lat"], path["lon"]
        if (
            not isinstance(lats, list)
            or not isinstance(lons, list)
            or not 2 <= len(lats) == len(lons) <= 20000
        ):
            raise Hold("invalid")
        pts = []
        for lat, lon in zip(lats, lons):
            p = point(lat, lon)
            if not pts or p != pts[-1]:
                pts.append(p)
        if len(pts) < 2:
            raise Hold("invalid")
        lengths = np.linalg.norm(np.diff(ecef(pts), axis=0), axis=1)
        if np.any((lengths < 0.01) | (lengths > 50000)):
            raise Hold("invalid")
        return cls(
            key,
            name[:90],
            model[:48],
            tuple(pts),
        )


def document(get, path):
    result = get("/api/db/get", {"path": path})
    if result.get("path") != path or result.get("exists") is not True:
        raise Hold("inactive")
    return result["data"]


def choices(get, boat):
    prefix = f"boats/{boat}/routePlans"
    data = get(
        "/api/db/query",
        {
            "q": {
                "parent": prefix,
                "order": [{"f": "computedAt", "desc": True}],
                "limit": 30,
            }
        },
    )
    plans = []
    for item in data["docs"]:
        p = item["data"]
        parent, _, key = item["path"].rpartition("/")
        if (
            parent != prefix
            or p.get("boatId", boat) != boat
            or p.get("isArchived")
            or p.get("deletedAt") is not None
        ):
            continue
        plans.append(dict(id=identifier(key), name=str(p.get("name") or key)[:90]))
    return plans


def fetch(config, key, boat, call):
    token = config.token()

    def get(path, body=None):
        return call(token, path, body)

    base = "/api/iot/devices/" + config.device
    device = get(base)
    if (
        device["id"] != config.device
        or device["status"] != "active"
        or device.get("revokedAt")
    ):
        raise Hold("inactive")
    owner = identifier(device["boatId"])
    if boat and owner != boat:
        raise Hold("wrong_boat")
    if not key:
        meta = dict(status="select", plans=choices(get, owner))
        # Keep the chooser available even if a particular display does
        # not yet export position. Never use this preview for navigation.
        latest = get(base + "/latest")
        try:
            ts, latlon = gps(latest)
            meta.update(
                gps_time=ts, latlon=latlon, interval_s=number(device["logIntervalSec"])
            )
        except (Hold, ValueError, KeyError, TypeError, OverflowError):
            meta["gps_status"] = "no_fix"
        return owner, meta, None
    path = f"boats/{owner}/routePlans/{key}"
    data = document(get, path)
    plan = Plan.parse(key, owner, data)
    if data.get("voyageId"):
        voyage = document(get, f"boats/{owner}/voyages/{identifier(data['voyageId'])}")
        if (
            voyage.get("planId") != key
            or voyage.get("status") not in ("planned", "confirmed")
            or voyage.get("isArchived")
            or voyage.get("deletedAt") is not None
        ):
            raise Hold("inactive")
        if voyage.get("routeStatus") == "waitingForecast":
            raise Hold("no_route")
    ts, latlon = gps(get(base + "/latest"))
    return (
        owner,
        dict(
            status="ready",
            gps_time=ts,
            latlon=latlon,
            interval_s=number(device["logIntervalSec"]),
            name=plan.name,
            model=plan.model,
            total=len(plan.points),
        ),
        plan,
    )


class Feed:
    """One live session. Network work never runs in the camera loop."""

    def __init__(self, config, call=None):
        self.config = config
        self.call = call or request
        self.boat = config.boat
        self.key = config.plan
        self.generation = 0
        self.lock = threading.Lock()
        self.changed = threading.Event()
        self.stop = threading.Event()
        self.result = None
        self.follower = None
        self.newest = None

    def select(self, key):
        with self.lock:
            if key is not None:
                options = self.result[1].get("plans", []) if self.result else []
                if not any(p["id"] == key for p in options):
                    raise ValueError("현재 선박의 항로를 선택하세요.")
            self.key = key
            self.generation += 1
            self.result = None
            self.changed.set()

    def refresh(self):
        with self.lock:
            key, gen = self.key, self.generation
        started = time.monotonic()
        try:
            boat, meta, plan = fetch(self.config, key, self.boat, self.call)
            self.boat = boat
            if plan is not None:
                ts = meta["gps_time"]
                if not -1 <= time.time() - ts <= MAX_AGE_S:
                    raise Hold("stale_gps")
                if self.newest and (
                    ts < self.newest[0]
                    or (ts == self.newest[0] and self.newest[1] != meta["latlon"])
                ):
                    raise Hold("bad_fix")
                self.newest = ts, meta["latlon"]
        except Hold as exc:
            meta, plan = dict(status=str(exc)), None
        except (OSError, HTTPException):
            meta, plan = dict(status="unavailable"), None
        except (
            KeyError,
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ):
            meta, plan = dict(status="invalid"), None
        with self.lock:
            if gen == self.generation:
                self.result = started, meta, plan

    def run(self):
        while not self.stop.is_set():
            self.changed.clear()
            self.refresh()
            self.changed.wait(POLL_S if self.key else 15)

    def snapshot(self, now):
        with self.lock:
            result, key, generation = self.result, self.key, self.generation
        if result is None:
            return dict(status="waiting", selected=key), None
        start, meta, plan = result
        info = dict(meta, selected=key)
        if "gps_time" not in info:
            return info, None
        age = now - info["gps_time"]
        info["age_s"] = round(age, 1)
        if not -1 <= age <= min(MAX_AGE_S, max(25, info["interval_s"] * 2 + 5)):
            info["status" if plan else "gps_status"] = "stale_gps"
        elif plan and time.monotonic() - start > 15:
            info["status"] = "stale"
        if info["status"] != "ready":
            return info, None
        if (
            not self.follower
            or self.follower.generation != generation
            or self.follower.plan != plan
        ):
            self.follower = Follower(plan, generation)
        self.follower.cloud_progress(info)
        return info, self.follower


@contextmanager
def polling(config):
    feed = Feed(config)
    worker = threading.Thread(target=feed.run, daemon=True)
    worker.start()
    try:
        yield feed
    finally:
        feed.stop.set()
        feed.changed.set()
        worker.join(2.5)


class Follower:
    """Use the chosen polyline in order. Do not jump to a later return leg."""

    def __init__(self, plan, generation=0):
        self.plan = plan
        self.generation = generation
        self.xyz = ecef(plan.points)
        self.index = None
        self.history = deque(maxlen=1500)
        self.last_advance = None
        self.steps = np.diff(self.xyz, axis=0)
        self.lengths = np.linalg.norm(self.steps, axis=1)
        self.station = np.r_[0.0, np.cumsum(self.lengths)]

    def locate(self, position):
        starts = self.xyz[:-1]
        steps = self.steps
        f = np.sum((position - starts) * steps, axis=1) / np.sum(steps * steps, axis=1)
        distance = np.linalg.norm(
            position - starts - np.clip(f, 0, 1)[:, None] * steps, axis=1
        )
        return distance, f

    def cloud_progress(self, info):
        # The snapshot still gives a coarse position on the plan while we
        # wait for a time-aligned local fix and attitude.
        d, f = self.locate(ecef(info["latlon"]))
        j = int(d.argmin())
        info["cloud_xte_m"] = round(float(d[j]), 1)
        if d[j] <= MAX_XTE_M and not np.any(
            (d < d[j] + 3) & (np.abs(np.arange(len(d)) - j) > 1)
        ):
            info["cloud_index"] = j + 1
            remaining = (
                self.station[-1]
                - self.station[j]
                - np.clip(f[j], 0, 1) * self.lengths[j]
            )
            info["cloud_remaining_m"] = round(float(remaining), 1)

    def guide(self, info, origin, body, pose, cfg, t):
        # Cloud stamps are sampling times, not exposure times. Compare GNSS
        # antennas with a travel allowance; never substitute a cloud fix for
        # the high-rate GPS/attitude measurements used by the cameras.
        cloud = ecef(info["latlon"])
        local = ecef([pose.lat, pose.lon])
        if not self.history or t - self.history[-1][0] >= 0.2:
            self.history.append((t, local))
        info["gps_delta_m"] = round(float(np.linalg.norm(cloud - local)), 1)
        # boat_maintenance accepts up to 15 s old nav values when sampling.
        # Compare with local antenna positions in that interval when available.
        stamp = info["gps_time"]
        samples = [(ts, p) for ts, p in self.history if stamp - 15 <= ts <= stamp + 1]
        if (
            samples
            and samples[0][0] <= stamp - 14
            and samples[-1][0] >= stamp - 1
            and all(b[0] - a[0] <= cfg.max_gap_s for a, b in zip(samples, samples[1:]))
        ):
            mismatch = float(
                np.linalg.norm(np.array([p for _, p in samples]) - cloud, axis=1).min()
            )
            info["aligned_delta_m"] = round(mismatch, 1)
            limit = max(30, 2 * cfg.gps_noise_m) + cfg.max_speed_mps
        else:
            mismatch = info["gps_delta_m"]
            limit = max(30, 2 * cfg.gps_noise_m) + cfg.max_speed_mps * (
                abs(t - stamp) + 15
            )
        if info.get("source") == "app":
            # The phone sends the fix timestamp itself, without a cloud sampling delay.
            mismatch = info["gps_delta_m"]
            limit = max(30, 2 * cfg.gps_noise_m) + cfg.max_speed_mps * abs(t - stamp)
        if mismatch > limit:
            info["status"] = "gps_mismatch"
            return None
        d, f = self.locate(origin.origin)
        if self.index is None:
            k = int(d.argmin())
            if d[k] > MAX_XTE_M:
                info["status"] = "off_route"
                return None
            # Prefer a departure very close to point zero, including loops.
            if np.linalg.norm(origin.origin - self.xyz[0]) <= ARRIVAL_M:
                k = 0
            elif np.any((d < d[k] + 3) & (np.abs(np.arange(len(d)) - k) > 1)):
                info["status"] = "ambiguous"
                return None
            if "cloud_index" in info:
                j = info["cloud_index"]
                cloud_station = self.station[-1] - info["cloud_remaining_m"]
                local_station = self.station[k] + np.clip(f[k], 0, 1) * self.lengths[k]
                if abs(j - 1 - k) > 1 and abs(local_station - cloud_station) > max(
                    30, 2 * cfg.gps_noise_m
                ) + cfg.max_speed_mps * (abs(t - stamp) + 15):
                    info["status"] = "ambiguous"
                    return None
            self.index = k + 1
        i = self.index
        if i < len(self.xyz):
            dist = np.linalg.norm(self.xyz[i] - origin.origin)
            # Dense route samples must not advance merely because the
            # planner runs several times on the same stationary fix.
            moved = self.last_advance is None or np.linalg.norm(
                origin.origin - self.last_advance
            ) > min(2.0, self.lengths[i - 1] * 0.5)
            if moved and (
                dist <= min(ARRIVAL_M, 0.45 * self.lengths[i - 1])
                or (f[i - 1] >= 1 and dist <= 12)
            ):
                self.index += 1
                self.last_advance = origin.origin
        i = self.index
        if i >= len(self.xyz):
            info["status"] = "arrived"
            return None
        remaining = (
            np.linalg.norm(self.xyz[i] - origin.origin)
            + self.station[-1]
            - self.station[i]
        )
        info.update(
            index=i,
            xte_m=round(float(d[i - 1]), 1),
            remaining_m=round(float(remaining), 1),
        )
        if d[i - 1] > MAX_XTE_M:
            info["status"] = "off_route"
            return None
        # After a gap we may already be past the target, without ever having
        # observed a valid passage. Neither reverse nor skip a leg on a guess.
        if f[i - 1] >= 1 and d[i - 1] > 12:
            info["status"] = "missed_waypoint"
            return None
        pts = self.xyz[i - 1 : i + 256]
        info["path"] = (origin.ne(pts) @ body).round(2).tolist()
        info["status"] = "active"
        # For a very long leg keep the reference on that leg, within the
        # direct-to planner's 20 km tangent-plane limit.
        if np.linalg.norm(origin.origin - self.xyz[i]) > 19000:
            a, b = origin.ne(self.xyz[i - 1 : i + 1])
            start = a + (b - a) * np.clip(f[i - 1], 0, 1)
            info["intermediate"] = True
            return origin.latlon(
                start + (b - start) * (10000 / np.linalg.norm(b - start))
            )
        return self.plan.points[i]
