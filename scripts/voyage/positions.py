"""Journal nav.local AIS positions against the current onboard SeaTalk fix."""

import json
import math
import os
import shutil
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "positions"


def fetch(url):
    try:
        with urlopen("http://127.0.0.1:" + url, timeout=2) as r:
            return json.load(r)
    except (ValueError, OSError):
        return {}


def valid(p):
    return all(
        isinstance(p.get(k), (int, float)) and abs(p[k]) <= bound
        for k, bound in (("lat", 90), ("lon", 180))
    )


def distance(a, b):
    lat1, lat2 = map(math.radians, (a["lat"], b["lat"]))
    dlon = math.radians(b["lon"] - a["lon"])
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return round(12742000 * math.asin(math.sqrt(min(1, h))), 1)


def combine(state, ais, now):
    gps = state.get("packets", {}).get("position") or {}
    own = None
    if valid(gps) and -1 <= now - (gps.get("timestamp") or 0) <= 5:
        own = {k: gps[k] for k in ("lat", "lon", "src", "timestamp") if k in gps}
    app = state.get("osean") or {}
    phone = None
    if (
        app.get("status") in ("ready", "no_route")
        and -1 <= now - (app.get("gps_time") or 0) <= 12
    ):
        lat, lon = app["latlon"]
        phone = {"lat": lat, "lon": lon, "timestamp": app["gps_time"]}
        if not valid(phone):
            phone = None
    active = {}
    current = -1 <= now - (ais.get("at") or 0) < 8
    for t in ais.get("targets", []) if current else []:
        m = str(t.get("mmsi") or "")
        if (
            not m.isdigit()
            or m == str(ais.get("ownMmsi"))
            or t.get("stale")
            or not valid(t)
        ):
            continue
        age = now - (t.get("posAt") or 0)
        if not -1 <= age <= 200:
            continue
        if m in active and active[m]["posAt"] >= t["posAt"]:
            continue
        p = {
            k: t.get(k)
            for k in (
                "name",
                "cls",
                "src",
                "lat",
                "lon",
                "posAt",
                "cogDeg",
                "hdgDeg",
                "sogKn",
            )
        }
        p.update(mmsi=m, distance_m=distance(own, t) if own else None)
        active[m] = p
    return {
        "timestamp": now,
        "own": own,
        "phone": phone,
        "ais": current,
        "delta_m": distance(own, phone) if own and phone else None,
        "targets": sorted(active.values(), key=lambda t: t["distance_m"] or 0),
    }


def run():
    os.umask(0o077)
    FOLDER.mkdir(exist_ok=True)
    while True:
        start = time.time()
        with (FOLDER / f"positions-{int(start * 1e6)}.jsonl").open(
            "x", buffering=1
        ) as out:
            while time.time() - start < 300:
                before = time.monotonic()
                ais = fetch("8001/api/ais/targets")
                state = fetch("8787/state")
                item = combine(state, ais, time.time())
                if shutil.disk_usage(ROOT).free < 3 * 1024**3:
                    time.sleep(30)
                    continue
                line = json.dumps(item, allow_nan=False, separators=(",", ":"))
                out.write(line + "\n")
                os.fsync(out.fileno())
                tmp = ROOT / "positions.tmp"
                tmp.write_text(line)
                tmp.replace(ROOT / "positions.json")
                time.sleep(max(0.2, 2 - (time.monotonic() - before)))


if __name__ == "__main__":
    run()
