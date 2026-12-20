"""Read the current leg from the local Resonance route planner."""

import json
import threading
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException

from .navigation import coordinates


def destination(data):
    if not isinstance(data, dict) or type(data.get("active")) is not bool:
        raise ValueError("invalid destination response")
    if not data["active"] or data.get("arrivedAt") is not None:
        return {"status": "inactive"}
    route = data.get("route")
    if route is None or route == []:
        lat, lon = data["destLat"], data["destLon"]
        index, total = 0, 1
    else:
        index = data["pointIndex"]
        if (
            not isinstance(route, list)
            or type(index) is not int
            or not 0 <= index < len(route)
        ):
            raise ValueError("bad waypoint index")
        total = len(route)
        lon, lat = route[index]
    if any(type(x) not in (float, int) for x in (lat, lon)):
        raise ValueError("invalid route point")
    return {
        "status": "active",
        "latlon": coordinates({"lat": lat, "lon": lon}),
        "index": index,
        "total": total,
    }


def read():
    with closing(HTTPConnection("127.0.0.1", 8001, timeout=1)) as conn:
        conn.request("GET", "/api/destination")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("destination unavailable")
        body = response.read(1048577)
        if len(body) > 1048576:
            raise ValueError("oversized route")
        return destination(json.loads(body))


@contextmanager
def polling():
    stop = threading.Event()
    latest = None

    def run():
        nonlocal latest
        while not stop.is_set():
            start = time.monotonic()
            try:
                result = read()
            except (
                OSError,
                HTTPException,
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RecursionError,
            ):
                result = {"status": "unavailable"}
            latest = start, result
            stop.wait(1)

    def snapshot():
        current = latest
        if not current or time.monotonic() - current[0] > 3:
            return {"status": "waiting"}
        return current[1]

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        yield snapshot
    finally:
        stop.set()
        worker.join(2)
