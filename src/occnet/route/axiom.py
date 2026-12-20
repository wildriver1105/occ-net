"""Receive-only NMEA 2000 navigation. No inference of a leg from a route list."""

import math
import struct

PGNS = (129283, 129284, 129285)
TTL = 5.0


def point(data, offset):
    lat, lon = struct.unpack_from("<ii", data, offset)
    if not (-900000000 < lat < 900000000 and abs(lon) <= 1800000000):
        raise ValueError("missing or invalid waypoint")
    return lat / 1e7, lon / 1e7


def lau(data, offset):
    size, code = struct.unpack_from("BB", data, offset)
    end = offset + size
    if size < 2 or end > len(data) or code not in (0, 1):
        raise ValueError("bad STRING_LAU")
    name = data[offset + 2 : end].decode("ascii" if code else "utf-16-le")
    return name.rstrip("\x00"), end


def decode(pgn, data):
    if pgn == 129283:
        _, flags, xte, _ = struct.unpack("<BBiH", data)
        return {
            "terminated": (False, True, None, None)[flags >> 6],
            "mode": flags & 15,
            "xte_m": xte / 100 if xte <= 2147483644 else None,
        }
    if pgn == 129284:
        _, distance, flags, _, _, _, bearing, origin, target, _, _, _ = struct.unpack(
            "<BIBIHHHIIiih", data
        )
        return {
            "latlon": point(data, 24),
            "origin_id": origin if origin <= 0xFFFFFFFC else None,
            "waypoint_id": target if target <= 0xFFFFFFFC else None,
            "distance_m": distance / 100 if distance <= 0xFFFFFFFC else None,
            "bearing_deg": math.degrees(bearing / 10000) if bearing <= 62831 else None,
            "reference": ("true", "magnetic", None, None)[flags & 3],
            "arrival_circle": (flags >> 4 & 3) == 1,
        }
    start, count, database, route, flags = struct.unpack_from("<HHHHB", data)
    name, offset = lau(data, 9)
    offset += 1  # reserved
    points = []
    for _ in range(count):
        (wid,) = struct.unpack_from("<H", data, offset)
        label, offset = lau(data, offset + 2)
        points.append({"id": wid, "name": label, "latlon": point(data, offset)})
        offset += 8
    if offset != len(data):
        raise ValueError("inconsistent route count")
    return {
        "start": start,
        "database": database,
        "route_id": route,
        "direction": flags & 7,
        "name": name,
        "waypoints": points,
    }


class Navigation:
    """Used under the gateway receiver lock. Times are host receipt seconds."""

    def __init__(self, src=None):
        self.src = src
        self.pending = {}
        self.sources = {}
        self.raw = None
        self.gateway = {}
        self.products = {}
        self.errors = 0

    def expire(self, now):
        for key, pending in list(self.pending.items()):
            if now - pending[0] > 1:
                del self.pending[key]
                self.errors += 1

    def packet(self, key, data, now):
        self.expire(now)
        key = (*key, data[0] >> 5)
        index = data[0] & 31
        previous = self.pending.pop(key, None)
        if index == 0:
            if previous:
                self.errors += 1
            size = data[1]
            if not 1 <= size <= 223:
                raise ValueError
            start, buf = now, data[2:]
        else:
            if not previous or previous[1] != index:
                raise ValueError
            start, _, size, buf = previous
            buf += data[1:]
        if len(buf) >= size:
            return buf[:size]
        if len(data) != 8:
            raise ValueError
        self.pending[key] = start, index + 1, size, buf
        return None

    def ingest(self, row):
        kind = row.get("type")
        if kind == "raw":
            self.raw = row.get("on") is True
            if not self.raw:
                self.pending.clear()
                self.sources.clear()
            return
        if kind == "hello":
            self.gateway.update(fw=row.get("fw"), via=row.get("via"))
            return
        if kind == "canhealth":
            previous = self.gateway.get("health", {}).get("rxFrames")
            frames = row.get("rxFrames")
            health = {
                k: row.get(k)
                for k in ("state", "rxFrames", "rxMissed", "netDrops", "timestamp")
            }
            if type(previous) is int and type(frames) is int:
                health["receiving"] = frames > previous
            self.gateway["health"] = health
            if row.get("state") in ("bus_off", "stopped", "recovering"):
                self.pending.clear()
                self.sources.clear()
            return
        if kind == "pgnseen":
            self.gateway["seen_since_boot"] = row["pgns"]
            return
        if kind == "product" and type(row.get("src")) is int:
            self.products[row["src"]] = " ".join(
                v for v in (row.get("model"), row.get("modelVer")) if isinstance(v, str)
            )
            return
        if kind != "n2k_raw" or self.raw is False:
            return
        pgn, src, now = row.get("pgn"), row.get("src"), row["timestamp"]
        if pgn not in PGNS or type(src) is not int or not 0 <= src <= 253:
            return
        state = self.sources.setdefault(src, {})
        try:
            data = bytes.fromhex(row["hex"])
            if not 1 <= len(data) <= 8:
                raise ValueError
            if pgn != 129283:
                data = self.packet((src, pgn, row.get("dst", 255)), data, now)
                if data is None:
                    return
            result = decode(pgn, data)
        except (KeyError, IndexError, ValueError, TypeError, struct.error):
            if pgn == 129284:
                state.pop(129284, None)
            self.errors += 1
            return
        if state.get(129283, {}).get("terminated") and (
            pgn == 129284 or (pgn == 129283 and result["terminated"] is None)
        ):
            return
        state[pgn] = dict(timestamp=now, **result)
        if pgn == 129283 and result["terminated"]:
            state.pop(129284, None)
            state.pop(129285, None)
            self.pending = {k: v for k, v in self.pending.items() if k[0] != src}

        return result

    def snapshot(self, now):
        self.expire(now)
        reports = []
        goal = None
        for src, state in sorted(self.sources.items()):
            report = {"src": src, "status": "waiting"}
            if src in self.products:
                report["product"] = self.products[src]
            xte = state.get(129283)
            if xte and (xte["terminated"] or now - xte["timestamp"] <= TTL):
                report["xte"] = xte
                if xte["terminated"]:
                    report["status"] = "terminated"
            if 129285 in state:
                report["last_route_page"] = state[129285]
            leg = state.get(129284)
            if leg:
                age = now - leg["timestamp"]
                report.update(age_s=round(age, 2), status="stale")
                if 0 <= age <= TTL:
                    report.update(status="active", leg=leg)
                    if src == self.src:
                        goal = leg["latlon"]
            reports.append(report)
        return {
            "raw": self.raw,
            "errors": self.errors,
            "sources": reports,
            "src": self.src,
            "gateway": dict(self.gateway),
        }, goal
