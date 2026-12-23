"""Private, user-paired Osean underway link. Never exposes the BEV control API."""

import hashlib
import json
import secrets
import socketserver
import ssl
import subprocess
import threading
import time
from contextlib import contextmanager
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely import LineString, Polygon, union_all

from .navigation import Local, ecef
from .osean import Follower, Hold, Plan, number, point
from .projection import rotation

PORT = 18787
TTL = 6
MAX_BYTES = 2_000_000


def parse_route(data):
    if data is None:
        return None
    path = data["points"]
    if not isinstance(path, list) or not 2 <= len(path) <= 20000:
        raise ValueError("invalid path")
    lat, lon = zip(*path, strict=True)
    if not isinstance(data["model"], str):
        raise TypeError("invalid model")
    return Plan.from_path(
        "underway",
        "오씨안 항해 중",
        data["model"],
        {"lat": list(lat), "lon": list(lon)},
    )


def overlay(state, *, sensor_only=False):
    """Only send ephemeral WGS84 observations from a matched live exposure."""
    info = state["osean"]
    reply = {
        "status": info["status"],
        "observed": state["timestamp"],
        "nets": [],
        "paths": [],
    }
    if not state.get("pose"):
        return dict(reply, status="waiting")
    if info["status"] not in (
        "active",
        "off_route",
        "arrived",
        "no_route",
    ):
        return reply
    if info["status"] == "no_route":
        pose = state["pose"]
        if np.linalg.norm(ecef(info["latlon"]) - ecef([pose["lat"], pose["lon"]])) > 50:
            reply["status"] = "gps_mismatch"
            return reply
    # Acknowledge matched navigation even before cameras are connected.
    # Never send a sensor-only reference line as an observed water path.
    if sensor_only:
        return reply
    cameras = state["cameras"]
    good = {
        k
        for k, c in cameras.items()
        if c.get("status") == "ok"
        and c.get("lens") == "calibrated"
        and c.get("visibility") == "ok"
    }
    if not good:
        reply["status"] = "no_camera"
        return reply
    origin = Local(*state["center"])
    axes = rotation(state["pose"]["heading"], 0, 0)[:2, :2]

    def ll(points):
        return [origin.latlon(ne) for ne in np.asarray(points) @ axes.T]

    # The array triangles can span cameras. Reject the whole mixed layer if
    # any contributing source lacks calibration or a visibility check.
    exclusion = None
    if state["areas"]:
        if not state["cells"] or any(
            not c["sources"] or not set(c["sources"]) <= good for c in state["cells"]
        ):
            return dict(reply, status="no_camera")
        geometry = union_all([Polygon(p) for p in state["areas"]])
        vessel = state["vessel"]
        # Include the approach to the first sample and the hull during turns.
        radius = np.hypot(vessel["beam_m"], vessel["length_m"]) / 2
        exclusion = geometry.buffer(radius + 1)
        parts = list(getattr(geometry, "geoms", [geometry]))
        for area in sorted(parts, key=lambda p: p.area, reverse=True)[:24]:
            if area.geom_type == "Polygon" and not area.is_empty:
                ring = area.simplify(0.4).exterior.coords
                if len(ring) <= 256:
                    reply["nets"].append(ll(ring))
    if info["status"] == "active":
        name = state["route_camera"].get("raw") or state["route_camera"].get("level")
        for mode in state["propulsion"]:
            if name not in good:
                continue
            plan = cameras[name]["plan"]
            if mode == "sail":
                plan = plan.get("sail", {})
            pts = plan.get("candidate", [])
            if plan.get("status") == "water" and len(pts) >= 2:
                path = LineString(pts).simplify(0.2)
                if exclusion is not None and any(
                    exclusion.intersects(LineString([(0, 0), *points]))
                    for points in (pts, path.coords)
                ):
                    continue
                if len(path.coords) <= 256:
                    reply["paths"].append({"mode": mode, "points": ll(path.coords)})
    return reply


class Underway:
    """One phone, one recording session. No fallback to a previously saved plan."""

    def __init__(self, boat):
        self.boat = boat
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.fix = self.plan = self.follower = self.reply = None
            self.version = 0
            self.received = 0
            self.epoch = secrets.token_hex(8)

    def clear_guidance(self):
        with self.lock:
            self.reply = None
            self.follower = Follower(self.plan) if self.plan else None
            self.epoch = secrets.token_hex(8)

    def accept(self, row, now):
        if row["boat"] != self.boat or row["recording"] is not True:
            raise ValueError("inactive or wrong vessel")
        stamp = number(row["time"])
        coords = point(row["lat"], row["lon"])
        if not -1 <= now - stamp <= 12:
            raise ValueError("stale GPS")
        motion = {}
        for key, limit in (("sog_kn", 200), ("cog_deg", 360)):
            if key in row:
                value = number(row[key])
                if not 0 <= value < limit:
                    raise ValueError("invalid GPS motion")
                motion[key] = value
        version = row["version"]
        if type(version) is not int or version < 1:
            raise ValueError("invalid route version")
        with self.lock:
            if self.fix and (
                stamp < self.fix[0] or (stamp == self.fix[0] and coords != self.fix[1])
            ):
                raise ValueError("GPS out of order")
            if version != self.version:
                if version <= self.version:
                    raise ValueError("out of order route")
                self.plan = parse_route(row["route"])
                self.version = version
                self.follower = Follower(self.plan) if self.plan else None
                self.reply = None
            elif "route" in row and parse_route(row["route"]) != self.plan:
                raise ValueError("route changed without a new version")
            if self.fix and np.linalg.norm(ecef(coords) - ecef(self.fix[1])) > 30:
                self.reply = None
            self.fix = stamp, coords, motion
            self.received = time.monotonic()
            if self.reply and 0 <= now - self.reply["observed"] <= TTL:
                return self.reply
            return {"status": "waiting", "nets": [], "paths": []}

    def snapshot(self, now):
        with self.lock:
            info = {
                "source": "app",
                "status": "waiting",
                "version": self.version,
                "epoch": self.epoch,
            }
            if not self.fix or time.monotonic() - self.received > TTL:
                return info, None
            stamp, coords, motion = self.fix
            info.update(motion)
            age = now - stamp
            if not -1 <= age <= 12:
                return dict(info, status="stale_gps"), None
            info.update(
                status="no_route", gps_time=stamp, latlon=coords, age_s=round(age, 1)
            )
            if self.plan:
                info.update(
                    status="ready",
                    name=self.plan.name,
                    model=self.plan.model,
                    total=len(self.plan.points),
                    selected=self.plan.key,
                )
                self.follower.cloud_progress(info)
            return info, self.follower

    def observe(self, state, *, sensor_only=False):
        info = state["osean"]
        result = overlay(state, sensor_only=sensor_only)
        with self.lock:
            if (
                info["epoch"] == self.epoch
                and info["version"] == self.version
                and self.fix
                and info.get("gps_time") == self.fix[0]
            ):
                self.reply = result


@contextmanager
def serve(feed, host, out, port=PORT):
    """Bind only to the configured interface. Pairing material lasts one run."""
    import qrcode

    if not any(
        IPv4Address(host) in IPv4Network(net)
        for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.1/32")
    ):
        raise ValueError("--osean-lan requires a private LAN address")
    with TemporaryDirectory(dir=out, prefix="osean-") as folder:
        cert = Path(folder) / "cert.pem"
        key = Path(folder) / "key.pem"
        result = subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=OCC-Net",
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            check=False,
            capture_output=True,
        )
        if result.returncode:
            raise ValueError(
                "OCC-Net TLS 인증서를 생성하지 못했습니다. OpenSSL 설정을 확인하세요."
            )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        key.unlink()
        fingerprint = hashlib.sha256(
            ssl.PEM_cert_to_DER_cert(cert.read_text())
        ).hexdigest()
        token = secrets.token_urlsafe(32)
        occupied = threading.Lock()

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.settimeout(TTL)
                try:
                    with (
                        context.wrap_socket(self.request, server_side=True) as sock,
                        sock.makefile("rb") as f,
                    ):
                        auth = json.loads(f.readline(512))
                        if not secrets.compare_digest(
                            auth["token"], token
                        ) or not occupied.acquire(False):
                            return
                        try:
                            while True:
                                line = f.readline(MAX_BYTES + 1)
                                if not line or len(line) > MAX_BYTES:
                                    return
                                reply = feed.accept(json.loads(line), time.time())
                                sock.sendall(
                                    json.dumps(reply, allow_nan=False).encode() + b"\n"
                                )
                        finally:
                            feed.reset()
                            occupied.release()
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    OverflowError,
                    RecursionError,
                    Hold,
                ):
                    return

        with socketserver.ThreadingTCPServer((host, port), Handler) as server:
            server.daemon_threads = True
            pairing = {
                "occnet": 1,
                "boat": hashlib.sha256(feed.boat.encode()).hexdigest(),
                "host": host,
                "port": server.server_address[1],
                "pin": fingerprint,
                "token": token,
            }
            qr = Path(folder) / "osean.png"
            qrcode.make(json.dumps(pairing, separators=(",", ":"))).save(qr)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                yield qr, pairing
            finally:
                server.shutdown()
                worker.join()
