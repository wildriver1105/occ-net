"""LAN monitor and observation boundaries. No control of marine equipment."""

import hmac
import json
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import observations
import preview
from dashboard import BACKEND, ROOT, address

PAGES = {
    "/bev": "/",
    "/state": "/state",
    "/collector": "/collector",
    "/info": "/info",
    "/ui.js": "/ui.js",
    "/ui.css": "/ui.css",
    "/realtime.js": "/realtime.js",
}


def read(path):
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return {}


def report():
    now = time.time()
    collector = read(ROOT.parent / "axiom/status.json")
    archive = collector.get("archive", {})
    cams = {}
    for path in [ROOT / "salon.json", *ROOT.glob("ray-*.json")]:
        entry = read(path)
        if entry.get("status") == "recording" and now - entry.get("time", 0) > 10:
            entry["status"] = "stale"
        cams[path.stem] = {
            k: entry[k]
            for k in (
                "status",
                "frames",
                "dropped",
                "time",
                "width",
                "height",
                "reason",
            )
            if k in entry
        }
    return {
        "observations": observations.status(),
        "journal": read(ROOT / "journal.json"),
        "bridge": read(ROOT / "bridge.json"),
        "radar": read(ROOT / "radar.json"),
        "now": now,
        "free": round(shutil.disk_usage(ROOT).free / 1024**3, 1),
        "cams": cams,
        "discovery": read(ROOT / "discovery.json"),
        "enabled": (ROOT / "record-network-video").exists(),
        "archive": archive,
        "counts": collector.get("counts", {}),
        "status": collector.get("status"),
        "current": now - collector.get("updated", 0) < 10
        and now - (archive.get("last_data") or 0) < 5,
    }


class Monitor(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def video(self, name):
        code = (ROOT / "viewer-code.txt").read_bytes().strip()
        if not code or not hmac.compare_digest(
            self.headers.get("X-Viewer", "").encode(), code
        ):
            return self.send_error(403)
        if not preview.latest(name):
            return self.send_error(503)
        channel = preview.CHANNELS.setdefault(name, preview.Channel(name))
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        try:
            for frame in channel.subscribe():
                self.wfile.write(len(frame).to_bytes(4, "big") + frame)
        except OSError:
            pass

    def do_GET(self):
        if self.headers.get("Host", "").lower().split(":")[0] not in (
            "occ-net.local",
            "127.0.0.1",
            "localhost",
        ):
            return self.send_error(403)
        path = urlsplit(self.path).path
        local = getattr(self.server, "local_only", False)
        if local and self.headers.get("Host") != "127.0.0.1:8793":
            return self.send_error(403)
        try:
            if path == "/":
                body = (ROOT / "monitor.html").read_bytes()
                if local:
                    body = body.replace(b"<main>", b'<main class="local">', 1)
                mime = "text/html; charset=utf-8"
            elif path == "/marine-chart":
                chart = max((ROOT / "charts").glob("chart-*.json"), default=None)
                if chart is None:
                    return self.send_error(503)
                if self.headers.get("If-None-Match") == '"' + chart.name + '"':
                    self.send_response(304)
                    self.end_headers()
                    return
                body = chart.read_bytes()
                mime = "application/json"
            elif path == "/positions":
                data = read(ROOT / "positions.json")
                if not -1 <= time.time() - data.get("timestamp", 0) < 6:
                    return self.send_error(503)
                body = json.dumps(data).encode()
                mime = "application/json"
            elif path in (
                "/chart.js",
                "/maplibre-gl.js",
                "/maplibre-gl.css",
                "/map-style.json",
            ):
                body = (ROOT / path[1:]).read_bytes()
                mime = {
                    ".css": "text/css",
                    ".js": "application/javascript",
                    ".json": "application/json",
                }[Path(path).suffix]
            elif re.fullmatch(
                r"/api/basemap/(?:[0-9]{1,2}/[0-9]{1,6}/[0-9]{1,6}\.mvt|fonts/Noto%20Sans%20(?:Regular|Medium|Italic)/[0-9]+-[0-9]+\.pbf|sprites/light(?:@2x)?\.(?:png|json))",
                path,
            ):
                with urlopen("http://127.0.0.1:8001" + path, timeout=4) as r:
                    body = r.read()
                    mime = r.headers["Content-Type"]
            elif re.fullmatch(r"/live/ray-[a-f0-9]{10}", path):
                return self.video(path[6:])
            elif path == "/recording":
                body = json.dumps(report()).encode()
                mime = "application/json"
            elif path in PAGES:
                with urlopen(BACKEND + PAGES[path], timeout=3) as response:
                    body = response.read()
                    mime = response.headers["Content-Type"]
                if path == "/state":
                    state = json.loads(body)
                    for camera in state.get("cameras", {}).values():
                        camera.pop("raw", None)
                        camera.pop("level", None)
                    body = json.dumps(state).encode()
                if path == "/bev":
                    body = body.replace(
                        b"<body>",
                        '<body><a href="/" style="color:#54e0cd;display:block;text-align:center;padding:8px">← 항해 기록 · 해도</a>'.encode(),
                    )
            else:
                return self.send_error(404)
            self.send_response(200)
            if path == "/marine-chart":
                self.send_header("ETag", chr(34) + chart.name + chr(34))
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Cache-Control",
                "private, max-age=86400"
                if path.startswith("/api/basemap/")
                else "no-store",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        except HTTPError as e:
            self.send_error(e.code)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError:
            self.send_error(503)

    def do_POST(self):
        if getattr(self.server, "local_only", False):
            return self.send_error(405)
        host = self.headers.get("Host", "").lower()
        if self.path not in ("/observation/start", "/observation/stop"):
            return self.send_error(405)
        if (
            host not in ("occ-net.local", "occ-net.local:8787")
            or self.headers.get("Origin") != "https://" + host
            or self.headers.get("X-OCC-Observation") != "1"
            or self.headers.get("Content-Type") != "application/json"
            or "Transfer-Encoding" in self.headers
        ):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 180:
                return self.send_error(400)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                return self.send_error(400)
            obj = observations.mark(self.path.rsplit("/", 1)[-1], data.get("expected"))
        except ValueError:
            return self.send_error(409)
        except OSError:
            return self.send_error(503)
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class Secure(ThreadingHTTPServer):
    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(5)
        return self.context.wrap_socket(
            sock, server_side=True, do_handshake_on_connect=False
        ), addr


def serve():
    ip = address()
    if not ip:
        raise SystemExit("waiting for LAN")
    with (
        ThreadingHTTPServer(("127.0.0.1", 8790), Monitor) as local,
        Secure((ip, 8787), Monitor) as web,
    ):
        web.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        web.context.load_cert_chain(ROOT / "occ-net.pem", ROOT / "occ-net-key.pem")
        for server in (local, web):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        dns = subprocess.Popen(
            [
                "/usr/bin/dns-sd",
                "-P",
                "occ-net",
                "_https._tcp",
                "local",
                "8787",
                "occ-net.local",
                ip,
            ]
        )
        try:
            while dns.poll() is None and address() == ip:
                time.sleep(12)
        finally:
            dns.terminate()
            dns.wait(4)


if __name__ == "__main__":
    if sys.argv[1:] == ["--local-only"]:
        # 8790 may be forwarded by the ship proxy. Never reuse it here.
        with ThreadingHTTPServer(("127.0.0.1", 8793), Monitor) as local:
            local.local_only = True
            local.serve_forever()
    else:
        serve()
