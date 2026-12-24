"""Read-only LAN monitor. No command, credential, recording or camera endpoints."""

import json
import shutil
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen
from urllib.parse import urlsplit
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dashboard import ROOT, BACKEND, address  # noqa: E402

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
    return dict(
        bridge=read(ROOT / "bridge.json"),
        radar=read(ROOT / "radar.json"),
        now=now,
        free=round(shutil.disk_usage(ROOT).free / 1024**3, 1),
        cams=cams,
        discovery=read(ROOT / "discovery.json"),
        enabled=(ROOT / "record-network-video").exists(),
        archive=archive,
        counts=collector.get("counts", {}),
        status=collector.get("status"),
        current=now - collector.get("updated", 0) < 10
        and now - (archive.get("last_data") or 0) < 5,
    )


class Monitor(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.headers.get("Host", "").lower().split(":")[0] not in (
            "occ-net.local",
            "127.0.0.1",
            "localhost",
        ):
            return self.send_error(403)
        path = urlsplit(self.path).path
        try:
            if path == "/":
                body = (ROOT / "monitor.html").read_bytes()
                mime = "text/html; charset=utf-8"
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
                        '<body><a href="/" style="color:#54e0cd;display:block;text-align:center;padding:8px">← 기록 상태 · 원격 읽기 전용</a>'.encode(),
                    )
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            self.send_error(503)

    def do_POST(self):
        self.send_error(405)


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
    serve()
