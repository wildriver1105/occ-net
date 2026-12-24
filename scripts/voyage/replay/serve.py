"""Loopback-only playback. No live navigation, sensor, or equipment commands."""

import json
import mimetypes
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PORT = 8791
TILES = r"/api/basemap/(?:[0-9]{1,2}/[0-9]{1,6}/[0-9]{1,6}\.mvt|fonts/Noto%20Sans%20(?:Regular|Medium|Italic)/[0-9]+-[0-9]+\.pbf|sprites/light(?:@2x)?\.(?:png|json))"


def replay_policy(online_map=False):
    tiles = (
        " https://tile.openstreetmap.org https://tiles.openseamap.org/seamark/"
        if online_map
        else ""
    )
    return (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; "
        f"connect-src 'self'{tiles}; img-src 'self' data: blob:{tiles}; "
        "frame-ancestors 'none'; base-uri 'none'"
    )


def byte_range(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match:
        raise ValueError()
    a, b = match.groups()
    if not a and not b:
        raise ValueError()
    start = int(a) if a else max(0, size - int(b))
    end = min(int(b), size - 1) if a and b else size - 1
    if start < 0 or end < start:
        raise ValueError()
    return start, end


def files(folder):
    m = json.loads((folder / "session.json").read_text())
    paths = {
        "/": HERE / "index.html",
        "/app.js": HERE / "app.js",
        "/fusion.js": HERE / "fusion.js",
        "/avoidance.js": HERE / "avoidance.js",
        "/overlay.js": HERE / "overlay.js",
        "/style.css": HERE / "style.css",
    }
    for name in ("map-style.json", "maplibre-gl.css", "maplibre-gl.js"):
        paths["/" + name] = folder.parent / name
    for name in (
        "session.json",
        "gpx-comparison.csv",
        "instruments.json.gz",
        "gps.json.gz",
        "ais.json.gz",
        "echoes.json.gz",
        "coast.json",
        "water.bin.gz",
    ):
        paths["/" + name.removesuffix(".gz")] = folder / name
    for i, c in enumerate(m["clips"]):
        paths[f"/vision-{i}.json"] = folder / f"vision-{i}.json"
        paths[f"/clip/{i}.mp4"] = folder / (Path(c["name"]).stem + ".mp4")
    for i in range(len(m["chartTimes"])):
        paths[f"/chart/{i}.json"] = folder / f"chart-{i}.json.gz"
    for k in m["radar"]:
        paths[f"/radar/{k}.bin"] = folder / f"radar-{k}.bin.gz"
    for file in (folder / "tiles").glob("*/*/*.mvt"):
        paths["/api/basemap/" + file.relative_to(folder / "tiles").as_posix()] = file
    return paths


inference_lock = threading.Lock()
detector = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self):
        global detector
        if getattr(self.server, "offline", False):
            return self.send_error(403)
        host = self.headers.get("Host")
        self.close_connection = True
        if (
            self.path != "/detect"
            or host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
            or self.headers.get("Origin") != f"http://{host}"
        ):
            return self.send_error(403)
        size = 960 * 540 * 4
        if (
            self.headers.get("Content-Type") != "application/octet-stream"
            or self.headers.get("Content-Length") != str(size)
            or "Transfer-Encoding" in self.headers
        ):
            return self.send_error(400)
        self.connection.settimeout(5)
        frame = self.rfile.read(size)
        if len(frame) != size:
            return self.send_error(400)
        if not inference_lock.acquire(timeout=0.35):
            return self.send_error(429)
        try:
            if detector is None:
                from vision import Detector

                detector = Detector(HERE.parent / "replay-vision" / "resonance11s.pt")
            data = json.dumps(detector.rgba(frame), allow_nan=False).encode()
        except (ValueError, ImportError, RuntimeError, OSError):
            traceback.print_exc()
            return self.send_error(503)
        finally:
            inference_lock.release()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        path = urlsplit(self.path).path
        try:
            if (
                not getattr(self.server, "offline", False)
                and re.fullmatch(TILES, path)
                and path not in self.server.assets
            ):
                with urlopen("http://127.0.0.1:8001" + path, timeout=5) as res:
                    data = res.read()
                    self.send_response(200)
                    self.send_header("Content-Type", res.headers["Content-Type"])
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "private,max-age=86400")
                    self.end_headers()
                    if self.command == "GET":
                        self.wfile.write(data)
                return
            file = self.server.assets.get(path)
            if not file or not file.is_file():
                return self.send_error(404)
            size = file.stat().st_size
            video = path.endswith(".mp4")
            header = self.headers.get("Range") if video else None
            try:
                start, end = byte_range(header, size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if header else 200)
            if video:
                self.send_header("Accept-Ranges", "bytes")
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if file.suffix == ".gz":
                self.send_header("Content-Encoding", "gzip")
            self.send_header(
                "Content-Type",
                mimetypes.guess_type(file.name.removesuffix(".gz"))[0]
                or "application/octet-stream",
            )
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header(
                "Cache-Control",
                "no-store",
            )
            self.send_header(
                "Content-Security-Policy",
                replay_policy(getattr(self.server, "online_map", False)),
            )
            if path == "/session.json" and getattr(self.server, "online_map", False):
                self.send_header("X-Replay-Map", "OpenSeaMap")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command == "HEAD":
                return
            with file.open("rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    b = f.read(min(remaining, 512 * 1024))
                    if not b:
                        break
                    self.wfile.write(b)
                    remaining -= len(b)
        except (ConnectionResetError, BrokenPipeError):
            pass
        except OSError:
            self.send_error(503)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        server.assets = files(Path(sys.argv[1]))
        server.serve_forever()
