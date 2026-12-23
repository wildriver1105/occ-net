"""Loopback-only dashboard. Connections to the SeaTalk gateway are read-only."""

from bisect import bisect_right
from contextlib import closing, ExitStack
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler
from ipaddress import ip_address
import json
import socket
from queue import SimpleQueue, Empty
from uuid import uuid4
from pathlib import Path
import threading
import time

import yaml

from . import demo, devices
from .profile import Profile
from .chart import Chart
from .colregs import observation, OBS_TTL
from .engine import Engine
from .signalk import Receiver as RadarReceiver
from .learning import Ledger
from .reef_trial import Trials
from .stream import live, replay
from ..farms.mapper import encode, publish
from ..farms.stream import connected
from ..route.navigation import read_route, ecef, Unavailable, coordinates, Local
from .destination import direct
from ..route.axiom import Navigation
from ..route.collector import status as collector_status
from ..route.resonance import polling
from ..route.osean import polling as osean_polling


def gateway(host, port):
    ip = ip_address(host)
    if (
        ip.version != 4
        or not ip.is_private
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_link_local
    ):
        raise ValueError("로컬 네트워크의 게이트웨이 IPv4 주소를 입력하세요.")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("포트 번호를 확인하세요.")
    return str(ip), port


def latest(timeline, t):
    """Expose the actual latest packets, including ages when pose fusion fails."""
    if hasattr(timeline, "lock"):
        with timeline.lock:
            rows = [*timeline.held.values(), *timeline.rows]
        now = timeline.anchor + time.monotonic()
        result = {}
        for row in reversed(rows):
            k = row["type"]
            if k == "mast":
                k = "mast/" + str(row.get("camera", ""))
            if k == "trim":
                k = "trim/" + str(row.get("name", ""))
            if k in result or (
                k in timeline.cfg.sources
                and str(row.get("src")) != str(timeline.cfg.sources[k])
            ):
                continue
            result[k] = dict(row, age_s=round(now - row["timestamp"], 3))
        return result
    result = {}

    for k, stamps in timeline.times.items():
        i = bisect_right(stamps, t) - 1
        if i >= 0:
            ts = stamps[i]
            result[k] = dict(
                timestamp=ts, age_s=round(t - ts, 3), value=timeline.samples[k][ts]
            )
    return result


class Dashboard:
    def __init__(
        self,
        profile,
        out,
        videos=None,
        log=None,
        start=None,
        route=None,
        landmarks=None,
        voyage_id=None,
    ):
        self.profile = profile
        self.rays = profile.lens_corners()
        self.out = out
        self.videos = videos or {}
        self.log = log
        self.start = start
        self.route = ecef(read_route(route)) if route else None
        self.landmarks = landmarks
        self.voyage_id = voyage_id
        self.trim_endpoint = None
        self.axiom = self.resonance = False
        self.axiom_src = None
        self.osean_config = self.osean_feed = self.underway = None
        self.lock = threading.RLock()
        self.preview_lock = threading.Lock()
        self.destination = None
        self.rail_model = None
        self.material_model = None
        self.radar = RadarReceiver()
        self.canoe = None
        self.canoe_alt = None
        self.propulsion = ("power",)
        self.observations = {}
        self.chart = None
        self.crossing = None
        self.trial = None
        self.clips = {}
        self.stop = threading.Event()
        self.worker = None
        self.mode = "stop"
        self.actions = SimpleQueue()
        self.session = None
        self.host = ""
        self.port = 11050
        self.set_state(dict(status="stopped"))

    def encode_state(self, data):
        if self.chart is not None and "chart" not in data:
            data = dict(data, chart=dict(source=self.chart.source, status="waiting"))
        return encode(dict(data, mode=self.mode))

    def set_state(self, data):
        self.last = (time.monotonic(), self.encode_state(data))

    def load_trial(self, folder):
        """Serve only known filenames in the explicitly enabled trial directory."""
        report = json.loads((folder / "report.json").read_text())
        self.trial = dict(
            frames=int(report["frames"]),
            candidates=int(report["statuses"].get("candidate", 0)),
            vessels=int(report["vessel_frames"]),
            foreground=report.get("foreground"),
            color=report.get("color"),
            detours=int(report.get("detours", 0)),
            ignored=int(report.get("ignored_buoy_hits", 0)),
        )
        choice = folder / "camera-choice.mp4"
        self.trial["choice"] = choice.is_file()
        self.clips.clear()
        destination = folder / "destination.mp4"
        self.trial["destination"] = destination.is_file()
        if self.trial["destination"]:
            self.clips["/trial/destination.mp4"] = destination
        if self.trial["choice"]:
            self.clips["/trial/camera-choice.mp4"] = choice
        for name in ("review.mp4", "source.mp4"):
            path = folder / name
            if not path.is_file():
                raise ValueError(f"Missing {name}")
            self.clips["/trial/" + name] = path

    def info(self):
        with self.lock:
            return dict(
                profile=asdict(self.profile),
                rays=self.rays,
                mode=self.mode,
                replay=bool(self.videos),
                trial=self.trial,
                realtime=self.canoe is not None,
                sequences=[r.sequence for r in (self.canoe, self.canoe_alt) if r],
                videoNames=list(self.videos),
                landmarks=bool(self.landmarks),
                host=self.host or ("seatalk.local" if self.axiom else ""),
                port=self.port,
            )

    def snapshot(self):
        updated, state = self.last
        if self.worker and self.worker.is_alive() and time.monotonic() - updated > 4:
            return self.encode_state(dict(status="stale"))
        return state

    def close(self):
        with self.lock:
            if self.worker:
                self.stop.set()
                self.worker.join(8)
                if self.worker.is_alive():
                    raise ValueError("기존 입력 종료 중입니다. 다시 시도하세요.")
                self.worker = None
            self.mode = "stop"
            if self.underway is not None:
                self.underway.clear_guidance()
            self.osean_feed = None
            self.crossing = None
            self.set_state(dict(status="stopped"))

    def control(self, req):
        with self.lock:
            mode = req["mode"]
            if mode not in ("stop", "demo", "live", "sensor", "replay"):
                raise ValueError("Unknown mode")
            if mode == "replay" and not self.videos:
                raise ValueError("녹화 파일을 지정하세요.")
            if mode in ("live", "sensor"):
                host = req["host"]
                if host == "seatalk.local":
                    try:
                        host = socket.gethostbyname(host)
                    except OSError as exc:
                        raise ValueError(
                            "seatalk.local 주소를 찾지 못했습니다. 게이트웨이 전원과 같은 Wi-Fi 연결을 확인하세요."
                        ) from exc
                host, port = gateway(host, req["port"])
            if mode == "live":
                if not self.preview_lock.acquire(timeout=2):
                    raise ValueError("카메라 미리보기를 종료한 뒤 다시 시도하세요.")
                self.preview_lock.release()
            candidate = self.profile
            if "profile" in req:
                candidate = Profile.parse(req["profile"])
                known = {
                    cam.intrinsics
                    for cam in self.profile.cameras.values()
                    if cam.intrinsics
                }
                if any(
                    c.intrinsics and c.intrinsics not in known
                    for c in candidate.cameras.values()
                ):
                    raise ValueError("Load lens calibration paths via --config")
                rays = candidate.lens_corners()
                for name in self.videos:
                    candidate.settings(name)
                if req.get("check_devices"):
                    resolved = devices.assignments(candidate)
                    if any(
                        candidate.cameras[n].device != d.index
                        for n, d in resolved.items()
                    ):
                        raise ValueError("장치 번호가 바뀌었습니다. 다시 검색하세요.")
            if mode == "live" and not any(
                c.device is not None for c in candidate.cameras.values()
            ):
                raise ValueError("카메라 설정에서 기기를 먼저 배정하세요.")
            self.close()
            if "profile" in req:
                path = self.out / "vessel.yaml"
                content = yaml.safe_dump(
                    asdict(candidate), allow_unicode=True, sort_keys=False
                ).encode()
                if path.exists():
                    publish(
                        self.out / ("prior-" + str(time.time_ns()) + ".yaml"),
                        path.read_bytes(),
                    )
                publish(path, content)
                self.profile = candidate
                self.rays = rays
            if mode == "stop":
                return
            if mode in ("live", "sensor"):
                self.host, self.port = host, port
            self.mode = mode
            self.destination = None
            self.propulsion = ("power",)
            self.observations = {}
            self.session = uuid4().hex
            self.actions = SimpleQueue()
            self.stop.clear()
            self.set_state(dict(status="connecting"))
            self.worker = threading.Thread(target=self.run, daemon=True)
            self.worker.start()

    def preview(self, req):
        with self.lock:
            if self.mode == "live" and self.worker and self.worker.is_alive():
                raise ValueError("실선 카메라 수신을 먼저 중지하세요.")
            if not self.preview_lock.acquire(timeout=2):
                raise ValueError(
                    "다른 미리보기가 실행 중입니다. 잠시 후 다시 시도하세요."
                )
        try:
            yield from devices.preview(req.get("index"), req.get("name"))
        finally:
            self.preview_lock.release()

    def set_propulsion(self, req):
        """Session-local display selection, independent from the CANOE trial."""
        with self.lock:
            if (
                self.mode == "stop"
                or not self.session
                or req.get("session") != self.session
            ):
                raise ValueError("현재 연결을 확인하세요.")
            modes = req.get("modes")
            if modes not in (["power"], ["sail"], ["power", "sail"]):
                raise ValueError("기주 또는 범주를 선택하세요.")
            self.propulsion = tuple(modes)

    def set_observation(self, req):
        """Crew observations are scoped to an active MMSI in this session."""
        with self.lock:
            state = json.loads(self.snapshot())
            key = req.get("mmsi")
            if (
                not self.session
                or req.get("session") != self.session
                or self.mode == "stop"
            ):
                raise ValueError("현재 연결을 확인하세요.")
            if not any(
                target["mmsi"] == key
                for target in state.get("traffic", {}).get("targets", ())
            ):
                raise ValueError("현재 수신 중인 상대선을 선택하세요.")
            t = state["timestamp"]
            current = {
                k: v
                for k, v in self.observations.items()
                if 0 <= t - v["time"] <= OBS_TTL and k != key
            }
            if req.get("clear") is not True:
                current[key] = observation(req, t)
            self.observations = current

    def set_chart(self, req):
        with self.lock:
            if "crossing" in req:
                if (
                    not self.chart
                    or not self.destination
                    or req.get("session") != self.session
                    or self.mode == "stop"
                ):
                    raise ValueError("현재 항차의 해도와 목적지를 확인하세요.")
                self.crossing = (
                    (self.destination, time.monotonic() + 120)
                    if req["crossing"] is True
                    else None
                )
                return
            if self.mode != "stop":
                raise ValueError("입력 연결을 중지한 뒤 해도를 변경하세요.")
            self.chart = None if req.get("clear") is True else Chart(req["data"])
            self.crossing = None

            self.set_state(dict(status="stopped"))

    def set_osean(self, req):
        with self.lock:
            if (
                self.underway is not None
                or not self.osean_feed
                or self.mode not in ("sensor", "live")
                or req.get("session") != self.session
                or "plan" not in req
            ):
                raise ValueError("현재 오씨안 연결을 확인하세요.")
            self.osean_feed.select(req["plan"])

    def set_destination(self, req):
        """Direct-to is session local and cannot skip a loaded coastal plan."""
        with self.lock:
            state = json.loads(self.snapshot())
            if (
                self.mode == "stop"
                or not self.session
                or req.get("session") != self.session
            ):
                raise ValueError("현재 연결을 확인하세요.")
            if self.mode in ("live", "sensor") and (
                self.resonance or self.axiom_src is not None or self.osean_config
            ):
                raise ValueError(
                    "외부 항로 사용 중입니다. 원본 장비에서 목적지를 변경하세요."
                )
            if req.get("clear") is True:
                self.crossing = None
                self.destination = None
                return
            if self.route is not None and self.mode != "demo":
                raise ValueError(
                    "GPX·CSV 계획 항로가 있는 동안에는 경유지를 건너뛸 수 없습니다."
                )
            if not state.get("center"):
                raise ValueError("유효한 선박 위치가 필요합니다.")
            goal = coordinates(req)
            report, _ = direct(Local(*state["center"]), 0, goal)
            if report["status"] == "out_of_range":
                raise ValueError("20 km 이내의 목적지를 지정하세요.")
            self.crossing = None
            self.destination = goal

    def reef_action(self, req):
        """Record a crew observation without reconnecting or commanding equipment."""
        with self.lock:
            state = json.loads(self.snapshot())
            sailing = state.get("sailing")
            if (
                self.mode not in ("live", "sensor")
                or not sailing
                or req.get("session") != self.session
                or req.get("revision") != sailing["revision"]
                or not self.actions.empty()
            ):
                raise ValueError("실선 입력과 현재 리핑 상태를 다시 확인하세요.")
            action = req.get("action")
            level = req.get("level")
            if self.profile.vessel.reef_sensors and action != "cancel":
                raise ValueError(
                    "자동 인식 중에는 수동으로 리핑 단계를 변경할 수 없습니다."
                )
            if action == "set":
                if level is not None and (
                    type(level) is not int or not 0 <= level <= 3
                ):
                    raise ValueError("리핑 단계 오류")
                if sailing["trial"]:
                    raise ValueError("먼저 진행 중인 비교를 취소하세요.")
            elif action == "start":
                if (
                    sailing["phase"] != "ready"
                    or sailing["stage"] is None
                    or sailing["stage"] >= len(self.profile.vessel.reef_kn)
                ):
                    raise ValueError("선박 기준과 리핑 전 안정 구간을 확인하세요.")
            elif action == "finish":
                if sailing["phase"] != "changing":
                    raise ValueError("진행 중인 리핑이 없습니다.")
            elif action != "cancel":
                raise ValueError("잘못된 리핑 기록 요청")
            self.actions.put((action, level, sailing["revision"]))

    def run(self):
        try:
            detector = scene = None
            if self.mode in ("live", "replay"):
                import torch
                from ..farms.detect import Detector

                torch.set_num_threads(3)
                detector = Detector()
                if self.rail_model:
                    from .foreground import Scene

                    scene = Scene(self.rail_model)
            engine = Engine(
                self.profile,
                detector,
                demo.COURSE if self.mode == "demo" else self.route,
                demo=self.mode == "demo",
                scene=scene,
                material_model=self.material_model,
            )
            if self.mode == "demo":
                base = time.monotonic()
                while not self.stop.is_set():
                    t = time.monotonic() - base
                    try:
                        frames, timeline = demo.simulated(self.profile, t)
                        self.update(engine, frames, timeline, t)
                    except Unavailable as exc:
                        self.set_state(dict(status=str(exc)))
                    self.stop.wait(0.16)
                return
            session = self.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            session.mkdir()
            (session / "vessel.yaml").write_text(
                yaml.safe_dump(asdict(self.profile), allow_unicode=True)
            )
            with ExitStack() as stack:
                fp = stack.enter_context((session / "bev.jsonl").open("xb"))
                ledger = stack.enter_context(
                    closing(
                        Ledger(
                            self.out / "zero.sqlite3",
                            self.profile.vessel.name,
                            live=self.mode in ("sensor", "live"),
                            voyage=self.voyage_id,
                        )
                    )
                )
                engine.trials = Trials(self.profile, ledger)
                if self.landmarks and self.mode in ("live", "replay"):
                    engine.landmarks = self.landmarks
                    engine.ledger = ledger
                if self.mode == "replay":
                    with closing(
                        replay(self.profile, self.videos, self.log, self.start)
                    ) as stream:
                        start = None
                        for frames, timeline, t in stream:
                            if start is None:
                                start = time.monotonic() - t
                            if self.stop.wait(
                                max(0, min(2, t + start - time.monotonic()))
                            ):
                                return
                            self.update(engine, frames, timeline, t, fp)
                    publish(session / "zero.json", encode(engine.finish()))
                    self.set_state(dict(status="finished"))
                    return
                cfg = next(iter(engine.settings.values()))
                with connected(
                    self.host,
                    self.port,
                    cfg,
                    session / "gateway.jsonl",
                    trim_endpoint=self.trim_endpoint,
                    navigation=Navigation(self.axiom_src) if self.axiom else None,
                ) as receiver:
                    if self.underway is not None:
                        self.osean_feed = self.underway
                    elif self.osean_config:
                        self.osean_feed = stack.enter_context(
                            osean_polling(self.osean_config)
                        )
                    if self.resonance:
                        receiver.resonance = stack.enter_context(polling())
                    with closing(
                        live(receiver, self.profile, self.mode == "live", self.stop)
                    ) as stream:
                        for frames, timeline, t in stream:
                            self.update(engine, frames, timeline, t, fp)
                publish(session / "zero.json", encode(engine.finish()))
        except Exception as exc:
            if self.underway is not None and self.mode in ("live", "sensor"):
                self.underway.clear_guidance()
            self.set_state(dict(status="error", message=str(exc) or type(exc).__name__))

    def update(self, engine, frames, timeline, t, fp=None):
        try:
            action = self.actions.get_nowait()
        except Empty:
            action = None
        feed = self.radar.feed if self.mode in ("live", "sensor") else None
        scan = feed.active() if feed else None
        destination, permission = self.destination, self.crossing
        external = {}
        if getattr(timeline, "navigation", None) is not None:
            with timeline.lock:
                external["axiom"], goal = timeline.navigation.snapshot(
                    time.monotonic() + timeline.anchor
                )
            if self.axiom_src is not None:
                destination, permission = goal, None
        if getattr(timeline, "resonance", None):
            external["resonance"] = timeline.resonance()
            destination, permission = external["resonance"].get("latlon"), None
        osean = None
        if self.osean_feed is not None and self.mode in ("live", "sensor"):
            destination, permission = None, None
            osean = self.osean_feed.snapshot(timeline.anchor + time.monotonic())
        state = engine.process(
            frames,
            timeline,
            t,
            action=action,
            destination=destination,
            osean=osean,
            chart=self.chart,
            crossing=permission is not None
            and permission[0] is destination
            and time.monotonic() < permission[1],
            propulsion=self.propulsion,
            observations=self.observations,
            radar=scan,
        )
        if self.underway is not None and osean is not None:
            self.underway.observe(state, sensor_only=self.mode == "sensor")
        state.update(external)
        if scan:
            state.update(
                radar_id=feed.id,
                radar_scan=scan.id,
                radar_mount=asdict(feed.mount),
                radar_key=feed.key,
            )
        if getattr(timeline, "trim_failure", None):
            state["trim_failure"] = timeline.trim_failure
        state["session"] = self.session
        if engine.trials.ledger:
            state["voyage"] = engine.trials.ledger.voyage
        if action:
            state["reef_action"] = action
        state["packets"] = latest(timeline, t)
        if self.mode == "live":
            for name, camera in self.profile.cameras.items():
                if camera.device is not None:
                    state["cameras"].setdefault(name, dict(status="waiting"))
        if fp:
            record = dict(
                state,
                cameras={
                    n: {k: v for k, v in camera.items() if k not in ("raw", "level")}
                    for n, camera in state["cameras"].items()
                },
            )
            if "osean" in record:
                record["osean"] = {
                    k: v
                    for k, v in state["osean"].items()
                    if k not in ("path", "plans")
                }
            if "chart" in record:
                # Keep decisions and nearby zones, not a copy of every chart
                # polygon for every camera timestamp.
                record["chart"] = {
                    k: v for k, v in state["chart"].items() if k != "layers"
                }
            fp.write(encode(record) + b"\n")
            fp.flush()
        self.set_state(state)


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, body, mime="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def valid(self):
            return self.headers.get("Host") in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            )

        def stream_frames(self, source):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.connection.settimeout(3)
            try:
                with closing(source) as frames:
                    try:
                        for frame in frames:
                            self.wfile.write(encode(frame) + b"\n")
                    except ValueError as exc:
                        self.wfile.write(encode(dict(error=str(exc))) + b"\n")
            except OSError:
                pass  # Browser closed the dialog or disconnected.

        def do_GET(self):
            if not self.valid():
                return self.send_error(403)
            if self.path in app.clips:
                return self.clip(app.clips[self.path])
            if self.path == "/collector":
                return self.respond(encode(collector_status()))
            if self.path == "/state":
                return self.respond(app.radar.decorate(app.snapshot()))
            if self.path == "/info":
                return self.respond(encode(app.info()))
            files = {
                "/": ("index.html", "text/html"),
                "/realtime.js": ("realtime.js", "text/javascript"),
                "/ui.js": ("ui.js", "text/javascript"),
                "/ui.css": ("ui.css", "text/css"),
            }
            if self.path not in files:
                return self.send_error(404)
            name, mime = files[self.path]
            self.respond(Path(__file__).with_name(name).read_bytes(), mime)

        def clip(self, path):
            size = path.stat().st_size
            start, end = 0, size - 1
            partial = self.headers.get("Range")
            if partial:
                try:
                    unit, bounds = partial.split("=")
                    left, right = bounds.split("-")
                    start = int(left) if left else max(0, size - int(right))
                    if left and right:
                        end = min(end, int(right))
                    if unit != "bytes" or not 0 <= start <= end:
                        raise ValueError
                except ValueError:
                    return self.send_error(416)
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Content-Length", str(end - start + 1))
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                try:
                    while f.tell() <= end:
                        chunk = f.read(min(65536, end + 1 - f.tell()))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_POST(self):
            if (
                not self.valid()
                or self.path
                not in (
                    "/control",
                    "/reef",
                    "/devices",
                    "/preview",
                    "/destination",
                    "/propulsion",
                    "/observation",
                    "/osean",
                    "/chart",
                    "/radar",
                    "/realtime",
                )
                or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < (16 * 1024**2 if self.path == "/chart" else 65536):
                    raise ValueError("Invalid settings size")
                req = json.loads(self.rfile.read(length))
                if not isinstance(req, dict):
                    raise ValueError("Expected settings")
                encode(req)
                if self.path == "/radar":
                    return self.respond(encode(app.radar.control(req, gateway)))
                if self.path == "/devices":
                    return self.respond(encode([asdict(d) for d in devices.scan()]))
                if self.path == "/preview":
                    return self.stream_frames(app.preview(req))
                if self.path == "/realtime":
                    replay = (
                        app.canoe_alt if req.get("alternate") is True else app.canoe
                    )
                    if not replay:
                        raise ValueError("CANOE 입력을 지정하세요.")
                    return self.stream_frames(
                        replay.stream(
                            lambda: app.mode in ("stop", "demo"),
                            req.get("wind_from_deg", 270),
                        )
                    )
                if self.path == "/chart":
                    app.set_chart(req)
                    return self.respond(encode(dict(ok=True)))
                if self.path == "/osean":
                    app.set_osean(req)
                    return self.respond(encode(dict(ok=True)))
                if self.path == "/observation":
                    app.set_observation(req)
                    return self.respond(encode(dict(ok=True)))
                if self.path == "/propulsion":
                    app.set_propulsion(req)
                    return self.respond(encode(dict(ok=True)))
                if self.path == "/destination":
                    app.set_destination(req)
                    return self.respond(encode(dict(ok=True)))
                if self.path == "/reef":
                    app.reef_action(req)
                    return self.respond(encode(dict(queued=True)))
                app.control(req)
                self.respond(encode(app.info()))
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                self.respond(encode(dict(error=str(exc))), status=400)

    return Handler
