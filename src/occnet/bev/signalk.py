"""Read-only Signal K radar discovery and bounded binary stream lifecycle."""

from contextlib import closing
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import os
import threading
import time
from urllib.parse import quote, urlsplit
from uuid import uuid4

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from .radar import Format, FRESH, Mount, Scan

BASE = "/signalk/v2/api/vessels/self/radars"


class Endpoint:
    def __init__(self, host, port, tls=False):
        self.host = host
        self.port = port
        self.tls = tls

    def headers(self):
        # The optional token is bound to one configured origin, never a browser field.
        origin = f"{'https' if self.tls else 'http'}://{self.host}:{self.port}"
        token = os.environ.get("OCCNET_RADAR_TOKEN")
        if token and origin == os.environ.get("OCCNET_RADAR_ORIGIN"):
            return {"Authorization": "Bearer " + token}
        return {}

    def get(self, path, optional=False):
        cls = HTTPSConnection if self.tls else HTTPConnection
        with closing(cls(self.host, self.port, timeout=3)) as http:
            http.request("GET", path, headers=self.headers())
            res = http.getresponse()
            if optional and res.status in (404, 501):
                return {}
            if res.status != 200:
                raise ValueError(f"Signal K 응답 오류 (HTTP {res.status})")
            body = res.read(1_048_577)
            if len(body) > 1_048_576:
                raise ValueError("Signal K 응답 크기 초과")
            return json.loads(body)

    def devices(self):
        result = self.get(BASE)
        if isinstance(result, list):
            result = {
                str(item["id"]): item
                for item in result
                if isinstance(item, dict) and "id" in item
            }
        if not isinstance(result, dict):
            raise ValueError("레이더 목록 형식 오류")
        return {
            k: v
            for k, v in result.items()
            if isinstance(v, dict) and 0 < len(k) <= 128 and k not in (".", "..")
        }

    def resolve(self, key):
        item = self.devices().get(key)
        if item is None:
            raise ValueError("선택한 레이더를 찾을 수 없습니다.")
        path = BASE + "/" + quote(key, safe="")
        caps = self.get(path + "/capabilities", optional=True)
        if not isinstance(caps, dict):
            raise ValueError("레이더 사양 형식 오류")
        fmt = Format(item, caps)
        stream = item.get("spokeDataUrl") or item.get("streamUrl")
        if stream and urlsplit(stream).path.rstrip("/") == "/signalk/v1/stream":
            stream = None  # JSON controls, not the binary feed.
        suffix = "stream" if "id" in item and "maxSpokeLen" in item else "spokes"
        default = "wss" if self.tls else "ws"
        u = urlsplit(stream or path + "/" + suffix)
        if (
            u.hostname
            and u.hostname != self.host
            or u.username is not None
            or u.fragment
            or (u.scheme and u.scheme != default)
            or not u.path.startswith("/")
            or u.path.startswith("//")
        ):
            raise ValueError("레이더 스트림의 호스트와 보안 설정을 확인하세요.")
        port = u.port or self.port
        url = f"{default}://{self.host}:{port}" + u.path
        if u.query:
            url += "?" + u.query
        return fmt, url, self.headers() if port == self.port else {}


class Feed:
    def __init__(self, endpoint, key, mount):
        self.endpoint = endpoint
        self.key = key
        self.mount = mount
        self.id = uuid4().hex
        self.stop = threading.Event()
        self.scan = None
        self.message = "Signal K 연결 중"
        self.worker = threading.Thread(target=self.run, daemon=True)

    def close(self):
        self.stop.set()
        self.scan = None

    def run(self):
        while not self.stop.is_set():
            try:
                fmt, url, headers = self.endpoint.resolve(self.key)
                if self.stop.is_set():
                    return
                with connect(
                    url,
                    additional_headers=headers,
                    proxy=None,
                    open_timeout=3,
                    close_timeout=0.5,
                    max_queue=8,
                    max_size=2**20,
                ) as ws:
                    scan = Scan(fmt, self.mount)
                    self.scan = scan
                    self.message = "방사선 데이터 대기"
                    while not self.stop.is_set():
                        try:
                            data = ws.recv(timeout=0.4)
                        except TimeoutError:
                            continue
                        scan.add(data, time.time())
            except (
                OSError,
                HTTPException,
                WebSocketException,
                ValueError,
                TypeError,
                AttributeError,
                OverflowError,
                KeyError,
            ):
                self.message = "레이더 연결 또는 형식 오류 · 재시도 중"
            finally:
                self.scan = None
            self.stop.wait(3)

    def status(self):
        scan = self.scan
        data = dict(id=self.id, key=self.key, status="connecting", message=self.message)
        if scan is not None:
            data.update(scan.status(time.time()))
            if data["age_s"] is None:
                data.update(
                    status="waiting",
                    message="시각·데이터 확인"
                    if data["rejected"]
                    else "반사 데이터 대기",
                )
            elif data["age_s"] > FRESH:
                data.update(status="stale", message="신호 지연 · 점유 해제")
            else:
                data.update(status="ok", message="수신 중")
        return data

    def active(self):
        scan = self.scan
        return (
            scan
            if scan is not None
            and scan.last is not None
            and time.time() - scan.last <= FRESH
            else None
        )


class Receiver:
    def __init__(self):
        self.feed = None
        self.lock = threading.Lock()

    def close(self):
        with self.lock:
            if self.feed:
                self.feed.close()
            self.feed = None

    def control(self, req, validate):
        action = req["action"]
        if action == "disconnect":
            self.close()
            return {}
        endpoint = Endpoint(*validate(req["host"], req["port"]), req.get("tls") is True)
        if action == "discover":
            try:
                devices = endpoint.devices()
            except (OSError, HTTPException, ValueError) as exc:
                raise ValueError(
                    "Signal K 레이더 목록을 가져올 수 없습니다. 주소와 권한을 확인하세요."
                ) from exc
            return dict(
                devices=[
                    dict(id=k, name=str(v.get("name") or v.get("model") or k)[:100])
                    for k, v in devices.items()
                ]
            )
        if (
            action != "connect"
            or not isinstance(req["key"], str)
            or not 0 < len(req["key"]) <= 128
        ):
            raise ValueError("레이더를 선택하세요.")
        feed = Feed(endpoint, req["key"], Mount(**req["mount"]))
        with self.lock:
            if self.feed:
                self.feed.close()
            self.feed = feed
            feed.worker.start()
        return feed.status()

    def decorate(self, state):
        feed = self.feed
        if not feed:
            return state
        out = json.loads(state)
        status = feed.status()
        scan = feed.active()
        if (
            scan
            and out.get("radar_id") == feed.id
            and "radar_layer" in out
            and out.get("radar_scan") == scan.id
            and time.time() - out["timestamp"] < 4
        ):
            status["layer"] = out.get("radar_layer")
        elif scan and out.get("mode") not in ("demo", "replay") and not out.get("pose"):
            status["layer"] = scan.sample(time.time()).report()
        out.pop("radar_layer", None)
        out["radar"] = status
        return json.dumps(out, allow_nan=False, separators=(",", ":")).encode()
