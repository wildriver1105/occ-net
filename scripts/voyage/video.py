"""Local-only, video-only rolling capture. No credentials in command lines or logs."""

import hashlib
import ipaddress
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import urlopen
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "lib")]
import onvif

CONFIG = Path("/Users/Shared/boat_maintenance/data/camera.json")
DATA = ROOT / "video"
STOP = threading.Event()
MIN_FREE = 20 * 1024**3
SEGMENT = 60


def active():
    return not STOP.is_set() and (ROOT / "record-network-video").is_file()


def note(name, state, **values):
    data = dict(time=time.time(), camera=name, status=state, **values)
    tmp = ROOT / (name + ".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(ROOT / (name + ".json"))
    if state not in ("recording", "checked"):
        with (ROOT / "video-events.jsonl").open("a") as f:
            f.write(json.dumps(data) + "\n")


def room():
    if shutil.disk_usage(ROOT).free < MIN_FREE:
        raise OSError("low_space")


def rtsp_source(cam):
    if "url" in cam:
        return cam["url"]
    u, p = (quote(cam.get(k) or "", safe="") for k in ("user", "password"))
    return f"rtsp://{u}:{p}@{cam['host']}:{cam.get('port', 554)}{cam['streams']['main']['path']}"


def rtsp(name, cam, folder):
    import av

    av.logging.set_level(av.logging.PANIC)
    with av.open(
        rtsp_source(cam), options={"rtsp_transport": "tcp"}, timeout=(10, 10)
    ) as feed:
        stream = feed.streams.video[0]
        out = times = None
        start = last = frames = 0
        try:
            for packet in feed.demux(stream):
                if not active():
                    break
                if not packet.size:
                    continue
                now = time.time()
                if packet.is_keyframe and (not out or now - start >= SEGMENT):
                    room()
                    folder.mkdir(parents=True, exist_ok=True)
                    if out:
                        out.close()
                        times.close()
                    start = now
                    path = folder / f"{int(start * 1000000)}.mkv"
                    out = av.open(
                        str(path),
                        "w",
                        options={"cluster_time_limit": "1000", "flush_packets": "1"},
                    )
                    target = out.add_stream_from_template(stream)
                    times = path.with_suffix(".csv").open("x", buffering=1)
                    times.write(
                        "packet,received_utc_s,pts,dts,time_base,keyframe,corrupt\n"
                    )
                    base = packet.dts if packet.dts is not None else packet.pts
                    frames = 0
                if not out:
                    continue
                pts, dts = packet.pts, packet.dts
                if base is not None:
                    if pts is not None:
                        packet.pts -= base
                    if dts is not None:
                        packet.dts -= base
                unit = packet.time_base
                packet.stream = target
                out.mux(packet)
                times.write(
                    f"{frames},{now:.6f},{pts},{dts},{unit},{int(packet.is_keyframe)},{int(packet.is_corrupt)}\n"
                )
                frames += 1
                if now - last >= 2:
                    room()
                    note(
                        name,
                        "recording",
                        file=str(path.relative_to(ROOT)),
                        frames=frames,
                        codec=stream.codec_context.name,
                        width=stream.width,
                        height=stream.height,
                    )
                    last = now
        finally:
            if out:
                out.close()
            if times:
                times.close()


def capture(name, cam):
    delay = 2
    while active():
        started = time.time()
        try:
            room()
            folder = DATA / name / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            note(name, "connecting")

            rtsp(name, cam, folder)
            note(name, "disconnected")
        except Exception as exc:  # noqa: BLE001 - isolate stream failure, log type only
            note(
                name,
                "error",
                reason="low_space"
                if shutil.disk_usage(ROOT).free < MIN_FREE
                else type(exc).__name__,
            )
        if time.time() - started > 30:
            delay = 2
        STOP.wait(delay)
        delay = min(delay * 2, 20)
    note(name, "stopped")


def main():
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    workers = {}
    settings = {}
    direct = {}
    last_probe = 0
    while not STOP.is_set():
        if active():
            cams = {}
            if CONFIG.exists():
                for cam in json.loads(CONFIG.read_text())["cameras"]:
                    if cam.get("kind") == "usb":
                        continue
                    name = "salon"
                    cams[name] = cam
            for name, cam in cams.items():
                settings.setdefault(name, {}).update(cam)
                if name not in workers or not workers[name].is_alive():
                    workers[name] = threading.Thread(
                        target=capture, args=(name, settings[name])
                    )
                    workers[name].start()
            try:
                try:
                    with urlopen(
                        "http://127.0.0.1:8001/api/camera/list", timeout=6
                    ) as r:
                        found = json.load(r)
                except (ValueError, OSError):
                    found = []
                try:
                    extra = onvif.discover()
                except (OSError, ValueError, subprocess.SubprocessError):
                    extra = {}
                seen = {
                    c["src"]
                    for c in found
                    if c.get("online") and ipaddress.ip_address(c["src"]) in onvif.RAY
                }
                # Last successful camera in the local nav engine log. Only use
                # its advertised RTSP URL after validating the ONVIF profile.
                if not seen and not extra and time.monotonic() - last_probe > 25:
                    last_probe = time.monotonic()
                    extra["198.18.5.62"] = "198.18.5.62"
                errors = 0
                for ip, uid in extra.items():
                    if ip in seen:
                        continue
                    try:
                        if (ip, uid) not in direct or time.monotonic() - direct[
                            ip, uid
                        ]["checked"] > 120:
                            onvif.interface()
                            direct[ip, uid] = dict(
                                onvif.camera(ip, uid), checked=time.monotonic()
                            )
                        found.append(direct[ip, uid])
                    except (
                        ValueError,
                        OSError,
                        KeyError,
                        AttributeError,
                        ET.ParseError,
                        subprocess.SubprocessError,
                    ):
                        errors += 1
                ready = set()
                for c in found:
                    addr = ipaddress.ip_address(c["src"])
                    url = (c.get("info") or {}).get("rtsp", "")
                    if (
                        not c.get("online")
                        or urlsplit(url).scheme != "rtsp"
                        or urlsplit(url).hostname != str(addr)
                    ):
                        continue
                    if addr not in onvif.RAY:
                        continue
                    if any(str(addr) == v.get("host") for v in cams.values()):
                        continue
                    name = (
                        "ray-"
                        + hashlib.sha256(str(c["stableId"]).encode()).hexdigest()[:10]
                    )
                    if addr in ready:
                        continue
                    ready.add(addr)
                    settings.setdefault(name, {})["url"] = url
                    if name not in workers or not workers[name].is_alive():
                        workers[name] = threading.Thread(
                            target=capture, args=(name, settings[name])
                        )
                        workers[name].start()
                note("discovery", "checked", found=len(ready), errors=errors)
            except Exception as exc:  # noqa: BLE001 - isolate stream failure, log type only
                note("discovery", "waiting", reason=type(exc).__name__)
        STOP.wait(10)


if __name__ == "__main__":
    main()
