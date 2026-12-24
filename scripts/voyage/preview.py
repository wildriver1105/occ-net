"""Share one preview decoder per live recording. No extra RTSP or USB sessions."""

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "runtime/packages")]


def latest(name):
    if not (ROOT / "record-network-video").is_file():
        return None
    try:
        cam = json.loads((ROOT / (name + ".json")).read_text())
        if cam.get("status") != "recording" or time.time() - cam["time"] > 10:
            return None
        folder = ROOT / "video" / name
        path = ROOT / cam["file"]
        if path.resolve().is_relative_to(folder.resolve()) and path.stat().st_size > 0:
            return path
    except (KeyError, ValueError, OSError):
        pass


class Tail:
    def __init__(self, name, path, watch):
        self.name = name
        self.path = path
        self.watch = watch
        self.fp = path.open("rb")
        self.catchup = max(0, path.stat().st_size - 1200000)

    def read(self, n):
        end = time.monotonic() + 7
        while self.watch() and time.monotonic() < end:
            data = self.fp.read(n)
            if data:
                return data
            if latest(self.name) != self.path:
                break
            time.sleep(0.06)
        return b""


def frames(name, watch):
    import av

    while watch():
        path = latest(name)
        if path is None:
            return
        src = Tail(name, path, watch)
        try:
            with av.open(
                src,
                mode="r",
                format="matroska",
                options={"analyzeduration": "100000", "probesize": "131072"},
            ) as feed:
                stream = feed.streams.video[0]
                stream.thread_type = "SLICE"
                stream.thread_count = 2
                enc = av.CodecContext.create("mjpeg", "w")
                enc.width = min(960, stream.width)
                enc.height = max(
                    2, round(stream.height * enc.width / stream.width / 2) * 2
                )
                enc.pix_fmt = "yuvj420p"
                last = 0
                # Recorder names each segment by receipt time in microseconds
                # and rebases packet DTS. A Matroska cluster arrives in bursts.
                start = int(path.stem) / 1_000_000
                for packet in feed.demux(stream):
                    if not watch():
                        return
                    # Start decoding at a keyframe before publishing a live frame.
                    if src.fp.tell() < src.catchup:
                        continue
                    if not last and not packet.is_keyframe:
                        continue
                    if not last:
                        last = -1
                    for frame in packet.decode():
                        if frame.time is not None:
                            delay = start + frame.time + 1.25 - time.time()
                            if delay < -0.4:
                                continue
                            if 0 < delay < 1.6:
                                time.sleep(delay)
                        now = time.monotonic()
                        if now - last < 0.075:
                            continue
                        last = now
                        frame = frame.reformat(
                            width=enc.width, height=enc.height, format=enc.pix_fmt
                        )
                        frame.pts = None
                        for p in enc.encode(frame):
                            yield bytes(p)
        finally:
            src.fp.close()
        if path == latest(name):
            return


class Channel:
    def __init__(self, name):
        self.name = name
        self.lock = threading.Condition()
        self.until = 0
        self.jpeg = None
        self.worker = None
        self.when = 0

    def run(self):
        try:
            for data in frames(self.name, lambda: time.monotonic() < self.until):
                with self.lock:
                    self.jpeg = data
                    self.when = time.monotonic()
                    self.lock.notify_all()
        except Exception as exc:  # noqa: BLE001 - isolate stream failure, log type only
            print("Preview", self.name, type(exc).__name__)
        finally:
            with self.lock:
                self.jpeg = None
                self.worker = None
                self.lock.notify_all()

    def subscribe(self):
        prior = None
        with self.lock:
            self.until = time.monotonic() + 16
            if self.worker is None:
                self.worker = threading.Thread(target=self.run, daemon=True)
                self.worker.start()
        while True:
            with self.lock:
                self.until = time.monotonic() + 16
                self.lock.wait_for(
                    lambda prior=prior: self.jpeg is not prior or self.worker is None,
                    timeout=12,
                )
                if (
                    self.jpeg is None
                    or self.jpeg is prior
                    or time.monotonic() - self.when > 3
                ):
                    return
                prior = self.jpeg
            yield prior


CHANNELS = {}
