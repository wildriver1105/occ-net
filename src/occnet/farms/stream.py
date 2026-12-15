"""Recorded and live frame / navigation pairing. Never transmit to the pilot."""

import json
import math
import socket
import threading
import time
from collections import deque
from contextlib import contextmanager

import cv2

from ..capture import CameraRig
from ..devices import Device
from ..route.navigation import Timeline, Unavailable, timestamp
from ..route.replay import frame_clock


class Receiver:
    """Keep enough samples for interpolation even while the detector is busy."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.rows = deque(maxlen=8192)
        self.held = {}
        self.failure = None
        self.anchor = time.time() - time.monotonic()

    def receive(self, sock, log):
        try:
            with sock.makefile("rb") as stream:
                for line in stream:
                    t = time.monotonic() + self.anchor
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict) or row.get("type") not in (
                        "position",
                        "gnss",
                        "heading",
                        "attitude",
                        "heave",
                        "mast",
                        "variation",
                        "rot",
                        "cogsog",
                        "wind",
                        "stw",
                        "rudder",
                        "rudder_load",
                        "wave",
                        "engine",
                        "depth",
                    ):
                        continue
                    row["timestamp"] = t
                    log.write(json.dumps(row) + "\n")
                    self.append(row)
            self.failure = "gateway_disconnected"
        except OSError as exc:
            self.failure = str(exc)

    def append(self, row):
        # A fresh variation may postdate the exposure being processed. Retain
        # the preceding sample, and never forget that a GNSS fix is required.
        with self.lock:
            cutoff = row["timestamp"] - max(16, self.cfg.fix_ttl_s + 3)
            while self.rows and (
                self.rows[0]["timestamp"] < cutoff or len(self.rows) == self.rows.maxlen
            ):
                old = self.rows.popleft()
                if old["type"] in ("variation", "gnss"):
                    self.held[(old["type"], old.get("src"))] = old
            self.rows.append(row)

    def timeline(self):
        """Freeze one batch so all camera timestamps see identical input samples."""
        if self.failure:
            raise Unavailable("gateway_disconnected")
        with self.lock:
            rows = [*self.held.values(), *self.rows]
        try:
            timeline = Timeline(None, self.cfg, rows=rows)
        except ValueError as exc:
            if str(exc).startswith("Missing "):
                raise Unavailable("waiting_for_sensors") from exc
            raise
        return timeline

    def pose(self, t):
        return self.timeline().pose(t)


@contextmanager
def connected(host, port, cfg, output):
    receiver = Receiver(cfg)
    with (
        socket.create_connection((host, port), timeout=5) as sock,
        output.open("x", buffering=1) as log,
    ):
        sock.settimeout(5)
        reader = threading.Thread(
            target=receiver.receive, args=(sock, log), daemon=True
        )
        reader.start()
        try:
            yield receiver
        finally:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            reader.join(6)


def live_frames(receiver, index, name, rate, lag, offset):
    # Capture is on a separate latest-frame thread. Delay sensor lookup until the
    # next attitude packet arrives, retaining a bounded queue of distinct frames.
    pending = deque(maxlen=math.ceil(rate * lag) + 3)
    last = -1
    last_new = time.monotonic()
    next_sample = 0
    with CameraRig({name: Device(index, name, "other")}) as rig:
        while True:
            if receiver.failure:
                raise ConnectionError(receiver.failure)
            bundle = rig.read()
            if not bundle or time.monotonic() - last_new > 3:
                raise RuntimeError("Camera stopped delivering frames")
            frame = bundle[name]
            if frame.index == last:
                time.sleep(0.005)
                continue
            last = frame.index
            last_new = time.monotonic()
            if frame.timestamp >= next_sample:
                pending.append(frame)
                next_sample = frame.timestamp + 1 / rate
            # Drop delayed backlog. Do not replay old frames as current observations.
            ready = None
            while pending and pending[0].timestamp + lag <= last_new:
                ready = pending.popleft()
            if ready is not None and last_new - ready.timestamp <= lag + 1:
                yield (
                    ready.image,
                    ready.index,
                    ready.timestamp + receiver.anchor + offset,
                    receiver,
                )


def recorded_frames(video, log, cfg, start, offset, frame_times, rate):
    timeline = Timeline(log, cfg)
    if start is not None and frame_times:
        raise ValueError("Use --start or --frame-times")
    if start is None and not frame_times and timeline.times["position"][0] > 1e9:
        raise ValueError("Absolute sensor log requires --start or --frame-times")
    from ..route.navigation import read_csv

    times = read_csv(frame_times) if frame_times else None
    cap = cv2.VideoCapture(str(video))
    try:
        i = 0
        last = None
        due = -float("inf")
        base = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            raw = frame_clock(cap, i, times)
            if not i and times is None:
                base = timestamp(start or 0) - raw
            t = base + raw + offset
            if last is not None and t <= last:
                raise ValueError("Non-increasing time. Supply --frame-times")
            last = t
            if t >= due - 1e-6:
                yield image, i, t, timeline
                due = t + 1 / rate
            i += 1
        if not i or (times is not None and next(times, None) is not None):
            raise ValueError("Missing video or mismatched frame table")
    finally:
        cap.release()
        if times is not None:
            times.close()
