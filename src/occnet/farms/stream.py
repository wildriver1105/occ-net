"""Recorded and live frame / navigation pairing. Never transmit to the pilot."""

import json
import math
import socket
import threading
import time
from collections import deque
from contextlib import contextmanager, ExitStack

import cv2

from ..capture import CameraRig
from ..devices import Device
from ..route.ais import TTL
from ..route.gateway import messages, navigation_row
from ..route.navigation import Timeline, Unavailable, timestamp
from ..route.replay import frame_clock


class Receiver:
    """Keep enough samples for interpolation even while the detector is busy."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.navigation = None
        self.lock = threading.RLock()
        self.rows = deque(maxlen=8192)
        self.ais_rows = deque(maxlen=4096)
        self.held = {}
        self.failure = None
        self.trim_failure = None
        self.separate_trim = False
        self.anchor = time.time() - time.monotonic()

    def receive(self, sock, log, trim_only=False):
        try:
            with sock.makefile("rb") as stream:
                monitor = not trim_only and self.navigation is not None
                for row in messages(stream, sock if monitor else None):
                    nav = navigation_row(row) if monitor else None
                    if nav is not None:
                        row = nav
                        with self.lock:
                            row["timestamp"] = time.monotonic() + self.anchor
                            log.write(json.dumps(row) + "\n")
                            self.navigation.ingest(row)
                        continue
                    if row.get("type") not in (
                        "position",
                        "ais_raw",
                        "gnss",
                        "heading",
                        "attitude",
                        "heave",
                        "mast",
                        "variation",
                        "rot",
                        "cogsog",
                        "current",
                        "wind",
                        "stw",
                        "rudder",
                        "rudder_load",
                        "trim",
                        "wave",
                        "engine",
                        "depth",
                    ):
                        continue
                    if self.separate_trim and (row["type"] == "trim") != trim_only:
                        continue
                    if row["type"] == "trim":
                        try:
                            json.dumps(row, allow_nan=False)
                        except ValueError:
                            row = dict(
                                type="trim", name=str(row.get("name", "")), valid=False
                            )
                    # Serialize both readers against the same monotonic clock and log.
                    with self.lock:
                        row["timestamp"] = time.monotonic() + self.anchor
                        log.write(json.dumps(row) + "\n")
                        self.append(row)
            failure = "trim_disconnected" if trim_only else "gateway_disconnected"
        except OSError as exc:
            failure = str(exc)
        if trim_only:
            self.trim_failure = failure
        else:
            self.failure = failure

    def append(self, row):
        # A fresh variation may postdate the exposure being processed. Retain
        # the preceding sample, and never forget that a GNSS fix is required.
        with self.lock:
            while (
                self.ais_rows
                and self.ais_rows[0]["timestamp"] < row["timestamp"] - TTL - 5
            ):
                self.ais_rows.popleft()
            if row["type"] == "ais_raw":
                if row.get("pgn") in (129038, 129039):
                    self.ais_rows.append(row)
                return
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
            rows = [*self.held.values(), *self.rows, *self.ais_rows]
        try:
            timeline = Timeline(None, self.cfg, rows=rows)
        except ValueError as exc:
            if self.navigation and str(exc).startswith("Select one "):
                # Keep recording during source discovery, without mixing sensor fixes.
                raise Unavailable(str(exc)) from exc
            if str(exc).startswith("Missing "):
                raise Unavailable("waiting_for_sensors") from exc
            raise
        return timeline

    def pose(self, t):
        return self.timeline().pose(t)


@contextmanager
def connected(host, port, cfg, output, *, trim_endpoint=None, navigation=None):
    receiver = Receiver(cfg)
    receiver.navigation = navigation
    receiver.separate_trim = trim_endpoint is not None
    with ExitStack() as stack:
        sockets = [
            stack.enter_context(socket.create_connection((host, port), timeout=5))
        ]
        if trim_endpoint:
            try:
                sockets.append(
                    stack.enter_context(
                        socket.create_connection(trim_endpoint, timeout=3)
                    )
                )
            except OSError as exc:
                receiver.trim_failure = str(exc)
        log = stack.enter_context(output.open("x", buffering=1))
        readers = []
        for i, sock in enumerate(sockets):
            # canhealth is sent every five seconds even when the CAN bus is silent.
            sock.settimeout(12 if i == 0 and navigation is not None else 5)
            reader = threading.Thread(
                target=receiver.receive, args=(sock, log, i == 1), daemon=True
            )
            reader.start()
            readers.append(reader)
        try:
            yield receiver
        finally:
            for sock in sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            for reader in readers:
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
