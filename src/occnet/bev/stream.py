"""Bounded live capture and chronological merging of independent replay streams."""

from collections import deque
from contextlib import ExitStack, closing
import time

from ..capture import CameraRig
from ..devices import Device
from ..farms.stream import recorded_frames
from .engine import Exposure, Engine


def live(receiver, profile, with_video, stop, rate=5):
    devices = (
        {
            n: Device(c.device, n, "other")
            for n, c in profile.cameras.items()
            if c.device is not None
        }
        if with_video
        else {}
    )
    if with_video and not devices:
        raise ValueError("카메라 장치 번호를 입력하세요.")
    lag = max([1.25] + [0.25 - profile.cameras[n].offset_s for n in devices])
    pending = {n: deque(maxlen=72) for n in devices}
    last = {}
    due = 0.0
    rig = CameraRig(devices)
    try:
        if devices:
            rig.start()
        while not stop.is_set():
            if receiver.failure:
                raise ConnectionError(receiver.failure)
            bundle = rig.read() if devices else {}
            if bundle is None:
                raise RuntimeError("카메라 응답 없음")
            now = time.monotonic()
            for n, f in bundle.items():
                if now - f.timestamp > 3:
                    raise RuntimeError(f"{n} camera stalled")
                if f.index != last.get(n):
                    last[n] = f.index
                    item = Exposure(
                        n,
                        f.timestamp + receiver.anchor + profile.cameras[n].offset_s,
                        f.image,
                    )
                    if not pending[n] or item.time - pending[n][-1].time >= 0.1:
                        pending[n].append(item)
            if now < due:
                stop.wait(0.01)
                continue
            due = now + 1 / rate
            t = now + receiver.anchor - lag
            frames = []
            for queue in pending.values():
                ready = None
                while queue and queue[0].time <= t:
                    ready = queue.popleft()
                if ready is not None:
                    frames.append(ready)
            yield frames, receiver, t
    finally:
        rig.stop()


def replay(profile, videos, log, start, rate=5):
    with ExitStack() as stack:
        streams = {
            n: stack.enter_context(
                closing(
                    recorded_frames(
                        path,
                        log,
                        profile.settings(n),
                        start,
                        profile.cameras[n].offset_s,
                        None,
                        rate,
                    )
                )
            )
            for n, path in videos.items()
        }
        pending = {n: next(source) for n, source in streams.items()}
        while pending:
            first = min(x[2] for x in pending.values())
            names = [
                n
                for n, item in pending.items()
                if item[2] - first <= min(Engine.MAX_SKEW, 0.5 / rate)
            ]
            frames = [Exposure(n, pending[n][2], pending[n][0]) for n in names]
            yield frames, pending[names[0]][3], max(f.time for f in frames)
            for n in names:
                item = next(streams[n], None)
                if item is None:
                    del pending[n]
                else:
                    pending[n] = item
