"""Signal K radar spokes -> timestamped horizontal occupancy observations.

A classified Doppler pixel is a direction flag, never a velocity or height.
Each connection owns its own scan history. No negative/free-space updates.
"""

from collections import deque
from dataclasses import dataclass
import math
import threading
from uuid import uuid4

import numpy as np
from scipy.spatial import cKDTree
from google.protobuf.message import DecodeError

from ..route.navigation import Local, Unavailable
from ..route.projection import rotation
from .radar_pb2 import RadarMessage

FRESH = 3.25
MAX_DISPLAY = 5500
MAX_RANGE = 3000


@dataclass(frozen=True)
class Mount:
    forward: float = 0
    right: float = 0
    height: float = 0
    yaw: float = 0

    def __post_init__(self):
        for value, lo, hi in (
            (self.forward, -100, 100),
            (self.right, -50, 50),
            (self.height, 0, 100),
            (self.yaw, -180, 180),
        ):
            if type(value) not in (float, int) or not lo <= value <= hi:
                raise ValueError("레이더 설치 위치와 방위를 확인하세요.")

    def arm(self):
        return np.array([self.forward, self.right, -self.height])


def byte(n):
    return type(n) is int and 0 <= n <= 255


class Format:
    def __init__(self, info, caps):
        meta = {**info, **caps, **(caps.get("characteristics") or {})}
        self.steps = meta.get("spokesPerRevolution")
        self.length = meta.get("maxSpokeLength", meta.get("maxSpokeLen", 8192))
        if (
            type(self.steps) is not int
            or not 16 <= self.steps <= 65536
            or type(self.length) is not int
            or not 2 <= self.length <= 16384
        ):
            raise ValueError("회전당 방위 수 또는 거리 표본 수가 유효하지 않습니다.")
        legend = meta.get("legend") or {}
        # Older providers expose labeled ranges, rather than numeric indices.
        if isinstance(legend, list):
            fields = {}
            for entry in legend:
                if not isinstance(entry, dict):
                    continue
                label = str(entry.get("label", "")).replace(" ", "").lower()
                if label in (
                    "approaching",
                    "dopplerapproaching",
                    "receding",
                    "dopplerreceding",
                ):
                    key = (
                        "dopplerApproaching"
                        if "approach" in label
                        else "dopplerReceding"
                    )
                    if entry.get("minValue") == entry.get("maxValue"):
                        fields[key] = entry.get("minValue")
                elif label in ("history", "trail", "trails"):
                    fields["historyStart"] = entry.get("minValue")
                elif label in ("targetborder", "border"):
                    fields["targetBorder"] = entry.get("minValue")
            legend = fields
        if not isinstance(legend, dict):
            raise ValueError("레이더 범례 오류")
        pixels = legend.get("pixels") or []
        if not isinstance(pixels, list):
            raise ValueError("레이더 색상 범례 오류")
        count = legend.get("pixelColors", meta.get("pixelValues"))
        normal = [
            i
            for i, p in enumerate(pixels[:256])
            if isinstance(p, dict) and p.get("type") == "normal"
        ]
        if count is None and normal:
            count = max(normal) + 1
        self.classified = type(count) is int and 2 <= count <= 256
        if not self.classified:
            count = 256
        self.strong = legend.get("strongReturn") or math.ceil((count - 1) * 0.8)
        if not byte(self.strong) or not 0 < self.strong < count:
            raise ValueError("강한 반사 기준값 오류")
        # Unclassified intensities are shown only in the preview.
        self.power = np.zeros(256, np.uint8)
        self.power[:count] = np.rint(np.arange(count) * 255 / (count - 1))
        self.motion = np.zeros(256, np.int8)
        for i, p in enumerate(pixels[:256]):
            if not isinstance(p, dict):
                continue
            kind = p.get("type")
            if kind != "normal":
                self.power[i] = 0
            if kind in ("dopplerApproaching", "dopplerReceding") and i:
                self.motion[i] = 1 if kind == "dopplerApproaching" else -1
        for field, sign in [("dopplerApproaching", 1), ("dopplerReceding", -1)]:
            code = legend.get(field)
            if code is not None:
                if not byte(code) or not code or self.motion[code] == -sign:
                    raise ValueError("도플러 범례 오류")
                self.motion[code] = sign
        border = legend.get("targetBorder")
        if byte(border):
            self.power[border] = self.motion[border] = 0
        history = legend.get("historyStart")
        if byte(history) and history:
            self.power[history:] = 0
            self.motion[history:] = 0
        if meta.get("hasDoppler") is False:
            self.motion[:] = 0
        self.power[self.motion != 0] = 255
        self.doppler = bool(self.motion.any())
        self.threshold = int(round(self.strong * 255 / (count - 1)))


class Scan:
    def __init__(self, fmt, mount):
        self.id = uuid4().hex
        self.fmt = fmt
        self.mount = mount
        self.lock = threading.Lock()
        self.rows = deque(maxlen=min(fmt.steps * 5, 32768))
        self.received = self.rejected = self.unstamped = 0
        self.last = None
        self.span = 0

    def add(self, payload, now):
        if not isinstance(payload, bytes):
            raise ValueError("바이너리 레이더 스트림이 필요합니다.")
        try:
            msg = RadarMessage.FromString(payload)
        except DecodeError as exc:
            raise ValueError("레이더 Protobuf 해석 실패") from exc
        if not 0 < len(msg.spokes) <= 4096:
            raise ValueError("지원하지 않는 레이더 메시지")
        fmt = self.fmt
        rows = []
        unstamped = 0
        for spoke in msg.spokes:
            has_time = spoke.HasField("time") and spoke.time != 0
            stamp = spoke.time / 1000 if has_time else now
            if (
                spoke.angle >= fmt.steps
                or not 1 <= spoke.range <= 200000
                or not 2 <= len(spoke.data) <= fmt.length
                or not -0.25 <= now - stamp <= FRESH
            ):
                continue
            unstamped += not has_time
            raw = np.frombuffer(spoke.data, dtype=np.uint8)
            scale = spoke.range / (len(raw) - 1)
            raw = raw[: int(MAX_RANGE / scale) + 1]
            strength = fmt.power[raw]
            idx = np.flatnonzero(strength)
            idx = idx[idx > 0]
            # Bound even a completely saturated sweep. Prefer motion then strong near echoes.
            if len(idx) > 96:
                order = np.lexsort(
                    (idx, -strength[idx].astype(int), fmt.motion[raw[idx]] == 0)
                )
                idx = idx[order[:96]]
            angle = spoke.angle * 2 * math.pi / fmt.steps + math.radians(self.mount.yaw)
            rng = idx * scale
            rays = np.column_stack(
                (
                    rng * np.cos(angle),
                    rng * np.sin(angle),
                    strength[idx],
                    fmt.motion[raw[idx]],
                    np.full(len(idx), scale),
                    raw[idx],
                )
            )
            rows.append((stamp, spoke.angle, spoke.range, rays))
        with self.lock:
            self.rejected += len(msg.spokes) - len(rows)
            self.unstamped += unstamped
            for row in rows:
                if self.rows and row[0] < self.rows[-1][0] and row[2] != self.span:
                    self.rejected += 1
                    continue
                if row[2] != self.span:
                    self.rows.clear()
                    self.span = row[2]
                self.rows.append(row)
                self.received += 1
                self.last = now
            while self.rows and now - self.rows[0][0] > 8:
                self.rows.popleft()

    def status(self, now):
        with self.lock:
            return dict(
                spokes=self.received,
                rejected=self.rejected,
                unstamped=self.unstamped,
                age_s=None if self.last is None else round(now - self.last, 2),
                range_m=self.span,
                doppler=self.fmt.doppler,
                classified=self.fmt.classified,
            )

    def sample(self, t, timeline=None, vessel=None, origin=None, heading=0):
        """Use each spoke's own vessel pose. Without navigation, preview only."""
        with self.lock:
            rows = list(self.rows)
        # One current observation per azimuth. Older sweeps only corroborate it.
        latest = {}
        older = {}
        for stamp, key, _, points in sorted(rows, key=lambda row: row[0], reverse=True):
            age = t - stamp
            if not 0 <= age < 2 * FRESH:
                continue
            if key not in latest:
                latest[key] = (stamp, points)
            elif 1.0 <= latest[key][0] - stamp <= FRESH:
                older.setdefault(key, (stamp, points))
        groups = {}
        for previous, data in [(False, latest), (True, older)]:
            if previous and timeline is None:
                continue
            for stamp, points in data.values():
                if not len(points) or (not previous and t - stamp > FRESH):
                    continue
                groups.setdefault((previous, math.floor(stamp * 20) / 20), []).append(
                    np.column_stack((points, np.full(len(points), t - stamp)))
                )
        batches = [[], []]
        now_body = rotation(heading, 0, 0)[:2, :2]
        arm = self.mount.arm()
        skipped = 0
        for (previous, stamp), blocks in groups.items():
            hits = np.vstack(blocks)
            if timeline is None:
                hits[:, :2] += arm[:2]
            else:
                try:
                    pose = timeline.pose(stamp)
                except Unavailable:
                    skipped += len(hits)
                    continue
                rot = rotation(pose.heading, pose.pitch, pose.roll)
                offset = origin.ne(Local(pose.lat, pose.lon).origin)
                offset += (rot @ (arm - vessel.gnss_frd_m))[:2]
                # Approximate horizontal range by measured slant range. Tilt
                # rotates the boresight. Echo elevation is not available.
                ne = hits[:, :2] @ rot[:2, :2].T
                norm = np.linalg.norm(ne, axis=1)
                ne *= (np.linalg.norm(hits[:, :2], axis=1) / np.maximum(norm, 1e-9))[
                    :, None
                ]
                hits[:, :2] = (ne + offset) @ now_body
                hull = (abs(hits[:, 0]) <= vessel.length_m / 2) & (
                    abs(hits[:, 1]) <= vessel.beam_m / 2
                )
                hits = hits[~hull]
            batches[previous].append(hits)
        current, past = [np.vstack(b) if b else np.empty((0, 7)) for b in batches]
        return RadarLayer(current, past, self.fmt, timeline is not None, skipped)


class RadarLayer:
    """Metric surface observations in vessel forward/right coordinates."""

    def __init__(self, current, past, fmt, aligned, skipped):
        self.skipped = skipped
        self.aligned = aligned
        self.returns = current
        self.used = np.zeros(len(current), bool)
        self.matched = np.zeros(len(current), bool)
        self.accept = aligned and fmt.classified
        if not self.accept:
            return
        # Weak echoes are display-only. Strong echoes require a second sweep.
        # Doppler needs spatial support and represents a direction, not speed.
        eligible = self.eligible = (current[:, 2] >= fmt.threshold) & (
            current[:, 4] <= 2.0
        )
        prior = past[(past[:, 2] >= fmt.threshold) & (past[:, 4] <= 2.0)]
        if len(prior):
            self.used[eligible] = (
                cKDTree(prior[:, :2]).query(
                    current[eligible, :2], distance_upper_bound=1.5
                )[0]
                < 1.5
            )
        for sign in (-1, 1):
            moving = eligible & (current[:, 3] == sign)
            if moving.sum() >= 2:
                xy = current[moving, :2]
                self.used[moving] |= cKDTree(xy).query(xy, k=2)[0][:, 1] < 1.5

    def match(self, fr):
        if self.accept and len(fr):
            self.matched |= (
                cKDTree(fr).query(self.returns[:, :2], distance_upper_bound=1.5)[0]
                < 1.5
            ) & self.eligible

    def occupied(self):
        xy = self.returns[self.used | self.matched, :2]
        return np.unique(np.rint(xy * 2), axis=0) * 0.5

    def report(self):
        a = self.returns
        active = self.used | self.matched
        # Preserve nearby occupied marks before thinning the display only.
        if len(a) > MAX_DISPLAY:
            order = np.lexsort((np.sum(a[:, :2] ** 2, axis=1), a[:, 3] == 0, ~active))[
                :MAX_DISPLAY
            ]
        else:
            order = np.arange(len(a))
        return dict(
            aligned=self.aligned,
            skipped=self.skipped,
            echoes=len(a),
            occupied=len(self.occupied()),
            matched=int(self.matched.sum()),
            approaching=int((a[:, 3] > 0).sum()),
            receding=int((a[:, 3] < 0).sum()),
            points=np.column_stack(
                (np.rint(a[order, :2] * 10), a[order, 2:4], active[order], a[order, 5])
            )
            .astype(int)
            .tolist(),
        )
