"""Classify calibrated rope positions, independently of wind or the suggested reef."""

from bisect import bisect_right
from itertools import combinations
import math

from ..route.navigation import Unavailable

CHANNELS = (
    "main.halyardPosition",
    "main.reefLineLength",
    "main.reef1Length",
    "main.reef2Length",
    "main.reef3Length",
)
MAX_AGE = 2.5
DWELL = 4.0


def validate_positions(config):
    if not isinstance(config, dict):
        raise ValueError("Expected reef_sensors mapping")
    count = None
    for name, spec in config.items():
        if (
            name not in CHANNELS
            or not isinstance(spec, dict)
            or set(spec) - {"marks", "tolerance", "unit", "zero_id"}
        ):
            raise ValueError("리핑 위치 센서 이름과 설정을 확인하세요.")
        marks = spec.get("marks")
        tol = spec.get("tolerance")
        unit = spec.get("unit", "mm")
        if (
            not isinstance(marks, list)
            or not 2 <= len(marks) <= 4
            or count is not None
            and len(marks) != count
            or unit not in ("mm", "pct")
            or not isinstance(spec.get("zero_id", ""), str)
            or not all(
                type(v) in (int, float) and math.isfinite(v) for v in [*marks, tol]
            )
            or tol <= 0
            or (unit == "pct" and not all(0 <= x <= 100 for x in marks))
        ):
            raise ValueError(
                "풀 메인부터 각 단계의 실측 위치와 허용 오차를 입력하세요."
            )
        count = len(marks)
        if name == "main.halyardPosition" and not (
            all(a < b for a, b in zip(marks, marks[1:]))
            or all(a > b for a, b in zip(marks, marks[1:]))
        ):
            raise ValueError("할야드 위치는 단계별로 한 방향으로 변해야 합니다.")
    # Individual dedicated reef lines may be slack at multiple levels.
    for a, b in combinations(range(count or 0), 2):
        if not any(
            abs(s["marks"][a] - s["marks"][b]) > 3 * s["tolerance"]
            for s in config.values()
        ):
            raise ValueError(
                "리핑 단계별 위치 범위가 겹칩니다. 실측값과 허용 오차를 확인하세요."
            )


def position(sample, spec):
    value, unit, _, zero = sample
    if value is None or (spec.get("zero_id") and spec["zero_id"] != zero):
        raise Unavailable("invalid")
    if unit == "cm":
        value *= 10
        unit = "mm"
    if (
        unit != spec.get("unit", "mm")
        or not math.isfinite(value)
        or (unit == "pct" and not 0 <= value <= 100)
    ):
        raise Unavailable("unit")
    return value


class Positions:
    def __init__(self, config):
        self.config = config
        self.levels = range(len(next(iter(config.values()))["marks"]))
        self.reset()

    def reset(self):
        self.stage = None
        self.sources = {}
        self.stamps = {}
        self.confirmed = {}
        self.candidate = None
        self.motion = None
        self.last_t = None

    def read(self, timeline, t, values):
        stamps = {}
        if timeline is None:
            raise Unavailable("missing")
        for name, spec in self.config.items():
            key = "trim/" + name
            times = timeline.times.get(key, [])
            end = bisect_right(times, t)
            if not end or t - times[end - 1] > MAX_AGE:
                raise Unavailable("missing")
            prev = self.stamps.get(name)
            first = bisect_right(times, prev if prev is not None else t - MAX_AGE)
            # Inspect intervening packets too, including invalid zero or source changes.
            for stamp in times[min(first, end - 1) : end]:
                if prev is not None and stamp - prev > MAX_AGE:
                    raise Unavailable("gap")
                sample = timeline.samples[key][stamp]
                values[name] = position(sample, spec)
                if sample[2:] != self.sources.setdefault(name, sample[2:]):
                    raise Unavailable("source")
                prev = stamp
            stamps[name] = times[end - 1]
        if max(stamps.values()) - min(stamps.values()) > 1.5:
            raise Unavailable("skew")
        self.stamps = stamps
        return stamps

    def near(self, values, level, factor=1.0):
        return all(
            abs(values[name] - s["marks"][level]) <= s["tolerance"] * factor
            for name, s in self.config.items()
        )

    def update(self, timeline, t):
        values = {}
        report = dict(status="waiting", values=values, stage=None)
        try:
            if self.last_t is not None and not 0 < t - self.last_t <= 2:
                raise Unavailable("gap")
            stamps = self.read(timeline, t, values)
        except Unavailable as exc:
            self.reset()
            return dict(report, status=str(exc))
        self.last_t = t
        stamp = max(stamps.values())
        if self.stage is not None:
            if self.near(values, self.stage, 1.35):
                return dict(report, status="stable", stage=self.stage)
            self.motion = dict(started=stamp, previous=self.stage, travel=set())
            self.stage = None
            report["departed"] = True
        if self.motion:
            if t - self.motion["started"] > 180:
                self.reset()
                return dict(report, status="timeout")
            old = self.motion["previous"]
            # Require real intermediate movement. A reset directly to the next
            # reference mark can re-establish position but must not teach a reef.
            if old + 1 in self.levels:
                for name, s in self.config.items():
                    low, high = sorted(s["marks"][old : old + 2])
                    if low + s["tolerance"] < values[name] < high - s["tolerance"]:
                        self.motion["travel"].add(name)
        level = next((n for n in self.levels if self.near(values, n)), None)
        if level is None:
            self.candidate = None
            return dict(report, status="moving" if self.motion else "unmatched")
        if self.candidate is None or level != self.candidate["level"]:
            self.candidate = dict(level=level, since=stamp, count=1)
            self.confirmed = stamps
        elif all(stamps[n] > self.confirmed[n] for n in stamps):
            self.confirmed = stamps
            self.candidate["count"] += 1
        candidate = self.candidate
        if (
            candidate["count"] < 4
            or min(self.confirmed.values()) - candidate["since"] < DWELL
        ):
            return dict(report, status="confirming", candidate=level)
        self.stage = level
        self.candidate = None
        if self.motion:
            old = self.motion["previous"]
            started = self.motion["started"]
            eligible = (
                level == old + 1
                and candidate["since"] - started >= 2
                and all(
                    name in self.motion["travel"]
                    for name, s in self.config.items()
                    if abs(s["marks"][level] - s["marks"][old]) > 3 * s["tolerance"]
                )
            )
            report["event"] = dict(
                previous=old,
                stage=level,
                started=started,
                finished=candidate["since"],
                confirmed=stamp,
                eligible=eligible,
                sources=self.sources.copy(),
                positions=values.copy(),
            )
            self.motion = None
        return dict(report, status="stable", stage=level)
