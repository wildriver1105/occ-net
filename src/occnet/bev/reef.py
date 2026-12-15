"""Read-only wind advisory. Thresholds belong to the vessel's sail plan."""

from bisect import bisect_right
from statistics import median

from ..route.navigation import Unavailable
from ..sail.calibrate import true_wind


def speeds(timeline, t):
    """Use a single wind reference and transmitter throughout the window."""
    for key in ("wind/True(water)", "wind/True(boat)", "wind/Apparent"):
        times = timeline.times.get(key, [])
        end = bisect_right(times, t)
        if end and t - times[end - 1] <= 1.5:
            break
    else:
        raise Unavailable("no_wind")
    values = []
    sources = set()
    for stamp in times[bisect_right(times, t - 12) : end]:
        speed, angle, src = timeline.samples[key][stamp]
        if speed is None or not 0 <= speed <= 150:
            raise Unavailable("invalid_wind")
        src_stw = None
        if key == "wind/Apparent":
            stw, _, src_stw = timeline.held("stw", stamp, 1.5)
            if (
                angle is None
                or not 0 <= angle <= 360
                or stw is None
                or not 0 <= stw <= 60
            ):
                raise Unavailable("invalid_wind")
            _, speed = true_wind(angle, speed, stw)
        sources.add((src, src_stw))
        values.append((stamp, speed))
    if len(sources) != 1:
        raise Unavailable("mixed_sources")
    if (
        t - values[0][0] < 10
        or len(values) < 10
        or any(b[0] - a[0] > 1.5 for a, b in zip(values, values[1:]))
    ):
        raise Unavailable("warming")
    # One median per second prevents bursts of packets from dominating the result.
    bins = [[] for _ in range(12)]
    for stamp, speed in values:
        bins[int(t - stamp)].append(speed)
    series = [median(group) for group in bins if group]
    if len(series) < 10:
        raise Unavailable("warming")
    sustained = median(series)
    gust = max(median(series[i : i + 3]) for i in range(len(series) - 2))
    return key, sources.pop(), sustained, gust


class Reef:
    def __init__(self, limits):
        self.limits = limits
        self.last = None
        self.level = 0
        self.below = None

    def update(self, timeline, t):
        try:
            key, src, wind, gust = speeds(timeline, t)
        except Unavailable as exc:
            self.last = None
            return dict(status=str(exc))
        if (
            not self.last
            or self.last[:2] != (key, src)
            or not 0 < t - self.last[2] <= 2
        ):
            self.level = 0
            self.below = None
        self.last = (key, src, t)
        result = dict(source=key, wind_kn=wind, gust_kn=gust, thresholds_kn=self.limits)
        if not self.limits:
            return dict(result, status="unconfigured")
        target = sum(wind >= v for v in self.limits)
        peak = sum(gust >= v for v in self.limits)
        if target >= self.level:
            self.level = target
            self.below = None
        elif gust < self.limits[self.level - 1] - 1.5:
            if self.below is None:
                self.below = t
            if t - self.below >= 30:
                self.level = target
                self.below = None
        else:
            self.below = None
        status = "gust" if peak > self.level else "consider" if self.level else "below"
        return dict(result, status=status, level=self.level, peak_level=peak)
