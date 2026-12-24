"""Read archived Quantum packets only. All times are computer receipt times."""

import math
import struct
from bisect import bisect_right
from collections import Counter


def report(packet):
    if (
        len(packet) < 228
        or packet[:4] != b"\x02\x00\x28\x00"
        or packet[4] != 1
        or packet[20] >= 20
    ):
        return None
    value = struct.unpack_from("<I", packet, 148 + packet[20] * 4)[0]
    return value * 1.852 if 0 < value <= 96000 else None


def spoke(packet):
    if len(packet) < 20 or packet[:4] != b"\x03\x00\x28\x00":
        return None
    length, n, _, bins, index, compressed = struct.unpack_from("<6H", packet, 8)
    if not (
        0 < length <= 1024
        and 0 <= index < n <= 4096
        and bins > 0
        and n % 2 == 0
        and compressed == len(packet) - 20
    ):
        return None
    raw = bytearray()
    k = 20
    while k < len(packet) and len(raw) < length:
        if packet[k] != 92:
            raw.append(packet[k])
            k += 1
        else:
            if k + 2 >= len(packet):
                return None
            raw.extend(packet[k + 2 : k + 3] * packet[k + 1])
            k += 3
    if len(raw) != length:
        return None
    return (index + n // 2) % n, n, bins, bytes(raw)


def latest(table, t, ttl):
    i = bisect_right(table, t, key=lambda r: r[0]) - 1
    return table[i] if i >= 0 and t - table[i][0] <= ttl else None


def groups(cells, n):
    # Eight-connected components in polar coordinates. Join across north.
    while cells:
        first = next(iter(cells))
        stack = [first]
        cluster = [cells.pop(first)]
        while stack:
            j, k = stack.pop()
            for i in ((j - 1) % n, j, (j + 1) % n):
                for h in (k - 1, k, k + 1):
                    v = cells.pop((i, h), None)
                    if v is not None:
                        stack.append((i, h))
                        cluster.append(v)
        yield cluster


class Sweeps:
    def __init__(self, gps, meters, yaw=0):
        self.gps = gps
        self.meters = meters
        self.yaw = yaw
        self.previous = []
        self.rows = []
        self.grid = {}
        self.mode = None
        self.counts = Counter()
        self.scales = Counter()

    def add(self, t, j, n, spacing, raw):
        mode = (n, spacing, len(raw))
        if self.mode != mode:
            self.mode = mode
            self.grid.clear()
            self.previous = []
        if not spacing:
            return
        self.scales[round(spacing, 4)] += 1
        if j in self.grid or (self.grid and t - self.first > 4):
            self.grid.clear()
        if not self.grid:
            self.first = t
        self.grid[j] = (t, raw)
        if j == n - 1:
            if len(self.grid) >= 0.9 * n and 0.4 < t - self.first <= 4:
                self.finish(t, n, spacing, len(raw))
            self.grid.clear()

    def finish(self, t, n, spacing, bins):
        origin = latest(self.gps, t, 1)
        if not origin:
            return
        _, lat, lon = origin
        mx = 111195 * math.cos(math.radians(lat))
        cells = {}
        for j, (ts, raw) in self.grid.items():
            gps = latest(self.gps, ts, 1)
            pose = latest(self.meters, ts, 1)
            if not gps or not pose or pose[3] is None or pose[12] is None:
                continue
            angle = math.radians(pose[3] + pose[12] + j * 360 / n + self.yaw)
            dx, dy = math.sin(angle) * spacing, math.cos(angle) * spacing
            x0, y0 = (gps[2] - lon) * mx, (gps[1] - lat) * 111195
            for k, v in enumerate(raw):
                if v >= 195 and 12 <= (k + 0.5) * spacing <= 500:
                    cells[j, k] = (x0 + dx * (k + 0.5), y0 + dy * (k + 0.5), ts)
        observations = []
        for cluster in groups(cells, n):
            size = len(cluster)
            if size < 2:
                continue
            x, y, ts = (sum(v[i] for v in cluster) / size for i in range(3))
            extent = max(math.hypot(a - x, b - y) for a, b, _ in cluster)
            # Extended echoes are not tracked as moving vessels. Preserve close
            # reflecting boundaries as local static constraints.
            if extent > 22:
                if min(math.hypot(a, b) for a, b, _ in cluster) > 210:
                    continue
                tiles = {}
                for a, b, stamp in cluster:
                    if math.hypot(a, b) < 210:
                        tiles[round(a / 12), round(b / 12)] = (a, b, stamp)
                observations.extend((*v, 14, True) for v in tiles.values())
            else:
                observations.append((x, y, ts, extent + spacing / 2, False))
        tracks = []
        output = []
        pairs = []
        for i, (x, y, ts, width, fixed) in enumerate(observations):
            for j, (history, land) in enumerate(self.previous):
                then, u, v = history[-1]
                dt = ts - then
                if not 0.5 < dt < 4.2 or land != fixed:
                    continue
                d = math.hypot((u - lon) * mx - x, (v - lat) * 111195 - y)
                if d <= max(2 * spacing, dt * 7):
                    pairs.append((d, i, j))
        taken = set()
        matches = {}
        for _, i, j in sorted(pairs):
            if i not in matches and j not in taken:
                matches[i] = self.previous[j][0]
                taken.add(j)
        for i, (x, y, ts, width, fixed) in enumerate(observations):
            u, v = lon + x / mx, lat + y / 111195
            history = matches.get(i, [])[-5:] + [(ts, u, v)]
            tracks.append((history, fixed))
            if len(history) < 2:
                continue
            velocity = None
            if len(history) >= 4 and not fixed:
                t0, u0, v0 = history[0]
                dt = ts - t0
                vx = (u - u0) * mx / dt
                vy = (v - v0) * 111195 / dt
                err = max(
                    math.hypot(
                        (a - u0) * mx - vx * (s - t0), (b - v0) * 111195 - vy * (s - t0)
                    )
                    for s, a, b in history
                )
                if err <= spacing and 2 * spacing / dt < math.hypot(vx, vy) < 7:
                    velocity = [round(vx, 2), round(vy, 2)]
            output.append(
                [
                    round(u, 8),
                    round(v, 8),
                    round(ts, 4),
                    round(width, 2),
                    velocity,
                    fixed,
                ]
            )
        self.previous = tracks
        self.rows.append([t, round(spacing, 5), bins, output])
