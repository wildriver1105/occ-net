"""Local ENC checks for simulated, crew-reviewed direct-to candidates only."""

import math

import numpy as np
import shapely as sh
import shapely.ops

from ..route.navigation import ecef
from .enc import features

# These are experimental screening parameters, not limits specified by COLREGs.
WINDOW = 1200
DISPLAY = 500
LOOKAHEAD = 60
ANGLE = math.radians(15)


def unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def channel_axis(area, point):
    """Approximate the local axis and cut the fairway across its short dimension."""
    anchor = sh.ops.nearest_points(area, point)[0] if not area.covers(point) else point
    near = area.intersection(anchor.buffer(400))
    rect = near.oriented_envelope
    if rect.geom_type != "Polygon":
        return None
    edges = np.diff(np.array(rect.exterior.coords), axis=0)
    sizes = np.linalg.norm(edges, axis=1)
    if min(sizes) < 2 or max(sizes) < 1.6 * min(sizes):
        return None
    along = edges[sizes.argmax()] / max(sizes)
    # Use the segment of a transverse cut which actually contains the vessel.
    across = np.array([-along[1], along[0]])
    center = np.array(anchor.coords[0])
    cut = sh.LineString([center - 500 * across, center + 500 * across])
    for part in sh.get_parts(area.intersection(cut)):
        if part.geom_type == "LineString" and part.distance(anchor) < 0.01:
            return along, np.array(part.coords) @ across
    return None


class Chart:
    def __init__(self, data):
        records = list(features(data))
        self.source = str(data.get("source", "GeoJSON"))[:240]
        positive, negative = [], []
        self.rows = []
        for layer, geom, attrs in records:
            if layer == "M_COVR":
                (positive if attrs["CATCOV"] == 1 else negative).append(geom)
            else:
                self.rows.append((layer, geom, attrs))
        if not positive or not self.rows:
            raise ValueError("M_COVR 적용 범위와 해도 객체가 필요합니다")
        cover = sh.union_all(positive)
        if negative:
            cover = cover.difference(sh.union_all(negative))
        if cover.is_empty:
            raise ValueError("빈 해도 범위")
        self.rows.append(("M_COVR", cover, {}))
        self.index = sh.STRtree([g for _, g, _ in self.rows])

    def local(self, origin, vessel, crossing=False):
        lat, lon = origin.latlon(np.zeros(2))
        dn = WINDOW / 108000
        de = dn / max(0.01, math.cos(math.radians(lat)))
        clip = sh.box(lon - de, lat - dn, lon + de, lat + dn)

        def project(xy):
            # Project shared ring vertices exactly once, including the closing point.
            unique, ids = np.unique(xy, axis=0, return_inverse=True)
            return origin.ne(ecef(unique[:, ::-1]))[ids.reshape(-1)]

        rows = []
        if abs(lat) < 85 and abs(lon) + de < 180:
            for i in self.index.query(clip, predicate="intersects"):
                layer, g, attrs = self.rows[i]
                if (
                    layer in ("DEPARE", "DRGARE")
                    and attrs.get("DRVAL1", -math.inf) >= vessel.draft_m + 0.5
                ):
                    continue
                local = sh.transform(g.intersection(clip), project)
                rows.append((layer, local, attrs))
        return Window(self.source, rows, vessel, crossing)


class Window:
    def __init__(self, source, rows, vessel, crossing):
        self.source = source
        self.crossing = crossing
        # A circumscribed disc bounds the hull even while turning or crabbing.
        self.radius = (math.hypot(vessel.beam_m, vessel.length_m) / 2 + 2) / math.cos(
            math.pi / 48
        )
        self.length = vessel.length_m
        self.rows = rows
        self.cover = sh.Polygon()
        self.lanes = []
        self.channels = []
        self.hard = []
        self.refused = {}
        self.point = sh.Point(0, 0)
        for layer, geom, attrs in rows:
            if layer == "M_COVR":
                self.cover = geom
            elif layer == "TSSLPT":
                angle = attrs.get("ORIENT", -1)
                flow = (
                    unit(math.radians(angle))
                    if attrs.get("CATTSS") == 1 and 0 <= angle < 360
                    else None
                )
                self.lanes.append((geom, flow, geom.buffer(self.radius)))
            elif layer == "FAIRWY":
                axis = (
                    channel_axis(geom, self.point) if attrs.get("TRAFIC") == 4 else None
                )
                self.channels.append((geom, axis))
            else:
                self.hard.append((layer, geom))
            sh.prepare(geom)
        self.inside = self.cover.covers(self.point)
        self.protected = []

    def protect(self, traffic):
        """Flag potential non-impediment conflicts, in addition to normal CPA checks."""
        for ship in traffic.ships:
            p = sh.Point(ship.ne)
            for area, *_ in self.lanes + self.channels:
                if area.covers(p):
                    ship.info["chart_watch"] = True
                    self.protected.append(ship)
                    break

    def report(self, body):
        layers = []
        nearby = []
        bounds = sh.box(-DISPLAY, -DISPLAY, DISPLAY, DISPLAY)
        for layer, g, attrs in self.rows:
            distance = g.distance(self.point)
            if distance > DISPLAY:
                continue
            if layer not in ("M_COVR", "LNDARE", "DEPARE", "DRGARE", "UNSARE"):
                nearby.append(
                    dict(
                        layer=layer,
                        inside=g.covers(self.point),
                        distance_m=round(distance, 1),
                        **attrs,
                    )
                )
            if layer == "M_COVR":
                g = g.boundary
            clipped = g.intersection(bounds).simplify(0.6)
            for shape in sh.get_parts(clipped):
                if shape.geom_type == "Polygon":
                    rings = [shape.exterior, *shape.interiors]
                elif shape.geom_type == "LineString":
                    rings = [shape]
                else:
                    continue
                layers.append(
                    dict(
                        layer=layer,
                        flow_deg=attrs["ORIENT"]
                        if layer == "TSSLPT"
                        and attrs.get("CATTSS") == 1
                        and 0 <= attrs.get("ORIENT", -1) < 360
                        else None,
                        rings=[
                            (np.array(r.coords) @ body).round(2).tolist() for r in rings
                        ],
                    )
                )
        return dict(
            source=self.source,
            status="active" if self.inside else "outside",
            crossing=self.crossing,
            nearby=sorted(nearby, key=lambda z: z["distance_m"]),
            layers=layers,
            protected=[s.mmsi for s in self.protected],
        )

    def reference_warning(self, goal):
        """First constraint along the unsteered reference, not a feasible rollout."""
        distance = np.linalg.norm(goal)
        if distance < 1e-6:
            return None
        direction = goal / distance
        line = sh.LineString([(0, 0), direction * min(distance, DISPLAY)])
        hits = []

        def mark(reason, intersection):
            if not intersection.is_empty:
                hits.append((intersection.distance(self.point), reason))

        mark("coverage", line.difference(self.cover.buffer(-self.radius)))
        for layer, area in self.hard:
            if area.distance(line) <= self.radius:
                mark(layer, line.intersection(area.buffer(self.radius)))
        for _, flow, buffered in self.lanes:
            if flow is None or direction @ flow < math.cos(ANGLE):
                mark(
                    "tss_flow" if flow is not None else "tss_unknown",
                    line.intersection(buffered),
                )
        for area, axis in self.channels:
            if axis is None or abs(direction @ axis[0]) < math.cos(math.radians(40)):
                mark(
                    "channel_unknown" if axis is None else "channel_cross",
                    line.intersection(area.buffer(self.radius)),
                )
            elif area.covers(self.point):
                mark("channel_edge", line.difference(area.buffer(-self.radius)))
        if hits:
            metres, reason = min(hits)
            return dict(reason=reason, distance_m=round(metres, 1))
        return None

    def reject(self, mode, reason):
        self.refused[mode] = reason
        return None

    def assess(self, ne, yaw, goal, mode, times):
        """Test the full sweep plus a bounded terminal-course lookahead."""
        step = ne[-1] - ne[-2]
        speed = np.linalg.norm(step)
        if not self.inside or speed < 1e-8:
            return self.reject(mode, "coverage")
        extra = min(LOOKAHEAD, max(0.0, (goal - ne[-1]) @ (step / speed)))
        if extra > 0.01:
            ne = np.vstack((ne, ne[-1] + step * (extra / speed)))
            yaw = np.append(yaw, yaw[-1])
            times = np.append(
                times, times[-1] + extra * (times[-1] - times[-2]) / speed
            )
        path = sh.LineString(ne)
        sweep = path.buffer(self.radius, quad_segs=12)
        if not self.cover.covers(sweep):
            return self.reject(mode, "coverage")
        for layer, g in self.hard:
            if g.intersects(sweep):
                return self.reject(mode, layer)
        score = 0.0
        for g, flow, buffered in self.lanes:
            if not g.intersects(sweep):
                continue
            if flow is None:
                return self.reject(mode, "tss_unknown")
            delta = np.diff(ne, axis=0)
            norm = np.linalg.norm(delta, axis=1)
            # Include legs straddling a thin boundary as well as interior samples.
            hit = sh.intersects(
                buffered,
                sh.linestrings(np.stack([ne[:-1], ne[1:]], axis=1)),
            )
            heading = np.column_stack([np.cos(yaw), np.sin(yaw)]) @ flow
            progress = delta @ flow
            if (
                hit.any()
                and np.all(progress[hit] >= norm[hit] * math.cos(ANGLE))
                and np.all(heading[1:][hit] > 0)
            ):
                continue
            # Rule 10(c) governs *heading*, not course over ground.
            across = delta @ np.array([-flow[1], flow[0]])
            if (
                not self.crossing
                or not hit.any()
                or np.any(np.abs(heading[:-1][hit]) > math.sin(ANGLE))
                or np.any(np.abs(heading[1:][hit]) > math.sin(ANGLE))
                or not (np.all(across[hit] > 0) or np.all(across[hit] < 0))
            ):
                return self.reject(mode, "tss_flow")
            score += 10
        for g, axis in self.channels:
            if not g.intersects(sweep):
                continue
            if axis is None:
                return self.reject(mode, "channel_unknown")
            along, limits = axis
            if along @ goal < 0:
                along, limits = -along, -limits
            right = np.array([-along[1], along[0]])
            diff = np.diff(ne, axis=0)
            if np.any(
                diff @ along < np.linalg.norm(diff, axis=1) * math.cos(math.radians(40))
            ):
                return self.reject(mode, "channel_cross")
            if g.covers(self.point) and not g.covers(sweep):
                return self.reject(mode, "channel_edge")
            # Prefer a feasible move toward the starboard side. Preserve an
            # independent buffer, and never reward leaving the channel.
            target = max(limits) - self.radius - 2
            if target < min(limits) + self.radius:
                return self.reject(mode, "channel_edge")
            lateral = ne @ right
            score += 1.8 * float(np.mean(abs(lateral - target)))
        if mode == "sail" or self.length < 20 or self.channels:
            for ship in self.protected:
                if ship.velocity is None:
                    track = sh.Point(ship.ne)
                else:
                    track = sh.LineString(
                        [ship.ne, ship.ne + ship.velocity * min(120, times[-1] + 30)]
                    )
                if track.distance(path) < ship.radius + self.radius:
                    return self.reject(mode, "non_impede")
        return score
