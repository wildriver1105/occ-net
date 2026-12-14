"""Fuse independent views of buoy arrays on a local horizontal grid."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..route.navigation import ecef

CORE_CONTEXT = 0.75


@dataclass(frozen=True)
class Limits:
    # Experimental metre values. They are not a clearance recommendation.
    baseline_m: float = 5
    link_m: float = 14
    range_m: float = 120
    ttl_s: float = 120
    angle_error_deg: float = 0.35
    max_range_error_m: float = 12
    min_contacts: int = 6
    min_views: int = 3

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Expected positive finite fusion limits")
        if not (
            self.min_contacts >= 4
            and 2 <= self.min_views <= 64
            and self.range_m <= 500
            and self.angle_error_deg < 45
            and self.link_m <= 100
        ):
            raise ValueError("Invalid mapping limits")


def project_contacts(view, contacts, limits):
    """Return accepted contact rays and positions. Reject unstable grazing rays."""
    if not contacts:
        return []
    pixels = np.array([[c.u, c.v] for c in contacts])
    rays = view.rays(pixels) @ view.basis.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    result = []
    for contact, ray in zip(contacts, rays):
        if not np.isfinite(ray).all() or ray[2] <= 0:
            continue
        horizontal = np.linalg.norm(ray[:2])
        elevation = math.atan2(ray[2], horizontal)
        shallow = elevation - math.radians(limits.angle_error_deg)
        if shallow <= 0:
            continue
        distance = -view.eye[2] * view.range_scale * horizontal / ray[2]
        error = -view.eye[2] * view.range_scale / math.tan(shallow) - distance
        if (
            distance > min(limits.range_m, view.limit)
            or error > limits.max_range_error_m
        ):
            continue
        ne = view.eye[:2] - view.eye[2] * view.range_scale * ray[:2] / ray[2]
        result.append((contact, ray, ne, error))
    if not result:
        return []
    check = view.project(np.array([[*ne, 0] for _, _, ne, _ in result]))
    valid = []
    for (c, ray, ne, err), pixel in zip(result, check):
        if np.linalg.norm(pixel - [c.u, c.v]) <= 1:
            lat, lon = view.local.latlon(ne)
            valid.append(
                dict(
                    u=c.u,
                    v=c.v,
                    score=c.score,
                    context=c.context,
                    ray_ned=ray.tolist(),
                    lat=lat,
                    lon=lon,
                    range_sensitivity_m=float(err),
                )
            )
    return valid


def triangles(ne, context, limits):
    """Require dense neighbourhoods, non-collinearity and short triangle edges."""
    # Weak edge contacts can extend a well-supported array, never seed one.
    keep = context >= 0.4
    ne, context = ne[keep], context[keep]
    if len(ne) < limits.min_contacts:
        return []
    pairs = cKDTree(ne).query_pairs(limits.link_m, output_type="ndarray")
    if not len(pairs):
        return []
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(ne), len(ne)))
    n, labels = connected_components(graph, directed=False)
    result = []
    for i in range(n):
        ids = np.flatnonzero(labels == i)
        if np.count_nonzero(context[ids] >= CORE_CONTEXT) < limits.min_contacts:
            continue
        points = ne[ids]
        if np.linalg.svd(points - points.mean(0), compute_uv=False)[1] < math.sqrt(
            len(points)
        ):
            continue
        try:
            facets = points[Delaunay(points).simplices]
        except QhullError:
            continue
        longest = np.linalg.norm(facets - np.roll(facets, 1, axis=1), axis=2).max(
            axis=1
        )
        result.extend(facets[longest <= limits.link_m])
    return result


@dataclass
class Sample:
    timestamp: float
    camera: str
    origin: np.ndarray
    # One occupied cell can get at most one vote per independent view.
    cells: np.ndarray
    last_seen: np.ndarray

    def merge(self, t, cells):
        # Refresh only the revisited cells. The camera origin stays fixed so
        # rolling updates cannot gradually erode the minimum baseline.
        union, idx = np.unique(
            np.vstack([cells, self.cells]), axis=0, return_index=True
        )
        self.cells = union
        self.last_seen = np.concatenate(
            [np.full(len(cells), t, dtype=float), self.last_seen]
        )[idx]


class FarmMap:
    """One metre grid anchored at first valid position. Keep evidence local and bounded."""

    def __init__(self, limits=Limits()):
        self.limits = limits
        self.anchor = None
        self.samples = []
        self.now = -math.inf

    def expire(self, t):
        if not math.isfinite(t) or t < self.now:
            raise ValueError("Observations must be in timestamp order")
        self.now = t
        for s in self.samples:
            active = t - s.last_seen <= self.limits.ttl_s
            if not active.all():
                s.cells = s.cells[active]
                s.last_seen = s.last_seen[active]
        self.samples = [s for s in self.samples if len(s.cells)]

    def observe(self, t, camera, view, contacts):
        self.expire(t)
        if (
            self.anchor is None
            or np.linalg.norm(self.anchor.origin - view.local.origin) > 20000
        ):
            self.anchor = view.local
            self.samples.clear()
        if len(contacts) < self.limits.min_contacts:
            return False
        pos = self.anchor.ne(view.local.origin)
        origin = pos + view.eye[:2]
        ne = self.anchor.ne(ecef([[c["lat"], c["lon"]] for c in contacts]))
        pieces = triangles(ne, np.array([c["context"] for c in contacts]), self.limits)
        if not pieces:
            return False
        mesh = np.rint(pieces).astype(np.int32)
        low = mesh.min(axis=(0, 1))
        size = mesh.max(axis=(0, 1)) - low + 1
        if max(size) > 2 * self.limits.range_m + 3:
            return False
        mask = np.zeros(tuple(size), np.uint8)
        for tri in mesh - low:
            cv2.fillConvexPoly(mask, tri[:, ::-1].copy(), 1)
        cells = np.argwhere(mask) + low
        if len(cells) < 9:
            return False
        # Repeated frames or co-located cameras cannot multiply the votes.
        if self.samples:
            nearest = min(self.samples, key=lambda s: np.linalg.norm(s.origin - origin))
            if np.linalg.norm(nearest.origin - origin) < self.limits.baseline_m:
                nearest.merge(t, cells)
                return False
        if (
            self.samples
            and self.samples[-1].camera == camera
            and t - self.samples[-1].timestamp < 0.75
        ):
            return False
        self.samples.append(
            Sample(t, camera, origin, cells, np.full(len(cells), t, dtype=float))
        )
        self.samples = self.samples[-64:]
        return True

    def layers(self, center):
        """Render a local map with amber single-view support and repeated support."""
        radius = math.ceil(self.limits.range_m * 1.5)
        votes = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
        low = np.rint(center).astype(int) - radius
        for s in self.samples:
            xy = s.cells - low
            xy = xy[((xy >= 0) & (xy <= 2 * radius)).all(axis=1)]
            votes[xy[:, 0], xy[:, 1]] += 1
        # Trim weak edges around well observed cells as more viewpoints arrive.
        nearby = cv2.dilate(votes, np.ones((11, 11), np.uint8))
        repeated = (votes >= self.limits.min_views) & (votes * 2 >= nearby)
        return low, votes, repeated

    def features(self, low, votes, repeated):
        features = []
        for name, mask in (("candidate", votes > 0), ("multi_view", repeated)):
            if not mask.any():
                continue
            # Expand grid cells before tracing to avoid self-touching rings at
            # diagonal contacts and to retain narrow channels between groups.
            raster = cv2.resize(
                mask.astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST
            )
            raster = cv2.morphologyEx(
                raster,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
            )
            contours, tree = cv2.findContours(
                raster, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            for i, outline in enumerate(contours):
                if tree[0, i, 3] != -1 or cv2.contourArea(outline) < 36:
                    continue
                rings = []
                j = i
                while j != -1:
                    line = contours[j]
                    if len(line) >= 3:
                        if (cv2.contourArea(line, oriented=True) > 0) != (j == i):
                            line = line[::-1]
                        coords = [
                            self.anchor.latlon(low + (xy[::-1] - 1) / 3)[::-1]
                            for xy in line[:, 0]
                        ]
                        rings.append(coords + [coords[0]])
                    j = tree[0, i, 2] if j == i else tree[0, j, 0]
                coverage = np.zeros_like(raster)
                cv2.drawContours(
                    coverage, contours, i, 1, cv2.FILLED, hierarchy=tree, maxLevel=1
                )
                inside = coverage[1::3, 1::3].astype(bool) & mask
                if not inside.any():
                    continue
                center = self.anchor.latlon(low + np.argwhere(inside).mean(0))
                props = dict(
                    kind="fishfarm_candidate",
                    support=name,
                    verified=False,
                    min_views=int(votes[inside].min()),
                    max_views=int(votes[inside].max()),
                    center_lonlat=list(center[::-1]),
                    area_cells_m2=int(inside.sum()),
                )
                features.append(
                    dict(
                        type="Feature",
                        properties=props,
                        geometry=dict(type="Polygon", coordinates=rings),
                    )
                )
        return features
