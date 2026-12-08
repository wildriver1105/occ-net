"""Boom angle (how far the boom is eased) and lift, from a tape band on the boom.

The boom pivots at the gooseneck, so a band a known distance along it lies on
a sphere of that radius around the gooseneck. One camera's pixel ray meets that
sphere in one useful point, which gives both the angle off the centreline and
the lift above horizontal; there is no need to assume the boom is level. With
two cameras the band is triangulated instead, and the sphere only checks the
configured distance.

The camera must be fixed to the hull: the angle is measured in the boat frame.
A camera on the boom swings with it and cannot see it move.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..geometry import CameraModel


@dataclass
class BoomTarget:
    # Distance from the gooseneck pivot to the middle of the band, along the
    # boom. 0 turns boom measurement off. Put it near the boom end, where the
    # angle is best resolved, but inboard of the mainsheet blocks.
    distance_m: float = 0.0
    color: str = "orange"  # a colour no stripe or mast band uses
    width_m: float = 0.05
    gooseneck: list[float] = field(default_factory=lambda: [0.0, 0.0, -0.08])
    diameter_m: float = 0.1  # the boom's depth at the band (with the band, the blob's expected size)

    @property
    def enabled(self) -> bool:
        return self.distance_m > 0

    def to_dict(self) -> dict:
        return {"distance_m": self.distance_m, "color": self.color, "width_m": self.width_m,
                "gooseneck": list(self.gooseneck), "diameter_m": self.diameter_m}

    @classmethod
    def from_dict(cls, d: dict | None) -> "BoomTarget":
        d = d or {}
        return cls(distance_m=float(d.get("distance_m", 0.0)), color=d.get("color", "orange"),
                   width_m=float(d.get("width_m", 0.05)),
                   gooseneck=[float(v) for v in d.get("gooseneck", [0.0, 0.0, -0.08])],
                   diameter_m=float(d.get("diameter_m", 0.1)))


@dataclass
class BoomResult:
    angle_deg: float  # off the centreline, + = boom to starboard
    lift_deg: float  # above horizontal, + = boom end up
    point: np.ndarray  # band centre, boat frame
    distance_m: float  # measured gooseneck-to-band distance (stereo); config value (mono)
    n_views: int
    gap_m: float = 0.0  # stereo: closest distance between the two rays

    def to_dict(self) -> dict:
        return {"boom_angle_deg": self.angle_deg, "boom_lift_deg": self.lift_deg,
                "boom_distance_m": self.distance_m, "boom_views": self.n_views}


def _candidates(image: np.ndarray, target: BoomTarget) -> list[tuple[np.ndarray, float, tuple]]:
    """Centres of blobs in the band colour (the middle of each blob's extent), area, sides.

    The middle of a band's silhouette across a round spar images the spar's
    axis, whichever side it is seen from; a plain centroid would be biased
    toward the lit, visible half.
    """
    from .detect import ColorStripeDetector

    mask = ColorStripeDetector([target.color]).mask(image, target.color)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        area = float(stats[k, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        ys, xs = np.nonzero(labels == k)
        (cx, cy), (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        out.append((np.array([cx, cy], float), area, (min(w, h) + 1, max(w, h) + 1)))
    return out


def _ray_sphere(o: np.ndarray, d: np.ndarray, c: np.ndarray, r: float) -> list[np.ndarray]:
    oc = o - c
    b = float(d @ oc)
    disc = b * b - (float(oc @ oc) - r * r)
    if disc < 0:
        return []
    s = np.sqrt(disc)
    return [o + t * d for t in (-b - s, -b + s) if t > 0.05]


def _two_rays(oa, da, ob, db):
    """Closest points on two rays (unit directions), and their ray parameters."""
    w0 = oa - ob
    b, dd, e = da @ db, da @ w0, db @ w0
    den = 1 - b * b
    if den < 1e-9:
        return None
    s = (b * e - dd) / den
    t = (e - b * dd) / den
    return oa + s * da, ob + t * db, s, t


def _sized(o: np.ndarray, p: np.ndarray, sides: tuple, target: BoomTarget, f_px: float) -> bool:
    """A band round the boom: the boom's depth across, and along it the band's width,
    lengthened toward the boom's depth when seen along the boom."""
    from .detect import ring_extent_m, size_ok

    depth = float(np.linalg.norm(p - o))
    along = ring_extent_m(target.width_m, target.diameter_m, p - o, p - np.asarray(target.gooseneck, float))
    small, big = sorted((along, target.diameter_m))
    return size_ok(sides[0], small, depth, f_px) and size_ok(sides[1], big, depth, f_px)


def _result(point: np.ndarray, g: np.ndarray, n_views: int, gap: float = 0.0) -> BoomResult:
    v = point - g
    return BoomResult(float(np.degrees(np.arctan2(v[1], v[0]))),
                      float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
                      point, float(np.linalg.norm(v)), n_views, gap)


MAX_LIFT_DEG = 25.0  # a boom pointing further up or down than this is not the boom


def measure_boom(images: list[np.ndarray], views: list[tuple[CameraModel, np.ndarray]],
                 target: BoomTarget) -> BoomResult | None:
    """Boom angle and lift from one view (ray ∩ sphere) or two (triangulation)."""
    from .detect import pixel_rays

    if not target.enabled:
        return None
    g = np.asarray(target.gooseneck, float)
    rays = []
    for img, (cam, T) in zip(images, views):
        cands = []
        for c, area, sides in _candidates(img, target):
            o, d = pixel_rays(cam, T, c[None])
            cands.append((np.asarray(o, float).reshape(3), d[0] / np.linalg.norm(d[0]), area, sides, cam.fx))
        rays.append(cands)

    if len(rays) >= 2 and rays[0] and rays[1]:
        best = None
        for oa, da, aa, sa, fa in rays[0]:
            for ob, db, ab, sb, fb in rays[1]:
                hit = _two_rays(oa, da, ob, db)
                if hit is None or hit[2] <= 0.05 or hit[3] <= 0.05:
                    continue
                pa, pb = hit[0], hit[1]
                p = (pa + pb) / 2
                if not (_sized(oa, p, sa, target, fa) and _sized(ob, p, sb, target, fb)):
                    continue
                r = _result(p, g, 2, float(np.linalg.norm(pa - pb)))
                if abs(r.lift_deg) > MAX_LIFT_DEG or abs(r.distance_m - target.distance_m) > 0.5:
                    continue
                score = r.gap_m + 0.1 * abs(r.distance_m - target.distance_m) - 1e-4 * (aa + ab)
                if best is None or score < best[0]:
                    best = (score, r)
        if best is not None:
            return best[1]

    # One view: the band lies on a sphere of radius distance_m round the gooseneck.
    best = None
    for cands in rays:
        for o, d, area, sides, f in cands:
            for p in _ray_sphere(o, d, g, target.distance_m):
                r = _result(p, g, 1)
                if abs(r.lift_deg) > MAX_LIFT_DEG or not _sized(o, p, sides, target, f):
                    continue
                score = abs(r.lift_deg) - 1e-3 * area
                if best is None or score < best[0]:
                    best = (score, r)
        if best is not None:
            return best[1]
    return None
