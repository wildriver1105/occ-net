"""Mast bend from targets on the mast: coloured tape bands or ArUco markers.

Stripes only sample the mast where they meet the luff. Targets on the mast
itself give a denser, independent bend curve, and the stereo stripe fit can
then pin each luff to that curve instead of solving for it, which buys back the
twist precision that a free luff costs.

Two kinds of target, neither of them special hardware:

* **band** — coloured tape wrapped once round the mast. A cylinder looks the
  same from every side, so it is visible from a deck camera looking up, and the
  middle of its silhouette across the mast is the mast axis, so no offset
  correction is needed. Bands carry no ID; they are told apart by height, like
  stripes. This is the practical choice for a mast seen from below.
* **aruco** — printed square markers. Each has an ID and four sub-pixel
  corners, but a flat marker seen edge-on is unreadable, so it must sit on a
  small plate angled toward the camera. Its centre is on the mast surface, so
  the axis is recovered by stepping back one mast radius along the marker's
  normal.

Every target is placed by the same rule as a single-camera stripe: it sits at a
known height up the mast, so its pixel ray (or rays, with two cameras) fixes
its horizontal position. That position minus the straight mast line is the
bend at that height.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..geometry import CameraModel
from .model import MastLine

ARUCO_DICTS = {
    "4x4_50": cv2.aruco.DICT_4X4_50,
    "5x5_100": cv2.aruco.DICT_5X5_100,
    "6x6_250": cv2.aruco.DICT_6X6_250,
}


@dataclass
class MarkerSpec:
    id: int
    height_m: float  # centre of the target, up the mast from the tack

    def to_dict(self) -> dict:
        return {"id": self.id, "height_m": self.height_m}

    @classmethod
    def from_dict(cls, d: dict) -> "MarkerSpec":
        return cls(id=int(d["id"]), height_m=float(d["height_m"]))


@dataclass
class MastMarkers:
    kind: str = "band"  # band | aruco
    markers: list[MarkerSpec] = field(default_factory=list)
    color: str = "yellow"  # band colour; pick one the stripes do not use
    width_m: float = 0.05  # band width along the mast
    dictionary: str = "4x4_50"
    size_m: float = 0.12  # ArUco side length
    mast_radius_m: float = 0.045
    # Where the luff (the sail's track) sits relative to the mast axis, boat x/y.
    # Bend moves both together, so this only links the two straight lines.
    luff_from_axis_m: list[float] = field(default_factory=lambda: [0.06, 0.0])

    @property
    def enabled(self) -> bool:
        return bool(self.markers)

    def axis_line(self, luff: MastLine) -> MastLine:
        off = np.array([self.luff_from_axis_m[0], self.luff_from_axis_m[1], 0.0])
        return MastLine(base=luff.base - off, top=luff.top - off)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "markers": [m.to_dict() for m in self.markers], "color": self.color,
                "width_m": self.width_m, "dictionary": self.dictionary, "size_m": self.size_m,
                "mast_radius_m": self.mast_radius_m, "luff_from_axis_m": list(self.luff_from_axis_m)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "MastMarkers":
        d = d or {}
        return cls(
            kind=d.get("kind", "band"),
            markers=[MarkerSpec.from_dict(m) for m in d.get("markers", [])],
            color=d.get("color", "yellow"),
            width_m=float(d.get("width_m", 0.05)),
            dictionary=d.get("dictionary", "4x4_50"),
            size_m=float(d.get("size_m", 0.12)),
            mast_radius_m=float(d.get("mast_radius_m", 0.045)),
            luff_from_axis_m=[float(v) for v in d.get("luff_from_axis_m", [0.06, 0.0])],
        )


@dataclass
class MarkerObs:
    id: int
    height_m: float
    center_px: np.ndarray  # (2,) pixel of the point to locate
    on_axis: bool  # True if center_px already images the mast axis (bands)
    normal_boat: np.ndarray | None = None  # ArUco face normal from PnP
    corners_px: np.ndarray | None = None
    normal_reliable: bool = False  # see orientation_reliable()


@dataclass
class MastPoint:
    id: int
    height_m: float
    axis: np.ndarray  # (3,) mast axis point, boat frame
    offset: np.ndarray  # (2,) axis minus the straight axis line, boat x/y
    rms_px: float
    n_views: int
    # ArUco only, and only when the pose is trustworthy: which way the marker
    # faces. Azimuth is from boat +x toward +y; elevation is above horizontal.
    face_azimuth_deg: float | None = None
    face_elevation_deg: float | None = None

    @property
    def fwd_m(self) -> float:
        return float(-self.offset[0])

    @property
    def stbd_m(self) -> float:
        return float(self.offset[1])


# ---------------------------------------------------------------- detection

MIN_SIDE_PX = 40.0
MIN_OBLIQUITY_DEG = 15.0


def orientation_reliable(corners_px: np.ndarray, normal_boat: np.ndarray, view_dir_boat: np.ndarray) -> bool:
    """Whether a square marker's PnP orientation can be trusted.

    Orientation comes from how the square's perspective distorts it. Seen
    head-on, small rotations barely change the image (the change is second
    order), so the pose is ambiguous and errors of 5-30 degrees are normal.
    Seen at an angle and large enough in the image, it is good to ~1 degree.
    Measured on synthetic markers: 25 cm marker at 2.7-5 m, 25-50 degrees
    oblique, 0.1-2.6 degree error; head-on, 5-27 degrees.
    """
    side = float(np.mean(np.linalg.norm(np.roll(corners_px, -1, axis=0) - corners_px, axis=1)))
    obliq = float(np.degrees(np.arccos(np.clip(abs(normal_boat @ view_dir_boat), 0, 1))))
    return side >= MIN_SIDE_PX and obliq >= MIN_OBLIQUITY_DEG


def detect_aruco(image: np.ndarray, spec: MastMarkers, cam: CameraModel, T_boat_cam: np.ndarray) -> list[MarkerObs]:
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[spec.dictionary])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(image)
    if ids is None:
        return []
    heights = {m.id: m.height_m for m in spec.markers}
    s = spec.size_m / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
    out = []
    for c, i in zip(corners, ids.ravel()):
        if int(i) not in heights:
            continue
        c = c.reshape(4, 2).astype(np.float64)
        normal, reliable = None, False
        ok, rvec, tvec = cv2.solvePnP(obj, c, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            n_cam = cv2.Rodrigues(rvec)[0][:, 2]
            n = T_boat_cam[:3, :3] @ n_cam
            normal = n / np.linalg.norm(n)
            view = -(T_boat_cam[:3, :3] @ tvec.ravel())  # marker -> camera
            view /= np.linalg.norm(view)
            if normal @ view < 0:
                normal = -normal  # face normal points toward the camera
            reliable = orientation_reliable(c, normal, view)
        out.append(MarkerObs(int(i), heights[int(i)], c.mean(axis=0), on_axis=False,
                             normal_boat=normal, corners_px=c, normal_reliable=reliable))
    return out


def detect_bands(image: np.ndarray, spec: MastMarkers, cam: CameraModel, T_boat_cam: np.ndarray,
                 luff: MastLine) -> list[MarkerObs]:
    """Find tape bands on the mast and name them by height."""
    from scipy.optimize import linear_sum_assignment

    from .detect import ColorStripeDetector, _ray_line_closest, pixel_rays, ring_extent_m, size_ok
    from .render import project

    axis = spec.axis_line(luff)
    zs = np.linspace(axis.base[2] - 1.0, axis.top[2], 400)
    mpx, mz = project(cam, T_boat_cam, np.stack([axis.point_at(z) for z in zs]))
    front = mz > 0.05
    mpx = mpx[front]
    if len(mpx) < 2:
        return []

    mask = ColorStripeDetector([spec.color]).mask(image, spec.color)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cands = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 6:
            continue
        ys, xs = np.nonzero(labels == k)
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        c = pts.mean(axis=0)
        j = int(np.argmin(np.linalg.norm(mpx - c, axis=1)))
        if np.linalg.norm(mpx[j] - c) > 6 * max(3.0, np.sqrt(stats[k, cv2.CC_STAT_AREA])):
            continue  # not on the mast
        a, b = mpx[max(j - 1, 0)], mpx[min(j + 1, len(mpx) - 1)]
        along = (b - a) / (np.linalg.norm(b - a) + 1e-12)
        across = np.array([-along[1], along[0]])
        # Middle of the silhouette across the mast is the axis; along the mast
        # the centroid is fine (the band is symmetric about its height).
        pa, pc = (pts - c) @ along, (pts - c) @ across
        centre = c + along * pa.mean() + across * (pc.min() + pc.max()) / 2
        o, d = pixel_rays(cam, T_boat_cam, centre[None])
        on_axis, gap = _ray_line_closest(o, d[0], axis.base, axis.top - axis.base)
        if gap > 0.25:  # tape on the mast images the mast; a yellow jacket does not
            continue
        depth = float(np.linalg.norm(on_axis - np.asarray(o, float).reshape(3)))
        along_m = ring_extent_m(spec.width_m, 2 * spec.mast_radius_m, d[0], axis.top - axis.base)
        if not (size_ok(pa.max() - pa.min(), along_m, depth, cam.fx)
                and size_ok(pc.max() - pc.min(), 2 * spec.mast_radius_m, depth, cam.fx)):
            continue  # right colour, right place, wrong size: not a band on this mast
        cands.append((centre, float(on_axis[2])))
    if not cands:
        return []
    hs = np.array([m.height_m for m in spec.markers])
    cost = np.abs(np.array([h for _, h in cands])[:, None] - hs[None, :])
    gap = np.diff(np.sort(hs)).min() if len(hs) > 1 else 1.0
    rows, cols = linear_sum_assignment(cost)
    out = []
    for r, c in zip(rows, cols):
        if cost[r, c] <= max(0.3, 0.45 * gap):
            m = spec.markers[c]
            out.append(MarkerObs(m.id, m.height_m, cands[r][0], on_axis=True))
    return out


def detect_markers(image, spec: MastMarkers, cam, T_boat_cam, luff: MastLine) -> list[MarkerObs]:
    if not spec.enabled:
        return []
    if spec.kind == "aruco":
        return detect_aruco(image, spec, cam, T_boat_cam)
    if spec.kind == "band":
        return detect_bands(image, spec, cam, T_boat_cam, luff)
    raise ValueError(f"unknown mast marker kind {spec.kind!r}; use 'band' or 'aruco'")


# ----------------------------------------------------------------- location

def locate_markers(views: list[tuple[CameraModel, np.ndarray, list[MarkerObs]]], spec: MastMarkers,
                   luff: MastLine) -> list[MastPoint]:
    """Mast axis point for every marker seen in at least one view.

    The height is known, so each marker has two unknowns (x, y), solved by
    least-squares reprojection over all views that saw it.
    """
    from scipy.optimize import least_squares

    from .detect import pixel_rays
    from .measure import intersect_z_plane
    from .render import project

    axis = spec.axis_line(luff)
    seen: dict[int, list] = {}
    for cam, T, obs in views:
        for o in obs:
            seen.setdefault(o.id, []).append((cam, T, o))
    out = []
    for mid, items in sorted(seen.items()):
        h = items[0][2].height_m
        cam0, T0, o0 = items[0]
        origin, d = pixel_rays(cam0, T0, o0.center_px[None])
        p0 = intersect_z_plane(origin, d, h)[0]
        if not np.all(np.isfinite(p0)):
            continue

        def resid(xy):
            p = np.array([[xy[0], xy[1], h]])
            r = []
            for cam, T, o in items:
                uv, z = project(cam, T, p)
                r.append((uv[0] - o.center_px) if z[0] > 0.05 else np.array([1e3, 1e3]))
            return np.concatenate(r)

        sol = least_squares(resid, p0[:2], loss="soft_l1", f_scale=1.0)
        point = np.array([sol.x[0], sol.x[1], h])
        az = el = None
        if not items[0][2].on_axis:
            # The marker sits on the mast surface; step back one radius to the
            # axis. Use its own normal when the pose is trustworthy, otherwise
            # assume it was aimed at the camera, as markers for a deck camera are.
            good = [o.normal_boat for _, _, o in items if o.normal_reliable]
            if good:
                n = np.mean(good, axis=0)
                n /= np.linalg.norm(n)
                az = float(np.degrees(np.arctan2(n[1], n[0])))
                el = float(np.degrees(np.arcsin(np.clip(n[2], -1, 1))))
            else:
                n = items[0][1][:3, 3] - point
            n_h = np.array([n[0], n[1], 0.0])
            if np.linalg.norm(n_h) > 1e-6:
                point = point - spec.mast_radius_m * n_h / np.linalg.norm(n_h)
        offset = (point - axis.point_at(h))[:2]
        out.append(MastPoint(mid, h, point, offset, float(np.sqrt(np.mean(resid(sol.x) ** 2))), len(items),
                             face_azimuth_deg=az, face_elevation_deg=el))
    return out


@dataclass
class MastCurve:
    """Smooth mast bend: axis offset from the straight line as a function of height.

    Anchored to zero at the tack (the mast is held at the gooseneck), with a
    polynomial through the marker offsets: quadratic, or cubic from five
    markers up. A cubic through four points would interpolate the noise.
    """

    coef_x: np.ndarray
    coef_y: np.ndarray
    heights: np.ndarray
    luff_from_axis: np.ndarray

    @classmethod
    def fit(cls, points: list[MastPoint], spec: MastMarkers, anchor_weight: float = 3.0) -> "MastCurve | None":
        if len(points) < 2:
            return None
        z = np.array([0.0] + [p.height_m for p in points])
        w = np.array([anchor_weight] + [1.0] * len(points))
        dx = np.array([0.0] + [p.offset[0] for p in points])
        dy = np.array([0.0] + [p.offset[1] for p in points])
        deg = 3 if len(points) >= 5 else min(2, len(points))
        return cls(np.polyfit(z, dx, deg, w=w), np.polyfit(z, dy, deg, w=w), z[1:],
                   np.array(spec.luff_from_axis_m, float))

    def offset(self, z: float) -> np.ndarray:
        return np.array([np.polyval(self.coef_x, z), np.polyval(self.coef_y, z)])

    def luff_point(self, luff: MastLine, z: float) -> np.ndarray:
        """Where the luff sits at height ``z`` on the bent mast."""
        p = luff.point_at(z).copy()
        p[:2] += self.offset(z)
        return p

    def max_bend(self, z_top: float) -> dict:
        """Largest deflection from the chord between the tack and ``z_top``.

        This is the number riggers call mast bend: how far the middle of the
        mast sits forward (or sideways) of a straight line from its ends.
        """
        zs = np.linspace(0, z_top, 200)
        off = np.stack([self.offset(z) for z in zs])
        chord = off[0] + (off[-1] - off[0]) * (zs / z_top)[:, None]
        dev = off - chord
        i = int(np.argmax(np.abs(dev[:, 0])))
        j = int(np.argmax(np.abs(dev[:, 1])))
        return {"fwd_m": float(-dev[i, 0]), "fwd_at_m": float(zs[i]),
                "stbd_m": float(dev[j, 1]), "stbd_at_m": float(zs[j]),
                "top_fwd_m": float(-off[-1, 0]), "top_stbd_m": float(off[-1, 1])}
