"""Turn named stripe detections into 3D sections and sailmaker metrics.

* :func:`measure_mono` — one camera. Each stripe is assumed to lie in the
  horizontal plane at its configured luff height (the VSPARS assumption), so
  every pixel ray meets exactly one 3D point. Cheap, but a stripe that tilts on
  the flying sail is measured slightly wrong.
* :func:`measure_stereo` — two calibrated cameras. Each stripe is fitted as a
  whole (plane tilt, chord, camber line) to both images at once, so the plane
  is solved rather than assumed and a stripe that does not fly level is
  measured in its true plane.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..geometry import CameraModel
from .detect import StripeDetection, pixel_rays, resample_polyline
from .section import SectionMetrics, section_metrics_3d


@dataclass
class SectionResult:
    metrics: SectionMetrics
    points_boat: np.ndarray  # (N,3) luff -> leech
    detection: StripeDetection
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------- mono

def intersect_z_plane(origin: np.ndarray, dirs: np.ndarray, z: float) -> np.ndarray:
    """Points where rays meet the plane z = const; NaN where they cannot."""
    dz = dirs[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z - origin[2]) / dz
    bad = (np.abs(dz) < 1e-6) | (s <= 0)
    pts = origin + s[:, None] * dirs
    pts[bad] = np.nan
    return pts


def measure_mono(dets: list[StripeDetection], heights: dict[str, float], cam: CameraModel,
                 T_boat_cam: np.ndarray, degree: int = 3) -> list[SectionResult]:
    out = []
    for det in dets:
        if det.name not in heights:
            continue
        o, d = pixel_rays(cam, T_boat_cam, det.points_px)
        pts = intersect_z_plane(o, d, heights[det.name])
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) < 5:
            continue
        m = section_metrics_3d(pts, name=det.name, degree=degree, assume_horizontal=True)
        if m.implausible():
            continue
        # Grazing rays turn small pixel errors into large position errors.
        grazing = float(np.degrees(np.arcsin(np.clip(np.abs(d[:, 2]).min(), 0, 1))))
        out.append(SectionResult(m, pts, det, {"min_ray_elevation_deg": grazing}))
    return out


# ----------------------------------------------------------------- stereo
#
# Triangulating stripe points one by one does not work at sail distances: with
# a deck-sized baseline the depth noise of each point is a sizeable fraction of
# the camber itself, and it lands mostly along the viewing direction, which
# tilts any plane fitted through the points. Instead each stripe is fitted as a
# whole: a camber line in a plane through its luff point on the mast, with the
# plane's tilt, the chord and the camber coefficients chosen to minimise the
# reprojection error in every camera at once. The few parameters average the
# noise over the whole stripe.


@dataclass
class StripeModel:
    luff: np.ndarray  # (3,) boat frame, on the mast
    theta: float  # chord azimuth from +x (twist), radians
    phi: float  # chord elevation (leech above/below the luff), radians
    psi: float  # roll of the camber plane about the chord, radians
    chord: float
    coef: np.ndarray  # camber line coefficients, see section.fit_camber_line

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        ct, st, cp, sp = np.cos(self.theta), np.sin(self.theta), np.cos(self.phi), np.sin(self.phi)
        u = np.array([cp * ct, cp * st, sp])
        v0 = np.array([-st, ct, 0.0])
        w0 = np.cross(u, v0)
        return u, np.cos(self.psi) * v0 + np.sin(self.psi) * w0

    def points(self, t: np.ndarray) -> np.ndarray:
        from .section import eval_camber_line

        u, v = self.axes()
        y = eval_camber_line(self.coef, t)
        return self.luff + self.chord * (t[:, None] * u + y[:, None] * v)

    def vector(self) -> np.ndarray:
        return np.concatenate([[self.theta, self.phi, self.psi, self.chord], self.coef])

    def with_vector(self, x: np.ndarray) -> "StripeModel":
        return StripeModel(self.luff, x[0], x[1], x[2], x[3], np.asarray(x[4:]))


def _point_to_polyline(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    a, b = poly[:-1], poly[1:]
    ab = b - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - closest, axis=-1).min(axis=1)


def init_from_mono(det: StripeDetection, luff_height_m: float, cam: CameraModel, T_boat_cam: np.ndarray,
                   degree: int) -> StripeModel | None:
    """Starting guess: the stripe in the horizontal plane at its luff height.

    The luff point is where the detected luff end meets that plane, not a point
    on the configured mast line, so a bent mast starts out roughly right.
    """
    from .section import fit_camber_line

    o, d = pixel_rays(cam, T_boat_cam, det.points_px)
    pts = intersect_z_plane(o, d, float(luff_height_m))
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 5:
        return None
    luff = pts[0].copy()
    chord_vec = pts[-1] - luff
    chord = float(np.linalg.norm(chord_vec[:2]))
    theta = float(np.arctan2(chord_vec[1], chord_vec[0]))
    m = StripeModel(luff, theta, 0.0, 0.0, chord, np.zeros(degree + 1))
    u, v = m.axes()
    rel = pts - luff
    m.coef = fit_camber_line(np.clip(rel @ u / chord, 0, 1), rel @ v / chord, degree)
    return m


def fit_stripe_model(model: StripeModel, views: list[tuple[CameraModel, np.ndarray, StripeDetection]],
                     fit_plane: bool = True, fit_luff: bool = True,
                     n_samples: int = 40, luff_sigma_m: float | None = None) -> tuple[StripeModel, dict]:
    """Refine a stripe model against its detections in one or more cameras.

    With ``fit_luff`` the luff point may move horizontally, so a bent mast is
    measured rather than assumed straight; its height stays at the configured
    stripe height, which is what anchors the section.

    ``luff_sigma_m`` turns the model's starting luff into a prior: the luff may
    still move, but each ``luff_sigma_m`` of movement costs as much as a pixel
    of misfit. Used to hold the luff near a mast-marker bend curve.
    """
    from scipy.optimize import least_squares

    from .render import project

    tq = np.linspace(0, 1, 120)
    obs = [(cam, T, resample_polyline(det.points_px, n_samples), det.points_px[0], det.points_px[-1])
           for cam, T, det in views]
    n_core = len(model.vector())

    def unpack(x):
        x = np.asarray(x, float).copy()
        if not fit_plane:
            x[1:3] = 0.0
        m = model.with_vector(x[:n_core])
        if fit_luff:
            m.luff = model.luff + np.array([x[n_core], x[n_core + 1], 0.0])
        return m

    def residuals(x):
        m = unpack(x)
        res = []
        for cam, T, pts, luff_px, leech_px in obs:
            uv, z = project(cam, T, m.points(tq))
            if np.any(z <= 0.05):
                res.append(np.full(len(pts) + 4, 1e3))
                continue
            res.append(_point_to_polyline(pts, uv))
            res.append((uv[-1] - leech_px) * 0.5)  # pins the chord length
            res.append((uv[0] - luff_px) * (0.5 if fit_luff else 0.0))  # pins the luff
        if fit_luff and luff_sigma_m:
            res.append(np.asarray(x[n_core:n_core + 2]) / luff_sigma_m)
        return np.concatenate(res)

    x0 = np.concatenate([model.vector(), [0.0, 0.0] if fit_luff else []])
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=600)
    m = unpack(sol.x)
    r = residuals(sol.x)
    return m, {"rms_px": float(np.sqrt(np.mean(r**2))), "nfev": int(sol.nfev),
               "converged": bool(sol.success)}


def measure_stereo(dets_a: list[StripeDetection], dets_b: list[StripeDetection],
                   heights: dict[str, float], mast, cam_a: CameraModel, T_boat_a: np.ndarray,
                   cam_b: CameraModel, T_boat_b: np.ndarray, degree: int = 3,
                   fit_luff: bool = True, mast_curve=None,
                   marker_sigma_m: float | None = None) -> list[SectionResult]:
    """Fit each stripe seen by both cameras; plane tilt and luff position are solved.

    Each result reports where its luff sits relative to the configured straight
    mast (``mast_fwd_m`` forward, ``mast_stbd_m`` to starboard): sampled over
    the stripes, that is the mast bend.

    With ``mast_curve`` (a :class:`~occnet.sail.mast.MastCurve` from mast
    markers) each luff is pinned to the measured bent mast instead, which
    removes two unknowns per stripe and tightens twist and camber.
    """
    by_name = {d.name: d for d in dets_b if d.name}
    out = []
    for da in dets_a:
        db = by_name.get(da.name)
        if db is None or da.name not in heights:
            continue
        m0 = init_from_mono(da, heights[da.name], cam_a, T_boat_a, degree)
        if m0 is None:
            continue
        if mast_curve is not None:
            m0.luff = mast_curve.luff_point(mast, heights[da.name])
        soft = mast_curve is not None and marker_sigma_m is not None
        m, info = fit_stripe_model(m0, [(cam_a, T_boat_a, da), (cam_b, T_boat_b, db)],
                                   fit_plane=True, fit_luff=(fit_luff and mast_curve is None) or soft,
                                   luff_sigma_m=marker_sigma_m if soft else None)
        info["luff_source"] = "markers" if mast_curve is not None else ("fitted" if fit_luff else "straight")
        pts = m.points(np.linspace(0, 1, 101))
        metrics = section_metrics_3d(pts, name=da.name, degree=degree, assume_horizontal=False)
        if metrics.implausible():
            continue
        off = m.luff - mast.point_at(heights[da.name])
        info.update(plane_tilt_deg=_plane_tilt_deg(pts), chord_elevation_deg=float(np.degrees(m.phi)),
                    mast_fwd_m=float(-off[0]), mast_stbd_m=float(off[1]))
        out.append(SectionResult(metrics, pts, da, info))
    return out


def _plane_tilt_deg(pts: np.ndarray) -> float:
    """How far the stripe's best-fit plane is from horizontal."""
    from .section import plane_basis

    _, _, n = plane_basis(pts)
    return float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1))))


# ---------------------------------------------------------------- display

def draw_results(image: np.ndarray, results: list[SectionResult],
                 dets: list[StripeDetection] | None = None, title: str = "") -> np.ndarray:
    """Overlay detections plus a metrics table."""
    img = image.copy()
    for det in dets or []:
        if det.name is None:
            cv2.polylines(img, [np.round(det.points_px).astype(np.int32)], False, (0, 165, 255), 2,
                          cv2.LINE_AA)
    for r in results:
        p = np.round(r.detection.points_px).astype(np.int32)
        cv2.polylines(img, [p], False, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.polylines(img, [p], False, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(p[0]), 6, (0, 200, 255), -1, cv2.LINE_AA)  # luff end
        cv2.putText(img, r.metrics.name, tuple(p[-1] + [6, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, r.metrics.name, tuple(p[-1] + [6, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 1, cv2.LINE_AA)

    rows = [title] if title else []
    rows.append(f"{'stripe':<7}{'h m':>6}{'camber%':>9}{'draft%':>8}{'twist':>7}{'entry':>7}{'exit':>6}")
    for r in sorted(results, key=lambda r: r.metrics.height_m):
        m = r.metrics
        rows.append(f"{m.name:<7}{m.height_m:>6.2f}{m.camber_pct:>9.1f}{m.draft_pct:>8.1f}"
                    f"{m.twist_deg:>7.1f}{m.entry_deg:>7.1f}{m.exit_deg:>6.1f}")
    pad, lh = 10, 24
    box_h = pad * 2 + lh * len(rows)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (600, box_h), (20, 20, 20), -1)
    img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
    for i, row in enumerate(rows):
        cv2.putText(img, row, (pad, pad + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX if i == 0 and title
                    else cv2.FONT_HERSHEY_PLAIN, 0.6 if i == 0 and title else 1.2, (240, 240, 240), 1,
                    cv2.LINE_AA)
    return img
