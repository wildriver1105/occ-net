"""Sail section metrics: camber, draft position, entry/exit angles, twist.

A *section* is one draft stripe: an ordered curve from the luff (at the mast)
to the leech. Sailmakers describe it in chord coordinates:

* chord      — straight line from the luff point to the leech point
* camber     — deepest perpendicular distance from the chord, as % of chord
* draft      — where along the chord that deepest point sits, as % from the luff
* entry/exit — angle between the curve and the chord at the luff / leech
* twist      — angle of the chord relative to the boat's centreline

All metrics come from a smooth fit rather than the raw points, so a noisy or
unevenly sampled detection still gives a stable answer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Boat frame used by the whole sail package (metres):
#   origin at the tack (mast at boom height), +x aft along the boat's
#   centreline, +y to starboard, +z up the mast. Right-handed. The boom swings
#   in this frame; a section's twist is its chord angle off the centreline.


@dataclass
class SectionMetrics:
    name: str
    chord_m: float
    camber_pct: float  # max depth / chord * 100
    draft_pct: float  # position of max depth from the luff, % of chord
    entry_deg: float  # curve vs chord at the luff
    exit_deg: float  # curve vs chord at the leech
    twist_deg: float  # chord angle vs boat +x, measured in the horizontal plane
    height_m: float  # mean height of the section
    rms_fit_pct: float  # residual of the smooth fit, % of chord
    n_points: int

    def to_dict(self) -> dict:
        return asdict(self)

    def implausible(self) -> str | None:
        """Why this cannot be a sail section, or None if it could be.

        Deliberately loose: the point is to drop detections that are not sail
        stripes at all (a jacket, a rope, a face), not to judge a trim.
        """
        if not np.isfinite([self.chord_m, self.camber_pct, self.draft_pct, self.twist_deg]).all():
            return "not finite"
        if self.chord_m < 0.2:
            return f"chord {self.chord_m:.2f} m"
        if not 0.5 <= self.camber_pct <= 30:
            return f"camber {self.camber_pct:.0f}%"
        if not 10 <= self.draft_pct <= 90:
            return f"draft {self.draft_pct:.0f}%"
        if abs(self.twist_deg) > 70:
            return f"twist {self.twist_deg:.0f} deg"
        if self.rms_fit_pct > 3:
            return f"not a smooth curve (rms {self.rms_fit_pct:.1f}% of chord)"
        return None


def _basis(t: np.ndarray, degree: int) -> np.ndarray:
    # y(t) = t (1 - t) * (a0 + a1 t + ...): zero at both chord ends by design.
    return np.stack([t * (1 - t) * t**k for k in range(degree + 1)], axis=1)


def fit_camber_line(t: np.ndarray, y: np.ndarray, degree: int = 3) -> np.ndarray:
    """Least-squares coefficients of a camber line pinned to zero at t=0 and t=1."""
    A = _basis(t, degree)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def eval_camber_line(coef: np.ndarray, t: np.ndarray) -> np.ndarray:
    return _basis(t, len(coef) - 1) @ coef


def _slope(coef: np.ndarray, t: float) -> float:
    eps = 1e-4
    a, b = max(t - eps, 0.0), min(t + eps, 1.0)
    ya, yb = eval_camber_line(coef, np.array([a, b]))
    return float((yb - ya) / (b - a))


def section_metrics_2d(points: np.ndarray, name: str = "", height_m: float = 0.0,
                       twist_deg: float = 0.0, degree: int = 3) -> SectionMetrics:
    """Metrics for an ordered luff->leech curve already flattened into its plane.

    ``points`` is (N, 2) in metres. The chord runs from the first to the last
    point, so the caller must order them luff first.
    """
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 5:
        raise ValueError(f"need at least 5 points for a section, got {len(p)}")
    luff, leech = p[0], p[-1]
    chord_vec = leech - luff
    chord = float(np.linalg.norm(chord_vec))
    if chord < 1e-6:
        raise ValueError("degenerate section: luff and leech coincide")
    u = chord_vec / chord
    n = np.array([-u[1], u[0]])
    rel = p - luff
    t = rel @ u / chord
    y = rel @ n / chord

    coef = fit_camber_line(t, y, degree)
    # Flip so camber is reported positive whichever side the sail is on.
    grid = np.linspace(0, 1, 1001)
    yg = eval_camber_line(coef, grid)
    sign = 1.0 if abs(yg.max()) >= abs(yg.min()) else -1.0
    yg *= sign
    i = int(np.argmax(yg))
    resid = y * sign - eval_camber_line(coef, t) * sign

    return SectionMetrics(
        name=name,
        chord_m=chord,
        camber_pct=float(yg[i] * 100),
        draft_pct=float(grid[i] * 100),
        entry_deg=float(np.degrees(np.arctan(sign * _slope(coef, 0.0)))),
        exit_deg=float(np.degrees(np.arctan(-sign * _slope(coef, 1.0)))),
        twist_deg=twist_deg,
        height_m=height_m,
        rms_fit_pct=float(np.sqrt(np.mean(resid**2)) * 100),
        n_points=len(p),
    )


def chord_twist_deg(luff: np.ndarray, leech: np.ndarray) -> float:
    """Chord angle relative to boat +x (aft), in the horizontal plane.

    Positive means the leech sits to starboard of the boom line.
    """
    d = np.asarray(leech, float) - np.asarray(luff, float)
    return float(np.degrees(np.arctan2(d[1], d[0])))


def plane_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best-fit plane through 3D points: (centroid, in-plane axes 2x3, normal)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c)
    return c, vt[:2], vt[2]


def section_metrics_3d(points: np.ndarray, name: str = "", degree: int = 3,
                       assume_horizontal: bool = False) -> SectionMetrics:
    """Metrics for an ordered luff->leech curve of 3D points in the boat frame.

    With ``assume_horizontal`` the section is flattened onto z = const (the
    single-camera VSPARS assumption). Otherwise it is flattened onto its own
    best-fit plane, so a stripe that is not horizontal on the flying sail is
    still measured in its true plane.
    """
    p = np.asarray(points, dtype=np.float64)
    if assume_horizontal:
        flat = p[:, :2]
    else:
        c, axes, _ = plane_basis(p)
        # Orient the in-plane axes so the result does not depend on SVD signs:
        # first axis along the chord, second axis toward +y in the boat frame.
        chord = p[-1] - p[0]
        a0 = chord - (chord @ np.cross(*axes)) * np.cross(*axes)
        a0 /= np.linalg.norm(a0)
        normal = np.cross(*axes)
        a1 = np.cross(normal, a0)
        if a1[1] < 0:
            a1 = -a1
        flat = np.stack([(p - c) @ a0, (p - c) @ a1], axis=1)
    return section_metrics_2d(
        flat, name=name, height_m=float(p[:, 2].mean()),
        twist_deg=chord_twist_deg(p[0], p[-1]), degree=degree,
    )
