"""Curvature and aerodynamic load of one sail section, from its shape alone.

A stripe gives the section's camber line and nothing about the wind. Thin
airfoil theory turns a camber line into a lift coefficient and a chordwise load
for any angle of attack; the angle used by default is the section's *ideal*
incidence, the one at which the flow meets the luff smoothly (no suction peak
at the leading edge, telltales streaming on both sides). That is the angle a
trimmer steers and sheets to, so it is a fair guess when no wind is logged;
``alpha_deg`` adds a fixed offset to it.

Everything is per unit span and in chord units, so it is the same for a stripe
measured in pixels or in metres:

* ``kappa_c``: curvature times chord along the camber line (a parabolic arc of
  depth h has kappa_c = 8h at its deepest point);
* ``dcp``: the pressure difference across the cloth, leeward suction plus
  windward pressure, in units of dynamic pressure q, acting along the cloth's
  normal toward leeward;
* ``cl``: section lift coefficient (lift per span = q * chord * cl), at right
  angles to the incoming flow, toward leeward;
* ``x_cp``: where that lift acts, as a fraction of the chord from the luff.

It is potential flow: attached, inviscid and small-camber. Real sections carry
less (cl is typically 10-25% lower) and stall past a few degrees above ideal,
which this does not model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .section import eval_camber_line, fit_camber_line

N_THETA = 400
N_MODES = 8


@dataclass
class SectionLoad:
    alpha_ideal_deg: float  # ideal incidence: flow angle to the chord with no leading-edge suction peak
    alpha_deg: float  # the angle the load is for (ideal + the offset asked for)
    cl: float
    cm_quarter: float  # pitching moment about the quarter chord, nose up +
    x_cp: float  # centre of pressure, chord fraction from the luff
    x: np.ndarray  # chord fractions where the distributions below are given
    camber: np.ndarray  # camber line / chord at x, + to leeward
    kappa_c: np.ndarray  # curvature * chord at x, + where the cloth bulges to leeward
    dcp: np.ndarray  # load across the cloth at x, units of q, + pushes to leeward


def camber_from_points(points: np.ndarray, degree: int = 3) -> tuple[np.ndarray, float]:
    """Camber-line coefficients (chord units, + to the bulge's side) and which side that is.

    ``points`` run luff to leech, in any 2D frame. The side is +1 if the bulge
    is on the left of the luff-to-leech chord (its normal ``(-u_y, u_x)``), else -1.
    """
    p = np.asarray(points, float)
    chord = p[-1] - p[0]
    c = float(np.linalg.norm(chord))
    if c < 1e-9:
        raise ValueError("degenerate section: luff and leech coincide")
    u = chord / c
    n = np.array([-u[1], u[0]])
    t = (p - p[0]) @ u / c
    y = (p - p[0]) @ n / c
    coef = fit_camber_line(t, y, degree)
    yg = eval_camber_line(coef, np.linspace(0, 1, 201))
    side = 1.0 if abs(yg.max()) >= abs(yg.min()) else -1.0
    return coef * side, side


H = 1e-4  # the camber line is a polynomial, so central differences are exact enough, ends included


def _d1(coef, x):
    return (eval_camber_line(coef, x + H) - eval_camber_line(coef, x - H)) / (2 * H)


def _d2(coef, x):
    return (eval_camber_line(coef, x + H) - 2 * eval_camber_line(coef, x) + eval_camber_line(coef, x - H)) / H**2


def section_load(coef: np.ndarray, alpha_deg: float = 0.0, n_out: int = 41) -> SectionLoad:
    """Thin-airfoil load of a camber line ``eval_camber_line(coef, x)``, + camber to leeward.

    ``alpha_deg`` is added to the ideal incidence.
    """
    th = np.linspace(0.0, np.pi, N_THETA)
    x = 0.5 * (1 - np.cos(th))
    slope = _d1(coef, x)
    trap = lambda f: float(np.trapezoid(f, th))
    a_ideal = trap(slope) / np.pi
    alpha = a_ideal + np.radians(alpha_deg)
    A = np.zeros(N_MODES + 1)
    A[0] = alpha - a_ideal
    for k in range(1, N_MODES + 1):
        A[k] = 2.0 / np.pi * trap(slope * np.cos(k * th))
    cl = float(np.pi * (2 * A[0] + A[1]))
    cm = float(np.pi / 4 * (A[2] - A[1]))
    x_cp = 0.25 - cm / cl if abs(cl) > 1e-9 else float("nan")

    xo = np.linspace(0.0, 1.0, n_out)
    tho = np.arccos(np.clip(1 - 2 * xo, -1, 1))
    s = np.sin(tho)
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = np.where(s > 1e-9, A[0] * (1 + np.cos(tho)) / s, 0.0)
    dcp = 4 * (lead + sum(A[k] * np.sin(k * tho) for k in range(1, N_MODES + 1)))
    z = eval_camber_line(coef, xo)
    d1, d2 = _d1(coef, xo), _d2(coef, xo)
    kappa_c = -d2 / (1 + d1**2) ** 1.5  # a bulge to leeward (z'' < 0) curves positive
    return SectionLoad(float(np.degrees(a_ideal)), float(np.degrees(alpha)), cl, cm, float(x_cp),
                       xo, z, kappa_c, dcp)


def load_from_points(points: np.ndarray, alpha_deg: float = 0.0, degree: int = 3) -> tuple[SectionLoad, float]:
    """``section_load`` for a luff-first curve, plus which side of its chord is leeward (see camber_from_points)."""
    coef, side = camber_from_points(points, degree)
    return section_load(coef, alpha_deg), side
