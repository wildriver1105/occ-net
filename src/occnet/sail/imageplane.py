"""Sail sections read straight off the image, for a camera with no known pose.

The rest of occnet places each stripe in 3D from a calibrated camera pose. A
camera clamped under the boom or on the deck looking up the sail, with the
lens roughly parallel to the stripes, needs none of that: each stripe's plane
is then nearly parallel to the image, so the stripe's image is a scaled copy of
the section, and depth, draft and entry/exit angles can be read in pixels. Twist
is the chord's angle to the image's horizontal, so it carries a fixed zero (set
it against a spar, as with a spreader) and tracks changes exactly. This is how
VSPARS-style and Sailemetry-style tools work; it is accurate as long as the
camera stays put and looks squarely up the sail.

Conventions (image x right, y down):

* luff first: ``luff`` says which side of the image the mast is on;
* twist, entry and exit: the angle of the chord (or of the first / last 5% of
  the stripe) below the image's horizontal, leech-wards, minus ``zero_deg``;
* stripe order: ``first="lower"`` numbers from the lowest stripe in the image
  (the foot, for a camera below the sail), ``"upper"`` from the highest.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .detect import resample_polyline
from .section import section_metrics_2d

N_POINTS = 60
END_FRACTION = 0.05  # entry / exit: the first / last 5% of the stripe


def _wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def _length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


@dataclass
class ImageSection:
    index: int  # 1-based, in the order ``first`` sets
    depth_pct: float  # max depth / chord
    draft_pct: float  # position of max depth along the chord, from the luff (smooth fit)
    draft_x_pct: float  # the same point's position along the image's horizontal (Sailemetry's measure)
    twist_deg: float
    entry_deg: float
    exit_deg: float
    entry_vs_chord_deg: float
    exit_vs_chord_deg: float
    rms_fit_pct: float
    chord_px: float
    points_px: np.ndarray  # (N_POINTS, 2), luff first

    def row(self) -> dict:
        d = asdict(self)
        d.pop("points_px")
        return d


def _image_angle(v: np.ndarray, mirror: float) -> float:
    """Angle of an image vector below the horizontal, pointing leech-wards."""
    return float(np.degrees(np.arctan2(v[1], v[0] * mirror)))


def section_from_curve(pts: np.ndarray, luff: str = "right", zero_deg: float = 0.0,
                       degree: int = 3, index: int = 0) -> ImageSection:
    """Metrics of one stripe curve in pixels, luff end first."""
    p = resample_polyline(np.asarray(pts, float), N_POINTS)
    mirror = -1.0 if luff == "right" else 1.0
    m = section_metrics_2d(p * np.array([1.0, -1.0]), degree=degree)  # y up for the metric's sign
    chord = p[-1] - p[0]
    # The deepest point, unfitted, located along the image's horizontal.
    u = chord / np.linalg.norm(chord)
    off = (p - p[0]) @ np.array([-u[1], u[0]])
    if abs(off.min()) > abs(off.max()):
        off = -off
    i = int(np.argmax(off))
    draft_x = (p[i, 0] - p[0, 0]) / (p[-1, 0] - p[0, 0]) * 100 if abs(chord[0]) > 1e-6 else float("nan")
    k = max(2, int(round(END_FRACTION * (len(p) - 1))))
    twist = _image_angle(chord, mirror)
    return ImageSection(
        index=index, depth_pct=m.camber_pct, draft_pct=m.draft_pct, draft_x_pct=float(draft_x),
        twist_deg=float(_wrap(twist - zero_deg)),
        entry_deg=float(_wrap(_image_angle(p[k] - p[0], mirror) - zero_deg)),
        exit_deg=float(_wrap(_image_angle(p[-1] - p[-1 - k], mirror) - zero_deg)),
        entry_vs_chord_deg=m.entry_deg, exit_vs_chord_deg=m.exit_deg, rms_fit_pct=m.rms_fit_pct,
        chord_px=float(np.linalg.norm(chord)), points_px=p,
    )


def plausible(sec: ImageSection) -> bool:
    """A sail section, not a rope, an arm or the edge of a flare."""
    return (sec.rms_fit_pct <= 3.0 and 0.5 <= sec.depth_pct <= 30.0 and 10.0 <= sec.draft_pct <= 90.0)


def read_image(image: np.ndarray, detector, n_stripes: int, luff: str = "right", first: str = "lower",
               zero_deg: float = 0.0, scale: float = 1.0, min_chord_frac: float = 0.06,
               max_spread_deg: float = 40.0) -> list[ImageSection]:
    """Find up to ``n_stripes`` stripe sections in one image.

    ``scale`` < 1 detects on a reduced copy (stripes are wide in a 20 MP
    photo); points are returned in the full image's pixels. Curves shorter than
    ``min_chord_frac`` of the image width, or not shaped like a sail section,
    are dropped, and so is anything whose chord is more than ``max_spread_deg``
    off the longest one's (a sail's stripes run roughly parallel; a rope or an
    arm in front of the sail does not). The stripes are the longest
    ``n_stripes`` of what is left.
    """
    if luff not in ("left", "right"):
        raise ValueError("luff must be 'left' or 'right'")
    if first not in ("lower", "upper"):
        raise ValueError("first must be 'lower' or 'upper'")
    small = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    secs = []
    for d in detector.detect(small):
        p = d.points_px / scale
        if _length(p) < min_chord_frac * image.shape[1]:
            continue
        if (p[0, 0] < p[-1, 0]) == (luff == "right"):
            p = p[::-1]
        try:
            s = section_from_curve(p, luff, zero_deg)
        except ValueError:
            continue
        if plausible(s):
            secs.append(s)
    secs = sorted(secs, key=lambda s: _length(s.points_px), reverse=True)
    if secs:
        ref = secs[0].twist_deg
        secs = [s for s in secs if abs(_wrap(s.twist_deg - ref)) <= max_spread_deg]
    secs = secs[:n_stripes]
    secs.sort(key=lambda s: s.points_px[:, 1].mean(), reverse=(first == "lower"))
    for i, s in enumerate(secs):
        s.index = i + 1
    return secs


def draw(image: np.ndarray, secs: list[ImageSection]) -> np.ndarray:
    vis = image.copy()
    t = max(2, image.shape[1] // 500)
    for s in secs:
        p = s.points_px.astype(np.int32)
        cv2.polylines(vis, [p], False, (0, 230, 0), t)
        cv2.line(vis, tuple(p[0]), tuple(p[-1]), (255, 160, 0), max(1, t // 2))
        cv2.putText(vis, f"{s.index}: {s.depth_pct:.1f}% @{s.draft_pct:.0f}%  tw {s.twist_deg:.1f}",
                    tuple(p[0] + [10, -10]), cv2.FONT_HERSHEY_SIMPLEX, t * 0.4, (0, 255, 255), t)
    return vis


# ------------------------------------------------------------- Sailemetry

SAILEMETRY_COLUMNS = {"twist_deg": "Twist (deg)", "depth_pct": "Max Depth (%)", "draft_x_pct": "Depth Location (%)",
                      "entry_deg": "Entry Angle (deg)", "exit_deg": "Exit Angle (deg)"}
ANGLES = ("twist_deg", "entry_deg", "exit_deg")


def load_sailemetry(path: str | Path) -> dict[str, list[dict]]:
    """Sailemetry's output CSV: image name -> per stripe {our metric name: value}."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            stripes = []
            k = 1
            while f"Stripe {k} Twist (deg)" in r:
                try:
                    stripes.append({m: float(r[f"Stripe {k} {c}"]) for m, c in SAILEMETRY_COLUMNS.items()})
                except (TypeError, ValueError):
                    stripes.append(None)
                k += 1
            out[r["Image Name"]] = stripes
    return out


def _rolling_median(x: np.ndarray, w: int = 5) -> np.ndarray:
    h = w // 2
    return np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


def compare(ours: dict[str, list[ImageSection]], ref: dict[str, list[dict]], n_stripes: int) -> list[dict]:
    """Per stripe and metric: how our reading agrees with a reference tool's.

    Only frames where we found all ``n_stripes`` count. ``offset`` is the
    median difference (ours - reference): for angles it is the two tools'
    different zeros, for depth and draft a difference in definition. The
    agreement figures are after removing it; ``r_5`` correlates both series
    smoothed over 5 frames, which is what a trimmer would watch.
    """
    names = [n for n in sorted(ours) if n in ref and len(ours[n]) == n_stripes
             and len(ref[n]) >= n_stripes and all(ref[n][:n_stripes])]
    rows = []
    for k in range(n_stripes):
        for m in SAILEMETRY_COLUMNS:
            o = np.array([getattr(ours[n][k], m) for n in names])
            r = np.array([ref[n][k][m] for n in names])
            if len(o) < 3:
                continue
            d = _wrap(o - r) if m in ANGLES else o - r
            off = float(np.nanmedian(d))
            e = d - off
            oc = r + e
            ok = np.isfinite(oc)
            so, sr = _rolling_median(oc[ok]), _rolling_median(r[ok])
            with np.errstate(invalid="ignore", divide="ignore"):
                r5 = float(np.corrcoef(so, sr)[0, 1]) if so.std() > 0 and sr.std() > 0 else float("nan")
            rows.append({"stripe": k + 1, "metric": m, "frames": int(ok.sum()), "offset": off,
                         "median_abs": float(np.nanmedian(np.abs(e))), "p90_abs": float(np.nanpercentile(np.abs(e), 90)),
                         "r_5": r5,
                         "ref_p5": float(np.percentile(r, 5)), "ref_p95": float(np.percentile(r, 95))})
    return rows
