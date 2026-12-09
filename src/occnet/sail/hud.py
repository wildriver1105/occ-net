"""Video of image-plane readings: curvature, load and lift drawn on each frame.

Each frame shows the photo with every stripe coloured by its curvature
(``kappa * chord``), the thin-airfoil load across the cloth as arrows normal to
it (pointing to leeward, length proportional to the pressure difference), the
section's lift as one arrow from its centre of pressure (length proportional to
lift per unit span, ``cl * chord``) and the incoming flow at the luff. A panel
beside it gives the numbers, the curvature and load along the chord, and how
lift and twist have moved over the last frames. See ``airfoil.py`` for what the
load model assumes.
"""

from __future__ import annotations

import shutil
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .airfoil import SectionLoad, load_from_points
from .imageplane import ImageSection

FRAME_H = 1080
FRAME_W = 1920
PANEL_MIN_W = 560
KAPPA_MAX = 2.0  # colour scale top for kappa * chord
LOAD_SCALE = 0.07  # arrow length per unit dCp, in chords
LIFT_SCALE = 0.30  # lift arrow length per unit cl, in chords
HISTORY = 90
STRIPE_BGR = [(60, 200, 255), (110, 240, 110), (255, 170, 70), (220, 120, 255), (200, 200, 200)]
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DARK = (245, 245, 245), (150, 150, 150), (28, 28, 30)


@dataclass
class StripeLoad:
    section: ImageSection
    load: SectionLoad
    side: float  # which side of the chord is leeward, see airfoil.camber_from_points


def stripe_loads(secs: list[ImageSection], alpha_deg: float = 0.0) -> list[StripeLoad]:
    out = []
    for s in secs:
        load, side = load_from_points(s.points_px, alpha_deg)
        out.append(StripeLoad(s, load, side))
    return out


def stripe_color(index: int) -> tuple[int, int, int]:
    return STRIPE_BGR[(index - 1) % len(STRIPE_BGR)]


def _kappa_bgr(k: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(k, float) / KAPPA_MAX, 0, 1)
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    return lut[(v * 255).astype(int)]


def _arrow(img, a, b, color, thick, tip=0.25, outline=True):
    a, b = tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b)
    if outline:
        cv2.arrowedLine(img, a, b, (0, 0, 0), thick + 3, cv2.LINE_AA, tipLength=tip)
    cv2.arrowedLine(img, a, b, color, thick, cv2.LINE_AA, tipLength=tip)


def _text(img, s, org, scale=0.55, color=WHITE, thick=1, outline=True):
    # The outline is the same text shifted, not a thicker stroke: a thicker
    # stroke can lay glyphs out wider and leave a ghost after the string.
    x, y = (int(v) for v in org)
    if outline:
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            cv2.putText(img, s, (x + dx, y + dy), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def _ptext(img, s, org, scale=0.55, color=WHITE, thick=1):
    """Text on the dark panel: no outline needed."""
    _text(img, s, org, scale, color, thick, outline=False)


def draw_stripe(img: np.ndarray, sl: StripeLoad, k: float) -> None:
    """One stripe on an image already scaled by ``k`` from the one it was read on."""
    L, s = sl.load, sl.section
    p = s.points_px * k
    p0, p1 = p[0], p[-1]
    c = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / c
    nl = sl.side * np.array([-u[1], u[0]])  # leeward normal of the chord
    t = np.clip((p - p0) @ u / c, 0, 1)
    thick = max(3, int(c / 90))

    # Curvature along the measured curve.
    col = _kappa_bgr(np.interp(t, L.x, L.kappa_c))
    cv2.polylines(img, [p.astype(np.int32)], False, (0, 0, 0), thick + 4, cv2.LINE_AA)
    for i in range(len(p) - 1):
        cv2.line(img, tuple(p[i].astype(int)), tuple(p[i + 1].astype(int)), tuple(int(v) for v in col[i]),
                 thick, cv2.LINE_AA)
    cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), stripe_color(s.index), 1, cv2.LINE_AA)

    # Load across the cloth, along the fitted camber line.
    d1 = np.gradient(L.camber, L.x)
    for i in range(2, len(L.x) - 1, 3):
        base = p0 + c * (L.x[i] * u + L.camber[i] * nl)
        nrm = nl - d1[i] * u
        nrm /= np.linalg.norm(nrm)
        tip = base + nrm * L.dcp[i] * LOAD_SCALE * c
        if L.dcp[i] > 0.02:
            _arrow(img, base, tip, (255, 255, 255), max(1, thick // 2), tip=0.3, outline=False)

    # Lift from the centre of pressure, and the flow coming in at the luff.
    a = np.radians(L.alpha_deg)
    flow = np.cos(a) * u + np.sin(a) * nl
    lift = -np.sin(a) * u + np.cos(a) * nl
    xc = float(np.clip(L.x_cp, 0, 1))
    cp = p0 + c * (xc * u + np.interp(xc, L.x, L.camber) * nl)
    _arrow(img, cp, cp + lift * L.cl * LIFT_SCALE * c, stripe_color(s.index), thick + 2, tip=0.2)
    _arrow(img, p0 - flow * 0.22 * c, p0 - flow * 0.02 * c, (255, 255, 0), max(2, thick - 1), tip=0.3)
    _text(img, f"{s.index}", p0 + np.array([8, -12]), 0.9, stripe_color(s.index), 2)
    lab = cp + lift * L.cl * LIFT_SCALE * c + nl * 12
    _text(img, f"Cl {L.cl:.2f}", lab, 0.6, WHITE, 2)


def _colorbar(img, x, y, w, h):
    bar = _kappa_bgr(np.linspace(0, KAPPA_MAX, w))[None, :, :].repeat(h, 0)
    img[y:y + h, x:x + w] = bar
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)
    _text(img, "curvature k*c", (x, y - 6), 0.45)
    _text(img, "0", (x - 4, y + h + 16), 0.45)
    _text(img, f"{KAPPA_MAX:g}", (x + w - 10, y + h + 16), 0.45)


def _plot(img, box, series, xr, yr, title, xlabel, zero=False):
    """Line plot in ``box`` = (x, y, w, h); series = [(xs, ys, bgr)]."""
    x0, y0, w, h = box
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (70, 70, 74), 1)
    _ptext(img, title, (x0, y0 - 7), 0.48)
    _ptext(img, f"{yr[1]:g}", (x0 + 3, y0 + 14), 0.38, GREY)
    _ptext(img, f"{yr[0]:g}", (x0 + 3, y0 + h - 4), 0.38, GREY)
    _ptext(img, xlabel, (x0 + w - 8 * len(xlabel) - 4, y0 + h + 15), 0.38, GREY)

    def px(xs, ys):
        X = x0 + (np.asarray(xs, float) - xr[0]) / (xr[1] - xr[0]) * w
        Y = y0 + h - (np.clip(ys, *yr) - yr[0]) / (yr[1] - yr[0]) * h
        return np.stack([X, Y], 1)

    if zero and yr[0] < 0 < yr[1]:
        z = px([xr[0], xr[1]], [0, 0]).astype(int)
        cv2.line(img, tuple(z[0]), tuple(z[1]), (70, 70, 74), 1)
    for xs, ys, col in series:
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        ok = np.isfinite(ys)
        # One polyline per run of values: a missing frame is a gap, not a jump.
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 2:
                cv2.polylines(img, [px(xs[a:b], ys[a:b]).astype(np.int32)], False, col, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, tuple(px(xs[a:b], ys[a:b])[0].astype(int)), 2, col, -1, cv2.LINE_AA)


class Hud:
    """Builds the video frames; keeps the recent history for the time plots."""

    def __init__(self, n_stripes: int, alpha_deg: float = 0.0):
        self.k = n_stripes
        self.alpha = alpha_deg
        self.hist = deque(maxlen=HISTORY)  # per frame: {index: (cl, twist)}

    def frame(self, image: np.ndarray, loads: list[StripeLoad], name: str, i: int, n: int, ms: float) -> np.ndarray:
        k = FRAME_H / image.shape[0]
        w = int(round(image.shape[1] * k))
        if FRAME_W - w < PANEL_MIN_W:
            w = FRAME_W - PANEL_MIN_W
            k = w / image.shape[1]
        h = int(round(image.shape[0] * k))
        pic = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        for sl in loads:
            draw_stripe(pic, sl, k)
        _colorbar(pic, 20, 40, 220, 14)
        _text(pic, "arrows: white = load across cloth, colour = lift, cyan = flow in", (20, h - 18), 0.5)
        out = np.full((FRAME_H, FRAME_W, 3), DARK, np.uint8)
        out[(FRAME_H - h) // 2:(FRAME_H - h) // 2 + h, :w] = pic
        # Only frames with every stripe go in the history: with fewer, the
        # numbering is by position among those found and may be off by one.
        self.hist.append({sl.section.index: (sl.load.cl, sl.section.twist_deg) for sl in loads}
                         if len(loads) == self.k else {})
        self._panel(out, w, loads, name, i, n, ms)
        return out

    def _panel(self, out, x, loads, name, i, n, ms):
        W = FRAME_W - x
        L = x + 20
        _ptext(out, f"{name}   {i}/{n}", (L, 32), 0.6)
        _ptext(out, f"read + load: {ms:.0f} ms/frame   stripes {len(loads)}/{self.k}", (L, 56), 0.5, GREY)
        y = 92
        for col, hdr in zip((0, 40, 130, 220, 300, 380, 460), ("#", "depth", "draft", "twist", "a_id", "Cl", "x_cp")):
            if col < W - 40:
                _ptext(out, hdr, (L + col, y), 0.5, GREY)
        by = {sl.section.index: sl for sl in loads}
        for j in range(1, self.k + 1):
            y += 26
            sl = by.get(j)
            _ptext(out, str(j), (L, y), 0.55, stripe_color(j), 2)
            if sl is None:
                _ptext(out, "not found", (L + 40, y), 0.5, GREY)
                continue
            if len(loads) < self.k and j == 1:
                _ptext(out, "partial frame: stripe numbers may be off", (L + 250, 32), 0.45, (80, 180, 255))
            s, ld = sl.section, sl.load
            vals = (f"{s.depth_pct:.1f}%", f"{s.draft_pct:.0f}%", f"{s.twist_deg:+.1f}", f"{ld.alpha_ideal_deg:+.1f}",
                    f"{ld.cl:.2f}", f"{ld.x_cp * 100:.0f}%")
            for col, v in zip((40, 130, 220, 300, 380, 460), vals):
                if col < W - 40:
                    _ptext(out, v, (L + col, y), 0.55)
        pw, ph = W - 50, 150
        y += 50
        _plot(out, (L, y, pw, ph), [(sl.load.x, sl.load.kappa_c, stripe_color(sl.section.index)) for sl in loads],
              (0, 1), (-0.5, 2.5), "curvature k*c along the chord", "x/c", zero=True)
        y += ph + 45
        _plot(out, (L, y, pw, ph), [(sl.load.x, sl.load.dcp, stripe_color(sl.section.index)) for sl in loads],
              (0, 1), (-0.5, 4.0), "load dCp along the chord (ideal incidence)" if self.alpha == 0
              else f"load dCp along the chord (ideal {self.alpha:+g} deg)", "x/c", zero=True)
        y += ph + 45
        m = len(self.hist)
        xs = np.arange(m) - (m - 1)
        cl = [(xs, [h.get(j, (np.nan,))[0] for h in self.hist], stripe_color(j)) for j in range(1, self.k + 1)]
        tw = [(xs, [h.get(j, (np.nan, np.nan))[1] for h in self.hist], stripe_color(j)) for j in range(1, self.k + 1)]
        hph = (FRAME_H - y - 70) // 2
        _plot(out, (L, y, pw, hph), cl, (-(HISTORY - 1), 0), (0.0, 2.5), "Cl, last frames", "frames")
        y += hph + 45
        twv = [v for _, ys, _ in tw for v in ys if np.isfinite(v)]
        lo, hi = (min(twv), max(twv)) if twv else (0.0, 30.0)
        lo, hi = 5 * np.floor(lo / 5), 5 * np.ceil(hi / 5 + 1e-9)
        _plot(out, (L, y, pw, hph), tw, (-(HISTORY - 1), 0), (lo, max(hi, lo + 5)), "twist deg, last frames", "frames")
        _ptext(out, "thin-airfoil potential flow, attached; per unit span, in q * chord", (L, FRAME_H - 12), 0.42, GREY)


class VideoSink:
    """H.264 through ffmpeg when it is installed (plays everywhere), else OpenCV's mp4v."""

    def __init__(self, path: str | Path, fps: float):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.proc = self.cv = None

    def write(self, frame: np.ndarray) -> None:
        if self.proc is None and self.cv is None:
            h, w = frame.shape[:2]
            ff = shutil.which("ffmpeg")
            if ff:
                self.proc = subprocess.Popen(
                    [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                     "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                     "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
            else:
                self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.cv.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
        if self.cv is not None:
            self.cv.release()
