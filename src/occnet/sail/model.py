"""A parametric mainsail with known flying shape, for ground truth.

Each horizontal section is a NACA 4-digit mean line, whose maximum depth and
its position are exactly the camber and draft parameters. That makes the
synthetic sail a clean reference: whatever the measurement pipeline reports
can be compared against numbers that are true by construction.

Boat frame (see ``section.py``): origin at the tack, +x aft along the boat's
centreline, +y to starboard, +z up the mast. The boom swings in this frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def naca_mean_line(t: np.ndarray, m: float, p: float) -> np.ndarray:
    """NACA 4-digit camber line: max height ``m`` at chord fraction ``p``."""
    t = np.asarray(t, dtype=np.float64)
    return np.where(
        t < p,
        m / p**2 * (2 * p * t - t**2),
        m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * t - t**2),
    )


@dataclass
class SailShape:
    """Flying shape of a mainsail or a jib, defined at the foot, mid-luff and head.

    Camber and draft are chord fractions; twist is degrees of the chord from
    boat +x, positive toward starboard (the leech falling off to leeward on a
    port tack). Values between the three control heights are interpolated.

    The luff runs straight from ``tack`` to ``head`` (up the mast for a main,
    up the forestay for a jib) and then bows by mast bend or forestay sag.
    Sections are horizontal, as draft stripes fly; a stripe's ``height_m`` is
    its distance up the luff from the tack, which is what you measure on the
    sail, so for a jib on a raked forestay it is not its height above deck.
    Use :meth:`jib` for a headsail.
    """

    luff_m: float = 10.0
    foot_chord_m: float = 4.0
    head_chord_m: float = 0.5
    roach: float = 0.08  # extra chord at mid-height, as a fraction
    camber: tuple[float, float, float] = (0.10, 0.12, 0.11)
    draft: tuple[float, float, float] = (0.47, 0.45, 0.42)
    twist_deg: tuple[float, float, float] = (4.0, 10.0, 18.0)
    leeward: float = 1.0  # +1 bulges to starboard, -1 to port
    # How far the leech end of a section sits above (+) or below (-) its luff
    # end, in metres. Stripes are drawn level on the flat sail but rarely fly
    # level; this is exactly what the single-camera method cannot see.
    leech_rise_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Mast bend, as the luff's offset from the straight tack-to-head line at
    # mid-height (parabolic along the mast): fore-aft (+ forward) and
    # sideways (+ starboard), metres. Bend moves each section bodily, so the
    # true camber/draft/twist are unchanged; only where the luff sits moves.
    mast_bend_m: float = 0.0
    mast_side_m: float = 0.0
    # The boom runs straight from the gooseneck, just below the tack, through
    # the clew, so it swings out with the foot's twist and lifts with its rise.
    boom_drop_m: float = 0.08
    boom_overhang_m: float = 0.25  # boom beyond the clew
    kind: str = "main"  # main | jib
    tack: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head: tuple[float, float, float] | None = None  # default: straight up, luff_m above the tack
    # Jib: the forestay sags aft and to leeward under load, most at mid-luff.
    forestay_sag_m: float = 0.0

    @classmethod
    def jib(cls, tack=(-3.4, 0.0, -0.55), head=(-0.12, 0.0, 8.6), **kw) -> "SailShape":
        """A non-overlapping jib for the default 10 m main: tack at the bow, head
        on the front of the mast at 7/8 height, clew just short of the mast."""
        tack, head = np.asarray(tack, float), np.asarray(head, float)
        base = dict(kind="jib", tack=tuple(tack), head=tuple(head), luff_m=float(np.linalg.norm(head - tack)),
                    foot_chord_m=3.4, head_chord_m=0.1, roach=0.0, camber=(0.085, 0.095, 0.09),
                    draft=(0.38, 0.40, 0.42), twist_deg=(10.0, 14.0, 21.0))
        base.update(kw)
        return cls(**base)

    @property
    def luff_vec(self) -> np.ndarray:
        """Tack to head, straight."""
        head = np.array(self.head, float) if self.head is not None else \
            np.array(self.tack, float) + [0.0, 0.0, self.luff_m]
        return head - np.array(self.tack, float)

    def z_at(self, height_m: float) -> float:
        """Height above the boat-frame origin of a point ``height_m`` up the luff."""
        return float(self.tack[2] + height_m / self.luff_m * self.luff_vec[2])

    @property
    def gooseneck(self) -> np.ndarray:
        return self.surface(0.0, 0.0) - np.array([0.0, 0.0, self.boom_drop_m])

    @property
    def boom_dir(self) -> np.ndarray:
        d = self.surface(0.0, 1.0) - self.surface(0.0, 0.0)
        return d / np.linalg.norm(d)

    @property
    def boom_length_m(self) -> float:
        return float(np.linalg.norm(self.surface(0.0, 1.0) - self.surface(0.0, 0.0))) + self.boom_overhang_m

    def boom_point(self, dist_m: float) -> np.ndarray:
        """Point on the boom axis ``dist_m`` aft of the gooseneck."""
        return self.gooseneck + dist_m * self.boom_dir

    def boom_truth(self) -> dict:
        """Boom angle off the centreline (+ starboard) and lift above horizontal, degrees."""
        d = self.boom_dir
        return {"angle_deg": float(np.degrees(np.arctan2(d[1], d[0]))),
                "lift_deg": float(np.degrees(np.arcsin(np.clip(d[2], -1, 1))))}

    def luff_offset(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Luff's horizontal offset from the straight tack-head line: mast bend
        (forward and sideways) plus forestay sag (aft and to leeward)."""
        shape = 4 * np.asarray(s, float) * (1 - np.asarray(s, float))
        sag = self.forestay_sag_m * shape
        return (-self.mast_bend_m * shape + 0.4 * sag,
                self.mast_side_m * shape + 0.92 * sag * self.leeward)

    def _interp(self, values: tuple[float, float, float], s: np.ndarray) -> np.ndarray:
        return np.interp(s, [0.0, 0.5, 1.0], values)

    def chord(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        base = self.foot_chord_m + (self.head_chord_m - self.foot_chord_m) * s
        return base * (1 + self.roach * 4 * s * (1 - s))

    def section_params(self, height_m: float) -> dict:
        s = float(np.clip(height_m / self.luff_m, 0, 1))
        return {
            "chord_m": float(self.chord(s)),
            "camber": float(self._interp(self.camber, s)),
            "draft": float(self._interp(self.draft, s)),
            "twist_deg": float(self._interp(self.twist_deg, s)),
        }

    def surface(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """3D points for height fractions ``s`` and chord fractions ``t``.

        ``s`` and ``t`` broadcast against each other; output has a trailing 3.
        """
        s, t = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float))
        chord = self.chord(s)
        m = self._interp(self.camber, s)
        p = self._interp(self.draft, s)
        th = np.radians(self._interp(self.twist_deg, s))
        X = t * chord
        Y = self.leeward * naca_mean_line(t, m, p) * chord
        x = np.cos(th) * X - np.sin(th) * Y
        y = np.sin(th) * X + np.cos(th) * Y
        lv = self.luff_vec
        z = self.tack[2] + s * lv[2] + self._interp(self.leech_rise_m, s) * t
        dx, dy = self.luff_offset(s)
        return np.stack([x + dx + self.tack[0] + s * lv[0], y + dy + self.tack[1] + s * lv[1], z], axis=-1)

    def section_points(self, height_m: float, n: int = 101) -> np.ndarray:
        """Ordered luff->leech points of the section ``height_m`` up the luff."""
        return self.surface(np.full(n, height_m / self.luff_m), np.linspace(0, 1, n))

    def truth(self, height_m: float) -> dict:
        """True metrics for the section ``height_m`` up the luff, as SectionMetrics reports them
        (its ``height_m`` is the section's mean height above the origin)."""
        sp = self.section_params(height_m)
        m, p = sp["camber"], sp["draft"]
        rise = float(self._interp(self.leech_rise_m, height_m / self.luff_m))
        c = sp["chord_m"]
        k = c / np.hypot(c, rise)  # a rising leech lengthens the chord, so depth/chord shrinks
        return {
            "chord_m": float(np.hypot(c, rise)),
            "camber_pct": m * k * 100,
            "draft_pct": p * 100,
            "entry_deg": float(np.degrees(np.arctan(2 * m * k / p))),
            "exit_deg": float(np.degrees(np.arctan(2 * m * k / (1 - p)))),
            "twist_deg": sp["twist_deg"],
            "height_m": self.z_at(height_m) + rise / 2,
            "leech_rise_m": rise,
        }

    @classmethod
    def random(cls, rng: np.random.Generator) -> "SailShape":
        luff = rng.uniform(6, 22)
        foot = luff * rng.uniform(0.3, 0.45)
        c0 = rng.uniform(0.06, 0.15)
        d0 = rng.uniform(0.38, 0.52)
        tw0 = rng.uniform(-3, 10)
        return cls(
            luff_m=luff,
            foot_chord_m=foot,
            head_chord_m=foot * rng.uniform(0.05, 0.25),
            roach=rng.uniform(0.0, 0.15),
            camber=(c0, c0 + rng.uniform(-0.02, 0.04), c0 + rng.uniform(-0.03, 0.04)),
            draft=(d0, d0 + rng.uniform(-0.05, 0.03), d0 + rng.uniform(-0.08, 0.02)),
            twist_deg=(tw0, tw0 + rng.uniform(2, 10), tw0 + rng.uniform(6, 22)),
            leeward=float(rng.choice([-1.0, 1.0])),
            leech_rise_m=tuple(rng.uniform(-0.04, 0.04, 3) * foot),
        )


@dataclass
class StripeSpec:
    """One draft stripe: where it sits on the luff, and what colour it is."""

    name: str
    height_m: float
    color: str = "red"  # a key of COLOR_RANGES, or "any"
    width_m: float = 0.05

    def to_dict(self) -> dict:
        return {"name": self.name, "height_m": self.height_m, "color": self.color,
                "width_m": self.width_m}

    @classmethod
    def from_dict(cls, d: dict) -> "StripeSpec":
        return cls(name=d["name"], height_m=float(d["height_m"]),
                   color=d.get("color", "red"), width_m=float(d.get("width_m", 0.05)))


def default_stripes(luff_m: float, fractions=(0.25, 0.5, 0.75),
                    colors=("red", "blue", "green")) -> list[StripeSpec]:
    return [
        StripeSpec(name=f"s{int(round(f * 100))}", height_m=f * luff_m, color=c)
        for f, c in zip(fractions, colors)
    ]


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera-to-boat pose (OpenCV axes) for a camera at ``eye`` facing ``target``."""
    eye = np.asarray(eye, float)
    fwd = np.asarray(target, float) - eye
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(up, float)
    if abs(fwd @ up / np.linalg.norm(up)) > 0.98:
        raise ValueError("look_at: forward is parallel to up; pass a different up vector")
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, down, fwd], axis=1)
    T[:3, 3] = eye
    return T


@dataclass
class MastLine:
    """The mast as a 3D segment in the boat frame, for ordering detections."""

    base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    top: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 10.0]))

    def point_at(self, z: float) -> np.ndarray:
        f = (z - self.base[2]) / (self.top[2] - self.base[2])
        return self.base + f * (self.top - self.base)

    def z_at_distance(self, d: float) -> float:
        """Height of the point ``d`` metres along the line from its base."""
        u = self.top - self.base
        return float(self.base[2] + d / np.linalg.norm(u) * u[2])
