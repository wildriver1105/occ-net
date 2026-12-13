"""Main–jib interaction: measured flying shapes through trimmer's flow solver.

Two sails flying together are not two sails alone. The jib bends the air
ahead of the main (the main's entry sees a smaller angle of attack, so it can
be sheeted harder before it stalls), and the main's circulation lifts the
jib's leech flow (the jib can carry more lift without separating). A fixed
"slot factor" per sail misses how this depends on trim; trimmer's solver gets
it from a joint 2D slice solve of both sails plus a lifting line over height.

This module turns measured stripe sections into that solver's input and runs
it three ways (both sails together, and each alone), so the interaction is
the difference between the runs. The solver itself is JavaScript and lives in
the trimmer repo; it is run with node (see ``trimmer_dir``).

The sails are given to the solver as horizontal sections from foot to head.
The stripes give the middle sections; the foot and head are extrapolated:
luff point from the configured tack and head, chord and chord angle linearly
from the stripes (the measured boom angle sets the main's foot when there is
one), camber shape from the nearest stripe.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibrate import wrap180

CHORD_POINTS = 17
MIN_CHORD_M = 0.05
SAIL_KEYS = {"main": "main", "jib": "genoa"}  # solver names: an overlapping headsail is a genoa
RUNNER = Path(__file__).with_name("trimmer_flow.cjs")


# ---------------------------------------------------------------- records

def sail_record(cfg, results, view: str = "main", boom=None) -> dict:
    """One sail's measured sections, with the geometry the solver needs."""
    if view == "main":
        line = cfg.mast
        tack, head = line.base, line.top
    else:
        tack, head = np.asarray(cfg.jib.tack, float), np.asarray(cfg.jib.head, float)
    rec = {"tack": [float(v) for v in tack], "head": [float(v) for v in head],
           "sections": [{"name": r.metrics.name, "points": np.round(r.points_boat, 4).tolist()}
                        for r in results]}
    if boom is not None:
        rec["boom_angle_deg"] = float(boom.angle_deg)
    return rec


def sections_record(cfg, sails: dict[str, dict]) -> dict:
    return {"version": 1, "frame": "boat: x aft, y starboard, z up (m)", "deck_z": float(cfg.deck_z),
            "sails": sails}


def save_sections(path: str | Path, record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=1))


def load_sections(paths: list[str | Path]) -> dict:
    """Merge section files (e.g. one from the main camera, one from the jib's)."""
    out = None
    for p in paths:
        rec = json.loads(Path(p).read_text())
        if out is None:
            out = rec
        else:
            out["sails"].update(rec["sails"])
    if out is None:
        raise ValueError("no section files given")
    return out


# --------------------------------------------------------------- geometry

@dataclass
class Section2D:
    """A horizontal sail section, in the leeward-positive frame (x aft, y to leeward)."""

    z: float
    luff: np.ndarray  # (2,)
    chord: float
    angle: float  # chord line off the centreline, rad, + = leech to leeward
    camber: np.ndarray  # offset / chord at CHORD_POINTS evenly spaced chord fractions

    def points(self) -> np.ndarray:
        u = np.array([np.cos(self.angle), np.sin(self.angle)])
        n = np.array([-u[1], u[0]])  # leeward normal
        t = np.linspace(0, 1, len(self.camber))
        return self.luff + self.chord * (t[:, None] * u + self.camber[:, None] * n)


def leeward_side(record: dict) -> int:
    """+1 if the sails are set to starboard (leeward = +y), -1 to port."""
    s = 0.0
    for sail in record["sails"].values():
        for sec in sail["sections"]:
            p = np.asarray(sec["points"], float)
            s += p[-1, 1] - p[0, 1]
    return 1 if s >= 0 else -1


def section_from_points(points, side: int) -> Section2D:
    p = np.asarray(points, float)
    xy = p[:, :2] * np.array([1.0, side])
    lu, le = xy[0], xy[-1]
    c = float(np.linalg.norm(le - lu))
    u = (le - lu) / c
    n = np.array([-u[1], u[0]])
    t = (xy - lu) @ u / c
    f = (xy - lu) @ n / c
    order = np.argsort(t)
    grid = np.linspace(0, 1, CHORD_POINTS)
    camber = np.interp(grid, t[order], f[order])
    camber[0] = camber[-1] = 0.0
    return Section2D(float(p[:, 2].mean()), lu, c, float(np.arctan2(u[1], u[0])), camber)


def sail_stations(sail: dict, side: int) -> list[Section2D]:
    """Foot, the measured sections, head: the stack the solver lofts the sail from."""
    secs = sorted((section_from_points(s["points"], side) for s in sail["sections"]), key=lambda s: s.z)
    if not secs:
        raise ValueError("a sail needs at least one measured section")
    z = np.array([s.z for s in secs])
    chord = np.array([s.chord for s in secs])
    angle = np.unwrap([s.angle for s in secs])
    deg = 1 if len(secs) >= 2 else 0
    fc, fa = np.polyfit(z, chord, deg), np.polyfit(z, angle, deg)
    tack, head = np.asarray(sail["tack"], float), np.asarray(sail["head"], float)
    mirror = np.array([1.0, side])

    foot_angle = float(np.polyval(fa, tack[2]))
    if "boom_angle_deg" in sail:
        foot_angle = np.radians(sail["boom_angle_deg"]) * side
    foot = Section2D(float(tack[2]), tack[:2] * mirror, max(float(np.polyval(fc, tack[2])), MIN_CHORD_M),
                     foot_angle, secs[0].camber.copy())
    top = Section2D(float(head[2]), head[:2] * mirror, max(float(np.polyval(fc, head[2])), MIN_CHORD_M),
                    float(np.polyval(fa, head[2])), secs[-1].camber.copy())
    out = [foot] if foot.z < secs[0].z - 0.05 else []
    out += secs
    if top.z > secs[-1].z + 0.05:
        out.append(top)
    return out


def solver_sail(key: str, stations: list[Section2D], deck_z: float) -> dict:
    return {"key": key, "heights": [s.z - deck_z for s in stations],
            "sections": [np.round(s.points(), 4).tolist() for s in stations]}


def sail_area(stations: list[Section2D]) -> float:
    z = np.array([s.z for s in stations])
    c = np.array([s.chord for s in stations])
    return float(np.sum(0.5 * (c[1:] + c[:-1]) * np.diff(z)))


# ------------------------------------------------------------------- wind

@dataclass
class Wind:
    awa_deg: float  # wind from starboard positive, signed or 0..360
    aws: float  # apparent wind speed, m/s, at reference_height_m above the deck
    heel_deg: float = 0.0
    boat_speed_kt: float = 0.0
    # Where the wind speed was measured. A masthead instrument: the masthead's
    # height above the deck. None: the sails' centre of area (a deck-level guess).
    reference_height_m: float | None = None
    # "horizontal": AWA/AWS in the horizontal plane (corrected instrument output);
    # "mast": as a masthead unit reads them, in the plane normal to the mast.
    frame: str = "horizontal"
    leeway_deg: float = 0.0  # course through water minus heading, starboard positive

    def to_dict(self, default_height: float) -> dict:
        h = self.reference_height_m if self.reference_height_m is not None else default_height
        if self.frame not in ("horizontal", "mast"):
            raise ValueError("wind frame must be horizontal or mast")
        if not np.isfinite([self.awa_deg, self.aws, self.heel_deg, self.boat_speed_kt, h, self.leeway_deg]).all():
            raise ValueError("wind and boat inputs must be finite")
        if self.aws < 0 or self.boat_speed_kt < 0 or h < 0 or abs(self.leeway_deg) >= 90:
            raise ValueError("invalid speed, wind height or leeway")
        return {"awa_deg": wrap180(self.awa_deg), "aws": self.aws, "heel_deg": self.heel_deg,
                "boat_speed_kt": self.boat_speed_kt, "reference_height_m": h, "frame": self.frame,
                "leeway_deg": self.leeway_deg}


# ----------------------------------------------------------------- solver

def trimmer_dir(explicit: str | Path | None = None) -> Path:
    """The trimmer checkout: --trimmer, $TRIMMER_DIR, or ../../sail_training/trimmer from this repo.

    A path that is given (argument or variable) is used or rejected, never
    silently passed over for the default.
    """
    given = explicit or os.environ.get("TRIMMER_DIR")
    if given:
        if (Path(given) / "lib" / "cfd" / "sailFlow.js").exists():
            return Path(given)
        raise FileNotFoundError(f"no trimmer at {given} (expected lib/cfd/sailFlow.js there)")
    cands = [Path(__file__).resolve().parents[3].parent.parent / "sail_training" / "trimmer"]
    for c in cands:
        if c and (Path(c) / "lib" / "cfd" / "sailFlow.js").exists():
            return Path(c)
    raise FileNotFoundError("trimmer not found: pass --trimmer or set TRIMMER_DIR to the trimmer checkout "
                            "(it needs lib/cfd/sailFlow.js and node_modules from `npm install`)")


def flow_input(record: dict, wind: Wind, runs: list[str] | None = None, cloth: bool = False) -> dict:
    """Solver input: every requested run (``both``, or a sail's name for that sail alone)."""
    side = leeward_side(record)
    deck = float(record.get("deck_z", -0.55))
    sails, areas, moments = {}, 0.0, 0.0
    for name, sail in record["sails"].items():
        st = sail_stations(sail, side)
        sails[name] = solver_sail(SAIL_KEYS.get(name, name), st, deck)
        a = sail_area(st)
        z = np.array([s.z for s in st])
        c = np.array([s.chord for s in st])
        # Integrate z * chord(z) exactly for linearly tapered panels.
        zc = np.sum(((2 * z[:-1] + z[1:]) * c[:-1] + (z[:-1] + 2 * z[1:]) * c[1:])
                    * np.diff(z)) / (6 * max(a, 1e-9))
        areas += a
        moments += a * (zc - deck)
    if runs is None:
        runs = (["both"] if len(sails) > 1 else []) + list(sails)
    plan = []
    for r in runs:
        names = list(sails) if r == "both" else [r]
        plan.append({"name": r, "sails": [sails[n] for n in names]})
    return {"wind": wind.to_dict(moments / max(areas, 1e-9)), "runs": plan,
            "options": {"cloth": bool(cloth)}, "leeward": "starboard" if side > 0 else "port",
            "area_m2": {n: sail_area(sail_stations(s, side)) for n, s in record["sails"].items()}}


def run_flow(record: dict, wind: Wind, trimmer: str | Path | None = None, runs: list[str] | None = None,
             cloth: bool = False, timeout_s: float = 300.0) -> dict:
    """Run the solver; returns its output with the input's leeward side and areas added."""
    root = trimmer_dir(trimmer)
    node = shutil.which("node")
    if node is None:
        raise FileNotFoundError("node is not on PATH; trimmer's solver is JavaScript")
    register = root / "node_modules" / "sucrase" / "register"
    if not (register / "index.js").exists() and not register.with_suffix(".js").exists():
        raise FileNotFoundError(f"{register} missing: run `npm install` in {root}")
    payload = flow_input(record, wind, runs, cloth)
    proc = subprocess.run([node, "--require", str(register), str(RUNNER), str(root)],
                          input=json.dumps(payload), capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"trimmer flow solver failed:\n{proc.stderr[-2000:]}")
    out = json.loads(proc.stdout)
    out.update(leeward=payload["leeward"], area_m2=payload["area_m2"], input_wind=payload["wind"])
    return out


def side_force_height(run: dict) -> float | None:
    """Signed first moment above deck / leeward force, for heel balance only.

    A negative local load contributes a restoring moment. Check the integral
    against the solver total so a partial slice export cannot teach a scale.
    """
    loads = run.get("side_loads")
    side = -run["total"]["heel"]
    if not loads or side <= 0 or not np.isfinite(side):
        return None
    if any(row.get(k) is None for row in loads for k in ("side_n", "height_m")):
        return None
    if not np.isclose(sum(r["side_n"] for r in loads), side, rtol=1e-7, atol=1e-6):
        return None
    height = sum(r["height_m"] * r["side_n"] for r in loads) / side
    return height if np.isfinite(height) and height > 0 else None


# ------------------------------------------------------------ interaction

def interaction(out: dict) -> dict:
    """Per sail: forces and section flow together vs alone, and the change.

    Section rows pair each solver slice of a sail in the ``both`` run with the
    same slice of that sail alone (same heights, as the sail is the same).
    """
    runs = {r["name"]: r for r in out["runs"]}
    both = runs.get("both")
    res = {}
    if both is None:
        return res
    for s in both["sails"]:
        name = next((n for n, k in SAIL_KEYS.items() if k == s["key"]), s["key"])
        alone_run = runs.get(name)
        alone = alone_run["sails"][0] if alone_run else None
        rows = []
        for i, c in enumerate(s["sections"]):
            a = alone["sections"][i] if alone and i < len(alone["sections"]) else None
            rows.append({"height_m": c["height_m"], "aoa_deg": c["aoa_deg"], "cl": c["cl"],
                         "separated": c["separated"], "attached": c["attached"], "active": c.get("active", True),
                         "aoa_alone_deg": a["aoa_deg"] if a else None, "cl_alone": a["cl"] if a else None,
                         "separated_alone": a["separated"] if a else None})
        res[name] = {"together": s["total"], "alone": alone["total"] if alone else None,
                     "area_m2": s["area"], "sections": rows}
    return res
