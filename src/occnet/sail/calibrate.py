"""Instrument calibration that keeps improving while the boat sails.

Every correction here is a quantity that the boat's own data can check
against itself. Each new piece of evidence (a pair of legs on opposite tacks,
a GPS fix, a heel reading) updates a running estimate, the way a metal
detector re-balances against the ground as it sweeps:

    predict   P <- P + q·dt                   (the truth may drift: q)
    innovate  v = z - x,  S = P + r           (z: this piece of evidence, r: its noise)
    gate      reject if v² > g²·S             (an outlier: a wind shift, a wave)
    update    K = P / S,  x <- x + K·v,  P <- (1 - K)·P

What is calibrated, and from what:

* **Boat speed** (log wheel factor ``k``) and **current**, from GPS. Over
  ground the boat moves at ``k·STW`` along its course through water plus current:
      SOG·(cos COG, sin COG) = k·STW·(cos CTW, sin CTW) + (c_N, c_E)
  CTW = HDG + leeway (positive to starboard). STW is the speed magnitude.
  linear in (k, c_N, c_E), solved by recursive least squares with
  forgetting (the current changes over the tide). Needs changes of heading.
* **Wind angle sensor offset** (masthead unit not aligned with the
  centreline). Close-hauled on either tack the boat sails the same true
  angle, so the signed apparent angles are mirror images:
      offset = (AWA_starboard + AWA_port) / 2      (AWA + = wind from starboard)
* **Wind angle magnitude error** (upwash of the sails at the masthead,
  which makes apparent angles read wide upwind). The true wind direction
  does not change because the boat tacked, so the jump in computed TWD
  across a tack is twice the error in true wind angle:
      e = (TWD_starboard - TWD_port) / 2,   |TWA| <- |TWA| - e
  Kept apart for upwind and downwind, where the upwash differs.
* **Heel sensor offset** (IMU not mounted level). Heel is mirror-symmetric
  across tacks in the same wind, so offset = (heel_starboard + heel_port) / 2;
  or, at the dock, the reading itself.
* **Aerodynamic scale** of the flow model. In steady sailing the heeling
  moment equals the righting moment
  at the heel the IMU reads:
      k_aero = RM(heel) / (F_side · (z_CE + d_CLR))
  This ratio also includes geometry, crew and model errors. It cannot
  identify a wind sensor bias by itself.

Conventions: angles in degrees, AWA/TWA signed + = wind from starboard,
headings and directions true, clockwise from north; speeds in knots.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# ------------------------------------------------------------ estimators


@dataclass
class Tracker:
    """One calibration constant, estimated from a stream of noisy evidence."""

    x: float = 0.0
    P: float = 1e4  # variance: large until the first evidence
    q: float = 1e-6  # drift per unit time (variance)
    gate: float = 3.0  # reject evidence this many standard deviations off
    n: int = 0  # evidence accepted
    rejected: int = 0

    @property
    def std(self) -> float:
        return math.sqrt(self.P)

    @property
    def known(self) -> bool:
        return self.n > 0

    def update(self, z: float, r: float, dt: float = 1.0) -> bool:
        if not all(map(math.isfinite, (z, r, dt))) or r <= 0 or dt < 0:
            self.rejected += 1
            return False
        self.P += self.q * dt
        v, S = z - self.x, self.P + r
        # Gate only once the estimate means something: the first evidence is taken.
        if self.n >= 2 and v * v > self.gate ** 2 * S:
            self.rejected += 1
            return False
        K = self.P / S
        self.x += K * v
        self.P *= 1 - K
        self.n += 1
        return True


@dataclass
class SpeedCurrent:
    """Log wheel factor and current by recursive least squares with forgetting."""

    theta: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])  # k, current N, current E (kn)
    P: list[list[float]] = field(default_factory=lambda: np.diag([0.2 ** 2, 4.0, 4.0]).tolist())
    lam: float = 0.9995  # forgetting per second
    n: int = 0
    rejected: int = 0
    first_course: float | None = None
    varied_course: bool = False

    def update(self, stw: float, hdg_deg: float, sog: float, cog_deg: float, r: float = 0.04,
               *, leeway_deg: float = 0.0, dt: float = 1.0, new_session: bool = False) -> bool:
        """Gate the whole GPS vector before changing either axis or the scale."""
        if (not all(map(math.isfinite, (stw, hdg_deg, sog, cog_deg, r, leeway_deg, dt)))
                or stw <= 0 or sog < 0 or r <= 0 or dt <= 0 or abs(leeway_deg) >= 90):
            self.rejected += 1
            return False
        th, P = np.array(self.theta, float), np.array(self.P, float)
        if new_session and self.n:
            # The wheel calibration travels with the boat, the tide does not.
            th[1:] = 0
            P = np.diag([P[0, 0], 4.0, 4.0])
        # Avoid exponential growth of the unobservable wheel variance on a
        # long straight leg. Resume forgetting once the scale is observable.
        if self.varied_course and not new_session and P[0, 0] < 0.2 ** 2:
            P /= self.lam ** min(dt, 3600.0)
        course = hdg_deg + leeway_deg
        h, c = math.radians(course), math.radians(cog_deg)
        H = np.array([[stw * math.cos(h), 1, 0], [stw * math.sin(h), 0, 1]])
        residual = sog * np.array([math.cos(c), math.sin(c)]) - H @ th
        S = H @ P @ H.T + r * np.eye(2)
        if residual @ np.linalg.solve(S, residual) > 16.0:
            self.rejected += 1
            return False
        K = np.linalg.solve(S, H @ P).T
        # On one leg, a wheel error and along-track current are confounded.
        # Keep the scale fixed (with its uncertainty) until a distinct course
        # supplies a baseline. Sensor jitter alone must not teach a scale.
        first = course if new_session or self.first_course is None else self.first_course
        varied = (self.varied_course and not new_session) or abs(wrap180(course - first)) >= 30
        if not varied:
            K[0] = 0
        th += K @ residual
        if th[0] <= 0:
            self.rejected += 1
            return False
        # Joseph form keeps the covariance positive semidefinite on long logs.
        A = np.eye(3) - K @ H
        P = A @ P @ A.T + r * K @ K.T
        self.theta, self.P = th.tolist(), P.tolist()
        self.first_course, self.varied_course = first, varied
        self.n += 1
        return True

    @property
    def k(self) -> float:
        return self.theta[0]

    @property
    def current(self) -> tuple[float, float]:
        """(speed kn, set: direction it flows toward, deg)."""
        n, e = self.theta[1], self.theta[2]
        return math.hypot(n, e), math.degrees(math.atan2(e, n)) % 360

    @property
    def std(self) -> list[float]:
        return [math.sqrt(max(v, 0.0)) for v in np.diag(np.array(self.P))]


# ---------------------------------------------------------- wind triangle

def true_wind(awa: float, aws: float, bs: float, leeway: float = 0.0) -> tuple[float, float]:
    """(TWA, TWS) from apparent wind and boat speed through the water."""
    a = math.radians(awa)
    b = math.radians(leeway)
    tx, ty = aws * math.cos(a) - bs * math.cos(b), aws * math.sin(a) - bs * math.sin(b)
    return math.degrees(math.atan2(ty, tx)), math.hypot(tx, ty)


def apparent_wind(twa: float, tws: float, bs: float, leeway: float = 0.0) -> tuple[float, float]:
    t = math.radians(twa)
    b = math.radians(leeway)
    ax, ay = tws * math.cos(t) + bs * math.cos(b), tws * math.sin(t) + bs * math.sin(b)
    return math.degrees(math.atan2(ay, ax)), math.hypot(ax, ay)


def _scale_crosswind(angle: float, speed: float, factor: float) -> tuple[float, float]:
    """Project only the transverse component between horizontal and mast planes."""
    a = math.radians(angle)
    x, y = speed * math.cos(a), speed * math.sin(a) * factor
    return math.degrees(math.atan2(y, x)), math.hypot(x, y)


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def valid_field(key: str, value: float | None) -> bool:
    if value is None or not math.isfinite(value):
        return False
    if key in ("aws", "stw", "sog"):
        return value >= 0
    if key == "leeway":
        return abs(value) < 90
    return True


def circ_mean(deg) -> float:
    r = np.radians(np.asarray(deg, float))
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


# ------------------------------------------------------------ calibration

UPWIND_MAX_TWA = 80.0
DOWNWIND_MIN_TWA = 100.0


def point_of_sail(twa: float) -> str | None:
    a = abs(twa)
    return "upwind" if a < UPWIND_MAX_TWA else "downwind" if a > DOWNWIND_MIN_TWA else None


@dataclass
class Calibration:
    """Everything learned so far; saved between sessions so it keeps improving."""

    awa_offset: Tracker = field(default_factory=lambda: Tracker(q=1e-7))
    twa_error: dict[str, Tracker] = field(default_factory=lambda: {
        "upwind": Tracker(q=1e-6), "downwind": Tracker(q=1e-6)})
    heel_offset: Tracker = field(default_factory=lambda: Tracker(q=1e-7))
    speed: SpeedCurrent = field(default_factory=SpeedCurrent)
    aero_scale: Tracker = field(default_factory=lambda: Tracker(x=0.0, q=1e-6))  # log k_aero

    # -- applying it

    def correct(self, s: dict, *, wind_frame: str = "horizontal") -> dict:
        """Keep apparent wind in its input plane. Derive horizontal water-relative true wind."""
        if wind_frame not in ("horizontal", "mast"):
            raise ValueError("wind frame must be horizontal or mast")
        out = {k: None if k in LOG_FIELDS and not valid_field(k, v) else v for k, v in s.items()}
        for key in ("twa", "tws", "twd"):
            out.pop(key, None)
        if out.get("heel") is not None:
            out["heel"] -= self.heel_offset.x
        if out.get("stw") is not None and self.speed.n:
            out["stw"] *= self.speed.k
        if out.get("awa") is None:
            return out
        awa = out["awa"] = wrap180(out["awa"] - self.awa_offset.x)
        bs = out.get("stw")
        if bs is None or not out.get("aws"):
            return out
        leeway = out.get("leeway") or 0.0
        aws = out["aws"]
        projection = 1.0
        if wind_frame == "mast":
            # Assume horizontal airflow and pure heel, with no masthead motion.
            # Without reliable heel the inverse projection is unavailable.
            if out.get("heel") is None or abs(out["heel"]) >= 90:
                return out
            projection = math.cos(math.radians(out["heel"]))
            awa, aws = _scale_crosswind(awa, aws, 1 / projection)
        twa, tws = true_wind(awa, aws, bs, leeway)
        if tws < 1e-8:
            out["tws"] = 0.0
            return out
        pos = point_of_sail(twa)
        if pos and self.twa_error[pos].known:
            twa = math.copysign(min(180.0, max(abs(twa) - self.twa_error[pos].x, 0.0)), twa)
            awa, aws = apparent_wind(twa, tws, bs, leeway)
            out["awa"], out["aws"] = _scale_crosswind(awa, aws, projection)
        out.update(twa=twa, tws=tws)
        if out.get("hdg") is not None:
            out["twd"] = (out["hdg"] + twa) % 360
        return out

    # -- learning it

    def learn_speed(self, samples: list[dict], *, new_session: bool = False) -> list[dict]:
        """Return checked copies. A failed joint check cannot isolate the faulty sensor."""
        last_t = None
        checked = []
        for s in samples:
            row = dict(s, speed_fix_ok=None)
            checked.append(row)
            if not all(valid_field(k, s.get(k)) for k in ("stw", "hdg", "sog", "cog")) or s["stw"] <= 1:
                continue
            t = s.get("t")
            if "t" in s and not valid_field("t", t):
                continue
            dt = t - last_t if t is not None and last_t is not None else 1.0
            ok = self.speed.update(s["stw"], s["hdg"], s["sog"], s["cog"], leeway_deg=s.get("leeway") or 0.0,
                                   dt=dt, new_session=new_session)
            row["speed_fix_ok"] = int(ok)
            if ok:
                last_t = t
                new_session = False
            else:
                row.update(stw=None, hdg=None, sog=None, cog=None)
        return checked

    def learn_legs(self, legs: list[list[dict]], *, wind_frame: str = "horizontal",
                   reference: Calibration | None = None) -> list[dict]:
        """Evidence from each pair of consecutive legs on opposite tacks, same point of sail."""
        evidence = []
        ref = reference or self
        for la, lb in zip(legs, legs[1:]):
            # Each residual must be added to the same estimate used to compute it.
            a, b = (leg_stats([ref.correct(s, wind_frame=wind_frame) for s in leg]) for leg in (la, lb))
            if a is None or b is None or a["pos"] != b["pos"] or a["tack"] == b["tack"]:
                continue
            stb, port = (a, b) if a["tack"] > 0 else (b, a)
            dt = abs(b["t"] - a["t"]) / 60.0  # minutes between the legs: drift allowance
            e = {"t": b["t"], "pos": a["pos"]}
            # Residuals against the calibration already applied: z = current + residual.
            if a["pos"] == "upwind":
                res = (stb["awa"] + port["awa"]) / 2
                e["awa_offset"] = ref.awa_offset.x + res
                self.awa_offset.update(e["awa_offset"], r=1.0 + 0.05 * dt, dt=dt)
            res = wrap180(stb["twd"] - port["twd"]) / 2
            tr = self.twa_error[a["pos"]]
            e["twa_error"] = ref.twa_error[a["pos"]].x + res
            tr.update(e["twa_error"], r=4.0 + 0.5 * dt, dt=dt)  # wind shifts between legs: large r
            if stb.get("heel") is not None and port.get("heel") is not None and abs(stb["tws"] - port["tws"]) < 2:
                e["heel_offset"] = ref.heel_offset.x + (stb["heel"] + port["heel"]) / 2
                self.heel_offset.update(e["heel_offset"], r=0.5, dt=dt)
            evidence.append(e)
        return evidence

    def learn_heel_at_rest(self, heels: list[float]) -> None:
        """At the dock with no wind, the IMU should read zero heel."""
        finite = [h for h in heels if math.isfinite(h)]
        if finite:
            self.heel_offset.update(float(np.median(finite)), r=0.05)

    def learn_aero(self, heel_deg: float, side_force_n: float, ce_height_m: float, boat: "BoatParams") -> float | None:
        """One steady-state sample of heel against the flow model's side force."""
        if (not all(map(math.isfinite, (side_force_n, heel_deg, ce_height_m)))
                or side_force_n <= 0 or ce_height_m <= 0 or not 2 <= abs(heel_deg) <= boat.rm_table[-1][0]):
            return None
        moment = side_force_n * (ce_height_m + boat.clr_depth_m)
        rm = boat.righting_moment(abs(heel_deg))
        if not (moment > 0 and rm > 0):
            return None
        k = rm / moment
        return k if self.aero_scale.update(math.log(k), r=0.05 ** 2 + (0.5 / abs(heel_deg)) ** 2) else None

    @property
    def k_aero(self) -> float:
        return math.exp(self.aero_scale.x)

    # -- persistence

    def to_dict(self) -> dict:
        return {"awa_offset": asdict(self.awa_offset),
                "twa_error": {k: asdict(v) for k, v in self.twa_error.items()},
                "heel_offset": asdict(self.heel_offset), "speed": asdict(self.speed),
                "aero_scale": asdict(self.aero_scale)}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        c = cls()
        if not d:
            return c
        c.awa_offset = Tracker(**d["awa_offset"])
        c.twa_error = {k: Tracker(**v) for k, v in d["twa_error"].items()}
        c.heel_offset = Tracker(**d["heel_offset"])
        c.speed = SpeedCurrent(**d["speed"])
        c.aero_scale = Tracker(**d.get("aero_scale", asdict(Tracker(q=1e-6))))
        return c

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text())) if p.exists() else cls()

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, allow_nan=False))

    def summary(self) -> dict:
        cs, cd = self.speed.current
        return {
            "awa_offset_deg": (self.awa_offset.x, self.awa_offset.std, self.awa_offset.n),
            "twa_error_upwind_deg": (self.twa_error["upwind"].x, self.twa_error["upwind"].std,
                                     self.twa_error["upwind"].n),
            "twa_error_downwind_deg": (self.twa_error["downwind"].x, self.twa_error["downwind"].std,
                                       self.twa_error["downwind"].n),
            "heel_offset_deg": (self.heel_offset.x, self.heel_offset.std, self.heel_offset.n),
            "stw_factor": (self.speed.k, self.speed.std[0], self.speed.n),
            "current_kn_toward_deg": (cs, cd),
            "aero_scale": (self.k_aero, self.k_aero * self.aero_scale.std, self.aero_scale.n),
        }


@dataclass
class BoatParams:
    """What the heel balance needs: righting moment by heel, and the lever below the deck."""

    rm_table: list[tuple[float, float]] = field(default_factory=lambda: [(0, 0), (10, 9000), (20, 17000),
                                                                         (30, 23000)])  # (deg, N·m)
    clr_depth_m: float = 0.8  # deck to the centre of lateral resistance (keel/hull)

    def righting_moment(self, heel_deg: float) -> float:
        h, m = zip(*self.rm_table)
        return float(np.interp(heel_deg, h, m))


# ------------------------------------------------------------------ legs

def leg_stats(leg: list[dict], settle_s: float = 30.0) -> dict | None:
    """Means over the steady part of one leg (after it has settled from the tack)."""
    t0 = leg[0]["t"]
    steady = [s for s in leg if s["t"] - t0 >= settle_s and s.get("twa") is not None
              and s.get("twd") is not None]
    if len(steady) < 20:
        return None
    twa = circ_mean([s["twa"] for s in steady])
    pos = point_of_sail(twa)
    if pos is None:
        return None
    out = {"t": float(np.mean([s["t"] for s in steady])), "tack": 1 if twa > 0 else -1, "pos": pos,
           "awa": circ_mean([s["awa"] for s in steady]), "twd": circ_mean([s["twd"] for s in steady]),
           "tws": float(np.mean([s["tws"] for s in steady]))}
    hs = [s["heel"] for s in steady if s.get("heel") is not None]
    out["heel"] = float(np.mean(hs)) if hs else None
    return out


def split_legs(samples: list[dict], min_s: float = 90.0) -> list[list[dict]]:
    """Runs of samples on one tack (sign of AWA), at least ``min_s`` long."""
    legs, cur = [], []
    for s in samples:
        if not valid_field("awa", s.get("awa")) or not valid_field("t", s.get("t")):
            continue
        if cur and s["t"] <= cur[-1]["t"]:
            continue
        if cur and (wrap180(s["awa"]) > 0) != (wrap180(cur[-1]["awa"]) > 0):
            legs.append(cur)
            cur = []
        cur.append(s)
    if cur:
        legs.append(cur)
    return [leg for leg in legs if leg[-1]["t"] - leg[0]["t"] >= min_s]


def calibrate_log(samples: list[dict], cal: Calibration | None = None, passes: int = 1,
                  *, corrected: list[dict] | None = None, wind_frame: str = "horizontal") -> tuple[Calibration, list]:
    """Learn from one voyage. Optionally collect checked, corrected rows for export."""
    cal = cal or Calibration()
    if wind_frame not in ("horizontal", "mast"):
        raise ValueError("wind frame must be horizontal or mast")
    checked = cal.learn_speed(samples, new_session=True)
    legs = split_legs([s for s in checked if s["speed_fix_ok"] != 0])
    evidence = []
    prior = cal.to_dict() if passes > 1 else None
    for i in range(passes):
        # Re-linearise against the latest estimate, but use the same prior:
        # repeating a solve adds no independent observations.
        estimate = Calibration.from_dict(prior) if i else cal
        evidence = estimate.learn_legs(legs, wind_frame=wind_frame, reference=cal)
        if i:
            cal.awa_offset, cal.twa_error, cal.heel_offset = estimate.awa_offset, estimate.twa_error, estimate.heel_offset
    if corrected is not None:
        corrected.extend(cal.correct(s, wind_frame=wind_frame) for s in checked)
    return cal, evidence


# ------------------------------------------------------------------- logs

LOG_FIELDS = ("t", "awa", "aws", "stw", "hdg", "sog", "cog", "heel", "leeway")


def read_log(path: str | Path) -> list[dict]:
    """CSV with a header naming any of LOG_FIELDS (t in seconds; blanks allowed)."""
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            sample = {}
            for k in LOG_FIELDS:
                raw = (row.get(k) or "").strip()
                v = float(raw) if raw else None
                sample[k] = v if valid_field(k, v) else None
            out.append(sample)
    return out


def write_log(path: str | Path, samples: list[dict], fields=LOG_FIELDS) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for s in samples:
            w.writerow({k: ("" if s.get(k) is None else round(s[k], 4)) for k in fields})


@dataclass
class InstrumentErrors:
    """The errors a simulated log carries (what calibration should find)."""

    stw_factor: float = 1.08  # true speed = factor × log reading
    awa_offset: float = 3.0
    twa_error_upwind: float = 2.5
    twa_error_downwind: float = -4.0
    heel_offset: float = 1.5
    current_kn: float = 0.5
    current_toward: float = 30.0


def simulate_log(minutes: float = 120, err: InstrumentErrors | None = None, seed: int = 0,
                 tws: float = 12.0, twd: float = 270.0) -> list[dict]:
    """A day of racing at 1 Hz: beats and runs, tacks and gybes every few minutes,
    an oscillating wind, waves on every sensor, and the errors in ``err``."""
    err = err or InstrumentErrors()
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    tack = 1
    upwind = True
    cur = (err.current_kn * math.cos(math.radians(err.current_toward)),
           err.current_kn * math.sin(math.radians(err.current_toward)))
    while t < minutes * 60:
        leg_len = rng.uniform(150, 420)
        twa_target = (42.0 if upwind else 150.0) * tack
        bs = 6.5 if upwind else 8.0
        heel_true = (15.0 if upwind else 3.0) * tack  # heels to leeward: + to starboard on port tack? see below
        for _ in range(int(leg_len)):
            wd = twd + 6.0 * math.sin(2 * math.pi * t / 900) + rng.normal(0, 0.5)  # 15-min oscillation
            ws = tws + 1.0 * math.sin(2 * math.pi * t / 600 + 1) + rng.normal(0, 0.3)
            twa = twa_target + rng.normal(0, 1.5)
            hdg = (wd - twa) % 360
            b = bs + rng.normal(0, 0.1)
            # What the sensors read: upwash widens |TWA| by the error, the masthead unit is offset.
            e = err.twa_error_upwind if abs(twa) < UPWIND_MAX_TWA else err.twa_error_downwind
            awa_true, aws_true = apparent_wind(twa, ws, b)
            awa_read, aws_read = apparent_wind(math.copysign(abs(twa) + e, twa), ws, b)
            vn = b * math.cos(math.radians(hdg)) + cur[0]
            ve = b * math.sin(math.radians(hdg)) + cur[1]
            out.append({
                "t": t,
                "awa": wrap180(awa_read + err.awa_offset + rng.normal(0, 1.0)),
                "aws": aws_read + rng.normal(0, 0.3),
                "stw": b / err.stw_factor + rng.normal(0, 0.08),
                "hdg": (hdg + rng.normal(0, 1.0)) % 360,
                "sog": math.hypot(vn, ve) + rng.normal(0, 0.08),
                "cog": (math.degrees(math.atan2(ve, vn)) + rng.normal(0, 1.0)) % 360,
                # wind from starboard (twa > 0) heels the boat to port (negative heel, + = starboard down)
                "heel": -heel_true + err.heel_offset + rng.normal(0, 1.5),
                "true_awa": awa_true, "true_aws": aws_true, "true_twa": twa, "true_bs": b, "true_twd": wd % 360,
            })
            t += 1.0
        tack = -tack
        if rng.random() < 0.3:
            upwind = not upwind
    return out
