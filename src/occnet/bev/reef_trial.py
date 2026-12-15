"""Compare sailing legs around a crew-confirmed or calibrated sensor transition."""

from bisect import bisect_right
from collections import defaultdict, deque
import hashlib
import json
import math
from statistics import median

import numpy as np

from ..route.navigation import Unavailable, delta
from ..sail.calibrate import true_wind
from .reef_position import Positions

WINDOW = 40
SETTLE = 45
# Comparisons stay in the same units and measurement mode throughout.
HELM = {"rudder_load": 5.0, "rudder": 1.5}
SEA = {"wave": 0.35, "heave": 0.18, "pitch": 0.9}


def channel(timeline, key, t, age=1.5):
    reading = timeline.held(key, t, age)
    stamps = timeline.times[key]
    a, b = bisect_right(stamps, t - age), bisect_right(stamps, t)
    if any(timeline.samples[key][stamp][2] != reading[2] for stamp in stamps[a:b]):
        raise Unavailable("source_change")
    return reading


def read(timeline, key, t, limit, age=1.5):
    value, _, src = channel(timeline, key, t, age)
    if value is None or not 0 <= value <= limit:
        raise Unavailable("invalid_" + key)
    return value, src


def observe(timeline, t, pose, lift, wind):
    """One time-aligned observation. VMG is signed towards the wind, through water."""
    for key in timeline.times:
        if key.startswith("engine/"):
            try:
                rpm, _, _ = timeline.held(key, t, 5)
            except Unavailable:
                continue
            if rpm != 0:
                raise Unavailable("engine")
    if "wind_kn" not in wind:
        raise Unavailable("wind")
    # True(boat) may reference ground speed. Never project STW on that basis.
    key = wind["source"]
    if key == "wind/True(boat)":
        key = "wind/Apparent"
    if key not in timeline.times:
        raise Unavailable("water_wind")
    speed, angle, wind_src = channel(timeline, key, t)
    if angle is None or not 0 <= angle <= 360 or speed is None or not 0 <= speed <= 150:
        raise Unavailable("wind")
    stw, log_src = read(timeline, "stw", t, 60)
    if stw < 1:
        raise Unavailable("slow")
    if key == "wind/Apparent":
        angle, speed = true_wind(angle, speed, stw)
    twa = delta(angle, 0)
    try:
        helm, helm_src = read(timeline, "rudder_load", t, 100)
        helm_kind = "rudder_load"
    except Unavailable as exc:
        if str(exc) != "missing_rudder_load":
            raise
        value, _, helm_src = channel(timeline, "rudder", t)
        if value is None or abs(value) > 90:
            raise Unavailable("invalid_rudder")
        helm, helm_kind = abs(value), "rudder"
    try:
        waves, wave_src = read(timeline, "wave", t, 30, 5)
        sea = "wave"
    except Unavailable as exc:
        if str(exc) != "missing_wave":
            raise
        if lift.get("up_m") is not None:
            waves, wave_src, sea = lift["up_m"], lift["source"], "heave"
        else:
            waves, wave_src, sea = pose.pitch, "attitude", "pitch"
    return dict(
        t=t,
        wind=speed,
        twa=twa,
        twd=(pose.heading + twa) % 360,
        heading=pose.heading,
        heel=abs(pose.roll),
        helm=helm,
        helm_kind=helm_kind,
        sea=sea,
        waves=waves,
        stw=stw,
        vmg=stw * math.cos(math.radians(twa)),
        sources=[key, wind_src, log_src, helm_src, wave_src],
    )


def leg(rows):
    """Require continuous support, a steady course and the same tack."""
    if len(rows) < 32 or rows[-1]["t"] - rows[0]["t"] < WINDOW - 2:
        raise Unavailable("collecting")
    last = rows[-1]
    modes = {k: last[k] for k in ("sources", "helm_kind", "sea")}
    if any(row[k] != v for row in rows for k, v in modes.items()):
        raise Unavailable("source_change")
    out = dict(modes)
    for k in ("wind", "heel", "stw", "vmg", "helm", "waves", "twa", "heading", "twd"):
        values = [r[k] for r in rows]
        if k in ("heading", "twd", "twa"):
            base = values[0]
            values = [base + delta(x, base) for x in values]
        spread = float(np.ptp(np.percentile(values, [10, 90])))
        if (
            (k in ("heading", "twd", "twa") and spread > 12)
            or (k == "wind" and spread > 4)
            or (k == "stw" and spread > 1.5)
        ):
            raise Unavailable("unstable")
        out[k] = median(values)
        if k == "waves" and out["sea"] != "wave":
            out[k] = spread / 2
        if k in ("heading", "twd"):
            out[k] %= 360
        if k == "twa":
            out[k] = delta(out[k], 0)
    if (
        any(r["twa"] * out["twa"] <= 0 for r in rows)
        or not 15 <= abs(out["twa"]) <= 170
    ):
        raise Unavailable("tack")
    return out


def similar(a, b):
    return (
        all(a[k] == b[k] for k in ("sources", "helm_kind", "sea"))
        and a["twa"] * b["twa"] > 0
        and abs(a["twa"] - b["twa"]) <= 8
        and abs(a["wind"] - b["wind"]) <= 2
        and abs(a["waves"] - b["waves"]) <= SEA[a["sea"]]
    )


def compare(before, after):
    if (
        not similar(before, after)
        or abs(before["wind"] - after["wind"]) > 1.5
        or abs(before["twa"] - after["twa"]) > 4
        or abs(delta(before["heading"], after["heading"])) > 8
        or abs(delta(before["twd"], after["twd"])) > 10
    ):
        raise Unavailable("conditions")
    changes = {k: after[k] - before[k] for k in ("heel", "helm", "stw", "vmg")}
    # A more negative wind VMG means faster progress on a downwind leg.
    gain = changes["vmg"] * (1 if abs(before["twa"]) < 90 else -1)
    relief = HELM[before["helm_kind"]]
    control = changes["heel"] <= -2 or changes["helm"] <= -relief
    # Near a beam reach VMG changes sign for tiny course changes. Score STW there.
    reach = abs(abs(before["twa"]) - 90) < 12
    good = (
        control
        and changes["heel"] <= 1
        and changes["helm"] <= relief / 2
        and changes["stw"] >= -0.25
        and (reach or gain >= -0.2)
    )
    return dict(before=before, after=after, changes=changes, benefit=good)


def recommend(history, now, stage, limits):
    """Matched cases, with one equally weighted result per completed voyage."""
    result = dict(voyages=0, positive=0)
    if stage is None or stage >= len(limits):
        return result
    matched = defaultdict(list)
    for voyage, target, case in history:
        before = case["before"]
        if target != stage + 1 or not similar(before, now):
            continue
        if (
            abs(before["heel"] - now["heel"]) > 5
            or abs(before["helm"] - now["helm"]) > 2 * HELM[now["helm_kind"]]
            or abs(before["stw"] - now["stw"]) > 1
            or abs(before["vmg"] - now["vmg"]) > 1
        ):
            continue
        matched[voyage].append(case)
    winners = [
        group
        for group in matched.values()
        if sum(c["benefit"] for c in group) > len(group) / 2
    ]
    result.update(voyages=len(matched), positive=len(winners))
    if len(matched) < 3 or len(winners) < 0.75 * len(matched):
        return result
    entry = median(
        median(c["before"]["wind"] for c in group if c["benefit"]) for group in winners
    )
    # Only advance one adjacent stage. Never postpone the configured wind trigger.
    trigger = max(limits[stage] - 2, min(entry, limits[stage]))
    changes = {
        k: median(median(c["changes"][k] for c in group) for group in matched.values())
        for k in ("heel", "helm", "stw", "vmg")
    }
    result.update(trigger_kn=trigger, changes=changes)
    if now["wind"] >= trigger:
        result["level"] = stage + 1
    return result


def identity(profile):
    v = profile.vessel
    data = [
        1,
        v.name,
        float(v.length_m),
        float(v.beam_m),
        float(v.draft_m),
        v.reef_plan,
        list(map(float, v.reef_kn)),
        profile.sensors.get("sources", {}),
    ]
    if v.reef_sensors:
        sensors = {
            name: dict({"unit": "mm", "zero_id": ""}, **spec)
            for name, spec in v.reef_sensors.items()
        }
        data.append(json.loads(json.dumps(sensors), parse_int=float))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Trials:
    """Single writer on the sensor processing thread. Actions are operator observations."""

    def __init__(self, profile, ledger=None):
        self.ledger = ledger
        self.rig = identity(profile)
        self.history = []
        self.saved = 0
        self.stage = None
        self.pending = None
        self.last = None
        self.rows = deque()
        self.next_sample = None
        self.last_t = None
        self.last_leg = None
        self.reason = "collecting"
        self.revision = 0
        self.positions = (
            Positions(profile.vessel.reef_sensors)
            if profile.vessel.reef_sensors
            else None
        )
        self.departure_leg = None
        self.last_transition = None
        if ledger and ledger.live:
            self.history = [
                (v, n, json.loads(case))
                for v, n, case in ledger.db.execute(
                    "SELECT voyage,stage,comparison FROM reef_trials WHERE rig=? AND voyage<>? ORDER BY finished DESC LIMIT 1000",
                    (self.rig, ledger.voyage),
                )
            ]

    def clear(self, reason):
        self.rows.clear()
        self.last_leg = None
        self.reason = reason
        self.next_sample = None

    def action(self, action, level, t):
        self.revision += 1
        self.last = None
        if action == "set":
            self.pending = None
            self.stage = level
        elif action == "start":
            self.pending = dict(started=t, before=self.last_leg, stage=self.stage + 1)
        elif action == "finish":
            self.stage = self.pending["stage"]
            self.pending["finished"] = t
        elif action == "cancel":
            self.pending = None
            self.stage = None
        self.clear("collecting")

    def automatic(self, timeline, t, limits, cancel):
        status = self.positions.update(timeline, t)
        level = status["stage"]
        event = status.get("event")
        if status.get("departed"):
            self.departure_leg = self.last_leg if not self.pending else None
        if cancel or self.positions.motion is None and event is None:
            self.departure_leg = None
        if cancel or self.stage != level:
            self.revision += 1
            self.stage = level
            if self.pending:
                self.last = dict(status="cancelled" if cancel else "position_lost")
            self.pending = None
            self.clear("collecting")
        if event:
            if level != event["previous"]:
                self.last_transition = event
            before = self.departure_leg
            self.departure_leg = None
            if not cancel and event["eligible"] and before and level <= len(limits):
                self.pending = dict(
                    stage=level,
                    started=event["started"],
                    finished=event["finished"],
                    before=before,
                    sensor=event,
                )
                self.last = None
            elif level != event["previous"]:
                self.last = dict(
                    status="no_baseline" if event["eligible"] else "unverified_move"
                )
        return status

    def complete(self, t):
        event = self.pending
        self.pending = None
        self.revision += 1
        try:
            comparison = compare(event["before"], self.last_leg)
        except Unavailable as exc:
            self.last = dict(status=str(exc))
            return
        comparison.update(
            reef_started=event["started"], reef_finished=event["finished"]
        )
        if "sensor" in event:
            comparison["sensor"] = event["sensor"]
        self.last = dict(status="compared", stage=self.stage, **comparison)
        if self.ledger and self.ledger.live:
            with self.ledger.db as db:
                db.execute(
                    "INSERT INTO reef_trials VALUES (?,?,?,?,?,?)",
                    (
                        self.rig,
                        self.ledger.voyage,
                        event["started"],
                        t,
                        self.stage,
                        json.dumps(comparison, allow_nan=False),
                    ),
                )
            self.saved += 1

    def update(self, timeline, t, pose, lift, wind, limits, action=None):
        if self.ledger:
            self.ledger.touch()
        if self.last_t is not None and not 0 < t - self.last_t <= 2:
            self.clear("gap")
            if self.pending:
                self.last = dict(status="gap")
                self.pending = None
                self.stage = None
                self.revision += 1
        self.last_t = t
        sensor = None
        if self.positions:
            cancel = action == ("cancel", None, self.revision)
            sensor = self.automatic(timeline, t, limits, cancel)
        elif action:
            name, level, revision = action
            if revision == self.revision and (name != "start" or self.last_leg):
                self.action(name, level, t)
        event = self.pending
        if event and t - event["started"] > 600:
            self.last = dict(status="timeout")
            if "finished" not in event:
                self.stage = None
            self.pending = event = None
            self.revision += 1
        waiting = event and ("finished" not in event or t - event["finished"] < SETTLE)
        point = None
        try:
            if pose is None:
                raise Unavailable("pose")
            point = observe(timeline, t, pose, lift, wind)
            if (
                not waiting
                and (not sensor or self.stage is not None)
                and (self.next_sample is None or t >= self.next_sample)
            ):
                self.next_sample = math.floor(t) + 1
                self.rows.append(point)
                while t - self.rows[0]["t"] > WINDOW:
                    self.rows.popleft()
                try:
                    self.last_leg = leg(self.rows)
                    self.reason = "ready"
                except Unavailable as exc:
                    self.last_leg = None
                    self.reason = str(exc)
                if event and self.last_leg:
                    self.complete(t)
        except Unavailable as exc:
            self.clear(str(exc))
            if self.positions and str(exc) in ("engine", "pose"):
                self.departure_leg = None
            if (self.pending or self.stage is not None) and str(exc) == "engine":
                if not self.positions or self.pending:
                    self.action("cancel", None, t)
                self.last = dict(status="engine")
        phase = self.reason
        if self.pending:
            if "finished" not in self.pending:
                phase = "changing"
            elif waiting:
                phase = "settling"
            elif phase == "collecting":
                phase = "after"
        learned = dict(voyages=0, positive=0)
        if (
            self.last_leg
            and not self.pending
            and point
            and abs(delta(self.last_leg["heading"], point["heading"])) <= 10
            and abs(self.last_leg["twa"] - point["twa"]) <= 8
        ):
            learned = recommend(self.history, self.last_leg, self.stage, limits)
            if "level" in learned and wind["wind_kn"] < learned["trigger_kn"]:
                learned.pop("level")
        return dict(
            stage=self.stage,
            sensor=sensor,
            last_transition=self.last_transition,
            phase=phase,
            revision=self.revision,
            point=point,
            leg=self.last_leg,
            learned=learned,
            history=len(self.history),
            saved=self.saved,
            last=self.last,
            samples=len(self.rows),
            trial=self.pending,
        )
