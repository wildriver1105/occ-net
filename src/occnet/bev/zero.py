"""Departure check and independent chart observations in the original rig frame."""

from dataclasses import replace
from itertools import combinations, groupby
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..landmarks.calibration import errors, fit
from ..landmarks.tracker import Matcher
from ..route.navigation import Unavailable
from ..route.projection import rotation
from .learning import fingerprint, limited
from .motion import horizon


class Departure:
    """Check the predicted horizon. Never write the current heel as a zero."""

    def __init__(self):
        self.rows = []
        self.report = dict(status="waiting")

    def check(self, view, frame, flex):
        if self.report["status"] in ("aligned", "review"):
            return self.report
        if self.rows and not 0 < frame.time - self.rows[-1][0] <= 1.2:
            self.rows.clear()
        try:
            if flex["source"] == "horizon":
                angles = flex["delta_ypr_deg"][1:]
            elif flex["source"] in ("off", "direct"):
                correction, _ = horizon(view, frame.image)
                angles = Rotation.from_matrix(correction).as_euler("ZYX", degrees=True)[
                    1:
                ]
            else:
                raise Unavailable(flex.get("reason", "waiting"))
        except Unavailable as exc:
            return dict(status="waiting", reason=str(exc))
        self.rows.append((frame.time, angles))
        self.rows = [r for r in self.rows if frame.time - r[0] <= 8]
        if len(self.rows) < 8 or frame.time - self.rows[0][0] < 3:
            return dict(status="collecting", samples=len(self.rows))
        values = np.array([r[1] for r in self.rows])
        center = np.median(values, axis=0)
        spread = float(np.median(np.linalg.norm(values - center, axis=1)))
        status = (
            "moving"
            if spread > 0.45
            else ("review" if np.linalg.norm(center) > 1.5 else "aligned")
        )
        self.report = dict(
            status=status,
            samples=len(values),
            pitch_deg=float(center[0]),
            roll_deg=float(center[1]),
            spread_deg=spread,
        )
        return self.report


class Reference:
    """Learn a horizontal optical bearing offset, never a change in GNSS or pilot heading."""

    def __init__(self, path, ledger, profile, name, cam):
        self.ledger = ledger
        cfg = profile.settings(name)
        self.matcher = Matcher(path, name, cfg, cam)
        self.rig = fingerprint(profile, name, self.matcher.signature)
        self.baseline = cfg.range_scale
        self.current, self.revision, self.count = ledger.load(self.rig, self.baseline)
        self.proposals = []
        self.result = None
        self.reset()

    def reset(self):
        self.matcher.tracks.clear()
        self.last = None
        self.window = []

    def observe(self, frame, view, zero):
        t = frame.time
        self.ledger.touch()
        if self.last is not None and not 0 < t - self.last <= 1.5:
            self.reset()
        self.last = t
        # Detect against the physical rig plus instantaneous motion. The persisted
        # correction is deliberately applied only AFTER gathering independent evidence.
        rows, samples = self.matcher.detect(frame.image, view, t)
        # Rotate each ray about the optical centre. Do not rotate the GNSS arm.
        samples = [replace(s, lever=(0.0, 0.0)) for s in samples]
        ready = zero["status"] == "aligned"
        decision = None
        if not ready or (self.window and t - self.window[-1].t > 1.5):
            self.window.clear()
        if (
            ready
            and len(samples) >= 3
            and (not self.window or t - self.window[-1].t >= 0.45)
        ):
            self.window.extend(samples)
            if t - self.window[0].t >= 6:
                decision = validate(self.window, self.current, self.baseline)
                self.result = decision["status"]
                if self.result == "accepted":
                    self.proposals.append(decision["proposal"][2:])
                self.window.clear()
        apply = ready and self.revision > 0
        if apply:
            view.range_scale = self.current[0]
            view.basis = rotation(self.current[1], 0, 0) @ view.basis
        residual = None
        if samples:
            angle = self.current[1] if apply else 0.0
            distances, _ = errors(
                samples, np.array([0.0, 0.0, view.range_scale, angle])
            )
            residual = float(np.median(distances))
        return dict(
            matches=len(samples),
            observations=rows,
            error_m=residual,
            decision=decision,
            last_decision=self.result,
            windows=len(self.proposals),
            voyages=self.count,
            revision=self.revision,
            applied=apply,
            range_scale=view.range_scale,
            bearing_deg=self.current[1] if apply else 0.0,
            live=self.ledger.live,
            rig=self.rig,
        )

    def finish(self):
        status = self.ledger.record(
            self.rig, self.baseline, self.revision, self.proposals
        )
        current, revision, count = self.ledger.load(self.rig, self.baseline)
        return dict(
            status=status,
            rig=self.rig,
            voyage=self.ledger.voyage,
            windows=len(self.proposals),
            revision=revision,
            voyages=count,
            range_scale=current[0],
            bearing_deg=current[1],
        )


def validate(window, current, baseline):
    """Check the bounded, persistent-only step on observations excluded from fitting."""
    report = fit(window, np.array([0.0, 0.0, *current]), baseline)
    if report["status"] != "accepted":
        return report
    # Same-exposure differences cancel transient GNSS translation exactly.
    # Score the geometry of the marks without assuming a repeatable GPS offset.
    test = [
        replace(
            a,
            name=(a.name, b.name),
            measured=a.measured - b.measured,
            chart=a.chart - b.chart,
        )
        for t, group in groupby(window, key=lambda s: s.t)
        if t >= window[-1].t - 2
        for a, b in combinations(group, 2)
    ]
    trial = limited(current, report["proposal"][2:])
    before, _ = errors(test, np.array([0.0, 0.0, *current]))
    after, _ = errors(test, np.array([0.0, 0.0, *trial]))
    report.update(
        optical_before_m=float(np.median(before)),
        optical_after_m=float(np.median(after)),
    )
    if (
        not math.isfinite(report["optical_after_m"])
        or np.median(after) + 0.02 >= np.median(before)
        or np.percentile(after, 95) > np.percentile(before, 95) + 0.02
        or any(
            np.median((after - before)[[name in s.name for s in test]]) > 0.1
            for name in report["ids"]
        )
    ):
        report["status"] = "no_optical_gain"
    return report
