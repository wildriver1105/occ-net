"""Departure gating, absolute optical corrections, voyage isolation and reef advice."""

from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from occnet.bev.engine import Engine, Exposure
from occnet.bev.learning import Ledger, fingerprint
from occnet.bev.profile import Profile
from occnet.bev.reef import Reef
from occnet.bev.zero import Departure, validate
from occnet.landmarks.calibration import Sample, rotated
from occnet.route.navigation import Timeline


def row(t):
    return dict(
        timestamp=t,
        lat=35,
        lon=129,
        heading_deg=20,
        ref="True",
        pitch_deg=0,
        roll_deg=20,
    )


class ZeroTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(
            Path(__file__).resolve().parents[1] / "configs/vessel.yaml"
        )
        self.cfg = self.profile.settings("bow")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "learning.db"

    def test_reject_single_and_biased_horizon(self):
        for angle, result in [(0.3, "aligned"), (1.8, "review")]:
            check = Departure()
            for i in range(14):
                frame = Exposure("bow", i / 4, None)
                out = check.check(
                    None, frame, dict(source="horizon", delta_ypr_deg=[0, angle, 0])
                )
                if i < 12:
                    self.assertEqual(out["status"], "collecting")
            self.assertEqual(out["status"], result)
        wait = Departure().check(None, frame, dict(source="unavailable"))
        self.assertEqual(wait["status"], "waiting")

    def test_sensor_loss_resets_departure(self):
        engine = Engine(self.profile)
        engine.departure["bow"].report = {"status": "aligned"}
        state = engine.process([], Timeline(None, self.cfg, rows=[row(0)]), 1)
        self.assertNotIn("pose", state)
        self.assertEqual(engine.departure["bow"].report["status"], "waiting")

    def test_transient_position_does_not_become_optical_bias(self):
        window = []
        for t in np.arange(0, 6.1, 0.5):
            for x in (-20, 0, 20):
                vec = np.array([40.0, x - t])
                window.append(
                    Sample(
                        t,
                        str(x),
                        vec,
                        rotated(vec * 1.04, -1.7) + [1.4, -1],
                        0.2,
                        np.array([t, 0, 0]),
                    )
                )
        out = validate(window, [1.0, 0.0], 1.0)
        self.assertEqual(out["status"], "accepted")
        np.testing.assert_allclose(out["proposal"][2:], [1.04, -1.7], atol=1.0e-5)
        shift = [replace(s, chart=s.measured + [1.0, -1.0]) for s in window]
        self.assertNotEqual(validate(shift, [1.0, 0.0], 1.0)["status"], "accepted")
        window[-1].chart += [10.0, 20.0]
        self.assertNotEqual(validate(window, [1.0, 0.0], 1.0)["status"], "accepted")

    def test_consensus_reconnect_and_read_only_replay(self):
        proposals = [[1.05, -1.9], [1.06, -2.0]]
        with closing(Ledger(self.db, "A")) as trial:
            self.assertEqual(trial.record("rig", 1.0, 0, proposals), "no_vote")
        self.assertFalse(self.db.exists())
        for day, expected in [
            (0, "recorded"),
            (0, "already_recorded"),
            (1, "recorded"),
            (2, "updated"),
        ]:
            with patch("occnet.bev.learning.time.time", return_value=day * 86400):
                with closing(Ledger(self.db, "A", live=True)) as log:
                    self.assertEqual(log.record("rig", 1.0, 0, proposals), expected)
        with closing(Ledger(self.db, "A")) as replay:
            active, revision, _ = replay.load("rig", 1.0)
            self.assertEqual(revision, 1)
            self.assertGreater(active[0], 1)
            self.assertLessEqual(active[0], 1.02)
            self.assertAlmostEqual(active[1], -0.5)
            self.assertEqual(replay.record("rig", 1.0, 1, proposals), "no_vote")
            self.assertEqual(replay.load("other", 1.0), ([1.0, 0.0], 0, 0))

    def test_installation_identity_and_disagreement(self):
        base = fingerprint(self.profile, "bow", {})
        self.profile.vessel.reef_kn = [10]
        self.assertEqual(fingerprint(self.profile, "bow", {}), base)
        self.assertNotEqual(fingerprint(self.profile, "starboard", {}), base)
        self.assertNotEqual(fingerprint(self.profile, "bow", {"chart": "new"}), base)
        self.profile.vessel.name = "second boat"
        self.assertNotEqual(fingerprint(self.profile, "bow", {}), base)
        for i, target in enumerate([[1.05, 2], [1.06, 2], [1.04, -2], [1.06, 2]]):
            with closing(Ledger(self.db, "A", live=True, voyage=str(i))) as log:
                self.assertEqual(log.record(base, 1.0, 0, [target]), "no_vote")
                log.record(base, 1.0, 0, [target] * 2)
                self.assertEqual(log.load(base, 1.0)[1], 0)

    def wind(self, speeds, ref="True(water)", stw=None):
        rows = [row(0)]
        for i, value in enumerate(speeds):
            rows.append(
                dict(type="wind", ref=ref, speed_kn=value, angle_deg=0, timestamp=i)
            )
            if stw is not None:
                rows.append(dict(type="stw", timestamp=i, stw_kn=stw))
        return Timeline(None, self.cfg, rows=rows)

    def test_reef_spike_gust_hysteresis_stale_and_disabled(self):
        reef = Reef([15, 22])
        wind = self.wind([12] * 11 + [40, 27] + [19] * 16 + [12] * 52)
        self.assertEqual(reef.update(wind, 11)["status"], "below")
        self.assertEqual(reef.update(wind, 12)["status"], "gust")
        for i in range(13, 61):
            state = reef.update(wind, i)
        self.assertEqual(state["level"], 1)
        for i in range(61, 80):
            state = reef.update(wind, i)
        self.assertEqual(state["level"], 0)
        self.assertEqual(reef.update(wind, 83)["status"], "no_wind")
        self.assertEqual(Reef([]).update(wind, 22)["status"], "unconfigured")
        for values in [[12, 11], [0], [10, 10], [10, 15, 20, 25], [float("nan")]]:
            with self.assertRaises(ValueError):
                replace(self.profile.vessel, reef_kn=values)

    def test_reef_reference_and_speed(self):
        reef = Reef([15, 22])
        for ref in ("Magnetic", "True(ground)", "?"):
            self.assertEqual(
                reef.update(self.wind([24] * 12, ref), 11)["status"], "no_wind"
            )
        apparent = self.wind([24] * 12, "Apparent")
        self.assertEqual(reef.update(apparent, 11)["status"], "missing_stw")
        estimate = self.wind([24] * 12, "Apparent", 5)
        self.assertEqual(reef.update(estimate, 11)["level"], 1)
        self.assertEqual(reef.update(self.wind([24] * 12), 11)["level"], 2)
        estimate.samples["stw"][11] = (5, None, "other")
        self.assertEqual(reef.update(estimate, 11)["status"], "mixed_sources")
        self.assertEqual(
            reef.update(self.wind([23] * 11 + [None]), 11)["status"], "invalid_wind"
        )
        self.assertEqual(asdict(self.profile.vessel)["reef_kn"], [])
