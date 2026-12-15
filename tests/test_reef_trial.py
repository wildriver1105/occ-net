"""Run complete labelled legs against the same estimator used by the dashboard."""

from contextlib import closing
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from occnet.bev.engine import Engine
from occnet.bev.learning import Ledger
from occnet.bev.profile import Profile
from occnet.bev.reef_trial import Trials, compare, observe, recommend, leg
from occnet.bev.server import Dashboard
from occnet.route.cli import save_messages
from occnet.route.navigation import Timeline, Unavailable


class TrialTest(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(
            Path(__file__).resolve().parents[1] / "configs/vessel.yaml"
        )
        self.profile.vessel.reef_kn = [18, 24]
        self.cfg = self.profile.settings("bow")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def log(
        self,
        *,
        angle=45,
        ref="True(water)",
        speed=17,
        post_speed=6.1,
        post_wave=1,
        proxy=False,
        engine=False,
        trim=(),
    ):
        rows = list(trim)
        for t in range(-12, 151):
            reduced = t >= 66
            for i in range(5):
                rows.append(
                    dict(
                        timestamp=t + i / 5,
                        lat=35,
                        lon=129,
                        heading_deg=358 if not reduced else 1,
                        ref="True",
                        pitch_deg=math.sin(t + i / 5),
                        roll_deg=-14 if reduced else -21,
                    )
                )
            rows.extend(
                [
                    dict(
                        type="wind",
                        timestamp=t,
                        ref=ref,
                        angle_deg=angle,
                        speed_kn=speed,
                        src=10,
                    ),
                    dict(type="stw", timestamp=t, stw_kn=post_speed if reduced else 6),
                    dict(
                        type="rudder",
                        timestamp=t,
                        angle_deg=3 if reduced else -6,
                        order_deg=30,
                    ),
                ]
            )
            if not proxy:
                rows.extend(
                    [
                        dict(
                            type="rudder_load",
                            timestamp=t,
                            load_pct=27 if reduced else 42,
                        ),
                        dict(
                            type="wave", timestamp=t, hs_m=post_wave if reduced else 1
                        ),
                    ]
                )
            if engine and t == 55:
                rows.append(dict(type="engine", timestamp=t, rpm=1300))
        return Timeline(None, self.cfg, rows=rows)

    def voyage(self, trip, log, learn=True, stage=0):
        with closing(
            Ledger(
                self.root / "zero.sqlite3",
                self.profile.vessel.name,
                live=True,
                voyage=trip,
            )
        ) as ledger:
            engine = Engine(self.profile)
            engine.trials = Trials(self.profile, ledger)
            app = Dashboard(self.profile, self.root)
            app.mode = "sensor"
            app.session = trip

            def record(action, level=None):
                app.reef_action(
                    dict(
                        action=action,
                        level=level,
                        session=trip,
                        revision=state["sailing"]["revision"],
                    )
                )

            for i in range(151 if learn else 45):
                app.update(engine, [], log, i)
                state = json.loads(app.snapshot())
                if i == 0:
                    record("set", stage)
                if learn and i == 44:
                    self.assertEqual(state["sailing"]["phase"], "ready")
                    record("start")
                if learn and i == 65 and state["sailing"]["phase"] == "changing":
                    record("finish")
                if learn and i == 90 and state["sailing"]["trial"]:
                    self.assertEqual(state["sailing"]["phase"], "settling")
                    self.assertIsNone(state["sailing"]["leg"])
            return state

    def test_three_trips_then_early_advice_and_no_delay(self):
        for i, speed in enumerate([16.5, 17, 17.5]):
            state = self.voyage(str(i), self.log(speed=speed))
            result = state["sailing"]["last"]
            self.assertTrue(result["benefit"])
            self.assertEqual(result["changes"]["heel"], -7)
            self.assertEqual(result["changes"]["helm"], -15)
            self.assertAlmostEqual(
                result["changes"]["vmg"], 0.1 * math.cos(math.radians(45))
            )
        # A reconnect cannot train on the same voyage.
        self.assertEqual(self.voyage("2", self.log(), False)["reef"]["status"], "below")
        test = self.voyage("four", self.log(), False)
        self.assertEqual(test["reef"]["status"], "learned")
        self.assertEqual(test["reef"]["level"], 1)
        self.assertEqual(test["sailing"]["learned"]["trigger_kn"], 17)
        self.assertEqual(
            self.voyage("four", self.log(speed=25), False)["reef"]["level"], 2
        )
        self.assertEqual(
            self.voyage("four", self.log(angle=120), False)["reef"]["status"], "below"
        )
        self.assertEqual(
            self.voyage("four", self.log(proxy=True), False)["reef"]["status"], "below"
        )
        for field, value in [("name", "sister ship"), ("reef_plan", "smaller jib")]:
            profile = replace(
                self.profile, vessel=replace(self.profile.vessel, **{field: value})
            )
            with closing(
                Ledger(
                    self.root / "zero.sqlite3",
                    profile.vessel.name,
                    live=True,
                    voyage="four",
                )
            ) as ledger:
                self.assertFalse(Trials(profile, ledger).history)

    def test_sensor_labelled_learning_without_crew_actions(self):
        self.profile.vessel.reef_sensors = {
            "main.halyardPosition": dict(marks=[2000, 1100, 100], tolerance=35),
            "main.reefLineLength": dict(marks=[10, 90, 170], tolerance=5),
        }

        def run(trip, drop=None, replay=False):
            messages = []
            for i in range(151):
                amount = max(0, min(1, (i - 50) / 12))
                messages.append(
                    dict(
                        type="trim",
                        name="main.halyardPosition",
                        unit="cm",
                        value=200 - 90 * amount,
                        timestamp=i,
                    )
                )
                if i != drop:
                    messages.append(
                        dict(
                            type="trim",
                            name="main.reefLineLength",
                            unit="mm",
                            value=10 + 80 * amount,
                            timestamp=i,
                        )
                    )
                else:
                    messages.append(
                        dict(
                            type="trim",
                            name="main.reefLineLength",
                            unit="mm",
                            value=90,
                            timestamp=i,
                            zero_valid=False,
                        )
                    )
            timeline = self.log(trim=messages)
            with closing(
                Ledger(
                    self.root / "zero.sqlite3",
                    self.profile.vessel.name,
                    live=not replay,
                    voyage=trip,
                )
            ) as ledger:
                engine = Engine(self.profile)
                engine.trials = Trials(self.profile, ledger)
                return [engine.process([], timeline, t) for t in range(151)]

        for trip in ("a", "b", "c"):
            states = run(trip)
            self.assertEqual(states[50]["sailing"]["stage"], 0)
            self.assertIsNone(states[55]["sailing"]["stage"])
            self.assertEqual(states[66]["sailing"]["stage"], 1)
            final = states[-1]["sailing"]
            self.assertEqual(final["saved"], 1)
            self.assertEqual(final["last"]["reef_started"], 51)
            self.assertEqual(final["last"]["reef_finished"], 62)
            self.assertTrue(final["last"]["sensor"]["eligible"])
        trial = run("d", 80)
        self.assertEqual(trial[49]["reef"]["status"], "learned")
        self.assertEqual(trial[-1]["sailing"]["saved"], 0)
        self.assertEqual(run("e", 57)[-1]["sailing"]["saved"], 0)
        self.assertEqual(run("replay", replay=True)[-1]["sailing"]["saved"], 0)

    def test_conditions_engine_and_negative_results(self):
        self.assertEqual(
            self.voyage("a", self.log(post_wave=2))["sailing"]["last"]["status"],
            "conditions",
        )
        self.assertEqual(
            self.voyage("b", self.log(engine=True))["sailing"]["last"]["status"],
            "engine",
        )
        for trip, speed in [("c", 6), ("d", 6), ("e", 4)]:
            state = self.voyage(trip, self.log(post_speed=speed))
        self.assertFalse(state["sailing"]["last"]["benefit"])
        trial = self.voyage("f", self.log(), False)
        self.assertEqual(trial["sailing"]["learned"], dict(voyages=3, positive=2))
        self.assertEqual(trial["reef"]["status"], "below")

    def test_downwind_correct_sign_and_multiple_events_per_voyage(self):
        case = self.voyage("one", self.log(angle=145, post_speed=6.7, proxy=True))[
            "sailing"
        ]["last"]
        self.assertLess(case["changes"]["vmg"], -0.4)
        self.assertTrue(case["benefit"])
        before = case["before"]
        self.assertEqual(before["helm_kind"], "rudder")
        self.assertEqual(before["helm"], 6)
        self.assertEqual(before["sea"], "pitch")
        self.assertGreater(before["waves"], 0)
        self.assertEqual(
            recommend([("one", 1, case)] * 5, before, 0, [18])["voyages"], 1
        )
        result = recommend([(str(n), 2, case) for n in range(3)], before, 1, [14, 18])
        self.assertEqual(result["level"], 2)
        self.assertEqual(
            recommend([(str(n), 2, case) for n in range(3)], before, 1, [15, 22])[
                "trigger_kn"
            ],
            20,
        )
        with self.assertRaises(Unavailable):
            compare(before, dict(before, twa=-145))

    def test_sensor_reference_and_source_safety(self):
        tl = self.log(angle=315)
        wind = dict(source="wind/True(water)", wind_kn=17)
        pt = observe(tl, 0, tl.pose(0), {}, wind)
        self.assertAlmostEqual(pt["twa"], -45)
        self.assertAlmostEqual(pt["twd"], 313)
        tl = self.log(ref="Apparent", angle=0, speed=21)
        pt = observe(tl, 0, tl.pose(0), {}, dict(wind, source="wind/Apparent"))
        self.assertAlmostEqual(pt["wind"], 15)
        self.assertAlmostEqual(pt["vmg"], 6)
        tl = self.log(ref="True(boat)")
        with self.assertRaisesRegex(Unavailable, "water_wind"):
            observe(tl, 0, tl.pose(0), {}, dict(wind, source="wind/True(boat)"))
        tl = self.log(proxy=True)
        pt = observe(tl, 0, tl.pose(0), dict(source="direct", up_m=0.4), wind)
        self.assertEqual(pt["sea"], "heave")
        group = [dict(pt, t=t, heading=359 if t < 20 else 1) for t in range(40)]
        self.assertAlmostEqual(leg(group)["heading"], 0)
        group[4]["helm_kind"] = "rudder_load"
        with self.assertRaisesRegex(Unavailable, "source_change"):
            leg(group)
        tl.samples["rudder"][0] = (None, None, "")
        with self.assertRaises(Unavailable):
            observe(tl, 0, tl.pose(0), {}, wind)

    def test_replay_and_bad_actions(self):
        app = Dashboard(self.profile, self.root)
        app.mode = "replay"
        log = self.log()
        app.update(Engine(self.profile), [], log, 1)
        with self.assertRaises(ValueError):
            app.reef_action(dict(action="set", level=0, revision=0))
        app.mode = "live"
        app.session = "new"
        for action, level, session in [
            ("set", 0, "old"),
            ("set", True, "new"),
            ("start", None, "new"),
            ("finish", None, "new"),
        ]:
            with self.assertRaises(ValueError):
                app.reef_action(
                    dict(session=session, action=action, level=level, revision=0)
                )
        stream = io.BytesIO(
            b'{"type":"rudder","angle_deg":5}\n{"type":"wave","hs_m":1}\n{"type":"rudder_load","load_pct":45}\n{"type":"engine","rpm":1200}\n'
        )
        out = io.StringIO()
        save_messages(stream, out)
        self.assertEqual(len(out.getvalue().splitlines()), 4)
