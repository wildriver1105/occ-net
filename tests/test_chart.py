"""True bearings, body-frame display and continuous ENC sweeps, without external charts."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as sh
from shapely.geometry import mapping

from occnet.bev.chart import Chart, unit
from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.destination import WaterTrack
from occnet.bev.engine import Engine
from occnet.bev.maneuver import MotionInput
from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard
from occnet.route.navigation import Local, Pose, Timeline, ecef
from occnet.route.projection import Settings, View

HOME = Local(35, 129)
CFG = Settings(height_m=1, hfov_deg=100)
VESSEL = replace(
    Profile.load(Path("configs/vessel.yaml")).vessel,
    length_m=2,
    beam_m=1.2,
    gnss_frd_m=[0, 0, 0],
)
ZONE = sh.box(-150, -20, 150, 20)


def feature(layer, g=ZONE, **attrs):
    geo = sh.transform(g, lambda xy: np.array([HOME.latlon(p)[::-1] for p in xy]))
    return dict(
        type="Feature", geometry=mapping(geo), properties=dict(layer=layer, **attrs)
    )


def data(*layers):
    return dict(
        type="FeatureCollection",
        source="unit test",
        features=[feature("M_COVR", sh.box(-400, -400, 400, 400), CATCOV=1), *layers],
    )


def window(*layers, crossing=False):
    return Chart(data(*layers)).local(HOME, VESSEL, crossing)


def trial(w, course=0, heading=None):
    ne = np.array([[0.0, 0.0], unit(np.radians(course)) * 15])
    return w.assess(
        ne,
        np.full(2, np.radians(course if heading is None else heading)),
        ne[-1] * 2,
        "power",
        np.array([0.0, 15.0]),
    )


def route(w, polar=None, motion=True):
    track = WaterTrack()
    p = track.update(
        10,
        View(Pose(35, 129, 0, 0, 0), CFG.camera(640, 360), CFG),
        np.zeros(2),
        ecef(HOME.latlon(np.array([24.0, 0.0]))),
        np.zeros((360, 640), bool),
        1.2,
        2,
        heading=0,
        motion=MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
        if motion
        else None,
        polar=polar,
        chart=w,
    )
    return p, track.method


class ChartTests(unittest.TestCase):
    def test_crossing_uses_heading_even_with_current(self):
        lane = feature("TSSLPT", ORIENT=0, CATTSS=1)
        self.assertIsNone(trial(window(lane), 70, 90))
        w = window(lane, crossing=True)
        self.assertIsNotNone(trial(w, 70, 90))
        self.assertIsNone(trial(w, 90, 60))
        self.assertIsNone(trial(w, 180))
        self.assertIsNotNone(trial(w, 354))
        self.assertIsNone(
            trial(
                window(lane, feature("TSEZNE", sh.box(-30, 13, 30, 17)), crossing=True),
                90,
            )
        )

    def test_sweep_between_samples_and_lookahead(self):
        for x in (7, 25):
            w = window(feature("TSELNE", sh.LineString([(x, -20), (x, 20)])))
            self.assertIsNone(trial(w))
            self.assertEqual(w.refused["power"], "TSELNE")
        self.assertIsNone(trial(window(feature("LNDARE", sh.box(6, 2, 10, 4)))))
        self.assertIsNone(trial(window(feature("DEPARE", DRVAL1=0))))
        self.assertIsNotNone(trial(window(feature("DEPARE", DRVAL1=100))))

    def test_reference_warning_precedes_tactical_rejection(self):
        w = window(feature("TSELNE", sh.LineString([(220, -30), (220, 30)])))
        self.assertIsNotNone(trial(w))
        self.assertIsNone(w.reference_warning(np.array([150.0, 0.0])))
        warning = w.reference_warning(np.array([550.0, 0.0]))
        self.assertEqual(warning["reason"], "TSELNE")
        self.assertAlmostEqual(warning["distance_m"], 220 - w.radius, 1)

    def test_unconfirmed_zones(self):
        for f in [
            feature("TSSLPT", CATTSS=1),
            feature("TSSLPT", ORIENT=0, CATTSS=2),
            feature("FAIRWY", TRAFIC=1),
            feature("FAIRWY", sh.box(-25, -25, 25, 25)),
            feature("PRCARE"),
            feature("TSSCRS"),
            feature("ISTZNE"),
        ]:
            self.assertIsNone(trial(window(f)))

    def test_starboard_reverses_with_direction_and_rejects_crossing(self):
        w = window(feature("FAIRWY", TRAFIC=4))
        self.assertLess(trial(w, 10), trial(w, 350))
        self.assertLess(trial(w, 190), trial(w, 170))
        self.assertIsNone(trial(w, 90))
        path, _ = route(w)
        self.assertGreater(path["ne"][-1, 1], 0.2)

    def test_both_planners_and_missing_motion(self):
        along = window(feature("TSSLPT", CATTSS=1, ORIENT=0))
        wrong = window(feature("TSSLPT", CATTSS=1, ORIENT=180))
        for polar in (None, TEST_POLAR):
            self.assertIsNotNone(route(along, polar)[0])
            self.assertEqual(route(wrong, polar), (None, "chart_hold"))
            self.assertEqual(route(along, polar, False), (None, "missing_motion"))

    def test_new_separator_changes_both_paths(self):
        w = window(feature("TSELNE", sh.LineString([(15, -2), (15, 0)])))
        for polar in (None, TEST_POLAR):
            path, _ = route(w, polar)
            self.assertIsNotNone(path)
            self.assertGreater(
                sh.LineString(path["ne"]).distance(sh.Point(15, 0)), w.radius - 0.01
            )

    def test_parallel_traffic_and_non_impediment(self):
        w = window(feature("TSSLPT", CATTSS=1, ORIENT=0), crossing=True)
        ship = SimpleNamespace(
            ne=np.array([-40.0, 10.0]),
            velocity=np.array([1.0, 0.0]),
            mmsi="abc",
            radius=5,
            info={},
        )
        w.protect(SimpleNamespace(ships=[ship]))
        self.assertIsNone(trial(w, 90))
        self.assertEqual(w.refused["power"], "non_impede")
        self.assertEqual(w.report(np.eye(2))["protected"], ["abc"])

    def test_gps_entry_exit_coverage_hole_and_body_rotation(self):
        c = Chart(
            data(
                feature("M_COVR", sh.box(5, -2, 10, 2), CATCOV=2),
                feature("TSSLPT", CATTSS=1, ORIENT=0),
            )
        )
        w = c.local(HOME, VESSEL)
        self.assertIsNone(trial(w))
        self.assertEqual(w.refused["power"], "coverage")
        for e, inside, status in [
            (0, True, "active"),
            (30, False, "active"),
            (450, False, "outside"),
        ]:
            at = Local(*HOME.latlon(np.array([0.0, e])))
            report = c.local(at, VESSEL).report(np.array([[0, -1], [1, 0]]))
            self.assertEqual(report["status"], status)
            self.assertEqual(report["nearby"][0]["inside"], inside)
            if not e:
                ring = next(x for x in report["layers"] if x["layer"] == "TSSLPT")[
                    "rings"
                ][0]
                self.assertAlmostEqual(max(p[1] for p in ring), 150, 1)

    def test_bad_data_and_session(self):
        for d in [
            {},
            data(),
            dict(type="FeatureCollection", features=[feature("FAIRWY")]),
            data(feature("TSELNE")),
        ]:
            with self.assertRaises(ValueError):
                Chart(d)
        app = Dashboard(Profile.load(Path("configs/vessel.yaml")), Path("out"))
        app.set_chart(dict(data=data(feature("FAIRWY"))))
        self.assertEqual(json.loads(app.snapshot())["chart"]["status"], "waiting")
        with self.assertRaises(ValueError):
            app.set_chart(dict(crossing=True))
        app.mode = "sensor"
        app.session = "a"
        app.destination = (35.0, 129.0)
        app.set_chart(dict(crossing=True, session="a"))
        self.assertTrue(app.crossing)
        with self.assertRaises(ValueError):
            app.set_chart(dict(clear=True))
        app.set_destination(dict(clear=True, session="a"))
        self.assertIsNone(app.crossing)

    def test_sensor_only_engine(self):
        p = Profile.load(Path("configs/vessel.yaml"))
        p.vessel = VESSEL
        timeline = Timeline(
            None,
            CFG,
            rows=[
                dict(
                    timestamp=t,
                    lat=35,
                    lon=129,
                    heading_deg=0,
                    ref="True",
                    pitch_deg=0,
                    roll_deg=0,
                )
                for t in [9.8, 10.0, 10.2]
            ],
        )
        engine = Engine(p, detector=SimpleNamespace(predict=lambda image: []))
        state = engine.process([], timeline, 10, chart=Chart(data(feature("FAIRWY"))))
        self.assertTrue(state["chart"]["nearby"][0]["inside"])
        json.dumps(state, allow_nan=False)
