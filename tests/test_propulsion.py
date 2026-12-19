"""Session selection, persistence and independent live-camera paths."""

from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock
import unittest

import numpy as np

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.engine import Engine, Exposure
from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard
from occnet.route.navigation import Local, Timeline


class PropulsionTest(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(Path("configs/vessel.yaml"))
        v = self.profile.vessel
        v.maneuver = Scenario().limits
        v.length_m = 2
        v.beam_m = 1.2
        v.gnss_frd_m = [0, 0, 0]
        bow = self.profile.cameras["bow"]
        bow.position_frd_m = [0, 0, -1]
        bow.pitch_deg = 0
        bow.flex_mode = "off"

    def test_session_only_selection(self):
        d = Dashboard(self.profile, Path("out"))
        d.mode = "demo"
        d.session = "live"
        for modes in (["power", "sail"], ["sail"], ["power"]):
            d.set_propulsion(dict(session="live", modes=modes))
            self.assertEqual(d.propulsion, tuple(modes))
        for req in (
            dict(session="old", modes=["sail"]),
            dict(session="live", modes=[]),
            dict(session="live", modes=["auto"]),
        ):
            with self.assertRaises(ValueError):
                d.set_propulsion(req)
        self.assertEqual(d.propulsion, ("power",))

    def test_profile_and_modes(self):
        self.assertIsNone(self.profile.vessel.polar)
        self.profile.vessel.polar = TEST_POLAR
        profile = Profile.parse(asdict(self.profile))
        self.assertEqual(profile.vessel.polar, TEST_POLAR)
        engine = Engine(profile, scene=Mock(), detector=Mock())
        image = np.zeros((360, 640, 3), np.uint8)
        scene = np.zeros((360, 640, 4), np.uint8)
        scene[:, :, 0] = 255
        engine.scene.predict.return_value = scene
        engine.detector.predict.return_value = []
        engine.surfaces["bow"].update = Mock(
            return_value=(
                np.zeros((360, 640), np.uint8),
                [],
                dict(visibility="ok", objects=[]),
            )
        )
        engine.rails["bow"].update = Mock(
            return_value=(None, np.zeros((360, 640), bool))
        )
        goal = Local(35, 129).latlon(np.array([30.0, 0.0]))

        def frame(t, modes):
            rows = [
                dict(
                    timestamp=t,
                    lat=35,
                    lon=129,
                    ref="True",
                    heading_deg=0,
                    roll_deg=0,
                    pitch_deg=0,
                ),
                dict(
                    timestamp=t,
                    type="wind",
                    ref="True(water)",
                    speed_kn=6,
                    angle_deg=90,
                ),
                dict(timestamp=t, type="rot", rot_degmin=0),
                dict(timestamp=t, type="stw", stw_kn=1.5),
                dict(timestamp=t, type="current", ref="True", set_deg=90, drift_kn=0),
            ]
            timeline = Timeline(None, profile.settings("bow"), rows=rows)
            state = engine.process(
                [Exposure("bow", t, image)],
                timeline,
                t,
                destination=goal,
                propulsion=modes,
            )
            return state["cameras"]["bow"]["plan"]

        both = frame(0, ("power", "sail"))
        self.assertTrue(both["candidate"])
        self.assertTrue(both["sail"]["candidate"])
        self.assertIsNot(engine.water["bow"], engine.sailing["bow"])
        self.assertNotIn("sail", frame(0.1, ("power",)))
        sail = frame(0.2, ("sail",))
        self.assertNotIn("candidate", sail)
        self.assertTrue(sail["sail"]["candidate"])
        profile.vessel.polar = None
        absent = frame(0.3, ("power", "sail"))
        self.assertTrue(absent["candidate"])
        self.assertEqual(absent["sail"]["method"], "missing_polar")
