"""Read-only Signal K contract, clock alignment and occupancy regression tests."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.destination import WaterTrack
from occnet.bev.engine import Engine, Exposure
from occnet.bev.maneuver import MotionInput
from occnet.bev.occupancy import Field, Hazards
from occnet.bev.profile import Profile
from occnet.bev.radar import Scan, Mount, Format
from occnet.bev.radar_pb2 import RadarMessage
from occnet.bev.server import gateway
from occnet.bev.signalk import Endpoint, Receiver, Feed, BASE
from occnet.farms.detect import Contact
from occnet.route.navigation import Local, Pose, Timeline, Unavailable, ecef
from occnet.route.projection import View, Settings

CAPS = dict(
    spokesPerRevolution=2048,
    maxSpokeLength=1024,
    hasDoppler=True,
    legend=dict(
        pixelColors=16,
        strongReturn=13,
        targetBorder=17,
        dopplerApproaching=18,
        dopplerReceding=19,
        historyStart=20,
    ),
)


def msg(t, marks, angle=0, span=100):
    data = bytearray(101)
    for i, code in marks.items():
        data[i] = code
    packet = RadarMessage()
    s = packet.spokes.add(angle=angle, range=span, data=bytes(data))
    if t is not None:
        s.time = round(t * 1000)
    return packet.SerializeToString()


class RadarTests(unittest.TestCase):
    def setUp(self):
        self.fmt = Format({}, CAPS)
        self.scan = Scan(self.fmt, Mount())
        self.pose = Pose(35, 129, 0, 0, 0)
        self.nav = SimpleNamespace(pose=lambda t: self.pose)
        self.origin = Local(35, 129)
        self.vessel = SimpleNamespace(gnss_frd_m=[0, 0, 0], length_m=2, beam_m=1.2)

    def layer(self, t, heading=0):
        return self.scan.sample(t, self.nav, self.vessel, self.origin, heading)

    def test_legend_and_distinct_directions(self):
        self.scan.add(
            msg(10, {4: 15, 5: 17, 7: 18, 8: 18, 10: 19, 11: 20, 12: 21}, 512), 10
        )
        raw = self.scan.sample(10).report()
        self.assertFalse(raw["aligned"])
        self.assertEqual(raw["occupied"], 0)
        self.assertEqual(raw["echoes"], 4)
        self.assertEqual(raw["points"][1], [0, 70, 255, 1, 0, 18])
        self.assertEqual(raw["points"][-1], [0, 100, 255, -1, 0, 19])
        fused = self.layer(10).report()
        self.assertEqual(fused["occupied"], 2)
        self.assertEqual((fused["approaching"], fused["receding"]), (2, 1))

    def test_time_and_range_changes(self):
        self.scan.add(msg(10, {10: 15}), 10)
        self.assertEqual(len(self.layer(10).occupied()), 0)
        self.scan.add(msg(12.5, {10: 15}), 12.6)
        np.testing.assert_array_equal(self.layer(12.6).occupied(), [[10, 0]])
        self.assertFalse(self.layer(16).report()["echoes"])
        self.scan.add(msg(13, {10: 15}, span=200), 13)
        self.assertFalse(self.layer(13).report()["occupied"])
        self.scan.add(msg(None, {10: 1}), 14)
        self.scan.add(msg(1, {7: 18}), 14)
        self.scan.add(msg(18, {7: 18}), 14)
        self.scan.add(msg(14, {7: 18}, angle=2048), 14)
        self.assertEqual(self.scan.status(14)["rejected"], 3)
        self.assertEqual(self.scan.status(14)["unstamped"], 1)
        self.assertFalse(self.layer(13).report()["echoes"])

    def test_turn_heading_mount_and_missing_pose(self):
        self.scan = Scan(self.fmt, Mount(2, 1, 3, 90))
        self.scan.add(msg(10, {10: 15}), 10)
        self.assertEqual(self.layer(11, 90).report()["points"][0][:2], [110, -20])
        self.nav.pose = lambda t: Pose(35, 129, 0, 0, 30)
        self.assertAlmostEqual(
            self.layer(11).returns[0, 1], 10 + np.cos(np.pi / 6) + 1.5
        )

        def missing(t):
            raise Unavailable("gap")

        self.nav.pose = missing
        result = self.layer(11).report()
        self.assertEqual((result["skipped"], result["echoes"]), (1, 0))

    def test_late_packets_and_weak_echo_cannot_restore_a_contact(self):
        self.scan.add(msg(12, {12: 1}), 12)
        self.scan.add(msg(11, {12: 15}), 12.1)
        layer = self.layer(12.1)
        layer.match([[12, 0]])
        self.assertEqual(layer.report()["points"][0][-1], 1)
        self.assertFalse(layer.report()["occupied"])
        self.scan.add(msg(12.2, {}), 12.2)
        self.assertFalse(self.layer(12.3).report()["echoes"])

    def test_unknown_scale_cannot_steer(self):
        self.scan = Scan(Format(dict(spokesPerRevolution=2048), {}), Mount())
        for t in [10, 12]:
            self.scan.add(msg(t, {12: 255}), t)
        self.assertFalse(self.layer(12).report()["occupied"])
        self.assertFalse(self.scan.fmt.doppler)
        with self.assertRaises(ValueError):
            self.scan.add(b"\xff", 10)
        with self.assertRaises(ValueError):
            self.scan.add("json", 10)
        with self.assertRaises(ValueError):
            Mount(height=-1)

    def test_camera_corroboration_on_vessel_grid(self):
        profile = Profile.load(Path("configs/vessel.yaml"))
        profile.vessel.gnss_frd_m = [0, 0, 0]
        cfg = profile.settings("bow")
        timeline = Timeline(
            None,
            cfg,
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
                for t in [9.9, 10, 10.1]
            ],
        )
        view = View(self.pose, cfg.camera(640, 360), cfg)
        u, v = view.project(np.array([[22.0, 0.0, 0.0]]))[0]
        frame = Exposure(
            "bow", 10, np.zeros((360, 640, 3), np.uint8), [Contact(u, v, 0.95, 0.91)]
        )
        self.scan.add(msg(10, {22: 14}), 10)
        state = Engine(profile).process([frame], timeline, 10, radar=self.scan)
        self.assertEqual(state["radar_layer"]["matched"], 1)
        self.assertEqual(state["cameras"]["bow"]["radar_columns"], 1)
        self.assertEqual(state["radar_layer"]["points"][0][4], 1)
        json.dumps(state, allow_nan=False)

    def test_neural_crests_preserved_and_routes_changed(self):
        cfg = Settings(height_m=1, hfov_deg=100)
        view = View(self.pose, cfg.camera(640, 360), cfg)
        ne = np.array([[6, 8], [6.3, 8], [6, 8.3]])
        f = Field()
        for t in [9.9, 10]:
            visual, _ = f.estimate(
                t, view, 0, ne, *[np.full(3, x) for x in (0.4, 0.45, 0.5, 0.98, 32)]
            )
        self.scan.add(msg(10, {11: 18, 12: 18}), 10)
        hazard = Hazards.fuse(visual, self.layer(10).occupied())
        self.assertIs(hazard.crests, visual.crests)
        self.assertIsNone(visual.solids)
        goal = ecef(view.local.latlon(np.array([24.0, 0.0])))
        motion = MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
        for polar in (None, TEST_POLAR):

            def route(h):
                return WaterTrack().update(
                    10,
                    view,
                    np.zeros(2),
                    goal,
                    np.zeros((360, 640), bool),
                    1.2,
                    2,
                    heading=0,
                    motion=motion,
                    polar=polar,
                    hazards=h,
                )

            direct = route(visual)
            self.assertIsNone(hazard.assess(direct["ne"], 1.2, 2))
            detour = route(hazard)
            self.assertIsNotNone(detour)
            self.assertIsNotNone(hazard.assess(detour["ne"], 1.2, 2))

    def test_signal_k_variants_and_read_only_origin(self):
        ep = Endpoint("127.0.0.1", 3000)
        key = "r"
        for devices, suffix in [
            ([dict(id=key, maxSpokeLen=1024)], "stream"),
            ({key: {}}, "spokes"),
        ]:
            with patch.object(ep, "get", side_effect=[devices, CAPS]):
                fmt, url, _ = ep.resolve(key)
                self.assertTrue(fmt.doppler)
                self.assertEqual(url, f"ws://127.0.0.1:3000{BASE}/r/{suffix}")
        with patch.object(
            ep,
            "get",
            side_effect=[{key: dict(spokeDataUrl="ws://example.org/data")}, CAPS],
        ):
            with self.assertRaises(ValueError):
                ep.resolve(key)
        with patch.object(
            ep,
            "get",
            side_effect=[{key: dict(spokeDataUrl="ws://127.0.0.1:4001/data")}, CAPS],
        ):
            with patch.object(ep, "headers", return_value={"Authorization": "private"}):
                self.assertEqual(ep.resolve(key)[2], {})

    def test_disabled_is_blank_and_replay_isolated(self):
        receiver = Receiver()
        state = b'{"mode":"stop"}'
        self.assertEqual(receiver.decorate(state), state)
        with self.assertRaises(ValueError):
            receiver.control(dict(action="connect", host="8.8.8.8", port=123), gateway)
        feed = receiver.feed = Feed(None, "test", Mount())
        feed.scan = self.scan
        self.scan.add(msg(10, {11: 18, 12: 18}), 10)
        with patch("occnet.bev.signalk.time.time", return_value=10):
            self.assertIn("layer", json.loads(receiver.decorate(state))["radar"])
            for mode in ("demo", "replay"):
                self.assertNotIn(
                    "layer",
                    json.loads(receiver.decorate(json.dumps(dict(mode=mode))))["radar"],
                )
        with patch("occnet.bev.signalk.time.time", return_value=16):
            self.assertEqual(
                json.loads(receiver.decorate(state))["radar"]["status"], "stale"
            )
        receiver.close()
        self.assertEqual(receiver.decorate(state), state)
