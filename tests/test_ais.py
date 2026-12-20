"""Synthetic gateway payloads, sensor alignment and two timed planners."""

from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import unittest
from types import SimpleNamespace

import numpy as np

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.destination import WaterTrack
from occnet.bev.engine import Engine, Exposure
from occnet.bev.maneuver import MotionInput, KNOT
from occnet.bev.profile import Profile
from occnet.bev.radar import Format, Mount, Scan
from occnet.bev.radar_pb2 import RadarMessage
from occnet.bev.traffic import Traffic, closest
from occnet.farms.stream import Receiver
from occnet.route.ais import decode
from occnet.route.navigation import Local, Pose, Timeline, ecef
from occnet.route.projection import Settings, View

ORIGIN = Local(35, 129)
POSE = Pose(35, 129, 0, 0, 0)
CFG = Settings(height_m=1, hfov_deg=100)


def report(n=20, e=0, cog=180, sog=0.8, t=10, mmsi=211111111, b=False, tx=0):
    lat, lon = ORIGIN.latlon(np.array([n, e]))
    raw = bytearray(27 if b else 28)
    struct.pack_into(
        "<BIiiBHH",
        raw,
        0,
        18 if b else 1,
        mmsi,
        round(lon * 1e7),
        round(lat * 1e7),
        1,
        65535 if cog is None else round(math.radians(cog) * 1e4),
        65535 if sog is None else round(sog * 100),
    )
    raw[20] = tx << 3
    return dict(
        type="ais_raw",
        pgn=129039 if b else 129038,
        timestamp=t,
        src=3,
        len=len(raw),
        hex=raw.hex(),
    )


def nav(*rows, speed=0.8):
    base = [
        dict(
            timestamp=t,
            lat=35,
            lon=129,
            heading_deg=0,
            ref="True",
            pitch_deg=0,
            roll_deg=0,
        )
        for t in (9.8, 10, 10.2)
    ]
    if speed is not None:
        base.append(
            dict(
                type="cogsog", timestamp=9.8, cog_deg=0, sog_kn=speed / KNOT, ref="True"
            )
        )
    return Timeline(None, CFG, rows=[*base, *rows])


class AISTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(Path("configs/vessel.yaml"))
        self.v = replace(
            self.profile.vessel,
            gnss_frd_m=[0, 0, 0],
            length_m=2,
            beam_m=1.2,
            ais_clearance_m=2,
        )
        self.profile.vessel = self.v

    def test_gateway(self):
        for b in (True, False):
            p = decode(report(b=b), 10)
            self.assertAlmostEqual(p.cog, 180, 2)
            self.assertAlmostEqual(p.sog, 0.8)
            self.assertEqual(p.mmsi, "211111111")
            self.assertAlmostEqual(ORIGIN.ne(ecef([p.lat, p.lon]))[0], 20, 2)
        for row in (
            report(tx=2),
            report(tx=3),
            report(tx=4),
            dict(report(), hex="FF" * 28),
            dict(report(), len=29),
            dict(report(), pgn=129041),
            dict(report(), hex="zz" * 28),
        ):
            self.assertIsNone(decode(row, 10))
        with self.assertRaises(ValueError):
            replace(self.v, own_mmsi="ABC")
        with self.assertRaises(ValueError):
            replace(self.v, ais_horizon_s=float("nan"))

    def test_own_mmsi_no_future_and_stale(self):
        time = nav(report(n=300, t=11), report(t=9))
        ship = Traffic(time, 10, ORIGIN, self.v).ships[0]
        self.assertAlmostEqual(ship.info["range_m"], 19.2, 2)
        self.assertFalse(Traffic(time, 8, ORIGIN, self.v).ships)
        self.assertFalse(Traffic(time, 57, ORIGIN, self.v).ships)
        self.assertFalse(
            Traffic(time, 10, ORIGIN, replace(self.v, own_mmsi="211111111")).ships
        )
        receiver = Receiver(CFG)
        receiver.append(report(t=1))
        receiver.append(dict(type="heading", timestamp=35))
        self.assertEqual(len(receiver.ais_rows), 1)
        receiver.append(dict(type="heading", timestamp=55))
        self.assertFalse(receiver.ais_rows)

    def test_jump_rejected_then_original_track_reacquired(self):
        timeline = nav(report(t=9), report(n=400, t=9.9), report(n=19, t=10.1))
        snapshot = Traffic(timeline, 10, ORIGIN, self.v).report(np.eye(2))
        json.dumps(snapshot, allow_nan=False)
        info = snapshot["targets"][0]
        self.assertTrue(info["jump"])
        self.assertAlmostEqual(info["range_m"], 19.2, 2)
        self.assertFalse(Traffic(timeline, 10.1, ORIGIN, self.v).ships[0].info["jump"])

    def test_cpa_overtaking_crossing_parallel_past(self):
        for r, v, cpa, tcpa in (
            ([100, 2], [-2, 0], 2, 50),
            ([10, 10], [-1, -1], 0, 10),
            ([20, 0], [0, 0], 20, None),
            ([20, 0], [2, 0], 20, -10),
        ):
            self.assertEqual(closest(np.array(r), np.array(v)), (cpa, tcpa))
        info = Traffic(nav(report()), 10, ORIGIN, self.v).ships[0].info
        self.assertTrue(info["alert"])
        self.assertAlmostEqual(info["tcpa_s"], 12.5, 2)
        self.assertFalse(
            Traffic(nav(report()), 10, ORIGIN, replace(self.v, ais_horizon_s=5))
            .ships[0]
            .info["alert"]
        )
        self.assertIsNone(
            Traffic(nav(report(), speed=None), 10, ORIGIN, self.v)
            .ships[0]
            .info["cpa_m"]
        )
        self.assertIsNone(
            Traffic(nav(report(cog=None)), 10, ORIGIN, self.v).ships[0].info["tcpa_s"]
        )
        self.assertAlmostEqual(
            Traffic(nav(report(cog=None, sog=0)), 10, ORIGIN, self.v)
            .ships[0]
            .info["tcpa_s"],
            25,
            2,
        )

    def test_ais_camera_radar_one_ship_and_ambiguity(self):
        cfg = self.profile.settings("bow")
        view = View(POSE, cfg.camera(640, 360), cfg)
        maps = np.zeros((360, 640, 4), np.uint8)
        maps[:, :, 0] = 255
        x, y = np.rint(view.project(np.array([[20.0, 0.0, 0.0]]))[0]).astype(int)
        maps[y - 16 : y, x - 12 : x + 12] = [0, 255, 0, 0]
        caps = dict(
            spokesPerRevolution=2048,
            maxSpokeLength=1024,
            hasDoppler=True,
            legend=dict(
                pixelColors=16,
                strongReturn=13,
                dopplerApproaching=18,
                dopplerReceding=19,
                historyStart=20,
            ),
        )
        for code, extra, radar, cam in (
            (18, [], True, True),
            (19, [], False, True),
            (18, [report(e=0.1, mmsi=222222222)], False, False),
        ):
            scan = Scan(Format({}, caps), Mount())
            msg = RadarMessage()
            data = bytearray(101)
            data[20:22] = bytes([code, code])
            msg.spokes.add(angle=0, range=100, data=bytes(data), time=10000)
            scan.add(msg.SerializeToString(), 10)
            engine = Engine(
                self.profile,
                detector=SimpleNamespace(predict=lambda img: []),
                scene=SimpleNamespace(predict=lambda img: maps.copy()),
            )
            engine.surfaces["bow"] = SimpleNamespace(
                update=lambda *args, **kwargs: (
                    np.zeros((360, 640), bool),
                    [],
                    dict(visibility="ok", objects=[]),
                )
            )
            state = engine.process(
                [Exposure("bow", 10, np.zeros((360, 640, 3), np.uint8))],
                nav(report(), *extra),
                10,
                radar=scan,
            )
            json.dumps(state, allow_nan=False)
            targets = state["traffic"]["targets"]
            self.assertEqual(len(targets), len(extra) + 1)
            for s in targets:
                self.assertEqual(s["radar"], radar)
                self.assertEqual(s["cameras"], ["bow"] if cam else [])
            self.assertEqual(state["radar_layer"]["occupied"], 2)

    def test_between_steps_and_beyond_camera(self):
        traffic = Traffic(nav(report(n=5, e=5, cog=270, sog=1)), 10, ORIGIN, self.v)
        goal = np.array([20.0, 0.0])
        for end in (2.0, 10.0):
            self.assertIsNone(
                traffic.assess(
                    np.array([[0.0, 0.0], [end, 0.0]]), np.array([0.0, end]), goal
                )
            )

    def route(self, polar, traffic, motion=True):
        view = View(POSE, CFG.camera(640, 360), CFG)
        goal = ecef(ORIGIN.latlon(np.array([24.0, 0.0])))
        track = WaterTrack()
        path = track.update(
            10,
            view,
            np.zeros(2),
            goal,
            np.zeros((360, 640), bool),
            1.2,
            2,
            heading=0,
            motion=MotionInput(Scenario().limits, 0.8, 0, 6, 90, 0, 0, "test")
            if motion
            else None,
            polar=polar,
            traffic=traffic,
        )
        return path, track.method

    def test_both_modes_replan_or_hold(self):
        blocked = Traffic(nav(report(n=1)), 10, ORIGIN, self.v)
        encounter = Traffic(nav(report(n=22)), 10, ORIGIN, self.v)
        for polar in (None, TEST_POLAR):
            self.assertEqual(self.route(polar, blocked), (None, "ais_conflict"))
            normal, _ = self.route(polar, None)
            for scenario in (
                encounter,
                Traffic(nav(report(18, 9, 270, 0.4)), 10, ORIGIN, self.v),
                Traffic(nav(report(15, 0, 0, 0.15)), 10, ORIGIN, self.v),
            ):
                self.assertTrue(scenario.ships[0].info["alert"])
                path, _ = self.route(polar, scenario)
                self.assertGreater(path["offset_m"], normal["offset_m"] + 0.1)
                self.assertGreater(path["maneuver"]["encounter"]["separation_m"], 2)
        self.assertEqual(
            self.route(None, encounter, False), (None, "ais_missing_motion")
        )

    def test_full_length_vessel_long_approach_and_visible_prefix(self):
        vessel = replace(self.v, length_m=11.0, beam_m=3.6, ais_clearance_m=30.0)
        cfg = self.profile.settings("bow")
        view = View(POSE, cfg.camera(640, 360), cfg)
        goal = ecef(ORIGIN.latlon(np.array([1200.0, 0.0])))
        traffic = Traffic(nav(report(200, 0, 180, 2), speed=2), 10, ORIGIN, vessel)
        info = traffic.ships[0].info
        self.assertAlmostEqual(info["tcpa_s"], 50, 2)
        self.assertLess(info["cpa_m"], 0.01)
        for polar in (None, TEST_POLAR):
            track = WaterTrack()
            mask = np.zeros((360, 640), bool)

            def route(t):
                return track.update(
                    t,
                    view,
                    np.zeros(2),
                    goal,
                    mask,
                    3.6,
                    11,
                    heading=0,
                    motion=MotionInput(Scenario().limits, 2.0, 0, 6, 90, 0, 0, "test"),
                    polar=polar,
                    traffic=traffic,
                )

            path = route(10)
            self.assertTrue(path["detour"])
            nearest = path["maneuver"]["encounter"]
            self.assertGreater(nearest["separation_m"], 30)
            self.assertTrue(nearest["projected"])
            mask[320:330] = True
            self.assertIsNone(route(10.1))

    def test_fleet_broad_phase_does_not_drop_crossing_target(self):
        other = [report(5000, 20 * i, 0, 2, mmsi=220000000 + i) for i in range(100)]
        tr = Traffic(nav(*other, report(5, 500, 270, 50)), 10, ORIGIN, self.v)
        self.assertIsNone(
            tr.assess(
                np.array([[0.0, 0.0], [5.0, 0.0]]),
                np.array([0.0, 10.0]),
                np.array([5.0, 0.0]),
            )
        )

    def test_engine_routes_share_the_received_target(self):
        self.profile.vessel = replace(
            self.v,
            length_m=11,
            beam_m=3.6,
            ais_clearance_m=30,
            maneuver=Scenario().limits,
            polar=TEST_POLAR,
        )
        maps = np.zeros((360, 640, 4), np.uint8)
        maps[:, :, 0] = 255
        engine = Engine(
            self.profile,
            detector=SimpleNamespace(predict=lambda img: []),
            scene=SimpleNamespace(predict=lambda img: maps.copy()),
        )
        engine.surfaces["bow"] = SimpleNamespace(
            update=lambda *args, **kwargs: (
                np.zeros((360, 640), bool),
                [],
                dict(visibility="ok", objects=[]),
            )
        )
        sensors = nav(
            report(n=200, sog=2),
            speed=2,
            *[
                dict(
                    type="wind",
                    ref="True(water)",
                    timestamp=9.8,
                    speed_kn=6,
                    angle_deg=90,
                ),
                dict(type="stw", timestamp=9.8, stw_kn=2 / KNOT),
                dict(type="rot", timestamp=9.8, rot_degmin=0),
                dict(type="current", timestamp=9.8, ref="True", drift_kn=0, set_deg=0),
            ],
        )
        state = engine.process(
            [Exposure("bow", 10, np.zeros((360, 640, 3), np.uint8))],
            sensors,
            10,
            propulsion=("power", "sail"),
            destination=ORIGIN.latlon(np.array([1200.0, 0.0])),
        )
        json.dumps(state, allow_nan=False)
        power = state["cameras"]["bow"]["plan"]
        for route in (power, power["sail"]):
            self.assertTrue(route.get("detour"), route.get("method"))
            self.assertEqual(
                route["maneuver"]["encounter"]["mmsi"],
                state["traffic"]["targets"][0]["mmsi"],
            )
