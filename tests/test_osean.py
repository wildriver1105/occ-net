"""Exercise Osean's read contracts without live accounts or boat data."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import socket
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from typer.testing import CliRunner

from occnet.bev.canoe import Scenario, TEST_POLAR
from occnet.bev.engine import Engine, Exposure
from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard
from occnet.cli import app
from occnet.route.navigation import Local, Timeline
from occnet.route.osean import Config, Feed, Hold, gps, request
from occnet.route.osean_lan import Underway, overlay

ORIGIN = Local(35, 129)


def pos(n, e=0):
    return ORIGIN.latlon(np.array([n, e], float))


def model(name="wind", hours=4, compare=False, points=None):
    pts = points or [pos(0), pos(100), pos(100, 90)]
    return dict(
        model=name,
        summary=dict(hours=hours),
        ok=True,
        compare=compare,
        path=dict(lat=[p[0] for p in pts], lon=[p[1] for p in pts]),
    )


class Server:
    def __init__(self):
        self.device = dict(id="dev", status="active", boatId="boat", logIntervalSec=60)
        self.route = dict(
            id="route",
            boatId="boat",
            voyageId="trip",
            name="연습",
            results=[model(), model("alt", 5), model("test", 1, True)],
        )
        self.trip = dict(planId="route", status="planned", routeStatus="computed")
        self.calls = []
        self.fix(time.time())

    def fix(self, t, n=0, e=0):
        ts = datetime.fromtimestamp(t, timezone.utc).isoformat()
        self.latest = dict(
            values=[
                dict(path="nav/0/" + k, ts=ts, value=v)
                for k, v in zip(("lat", "lon"), pos(n, e))
            ]
        )

    def __call__(self, token, path, body):
        self.calls.append(path)
        assert token == "test-credential"
        if path == "/api/iot/devices/dev":
            return self.device
        if path == "/api/iot/devices/dev/latest":
            return self.latest
        doc = dict(path="boats/boat/routePlans/route", exists=True, data=self.route)
        if path == "/api/db/query":
            assert body["q"]["parent"] == "boats/boat/routePlans"
            return dict(docs=[doc])
        assert path == "/api/db/get"
        if body["path"] == "boats/boat/voyages/trip":
            return dict(path=body["path"], exists=True, data=self.trip)
        assert body["path"] == doc["path"]
        return doc


class OseanTests(unittest.TestCase):
    def setUp(self):
        token = patch.dict(os.environ, OSEAN_ID_TOKEN="test-credential")
        token.start()
        self.addCleanup(token.stop)
        self.server = Server()
        self.feed = Feed(Config("dev", "route"), self.server)
        self.profile = Profile.load(Path("configs/vessel.yaml"))
        self.profile.vessel = replace(
            self.profile.vessel,
            gnss_frd_m=[0, 0, 0],
            maneuver=Scenario().limits,
            polar=TEST_POLAR,
        )
        mask = np.zeros((360, 640, 4), np.uint8)
        mask[:, :, 0] = 255
        self.engine = Engine(
            self.profile,
            detector=SimpleNamespace(predict=lambda img: []),
            scene=SimpleNamespace(predict=lambda img: mask.copy()),
        )
        self.engine.surfaces["bow"] = SimpleNamespace(
            update=lambda *a, **kw: (
                np.zeros((360, 640), bool),
                [],
                dict(visibility="ok", objects=[]),
            )
        )
        self.t = time.time()

    def drive(self, n=0, e=0, video=False):
        self.t += 0.2
        t = self.t
        lat, lon = pos(n, e)
        rows = [
            dict(
                timestamp=s,
                lat=lat,
                lon=lon,
                heading_deg=0,
                ref="True",
                pitch_deg=0,
                roll_deg=0,
            )
            for s in (t - 0.2, t, t + 0.2)
        ]
        rows.extend(
            [
                dict(
                    type="wind",
                    ref="True(water)",
                    timestamp=t - 0.1,
                    speed_kn=6,
                    angle_deg=90,
                ),
                dict(type="stw", timestamp=t - 0.1, stw_kn=4),
                dict(type="rot", timestamp=t - 0.1, rot_degmin=0),
                dict(
                    type="current", timestamp=t - 0.1, ref="True", drift_kn=0, set_deg=0
                ),
            ]
        )
        sensors = Timeline(None, self.profile.settings("bow"), rows=rows)
        frames = (
            [Exposure("bow", t, np.zeros((360, 640, 3), np.uint8))] if video else []
        )
        state = self.engine.process(
            frames,
            sensors,
            t,
            osean=self.feed.snapshot(t),
            propulsion=("power", "sail"),
        )
        payload = json.dumps(state, allow_nan=False)
        self.assertNotIn("test-credential", payload)
        return state

    def test_recording_phone_replaces_the_plan_and_rechecks_local_gps(self):
        self.feed = Underway("boat")
        row = dict(
            boat="boat",
            time=self.t,
            lat=35,
            lon=129,
            recording=True,
            version=1,
            route=dict(model="wind", points=[pos(0), pos(100), pos(100, 90)]),
        )
        self.feed.accept(row, self.t)
        state = self.drive(video=True)
        self.assertEqual(state["destination"]["latlon"], pos(100))
        self.assertEqual(state["osean"]["status"], "active")
        state["cameras"]["bow"]["lens"] = "calibrated"
        self.assertEqual(
            {p["mode"] for p in overlay(state)["paths"]}, {"power", "sail"}
        )
        self.feed.accept(
            dict(
                row,
                version=2,
                time=self.t,
                route=dict(model="new", points=[pos(0), pos(80)]),
            ),
            self.t,
        )
        self.assertEqual(self.drive()["destination"]["latlon"], pos(80))
        state = self.drive(80)
        self.assertEqual(state["osean"]["status"], "gps_mismatch")
        self.assertNotIn("destination", state)

    def test_fix_and_both_planners_turn_at_next_waypoint(self):
        self.feed.refresh()
        state = self.drive(video=True)
        self.assertEqual(state["osean"]["model"], "wind")
        self.assertAlmostEqual(state["osean"]["cloud_remaining_m"], 190, 1)
        self.assertEqual(state["destination"]["latlon"], pos(100))
        plan = state["cameras"]["bow"]["plan"]
        for path in (plan, plan["sail"]):
            self.assertTrue(path.get("candidate"), path["method"])
        self.assertEqual(self.drive(97)["destination"]["latlon"], pos(100, 90))
        arrived = self.drive(100, 90)
        self.assertEqual(arrived["osean"]["status"], "arrived")
        self.assertFalse(arrived["route"])

    def test_live_revision_and_completion(self):
        self.feed.refresh()
        self.drive(50)
        self.server.route.update(
            pick="motor",
            results=[model(), model("fast", 5, True, [pos(50), pos(80, 50)])],
        )
        self.feed.refresh()
        self.assertEqual(self.drive(50)["destination"]["latlon"], pos(80, 50))
        self.server.trip["status"] = "completed"
        self.feed.refresh()
        self.assertNotIn("destination", self.drive(55))

    def test_cloud_matches_app_alternative_selection(self):
        # Both options can use the same weather model. The app keys the
        # alternative by "alt" and excludes it from the default ranking.
        alt = dict(model(hours=1, points=[pos(0), pos(80, 50)]), alt=True)
        self.server.route.update(results=[alt, model()])
        for pick, expected in [
            (None, pos(100)),
            ("wind", pos(100)),
            ("alt", pos(80, 50)),
        ]:
            self.server.route.update(pick=pick)
            self.feed.refresh()
            self.assertEqual(self.drive()["destination"]["latlon"], expected)

    def test_missed_waypoint_waits_for_replan_instead_of_reversing(self):
        self.feed.refresh()
        self.assertEqual(self.drive(83)["destination"]["latlon"], pos(100))
        state = self.drive(119)
        self.assertEqual(state["osean"]["status"], "missed_waypoint")
        self.assertFalse(state["route"])
        self.assertNotIn("destination", state)
        self.server.route.update(results=[model(points=[pos(119), pos(200)])])
        self.feed.refresh()
        self.assertEqual(self.drive(119)["destination"]["latlon"], pos(200))

    def test_ordered_selection_and_no_stale_manual_goal(self):
        self.feed = Feed(Config("dev"), self.server)
        self.feed.refresh()
        preview = self.drive()["osean"]
        self.assertEqual(preview["latlon"], pos(0))
        opts = preview["plans"]
        self.assertEqual(opts, [dict(id="route", name="연습")])
        monitor = Dashboard(self.profile, Path("out"))
        monitor.osean_config = self.feed.config
        monitor.osean_feed = self.feed
        monitor.mode = "sensor"
        monitor.session = "test"
        for req in [
            dict(session="test", plan="else"),
            dict(session="old", plan="route"),
        ]:
            with self.assertRaises(ValueError):
                monitor.set_osean(req)
        with self.assertRaises(ValueError):
            monitor.set_destination(dict(session="test", lat=0, lon=0))
        monitor.set_osean(dict(session="test", plan="route"))
        self.feed.refresh()
        self.assertEqual(self.drive()["osean"]["status"], "active")
        monitor.set_osean(dict(session="test", plan=None))
        self.assertNotIn("destination", self.drive())

    def test_gps_inconsistent_stale_and_foreign(self):
        self.server.latest["values"][0]["ts"] = "2026-01-01T00:00:00Z"
        with self.assertRaises(Hold):
            gps(self.server.latest)
        self.server.fix(time.time() - 180)
        self.feed.refresh()
        self.assertEqual(self.drive()["osean"]["status"], "stale_gps")
        self.server.fix(time.time(), 2000)
        self.feed.refresh()
        self.assertEqual(self.drive()["osean"]["status"], "gps_mismatch")
        self.server.fix(time.time() - 20)
        self.feed.refresh()
        self.assertEqual(self.drive()["osean"]["status"], "bad_fix")
        self.server.device["boatId"] = "changed"
        self.feed.refresh()
        self.assertEqual(self.drive()["osean"]["status"], "wrong_boat")

    def test_hold_missing_forecast_and_invalid_path(self):
        for route, expected in [
            (dict(results=[]), "no_route"),
            (dict(isArchived=True), "inactive"),
            (dict(boatId="other"), "wrong_boat"),
            (dict(results=[dict(model(), path=dict(lat=[1, 2], lon=[1]))]), "invalid"),
        ]:
            self.server = Server()
            self.server.route.update(route)
            self.feed = Feed(Config("dev", "route"), self.server)
            self.feed.refresh()
            self.assertEqual(self.drive()["osean"]["status"], expected)
        with self.assertRaises(ValueError):
            Config("dev", "../other")

    def test_token_file_rotation_and_no_device_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "osean.json"
            path.write_text(
                json.dumps(
                    dict(
                        status="active",
                        access="read",
                        deviceId="dev",
                        boatId="boat",
                        deviceKey="osd_dummy",
                    )
                )
            )
            token = Path(tmp) / "token"
            token.write_text("osd_dummy")
            c = Config.from_link(path, "route", token)
            self.assertNotIn("dummy", repr(c))
            self.feed = Feed(c, self.server)
            self.feed.refresh()
            self.assertEqual(self.drive()["osean"]["status"], "auth")
            self.assertFalse(self.server.calls)
            token.write_text("test-credential")
            self.feed.refresh()
            self.assertEqual(self.drive()["osean"]["status"], "active")
            self.feed.call = lambda *_: (_ for _ in ()).throw(TimeoutError("secret"))
            self.feed.refresh()
            self.assertFalse(self.drive()["route"])

    def test_ambiguous_crossing_and_off_route(self):
        self.server.route["results"] = [
            model(points=[pos(-50, -50), pos(50, 50), pos(50, -50), pos(-50, 50)])
        ]
        self.feed.refresh()
        self.assertEqual(self.drive()["osean"]["status"], "ambiguous")
        self.assertEqual(self.drive(200)["osean"]["status"], "off_route")

    def test_no_redirects_and_no_device_write(self):
        with patch("occnet.route.osean.HTTPSConnection") as client:
            conn = client.return_value
            conn.getresponse.return_value.status = 302
            with self.assertRaises(Hold):
                request("dummy", "/api/iot/devices/dev")
            conn.request.assert_called_once()
            self.assertEqual(conn.request.call_args.args[0], "GET")
            conn.close.assert_called_once()

    def test_timeout_and_failed_login(self):
        self.feed.refresh()
        with patch(
            "occnet.route.osean.time.monotonic", return_value=time.monotonic() + 18
        ):
            self.assertEqual(self.drive()["osean"]["status"], "stale")
        self.feed.call = lambda *_: (_ for _ in ()).throw(Hold("auth"))
        self.feed.refresh()
        state = self.drive()
        self.assertEqual(state["osean"]["status"], "auth")
        self.assertFalse(state["route"])

    def test_position_sampling_and_high_rate_mismatch(self):
        self.feed.refresh()
        for n in range(85):
            self.drive()
        self.server.fix(time.time() + 0.1, 180)
        self.feed.refresh()
        # Snapshot was from before we had local history, so still use travel allowance.
        self.assertEqual(self.drive()["osean"]["status"], "active")
        with patch("occnet.route.osean.time.time", return_value=self.t):
            self.server.fix(self.t, 180)
            self.feed.refresh()
            state = self.drive()
        self.assertGreater(state["osean"]["aligned_delta_m"], 170)
        self.assertNotIn("destination", state)

    def test_long_leg_and_dense_points(self):
        self.server.route["results"] = [model(points=[pos(0), pos(25000)])]
        self.feed.refresh()
        state = self.drive()
        self.assertTrue(state["osean"]["intermediate"])
        self.assertAlmostEqual(state["destination"]["distance_m"], 10000, 0)
        self.server.route["results"] = [
            model(points=[pos(0), pos(1), pos(2), pos(3), pos(30)])
        ]
        self.feed.refresh()
        for _ in range(5):
            self.assertEqual(self.drive()["osean"]["index"], 1)

    def test_sensor_dashboard_with_axiom_monitor(self):
        self.check_sensor_dashboard(phone=False)

    def test_sensor_dashboard_with_underway_phone(self):
        self.check_sensor_dashboard(phone=True)

    def check_sensor_dashboard(self, phone):
        client, peer = socket.socketpair()
        with (
            tempfile.TemporaryDirectory() as folder,
            client,
            peer,
            patch("occnet.farms.stream.socket.create_connection", return_value=client),
            patch("occnet.route.osean.request", self.server),
        ):
            monitor = Dashboard(self.profile, Path(folder))
            monitor.axiom = True
            monitor.osean_config = Config("dev", "route")
            if phone:
                monitor.osean_config = Config("dev", boat="boat")
                monitor.underway = Underway("boat")
                fix = dict(
                    boat="boat",
                    recording=True,
                    lat=35,
                    lon=129,
                    time=time.time(),
                    version=1,
                )
                route = dict(model="wind", points=[pos(0), pos(100)])
                monitor.underway.accept(dict(fix, route=route), time.time())
            try:
                monitor.control(dict(mode="sensor", host="192.168.1.2", port=11050))
                peer.settimeout(3)
                peer.sendall(
                    b'{"type":"hello","proto":1,"name":"seatalk","raw":false}\n'
                )
                self.assertEqual(peer.recv(32), b"RAW ON\n")
                for _ in range(60):
                    for row in [
                        dict(type="raw", on=True),
                        dict(type="position", lat=35, lon=129),
                        dict(type="heading", heading_deg=0, ref="True"),
                        dict(type="attitude", pitch_deg=0, roll_deg=0),
                    ]:
                        peer.sendall((json.dumps(row) + "\n").encode())
                    time.sleep(0.05)
                    state = json.loads(monitor.snapshot())
                    if "destination" in state:
                        break
                self.assertEqual(state.get("status"), "ok", state.get("message"))
                self.assertEqual(state["osean"]["status"], "active")
                self.assertTrue(state["axiom"]["raw"])
                self.assertEqual(state["destination"]["latlon"], list(pos(100)))
                log = next(Path(folder).glob("*/bev.jsonl")).read_text()
                self.assertNotIn("test-credential", log)
                self.assertNotIn("path", json.loads(log.splitlines()[-1])["osean"])
                if phone:
                    self.assertFalse(self.server.calls)
                    self.assertEqual(state["osean"]["source"], "app")
                    reply = monitor.underway.accept(fix, time.time())
                    self.assertEqual(reply["status"], "active")
                    self.assertFalse(reply["paths"] or reply["nets"])
                    peer.shutdown(socket.SHUT_WR)
                    monitor.worker.join(3)
                    self.assertEqual(json.loads(monitor.snapshot())["status"], "error")
                    self.assertEqual(
                        monitor.underway.accept(fix, time.time())["status"], "waiting"
                    )
                    peer.settimeout(1)
                    self.assertEqual(peer.recv(256), b"")
            finally:
                monitor.close()
                monitor.radar.close()

    def test_source_conflicts(self):
        for extra in (["--axiom-src", "2"], ["--resonance"], ["--video", "bow=a"]):
            result = CliRunner().invoke(app, ["bev", "--osean-device", "dev", *extra])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn(
                "navigation inputs" if "--video" in extra else "Select only one",
                result.output,
            )
