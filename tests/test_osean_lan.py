"""Phone updates, projected chart layers and protection against stale responses."""

import hashlib
import json
import socket
import ssl
import tempfile
import time
import unittest
from unittest.mock import patch

from occnet.route.osean_lan import Underway, overlay, serve

ROW = {
    "boat": "boat",
    "recording": True,
    "time": 100,
    "lat": 35,
    "lon": 129,
    "version": 1,
    "route": {"model": "wind", "points": [[35, 129], [35.001, 129]]},
}


def scene(info):
    return {
        "timestamp": 100,
        "pose": {"lat": 35, "lon": 129, "heading": 90},
        "center": [35, 129],
        "vessel": {"beam_m": 3, "length_m": 9},
        "osean": info,
        "areas": [[[20, 10], [30, 10], [25, 20]]],
        "cells": [{"sources": ["bow"]}],
        "cameras": {
            "bow": {
                "status": "ok",
                "lens": "calibrated",
                "visibility": "ok",
                "plan": {
                    "status": "water",
                    "candidate": [[0, 0], [40, 0]],
                    "sail": {"status": "water", "candidate": [[0, 0], [40, 20]]},
                },
            }
        },
        "propulsion": ["power", "sail"],
        "route_camera": {"raw": "bow"},
    }


class UnderwayTests(unittest.TestCase):
    def setUp(self):
        self.feed = Underway("boat")
        self.feed.accept(ROW, 100)
        self.info, self.follower = self.feed.snapshot(100)
        self.info["status"] = "active"
        self.feed.observe(scene(self.info))
        self.update = dict(ROW, time=101)
        del self.update["route"]

    def test_wgs84_and_hull_intersection(self):
        reply = self.feed.accept(self.update, 101)
        self.assertEqual([p["mode"] for p in reply["paths"]], ["power"])
        lat, lon = reply["paths"][0]["points"][-1]
        self.assertAlmostEqual(lat, 35, 6)
        self.assertGreater(lon, 129)
        ring = reply["nets"][0]
        self.assertEqual(ring[0], ring[-1])
        self.assertLess(max(p[0] for p in ring), 35)
        self.assertIs(self.feed.snapshot(101)[1], self.follower)

    def test_revision_reset_and_late_frame(self):
        revision = dict(self.update, version=2, route=dict(ROW["route"], model="new"))
        self.assertEqual(self.feed.accept(revision, 101)["status"], "waiting")
        self.feed.observe(scene(self.info))
        self.assertFalse(self.feed.accept(revision, 101)["paths"])
        self.assertEqual(self.feed.snapshot(101)[0]["model"], "new")
        self.assertIsNot(self.feed.snapshot(101)[1], self.follower)
        self.feed.reset()
        self.assertIsNone(self.feed.snapshot(101)[1])
        self.feed.accept(ROW, 100)
        self.feed.observe(scene(self.info))
        self.assertFalse(self.feed.accept(self.update, 101)["paths"])

    def test_same_version_must_not_silently_keep_a_different_route(self):
        for route in [None, dict(ROW["route"], model="different")]:
            with self.assertRaises(ValueError):
                self.feed.accept(dict(self.update, route=route), 101)

    def test_simplification_cannot_hide_a_net_intersection(self):
        state = scene(self.info)
        state["propulsion"] = ["power"]
        # Hull buffer is 5.743 m. The displayed chord clears it but the
        # original bend at 20 m cuts into it before simplification.
        state["areas"] = [[[20, 5.8], [30, 10], [25, 20]]]
        plan = state["cameras"]["bow"]["plan"]
        self.assertTrue(overlay(state)["paths"])
        plan["candidate"] = [[0, 0], [20, 0.15], [40, 0]]
        self.assertFalse(overlay(state)["paths"])

    def test_phone_motion_is_display_only(self):
        self.feed.accept(dict(self.update, sog_kn=5.6, cog_deg=98), 101)
        info, _ = self.feed.snapshot(101)
        self.assertEqual((info["sog_kn"], info["cog_deg"]), (5.6, 98))
        with self.assertRaises(ValueError):
            self.feed.accept(dict(self.update, cog_deg=-1), 101)

    def test_invalid_input_and_expiry(self):
        for mod in [
            {"boat": "other"},
            {"recording": False},
            {"lat": 100},
            {"version": 0},
            {"time": 99},
            {"time": 110},
            {"time": 60},
            {"lat": True},
            {"time": 100, "lon": 130},
        ]:
            with self.assertRaises(ValueError):
                self.feed.accept(dict(self.update, **mod), 101)
        self.assertEqual(self.feed.snapshot(113)[0]["status"], "stale_gps")
        with patch("time.monotonic", return_value=self.feed.received + 7):
            self.assertIsNone(self.feed.snapshot(101)[1])
        self.assertFalse(self.feed.accept(dict(self.update, time=107), 107)["nets"])

    def test_unusable_camera_and_jump(self):
        self.assertFalse(self.feed.accept(dict(self.update, lat=36), 101)["paths"])
        for change in [
            {"lens": "estimated"},
            {"visibility": "fog"},
            {"status": "missing"},
        ]:
            state = scene(self.info)
            state["cameras"]["bow"].update(change)
            self.assertEqual(overlay(state)["status"], "no_camera")
        state = scene(self.info)
        state["cells"][0]["sources"].append("other")
        self.assertFalse(overlay(state)["nets"])

    def test_no_route_still_requires_local_fix(self):
        self.feed.accept(dict(self.update, version=2, route=None), 101)
        info, follower = self.feed.snapshot(101)
        self.assertIsNone(follower)
        state = scene(info)
        self.assertTrue(overlay(state)["nets"])
        self.assertFalse(overlay(state)["paths"])
        state["pose"]["lat"] = 35.01
        self.assertEqual(overlay(state)["status"], "gps_mismatch")

    def test_reject_public_binding(self):
        with self.assertRaises(ValueError), serve(self.feed, "8.8.8.8", None):
            self.fail("public listener")

    def test_paired_tls_session(self):
        feed = Underway("boat")
        with (
            tempfile.TemporaryDirectory() as folder,
            serve(feed, "127.0.0.1", folder, port=0) as (qr, pair),
        ):
            self.assertTrue(qr.is_file())
            self.assertEqual(pair["boat"], hashlib.sha256(b"boat").hexdigest())
            # Trust this temporary certificate by fingerprint, as OccLink does.
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with (
                socket.create_connection(
                    (pair["host"], pair["port"]), timeout=3
                ) as raw,
                ctx.wrap_socket(raw) as sock,
                sock.makefile("rb") as stream,
            ):
                self.assertEqual(
                    hashlib.sha256(sock.getpeercert(True)).hexdigest(), pair["pin"]
                )

                def send(row):
                    sock.sendall(json.dumps(row).encode() + b"\n")

                send({"token": pair["token"]})
                send(dict(ROW, time=time.time()))
                self.assertEqual(json.loads(stream.readline())["status"], "waiting")
                info, follower = feed.snapshot(time.time())
                self.assertIsNotNone(follower)
                feed.observe(
                    dict(scene(dict(info, status="active")), timestamp=time.time())
                )
                send(dict(self.update, time=time.time()))
                self.assertTrue(json.loads(stream.readline())["paths"])
                send(dict(self.update, version=2, route=None, time=time.time()))
                self.assertFalse(json.loads(stream.readline())["paths"])
                self.assertEqual(feed.snapshot(time.time())[0]["status"], "no_route")
                send(dict(ROW, boat="other", time=time.time()))
                self.assertEqual(stream.readline(), b"")
                self.assertEqual(feed.snapshot(time.time())[0]["status"], "waiting")
        self.assertFalse(qr.exists())
