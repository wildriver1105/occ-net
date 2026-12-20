"""Phone updates, projected chart layers and protection against stale responses."""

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
