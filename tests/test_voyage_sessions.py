import csv
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.voyage import align, journal, observations, positions


class Sessions(unittest.TestCase):
    def test_two_observations_and_stale_button(self):
        with (
            TemporaryDirectory() as d,
            patch.object(observations, "OUT", Path(d)),
            patch.object(observations, "space"),
        ):
            with patch.object(
                observations.time, "time", side_effect=[100, 103, 105, 106, 108]
            ):
                first = observations.mark("start", None)["active"]
                closed = observations.mark("stop", first)["items"][0]
                second = observations.mark("start", None)["active"]
                self.assertNotEqual(first, second)
                with self.assertRaises(ValueError):
                    observations.mark("stop", first)
                self.assertEqual(second, observations.status()["active"])
                closed2 = observations.mark("stop", second)["items"][0]
            path = Path(d) / "sensor"
            path.write_text(
                "".join(json.dumps({"timestamp": i}) + "\n" for i in range(110))
            )
            with patch.object(
                observations.journal, "paths", return_value={"seatalk": [path]}
            ):
                for item in [closed, closed2]:
                    saved = observations.export(item)
                    with zipfile.ZipFile(Path(d) / saved["file"]) as archive:
                        self.assertIsNone(archive.testzip())
                        self.assertEqual(
                            [
                                json.loads(r)["timestamp"]
                                for r in archive.open("seatalk.jsonl")
                            ],
                            list(range(item["start"], item["end"])),
                        )
                        self.assertEqual(
                            json.loads(archive.read("manifest.json"))["id"], item["id"]
                        )

    def test_readback_partial_line(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "records"
            path.write_bytes(b'{"timestamp":1700000000,"sequence":1}\n{"timestamp":')
            check = journal.Audit()
            self.assertEqual(check.scan([path])["rows"], 1)
            with path.open("ab") as f:
                f.write(b'1700000001,"sequence":3}\n')
            stats = check.scan([path])
            self.assertEqual(
                (stats["rows"], stats["invalid"], stats["gaps"]), (2, 0, 1)
            )

    def test_stale_own_and_target(self):
        state = {"packets": {"position": {"lat": 33, "lon": 126, "timestamp": 999}}}
        entry = {"lat": 33, "lon": 126.001, "posAt": 999, "mmsi": 123}
        data = {
            "at": 1000,
            "targets": [entry, dict(entry, stale=True, mmsi=456), entry],
        }
        x = positions.combine(state, data, 1000)
        self.assertEqual(len(x["targets"]), 1)
        self.assertTrue(90 < x["targets"][0]["distance_m"] < 100)
        self.assertIsNone(positions.combine(state, data, 1010)["own"])
        self.assertFalse(positions.combine(state, data, 1010)["targets"])

    def test_frame_clock(self):
        with (
            TemporaryDirectory() as d,
            patch.object(align, "timeline", return_value=[0, 0.25, 2.5]),
        ):
            root = Path(d)
            gpx = root / "track.gpx"
            gpx.write_text(
                '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg><trkpt lat="33" lon="126"><time>2026-01-01T00:00:00Z</time></trkpt></trkseg></trk></gpx>'
            )
            with self.assertRaises(ValueError):
                align.stamp("2026-01-01T09:00:00")
            out = root / "out"
            info = align.align(
                root / "input.mp4",
                out,
                start="2026-01-01T09:00:00+09:00",
                gpx=gpx,
                gap=1,
            )
            self.assertEqual(info["matches"]["app"], 2)
            with (out / "frames.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[2]["app_lat"], "")
            self.assertAlmostEqual(
                float(rows[1]["timestamp"]) - float(rows[0]["timestamp"]), 0.25
            )
