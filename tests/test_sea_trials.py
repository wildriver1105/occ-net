"""Local test inputs only. No camera or production catalogue required."""

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from data_storage import copy_new, digest
from sea_trials import connect, index_buoy, inventory, register, sample, verify


class Trials(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "sessions"
        self.src = self.base / "capture"
        self.src.mkdir()
        self.photo = self.src / "bow.JPG"
        self.photo.write_bytes(b"frame")
        (self.src / "a.csv").write_text("t,wind")
        self.db = connect(self.root)
        self.addCleanup(self.db.close)

    def add(self, run="bow", voyage="v1", split="val"):
        return register(
            self.db,
            self.root,
            run,
            self.src,
            trip=(
                voyage,
                "boat1",
                "2026-12-14T09:00:00+09:00",
                "camera-A",
                "sail",
                "bay",
                split,
            ),
        )

    def records(self, approved=False):
        out = io.StringIO()
        with redirect_stdout(out):
            inventory(self.db, approved)
        return [json.loads(s) for s in out.getvalue().splitlines()]

    def test_duplicate_and_voyage(self):
        self.add()
        self.assertEqual(self.add("aft", split=None), (0, "val", 2))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM files").fetchone()[0], 2)
        self.assertEqual(self.records()[0]["started_utc"], "2026-12-14T00:00:00+00:00")
        with self.assertRaises(ValueError):
            self.add("starboard", split="test")
        with self.assertRaises(sqlite3.IntegrityError):
            self.add()
        self.assertEqual(len(self.records()), 4)
        self.photo.write_bytes(b"new")
        self.assertEqual((self.root / "runs/bow/raw/bow.JPG").read_bytes(), b"frame")
        verify(self.db, self.root)

    def test_split_rollback(self):
        self.add()
        (self.src / "a.csv").write_text("other")
        self.photo.rename(self.src / "different-name.mp4")
        with self.assertRaisesRegex(ValueError, "crosses"):
            self.add("other", "trip2", "train")
        self.assertFalse((self.root / "runs/other/raw").exists())
        self.assertEqual(len(list(self.root.glob("store/*/*"))), 2)
        self.assertEqual(len(self.records()), 2)
        self.photo = self.src / "different-name.mp4"
        self.photo.write_bytes(b"new")
        self.add("other", "trip2", "train")
        verify(self.db, self.root)

    def test_review_snapshots(self):
        self.add()
        self.assertEqual(self.records(True), [])
        labels = self.base / "edits"
        labels.mkdir()
        for n, decision in enumerate(["approved", "hold", "approved"], 1):
            (labels / "annotations.txt").write_text(str(n))
            self.assertEqual(
                register(
                    self.db, self.root, "bow", labels, decision=decision, note="recheck"
                )[0],
                n,
            )
            self.assertEqual(
                [r["revision"] for r in self.records(True)], [] if n == 2 else [0, 0, n]
            )
        self.assertEqual(len(self.records()), 5)
        self.assertEqual(
            (self.root / "runs/bow/review-0001/annotations.txt").read_text(), "1"
        )
        verify(self.db, self.root)
        (self.root / "runs/bow/review-0002/annotations.txt").unlink()
        with self.assertRaises(OSError):
            verify(self.db, self.root)

    def test_reference_split_and_isolation(self):
        m = self.base / "manifest.jsonl"
        m.write_text(
            json.dumps(
                dict(
                    source=self.photo.name,
                    group="clip",
                    split="train",
                    sha256=digest(self.photo),
                )
            )
        )
        index_buoy(self.db, self.root, self.src, m)
        with self.assertRaisesRegex(ValueError, "crosses"):
            self.add()
        self.add(split="train")
        self.assertFalse((self.root / "runs/bow/raw/bow.JPG").samefile(self.photo))
        verify(self.db, self.root)

    def test_training_sample(self):
        def selection(limit):
            out = io.StringIO()
            with redirect_stdout(out):
                sample(self.db, limit)
            return [json.loads(row) for row in out.getvalue().splitlines()]

        labels = self.base / "labels"
        labels.mkdir()
        (labels / "a.txt").write_text("labels")
        (self.src / "duplicate.png").write_bytes(self.photo.read_bytes())
        (self.src / "second.jpg").write_bytes(b"another frame")
        self.add(split="train")
        self.assertEqual(selection(20), [])
        register(self.db, self.root, "bow", labels, note="ok", decision="approved")
        self.assertEqual(len(selection(20)), 2)
        self.assertEqual(selection(1), selection(20)[:1])
        for frame in self.src.glob("*"):
            frame.write_bytes(b"validation")
        self.add("external", "v2", "val")
        register(self.db, self.root, "external", labels, note="ok", decision="approved")
        self.assertEqual(len(selection(20)), 2)
        register(self.db, self.root, "bow", labels, note="hold", decision="hold")
        self.assertEqual(selection(20), [])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.add("../escape")
        (self.src / "link").symlink_to("bow.JPG")
        with self.assertRaises(ValueError):
            self.add()
        self.assertEqual(self.records(), [])

    def test_portable_copy(self):
        dst = self.base / "dest"
        with patch("data_storage.sys.platform", "linux"):
            copy_new(self.photo, dst)
            with self.assertRaises(FileExistsError):
                copy_new(self.photo, dst)
        dst.write_bytes(b"edit")
        self.assertEqual(self.photo.read_bytes(), b"frame")
