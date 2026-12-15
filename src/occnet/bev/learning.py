"""One vote per live voyage and installation. Store absolute camera corrections."""

from dataclasses import asdict
import hashlib
import json
import sqlite3
import time
from uuid import uuid4

import numpy as np


def fingerprint(profile, name, signature):
    boat = asdict(profile.vessel)
    boat.pop("reef_kn")
    boat.pop("reef_plan")
    boat.pop("reef_sensors")
    sensors = profile.sensors.copy()
    if sensors.get("sources"):
        sensors["sources"] = {
            k: v
            for k, v in sensors["sources"].items()
            if not str(k).startswith("trim/")
        }
        if not sensors["sources"]:
            del sensors["sources"]
    camera = asdict(profile.cameras[name])
    if camera["device_name"] is None:
        del camera["device_name"]  # Preserve existing installation fingerprints.
    config = dict(
        version=1,
        vessel=boat,
        optics=signature,
        camera=camera,
        sensors=sensors,
    )
    # A JS round trip through the installation editor turns e.g. 4.0 into 4.
    numeric = json.loads(json.dumps(config, allow_nan=False), parse_int=float)
    return hashlib.sha256(json.dumps(numeric, sort_keys=True).encode()).hexdigest()


def agreement(values, current):
    offsets = np.subtract(values, current)
    conflicting = (offsets.min(axis=0) < [-0.005, -0.1]) & (
        offsets.max(axis=0) > [0.005, 0.1]
    )
    return not conflicting.any() and np.all(np.ptp(values, axis=0) <= [0.02, 0.5])


def limited(current, target):
    """Move both components by the same fraction, preserving the fitted direction."""
    change = np.subtract(target, current)
    return current + change / max(1.0, abs(change[0]) / 0.02, abs(change[1]) / 0.5)


class Ledger:
    """SQLite transactions bind a vote and its resulting revision together."""

    def __init__(self, path, vessel, *, live=False, voyage=None):
        self.live = live
        self.vessel = vessel
        self.voyage = None
        if not live:
            self.db = (
                sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
                if path.exists()
                else None
            )
            return
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
              vessel TEXT PRIMARY KEY, voyage TEXT, last_seen REAL);
            CREATE TABLE IF NOT EXISTS reef_trials (
              rig TEXT, voyage TEXT, started REAL, finished REAL,
              stage INTEGER, comparison TEXT, PRIMARY KEY(rig, voyage, started));
            CREATE TABLE IF NOT EXISTS votes (
              rig TEXT, voyage TEXT, revision INTEGER, proposal TEXT,
              result TEXT, created REAL, PRIMARY KEY(rig, voyage));
        """)
        self.voyage = "id:" + voyage if voyage else None
        self.last = None
        self.touch()

    def touch(self):
        if not self.live:
            return
        now = time.time()
        if self.last is not None and now - self.last < 60:
            return
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.voyage is None:
                prior = self.db.execute(
                    "SELECT voyage,last_seen FROM sessions WHERE vessel=?",
                    (self.vessel,),
                ).fetchone()
                # Switching video inputs or restarting the process is not a new trip.
                self.voyage = (
                    prior[0]
                    if prior and now - prior[1] < 6 * 3600
                    else "auto:" + uuid4().hex
                )
            self.db.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?,?,?)",
                (self.vessel, self.voyage, now),
            )
        self.last = now

    def close(self):
        if self.db is not None:
            self.db.close()

    def load(self, rig, baseline):
        initial = [baseline, 0.0]
        if self.db is None:
            return initial, 0, 0
        row = self.db.execute(
            "SELECT revision,result FROM votes WHERE rig=? AND result IS NOT NULL ORDER BY revision DESC LIMIT 1",
            (rig,),
        ).fetchone()
        current, revision = (json.loads(row[1]), row[0] + 1) if row else (initial, 0)
        scale, yaw = current
        if not (
            0.75 <= scale <= 1.25 and abs(scale - baseline) <= 0.12 and abs(yaw) <= 4
        ):
            raise ValueError("Invalid stored camera correction")
        count = self.db.execute(
            "SELECT COUNT(*) FROM votes WHERE rig=? AND revision=? AND proposal IS NOT NULL",
            (rig, revision),
        ).fetchone()[0]
        return current, revision, count

    def record(self, rig, baseline, revision, proposals):
        if not self.live or len(proposals) < 2:
            return "no_vote"
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            current, active, _ = self.load(rig, baseline)
            if (
                active != revision
                or self.db.execute(
                    "SELECT 1 FROM votes WHERE rig=? AND voyage=?", (rig, self.voyage)
                ).fetchone()
            ):
                return "already_recorded"
            valid = agreement(proposals, current) and all(
                0.75 <= scale <= 1.25
                and abs(scale - baseline) <= 0.12
                and abs(yaw) <= 4
                for scale, yaw in proposals
            )
            proposal = np.median(proposals, axis=0).tolist() if valid else None
            previous = self.db.execute(
                "SELECT proposal FROM votes WHERE rig=? AND revision=? ORDER BY rowid DESC LIMIT 2",
                (rig, active),
            ).fetchall()
            recent = [json.loads(x) for (x,) in previous if x is not None]
            result = None
            if valid and len(recent) == 2 and agreement(recent + [proposal], current):
                target = np.median(recent + [proposal], axis=0)
                step = limited(current, target)
                if (
                    abs(step[0] - current[0]) >= 0.005
                    or abs(step[1] - current[1]) >= 0.1
                ):
                    result = step.tolist()
            self.db.execute(
                "INSERT INTO votes VALUES (?,?,?,?,?,?)",
                (
                    rig,
                    self.voyage,
                    active,
                    json.dumps(proposal) if valid else None,
                    json.dumps(result) if result else None,
                    time.time(),
                ),
            )
            return "updated" if result else "recorded" if valid else "inconsistent"
