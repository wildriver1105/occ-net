"""Read back complete records incrementally. Never infer upstream delivery from row sequence."""

import json
import math
import os
import statistics
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def paths():
    return {
        "seatalk": sorted((ROOT.parent / "axiom").glob("*/seatalk-*.jsonl")),
        **{
            name: sorted((ROOT / name).glob(name + "-*.jsonl"))
            for name in ("bridge", "positions", "radar")
        },
        "bev": sorted((ROOT / "bev").glob("*/bev.jsonl")),
    }


class Audit:
    def __init__(self):
        self.offsets = {}
        self.last = None
        self.sequence = None
        self.session = None
        self.offset = deque(maxlen=300)
        self.stats = {"rows": 0, "invalid": 0, "backwards": 0, "gaps": 0, "max_gap": 0}

    def scan(self, files):
        s = self.stats
        for path in files:
            pos = self.offsets.get(path, 0)
            if path.stat().st_size <= pos:
                continue
            with path.open("rb") as f:
                f.seek(pos)
                while True:
                    line = f.readline()
                    if not line.endswith(b"\n"):
                        break
                    pos += len(line)
                    try:
                        row = json.loads(line)
                        stamp = float(row["timestamp"])
                        if not math.isfinite(stamp) or stamp < 1e9:
                            raise ValueError()
                    except (ValueError, TypeError, KeyError):
                        s["invalid"] += 1
                        continue
                    if self.last is not None:
                        delta = stamp - self.last
                        if delta < 0:
                            s["backwards"] += 1
                        s["max_gap"] = max(s["max_gap"], round(delta, 4))
                    self.last = stamp
                    if "sequence" in row:
                        n = row["sequence"]
                        if (
                            self.sequence is not None
                            and self.session == path.parent
                            and n != self.sequence + 1
                            and n != 0
                        ):
                            s["gaps"] += 1
                        self.sequence = n
                        self.session = path.parent
                    s.setdefault("first", stamp)
                    s["last"] = stamp
                    s["rows"] += 1
                    if (
                        row.get("type") == "systime"
                        and row.get("src") == 205
                        and isinstance(row.get("sec"), (float, int))
                        and isinstance(row.get("days"), int)
                    ):
                        self.offset.append(stamp - (row["days"] * 86400 + row["sec"]))
                    if row.get("type") == "ais_raw":
                        s["ais_raw"] = s.get("ais_raw", 0) + 1
                    if row.get("type") == "position":
                        s["gps"] = s.get("gps", 0) + 1
                    if row.get("phone") or (row.get("osean") or {}).get("gps_time"):
                        s["app_rows"] = s.get("app_rows", 0) + 1
                    if row.get("type") == "canhealth":
                        for k in ["rxMissed", "netDrops"]:
                            if k in row:
                                s.setdefault(k + "_initial", row[k])
                                s[k] = row[k]
                self.offsets[path] = pos
        if self.offset:
            s["clock_ms"] = round(statistics.median(self.offset) * 1000, 1)
        s["files"] = len(files)
        return s


if __name__ == "__main__":
    os.umask(0o077)
    streams = {}
    while True:
        data = {
            name: streams.setdefault(name, Audit()).scan(files)
            for name, files in paths().items()
        }
        out = ROOT / "journal.tmp"
        out.write_text(json.dumps({"time": time.time(), "streams": data}))
        out.replace(ROOT / "journal.json")
        time.sleep(5)
