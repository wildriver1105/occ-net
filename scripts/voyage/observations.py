"""Durable observation boundaries and a restartable, local-only ZIP exporter."""

import csv
import fcntl
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import journal

OUT = ROOT / "observations"


def utc(t):
    return datetime.fromtimestamp(t, UTC).isoformat()


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def sessions():
    return sorted(OUT.glob("obs-*.json"), reverse=True)


def status():
    items = [json.loads(p.read_text()) for p in sessions()[:5]]
    return {
        "active": items[0]["id"] if items and not items[0].get("end") else None,
        "items": items,
    }


def mark(action, expected):
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = status()["active"]
        now = time.time()
        if action == "start" and current is None:
            key = datetime.fromtimestamp(now, UTC).strftime("obs-%Y%m%dT%H%M%S-%fZ")
            save(
                OUT / (key + ".json"),
                {"id": key, "start": now, "start_utc": utc(now), "state": "active"},
            )
        elif action == "stop" and current and expected == current:
            path = OUT / (current + ".json")
            item = json.loads(path.read_text())
            if now < item["start"]:
                raise ValueError("clock")
            item.update(end=now, end_utc=utc(now), state="pending")
            save(path, item)
        else:
            raise ValueError("changed")
        return status()


def space(extra=0):
    if shutil.disk_usage(OUT).free < 20 * 1024**3 + extra:
        raise OSError("space")


def export(item):
    start, end = item["start"], item["end"]
    target = OUT / (item["id"] + ".zip")
    part = target.with_suffix(".part")
    space()
    data = dict(
        item,
        streams={},
        video=[],
        format_version=1,
        state="saved",
        clock="Unix UTC seconds, [start,end)",
    )
    with zipfile.ZipFile(
        part, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for kind, files in journal.paths().items():
            report = data["streams"][kind] = {"rows": 0, "invalid": 0}
            with z.open(kind + ".jsonl", "w", force_zip64=True) as out:
                for path in files:
                    if path.stat().st_mtime < start - 2:
                        continue
                    with path.open("rb") as f:
                        for line in f:
                            if not line.endswith(b"\n"):
                                break
                            try:
                                row = json.loads(line)
                                stamp = float(row["timestamp"])
                            except (TypeError, KeyError, ValueError):
                                report["invalid"] += 1
                                continue
                            if not start <= stamp < end:
                                continue
                            if report["rows"] % 20000 == 0:
                                space()
                            report.setdefault("first", stamp)
                            report["last"] = stamp
                            report["rows"] += 1
                            if (row.get("osean") or {}).get("gps_time"):
                                report["app_rows"] = report.get("app_rows", 0) + 1
                            out.write(line)
        for path in sorted((ROOT / "video").glob("ray-*/*/*.csv")):
            if path.stat().st_mtime < start - 2:
                continue
            with path.open() as f:
                stamps = [
                    float(r["received_utc_s"])
                    for r in csv.DictReader(f)
                    if r.get("received_utc_s")
                ]
            if not stamps or stamps[0] >= end or stamps[-1] < start:
                continue
            movie = path.with_suffix(".mkv")
            if time.time() - movie.stat().st_mtime < 12:
                raise BlockingIOError()
            space(movie.stat().st_size)
            data["video"].append(
                {
                    "file": str(movie.relative_to(ROOT)),
                    "start": stamps[0],
                    "end": stamps[-1],
                    "whole_segment": True,
                }
            )
            for src in (path, movie):
                z.write(
                    src, str(src.relative_to(ROOT)), compress_type=zipfile.ZIP_STORED
                )
        # Include the latest available chart at start and each subsequent refresh.
        charts = sorted((ROOT / "charts").glob("chart-*.json"))
        files = [p for p in charts if p.stat().st_mtime <= start][-1:]
        files.extend(p for p in charts if start < p.stat().st_mtime < end)
        data["charts"] = []
        for chart in files:
            space(chart.stat().st_size)
            name = "charts/" + chart.name
            z.write(chart, name)
            data["charts"].append(name)
        z.writestr("manifest.json", json.dumps(data, indent=2))
    with zipfile.ZipFile(part) as z:
        if z.testzip() is not None:
            raise OSError("crc")
    with part.open("rb") as saved:
        os.fsync(saved.fileno())
    part.replace(target)
    return {
        "file": target.name,
        "bytes": target.stat().st_size,
        "rows": data["streams"]["seatalk"]["rows"],
        "clips": len(data["video"]),
    }


def run():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    while True:
        for path in sessions():
            item = json.loads(path.read_text())
            if item["state"] not in ("pending", "retry") or time.time() < max(
                item["end"] + 6, item.get("retry_after", 0)
            ):
                continue
            try:
                result = export(item)
                item.update(result, state="saved")
            except BlockingIOError:
                item.update(state="pending", retry_after=time.time() + 8)
            except Exception as exc:  # noqa: BLE001 - isolate stream failure, log type only
                item.update(
                    state="retry",
                    reason=type(exc).__name__,
                    retry_after=time.time() + 45,
                )
            finally:
                (OUT / (item["id"] + ".part")).unlink(missing_ok=True)
            save(path, item)
        time.sleep(2)


if __name__ == "__main__":
    run()
