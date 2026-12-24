"""Build frame times from video PTS and match Osean GPX and observation timestamps."""

import argparse
import csv
import json
import math
import os
import subprocess
import zipfile
from bisect import bisect_left
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET


def stamp(text):
    dt = datetime.fromisoformat(text.strip())
    if not dt.tzinfo:
        raise ValueError("Timezone required, e.g. +09:00 or Z")
    return dt.timestamp()


def utc(t):
    return datetime.fromtimestamp(t, UTC).isoformat()


def track(file):
    root = ET.parse(file).getroot()
    tracks = root.findall(".//{*}trk")
    if len(tracks) != 1:
        raise ValueError("Select one Osean track")
    pts = []
    for p in tracks[0].findall(".//{*}trkpt"):
        text = p.findtext("{*}time")
        if not text:
            continue
        lat, lon = float(p.attrib["lat"]), float(p.attrib["lon"])
        if abs(lat) <= 90 and abs(lon) <= 180:
            pts.append((stamp(text), lat, lon))
    if not pts:
        raise ValueError("No timed GPX positions")
    return sorted(pts)


def nearest(points, t, limit):
    i = bisect_left(points, (t,))
    p = min(points[max(0, i - 1) : i + 1], key=lambda p: abs(t - p[0]), default=None)
    return p if p and abs(t - p[0]) <= limit else None


def origin(path, explicit):
    if explicit:
        return stamp(explicit), "explicit"
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "format_tags=creation_time:stream_tags=creation_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    for obj in [data.get("format", {}), *data.get("streams", [])]:
        if text := obj.get("tags", {}).get("creation_time"):
            return stamp(text), "creation_time (verify camera clock)"
    raise ValueError(
        "No creation_time. Supply --start with first frame time and time zone."
    )


def timeline(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "default=noprint_wrappers=1",
        str(path),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            first = last = None
            for line in proc.stdout:
                if not line.startswith("best_effort_timestamp_time="):
                    continue
                value = float(line.split("=", 1)[1])
                if not math.isfinite(value) or (last is not None and last > value):
                    raise ValueError("Broken frame timestamps")
                if first is None:
                    first = value
                last = value
                yield value - first
            if proc.wait() or first is None:
                raise ValueError("Video decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def index(z, name):
    for n, line in enumerate(z.open(name + ".jsonl"), 1):
        r = json.loads(line)
        if name == "positions":
            own = r.get("own") or {}
            yield (
                r["timestamp"],
                n,
                own.get("lat", ""),
                own.get("lon", ""),
                len(r["targets"]),
            )
        elif name == "radar":
            yield (r["timestamp"], n)
        elif r.get("type") == "position" and r.get("src") == 205:
            yield (r["timestamp"], n, r["lat"], r["lon"])


def align(
    video, out, *, start=None, offset=0, ppm=0, gpx=None, observation=None, gap=5
):
    if not all(math.isfinite(v) for v in [offset, ppm, gap]) or gap < 0 or ppm <= -1e6:
        raise ValueError("Clock parameters")
    base, source = origin(video.resolve(), start)
    app = track(gpx) if gpx else []
    pos = gps = radar = []
    if observation:
        with zipfile.ZipFile(observation) as z:
            pos, gps, radar = [
                sorted(index(z, k)) for k in ("positions", "seatalk", "radar")
            ]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = {"frames": 0, "app": 0, "ais": 0, "gps": 0, "radar": 0}
    with (out / "frames.part").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "timestamp",
                "utc",
                "pts_s",
                "app_utc",
                "app_dt_s",
                "app_lat",
                "app_lon",
                "seatalk_line",
                "gps_dt_s",
                "lat",
                "lon",
                "positions_line",
                "ais_dt_s",
                "ais_count",
                "radar_line",
                "radar_dt_s",
            ]
        )
        for i, pts in enumerate(timeline(video.resolve())):
            t = base + offset + pts * (1 + ppm / 1e6)
            a = nearest(app, t, gap)
            b = nearest(gps, t, 0.5)
            c = nearest(pos, t, 1.25)
            d = nearest(radar, t, 0.2)
            counts["frames"] += 1
            for k, p in [("app", a), ("gps", b), ("ais", c), ("radar", d)]:
                if p:
                    counts[k] += 1
            writer.writerow(
                [i, f"{t:.6f}", utc(t), f"{pts:.6f}"]
                + ([utc(a[0]), round(a[0] - t, 6), a[1], a[2]] if a else [""] * 4)
                + ([b[1], round(b[0] - t, 6), b[2], b[3]] if b else [""] * 4)
                + ([c[1], round(c[0] - t, 6), c[4]] if c else [""] * 3)
                + ([d[1], round(d[0] - t, 6)] if d else [""] * 2)
            )
    meta = {
        "source": source,
        "video": video.name,
        "observation": observation.name if observation else None,
        "gpx": gpx.name if gpx else None,
        "offset_s": offset,
        "ppm": ppm,
        "app_max_gap_s": gap,
        "first": utc(base + offset),
        "last": utc(t),
        "matches": counts,
    }
    (out / "alignment.json").write_text(json.dumps(meta, indent=2))
    (out / "frames.part").replace(out / "frames.csv")
    return meta


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpx", type=Path)
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--offset", type=float, default=0)
    parser.add_argument("--ppm", type=float, default=0)
    parser.add_argument("--gap", type=float, default=5)
    print(json.dumps(align(**vars(parser.parse_args())), indent=2))
