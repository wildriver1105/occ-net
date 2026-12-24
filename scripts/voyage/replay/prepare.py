"""Prepare local, read-only observation playback. All timestamps are Unix UTC seconds."""

import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import unicodedata
import zipfile
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree as ET

if __package__:
    from .quantum import Sweeps, report, spoke
else:
    from quantum import Sweeps, report, spoke

KST = timezone(timedelta(hours=9))


def local(t):
    return datetime.fromtimestamp(t, KST).isoformat(timespec="milliseconds")


def stamp(value):
    d = datetime.fromisoformat(value)
    if d.tzinfo is None:
        raise ValueError("Missing time zone")
    return d.timestamp()


def distance(a, b):
    x, y = map(math.radians, [a[1], b[1]])
    h = (
        math.sin((y - x) / 2) ** 2
        + math.cos(x) * math.cos(y) * math.sin(math.radians(b[2] - a[2]) / 2) ** 2
    )
    return 12742000 * math.asin(math.sqrt(min(1, h)))


def nearest(samples, t, limit):
    i = bisect_left(samples, (t,))
    pt = min(samples[max(0, i - 1) : i + 1], key=lambda s: abs(t - s[0]), default=None)
    return pt if pt and abs(pt[0] - t) <= limit else None


def write(path, obj):
    b = json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    path.write_bytes(
        gzip.compress(b, compresslevel=3, mtime=0) if path.suffix == ".gz" else b
    )


def clips(source, dest):
    result = []
    for path in sorted(p for p in source.iterdir() if p.suffix.lower() == ".mp4"):
        meta = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=duration,start_time,nb_frames,width,height,avg_frame_rate:format_tags=creation_time,timecode",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )
        s = meta["streams"][0]
        tags = meta["format"]["tags"]
        start = stamp(tags["creation_time"])
        target = dest / (path.stem + ".mp4")
        if not target.exists():
            tmp = target.with_suffix(".partial.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-c:v",
                    "copy",
                    "-map_metadata",
                    "-1",
                    "-an",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(target)

        def pts(file):
            data = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts_time,size",
                    "-of",
                    "csv=p=0",
                    str(file),
                ]
            )
            return sorted(
                (float(l.split(b",")[0]), int(l.split(b",")[1]))
                for l in data.splitlines()
                if l and l[0] in b"0123456789-"
            )

        times = pts(path)
        if (
            times != pts(target)
            or len(times) != int(s["nb_frames"])
            or times[0][0] != 0
        ):
            raise ValueError(f"Check video timeline for {path.name}")
        result.append(
            {
                "name": path.name,
                "creation": tags["creation_time"],
                "start": start,
                "end": start + float(s["duration"]),
                "timecode": tags.get("timecode"),
                "frames": len(times),
                "fps": s["avg_frame_rate"],
                "verified": True,
            }
        )
    return sorted(result, key=lambda item: item["start"])


def analyze(source, dest, archive, m, gps_source):
    gps = []
    gnss = []
    clock = []
    devices = Counter()
    for line in archive.open("seatalk.jsonl"):
        if not any(tag in line for tag in (b'"position"', b'"gnss"', b'"systime"')):
            continue
        x = json.loads(line)
        if str(x.get("src")) != gps_source:
            continue
        t = x["timestamp"]
        if x["type"] == "position":
            gps.append((t, x["lat"], x["lon"]))
        if x["type"] == "gnss":
            gnss.append((t, x["lat"], x["lon"], x["fix"], x["svs"], x["hdop"]))
            devices[x["fix"]] += 1
        if x["type"] == "systime":
            clock.append(t - x["days"] * 86400 - x["sec"])
    if not gps:
        raise ValueError("No GPS position rows for selected source")
    gps.sort()
    gnss.sort()
    tracks = []
    for file in sorted(source.glob("*.gpx")):
        for segment in ET.parse(file).iterfind(".//{*}trkseg"):
            pts = []
            for p in segment.findall("{*}trkpt"):
                pts.append(
                    (
                        stamp(p.findtext("{*}time")),
                        float(p.get("lat")),
                        float(p.get("lon")),
                    )
                )
            if not pts:
                continue
            if not all(a[0] <= b[0] for a, b in pairwise(pts)):
                raise ValueError("Non-monotonic GPX")
            track = {"file": unicodedata.normalize("NFC", file.name), "points": []}
            for i, p in enumerate(pts):
                t, lat, lon = p
                ship = nearest(gps, t, 0.75)
                fix = nearest(gnss, t, 1.5)
                row = {"i": i + 1, "time": t, "lat": lat, "lon": lon}
                if i:
                    row.update(
                        gap=round(t - pts[i - 1][0], 3),
                        jump=round(distance(p, pts[i - 1]), 2),
                    )
                if ship and m["start"] <= t < m["end"]:
                    row.update(
                        error=round(distance(p, ship), 2),
                        shipLat=ship[1],
                        shipLon=ship[2],
                        dt=round(ship[0] - t, 4),
                    )
                    if fix:
                        row.update(fix=fix[3], svs=fix[4], hdop=fix[5])
                    if i and (previous := nearest(gps, pts[i - 1][0], 0.75)):
                        row.update(shipStep=round(distance(previous, ship), 2))
                track["points"].append(row)
            values = [p["error"] for p in track["points"] if "error" in p]
            track.update(
                n=len(values),
                median=round(statistics.median(values), 2) if values else None,
                peak=max(values, default=None),
            )
            tracks.append(track)
    tracks.sort(key=lambda track: track["points"][0]["time"])
    for tr in tracks:
        valid = [p for p in tr["points"] if "error" in p]
        if not valid:
            continue
        peak = max(valid, key=lambda p: p["error"])
        pts = tr["points"]
        tr["minTrackDistance"] = round(
            min(
                distance((peak["time"], peak["lat"], peak["lon"]), g)
                for g in gps
                if pts[0]["time"] <= g[0] <= pts[-1]["time"]
            ),
            1,
        )
    with (dest / "gpx-comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as fp:
        fields = [
            "file",
            "i",
            "kst",
            "time",
            "lat",
            "lon",
            "shipLat",
            "shipLon",
            "dt",
            "error",
            "gap",
            "jump",
            "shipStep",
            "fix",
            "svs",
            "hdop",
        ]
        w = csv.DictWriter(fp, fields)
        w.writerow(
            dict(
                zip(
                    fields,
                    [
                        "GPX",
                        "순번",
                        "한국시각",
                        "Unix초",
                        "앱위도",
                        "앱경도",
                        "선박위도",
                        "선박경도",
                        "선박수신시차초",
                        "위치차이m",
                        "앱시간간격초",
                        "앱두점직선거리m",
                        "선박두점직선거리m",
                        "측위",
                        "위성수",
                        "HDOP",
                    ],
                    strict=True,
                )
            )
        )
        for tr in tracks:
            for p in tr["points"]:
                w.writerow(dict(p, file=tr["file"], kst=local(p["time"])))
    m.update(
        gpsCount=len(gps),
        fixes=dict(devices),
        latency=round(statistics.median(clock), 4) if clock else None,
        tracks=tracks,
    )
    write(dest / "gps.json.gz", gps)
    print(
        "gps",
        len(gps),
        [(x["n"], x["peak"], x["median"], x.get("minTrackDistance")) for x in tracks],
        flush=True,
    )


def sensors(z, dest):
    samples = []
    columns = [
        ("cogsog", "sog_kn"),
        ("cogsog", "cog_deg"),
        ("heading", "heading_deg"),
        ("attitude", "roll_deg"),
        ("attitude", "pitch_deg"),
        ("wind", "speed_kn"),
        ("wind", "angle_deg"),
        ("depth", "depth_m"),
        ("gnss", "svs"),
        ("gnss", "hdop"),
        ("rudder", "angle_deg"),
        ("variation", "var_deg"),
    ]
    for line in z.open("bev.jsonl"):
        row = json.loads(line)
        d = row["packets"]
        vals = [row["timestamp"]]
        for name, key in columns:
            a = d.get(name) or {}
            vals.append(
                a.get(key)
                if 0 <= a.get("age_s", 1e4) < (15 if name == "variation" else 3)
                else None
            )
        samples.append(vals)
    write(dest / "instruments.json.gz", samples)
    counts = ais_samples(z)
    write(dest / "ais.json.gz", counts)
    print("instruments", len(samples), "ais", len(counts), flush=True)


def ais_samples(z):
    targets = []
    for line in z.open("positions.jsonl"):
        r = json.loads(line)
        targets.append(
            [
                r["timestamp"],
                [
                    [
                        t["lon"],
                        t["lat"],
                        t.get("name") or t["mmsi"],
                        t.get("sogKn"),
                        t.get("posAt"),
                        t.get("cls"),
                        t.get("hdgDeg"),
                        t.get("cogDeg"),
                        str(t["mmsi"]),
                    ]
                    for t in r["targets"]
                ],
            ]
        )
    return targets


def radar(z, dest, start, yaw):
    gps = json.loads(gzip.decompress((dest / "gps.json.gz").read_bytes()))
    meters = json.loads(gzip.decompress((dest / "instruments.json.gz").read_bytes()))
    sweeps = Sweeps(gps, meters, yaw)
    last = {}
    seen = set()

    chunks = {}
    n = 0
    for line in z.open("radar.jsonl"):
        row = json.loads(line)
        packet = base64.b64decode(row["payload_b64"])
        stamp = row["timestamp"]
        src = row["src"]
        if packet[:4] == b"\x02\x00\x28\x00":
            last[src] = (stamp, report(packet))
            continue
        decoded = spoke(packet)
        if not decoded:
            continue
        seen.add(src)
        if len(seen) > 1:
            raise ValueError("Select a single radar recording")
        j, count, bins, raw = decoded
        rt, scale = last.get(src, (0, None))
        spacing = scale / bins if scale and 0 <= stamp - rt <= 4 else None
        sweeps.add(stamp, j, count, spacing, raw)
        t = round((stamp - start) * 1000)
        if t < 0:
            continue
        b = struct.pack("<IHHH", t, j, count, len(raw)) + raw
        k = t // 60000
        chunks.setdefault(k, bytearray()).extend(b)
        if t % 60000 >= 56000:
            chunks.setdefault(k + 1, bytearray()).extend(b)
        n += 1
    for k, raw in chunks.items():
        (dest / f"radar-{k}.bin.gz").write_bytes(
            gzip.compress(raw, compresslevel=2, mtime=0)
        )
    write(dest / "echoes.json.gz", sweeps.rows)
    print(
        "spokes",
        n,
        "sweeps",
        len(sweeps.rows),
        "targets",
        sum(len(r[-1]) for r in sweeps.rows),
        "spacing",
        sweeps.scales,
        flush=True,
    )
    return sorted(chunks)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(source, dest, gps_source, radar_yaw):
    os.umask(0o077)
    dest.mkdir(parents=True, exist_ok=True)
    (archive,) = source.glob("obs-*.zip")
    with zipfile.ZipFile(archive) as z:
        raw = json.loads(z.read("manifest.json"))
        m = {k: raw[k] for k in ("start", "end", "id")}
        m["clips"] = clips(source, dest)
        for c in m["clips"]:
            c["offset"] = round(c["start"] - m["start"], 6)
        if not m["clips"]:
            raise ValueError("No MP4 files")
        if any(a["end"] > b["start"] for a, b in pairwise(m["clips"])):
            raise ValueError("Overlapping camera clips")
        if gps_source is None:
            ids = {
                str(json.loads(l)["src"])
                for l in z.open("seatalk.jsonl")
                if b'"position"' in l and json.loads(l).get("type") == "position"
            }
            if len(ids) != 1:
                raise ValueError("Choose --gps-source from " + str(sorted(ids)))
            gps_source = ids.pop()
        m.update(gpsSource=gps_source, radarYaw=radar_yaw, formatVersion=2)
        analyze(source, dest, z, m, gps_source)
        if not 1 <= len(m["tracks"]) <= 2:
            raise ValueError("Provide one or two time-ordered GPX track segments")
        for c in m["clips"]:
            mid = (c["start"] + c["end"]) / 2
            c["leg"] = min(
                range(len(m["tracks"])),
                key=lambda i: max(
                    0,
                    m["tracks"][i]["points"][0]["time"] - mid,
                    mid - m["tracks"][i]["points"][-1]["time"],
                ),
            )
        m["inputs"] = {
            p.name: file_hash(p)
            for p in sorted(source.iterdir())
            if p == archive or p.suffix.lower() in (".gpx", ".mp4")
        }

        sensors(z, dest)
        m["chartTimes"] = []
        for i, name in enumerate(raw["charts"]):
            d = json.loads(z.read(name))
            m["chartTimes"].append(d["timestamp"])
            write(dest / f"chart-{i}.json.gz", d["layers"])
        m["radar"] = radar(z, dest, m["start"], radar_yaw)
        write(dest / "session.json", m)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--gps-source")
    p.add_argument("--radar-yaw", default=0.0, type=float)
    prepare(**vars(p.parse_args()))
