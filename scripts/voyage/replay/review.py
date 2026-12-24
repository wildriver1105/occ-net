"""Offline replay of local analysis with cached Osean coastline and FarmNet samples."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

if __package__:
    from . import osm_coast, serve
else:
    import osm_coast
    import serve


def samples(folder, session):
    """Keep buoy contact points separate from Resonance object boxes."""
    clips = session["clips"]
    tables = [
        json.loads((folder / f"farmnet-{i}.json").read_text())
        for i in range(len(clips))
    ]
    rows = [[] for _ in clips]
    with (folder.parent / "results" / "sensor-pts.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            i = int(r["clip"]) - 1
            if not 0 <= i < len(clips):
                raise ValueError("Invalid sensor clip")
            j = len(rows[i])
            pts, points = tables[i][j]
            c = clips[i]
            if (
                int(r["frame"]) != j * 30
                or abs(pts - float(r["pts_s"])) > 1e-6
                or abs(c["start"] + pts - float(r["unix"])) > 1e-5
                or not 0 <= pts < c["end"] - c["start"]
                or (j and pts <= rows[i][-1][0])
            ):
                raise ValueError(
                    f"Sensor and FarmNet timestamps differ at clip {i}, sample {j}"
                )
            rows[i].append([pts, points, int(r["corrected_radar_hits"] or 0)])
    for c, table, series in zip(clips, tables, rows):
        if len(table) != len(series) or len(series) != (c["frames"] + 29) // 30:
            raise ValueError("Incomplete analysis samples")
    return rows


def fusion_boxes(path, session, rows):
    """The ship's CSV also includes the raw 960 x 540 boxes, before fusion."""
    types = ["buoy", "floating_debris", "other_vessel", "shoreline", "yacht_part"]
    sync = path.with_name("DJI-sync.csv")
    if sync.is_file():
        with sync.open(encoding="utf-8-sig", newline="") as stream:
            videos = list(csv.DictReader(stream))
        if len(videos) != len(rows) or any(
            info["파일"] != c["name"]
            or info["원본 SHA-256"] != session["inputs"][c["name"]]
            for info, c in zip(videos, session["clips"])
        ):
            raise ValueError("Ship video checksums differ")
    frames = [[None] * len(series) for series in rows]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if len(header) != 37 or header[14:20] != [
            "모델후보",
            "신뢰도",
            "왼쪽px",
            "위px",
            "오른쪽px",
            "아래px",
        ]:
            raise ValueError("Unexpected Fusion.csv schema")
        for r in reader:
            if len(r) != 37:
                raise ValueError("Incomplete Fusion.csv row")
            i = int(r[0]) - 1
            j, rem = divmod(int(r[1]), 30)
            if rem or not 0 <= i < len(rows) or not 0 <= j < len(rows[i]):
                raise ValueError("Invalid original frame")
            t = rows[i][j][0]
            if (
                not math.isclose(float(r[2]), t, rel_tol=0, abs_tol=1e-6)
                or abs(
                    datetime.fromisoformat(r[3]).timestamp()
                    - session["clips"][i]["start"]
                    - t
                )
                > 0.0011
            ):
                raise ValueError("Ship timestamps differ from the local recording")
            if frames[i][j] is None:
                frames[i][j] = [t, [], r[25]]
            elif frames[i][j][2] != r[25]:
                raise ValueError("Inconsistent ship decision")
            if r[14]:
                frames[i][j][1].append([types.index(r[14]), *map(float, r[15:20])])
    if any(None in series for series in frames):
        raise ValueError("Missing ship frames")
    return frames


def attach(rows, session, folder, ship=None):
    """Join camera measurements by original PTS, using local sensor alignment."""

    def read(name):
        content = (ship / name).read_bytes()
        if (
            manifest is not None
            and manifest.get(name) != hashlib.sha256(content).hexdigest()
        ):
            raise ValueError(f"Ship checksum mismatch for {name}")
        return json.loads(content)

    exported = fusion_boxes(ship, session, rows) if ship and ship.is_file() else None
    if ship and not exported:
        manifest = (
            json.loads((ship / "manifest.json").read_text())
            if (ship / "manifest.json").is_file()
            else None
        )
        other = read("data/session.json")
    automatic = any((folder / f"horizon-{i}.json").exists() for i in range(len(rows)))
    for i, series in enumerate(rows):
        c = session["clips"][i]
        name = c["name"]
        if automatic:
            visual = json.loads((folder / f"horizon-{i}.json").read_text())
            if visual["name"] != name or len(visual["frames"]) != len(series):
                raise ValueError("Wrong horizon frames")
        if exported:
            detections = exported[i]
        elif ship:
            vision = read(f"data/vision-{i}.json")
            if (
                not session["inputs"].get(name)
                or other["inputs"].get(name) != session["inputs"][name]
                or vision["name"] != name
                or vision["start"] != c.get("metadataStart", c["start"])
                or len(vision["frames"]) != len(series)
            ):
                raise ValueError("Ship recording does not match the local video")
            detections = vision["frames"]
        for j, row in enumerate(series):
            fit = None
            boxes = []
            if automatic:
                t, fit = visual["frames"][j]
                if not math.isclose(t, row[0], rel_tol=0, abs_tol=1e-6) or (
                    fit is not None
                    and not (
                        len(fit) == 4
                        and 0 < fit[0] < 540
                        and abs(fit[1]) <= 6
                        and 0 <= fit[2] <= 1
                        and fit[3] in ("fit", "held")
                    )
                ):
                    raise ValueError("Invalid horizon measurement or PTS")
            if ship:
                t, boxes, _ = detections[j]
                if not math.isclose(t, row[0], rel_tol=0, abs_tol=1e-6) or not all(
                    len(b) == 6
                    and b[0] in range(5)
                    and 0 <= b[1] <= 1
                    and 0 <= b[2] <= b[4] <= 960
                    and 0 <= b[3] <= b[5] <= 540
                    for b in boxes
                ):
                    raise ValueError("Invalid ship detection or PTS")
            row.extend([fit, boxes, detections[j][2] if exported else None])
    return automatic


def prepare(folder, cells, maplibre, horizons, ship=None):
    folder = folder.resolve()
    session = json.loads((folder / "session.json").read_text())
    target = folder.parent / "review"
    rows = samples(folder, session)
    if not horizons:
        horizons = [57] * len(rows)
    if len(horizons) != len(rows) or not all(10 <= v <= 90 for v in horizons):
        raise ValueError("Provide one horizon percentage per clip, between 10 and 90")
    mask = osm_coast.freeze(folder, cells, target)
    print("GPS on water", mask["waterFixes"], "/", mask["fixes"], flush=True)
    automatic = attach(rows, session, folder, ship)
    session.update(
        portable=True,
        review={"horizons": horizons, "automatic": automatic, "ship": bool(ship)},
    )

    (target / "samples.json").write_text(
        json.dumps(rows, allow_nan=False, separators=(",", ":"))
    )
    assets = serve.files(folder)
    assets.pop("/map-style.json")
    for k in list(assets):
        if k.startswith(("/vision-", "/api/basemap/")):
            del assets[k]
    for name in [
        "session.json",
        "coast.json",
        "water.bin.gz",
        "water.geojson.gz",
        "samples.json",
    ]:
        assets["/" + name.removesuffix(".gz")] = target / name
    for ext in ["css", "js"]:
        name = "maplibre-gl." + ext
        assets["/" + name] = maplibre / name
    for name in [
        "sensor-pts.csv",
        "BEV-check.csv",
        "DJI-sync.csv",
        "FarmNet.csv",
        "frame-time.csv",
        "depth-check.csv",
    ]:
        path = folder.parent / "results" / name
        if path.is_file():
            assets["/" + name] = path
    session["review"]["downloads"] = [
        Path(key).stem for key in assets if key.endswith(".csv")
    ]
    (target / "session.json").write_text(json.dumps(session, allow_nan=False))
    for path in assets.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("cells", type=Path)
    parser.add_argument("maplibre", type=Path)
    parser.add_argument("--horizons", type=float, nargs="+")
    parser.add_argument(
        "--ship", type=Path, help="Extracted OCC-Net-Replay folder or Fusion.csv"
    )
    parser.add_argument(
        "--openseamap",
        action="store_true",
        help="Show OpenStreetMap and OpenSeaMap tiles for the visible area online",
    )
    parser.add_argument("--port", type=int, default=8794)
    args = parser.parse_args()
    serve.PORT = args.port
    with serve.ThreadingHTTPServer(("127.0.0.1", args.port), serve.Handler) as server:
        server.offline = True
        server.online_map = args.openseamap
        server.assets = prepare(
            args.folder, args.cells, args.maplibre, args.horizons, args.ship
        )
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
