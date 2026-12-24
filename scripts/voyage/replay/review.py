"""Offline replay of local analysis with cached Osean coastline and FarmNet samples."""

import argparse
import csv
import json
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


def prepare(folder, cells, maplibre, horizons):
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
    session.update(portable=True, review={"horizons": horizons})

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
    parser.add_argument("--port", type=int, default=8794)
    args = parser.parse_args()
    serve.PORT = args.port
    with serve.ThreadingHTTPServer(("127.0.0.1", args.port), serve.Handler) as server:
        server.offline = True
        server.assets = prepare(args.folder, args.cells, args.maplibre, args.horizons)
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
