"""Build an offline replay kit without duplicating the original camera files."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent


def build(folder, target):
    manifest = {}
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:

        def put(name, content):
            manifest[name] = hashlib.sha256(content).hexdigest()
            archive.writestr(name, content)

        for name in (
            "app.js",
            "overlay.js",
            "avoidance.js",
            "fusion.js",
            "index.html",
            "style.css",
            "serve.py",
            "run_replay.py",
            "report.cjs",
            "README.md",
            "overlay.test.cjs",
        ):
            put(name, (HERE / name).read_bytes())
        for name in ("maplibre-gl.js", "maplibre-gl.css"):
            put(name, (folder.parent / name).read_bytes())
        s = json.loads((folder / "session.json").read_text())
        s["portable"] = True
        for i, c in enumerate(s["clips"]):
            if c["name"] not in s["inputs"]:
                raise ValueError("Missing original checksum")
            put(f"data/vision-{i}.json", (folder / f"vision-{i}.json").read_bytes())
        put("data/session.json", json.dumps(s, ensure_ascii=False).encode())
        for f in sorted(folder.glob("*.gz")):
            put("data/" + f.name, f.read_bytes())
        for name in ["gpx-comparison.csv", "coast.json"]:
            put("data/" + name, (folder / name).read_bytes())
        put("data/water.geojson.gz", gzip.compress(contours(folder), mtime=0))
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))


def contours(folder):
    import math

    import cv2
    import numpy as np

    d = json.loads((folder / "coast.json").read_text())
    raw = gzip.decompress((folder / "water.bin.gz").read_bytes())
    a = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").reshape(
        d["height"], d["width"]
    )
    curves, tree = cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    def ring(i):
        coords = []
        for x, y in cv2.approxPolyDP(curves[i], 0.65, True)[:, 0, :]:
            lng = ((d["x"] + x / d["size"]) / 2 ** d["zoom"]) * 360 - 180
            lat = math.degrees(
                math.atan(
                    math.sinh(
                        math.pi * (1 - 2 * (d["y"] + y / d["size"]) / 2 ** d["zoom"])
                    )
                )
            )
            coords.append([round(float(lng), 7), round(lat, 7)])
        return coords + [coords[0]] if len(coords) > 2 else []

    polygons = []
    for i, (_, _, child, parent) in enumerate(tree[0]):
        if parent != -1:
            continue
        outer = ring(i)
        if not outer:
            continue
        polygon = [outer]
        while child != -1:
            hole = ring(child)
            if hole:
                polygon.append(hole)
            child = tree[0, child, 0]
        polygons.append(polygon)
    return json.dumps({"type": "MultiPolygon", "coordinates": polygons}).encode()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
