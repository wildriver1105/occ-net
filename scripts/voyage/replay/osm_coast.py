"""Build replay masks from local Osean OSM coastline cells, without a nav server."""

import gzip
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import shapely as geom

if __package__:
    from .coast import SIZE, Z, tile
    from .portable import contours
else:
    from coast import SIZE, Z, tile
    from portable import contours


def water_faces(bounds, lines):
    # OSM coastlines have land on the left. Tile Y points south, so the
    # positive normal (-dy, dx) in these coordinates points to water.
    parts = geom.get_parts(geom.union_all([*lines, bounds.boundary]))
    polygons, cuts, open_lines, invalid = geom.polygonize_full(parts)
    if not lines or any(not g.is_empty for g in (cuts, open_lines, invalid)):
        raise ValueError("Missing or broken coastline in the requested region")
    tree = geom.STRtree(polygons.geoms)
    wet, dry = set(), set()
    for line in lines:
        for segment in geom.get_parts(line):
            if segment.geom_type != "LineString":
                continue
            pts = np.array(segment.coords)
            diff = np.diff(pts, axis=0)
            i = np.argmax(np.linalg.norm(diff, axis=1))
            dx, dy = diff[i]
            normal = np.array([-dy, dx]) / math.hypot(dx, dy) * 1e-7
            mid = (pts[i] + pts[i + 1]) / 2
            for ids, p in ((wet, mid + normal), (dry, mid - normal)):
                ids.update(tree.query(geom.Point(p), predicate="within"))
    if not wet or not dry or wet & dry or len(wet | dry) != len(polygons.geoms):
        raise ValueError("Ambiguous coastline orientation")
    return [polygons.geoms[i] for i in sorted(wet)]


def freeze(folder: Path, source: Path, target: Path):
    gps = json.loads(gzip.decompress((folder / "gps.json.gz").read_bytes()))
    samples = np.array([tile(x, y) for _, y, x in gps])
    left, top = np.floor(samples.min(axis=0)).astype(int).tolist()
    right, bottom = np.floor(samples.max(axis=0)).astype(int).tolist()
    left -= 1
    top -= 1
    right += 2
    bottom += 2
    if (right - left) * (bottom - top) > 256:
        raise ValueError("Select a smaller trial region")
    bounds = geom.box(left, top, right, bottom)
    n = 2**Z

    def lat(y):
        return math.floor(math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))))

    ways, hashes = {}, {}
    for y in range(lat(bottom), lat(top) + 1):
        for x in range(
            math.floor(left * 360 / n - 180), math.floor(right * 360 / n - 180) + 1
        ):
            name = f"{y}_{x}.json.gz"
            raw = (source / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            for w in json.loads(gzip.decompress(raw))["elements"]:
                if w["type"] == "way":
                    ways[w["id"]] = w
    coast, structures = [], []
    for way in ways.values():
        tags = way["tags"]
        pts = [tile(p["lon"], p["lat"]) for p in way["geometry"]]
        line = geom.LineString(pts)
        if not line.intersects(bounds):
            continue
        if tags.get("natural") == "coastline":
            coast.append(line.intersection(bounds))
        elif tags.get("man_made") in {"breakwater", "groyne", "pier"}:
            structures.append(line)
    grid = np.zeros(((bottom - top) * SIZE, (right - left) * SIZE), np.uint8)

    def pixels(g):
        return np.rint((np.asarray(g.coords) - [left, top]) * SIZE).astype(np.int32)

    for face in water_faces(bounds, coast):
        cv2.fillPoly(
            grid, [pixels(face.exterior), *[pixels(h) for h in face.interiors]], 1
        )
    for line in structures:
        if line.is_ring:
            cv2.fillPoly(grid, [pixels(line)], 0)
        cv2.polylines(grid, [pixels(line)], False, 0, 2)
    xs, ys = ((samples - [left, top]) * SIZE).astype(int).T
    hits = int(grid[ys, xs].sum())
    if hits < 0.8 * len(gps):
        raise ValueError("Coastline inconsistent with recorded fixes")
    meta = dict(
        zoom=Z,
        size=SIZE,
        x=left,
        y=top,
        width=grid.shape[1],
        height=grid.shape[0],
        hashes=hashes,
        source="Osean OSM",
        waterFixes=hits,
        fixes=len(gps),
        structures=len(structures),
    )
    target.mkdir(exist_ok=True, parents=True)
    (target / "coast.json").write_text(json.dumps(meta))
    (target / "water.bin.gz").write_bytes(
        gzip.compress(np.packbits(grid, bitorder="little").tobytes(), mtime=0)
    )
    (target / "water.geojson.gz").write_bytes(gzip.compress(contours(target), mtime=0))
    return meta
