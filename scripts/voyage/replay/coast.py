"""Freeze the local nav basemap water mask on the recorded track. No public requests."""

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

Z = 14
N = 2**Z
SIZE = 1024


def tile(x, y):
    return (x + 180) * N / 360, (
        1 - math.asinh(math.tan(math.radians(y))) / math.pi
    ) * N / 2


def varint(b, i):
    v = 0
    for k in range(10):
        byte = b[i]
        i += 1
        v |= (byte & 127) << (7 * k)
        if byte < 128:
            return v, i
    raise ValueError("Bad tile varint")


def fields(b):
    i = 0
    while i < len(b):
        h, i = varint(b, i)
        if h % 8 == 0:
            value, i = varint(b, i)
        elif h % 8 == 2:
            n, i = varint(b, i)
            value = b[i : i + n]
            i += n
        elif h % 8 in (1, 5):
            i += 8 if h % 8 == 1 else 4
            continue
        else:
            raise ValueError("Unexpected tile encoding")
        yield h >> 3, value


def rings(geometry, extent):
    x = y = i = 0
    ring = []
    while i < len(geometry):
        command, i = varint(geometry, i)
        if command % 8 == 7:
            if len(ring) > 2:
                yield np.array(ring, np.int32)
            ring = []
            continue
        if command % 8 not in (1, 2):
            raise ValueError("Unknown polygon command")
        for _ in range(command >> 3):
            dx, i = varint(geometry, i)
            dy, i = varint(geometry, i)
            x += (dx >> 1) ^ -(dx & 1)
            y += (dy >> 1) ^ -(dy & 1)
            ring.append((round(x * SIZE / extent), round(y * SIZE / extent)))


def mask(data):
    out = np.zeros((SIZE, SIZE), np.uint8)
    for field, layer in fields(data):
        if field != 3:
            continue
        attrs = list(fields(layer))
        if (1, b"water") not in attrs:
            continue
        extent = next((v for k, v in attrs if k == 5), 4096)
        for k, feature in attrs:
            if k != 2:
                continue
            f = dict(fields(feature))
            if f.get(3) != 3:
                continue
            polygons = list(rings(f[4], extent))
            if polygons:
                cv2.fillPoly(out, polygons, 1)
    return out


def freeze(folder):
    gps = json.loads(gzip.decompress((folder / "gps.json.gz").read_bytes()))
    samples = [tile(x, y) for _, y, x in gps]
    left, top = [math.floor(min(v)) - 1 for v in zip(*samples)]
    right, bottom = [math.floor(max(v)) + 2 for v in zip(*samples)]
    if (right - left) * (bottom - top) > 256:
        raise ValueError("Select a smaller trial region")
    grid = np.zeros(((bottom - top) * SIZE, (right - left) * SIZE), np.uint8)
    hashes = {}
    for y in range(top, bottom):
        for x in range(left, right):
            name = f"{Z}/{x}/{y}.mvt"
            dest = folder / "tiles" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with urlopen(
                    "http://127.0.0.1:8001/api/basemap/" + name, timeout=10
                ) as f:
                    dest.write_bytes(f.read())
            b = dest.read_bytes()
            hashes[name] = hashlib.sha256(b).hexdigest()
            i, j = (y - top) * SIZE, (x - left) * SIZE
            grid[i : i + SIZE, j : j + SIZE] = mask(b)
    hits = sum(
        int(grid[int((y - top) * SIZE), int((x - left) * SIZE)]) for x, y in samples
    )
    print("water fixes", hits, len(gps), "tiles", len(hashes), flush=True)
    if hits < 0.8 * len(gps):
        raise ValueError("Inconsistent basemap")
    meta = {
        "zoom": Z,
        "size": SIZE,
        "x": left,
        "y": top,
        "width": grid.shape[1],
        "height": grid.shape[0],
        "hashes": hashes,
    }
    (folder / "coast.json").write_text(json.dumps(meta))
    (folder / "water.bin.gz").write_bytes(
        gzip.compress(np.packbits(grid, bitorder="little").tobytes(), mtime=0)
    )


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
