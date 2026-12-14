"""Match a surveyed point within a photo. Chart projection only bounds the search."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..route.navigation import coordinates, number


@dataclass
class Landmark:
    name: str
    kind: str
    lat: float
    lon: float
    height: float
    accuracy: float
    templates: list


def template(image, box, anchor):
    x, y, w, h = box
    u, v = map(number, anchor)
    if (
        not all(type(i) is int for i in box)
        or min(w, h) < 10
        or max(w, h) > 512
        or not (
            0 <= x <= u < x + w <= image.shape[1]
            and 0 <= y <= v < y + h <= image.shape[0]
        )
    ):
        raise ValueError("Check reference box [x,y,w,h] and anchor [u,v]")
    crop = image[y : y + h, x : x + w]
    if crop.std(axis=(0, 1)).max() < 12:
        raise ValueError("Reference patch lacks contrast")
    scales = []
    for factor in (1, 0.85, 1.18, 0.7, 1.4, 0.55, 1.7):
        size = round(w * factor), round(h * factor)
        if min(size) < 8:
            continue
        offset = (np.array([u - x, v - y]) + 0.5) * size / [w, h] - 0.5
        scales.append((cv2.resize(crop, size, interpolation=cv2.INTER_AREA), offset))
    return scales


def catalog(path: Path):
    data = path.read_bytes()
    doc = json.loads(data)
    digest = hashlib.sha256(data)
    if doc["type"] != "FeatureCollection" or not doc["features"] or "crs" in doc:
        raise ValueError("Expected a WGS84 landmark FeatureCollection")
    result = {}
    for feature in doc["features"]:
        info = feature["properties"]
        name = info["id"]
        kind = info["kind"]
        geom = feature["geometry"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in result
            or kind not in ("lighthouse", "breakwater_end")
            or info.get("verified") is not True
        ):
            raise ValueError(f"Expected unique verified fixed landmark: {name}")
        xy = geom["coordinates"]
        if (
            geom["type"] == "LineString"
            and kind == "breakwater_end"
            and info.get("end") in ("first", "last")
            and len(xy) >= 2
        ):
            xy = xy[0 if info["end"] == "first" else -1]
        elif geom["type"] != "Point":
            raise ValueError("Select a point or explicit breakwater end")
        lon, lat = xy
        lat, lon = coordinates(dict(lat=lat, lon=lon))
        height = number(info["height_m"])
        accuracy = number(info["accuracy_m"])
        if not (0 <= height <= 150 and 0 < accuracy <= 5):
            raise ValueError(
                f"Check water-relative height, accuracy and templates for {name}"
            )
        patches = []
        if not info.get("templates"):
            if (kind == "lighthouse" and height == 0) or (
                kind == "breakwater_end" and height != 0
            ):
                raise ValueError(
                    f"{name}: AI expects lantern height or breakwater waterline"
                )
        for spec in info.get("templates", []):
            source = (path.parent / spec["image"]).resolve()
            if not source.is_relative_to(
                path.parent.resolve()
            ) or source.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                raise ValueError(
                    "Keep reference JPEG/PNG files under the chart directory"
                )
            raw = source.read_bytes()
            digest.update(hashlib.sha256(raw).digest())
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Invalid reference image {source}")
            patches.extend(template(image, spec["box"], spec["anchor"]))
        result[name] = Landmark(name, kind, lat, lon, height, accuracy, patches)
    return result, digest.hexdigest()


def match(image, patches, predicted, radius):
    """Compare the best patch to the best spatially distinct alternative at any scale."""
    left, top = np.maximum(np.floor(predicted - radius).astype(int), 0)
    right, bottom = np.minimum(
        np.ceil(predicted + radius).astype(int) + 1, image.shape[1::-1]
    )
    candidates = []
    for crop, offset in patches:
        h, w = crop.shape[:2]
        x, y = np.maximum([left, top] - np.ceil(offset).astype(int), 0)
        roi = image[y : bottom + h - int(offset[1]), x : right + w - int(offset[0])]
        if roi.shape[0] < h or roi.shape[1] < w:
            continue
        scores = cv2.matchTemplate(roi, crop, cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < 0.65:
                break
            candidates.append((score, offset + [x + u, y + v]))
            cv2.circle(scores, (u, v), max(5, round(min(h, w) * 0.20)), -1, -1)
    if not candidates:
        return None, "weak"
    score, point = max(candidates, key=lambda item: item[0])
    if score < 0.80:
        return None, "weak"
    if any(s > score - 0.06 and np.linalg.norm(p - point) > 6 for s, p in candidates):
        return None, "ambiguous"
    return (point, score), "matched"


def references(video, chart, clicks, out, radius):
    """Build a local chart copy with tightly cropped views from route pick."""
    from ..route.navigation import read_csv

    doc = json.loads(chart.read_text())
    targets = {}
    for feature in doc["features"]:
        props = feature["properties"]
        if props.get("templates"):
            raise ValueError("Use an unillustrated chart and a complete set of clicks")
        props["templates"] = []
        targets[props["id"]] = props["templates"]
    picks = sorted(read_csv(clicks), key=lambda row: int(row["frame"]))
    out.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video))
    try:
        index = -1
        for i, row in enumerate(picks):
            name = row["id"]
            target = int(row["frame"])
            if name not in targets or target < 0:
                raise ValueError("Check reference frame and landmark ID")
            while index < target:
                if not cap.grab():
                    raise ValueError(f"Missing reference frame {target}")
                index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode reference frame {target}")
            u, v = number(row["u"]), number(row["v"])
            if not (0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]):
                raise ValueError("Reference pixel outside frame")
            if "lat" in row:
                raise ValueError(
                    "Use pixel-only clicks, with coordinates exclusively from the verified chart"
                )
            x, y = max(0, round(u) - radius), max(0, round(v) - radius)
            patch = frame[y : round(v) + radius + 1, x : round(u) + radius + 1]
            path = out / f"ref-{i:04d}.png"
            if patch.size == 0 or not cv2.imwrite(str(path), patch):
                raise ValueError("Cannot write reference photo")
            targets[name].append(
                dict(
                    image=path.name,
                    box=[0, 0, *patch.shape[1::-1]],
                    anchor=[u - x, v - y],
                )
            )
    finally:
        cap.release()
    if not all(targets.values()):
        raise ValueError("Click each chart point at least once")
    result = out / "landmarks.geojson"
    result.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    catalog(result)
    return result
