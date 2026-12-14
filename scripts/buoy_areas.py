"""Versioned image-space buoy exclusions and conservative passage review."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree, Delaunay, QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from buoy_routes import polygons, raster, SCENE, SPLITS
from data_storage import copy_new, digest

# Image-space thresholds at width 640, never metres or charted boundaries.
MARGIN = 10
FARM, CLUSTER, BUFFER, UNKNOWN = 1, 2, 3, 255
LABELS = SCENE + ["buoy_cluster", "fishfarm"]


def expand(mask, n):
    return cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1,) * 2)
    )


def groups(points, shape):
    """Local envelope, preserving gaps between arrays and supporting thin rows."""
    out = np.zeros(shape, np.uint8)
    if len(points) < 6:
        return out
    xy = np.unique(np.rint(points).astype(np.int32), axis=0)
    if len(xy) < 6:
        return out
    tree = cKDTree(xy)
    # Cap links by the local spacing at both endpoints. Do not draw one hull
    # around every buoy in a frame.
    spacing = tree.query(xy, k=3)[0][:, 2]
    cap = np.clip(2.4 * spacing, 14, 48)
    pairs = tree.query_pairs(48, output_type="ndarray")
    a, b = pairs.T
    near = np.linalg.norm(xy[a] - xy[b], axis=1) <= np.minimum(cap[a], cap[b])
    pairs = pairs[near]
    if not len(pairs):
        return out
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xy),) * 2)
    _, ids = connected_components(graph, directed=False)
    for i in np.flatnonzero(np.bincount(ids) >= 6):
        idx = np.flatnonzero(ids == i)
        edges = pairs[ids[pairs[:, 0]] == i]
        cv2.polylines(out, list(xy[edges]), False, 1, 3)
        try:
            tri = idx[Delaunay(xy[idx]).simplices]
        except QhullError:
            continue
        other = np.roll(tri, 1, axis=1)
        good = (
            np.linalg.norm(xy[tri] - xy[other], axis=2)
            <= np.minimum(cap[tri], cap[other])
        ).all(axis=1)
        for facet in xy[tri[good]]:
            cv2.fillConvexPoly(out, facet, 1)
    # Fill only enclosed pinholes, never a channel open to the background.
    contours, hierarchy = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for contour, parent in zip(contours, hierarchy[0, :, 3], strict=True):
            if parent >= 0 and cv2.contourArea(contour) < 400:
                cv2.drawContours(out, [contour], 0, 1, -1)
    return out


def derive(lines, scene, terrain, predictions, edits):
    shape = scene.shape
    points = []
    farm = np.zeros(shape, np.uint8)
    other = np.zeros_like(farm)
    passage = np.zeros_like(farm)
    # Reproduce both the original training density rule and the last audit.
    heat = np.zeros((180, 320), np.uint8)
    old_route = np.zeros_like(heat)
    for line in lines:
        c = int(line.split()[0])
        p = np.fromstring(line[2:], sep=" ").reshape(-1, 2)
        if c == 0:
            u = (p[:, 0].min() + p[:, 0].max()) / 2
            v = p[:, 1].max()
            heat[min(int(v * 180), 179), min(int(u * 320), 319)] = 1
            points.append((u * (shape[1] - 1), v * (shape[0] - 1)))
        elif c in (1, 2, 3, 6):
            target = farm if c == 1 else passage if c == 6 else other
            cv2.fillPoly(target, [raster(shape, p)], 1)
            if c == 6:
                cv2.fillPoly(old_route, [np.rint(p * [320, 180]).astype(np.int32)], 1)
    density = (
        cv2.boxFilter(
            heat, cv2.CV_32F, (41, 41), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        >= 6
    )
    legacy_hit = bool((density & old_route).any())
    cluster = groups(points, shape)
    suspect = groups(predictions, shape)
    correction = np.zeros_like(farm)
    uncertain = np.zeros_like(farm)
    for key, mask in (
        ("cluster", cluster),
        ("unknown", uncertain),
        ("exclude_false_land", correction),
    ):
        for polygon in edits.get(key, []):
            pts = np.array(polygon, np.int32)
            if pts.min() < 0 or (pts >= shape[::-1]).any() or cv2.contourArea(pts) <= 0:
                raise ValueError(f"Invalid {key} edit {polygon}")
            cv2.fillPoly(mask, [pts], 1)
    # Keep actual shore, islets, boats, sky and the vessel separate. Recover
    # strong terrain pixels omitted by polygon size cuts in the old exporter.
    semantic = scene.copy()
    land = (scene == 2) | ((terrain >= 180) & ((scene == 255) | (scene == 1)))
    # Reviewed exceptions remain ignored unless supported by an area label.
    corrected = land & (correction > 0)
    land &= ~corrected
    semantic[corrected] = 255
    semantic[land] = 2
    valid = ~land & (scene != 0) & (scene != 4) & (other == 0)
    area = np.zeros_like(farm)
    area[(cluster > 0) & valid & (uncertain == 0)] = CLUSTER
    area[(farm > 0) & valid] = FARM
    core = (area != 0).astype(np.uint8)
    # Neither predictions nor broad, legacy density windows are positive targets.
    weak = cv2.resize(
        density.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    missing = weak > 0
    if missing.any() and core.any():
        missing &= cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) > 28
    unsure = ((suspect > 0) | (uncertain > 0) | missing) & valid
    area[(area == 0) & valid & (expand(core, MARGIN) > 0)] = BUFFER
    area[(area == 0) & valid & (expand(unsure.astype(np.uint8), MARGIN) > 0)] = UNKNOWN
    semantic[area == CLUSTER] = 5
    semantic[area == FARM] = 6
    semantic[(area == UNKNOWN) | (area == BUFFER)] = 255
    # Navigation mask: only visible, unoccluded water outside all risk layers
    # and the shoreline margin is even eligible for a weak passage label.
    coast = expand(land.astype(np.uint8), MARGIN) > 0
    eligible = (semantic == 1) & ~coast & (other == 0)
    reasons = []
    if passage.any():
        for reason, region in (
            ("land_or_coast_margin", coast),
            ("area_or_buffer", area != 0),
            ("not_visible_water", (scene != 1) | (other != 0)),
        ):
            if np.any(region & (passage > 0)):
                reasons.append(reason)
        if legacy_hit:
            reasons.append("legacy_overlap")
        if edits.get("hold"):
            reasons.append("visual_review")
    return (
        area,
        semantic,
        eligible.astype(np.uint8),
        dict(
            buoys=len(points),
            explicit=bool(farm.any()),
            dense=bool(density.any()),
            legacy_overlap=legacy_hit,
            detector_points=len(predictions),
            cluster=bool((area == CLUSTER).any()),
            unknown=bool((area == UNKNOWN).any()),
            land=bool(land.any()),
            land_corrected=int(corrected.sum()),
            land_added=int((land & (scene != 2)).sum()),
            reasons=reasons,
            review=edits.get("reason"),
        ),
    )


def revised_shore(lines, semantic):
    """Regenerate only the shoreline polygons in frames with reviewed removals."""
    result = [line for line in lines if not line.startswith("4 ")]
    for p in polygons(semantic == 2):
        poly = cv2.fillPoly(np.zeros_like(semantic), [raster(semantic.shape, p)], 1)
        if not np.any((poly > 0) & np.isin(semantic, [4, 5, 6])):
            result.append("4 " + " ".join(f"{v:.7f}" for v in p.ravel()))
    return result


def save(path, mask):
    if not cv2.imwrite(str(path), mask):
        raise OSError(path)


def build(root, cache, scan, edits, out):
    cv2.setNumThreads(1)
    source = root / "manifest.jsonl"
    records = [json.loads(s) for s in source.read_text().splitlines()]
    detections = [json.loads(s) for s in scan.read_text().splitlines()]
    changes = json.loads(edits.read_text())
    if not records or len({d["network"] for d in detections}) != 1:
        raise ValueError("Missing frames or mixed scan models")
    if set(changes) - {r["sha256"] for r in records}:
        raise ValueError("Review belongs to another dataset")
    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for layer in (
            "images",
            "labels",
            "masks",
            "eligible",
            "scene/images",
            "scene/masks",
        ):
            (out / layer / split).mkdir(parents=True)
        for sub in ("", "scene"):
            copy_new(root / (split + ".txt"), out / sub / (split + ".txt"))
    for sub in ("", "scene"):
        cfg = yaml.safe_load((root / sub / "data.yaml").read_text())
        cfg["path"] = str((out / sub).resolve())
        if sub:
            cfg["names"] = LABELS
        (out / sub / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    copy_new(edits, out / "corrections.json")
    copy_new(scan, out / "scan.jsonl")
    stats = Counter()
    counts = {split: Counter() for split in SPLITS}
    with (out / "manifest.jsonl").open("x") as manifest:
        for r, d in zip(records, detections, strict=True):
            split = r["split"]
            ref = Path(split) / r["stem"]
            image = Path("images") / Path(str(ref) + ".jpg")
            label = Path("labels") / Path(str(ref) + ".txt")
            png = Path(str(ref) + ".png")
            key = r["sha256"]
            if key != d["sha256"] or d["scene_sha256"] != digest(
                root / "scene" / image
            ):
                raise ValueError(f"Stale scan at {ref}")
            mask = cv2.imread(str(root / "masks" / png), 0)
            probs = cv2.imread(str(cache / (key + ".png")))
            if probs is None or mask is None:
                raise ValueError(f"Missing segmentation for {ref}")
            terrain = cv2.resize(probs, mask.shape[::-1])[:, :, 2]
            lines = (root / label).read_text().splitlines()
            area, semantic, eligible, info = derive(
                lines, mask, terrain, d["points"], changes.get(key, {})
            )
            if info["land_corrected"]:
                lines = revised_shore(lines, semantic)
            if info["reasons"]:
                lines = [line for line in lines if not line.startswith("6 ")]
                r.update(status="area_review_hold", centerline=None)
            (out / label).write_text("".join(line + "\n" for line in lines))
            copy_new(root / image, out / image)
            copy_new(root / "scene" / image, out / "scene" / image)
            save(out / "masks" / png, area)
            save(out / "scene/masks" / png, semantic)
            save(out / "eligible" / png, eligible)
            info.update(
                label_sha256=digest(root / label),
                area_sha256=digest(out / "masks" / png),
            )
            r["audit"] = info
            manifest.write(json.dumps(r, ensure_ascii=False) + "\n")
            frame = Counter(images=1)
            frame.update([r["status"], *info["reasons"]])
            frame.update(
                [k for k, v in info.items() if v is True and k not in info["reasons"]]
            )
            if info["land_corrected"]:
                frame.update(["corrected_terrain"])
            if info["land_added"]:
                frame.update(["restored_terrain"])
            if info["review"]:
                frame.update(["manual"])
            if info["buoys"] >= 15 and not info["cluster"] and not info["explicit"]:
                frame.update(["unresolved_dense"])
            counts[split].update(frame)
            stats.update(frame)
    result = dict(
        total=stats,
        splits=counts,
        manifest_sha256=digest(source),
        network=detections[0]["network"],
        classes=dict(
            unmarked=0,
            fishfarm=FARM,
            buoy_cluster=CLUSTER,
            restricted_buffer=BUFFER,
            unknown=UNKNOWN,
        ),
        margin_px=MARGIN,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/buoy_routes"))
    parser.add_argument("--cache", type=Path, default=Path("out/buoy-scene-v1"))
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument(
        "--edits", type=Path, default=Path("configs/buoy-area-review.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.cache, args.scan, args.edits, args.out)
