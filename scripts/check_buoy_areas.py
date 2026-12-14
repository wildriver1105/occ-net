"""Validate every area export against the reviewed source and retained ribbons."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from buoy_areas import LABELS, MARGIN, SPLITS, expand, raster
from data_storage import digest


def check(root, out):
    cv2.setNumThreads(1)
    stats = Counter()
    source = root / "manifest.jsonl"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["manifest_sha256"] == digest(source)
    changes = json.loads((out / "corrections.json").read_text())
    for sub in ("", "scene"):
        cfg = yaml.safe_load((out / sub / "data.yaml").read_text())
        assert Path(cfg["path"]) == (out / sub).resolve()
        if sub:
            assert cfg["names"] == LABELS
        for split in SPLITS:
            assert (root / cfg[split]).read_bytes() == (
                out / sub / cfg[split]
            ).read_bytes()
    with source.open() as before, (out / "manifest.jsonl").open() as after:
        for original, line in zip(before, after, strict=True):
            base, record = json.loads(original), json.loads(line)
            audit = record.pop("audit")
            ref = base["split"] + "/" + base["stem"]
            key = base["sha256"]
            assert digest(out / "images" / (ref + ".jpg")) == key, ref
            assert digest(out / "scene/images" / (ref + ".jpg")) == digest(
                root / "scene/images" / (ref + ".jpg")
            ), ref
            label = Path("labels") / (ref + ".txt")
            assert digest(root / label) == audit["label_sha256"], ref
            old_lines = (root / label).read_text().splitlines()
            if audit["reasons"]:
                assert base["status"] == "candidate", ref
                base.update(status="area_review_hold", centerline=None)
                old_lines = [s for s in old_lines if not s.startswith("6 ")]
                stats["withheld"] += 1
            assert record == base, ref
            new_lines = (out / label).read_text().splitlines()
            ignore = ("4 ",) if audit["land_corrected"] else ()
            assert [s for s in new_lines if not s.startswith(ignore)] == [
                s for s in old_lines if not s.startswith(ignore)
            ], ref
            png = Path(ref + ".png")
            assert digest(out / "masks" / png) == audit["area_sha256"], ref
            old, scene, area, free = [
                cv2.imread(str(folder / png), 0)
                for folder in (
                    root / "masks",
                    out / "scene/masks",
                    out / "masks",
                    out / "eligible",
                )
            ]
            assert scene.shape == old.shape == area.shape == free.shape, ref
            assert (
                not ((scene > 6) & (scene != 255)).any()
                and not ((area > 3) & (area != 255)).any()
            ), ref
            assert np.array_equal(area == 1, scene == 6) and np.array_equal(
                area == 2, scene == 5
            ), ref
            assert (scene[area >= 3] == 255).all(), ref
            for c in (0, 4):
                assert np.array_equal(old == c, scene == c), ref
            allowed = np.zeros_like(scene)
            for polygon in changes.get(key, {}).get("exclude_false_land", []):
                cv2.fillPoly(allowed, [np.array(polygon, np.int32)], 1)
            assert not ((old == 2) & (scene != 2) & (allowed == 0)).any(), ref
            coast = expand((scene == 2).astype(np.uint8), MARGIN)
            assert np.array_equal(free, (scene == 1) & (coast == 0)), ref
            assert not ((free > 0) & ((old != 1) | (area != 0))).any(), ref
            ribbons = [s for s in new_lines if s.startswith("6 ")]
            assert (
                len(ribbons)
                == int(record["centerline"] is not None)
                == int(record["status"] == "candidate")
            ), ref
            for ribbon in ribbons:
                p = np.fromstring(ribbon[2:], sep=" ").reshape(-1, 2)
                region = cv2.fillPoly(np.zeros_like(old), [raster(old.shape, p)], 1)
                assert (
                    region.any()
                    and free[region > 0].all()
                    and not audit["legacy_overlap"]
                ), ref
                stats["retained"] += 1
            stats["images"] += 1
            stats["land"] += int((scene == 2).any())
            stats["clusters"] += int((area == 2).any())
            stats["farms"] += int((area == 1).any())
            stats["cluster_or_farm"] += int(((area == 1) | (area == 2)).any())
            stats["buoys"] += sum(s.startswith("0 ") for s in new_lines)
            stats["reviewed"] += int(record["reviewed"])
    for field, key in [
        ("images", "images"),
        ("clusters", "cluster"),
        ("land", "land"),
        ("withheld", "area_review_hold"),
        ("retained", "candidate"),
    ]:
        assert stats[field] == summary["total"].get(key, 0)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/buoy_routes"))
    parser.add_argument("--out", type=Path, default=Path("data/buoy_routes/areas-v1"))
    args = parser.parse_args()
    check(args.data, args.out)
