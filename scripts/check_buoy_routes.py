"""Check the generated targets and exercise the optional Ultralytics loader."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from buoy_routes import NAMES, SCENE, SPLITS, raster
from data_storage import digest
from PIL import Image
from tqdm import tqdm


def check(root):
    groups = {}
    seen = set()
    stats = Counter()
    used = {s: set((root / (s + ".txt")).read_text().splitlines()) for s in SPLITS}
    config = yaml.safe_load((root / "data.yaml").read_text())
    assert Path(config["path"]) == root.resolve()
    for sub, names in [("objects", NAMES), ("scene", SCENE)]:
        subconfig = yaml.safe_load((root / sub / "data.yaml").read_text())
        assert (
            subconfig["names"] == names
            and Path(subconfig["path"]) == (root / sub).resolve()
        )
        for split in SPLITS:
            assert (root / sub / subconfig[split]).read_bytes() == (
                root / config[split]
            ).read_bytes()
    for line in tqdm((root / "manifest.jsonl").read_text().splitlines(), mininterval=5):
        rec = json.loads(line)
        split, stem = rec["split"], rec["stem"]
        assert groups.setdefault(rec["group"], split) == split
        assert rec["sha256"] not in seen
        seen.add(rec["sha256"])
        name = f"./images/{split}/{stem}.jpg"
        assert digest(root / name) == rec["sha256"], name
        if rec["own_overlap"]:
            assert name not in used[split]
        else:
            used[split].remove(name)
        mask = cv2.imread(str(root / "masks" / split / (stem + ".png")), 0)
        assert mask is not None and not np.any((mask > 4) & (mask != 255))
        assert (root / "objects" / name).samefile(root / name)
        with Image.open(root / "scene" / name) as im:
            assert im.size == mask.shape[::-1]
        rel = Path("labels") / split / (stem + ".txt")
        lines = (root / rel).read_text().splitlines()
        assert (root / "objects" / rel).read_text().splitlines() == [
            s for s in lines if not s.startswith("6 ")
        ]
        count = 0
        for row in lines:
            cls, *vals = row.split()
            c = int(cls)
            xy = np.array(vals, np.float32).reshape(-1, 2)
            assert 0 <= c < len(config["names"]) and len(xy) >= 3
            assert 0 <= xy.min() and xy.max() <= 1 and cv2.contourArea(xy) > 0, (
                stem,
                row,
            )
            stats[c] += 1
            if c in (4, 5, 6):
                region = (
                    cv2.fillPoly(np.zeros_like(mask), [raster(mask.shape, xy)], 1) > 0
                )
                if c == 4:
                    assert 4 not in mask[region], (stem, c)
                    continue
                assert np.all(mask[region] == (4 if c == 5 else 1)), (stem, c)
                if c == 6:
                    count += 1
                    ends = np.array([xy[[0, 3]].mean(0), xy[[1, 2]].mean(0)])
                    assert np.allclose(ends, rec["centerline"], atol=1e-6)
        assert (
            count
            == int(rec["status"] == "candidate")
            == int(rec["centerline"] is not None)
        )
    assert not any(used.values())
    print(len(seen), "frames", len(groups), "groups", stats)


def load_yolo(root):
    from ultralytics.data.dataset import SemanticDataset, YOLODataset
    from ultralytics.data.utils import check_det_dataset

    for sub in (root, root / "objects", root / "scene"):
        data = check_det_dataset(str(sub / "data.yaml"), autodownload=False)
        semantic = sub == root / "scene"
        dataset = SemanticDataset if semantic else YOLODataset
        task = "semantic" if semantic else "segment"
        for key in SPLITS:
            ds = dataset(
                img_path=data[key], data=data, imgsz=640, augment=False, task=task
            )
            assert len(ds) == len(Path(data[key]).read_text().splitlines())
            if not semantic:
                assert all(len(lb["cls"]) == len(lb["segments"]) for lb in ds.labels)
            batch = ds.collate_fn([ds[i] for i in (0, len(ds) // 2, len(ds) - 1)])
            masks = batch["semantic_mask" if semantic else "masks"]
            if semantic:
                assert ((masks < len(SCENE)) | (masks == 255)).all()
            print(sub.name, key, len(ds), batch["img"].shape, masks.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data/buoy_routes"))
    parser.add_argument("--yolo", action="store_true")
    args = parser.parse_args()
    check(args.root)
    if args.yolo:
        load_yolo(args.root)
