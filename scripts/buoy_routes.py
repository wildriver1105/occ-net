"""Convert Buoy v12 and cached scene probabilities into training targets.

A corridor is an image-space weak label only. It has no depth, destination,
vessel dimensions or legal clearance. Never use as a navigation command.
"""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import yaml
from data_storage import copy_new
from PIL import Image
from tqdm import tqdm

NAMES = [
    "buoy",
    "fishfarm",
    "floating_debris",
    "other_vessel",
    "shoreline",
    "yacht_part",
]
EDITS = Path("data/buoy_review_v12.jsonl")
SCENE = ["sky", "visible_water", "shoreline", "surface_object", "yacht_part"]
SPLITS = ["train", "val", "test"]
SOURCE = Path("data/Buoy 5TH VERSION.v12i.yolov11")
CACHE = Path("out/buoy-scene-v1")


def sequence(path):
    # Roboflow inserts a random suffix after the original file name.
    name = re.sub(r"_jpg$", "", path.name.split(".rf.")[0], flags=re.I)
    return re.sub(r"[-_]\d+$", "", name)


def split_groups(paths):
    """Assign complete sequences, balancing frame counts and rare class presence."""
    stats = defaultdict(lambda: np.zeros(8))
    for path in paths:
        counts = Counter(
            line.split()[0]
            for line in label_file(path).read_text().splitlines()
            if line.strip()
        )
        stats[sequence(path)] += [
            1,
            *(str(i) in counts for i in range(6)),
            counts["0"] >= 15,
        ]
    keys = sorted(stats)
    if len(keys) < 3:
        raise ValueError("Need at least three separate sequences")
    sizes = np.array([stats[k] for k in keys])
    target = np.array([0.7, 0.2, 0.1])[:, None] * sizes.sum(0)
    rng = np.random.default_rng(1207)
    best = np.inf
    for _ in range(4000):
        order = rng.permutation(len(keys))
        cumulative = sizes[order, 0].cumsum()
        a, b = [
            int(np.argmin(abs(cumulative - len(paths) * p))) + 1 for p in (0.7, 0.9)
        ]
        if a == b or b == len(keys):
            continue
        groups = np.split(order, [a, b])
        error = (np.array([sizes[g].sum(0) for g in groups]) - target) / np.maximum(
            target, 1
        )
        cost = np.sum(error**2 * [70, 2, 1, 1, 1, 1, 1, 3])
        if cost < best:
            best = cost
            assignment = {keys[i]: name for name, g in zip(SPLITS, groups) for i in g}
    if not np.isfinite(best):
        raise ValueError("Unable to separate train, val, test")
    return assignment


def label_file(path):
    return path.parents[1] / "labels" / (path.stem + ".txt")


def annotations(path):
    seen = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, *coords = line.split()
        c = int(cls)
        points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
        if c not in range(6) or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError(f"{path}: {line}")
        box = len(points) == 2
        if box:
            (x, y), (w, h) = points
            points = np.array(
                [
                    [x - w / 2, y - h / 2],
                    [x + w / 2, y - h / 2],
                    [x + w / 2, y + h / 2],
                    [x - w / 2, y + h / 2],
                ]
            )
        if points.min() < -1e-6 or points.max() > 1.000001:
            raise ValueError(f"{path}: {line}")
        points = points.clip(0, 1).round(7)
        key = c, points.tobytes()
        if key not in seen:
            seen.add(key)
            yield c, points, box


def polygons(mask):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    scale = np.array(mask.shape[::-1]) - 1
    for contour in contours:
        if cv2.contourArea(contour) >= 24:
            p = cv2.approxPolyDP(contour, 1.25, True).reshape(-1, 2)
            if len(p) >= 3 and cv2.contourArea(p) > 0:
                yield p / scale


def raster(shape, points):
    return np.rint(points * (np.array(shape[::-1]) - 1)).astype(np.int32)


def passage(free):
    """Search projected straight ribbons. Check the entire polygon, not just its spine."""
    h, w = free.shape
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
    near = round(0.94 * h)
    # The typical upper edge sets a minimum extent, avoiding stubs at the bow.
    upper = np.where(free.any(0), free.argmax(0), h)
    span = near - np.median(upper)
    if span < 0.17 * h:
        return None
    ys = np.arange(near, max(0, round(near - span * 1.2)), -1)
    origins, slopes = np.meshgrid(np.arange(-3, 4) * 0.035, np.arange(-9, 10) * 0.05)
    starts = 0.5 + origins.ravel()[:, None]
    delta = slopes.ravel()[:, None]
    progress = (near - ys) / span
    xx = np.rint((starts + delta * progress) * (w - 1)).astype(int)
    radii = np.rint(w * np.maximum(0.012, 0.047 - 0.04 * progress)).astype(int)
    margin = clearance[ys, xx.clip(0, w - 1)] - radii
    ok = (margin >= w * 0.014) & (xx >= 0.06 * w) & (xx <= 0.94 * w)
    lengths = ok.cumprod(1).sum(1)
    score = (
        lengths / span
        - 1.5 * abs(starts[:, 0] - 0.5)
        - 0.4 * abs(delta[:, 0])
        + 0.18 * np.minimum(margin.clip(0) / (0.12 * w), 1).mean(1)
    )
    for idx in np.argsort(-score):
        n = lengths[idx]
        if n < max(0.68 * span, 0.15 * h):
            continue
        x0, x1 = xx[idx, 0], xx[idx, n - 1]
        y0, y1 = near, ys[n - 1]
        a, b = radii[0], radii[n - 1]
        ribbon = np.array(
            [[x0 - a, y0], [x1 - b, y1], [x1 + b, y1], [x0 + a, y0]], np.int32
        )
        region = cv2.fillPoly(np.zeros_like(free, np.uint8), [ribbon], 1).astype(bool)
        if clearance[region].min() >= 0.009 * w:
            scale = np.array([w - 1, h - 1])
            return ribbon / scale, np.array([[x0, y0], [x1, y1]]) / scale
    return None


def derive(probs, labels):
    water, sky, terrain = cv2.split(probs)
    shape = water.shape
    # 0 sky, 1 visible water, 2 land/shore, 3 surface objects, 4 own, 255 ignore.
    semantic = np.full(shape, 255, np.uint8)
    semantic[sky >= 180] = 0
    semantic[water >= 220] = 1
    box_shore = np.zeros(shape, np.uint8)
    drawn_shore = np.zeros(shape, np.uint8)
    blocked = np.zeros(shape, np.uint8)
    own = np.zeros(shape, np.uint8)
    rows = []
    counts = Counter()
    for c, p, box in labels:
        counts[c] += 1
        pixels = raster(shape, p)
        if c == 4:
            cv2.fillPoly(box_shore if box else drawn_shore, [pixels], 1)
        else:
            cv2.fillPoly(own if c == 5 else blocked, [pixels], 1)
            rows.append((c, p))
    # Boxes often span both sky and sea. Only use their supported area for
    # semantic labels, but exclude the entire original extent from passages.
    shore = (terrain >= 180) | ((box_shore > 0) & (water < 95) & (sky < 100))
    shore |= drawn_shore > 0
    # Leave room for polygon simplification next to rigging. Any enclosed
    # holes still need checking because YOLO polygons cannot represent holes.
    shore &= cv2.dilate(own, np.ones((5, 5), np.uint8)) == 0
    for p in polygons(shore):
        if own.any():
            poly = cv2.fillPoly(np.zeros_like(own), [raster(shape, p)], 1)
            if np.any(poly & own):
                semantic[poly > 0] = 255
                continue
        rows.append((4, p))
        cv2.fillPoly(semantic, [raster(shape, p)], 2)
    semantic[blocked > 0] = 3
    semantic[own > 0] = 4
    free = (semantic == 1) & (box_shore == 0) & ~shore
    center = None
    if counts[1] or counts[0] >= 15:
        status = "farm_or_dense_buoys"
    else:
        candidate = passage(free)
        if candidate is None:
            status = "insufficient_clearance"
        else:
            status = "candidate"
            ribbon, center = candidate
            rows.append((6, ribbon))
    return rows, semantic, center, status


def overlap_review(shape, labels):
    """Flag possible contradictory sources. A box may contain multiple real objects."""
    own = np.zeros(shape, np.uint8)
    for c, p, _ in labels:
        if c == 5:
            cv2.fillPoly(own, [raster(shape, p)], 1)
    hits = []
    if np.any(own):
        for c, p, _ in labels:
            if c == 5:
                continue
            pixels = raster(shape, p)
            x, y, w, h = cv2.boundingRect(pixels)
            part = own[y : y + h, x : x + w]
            if not np.any(part):
                continue
            obj = cv2.fillPoly(np.zeros_like(part), [pixels - (x, y)], 1)
            if (obj * part).sum() > 0.5 * obj.sum():
                hits.append(NAMES[c])
    return hits


def apply_edit(path, size, labels, edit):
    """Replay only against the exact reviewed annotation version (indices after deduplication)."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != edit["label"]:
        raise ValueError(f"Reviewed annotation has changed: {path}")
    exclude = set(edit["remove"])
    if not exclude.issubset(range(len(labels))):
        raise ValueError(f"Invalid review indices: {path}")
    result = [item for j, item in enumerate(labels) if j not in exclude]
    for c, xy in edit["insert"]:
        p = np.asarray(xy, dtype=np.float64) / (np.array(size) - 1)
        if (
            c not in range(len(NAMES))
            or p.ndim != 2
            or p.shape[1] != 2
            or len(p) < 3
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
            or not cv2.contourArea(p.astype(np.float32))
        ):
            raise ValueError(f"Invalid review polygon: {path}")
        result.append((c, p.round(7), False))
    return result


def write_training_views(out, config):
    """Separate six-class instance training and pixel-level scene training."""
    objects, scene = out / "objects", out / "scene"
    (objects / "images").symlink_to("../images", target_is_directory=True)
    (scene / "masks").symlink_to("../masks", target_is_directory=True)
    for folder, names in [(objects, NAMES), (scene, SCENE)]:
        view = dict(config, path=str(folder.resolve()), names=names)
        if folder == scene:
            view["masks_dir"] = "masks"
        for split in SPLITS:
            shutil.copyfile(out / config[split], folder / config[split])
        (folder / "data.yaml").write_text(yaml.safe_dump(view, sort_keys=False))


def overlays(labels, w, h):
    parts = []
    colors = ["#ffc62b", "#ff9233", "#ff5038", "#3fe4fc", "#a5e743", "#ff44ea"]
    for c, points, _ in labels:
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points * [w, h])
        parts.append(
            f'<polygon points="{coords}" stroke="{colors[c]}" fill="{colors[c]}"><title>{NAMES[c]}</title></polygon>'
        )
    return "".join(parts)


def write_review(src, out, edits):
    """Local contact sheet. Show original annotations before any inferred land."""
    items = []
    for line in (out / "manifest.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if not rec["original_overlap"]:
            continue
        path = src / rec["source"]
        with Image.open(path) as im:
            w, h = im.size
        before = list(annotations(label_file(path)))
        edit = edits.get(rec["sha256"])
        after = apply_edit(label_file(path), (w, h), before, edit) if edit else before
        reason = escape(edit["note"]) if edit else "미검수"
        status = "보류" if rec["own_overlap"] else "반영"
        url = f"images/{rec['split']}/{quote(path.name)}"
        hits = ", ".join(rec["original_overlap"])
        items.append(f'''<figure><figcaption>{len(items) + 1:02} · {status} · {reason} ({hits})</figcaption>
<div><img loading="lazy" width="{w}" height="{h}" alt="원본 사진" src="{url}">
<svg viewBox="0 0 {w} {h}"><g class="before">{overlays(before, w, h)}</g><g class="after">{overlays(after, w, h)}</g></svg></div>
<a href="{url}">{escape(path.name)}</a></figure>''')
    (out / "review.html").write_text(f"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>자선 부품 라벨 검수</title><style>
body{{margin:auto;max-width:1080px;background:#0d1823;color:#eef5ff;font:16px/1.6 system-ui;padding:0 16px}}
header{{position:sticky;top:0;background:#0d1823;z-index:1;padding:12px 0}}
h1{{font-size:21px;margin:0 0 6px}}figure{{margin:0 0 32px}}div{{position:relative}}
img,svg{{display:block;width:100%;height:auto}}svg{{position:absolute;inset:0}}
polygon{{stroke-width:2;vector-effect:non-scaling-stroke;fill-opacity:.19}}
body:not(:has(#original:checked)) .before,body:has(#original:checked) .after,body:has(#hide:checked) svg,div:active svg{{visibility:hidden}}
a{{color:#92b6dc;font-size:13px;overflow-wrap:anywhere}}label{{cursor:pointer}}
</style><header><h1>자선 부품과 겹친 원본 라벨 · {len(items)}장</h1>
<span style="color:#ff44ea">자선 부품</span> · <span style="color:#ffc62b">부표</span> ·
<span style="color:#ff5038">부유물</span> · <span style="color:#3fe4fc">다른 선박</span> ·
<span style="color:#a5e743">해안선</span>　<label><input id="original" type="checkbox"> 수정 전</label>　<label><input id="hide" type="checkbox"> 라벨 숨기기</label>
</header><p>사진을 누르는 동안 원본을 볼 수 있습니다. 파일명을 누르면 원본 크기로 열립니다. 기본 화면은 검수 후 주석입니다. 학습용 해안선 자동 보정 전의 윤곽을 보여 줍니다.</p>
{"".join(items)}</html>""")


def export(args):
    src, out = args.source, args.output
    config = yaml.safe_load((src / "data.yaml").read_text())
    if config["names"] != NAMES:
        raise ValueError("Expected Buoy v12 class order")
    paths = sorted(src.glob("*/images/*.jpg"))
    if not paths or len(set(p.stem for p in paths)) != len(paths):
        raise ValueError("Missing images or duplicate image stems")
    edits = {}
    if args.edits.exists():
        for line in args.edits.read_text().splitlines():
            edit = json.loads(line)
            if edit["image"] in edits:
                raise ValueError("Duplicate review")
            edits[edit["image"]] = edit
    elif args.edits != EDITS:
        raise FileNotFoundError(args.edits)
    else:
        print("No local review file. Overlapping frames will remain on hold.")
    groups = split_groups(paths)
    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for subdir in ["images", "labels", "masks", "objects/labels", "scene/images"]:
            (out / subdir / split).mkdir(parents=True)
    split_lists = defaultdict(list)
    counts = defaultdict(Counter)
    review = []
    hashes = set()
    with (out / "manifest.jsonl").open("w") as manifest:
        for path in tqdm(paths, mininterval=5):
            name = path.stem
            group = sequence(path)
            split = groups[group]
            key = hashlib.sha256(path.read_bytes()).hexdigest()
            if key in hashes:
                raise ValueError(f"Duplicate image: {path}")
            hashes.add(key)
            cache = args.cache / (key + ".png")
            probs = cv2.imread(str(cache))
            if probs is None:
                raise ValueError(f"Missing scene cache for {path}")
            with Image.open(path) as im:
                w, h = im.size
            shape = (round(640 * h / w), 640)
            probs = cv2.resize(probs, shape[::-1])
            labels = list(annotations(label_file(path)))
            original_overlap = overlap_review(shape, labels)
            edit = edits.get(key)
            if edit:
                labels = apply_edit(label_file(path), (w, h), labels, edit)
                counts[split]["reviewed"] += 1
            hits = overlap_review(shape, labels) if edit else original_overlap
            rows, mask, center, status = derive(probs, labels)
            if hits:
                status = "review_own_overlap"
                rows = [(c, p) for c, p in rows if c != 6]
                center = None
                review.append(f"{split}/{name}\t{','.join(hits)}")
            else:
                split_lists[split].append(f"./images/{split}/{path.name}")
            counts[split][status] += 1
            counts[split]["images"] += 1
            counts[split]["has_yacht_part"] += any(c == 5 for c, p in rows)
            counts[split]["has_shoreline"] += any(c == 4 for c, p in rows)
            copy_new(path, out / "images" / split / path.name)
            if not cv2.imwrite(str(out / "masks" / split / (name + ".png")), mask):
                raise OSError(name)
            # Keep the PNG labels at their real resolution; semantic loaders
            # require pixel-for-pixel correspondence with their input JPG.
            small = cv2.resize(
                cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2),
                shape[::-1],
                interpolation=cv2.INTER_AREA,
            )
            if not cv2.imwrite(str(out / "scene/images" / split / path.name), small):
                raise OSError(path)
            polygons = [
                str(c) + " " + " ".join(f"{v:.7f}" for v in p.ravel()) + "\n"
                for c, p in rows
            ]
            rel = Path("labels") / split / (name + ".txt")
            (out / rel).write_text("".join(polygons))
            objects = out / "objects" / rel
            if center is None:
                copy_new(out / rel, objects)
            else:
                objects.write_text(
                    "".join(s for s in polygons if not s.startswith("6 "))
                )
            record = dict(
                source=str(path.relative_to(src)),
                sha256=key,
                group=group,
                split=split,
                stem=name,
                status=status,
                original_overlap=original_overlap,
                reviewed=bool(edit),
                own_overlap=hits,
                centerline=None if center is None else center.round(7).tolist(),
            )
            manifest.write(json.dumps(record) + "\n")
    if edits.keys() - hashes:
        raise ValueError("Some reviewed images are missing in the source")
    if edits:
        shutil.copyfile(args.edits, out / "reviewed.jsonl")
    (out / "review.tsv").write_text(
        "split/stem\toverlapping_classes\n" + "".join(f"{row}\n" for row in review)
    )
    config = {
        "path": str(out.resolve()),
        "names": NAMES + ["passage_candidate"],
        "roboflow": config["roboflow"],
    }
    for split in SPLITS:
        config[split] = split + ".txt"
        (out / config[split]).write_text("\n".join(split_lists[split]) + "\n")
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "docs/buoy-routes.ko.md",
        out / "README.md",
    )
    write_review(src, out, edits)
    write_training_views(out, config)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("data/buoy_routes"))
    parser.add_argument("--edits", type=Path, default=EDITS)
    export(parser.parse_args())
