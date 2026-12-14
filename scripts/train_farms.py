"""Train only on the reviewed train split. Evaluate contact localization and group recall separately."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from occnet.farms.detect import FarmNet


def training_root(root):
    version = root / "areas-v1"
    if version.exists():
        if not (version / "eligible").is_dir():
            raise ValueError(f"Incomplete area dataset: {version}")
        root = version
    if (root / "eligible").exists() and not (root / "summary.json").is_file():
        raise ValueError(f"Incomplete area dataset: {root}")
    return root


def examples(root, split, count, seed):
    root = training_root(root)
    directory = "labels" if (root / "eligible").is_dir() else "objects/labels"
    groups = [[], [], []]
    for path in sorted((root / directory / split).glob("*.txt")):
        labels = path.read_text().splitlines()
        group = (
            0
            if any(s.startswith("1 ") for s in labels)
            else 1
            if sum(s.startswith("0 ") for s in labels) >= 15
            else 2
        )
        groups[group].append(path)
    rng = np.random.default_rng(seed)
    return [
        p
        for g, paths in enumerate(groups)
        for p in (paths if g == 0 or count == 0 else rng.permutation(paths)[:count])
    ]


def read(root, path):
    root = training_root(root)
    frame = cv2.imread(
        str(root / "scene/images" / path.parent.name / (path.stem + ".jpg"))
    )
    frame = cv2.resize(frame, (640, 360))
    points = []
    area = np.zeros((180, 320), np.uint8)
    explicit = False
    for line in path.read_text().splitlines():
        if not line.startswith(("0 ", "1 ")):
            continue
        xy = np.fromstring(line[2:], sep=" ").reshape(-1, 2) * [320, 180]
        if line[0] == "1":
            explicit = True
            cv2.fillPoly(area, [xy.astype(np.int32)], 1)
        else:
            u = (xy[:, 0].min() + xy[:, 0].max()) / 2
            v = xy[:, 1].max()
            points.append((min(319, int(u)), min(179, int(v))))
    heat = np.zeros_like(area)
    for u, v in points:
        heat[v, u] = 1
    if (root / "eligible").is_dir():
        mask = root / "masks" / path.parent.name / (path.stem + ".png")
        raw = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if raw is None or not np.isin(raw, [0, 1, 2, 3, 255]).all():
            raise ValueError(f"Missing or invalid buoy area mask: {mask}")
        raw = cv2.resize(raw, (320, 180), interpolation=cv2.INTER_NEAREST)
        area = ((raw == 1) | (raw == 2)).astype(np.float32)
        area[(raw == 3) | (raw == 255)] = -1
    else:
        neighbours = cv2.boxFilter(
            heat, cv2.CV_32F, (41, 41), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        area[neighbours >= 6] = 1
    focus = np.argwhere((heat > 0) | (area == 1))
    soft = cv2.GaussianBlur(heat.astype(np.float32), (5, 5), 0.8)
    soft = np.clip(soft * 4.02, 0, 1)
    return frame, np.stack([soft, area]), focus, explicit, points


def area_loss(logits, target):
    valid = target >= 0
    loss = F.binary_cross_entropy_with_logits(
        logits, target.clamp_min(0), reduction="none"
    )
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    use_areas = (training_root(args.data) / "eligible").is_dir()
    files = examples(args.data, "train", args.count, args.seed)
    data = [read(args.data, p) for p in files]
    farms = [i for i, d in enumerate(data) if d[3]]
    if not farms:
        raise ValueError("No fishfarm annotations")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "train.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                data=str(training_root(args.data)),
                files=[p.name for p in files],
            )
        )
    )
    print(len(data), "images,", len(farms), "explicit", flush=True)
    model = FarmNet().to(args.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, eta_min=0.0002
    )
    for step in range(1, args.steps + 1):
        images, targets = [], []
        for _ in range(args.batch):
            frame, target, focus, _, _ = data[
                rng.choice(farms) if rng.random() < 0.23 else rng.integers(len(data))
            ]
            if len(focus) and rng.random() < 0.82:
                y, x = focus[rng.integers(len(focus))]
                y, x = np.clip([y, x] - rng.integers(8, 72, 2), 0, [100, 240])
            else:
                y, x = rng.integers([101, 241])
            im = frame[2 * y : 2 * y + 160, 2 * x : 2 * x + 160]
            label = target[:, y : y + 80, x : x + 80]
            if rng.random() < 0.5:
                im, label = im[:, ::-1], label[:, :, ::-1]
            images.append(im)
            targets.append(label)
        x = (
            torch.from_numpy(np.stack(images))
            .to(args.device)
            .permute(0, 3, 1, 2)
            .float()
            / 127.5
            - 1
        )
        x = (
            x * float(rng.uniform(0.75, 1.25)) + float(rng.uniform(-0.18, 0.18))
        ).clamp(-1, 1)
        y = torch.from_numpy(np.stack(targets)).to(args.device)
        heat, area = model(x)
        mask = y[:, 0:1]
        pred = heat.sigmoid()
        # Focal loss on point centres, discount near misses in a small halo.
        pos = mask >= 0.99
        loc = torch.where(
            pos,
            -((1 - pred) ** 2) * F.logsigmoid(heat),
            -(pred**2) * (1 - mask) ** 4 * F.logsigmoid(-heat),
        )
        # Missing point annotations within reviewed rows are not negative
        # examples. Keep supervising known contacts and the open background.
        if use_areas:
            loc = loc.masked_fill((y[:, 1:2] != 0) & (mask == 0), 0)
        loc = loc.sum() / pos.sum().clamp(min=20)
        loss = loc + 0.8 * area_loss(area, y[:, 1:2])
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if step % 100 == 0 or step == args.steps:
            print(step, round(loss.item(), 4), flush=True)
            tmp = args.out / "temp.safetensors"
            save_file(
                {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
                str(tmp),
            )
            tmp.replace(args.out / "farms.safetensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/buoy_routes"))
    p.add_argument("--out", type=Path, default=Path("out/farm-model"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    train(p.parse_args())
