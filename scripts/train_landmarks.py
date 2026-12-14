"""Train two heatmaps on generated harbor geometry and annotated training clips."""

import argparse
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from occnet.landmarks.detector import CoastalNet

# Frame, lantern centre and seaward wall contact in the 640x360 training split.
LABELS = [
    (490, 384, 121, 372, 138),
    (500, 395, 121, 381, 139),
    (510, 387, 122, 372, 140),
    (520, 396, 120, 379, 142),
    (530, 397, 118, 378, 143),
    (540, 417, 120, 396, 149),
    (555, 435, 121, 408, 157),
    (565, 466, 124, 435, 167),
    (575, 492, 127, 456, 182),
    (579, 508, 127, 469, 186),
    (585, 524, 124, 481, 192),
]
SIDE = 80
Y, X = np.indices((SIDE // 2, SIDE // 2)) * 2 + 0.5


def read_training(root):
    photos = []
    for i, x, y, u, v in LABELS:
        path = next(root.glob(f"vid_2025-11-22_10-36-08_1_mp4-{i:04d}_*.jpg"))
        photos.append((cv2.imread(str(path)), [(0, x, y), (1, u, v)]))
    for i, u, v in ((30, 225, 214), (50, 155, 257), (110, 273, 177)):
        path = next(root.glob(f"DJI_20260903111103_0012_D_MP4-{i:04d}_*.jpg"))
        photos.append((cv2.imread(str(path)), [(1, u, v)]))
    backgrounds = [cv2.imread(str(f)) for f in sorted(root.glob("DJI*.jpg"))[::14]]
    return photos, backgrounds


def draw(im, k):
    # Draw on a larger field before affine augmentation. No chart or demo assets.
    c = random.choice
    r = random.randint
    v = r(24, 225)
    color = (v, v, v)
    if k == 0:
        color = c([color, (41, 40, 210), (55, 48, 154), (222, 227, 229), (70, 60, 43)])
        w = r(3, 9)
        height = r(22, 62)
        cv2.fillConvexPoly(
            im,
            np.array(
                [
                    [80 - w, 81],
                    [80 + w, 81],
                    [80 + w + 4, 80 + height],
                    [80 - w - 4, 80 + height],
                ]
            ),
            color,
        )
        if random.random() < 0.4:
            cv2.rectangle(im, (80 - w - 1, 91), (81 + w, 96), (216, 220, 225), -1)
        dark = c([(47, 38, 33), color])
        cv2.rectangle(im, (79 - w, 76), (81 + w, 84), dark, -1)
        cv2.rectangle(
            im,
            (81 - w, 78),
            (79 + w, 82),
            c([(66, 211, 245), color, (194, 196, 190)]),
            -1,
        )
        cv2.fillConvexPoly(im, np.array([[80, 71], [76 - w, 76], [84 + w, 76]]), color)
        cv2.rectangle(im, (76 - w, 84), (84 + w, 86), color, -1)
        if random.random() < 0.5:
            cv2.line(im, (80, 71), (80, 66), dark, 1)
    else:
        w = r(9, 22)
        h = r(10, 35)
        v = r(90, 190)
        color = (v, v + 6, v + 11)
        cv2.rectangle(im, (0, 80 - h + 6), (80, 79), color, -1)
        cv2.fillConvexPoly(
            im,
            np.array(
                [[80 - w, 80 - h], [80 + w // 2, 80 - h], [80 + w, 80], [80 - w, 80]]
            ),
            color,
        )
        cv2.line(im, (80 - w, 80), (80 + w, 80), (50, 55, 62), r(1, 3))
        for i in range(80 - w, 80 + w // 2, 6):
            cv2.line(im, (i, 84 - h), (i + 3, 78), (64, 67, 70), r(1, 2))
        cv2.rectangle(im, (80 - w, 80 - h), (80 + w // 2, 84 - h), (227, 229, 230), -1)
        if random.random() < 0.35:
            for _ in range(60):
                a = r(75 - w, 76 + w)
                b = r(80 - h, 76)
                v = r(90, 230)
                cv2.circle(im, (a, b), r(2, 5), (v, v, v), -1)


def example(photos, bgs, rng):
    r = random.randint
    p = random.random()
    bg = random.choice(bgs)
    x, y = r(0, 480), r(0, 200)
    im = bg[y : y + 160, x : x + 160].copy()
    center = (80, 80)
    labels = []
    scale = random.uniform(0.55, 1.35)
    if p < 0.19:
        im, labels = random.choice(photos)
        center = random.choice(labels)[1:]
        scale = random.uniform(0.7, 1.65)
    elif p < 0.84:
        k = r(0, 1)
        if random.random() < 0.55:
            sky = r(140, 245)
            im[:] = (min(255, sky + 30), sky, sky - 23)
            im[r(95, 144) if not k else r(5, 50) :] = (
                r(84, 160),
                r(70, 132),
                r(50, 110),
            )
        draw(im, k)
        labels = [(k, 80, 80)]
    else:
        if random.random() < 0.5:
            cv2.rectangle(
                im,
                (75, 66),
                (r(80, 97), r(85, 132)),
                (r(0, 255), r(0, 255), r(0, 255)),
                -1,
            )
    m = cv2.getRotationMatrix2D(center, random.uniform(-15, 15), scale)
    if random.random() < 0.5:
        m[0, :2] *= -1
    m[:, 2] = np.array([r(17, 62), r(17, 62)]) - m[:, :2] @ center
    patch = cv2.warpAffine(im, m, (SIDE, SIDE), borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.45:
        patch = cv2.GaussianBlur(patch, (5, 5), random.uniform(0.3, 1.3))
    patch = (
        patch.astype(np.float32) * random.uniform(0.6, 1.25)
        + random.uniform(-22, 25)
        + rng.normal(0, random.uniform(0, 7), patch.shape)
    )
    targets = np.zeros((2, SIDE // 2, SIDE // 2), np.float32)
    for k, x, y in labels:
        u, v = m @ [x, y, 1]
        targets[k] = np.exp(-((X - u) ** 2 + (Y - v) ** 2) / 9)
    return np.clip(patch, 0, 255).astype(np.float32), targets


def train(root, out, steps):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    random.seed(28)
    torch.manual_seed(28)
    rng = np.random.default_rng(28)
    net = CoastalNet()
    photos, bgs = read_training(root)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    for step in range(1, steps + 1):
        if step == int(0.8 * steps):
            optimizer.param_groups[0]["lr"] = 0.0006
        images, targets = zip(*(example(photos, bgs, rng) for _ in range(20)))
        truth = torch.from_numpy(np.array(targets))
        x = torch.from_numpy(np.array(images)).permute(0, 3, 1, 2) / 127.5 - 1
        logits = net(x)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, truth, reduction="none"
            )
            * (1 + 20 * truth)
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            save_file(net.state_dict(), str(out))
            print(step, float(loss.detach()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, default=Path("data/buoy_routes/scene/images/train")
    )
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.train, args.out, args.steps)
