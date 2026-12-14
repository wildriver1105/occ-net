"""Image-only lantern and breakwater endpoint keypoint network."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

KINDS = ("lighthouse", "breakwater_end")
WEIGHTS = Path(__file__).with_name("coastal-v1.safetensors")


def block(c, d, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(c, d, 3, stride, dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(d),
        nn.SiLU(),
    )


class CoastalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), block(12, 16), block(16, 16))
        self.context = nn.Sequential(
            block(16, 24, 2),
            block(24, 24),
            block(24, 32, 2),
            block(32, 32),
            block(32, 32, 1, 2),
            block(32, 24),
        )
        self.head = nn.Sequential(block(40, 24), block(24, 16), nn.Conv2d(16, 2, 1))

    def forward(self, x):
        features = self.stem(x)
        context = nn.functional.interpolate(
            self.context(features), scale_factor=4, mode="bilinear", align_corners=False
        )
        return self.head(torch.cat([features, context], dim=1))


@dataclass
class Detection:
    kind: str
    pixel: np.ndarray
    score: float


class Detector:
    def __init__(self, weights=WEIGHTS):
        self.sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.net = CoastalNet()
        self.net.load_state_dict(load_file(str(weights)))
        self.net.eval()

    @torch.inference_mode()
    def predict(self, image, lantern_rows=None):
        # Coarse view for long structures, detailed view for small lanterns.
        hits = self.peaks(image, 640, 0.59)
        hits.extend(self.peaks(image, 320, 0.60, "breakwater_end"))
        if lantern_rows is None or len(lantern_rows):
            hits.extend(self.peaks(image, 1280, 0.64, "lighthouse", lantern_rows))
        kept = []
        for hit in sorted(hits, key=lambda h: -h.score):
            if all(
                hit.kind != other.kind
                or np.linalg.norm(hit.pixel - other.pixel) > image.shape[1] / 80
                for other in kept
            ):
                kept.append(hit)
            if len(kept) >= 64:
                break
        return kept

    def peaks(self, image, width, threshold, only=None, lantern_rows=None):
        h, w = image.shape[:2]
        height = max(8, round(h * width / w / 8) * 8)
        if height > width * 2:
            raise ValueError("Unsupported camera aspect ratio")
        resized = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_LINEAR if width > w else cv2.INTER_AREA,
        )
        # Only the extra magnification pass needs a vertical search band.
        # Keep stride-8 alignment and context on both sides of the band.
        top = 0
        if lantern_rows is not None:
            top = max(0, int(min(lantern_rows) * height / h - 128) // 8 * 8)
            bottom = min(height, int(max(lantern_rows) * height / h + 136) // 8 * 8)
            resized = resized[top:bottom]
        x = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
        maps = self.net(x)[0].sigmoid().numpy()
        hits = []
        for kind, heat in zip(KINDS, maps):
            if only and only != kind:
                continue
            peaks = cv2.dilate(heat, np.ones((7, 7), np.uint8))
            ys, xs = np.where((heat == peaks) & (heat >= threshold))
            for y, x in zip(ys, xs):
                if min(x, y, heat.shape[0] - y - 1, heat.shape[1] - x - 1) < 3:
                    continue
                region = heat[y - 2 : y + 3, x - 2 : x + 3] ** 2
                yy, xx = np.indices(region.shape)
                offset = (
                    np.array([(region * (xx - 2)).sum(), (region * (yy - 2)).sum()])
                    / region.sum()
                )
                pixel = ((np.array([x, y + top // 2]) + offset) * 2 + 1) * [
                    w / width,
                    h / height,
                ] - 0.5
                hits.append(Detection(kind, pixel, float(heat[y, x])))
        return sorted(hits, key=lambda hit: -hit.score)[:64]
