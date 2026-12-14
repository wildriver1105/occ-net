"""Small fully convolutional buoy-contact and farm-context detector."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

DEFAULT_WEIGHTS = Path(__file__).with_name("buoy-v12.safetensors")


def block(inputs, outputs, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            inputs, outputs, 3, stride, padding=dilation, dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class FarmNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.PixelUnshuffle(2), block(12, 16), block(16, 16))
        self.context = nn.Sequential(
            block(16, 24, 2),
            block(24, 24),
            block(24, 32, 2),
            block(32, 32),
            block(32, 32, dilation=2),
            block(32, 24, dilation=3),
        )
        self.contact = nn.Sequential(block(40, 16), nn.Conv2d(16, 1, 1))
        self.area = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        detail = self.detail(x)
        context = self.context(detail)
        large = nn.functional.interpolate(
            context, scale_factor=4, mode="bilinear", align_corners=False
        )
        return self.contact(torch.cat([detail, large], 1)), self.area(large)


@dataclass(frozen=True)
class Contact:
    u: float
    v: float
    score: float
    context: float


def peaks(heat, area, threshold):
    maxima = cv2.dilate(heat, np.ones((5, 5), np.uint8))
    ys, xs = np.where((heat == maxima) & (heat >= threshold))
    return [
        Contact(
            float(x * 2 + 1), float(y * 2 + 1), float(heat[y, x]), float(area[y, x])
        )
        for y, x in zip(ys, xs)
    ]


class Detector:
    def __init__(self, weights=DEFAULT_WEIGHTS, threshold=0.35):
        if not 0 < threshold < 1:
            raise ValueError("Invalid detection threshold")
        self.threshold = threshold
        self.net = FarmNet()
        self.sha256 = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        self.net.load_state_dict(load_file(str(weights)))
        self.net.eval()

    @torch.inference_mode()
    def predict(self, image):
        h, w = image.shape[:2]
        height = max(8, round(h * 640 / w / 8) * 8)
        if height > 1280:
            raise ValueError("Unexpected camera aspect ratio")
        resized = cv2.resize(image, (640, height), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
        heat, area = [p[0, 0].sigmoid().numpy() for p in self.net(x)]
        return [
            Contact(p.u * w / 640, p.v * h / height, p.score, p.context)
            for p in peaks(heat, area, self.threshold)
        ]
