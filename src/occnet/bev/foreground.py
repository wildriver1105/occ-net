"""Local semantic inference and conservative, camera-relative rail masks."""

from collections import deque

import cv2
import numpy as np


class Scene:
    """UPerNet probabilities in water, vessel, sky, rail order."""

    def __init__(self, model):
        import torch
        from transformers import UperNetForSemanticSegmentation

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.net = (
            UperNetForSemanticSegmentation.from_pretrained(
                model, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(self.device)
        )
        if self.device == "mps":
            self.net.half()
        # Normalize each possible byte once. Preserve the original rounding at
        # the model input, including half precision on Apple GPUs.
        values = np.arange(256, dtype=np.float32)[:, None] / 255
        self.rgb_lut = (
            ((values - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
            .astype(np.float16 if self.device == "mps" else np.float32)
            .reshape(256, 1, 3)
        )
        ids = self.net.config.label2id
        self.groups = [
            [ids[k] for k in group]
            for group in (
                ("water", "sea", "river", "lake"),
                ("boat", "ship"),
                ("sky",),
                ("railing", "fence", "bannister"),
            )
        ]

    def predict(self, frame):
        import torch

        bgr = cv2.resize(frame, (768, 384), interpolation=cv2.INTER_AREA)
        x = cv2.LUT(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.rgb_lut)
        with torch.inference_mode():
            x = (
                torch.from_numpy(x)
                .permute(2, 0, 1)[None]
                .to(self.device, self.net.dtype)
            )
            logits = self.net.decode_head(self.net.backbone(x).feature_maps)
            prob = logits.float().softmax(1)[0]
            maps = torch.stack([prob[g].sum(0) for g in self.groups], -1).cpu().numpy()
        if not np.isfinite(maps).all():
            raise ValueError("Invalid probabilities")
        return np.rint(maps * 255).astype(np.uint8)


def wires(image, support):
    """Recover long, thin spans between posts already classified as rail."""
    mask = np.zeros_like(support, np.uint8)
    if image is None or not support.any():
        return mask.astype(bool)
    h, w = support.shape
    edge = cv2.Canny(cv2.resize(image, (w, h)), 45, 110)
    lines = cv2.HoughLinesP(
        edge, 1, np.pi / 360, 45, minLineLength=w * 0.14, maxLineGap=6
    )
    if lines is not None:
        anchors = cv2.dilate(support.astype(np.uint8), np.ones((9, 9), np.uint8))
        for x, y, u, v in lines.reshape(-1, 4):
            if abs(y - v) > abs(x - u) * 0.55 or min(y, v) < h * 0.4:
                continue
            if anchors[y, x] and anchors[v, u]:
                cv2.line(mask, (x, y), (u, v), 1, 3)
    return (mask > 0) & (cv2.dilate(edge, np.ones((3, 3), np.uint8)) > 0)


class RailTracker:
    """Require a large lower-edge structure and repeated local evidence.

    The first mask is confirmed foreground for rejecting contacts. The second
    also covers unconfirmed structure for occlusion, never free water.
    """

    def __init__(self):
        self.history = deque(maxlen=4)
        self.time = None

    def update(self, maps, timestamp, image=None):
        h, w = maps.shape[:2]
        rail = maps[:, :, 3]
        seed = cv2.morphologyEx(
            (rail >= 64).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8)
        )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
        keep = np.zeros(len(stats), bool)
        for i, (x, y, width, height, area) in enumerate(stats[1:], 1):
            anchored = y + height >= 0.8 * h or (
                y + height >= 0.65 * h and (x == 0 or x + width == w)
            )
            if anchored and width >= w * 0.18 and area >= h * w * 0.012:
                keep[i] = True
        support = keep[labels]
        # Thin spans can have weaker scores than their posts. Only extend
        # along the same connected component, with current semantic evidence.
        margin = cv2.dilate(support.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        spans = wires(image, support)
        candidate = ((margin & (rail >= 32)) | spans) & (maps[:, :, 1] < 48)
        if (
            self.time is None
            or not 0 < timestamp - self.time <= 0.6
            or self.history[-1].shape != candidate.shape
        ):
            self.history.clear()
        self.time = timestamp
        self.history.append(candidate)
        confirmed = candidate & (np.sum(self.history, axis=0) >= 3)
        return confirmed, support | candidate
