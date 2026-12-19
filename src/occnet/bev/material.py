"""Optional, local SigLIP crop classifier. Scores are relative, not probabilities."""

import cv2
import numpy as np

# Counterexamples are important. A forced choice between hazards would turn
# reflections, wake, equipment and distant shoreline into debris.
PROMPTS = {
    "vegetation": (
        "a mat of floating aquatic weeds",
        "water lily pads on a lake",
        "a clump of floating seaweed",
    ),
    "leaves": (
        "a single fallen leaf floating in water",
        "scattered small autumn leaves on water",
    ),
    "line_net": (
        "a rope floating on the surface of water",
        "a tangled fishing net floating in the water",
    ),
    "film": ("a floating plastic bag", "a sheet of plastic floating on water"),
    "wood": ("a floating tree branch", "a log floating on water"),
    "litter": ("a floating plastic bottle", "a piece of floating trash"),
    "reflection": (
        "sunlight reflected in rippling water",
        "empty water with small waves",
        "reflections of trees in water",
        "white foam on the surface of water",
    ),
    "unknown": (
        "an indistinct blurry object",
        "part of a boat",
        "a rocky shoreline",
        "a buoy",
    ),
}


class MaterialModel:
    """Accept only local tokenizer JSON and safetensors. No remote inference."""

    def __init__(self, folder):
        import torch
        from tokenizers import Tokenizer
        from transformers import SiglipModel

        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tokenizer.enable_padding(length=64, pad_id=1, pad_token="</s>")
        prompts = [f"a photo of {p}" for group in PROMPTS.values() for p in group]
        ids = torch.tensor([x.ids for x in tokenizer.encode_batch(prompts)])
        net = SiglipModel.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).eval()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        with torch.inference_mode():
            features = net.text_model(input_ids=ids).pooler_output
            self.text = (
                torch.nn.functional.normalize(features, dim=-1)
                .T.contiguous()
                .to(device)
            )
            self.scale = net.logit_scale.exp().item()
            self.bias = net.logit_bias.item()
            self.vision = net.vision_model.to(device)
            if device == "mps":
                self.vision.half()

    def predict(self, frame, boxes):
        import torch

        crops = []
        height, width = frame.shape[:2]
        for x, y, w, h in boxes:
            # Use the full resolution image, with some context on every side.
            dx, dy = max(4, w * 0.18), max(4, h * 0.35, w * 0.15)
            left, right = (
                max(0, int((x - dx) * width / 640)),
                min(width, int((x + w + dx) * width / 640)),
            )
            t, b = (
                max(0, int((y - dy) * height / 360)),
                min(height, int((y + h + dy) * height / 360)),
            )
            crops.append(
                cv2.resize(
                    frame[t:b, left:right], (224, 224), interpolation=cv2.INTER_CUBIC
                )
            )
        with torch.inference_mode():
            rgb = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).permute(
                0, 3, 1, 2
            )
            x = (rgb.float() / 127.5 - 1).to(self.text.device, self.vision.dtype)
            features = self.vision(pixel_values=x).pooler_output.float()
            raw = torch.nn.functional.normalize(features, dim=-1) @ self.text
            logits = (raw * self.scale + self.bias).cpu().numpy()
        ends = np.cumsum([len(v) for v in PROMPTS.values()])
        return np.maximum.reduceat(logits, np.r_[0, ends[:-1]], axis=1)


def classify(scores):
    """Require agreement and contrast. Never use background to clear a mask."""
    if scores is None or not np.isfinite(scores).all():
        return "unknown", None
    second, top = np.argsort(scores)[-2:]
    gap = float(scores[top] - scores[second])
    name = list(PROMPTS)[top]
    if gap < 0.65 or scores[top] < -7:
        name = "unknown"
    return name, round(gap, 2)
