"""Cache ADE20K scene estimates for the local Buoy v12 dataset, offline."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from transformers import UperNetForSemanticSegmentation

MODEL = "openmmlab/upernet-convnext-tiny"
REVISION = "876ffc56b819a829448f7e81e9f8606deef6fb65"
SOURCE = Path("data/Buoy 5TH VERSION.v12i.yolov11")
CACHE = Path("out/buoy-scene-v1")


def read_image(path):
    data = path.read_bytes()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    rgb = cv2.resize(frame, (384, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    return hashlib.sha256(data).hexdigest(), rgb


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    device = args.device
    net = (
        UperNetForSemanticSegmentation.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    if device == "mps":
        net.half()
    water = [net.config.label2id[x] for x in ("water", "sea", "river", "lake")]
    sky = net.config.label2id["sky"]
    land = [
        net.config.label2id[x]
        for x in (
            "mountain",
            "hill",
            "land",
            "earth",
            "tree",
            "plant",
            "sand",
            "rock",
            "building",
            "house",
            "skyscraper",
            "grass",
            "field",
            "road",
            "pier",
            "bridge",
        )
    ]
    paths = sorted(args.source.glob("*/images/*.jpg"))
    if not paths:
        raise ValueError(args.source)
    args.cache.mkdir(exist_ok=True, parents=True)
    print(device, len(paths), flush=True)
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        tqdm(total=len(paths), mininterval=10) as bar,
    ):
        for batch in batched(paths, args.batch):
            pairs = list(pool.map(read_image, batch))
            need = [
                (key, im)
                for key, im in pairs
                if not (args.cache / f"{key}.png").exists()
            ]
            if need:
                images = np.stack([im for _, im in need]).astype(np.float32) / 255
                images -= [0.485, 0.456, 0.406]
                images /= [0.229, 0.224, 0.225]
                x = torch.from_numpy(images).permute(0, 3, 1, 2).to(device, net.dtype)
                logits = net.decode_head(net.backbone(x).feature_maps)
                prob = logits.float().softmax(1)
                maps = torch.stack(
                    [prob[:, water].sum(1), prob[:, sky], prob[:, land].sum(1)], -1
                )
                maps = maps.cpu().numpy()
                if not np.isfinite(maps).all():
                    raise ValueError("Non-finite probabilities")
                for (key, _), mask in zip(need, maps, strict=True):
                    dst = args.cache / f"{key}.png"
                    if not cv2.imwrite(str(dst), (mask * 255).round().astype(np.uint8)):
                        raise OSError(dst)
            bar.update(len(batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--model", type=Path, default=Path("out/upernet-convnext-tiny"))
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    parser.add_argument("--batch", type=int, default=8)
    run(parser.parse_args())
