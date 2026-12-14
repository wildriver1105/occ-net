"""Independent image pass to flag missing group annotations, never to certify them."""

import argparse
import json
from pathlib import Path

import cv2
import torch
from data_storage import digest
from occnet.farms.detect import Detector


def scan(root, out):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    detector = Detector()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", buffering=1) as dest:
        for line in (root / "manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            path = root / "scene/images" / row["split"] / (row["stem"] + ".jpg")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read {path}")
            points = [
                [round(hit.u), round(hit.v)]
                for hit in detector.predict(image)
                if hit.context >= 0.75
            ]
            dest.write(
                json.dumps(
                    dict(
                        sha256=row["sha256"],
                        scene_sha256=digest(path),
                        network=detector.sha256,
                        points=points,
                    )
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/buoy_routes"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    scan(args.data, args.out)
