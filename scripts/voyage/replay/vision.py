"""Resonance marine detections on the local Mac. Coordinates are in a 960x540 frame."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
SIZE = (960, 540)


class Detector:
    def __init__(self, weights):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(weights.resolve(strict=True)))
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        if list(self.model.names.values()) != [
            "buoy",
            "floating_debris",
            "other_vessel",
            "shoreline",
            "yacht_part",
        ]:
            raise ValueError("Unexpected model classes")

    def predict(self, frame):
        if frame is None or frame.shape != (540, 960, 3):
            raise ValueError("Unexpected frame")
        started = time.monotonic()
        out = self.model.predict(
            frame, device=self.device, imgsz=960, conf=0.3, max_det=50, verbose=False
        )[0]
        boxes = [
            [int(k), round(p, 3), round(x), round(y), round(u), round(v)]
            for x, y, u, v, p, k in out.boxes.data.cpu().tolist()
        ]
        return {
            "boxes": boxes,
            "ms": round((time.monotonic() - started) * 1000),
            "device": self.device,
        }

    def rgba(self, data):
        import cv2
        import numpy as np

        return self.predict(
            cv2.cvtColor(
                np.frombuffer(data, np.uint8).reshape(540, 960, 4), cv2.COLOR_RGBA2BGR
            )
        )


def scan(folder, weights):
    import numpy as np

    farmnet = weights is None
    if farmnet:
        from occnet.farms.detect import Detector as FarmDetector

        model = FarmDetector()
    else:
        model = Detector(weights)
    session = json.loads((folder / "session.json").read_text())
    for i, c in enumerate(session["clips"]):
        video = folder / (Path(c["name"]).stem + ".mp4")
        pts = sorted(
            float(x.split(",")[0])
            for x in subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts_time",
                    "-of",
                    "csv=p=0",
                    str(video),
                ],
                text=True,
            ).splitlines()
            if x and x[0] in "0123456789-"
        )
        if len(pts) != c["frames"] or pts[0] != 0:
            raise ValueError("Frame count or origin mismatch")
        dest = folder / (f"farmnet-{i}.json" if farmnet else f"vision-{i}.json")
        rows = []
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-filter_threads",
            "2",
            "-vf",
            r"select=not(mod(n\,30)),scale=960:540",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
        with subprocess.Popen(args, stdout=subprocess.PIPE) as child:
            for j in range(0, len(pts), 30):
                raw = child.stdout.read(960 * 540 * 3)
                result = model.predict(
                    np.frombuffer(raw, np.uint8).reshape(540, 960, 3)
                )
                if farmnet:
                    dots = [
                        [
                            round(p.u, 1),
                            round(p.v, 1),
                            round(p.score, 4),
                            round(p.context, 4),
                        ]
                        for p in result
                    ]
                    rows.append([pts[j], dots])
                else:
                    rows.append([pts[j], result["boxes"], result["ms"]])
                if len(rows) % 300 == 0:
                    print(i, len(rows), pts[j], flush=True)
            if child.stdout.read(1) or child.wait():
                raise RuntimeError("Unexpected video data")
        tmp = dest.with_suffix(".part")
        tmp.write_text(
            json.dumps(
                rows
                if farmnet
                else {
                    "name": c["name"],
                    "start": c.get("metadataStart", c["start"]),
                    "frames": rows,
                },
                separators=(",", ":"),
            )
        )
        tmp.replace(dest)
        print("saved", dest.name, len(rows), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    scan(Path(sys.argv[1]), None if sys.argv[2] == "--farmnet" else Path(sys.argv[2]))
