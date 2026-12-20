"""Check stereo Z against nearby CANOE lidar scans, optionally cache the right images."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from occnet.bev.canoe import samples
from occnet.bev.occupancy import StereoReplay, stereo_depth


def compare(folder, cache):
    data = folder / "stereo"
    readings = samples(folder)
    stereo = StereoReplay(data)
    scans = list((data / "lidar").glob("*.bin"))
    size = (1024, 576)
    if cache:
        (data / "half").mkdir(exist_ok=True)
    if scans:
        transform = np.loadtxt(data / "T_cam_left_lidar.txt")
    cap = cv2.VideoCapture(str(folder / "cam.mp4"))
    errors = []
    offsets = []
    try:
        for r in readings:
            if not cap.grab():
                raise ValueError("Video shorter than pose log")
            scan = (
                min(scans, key=lambda p: abs(int(p.stem) - r.utc_us)) if scans else None
            )
            match = scan is not None and abs(int(scan.stem) - r.utc_us) <= 20000
            if not cache and not match:
                continue
            name = f"{r.utc_us}.png"
            image = cv2.imread(str(data / name), 0)
            if image is None or image.shape != (1152, 2048):
                raise ValueError(f"Missing or invalid right frame {name}")
            right = cv2.resize(image, size)
            if cache and not cv2.imwrite(
                str(data / "half" / name), right, [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError("Unable to cache " + name)
            if not match:
                continue
            offsets.append(abs(int(scan.stem) - r.utc_us))
            cam = r.view.cam
            left = cv2.cvtColor(cv2.resize(cap.retrieve()[1], size), cv2.COLOR_BGR2GRAY)
            # Extended range for diagnosis only. The planner still clips at 14 m.
            depth = stereo_depth(left, right, cam.fx / 2, stereo.baseline, max_depth=40)
            xyz = np.fromfile(scan, dtype="3f8,u2,u8,u2,u2")["f0"]
            points = xyz @ transform[:3, :3].T + transform[:3, 3]
            points = points[(points[:, 2] >= 1.5) & (points[:, 2] < 40)]
            pixels = points @ cam.K.T
            x, y = np.floor((pixels[:, :2] / points[:, 2:] + 0.5) / 2).astype(int).T
            valid = (
                (x >= 0) & (x < size[0]) & (y >= size[1] // 3) & (y < 7 * size[1] // 8)
            )
            z = np.full(depth.shape, np.inf)
            np.minimum.at(z, (y[valid], x[valid]), points[valid, 2])
            projected = np.isfinite(z)
            errors.append(np.stack([z[projected], depth[projected]], axis=1))
    finally:
        cap.release()
    if not offsets:
        return {"scans": 0}
    truth, estimate = np.concatenate(errors).T
    result = []
    for near, far in [(1.5, 14), (14, 25), (25, 40)]:
        valid = (truth >= near) & (truth < far)
        paired = valid & (estimate > 0) & (estimate <= (14 if near < 14 else 40))
        error = abs(truth[paired] - estimate[paired])
        result.append(
            dict(
                range_m=[near, far],
                projected=int(valid.sum()),
                matched=len(error),
                median_abs_m=float(np.median(error)) if error.size else None,
                p90_abs_m=float(np.percentile(error, 90)) if error.size else None,
            )
        )
    return dict(scans=len(offsets), max_offset_us=max(offsets), bins=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.folder, args.cache), indent=2))
