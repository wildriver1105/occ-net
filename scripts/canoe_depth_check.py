"""Spot check stereo depth against an adjacent independent CANOE lidar scan."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from occnet.depth.stereo import StereoDepth, StereoDepthConfig
from occnet.geometry import CameraModel, RigCalibration


def check(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    K = np.loadtxt(folder / "P_cam.txt")[:3, :3]
    cams = {
        key: CameraModel(key, 2048, 1152, K, np.zeros(5)) for key in ["left", "right"]
    }
    rig = RigCalibration(
        "left", cams, {"right": np.loadtxt(folder / "T_cam_left_cam_right.txt")}
    )
    stereo = StereoDepth(
        rig, "left", "right", StereoDepthConfig(wls_filter=False, max_depth_m=40)
    )
    pair = [cv2.imread(str(folder / name)) for name in ("first.png", "first_r.png")]
    depth = stereo(*pair)
    scan = np.fromfile(folder / "1755803973064449.bin", dtype="3f8,u2,u8,u2,u2")
    xyz = scan["f0"]
    transform = np.loadtxt(folder / "T_cam_left_lidar.txt")
    camera = xyz @ transform[:3, :3].T + transform[:3, 3]
    points = camera[(camera[:, 2] >= 2) & (camera[:, 2] <= 40)]
    pixel = points @ stereo.rect_left.K.T
    x, y = np.rint(pixel[:, :2] / pixel[:, 2:]).astype(int).T
    inside = (x >= 0) & (x < 2048) & (y >= 0) & (y < 1152)
    z = np.full(depth.shape, np.inf)
    np.minimum.at(z, (y[inside], x[inside]), points[inside, 2])
    report = dict(
        camera_utc_us=1755803973045064,
        lidar_utc_us=1755803973064449,
        baseline_m=stereo.baseline_m,
        bins=[],
    )
    for lo, hi in [(2, 10), (10, 20), (20, 40)]:
        m = (z >= lo) & (z < hi)
        good = m & (depth > 0)
        err = np.abs(depth[good] - z[good])
        report["bins"].append(
            dict(
                range_m=[lo, hi],
                projected=int(m.sum()),
                valid=int(good.sum()),
                median_abs_m=float(np.median(err)) if len(err) else None,
                p90_abs_m=float(np.percentile(err, 90)) if len(err) else None,
            )
        )
    color = cv2.applyColorMap(
        np.uint8(np.clip(depth / 40, 0, 1) * 255), cv2.COLORMAP_TURBO
    )
    color[depth == 0] = 0
    cv2.imwrite(
        str(out / "stereo.jpg"),
        cv2.resize(
            np.vstack([pair[0], color]), (960, 1080), interpolation=cv2.INTER_AREA
        ),
    )
    (out / "stereo.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("out/destination-trial"))
    parser.add_argument("--out", type=Path, default=Path("out/route-suite"))
    args = parser.parse_args()
    check(args.folder, args.out)
