"""Keep nav.local's chart layers near the ship, independently of open browsers."""

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "charts"
LAYERS = (
    "VI_WRECKS_P",
    "VI_UWTROC_P",
    "VI_OBSTRN_P",
    "V_SVC_BUOY_A01",
    "V_SVC_BUOY_A02",
    "VI_MARCUL_A",
    "VI_CBLOHD_L",
    "VI_CBLSUB_L",
    "VI_PIPSOL_L",
    "VI_ACHARE_A",
    "VI_TSSLPT_A",
    "VI_PONTON_A",
    "VI_FLODOC_A",
    "VI_DEPCNT_L",
    "VI_DEPARE_A",
    "OSM_REEF_A",
    "depth",
)
BASE = "http://127.0.0.1:8001/api/khoa/"


def layer_data(layer, box):
    x, y, u, v = box
    path = "depth-geojson" if layer == "depth" else "wfs-geojson/" + layer
    try:
        with urlopen(
            f"{BASE}{path}?minlon={x:.4f}&minlat={y:.4f}&maxlon={u:.4f}&maxlat={v:.4f}",
            timeout=10,
        ) as response:
            data = json.load(response)
        if layer == "depth":
            return data["points"], data.get("tilesFailed", 0)
        return data["features"], data.get("cellsFailed", 0)
    except (OSError, ValueError, KeyError):
        return [], 1


def snapshot(x, y):
    # Match the same half-degree vector cache as nav.local. Depth is limited to this box.
    box = [round(v, 4) for v in (x - 0.09, y - 0.09, x + 0.09, y + 0.09)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        layers = list(pool.map(lambda name: layer_data(name, box), LAYERS))
    failed = [name for name, (_, err) in zip(LAYERS, layers, strict=True) if err]
    return {
        "timestamp": time.time(),
        "source": "nav.local",
        "bounds": box,
        "failed": failed,
        "layers": {
            name: items for name, (items, _) in zip(LAYERS, layers, strict=True)
        },
    }


def main():
    os.umask(0o077)
    CHARTS.mkdir(exist_ok=True)
    center = None
    refresh = 0
    while True:
        try:
            data = json.loads((ROOT / "positions.json").read_text())
            p = data.get("own")
            if (
                p
                and time.time() - p["timestamp"] < 10
                and (
                    not center
                    or time.time() > refresh
                    or abs(p["lon"] - center[0]) > 0.025
                    or abs(p["lat"] - center[1]) > 0.025
                )
            ):
                x, y = p["lon"], p["lat"]
                result = snapshot(x, y)
                if len(result["failed"]) == len(LAYERS):
                    raise OSError("chart source unavailable")
                if shutil.disk_usage(ROOT).free < 5 * 1024**3:
                    raise OSError("low space")
                path = CHARTS / f"chart-{int(result['timestamp'] * 1e6)}.json"
                temp = path.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(result, separators=(",", ":"), allow_nan=False)
                )
                temp.replace(path)
                center = (x, y)
                refresh = time.time() + (90 if result["failed"] else 900)
        except (OSError, KeyError, ValueError) as exc:
            print("chart", type(exc).__name__)
            time.sleep(20)
        time.sleep(5)


if __name__ == "__main__":
    main()
