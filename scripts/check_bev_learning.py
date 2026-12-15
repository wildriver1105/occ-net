"""Exercise three distinct synthetic voyages and a held-out run in a temporary DB."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import yaml

from occnet.bev.engine import Engine
from occnet.bev.learning import Ledger
from occnet.bev.profile import Profile
from occnet.bev.stream import replay
from landmark_demo import make


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    profile = Profile.load(Path("configs/vessel.yaml"))
    profile.vessel.gnss_frd_m = [0, 0, -2]
    cam = profile.cameras["bow"]
    cam.position_frd_m = [0, 0, -5]
    cam.pitch_deg = 0
    trials = [([1.8, -1.4], 2), ([0.5, -0.7], 2.05), ([1.5, -1], 1.97), ([0, 0], 2)]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, (bias, heading) in enumerate(trials):
            folder = root / str(i)
            make(
                folder,
                seconds=25,
                automatic=True,
                heading_bias=heading,
                position_bias=bias,
            )
            cam.hfov_deg = yaml.safe_load((folder / "camera.yaml").read_text())[
                "hfov_deg"
            ]
            with closing(
                Ledger(
                    root / "trial.db", profile.vessel.name, live=i < 3, voyage=str(i)
                )
            ) as ledger:
                engine = Engine(
                    profile, landmarks=folder / "chart.geojson", ledger=ledger
                )
                raw = []
                fixed = []
                for frames, timeline, t in replay(
                    profile, {"bow": folder / "input.mp4"}, folder / "sensor.csv", None
                ):
                    # Skip buoy detection. The actual landmark detector still sees the video.
                    for frame in frames:
                        frame.hits = []
                    state = engine.process(frames, timeline, t)
                    ref = state["cameras"]["bow"]["reference"]
                    if ref["applied"] and ref["matches"] >= 3:
                        raw.append(
                            np.median(
                                [
                                    v["raw_error_m"]
                                    for v in ref["observations"].values()
                                    if v["status"] == "confirmed"
                                ]
                            )
                        )
                        fixed.append(ref["error_m"])
                result = engine.finish()["bow"]
                print(
                    i + 1,
                    result["status"],
                    result["windows"],
                    result["range_scale"],
                    result["bearing_deg"],
                )
                assert (
                    result["status"]
                    == ("recorded", "recorded", "updated", "no_vote")[i]
                )
                if i == 3:
                    print(
                        "Held-out frames",
                        len(raw),
                        "median metres",
                        np.median(raw),
                        np.median(fixed),
                    )
                    assert len(raw) > 40 and np.median(raw) > np.median(fixed)
                else:
                    assert not fixed


if __name__ == "__main__":
    main()
