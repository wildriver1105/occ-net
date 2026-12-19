"""Local recording of two synthetic cameras as the hull rotates under a fixed plan."""

import argparse
import base64
import io
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from occnet.bev import demo
from occnet.bev.profile import Profile
from occnet.bev.engine import Engine, Exposure
from occnet.route.navigation import Timeline, ecef
from occnet.route.projection import View


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    profile = Profile.load(Path("configs/vessel.yaml"))
    route = ecef([demo.ORIGIN.latlon(np.array(p)) for p in [(0, 0), (42, 0), (70, 9)]])
    engine = Engine(profile, route=route, demo=True)

    def font(size):
        return ImageFont.truetype(
            "/System/Library/Fonts/AppleSDGothicNeo.ttc", size, index=5
        )

    def sample(t):
        turn = -85 * np.clip((t - 1.5) / 5, 0, 1)
        return dict(
            timestamp=t,
            lat=35,
            lon=129,
            heading_deg=float(turn % 360),
            ref="True",
            pitch_deg=1,
            roll_deg=9 * np.sin(t),
            heave_m=0.0,
        )

    rows = []
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1280x600",
            "-pix_fmt",
            "rgb24",
            "-r",
            "15",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            str(out / "camera-choice.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as p:
        for i in range(135):
            t = i / 15
            tl = Timeline(
                None,
                profile.settings("bow"),
                rows=[sample(t + j * 0.1) for j in range(-2, 3)],
            )
            frames = []
            for name in profile.cameras:
                cfg = profile.settings(name)
                view = View(tl.pose(t), cfg.camera(640, 360), cfg)
                frames.append(Exposure(name, t, *demo.render(view, t)))
            s = engine.process(frames, tl, t)
            picked = s["route_camera"]["level"]
            rows.append(
                dict(
                    t=t,
                    heading=s["pose"]["heading"],
                    selected=picked,
                    plans={k: c["plan"] for k, c in s["cameras"].items()},
                )
            )
            canvas = Image.new("RGB", (1280, 600), "#091219")
            d = ImageDraw.Draw(canvas)
            d.text(
                (32, 21),
                "계획 항로에 따른 카메라 자동 선택    /    합성 시험",
                font=font(30),
            )
            d.text(
                (1248, 25),
                f"선수 방위  {s['pose']['heading']:05.1f}°    ·    {t:.2f} s",
                anchor="ra",
                font=font(24),
                fill="#9cb2c4",
            )
            for j, (name, label) in enumerate(
                [("bow", "선수 카메라    0°"), ("starboard", "우현 카메라    +85°")]
            ):
                x = 640 * j + 12
                image = Image.open(
                    io.BytesIO(base64.b64decode(s["cameras"][name]["level"]))
                )
                canvas.paste(image.resize((616, 347)), (x, 130))
                color = "#59e1c9" if name == picked else "#91aabb"
                d.text((x + 20, 85), label, font=font(24), fill=color)
                if name == picked:
                    d.rectangle((x, 130, x + 615, 476), outline=color, width=4)
                    d.text(
                        (x + 590, 85),
                        "●  자동 선택",
                        anchor="ra",
                        font=font(23),
                        fill=color,
                    )
            d.text(
                (32, 506),
                "파란 선    계획 항로      /      노란 원    모의 부표      /      민트색 테두리    선택 화면",
                font=font(21),
                fill="#91caff",
            )
            d.text(
                (32, 548),
                "선체가 좌현으로 회전할 때 같은 항로가 다른 카메라 시야에 들어오는지 확인하는 시험입니다.",
                font=font(20),
                fill="#afc1cb",
            )
            p.stdin.write(canvas.tobytes())
        p.stdin.close()
        assert p.wait() == 0
    (out / "camera-choice.json").write_text(json.dumps(rows, indent=2))
    print(
        [
            (i, r["selected"])
            for i, r in enumerate(rows)
            if not i or r["selected"] != rows[i - 1]["selected"]
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/visual-trial-auto"))
    render(parser.parse_args().out)
