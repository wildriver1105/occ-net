"""Composite Korean technical titles over Blender passes, with 30 fps timing."""

from pathlib import Path
from functools import lru_cache
import os
import json
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
src = Path(os.environ.get("OUTHAUL_FRAMES", ROOT / "frames"))
font = os.environ.get("OUTHAUL_FONT", "/System/Library/Fonts/AppleSDGothicNeo.ttc")
navy = "#10273A"
mint = "#60E9C5"
ice = "#E5F1FA"
grey = "#A9C1D3"
orange = "#FF9A45"
blue = "#70B7FF"
shots = [0, 1, 5, 2, 3]
names = [
    "아웃홀 시험대",
    "직선 구동기와 이동판",
    "두 도르래의 동시 이동",
    "클루와 장력 센서",
    "복귀추의 역할",
]
captions = [
    (
        "구동기가 줄어들면 클루가 붐 끝으로 이동합니다.",
        "구동기가 늘어나면 클루가 마스트 쪽으로 돌아옵니다.",
    ),
    (
        "로드가 들어오면서 주황색 이동판과 A를 당깁니다.",
        "로드가 나오면서 이동판과 A가 오른쪽으로 갑니다.",
    ),
    (
        "파란 줄의 양 끝은 고정되고 A와 B가 함께 왼쪽으로 갑니다.",
        "A와 B가 오른쪽으로 돌아옵니다. 가운데 흰 띠는 두 배로 움직입니다.",
    ),
    (
        "D에서 줄이 꺾여 클루와 센서가 B와 반대로 이동합니다.",
        "B가 오른쪽으로 가면 클루와 센서는 왼쪽으로 돌아옵니다.",
    ),
    (
        "당길 때는 녹색 줄이 E를 지나 추를 들어 올립니다.",
        "놓을 때는 추의 무게가 세일처럼 줄을 다시 당겨 줍니다.",
    ),
]
# object index, horizontal offset to caption, caption y, label, color
callouts = [
    [
        (6, -35, 242, "L16 구동기", orange),
        (0, 20, 680, "A  이동 도르래", blue),
        (1, -30, 730, "B  이동 도르래", blue),
        (2, -60, 230, "클루 표식", orange),
        (3, 40, 305, "장력 센서", mint),
        (5, 74, 739, "D  방향 전환", mint),
    ],
    [
        (7, -30, 737, "471  클리트", blue),
        (6, 0, 247, "L16   ·   12 V", orange),
        (0, 42, 255, "A   ·   22 mm", blue),
    ],
    [
        (0, -8, 260, "A  구동기 쪽", blue),
        (8, -100, 238, "C  고정점", ice),
        (1, 25, 862, "B  클루 쪽", blue),
        (10, 0, 756, "줄의 이동 표식", ice),
    ],
    [
        (9, -62, 240, "E  아래로", mint),
        (2, -20, 247, "클루 표식", orange),
        (1, -215, 763, "B  이동", blue),
        (3, 0, 238, "3138  로드셀", mint),
        (5, 0, 756, "D   ·   57 mm", mint),
    ],
    [(4, 415, 650, "복귀추", orange), (9, -485, 542, "E  수직 전환", mint)],
]


aboard = "--boom" in sys.argv
if aboard:
    shots = [6]
    names = ["붐 내부와 피트 조작줄"]
    captions = [
        (
            "피트 클러치를 잠근 채 A를 당기면 클루가 붐 끝으로 갑니다.",
            "로드가 나오면 세일의 복귀력으로 클루가 마스트 쪽으로 갑니다.",
        )
    ]
    callouts = [
        [
            (6, -35, 186, "L16 구동기", orange),
            (0, 85, 476, "A  이동판", blue),
            (1, -68, 489, "B  이동 도르래", blue),
            (2, -78, 187, "세일 클루", orange),
            (3, 0, 495, "장력 센서", mint),
            (5, 38, 497, "붐 끝", mint),
            (7, 0, 723, "피트 클러치", blue),
            (8, 184, 585, "마스트 옆 조작줄", blue),
            (4, 125, 718, "데크 오거나이저", ice),
        ]
    ]


@lru_cache(None)
def face(size, bold):
    return ImageFont.truetype(
        font, size, index=(6 if bold else 2) if font.endswith("ttc") else 0
    )


def overlay(im, chapter, n, q, points):
    d = ImageDraw.Draw(im)

    def txt(x, y, t, size=30, c=ice, b=True, an="lm"):
        d.text((x, y), t, font=face(size, b), fill=c, anchor=an)

    def tag(j, dx, y, t, col):
        a, b = points[j]
        if j == 10:
            a -= round(7 * 1920 / 564)  # nearest white band at x=458 mm
        x = a + dx
        half = int(face(31, True).getlength(t) / 2) + 28
        assert x - half > 0 and x + half < 1920
        end = y + (28 if y < b else -28)
        d.line([(a, b), (x, end)], fill=navy, width=4)
        d.ellipse((a - 8, b - 8, a + 8, b + 8), fill=col, outline=navy, width=3)
        d.rounded_rectangle((x - half, y - 30, x + half, y + 30), radius=12, fill=navy)
        txt(x, y, t, 31, col, True, "mm")

    for t in callouts[chapter]:
        tag(*t)
    rev = n >= 120
    sign = 1 if rev else -1

    def arrow(x, y, sgn, color, vertical=False):
        def tr(i, k):
            return (x + k, y + sgn * i) if vertical else (x + sgn * i, y + k)

        d.polygon(
            [
                tr(i, k)
                for i, k in [
                    (-64, -6),
                    (32, -6),
                    (32, -18),
                    (68, 0),
                    (32, 18),
                    (32, 6),
                    (-64, 6),
                ]
            ],
            fill=color,
            outline=navy,
            width=3,
        )

    if aboard:
        arrow(1000, 255, sign, blue)
        arrow(1614, 219, -sign, orange)
    if chapter == 1:
        arrow(points[0][0], 672, sign, orange)
    if chapter == 2:
        arrow(points[0][0], 641, sign, blue)
        arrow(points[1][0], 487, sign, blue)
    if chapter == 3:
        arrow(points[2][0], 543, -sign, orange)
        arrow(points[1][0] + 105, 670, sign, blue)
    if chapter == 4:
        arrow(748, points[4][1], sign, orange, True)
    d.rectangle((0, 0, 1920, 118), fill=navy)
    txt(60, 60, "OCC   /   OUTHAUL", 30, mint)
    d.line((347, 34, 347, 84), fill="#58778A", width=2)
    txt(389, 60, f"0{chapter + 1}   {names[chapter]}", 45)
    txt(
        1858,
        60,
        "배치 개념도     /     선체 길이 축약"
        if aboard
        else "육상 시제품     /     동작 속도 가속",
        27,
        grey,
        False,
        "rm",
    )
    d.rectangle((0, 938, 1920, 1080), fill=navy)
    col = mint if rev else orange
    d.rounded_rectangle((54, 972, 190, 1038), radius=12, fill=col)
    txt(122, 1006, "풀림" if rev else "당김", 34, navy, True, "mm")
    txt(218, 1006, captions[chapter][int(rev)], 32, ice)
    for x, label, v, c in [
        (1446, "로드 위치", 25 + q, orange),
        (1710, "클루 당김량", 20 - q, mint),
    ]:
        txt(x, 977, label, 23, grey, False, "mm")
        txt(x, 1024, f"{v:04.1f} mm", 37, c, True, "mm")
    d.rectangle(
        (0, 1071, int(1920 * (chapter * 240 + n + 1) / (240 * len(shots))), 1079),
        fill=mint,
    )
    return im


def run(preview):
    if not preview:
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-s",
                "1920x1080",
                "-framerate",
                "30",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-g",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(ROOT / ("boom.ko.mp4" if aboard else "outhaul.ko.mp4")),
            ],
            stdin=subprocess.PIPE,
        )
    for k, i in enumerate(shots):
        table = json.loads((src / f"s{i}.json").read_text())
        for n in [0, 60, 120] if preview else range(240):
            j = max(0, min(90, n - 15, 225 - n))
            with Image.open(src / f"s{i}" / f"{j:03}.png") as frame:
                im = overlay(frame.convert("RGB"), k, n, *table[j])
                if preview:
                    im.thumbnail((960, 540))
                    im.save(src / f"test{k}-{n}.png")
                else:
                    process.stdin.write(im.tobytes())
    if not preview:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg encoding failure")


if __name__ == "__main__":
    run("--preview" in sys.argv)
