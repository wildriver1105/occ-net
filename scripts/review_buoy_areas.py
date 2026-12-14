"""Write an offline browser for the versioned masks, with no server or external assets."""

import argparse
from pathlib import Path
import json
from html import escape
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

from buoy_routes import raster

# Index, RGB and opacity are shared by the legend and the overlay.
COLORS = [
    ("육지·섬", "#fa5856", 118),
    ("부표군", "#ffa71d", 175),
    ("양식장", "#ff549e", 152),
    ("완충 구역", "#ffec75", 120),
    ("부표군 불확실", "#b195ff", 125),
    ("자선 부품", "#9fbcce", 152),
    ("남긴 후보", "#48ffcd", 220),
    ("보류한 후보", "#ffffff", 230),
]
PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>부표군과 해안 검수</title>
<style>
body{background:#101c29;color:#e5eff9;font:16px/1.6 system-ui;margin:auto;max-width:1040px;padding:20px}
h1{font-size:24px}figure{margin:14px 0;position:relative}img{display:block;width:100%}
#overlay{position:absolute;inset:0}button,select{padding:8px;background:#21374e;color:white;border:1px solid #536577;border-radius:6px;font-size:16px}
a{color:#8af3dd}span{white-space:nowrap;margin-right:14px}#name{overflow-wrap:anywhere}button{cursor:pointer}
</style>
<h1>부표군과 해안 검수</h1>
<select id="filter"><option value="hold">항로 보류</option><option value="legacy">기존 밀집 기준 충돌</option>
<option value="changed">개별 수정</option><option value="shore">육지·섬</option><option value="cluster">부표군</option>
<option value="unresolved">밀집 경계 불확실</option><option value="candidate">남긴 항로</option><option value="all">전체</option></select>
<button id="prev">← 이전</button> <button id="next">다음 →</button> <button id="toggle">라벨 숨기기</button> <span id="count"></span>
<figure><img id="photo" alt="선박 또는 드론 촬영 사진"><img id="overlay" alt="영역과 후보 항로 외곽선"></figure>
<div>LEGEND</div>
<p id="name"></p>
<p>선은 기존 항로 후보의 외곽입니다. 색이 없는 곳에도 장애물이 있을 수 있습니다. 실제 항해에 사용할 수 없습니다.</p>
<script>
const rows=RECORDS, el=id=>document.getElementById(id);
let list=[], i=0;
function show(step){
 if(!list.length){el('count').textContent='0장';el('photo').removeAttribute('src');el('overlay').removeAttribute('src');el('name').replaceChildren();return}
 i=(i+step+list.length)%list.length;
 const [ref,tags]=list[i];
 el('photo').src='scene/images/'+ref+'.jpg';
 el('overlay').src='overlays/'+ref+'.png';
 el('count').textContent=(i+1)+' / '+list.length;
 const a=document.createElement('a');a.href='images/'+ref+'.jpg';a.textContent='원본 열기';
 el('name').replaceChildren(a,'  '+decodeURIComponent(ref));
}
el('filter').onchange=()=>{list=rows.filter(r=>r[1].includes(el('filter').value));i=0;show(0)};
el('prev').onclick=()=>show(-1);el('next').onclick=()=>show(1);
el('toggle').onclick=()=>{const hidden=el('overlay').style.display==='none';el('overlay').style.display=hidden?'block':'none';el('toggle').textContent=hidden?'라벨 숨기기':'라벨 보기'};
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft')show(-1);if(e.key==='ArrowRight')show(1)};
el('filter').onchange();
</script></html>"""


def render(out, root):
    rows = []
    palette = [0, 0, 0]
    for _, color, _ in COLORS:
        palette.extend(bytes.fromhex(color[1:]))
    alpha = bytes([0] + [a for _, _, a in COLORS])
    for line in (out / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        a = r["audit"]
        ref = r["split"] + "/" + r["stem"]
        area = cv2.imread(str(out / "masks" / (ref + ".png")), 0)
        scene = cv2.imread(str(out / "scene/masks" / (ref + ".png")), 0)
        labels = np.zeros_like(scene)
        for i, mask in enumerate(
            [scene == 2, area == 2, area == 1, area == 3, area == 255, scene == 4], 1
        ):
            labels[mask] = i
        hold = r["status"] == "area_review_hold"
        if r["centerline"] or hold:
            for s in (root / "labels" / (ref + ".txt")).read_text().splitlines():
                if s.startswith("6 "):
                    p = np.fromstring(s[2:], sep=" ").reshape(-1, 2)
                    cv2.polylines(
                        labels, [raster(scene.shape, p)], True, 8 if hold else 7, 2
                    )
        image = Image.fromarray(labels)
        image.putpalette(palette)
        path = out / "overlays" / (ref + ".png")
        path.parent.mkdir(exist_ok=True, parents=True)
        image.save(path, transparency=alpha, compress_level=1)
        tags = dict(
            all=True,
            hold=hold,
            changed=a["review"],
            legacy=a["legacy_overlap"],
            shore=a["land"],
            cluster=a["cluster"],
            candidate=r["centerline"],
            unresolved=a["buoys"] >= 15 and not a["cluster"] and not a["explicit"],
        )
        rows.append([quote(ref), [k for k, v in tags.items() if v]])
    legend = "".join(
        f'<span style="color:{color}">■ {escape(name)}</span>'
        for name, color, _ in COLORS
    )
    (out / "review.html").write_text(
        PAGE.replace("LEGEND", legend).replace("RECORDS", json.dumps(rows))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/buoy_routes"))
    p.add_argument("--out", type=Path, default=Path("data/buoy_routes/areas-v1"))
    args = p.parse_args()
    render(args.out, args.data)
