"""Export a separate, time-bounded AR200 reference. Keep the Osean original GPX intact."""

import csv
import gzip
import json
import os
import shutil
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree as ET


def export(dataset, folder):
    os.umask(0o077)
    data = json.loads((dataset / "session.json").read_text())
    track = data["tracks"][-1]["points"]
    gps = json.loads(gzip.decompress((dataset / "gps.json.gz").read_bytes()))
    root = ET.Element(
        "gpx",
        version="1.1",
        creator="OCC-Net",
        xmlns="http://www.topografix.com/GPX/1/1",
    )
    trk = ET.SubElement(root, "trk")
    ET.SubElement(trk, "name").text = "복귀 · 선박 AR200 수신 기록"
    previous = None
    count = 0
    for t, y, x in gps:
        if not track[0]["time"] <= t <= track[-1]["time"]:
            continue
        if previous is None or t - previous > 2:
            segment = ET.SubElement(trk, "trkseg")
        p = ET.SubElement(segment, "trkpt", lat=str(y), lon=str(x))
        ET.SubElement(p, "time").text = (
            datetime.fromtimestamp(t, UTC)
            .isoformat(timespec="microseconds")
            .replace("+00:00", "Z")
        )
        count += 1
        previous = t
    if not count:
        raise ValueError("No matching vessel positions")
    folder.mkdir(mode=0o700, exist_ok=False)
    path = folder / "AR200-return.gpx"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    assert len(ET.parse(path).findall(".//{*}trkpt")) == count
    shutil.copyfile(dataset / "gpx-comparison.csv", folder / "Osean-vs-AR200.csv")
    with (folder / "DJI-sync.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "파일",
                "원본 메타데이터 UTC",
                "영상 정렬 시작 KST",
                "적용 보정 초",
                "회전 상관계수",
                "원본 SHA-256",
                "관측 시작 이후 초",
                "영상 길이 초",
                "원본 timecode",
                "프레임 수",
                "PTS 및 패킷 크기 비교",
            ]
        )
        for c in data["clips"]:
            w.writerow(
                [
                    c["name"],
                    c["creation"],
                    datetime.fromtimestamp(
                        c["start"], timezone(timedelta(hours=9))
                    ).isoformat(),
                    round(c["start"] - c.get("metadataStart", c["start"]), 3),
                    (c.get("alignment") or {}).get("score"),
                    data.get("inputs", {}).get(c["name"]),
                    c["offset"],
                    round(c["end"] - c["start"], 6),
                    c["timecode"],
                    c["frames"],
                    c["verified"],
                ]
            )
    print("AR200 positions", count)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
