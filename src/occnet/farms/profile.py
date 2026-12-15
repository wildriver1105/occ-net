"""Append-only calibration history per vessel, mounting setup and farm."""

import csv
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import yaml

from ..geometry import CameraModel
from ..route.navigation import coordinates, number, read_csv
from ..route.projection import Settings
from .calibration import evaluate, parameters, vector
from .mapper import publish


def dump(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()


def pixel(row, cam):
    u, v = number(row["u"]), number(row["v"])
    if not (0 <= u < cam.width and 0 <= v < cam.height):
        raise ValueError("Invalid pixel coordinates")
    return [u, v]


def load_pass(folder, first=0, last=None):
    """Reduce a run to uniformly spaced usable frames plus any surveyed marks."""
    meta = json.loads((folder / "summary.json").read_text())
    if meta.get("landmark_corrections"):
        raise ValueError("Use raw passes for farm calibration, without --landmarks")
    cam = CameraModel.from_dict(meta["camera"])
    marks = {}
    if (folder / "marks.csv").is_file():
        for row in read_csv(folder / "marks.csv"):
            i = int(row["frame"])
            if first <= i and (last is None or i <= last):
                if number(row.get("height_m") or 0) != 0:
                    raise ValueError("Calibration references must be on the waterline")
                marks.setdefault(i, []).append([*pixel(row, cam), *coordinates(row)])
    if first < 0 or (last is not None and last < first):
        raise ValueError("Invalid frame window")
    file = folder / "observations.jsonl"
    usable = []
    marked = set()
    camera_ids = set()
    identity = hashlib.sha256()
    prior = -1
    with file.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            i = int(row["frame"])
            if i <= prior:
                raise ValueError("Frame indices must be increasing")
            prior = i
            if not row.get("pose"):
                continue
            # Independent of the applied extrinsics, detector weights and path.
            identity.update(
                json.dumps([i, row["timestamp"], row["pose"]], sort_keys=True).encode()
            )
            if i < first or (last is not None and i > last):
                continue
            camera_ids.add(row["camera"])
            if i in marks:
                marked.add(offset)
            if len(row["contacts"]) >= meta["limits"]["min_contacts"]:
                usable.append(offset)
        if len(camera_ids) != 1 or not usable or len(marked) != len(marks):
            raise ValueError(
                f"{folder}: check camera ID, contacts and mark frame numbers"
            )
        frames = []
        offsets = {
            usable[i]
            for i in np.linspace(0, len(usable) - 1, min(32, len(usable)), dtype=int)
        }
        for offset in sorted(offsets | marked):
            stream.seek(offset)
            row = json.loads(stream.readline())
            pts = (
                [[*pixel(p, cam), number(p["context"])] for p in row["contacts"]]
                if offset in offsets
                else []
            )
            frames.append(
                dict(
                    frame=row["frame"],
                    pose=row["pose"],
                    contacts=pts,
                    marks=marks.get(row["frame"], []),
                )
            )
    return dict(
        source=meta.get("video_sha256") or identity.hexdigest(),
        navigation=identity.hexdigest(),
        first=first,
        last=last if last is not None else prior,
        camera=cam.to_dict(),
        camera_id=camera_ids.pop(),
        settings=meta["settings"],
        limits=meta["limits"],
        folder=str(folder.resolve()),
        frames=frames,
    )


def signature(cam, camera_id, cfg):
    return dict(
        camera_id=camera_id,
        model=cam.model,
        width=cam.width,
        height=cam.height,
        K=cam.K.tolist(),
        dist=cam.dist.tolist(),
        height_m=cfg.height_m,
        offset=list(cfg.offset_frd_m),
        **({"gnss": list(cfg.gnss_frd_m)} if cfg.gnss_frd_m is not None else {}),
    )


def read_state(profile):
    path = profile / "state.json"
    return json.loads(path.read_text()) if path.exists() else None


def apply_profile(profile, camera_id, cfg, size=None):
    state = read_state(profile)
    if state is None:
        return cfg
    sig = state["signature"]
    if size is not None and size != (sig["width"], sig["height"]):
        raise ValueError("Profile and input frame dimensions differ")
    camera = cfg.camera(sig["width"], sig["height"])
    if signature(camera, camera_id, cfg) != sig:
        raise ValueError("Profile camera or installation mismatch")
    if parameters(vector(cfg)) not in (
        state["active"],
        parameters(vector(Settings(**state["baseline"]))),
    ):
        raise ValueError("Use the original rig settings or the current profile")
    return replace(cfg, **state["active"])


def save_comparison(folder, report, old, new):
    (folder / "report.json").write_bytes(dump(report))
    with (folder / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="stage a b validation iou center_m boundary_mean_m boundary_p95_m".split(),
        )
        writer.writeheader()
        for stage in ("before", "after"):
            for row in report.get(stage, []):
                writer.writerow(dict(stage=stage, **row))
    if not old:
        return
    # Same metric extent and orientation for both panels.
    points = np.vstack([line for shape in old + (new or []) for line in shape.contours])
    center = (points.max(0) + points.min(0)) / 2
    scale = 360 / max(np.ptp(points, axis=0).max(), 1)
    colors = [
        "#0284c7",
        "#059669",
        "#7c3aed",
        "#ea580c",
        "#b91c1c",
        "#0369a1",
        "#0f766e",
        "#475569",
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="580" viewBox="0 0 1000 580" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
    ]
    for i, (stage, shapes, title) in enumerate(
        [("before", old, "보정 전"), ("after", new, "보정 후보")]
    ):
        if not shapes:
            continue
        dx = 500 * i
        svg.append(
            f'<rect x="{dx + 10}" y="10" width="480" height="495" rx="12" fill="white"/>'
        )
        svg.append(
            f'<text x="{dx + 35}" y="45" font-size="21" fill="#173351">{title} · 북쪽 ↑</text>'
        )
        for j, shape in enumerate(shapes):
            for line in shape.contours:
                coords = " ".join(
                    f"{dx + 250 + (e - center[1]) * scale:.1f},{258 - (n - center[0]) * scale:.1f}"
                    for n, e in line
                )
                svg.append(
                    f'<polygon points="{coords}" stroke="{colors[j]}" stroke-width="1.6" fill="none"/>'
                )
        stats = [r for r in report[stage] if r["validation"]]
        if stats:
            iou = np.mean([r["iou"] for r in stats])
            error = np.mean([r["boundary_mean_m"] for r in stats])
            svg.append(
                f'<text x="{dx + 35}" y="482" font-size="16" fill="#173351">검증 {report["holdout"]} · 평균 겹침 {iou:.1%} · 경계 차이 {error:.2f} m</text>'
            )
    for i, p in enumerate(report["passes"]):
        svg.append(
            f'<text x="{32 + i * 120}" y="548" fill="{colors[i]}" font-weight="bold">{p["name"]} · {p["heading_deg"]:.0f}°</text>'
        )
    (folder / "comparison.svg").write_text("\n".join(svg + ["</svg>"]))


def update(profile, windows):
    profile = Path(profile)
    profile.mkdir(parents=True, exist_ok=True)
    with (profile / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_state(profile)
        pending = []
        for folder, first, last in windows:
            entry = load_pass(Path(folder), first, last)
            cfg = Settings(**entry["settings"])
            sig = signature(
                CameraModel.from_dict(entry["camera"]), entry["camera_id"], cfg
            )
            if state is None:
                state = dict(
                    signature=sig,
                    baseline=asdict(cfg),
                    active=parameters(vector(cfg)),
                    runs=[],
                    revision=0,
                )
            if state["signature"] != sig:
                raise ValueError("Profile camera or installation mismatch")
            overlaps = [
                run
                for run in state["runs"]
                if {run["source"], run.get("navigation")}
                & {entry["source"], entry["navigation"]}
                and run["first"] <= entry["last"]
                and entry["first"] <= run["last"]
            ]
            if overlaps:
                if any(
                    (r["first"], r["last"]) == (entry["first"], entry["last"])
                    for r in overlaps
                ):
                    continue
                raise ValueError("Pass overlaps an existing frame window")
            entry["name"] = f"P{len(state['runs']) + 1:02d}"
            state["runs"].append(
                {
                    key: entry[key]
                    for key in (
                        "source",
                        "navigation",
                        "first",
                        "last",
                        "name",
                        "folder",
                    )
                }
            )
            pending.append(entry)
        if not pending:
            if not state:
                raise ValueError("No passes specified")
            return profile / state["current"], "duplicate"
        previous = [
            run for run in state["runs"][: -len(pending)] if not run.get("excluded")
        ]
        if len(pending) > 8:
            raise ValueError("Add up to eight passes per batch")
        recent = (previous + pending)[-8:]
        records = [
            r if "frames" in r else json.loads((profile / r["snapshot"]).read_text())
            for r in recent
        ]
        baseline = Settings(**state["baseline"])
        current = replace(baseline, **state["active"])
        report, old, new = evaluate(records, baseline, vector(current))
        for run in state["runs"][-len(pending) :]:
            run["excluded"] = run["name"] in report["excluded"]
        revision = state["revision"] + 1
        while (profile / f"v{revision:04}").exists():
            revision += 1
        dest = profile / f"v{revision:04}"
        with tempfile.TemporaryDirectory(dir=profile) as tmp:
            folder = Path(tmp) / "result"
            folder.mkdir()
            for run, entry in zip(state["runs"][-len(pending) :], pending):
                file = entry["name"] + ".json"
                (folder / file).write_bytes(dump(entry))
                run["snapshot"] = str(Path(dest.name) / file)
            state.update(revision=revision, current=dest.name, active=report["active"])
            save_comparison(folder, report, old, new)
            settings = asdict(replace(baseline, **state["active"]))
            if settings["intrinsics"]:
                (folder / "camera.json").write_bytes(dump(records[0]["camera"]))
                settings["intrinsics"] = "camera.json"
            (folder / "camera.yaml").write_text(
                yaml.safe_dump(settings, sort_keys=False)
            )
            (folder / "state.json").write_bytes(dump(state))
            folder.rename(dest)
        publish(profile / "state.json", dump(state))
        return dest, report["reason"]
