"""``occnet sail ...`` commands."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

sail_app = typer.Typer(no_args_is_help=True,
                       help="Sail flying shape (camber, draft, twist) from draft stripes.")
console = Console()

_CFG = typer.Option(None, "--config", "-c", help="Path to sail.yaml (default configs/sail.yaml)")
_DET = typer.Option(None, "--detector", "-d", help="color | yolo (default: from the config)")
_WTS = typer.Option(None, "--weights", "-w", help="YOLO weights (default: from the config)")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def _detector(cfg, kind, weights):
    from .detect import make_detector

    kind = kind or cfg.detector
    return make_detector(kind, cfg.stripes, weights or cfg.yolo_weights), kind


def _frames(path: Path, max_frames: Optional[int]):
    import cv2

    if path.suffix.lower() in VIDEO_EXT:
        from ..video import VideoSource

        with VideoSource(path) as src:
            for fr in src.frames(max_frames):
                yield fr.index, fr.image
    else:
        img = cv2.imread(str(path))
        if img is None:
            raise typer.BadParameter(f"could not read image {path}")
        yield 0, img


def _table(results, title: str, truth: Optional[dict] = None) -> Table:
    t = Table(title=title)
    vs_boom = any("twist_vs_boom_deg" in r.extra for r in results)
    cols = ["stripe", "height m", "chord m", "camber %", "draft %", "twist °", "entry °", "exit °"]
    for col in cols + ["vs boom °"] * vs_boom:
        t.add_column(col, justify="right")
    for r in sorted(results, key=lambda r: r.metrics.height_m):
        m = r.metrics
        row = [m.name, f"{m.height_m:.2f}", f"{m.chord_m:.2f}", f"{m.camber_pct:.1f}",
               f"{m.draft_pct:.1f}", f"{m.twist_deg:.1f}", f"{m.entry_deg:.1f}", f"{m.exit_deg:.1f}"]
        if vs_boom:
            v = r.extra.get("twist_vs_boom_deg")
            row.append("" if v is None else f"{v:+.1f}")
        t.add_row(*row)
    t.caption = "twist: chord angle off the centreline, + = leech to starboard" + (
        "; vs boom: the same, measured from the boom" if vs_boom else "")
    return t


def _boom_line(boom, cfg_enabled: bool) -> Optional[str]:
    if not cfg_enabled:
        return None
    if boom is None:
        return "[yellow]boom band not found[/yellow]"
    side = "starboard" if boom.angle_deg >= 0 else "port"
    how = "two cameras" if boom.n_views == 2 else "one camera, on the boom-length sphere"
    return (f"boom {abs(boom.angle_deg):.1f}° to {side}, lift {boom.lift_deg:+.1f}° "
            f"({how}; band {boom.distance_m:.2f} m from the gooseneck)")


def _boom_rows(frame: int, boom) -> list[dict]:
    return [] if boom is None else [{"frame": frame, "name": "boom", **boom.to_dict()}]


def _bend_table(bend, z_top: float, title: str, truth=None) -> Optional[Table]:
    """Mast markers found, their offsets, and the fitted bend."""
    if bend is None:
        return None
    t = Table(title=f"{title} — {len(bend.points)}/{bend.n_expected} mast markers found")
    faces = any(p.face_azimuth_deg is not None for p in bend.points)
    cols = ["marker", "height m", "forward cm", "starboard cm", "views", "rms px"] + (["faces az/el °"] * faces)
    if truth is not None:
        cols.insert(4, "true fwd cm")
    for col in cols:
        t.add_column(col, justify="right")
    for p in bend.points:
        face = (f"{p.face_azimuth_deg:.0f}/{p.face_elevation_deg:.0f}" if p.face_azimuth_deg is not None
                else "")
        row = [str(p.id), f"{p.height_m:.2f}", f"{100 * p.fwd_m:+.1f}", f"{100 * p.stbd_m:+.1f}",
               str(p.n_views), f"{p.rms_px:.2f}"] + [face] * faces
        if truth is not None:
            row.insert(4, f"{-100 * truth(p.height_m)[0]:+.1f}")
        t.add_row(*row)
    s = bend.summary(z_top)
    if s is not None:
        t.caption = (f"max bend {100 * s['fwd_m']:+.1f} cm forward at {s['fwd_at_m']:.1f} m, "
                     f"{100 * s['stbd_m']:+.1f} cm to starboard at {s['stbd_at_m']:.1f} m "
                     f"(from the tack-to-head line)")
    else:
        t.caption = "fewer than 2 markers found: no bend curve"
    return t


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # stripe and mast rows differ
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _bend_rows(frame: int, bend) -> list[dict]:
    """Mast marker offsets as CSV rows alongside the stripe rows (name = mast_<id>)."""
    if bend is None:
        return []
    return [{"frame": frame, "name": f"mast_{p.id}", "height_m": p.height_m,
             "mast_fwd_m": p.fwd_m, "mast_stbd_m": p.stbd_m, "rms_px": p.rms_px} for p in bend.points]


@sail_app.command()
def demo(
    out: Path = typer.Option(Path("out/sail"), "--out", "-o"),
    rise: float = typer.Option(0.2, "--rise", help="Leech rise of the synthetic stripes, metres"),
    bend: float = typer.Option(0.0, "--bend", help="Forward mast bend at mid-height, metres"),
    weights: Optional[str] = typer.Option(None, "--weights", "-w", help="Also run a YOLO detector"),
    markers: Optional[str] = typer.Option(None, "--markers", help="Put targets on the mast: band | aruco"),
) -> None:
    """Measure a synthetic sail with known shape, every available way, against the truth.

    Needs no camera and no calibration. ``--rise`` makes the stripes fly out of
    level, which is the case the single-camera method cannot see.
    """
    from .run import demo_scene, mast_truth, run_demo

    comps, extras = run_demo(out, rise_m=rise, weights=weights, bend_m=bend, markers=markers)
    bends = extras["mast"]
    t = Table(title=f"synthetic sail, leech rise {rise:.2f} m, mast bend {bend:.2f} m — measured (error)")
    for col in ("method", "stripe", "camber %", "draft %", "twist °"):
        t.add_column(col, justify="right")
    for c in comps:
        if c.measured is None:
            t.add_row(c.method, c.name, "not found", "", "")
            continue
        t.add_row(c.method, c.name,
                  f"{c.measured['camber_pct']:.2f} ({c.err('camber_pct'):+.2f})",
                  f"{c.measured['draft_pct']:.1f} ({c.err('draft_pct'):+.1f})",
                  f"{c.measured['twist_deg']:.2f} ({c.err('twist_deg'):+.2f})")
    truth = {c.name: c.truth for c in comps}
    for n, tr in truth.items():
        t.add_row("truth", n, f"{tr['camber_pct']:.2f}", f"{tr['draft_pct']:.1f}", f"{tr['twist_deg']:.2f}")
    console.print(t)
    if bends:
        shape = demo_scene(rise, bend)[0]
        for name, b in bends.items():
            console.print(_bend_table(b, shape.luff_m, f"{markers} markers, {name}",
                                      truth=lambda z: mast_truth(shape, z)))
    bt = Table(title="boom, band 3 m from the gooseneck — measured (error)")
    for col in ("method", "angle °", "lift °"):
        bt.add_column(col, justify="right")
    tr = extras["boom_truth"]
    for name, b in extras["boom"].items():
        if b is None:
            bt.add_row(name, "not found", "")
        else:
            bt.add_row(name, f"{b.angle_deg:.2f} ({b.angle_deg - tr['angle_deg']:+.2f})",
                       f"{b.lift_deg:.2f} ({b.lift_deg - tr['lift_deg']:+.2f})")
    bt.add_row("truth", f"{tr['angle_deg']:.2f}", f"{tr['lift_deg']:.2f}")
    console.print(bt)
    console.print(f"annotated images -> {out}/")


@sail_app.command()
def synth(
    out: Path = typer.Option(Path("data/sail_synth"), "--out", "-o"),
    n: int = typer.Option(3000, "--n", help="Training images"),
    val: int = typer.Option(300, "--val", help="Validation images"),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """Render a YOLO pose dataset of randomised sails with labelled stripes."""
    from .dataset import write_dataset

    yaml_path = write_dataset(out, n_train=n, n_val=val, seed=seed)
    console.print(f"dataset config: {yaml_path}")


@sail_app.command()
def train(
    data: Path = typer.Option(Path("data/sail_synth/data.yaml"), "--data"),
    model: str = typer.Option("yolo11n-pose.pt", "--model", help="Starting weights or a model yaml"),
    epochs: int = typer.Option(30, "--epochs"),
    imgsz: int = typer.Option(640, "--imgsz"),
    batch: int = typer.Option(16, "--batch"),
    device: Optional[str] = typer.Option(None, "--device", help="mps | cpu | 0 (default: best available)"),
) -> None:
    """Train the YOLO pose stripe detector (needs: uv sync --extra sail-yolo)."""
    from .dataset import train as run_train

    run_train(data, model=model, epochs=epochs, imgsz=imgsz, batch=batch, device=device)
    console.print("weights -> out/sail_yolo/stripes/weights/best.pt")


@sail_app.command("eval")
def evaluate(
    data: Path = typer.Option(Path("data/sail_synth"), "--data"),
    detector: str = typer.Option("color", "--detector", "-d"),
    weights: Optional[str] = _WTS,
    limit: Optional[int] = typer.Option(None, "--limit", "-n"),
    split: str = typer.Option("val", "--split"),
) -> None:
    """Score a detector end to end (detection -> camber/draft/twist) on rendered truth."""
    import json

    from .detect import ColorStripeDetector, YoloStripeDetector
    from .detect import COLOR_RANGES
    from .run import evaluate_dataset, summarize

    det = YoloStripeDetector(weights) if detector == "yolo" else ColorStripeDetector(list(COLOR_RANGES))
    rows, kp = evaluate_dataset(data, det, split=split, limit=limit)
    s = summarize(rows, kp)
    console.print_json(json.dumps(s))


@sail_app.command()
def measure(
    source: Path = typer.Argument(..., help="Image or video"),
    config: Optional[Path] = _CFG,
    detector: Optional[str] = _DET,
    weights: Optional[str] = _WTS,
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Annotated image/video output"),
    csv: Optional[Path] = typer.Option(None, "--csv", help="Per-frame metrics as CSV"),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", "-n"),
) -> None:
    """Single camera: stripes assumed level at their luff heights (VSPARS-style)."""
    import cv2

    from .config import SailConfig
    from .measure import draw_results
    from .run import mono_frame

    cfg = SailConfig.load(config)
    det, kind = _detector(cfg, detector, weights)
    writer, rows, cam, results = None, [], None, []
    for idx, img in _frames(source, max_frames):
        if cam is None:
            cam, calibrated = cfg.camera_model(img.shape[1], img.shape[0])
            if not calibrated:
                console.print(f"[yellow]no intrinsics file — assuming a {cfg.hfov_deg:.0f}° pinhole; "
                              "metrics will be rough[/yellow]")
        results, dets, bend, boom = mono_frame(img, cfg, cam, det)
        rows += [{"frame": idx, **r.metrics.to_dict(), "twist_vs_boom_deg": r.extra.get("twist_vs_boom_deg")}
                 for r in results]
        rows += _bend_rows(idx, bend) + _boom_rows(idx, boom)
        if out:
            vis = draw_results(img, results, dets, f"mono / {kind} / frame {idx}")
            if source.suffix.lower() in VIDEO_EXT:
                if writer is None:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), vis)
    if writer is not None:
        writer.release()
    console.print(_table(results, f"{source.name} (last frame) — {len(results)}/{len(cfg.stripes)} stripes"))
    if cam is not None and cfg.mast_markers.enabled:
        console.print(_bend_table(bend, cfg.luff_m, "mast bend (last frame)"))
    if cam is not None and (line := _boom_line(boom, cfg.boom.enabled)):
        console.print(line)
    if csv:
        _write_csv(csv, rows)
        console.print(f"csv -> {csv}")


@sail_app.command()
def stereo(
    source_a: Path = typer.Argument(..., help="Image or video from the first stereo camera"),
    source_b: Path = typer.Argument(..., help="Same instant(s) from the second camera"),
    config: Optional[Path] = _CFG,
    detector: Optional[str] = _DET,
    weights: Optional[str] = _WTS,
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Annotated image output (last frame)"),
    csv: Optional[Path] = typer.Option(None, "--csv"),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", "-n"),
) -> None:
    """Two calibrated cameras: stripe planes are solved, not assumed level."""
    import cv2

    from .config import SailConfig
    from .measure import draw_results
    from .run import stereo_frame

    cfg = SailConfig.load(config)
    if not Path(cfg.stereo.rig).exists():
        console.print(f"[red]no stereo calibration at {cfg.stereo.rig}[/red] — run `occnet calib stereo` first")
        raise typer.Exit(1)
    det, kind = _detector(cfg, detector, weights)
    views, rows, results, last, bend, boom = None, [], [], None, None, None
    for (idx, ia), (_, ib) in zip(_frames(source_a, max_frames), _frames(source_b, max_frames)):
        if views is None:
            views = cfg.stereo_cameras([(ia.shape[1], ia.shape[0]), (ib.shape[1], ib.shape[0])])
        results, dets_a, _, bend, boom = stereo_frame(ia, ib, cfg, views, det)
        rows += [{"frame": idx, **r.metrics.to_dict(), "plane_tilt_deg": r.extra.get("plane_tilt_deg"),
                  "mast_fwd_m": r.extra.get("mast_fwd_m"), "mast_stbd_m": r.extra.get("mast_stbd_m"),
                  "luff_source": r.extra.get("luff_source"), "rms_px": r.extra.get("rms_px"),
                  "twist_vs_boom_deg": r.extra.get("twist_vs_boom_deg")}
                 for r in results]
        rows += _bend_rows(idx, bend) + _boom_rows(idx, boom)
        last = (ia, ib, dets_a)
    if out and last is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), draw_results(last[0], results, last[2], f"stereo / {kind}"))
    console.print(_table(results, f"stereo (last frame) — {len(results)}/{len(cfg.stripes)} stripes"))
    if cfg.mast_markers.enabled:
        console.print(_bend_table(bend, cfg.luff_m, "mast bend from markers (last frame)"))
    if results and (cfg.fit_mast_bend or (bend and bend.curve is not None)):
        src = results[0].extra.get("luff_source")
        tb = Table(title=f"luff at each stripe, offset from the straight mast line ({src})")
        for col in ("stripe", "height m", "forward cm", "starboard cm"):
            tb.add_column(col, justify="right")
        for r in sorted(results, key=lambda r: r.metrics.height_m):
            tb.add_row(r.metrics.name, f"{r.metrics.height_m:.2f}", f"{100 * r.extra['mast_fwd_m']:+.1f}",
                       f"{100 * r.extra['mast_stbd_m']:+.1f}")
        console.print(tb)
    if views is not None and (line := _boom_line(boom, cfg.boom.enabled)):
        console.print(line)
    if csv:
        _write_csv(csv, rows)
        console.print(f"csv -> {csv}")
