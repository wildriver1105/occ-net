"""Camera-based aquaculture survey commands."""

import math
import hashlib
from contextlib import ExitStack, closing
from pathlib import Path

import typer

app = typer.Typer(
    no_args_is_help=True,
    help="Map unverified buoy arrays from a live camera or a recorded trip.",
)


@app.command("calibrate")
def calibrate_farms(
    runs: list[Path] = typer.Argument(
        ...,
        exists=True,
        help="Map result directories or CSVs of run,first,last in acquisition order",
    ),
    profile: Path = typer.Option(
        ..., "--profile", help="Local history for one farm and camera installation"
    ),
):
    """Compare passes and validate a correction on the newest pass."""
    import cv2
    from ..route.navigation import read_csv
    from .profile import update

    windows = []
    try:
        for path in runs:
            if path.is_dir():
                windows.append((path, 0, None))
            else:
                for row in read_csv(path):
                    windows.append(
                        (path.parent / row["run"], int(row["first"]), int(row["last"]))
                    )
        dest, status = update(profile, windows)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Calibration: {status}   {dest / 'report.json'}")


@app.command("map")
def map_farms(
    out: Path = typer.Option(..., "-o", "--out", help="New local result directory"),
    config: Path = typer.Option(
        ...,
        exists=True,
        dir_okay=False,
        help="Camera and sensor YAML used by route replay",
    ),
    weights: Path | None = typer.Option(None, exists=True, dir_okay=False),
    video: Path | None = typer.Option(None, exists=True, dir_okay=False),
    log: Path | None = typer.Option(None, exists=True, dir_okay=False),
    start: str | None = None,
    frame_times: Path | None = typer.Option(None, exists=True),
    host: str | None = typer.Option(None, help="Live read-only SeaTalk TCP gateway"),
    port: int = typer.Option(11050, min=1, max=65535),
    camera_index: int = typer.Option(0, min=0),
    landmarks: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Verified chart GeoJSON. Omit photos for automatic keypoint detection",
    ),
    landmark_profile: Path | None = typer.Option(
        None, help="Read and update the validated optical range scale"
    ),
    camera: str = "bow",
    profile: Path | None = typer.Option(
        None,
        help="Apply the active calibration and register this single pass after capture",
    ),
    offset_s: float = 0,
    lag_s: float = typer.Option(
        1.25, min=0.05, max=3, help="Live buffer for interpolation"
    ),
    rate: float = typer.Option(4, min=1, max=12, help="Maximum analysed frames/s"),
    threshold: float = typer.Option(0.35, min=0.05, max=0.99),
    baseline_m: float = typer.Option(5, min=1),
    range_m: float = typer.Option(120, min=10, max=500),
    ttl_s: float = typer.Option(120, min=5),
    link_m: float = typer.Option(14, min=1, max=100),
    save_video: bool = typer.Option(
        False, "--save-video", help="Save the sampled camera and map side by side"
    ),
    show: bool | None = typer.Option(
        None,
        "--show/--no-show",
        help="Camera and local chart window. Default on for live.",
    ),
):
    """Map detections with either --host or --video plus --log. Press Q to stop."""
    import cv2
    import torch
    import yaml
    from ..route.projection import Settings
    from .detect import Detector, DEFAULT_WEIGHTS
    from .fusion import Limits
    from .mapper import Mapper
    from .profile import apply_profile, update
    from .stream import connected, live_frames, recorded_frames

    if landmark_profile and not landmarks:
        raise typer.BadParameter("--landmark-profile requires --landmarks")
    if landmarks and profile:
        raise typer.BadParameter(
            "Use the calibrated camera YAML with --landmarks and omit --profile"
        )
    if host:
        if video or log or start is not None or frame_times:
            raise typer.BadParameter("Live and replay inputs cannot be mixed")
    elif not (video and log):
        raise typer.BadParameter("Choose --host or provide --video and --log")
    if not all(math.isfinite(v) for v in (rate, lag_s, offset_s)):
        raise typer.BadParameter("Check timing values")
    if show is None:
        show = bool(host)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    try:
        cfg = Settings.load(config, camera)
        offset_s += cfg.offset_s
        limits = Limits(
            baseline_m=baseline_m, range_m=range_m, ttl_s=ttl_s, link_m=link_m
        )
        detector = Detector(weights or DEFAULT_WEIGHTS, threshold)
        out.mkdir(parents=True, exist_ok=False)
        mapper = Mapper(cfg, detector, limits, out, "live" if host else "replay")
        with ExitStack() as stack:
            records = stack.enter_context((out / "observations.jsonl").open("xb"))
            stack.callback(mapper.finish)
            if host:
                receiver = stack.enter_context(
                    connected(host, port, cfg, out / "gateway.jsonl")
                )
                stream = live_frames(
                    receiver, camera_index, camera, rate, lag_s, offset_s
                )
            else:
                stream = recorded_frames(
                    video, log, cfg, start, offset_s, frame_times, rate
                )
            stack.enter_context(closing(stream))
            if show:
                stack.callback(cv2.destroyAllWindows)
            if save_video:
                writer = cv2.VideoWriter(
                    str(out / "monitor.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    rate,
                    (1248, 528),
                )
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise ValueError("Cannot create monitor.mp4")
            try:
                for image, index, t, timeline in stream:
                    if profile and mapper.cam is None:
                        mapper.cfg = apply_profile(
                            profile, camera, cfg, image.shape[1::-1]
                        )
                    if landmarks and mapper.cam is None:
                        from ..landmarks.tracker import Tracker

                        mapper.cam = cfg.camera(*image.shape[1::-1])
                        mapper.tracker = Tracker(
                            landmarks, landmark_profile, out, camera, cfg, mapper.cam
                        )
                        stack.callback(mapper.tracker.finish)
                    screen = mapper.process(image, index, t, timeline, camera, records)
                    if save_video:
                        writer.write(screen)
                    if show:
                        cv2.imshow("Farm observations | Q to stop", screen)
                        if cv2.waitKey(1) & 255 in (ord("q"), 27):
                            break
            except KeyboardInterrupt:
                pass
            if video:
                with video.open("rb") as source:
                    mapper.video_sha256 = hashlib.file_digest(
                        source, "sha256"
                    ).hexdigest()
        typer.echo(
            f"{mapper.aligned}/{mapper.count} frames aligned. Map: {out / 'farms.geojson'}"
        )
        if not mapper.aligned:
            raise typer.Exit(1)
        if profile:
            dest, status = update(profile, [(out, 0, None)])
            typer.echo(f"Calibration: {status}   {dest / 'report.json'}")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        cv2.error,
        yaml.YAMLError,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc
