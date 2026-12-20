"""Offline chart overlay commands. The optional logger never controls the vessel."""

import csv
import json
import socket
import time
from contextlib import suppress
from pathlib import Path
from xml.etree.ElementTree import ParseError

import typer

from .gateway import inspect_log, messages, navigation_row

app = typer.Typer(
    no_args_is_help=True, help="Sea-trial video alignment and route diagnostics."
)


@app.command("replay")
def replay_cmd(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    log: Path = typer.Option(
        ..., exists=True, help="Timestamped SeaTalk JSONL or combined CSV"
    ),
    route: Path = typer.Option(
        ..., exists=True, help="One GPX route or ordered lat,lon CSV"
    ),
    config: Path = typer.Option(
        ..., exists=True, help="Camera mounting and sensor limits YAML"
    ),
    out: Path = typer.Option(
        ..., "--out", "-o", help="New directory for overlay and diagnostics"
    ),
    start: str | None = typer.Option(
        None, help="Time of first video frame in log clock (ISO with zone or seconds)"
    ),
    offset_s: float = typer.Option(
        0, help="Add seconds to exposure timestamps before looking up sensors"
    ),
    frame_times: Path | None = typer.Option(
        None, exists=True, help="Explicit frame,timestamp CSV instead of PTS"
    ),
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
    marks: Path | None = typer.Option(
        None, exists=True, help="Measured fixed landmarks CSV"
    ),
    sightings: Path | None = typer.Option(
        None, exists=True, help="Waterline clicks CSV for unverified GeoJSON"
    ),
):
    """Render a recorded voyage and evaluate plan distance and landmark alignment."""
    import cv2
    import yaml
    from .replay import replay

    try:
        result = replay(
            video,
            log,
            route,
            config,
            out,
            start=start,
            offset_s=offset_s,
            frame_times=frame_times,
            landmarks=landmarks,
            landmark_profile=landmark_profile,
            camera=camera,
            marks=marks,
            sightings=sightings,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ParseError,
        yaml.YAMLError,
        cv2.error,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("inputs", "settings", "camera")
            },
            indent=2,
        )
    )
    typer.echo(str(out / "summary.json"))
    if result["distance_to_plan_m"] is None:
        typer.echo(
            "No aligned frames. Check time origin, sensor quality and plan coverage.",
            err=True,
        )
        raise typer.Exit(1)


def save_messages(stream, output, raw_socket=None):
    # Use one wall-clock anchor, then monotonic elapsed time to survive clock adjustments.
    anchor = time.time() - time.monotonic()
    for row in messages(stream, raw_socket):
        now = anchor + time.monotonic()
        nav = navigation_row(row) if raw_socket is not None else None
        if nav is not None or row.get("type") in (
            "position",
            "gnss",
            "heading",
            "attitude",
            "heave",
            "mast",
            "current",
            "rot",
            "cogsog",
            "wind",
            "stw",
            "rudder",
            "rudder_load",
            "trim",
            "wave",
            "engine",
            "variation",
        ):
            if nav is not None:
                row = nav
            row["timestamp"] = now
            output.write(json.dumps(row) + "\n")
            output.flush()


@app.command()
def record(
    host: str,
    out: Path = typer.Option(..., "--out", "-o"),
    port: int = 11050,
    axiom: bool = typer.Option(
        False, "--axiom", help="Request RAW ON and record navigation PGNs"
    ),
):
    """Save timestamped navigation messages from a read-only TCP connection until Ctrl+C."""
    try:
        with socket.create_connection((host, port), timeout=10) as sock:
            sock.settimeout(12 if axiom else None)
            with sock.makefile("rb") as stream, out.open("x") as output:
                typer.echo(f"Recording to {out}. Ctrl+C to finish.")
                save_messages(stream, output, sock if axiom else None)
            typer.echo("Gateway disconnected.", err=True)
            raise typer.Exit(1)
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    except OSError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("axiom-log")
def axiom_log(log: Path = typer.Argument(..., exists=True, dir_okay=False)):
    """Inspect one timestamped gateway JSONL for navigation sources and gaps."""
    try:
        with log.open(encoding="utf-8-sig") as stream:
            typer.echo(json.dumps(inspect_log(stream), ensure_ascii=False, indent=2))
    except (TypeError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def pick(
    video: Path,
    frame: int = typer.Option(..., min=0),
    name: str = typer.Option(...),
    out: Path = typer.Option(..., "--out", "-o"),
    lat: float | None = None,
    lon: float | None = None,
    height_m: float = 0,
):
    """Click a known landmark (supply lat and lon) or water contact. Enter saves, Esc cancels."""
    import cv2
    from .navigation import coordinates

    if (lat is None) != (lon is None):
        raise typer.BadParameter("Supply both lat and lon or neither")
    if lat is not None:
        try:
            coordinates(dict(lat=lat, lon=lon))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    cap = cv2.VideoCapture(str(video))
    try:
        if frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise typer.BadParameter("Cannot seek this recording")
        ok, img = cap.read()
        if not ok:
            raise typer.BadParameter("Cannot read frame")
    finally:
        cap.release()
    h, w = img.shape[:2]
    scale = min(1, 1500 / w, 850 / h)
    shown = cv2.resize(
        img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    point = []
    title = f"Frame {frame}   |   click, Enter to save, Esc to cancel"

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            point[:] = [x, y]

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            preview = shown.copy()
            if point:
                cv2.drawMarker(
                    preview, tuple(point), (0, 240, 255), cv2.MARKER_CROSS, 25, 1
                )
            cv2.imshow(title, preview)
            key = cv2.waitKey(30) & 255
            if key == 27:
                return
            if key in (10, 13) and point:
                break
            try:
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return
            except cv2.error:
                # Cocoa removes a closed window before the next visibility poll.
                return
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(title)
    header = ["frame", "id", "u", "v"]
    values = [
        frame,
        name,
        (point[0] + 0.5) * w / shown.shape[1] - 0.5,
        (point[1] + 0.5) * h / shown.shape[0] - 0.5,
    ]
    if lat is not None:
        header += ["lat", "lon", "height_m"]
        values += [lat, lon, height_m]
    with out.open("a+", newline="") as stream:
        stream.seek(0)
        first = next(csv.reader(stream), None)
        if first is not None and first != header:
            raise typer.BadParameter("Use separate CSV files for marks and sightings")
        stream.seek(0, 2)
        writer = csv.writer(stream)
        if first is None:
            writer.writerow(header)
        writer.writerow(values)
    typer.echo(f"Saved {name} to {out}")


@app.command()
def references(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    chart: Path = typer.Option(
        ..., exists=True, help="Verified WGS84 landmarks without photos"
    ),
    clicks: Path = typer.Option(
        ..., exists=True, help="Pixel-only CSV from route pick"
    ),
    out: Path = typer.Option(
        ..., "--out", "-o", help="New local chart and reference directory"
    ),
    radius: int = typer.Option(
        25, min=6, max=255, help="Half-width of the reference crop in pixels"
    ),
):
    """Attach one or more camera views to each chart point."""
    import cv2
    from ..landmarks.catalog import references as build

    try:
        typer.echo(str(build(video, chart, clicks, out, radius)))
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
