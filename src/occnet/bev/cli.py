from pathlib import Path

import typer


def dashboard(
    config: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Vessel profile YAML"
    ),
    out: Path = typer.Option(
        Path("out/bev"), "-o", "--out", help="Profile and capture directory"
    ),
    port: int = typer.Option(8787, min=1, max=65535),
    host: str | None = typer.Option(
        None, help="Local SeaTalk gateway IPv4 or seatalk.local, initially sensors only"
    ),
    gateway_port: int = typer.Option(11050, min=1, max=65535),
    axiom: bool = typer.Option(
        False, "--axiom", help="Observe navigation PGNs via RAW ON"
    ),
    axiom_src: int | None = typer.Option(
        None, min=0, max=253, help="Follow this verified NMEA source for display"
    ),
    resonance: bool = typer.Option(
        False, "--resonance", help="Use local Resonance current waypoint for display"
    ),
    osean_lan: str | None = typer.Option(
        None,
        help="Private IPv4 to pair an Osean Underway phone over TLS (requires --osean-link)",
    ),
    osean_device: str | None = typer.Option(
        None, help="Osean display device ID (not the device key)"
    ),
    osean_link: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Boat display osean.json for device and boat IDs",
    ),
    osean_plan: str | None = typer.Option(
        None, help="Saved Osean plan ID, or select in the live dashboard"
    ),
    osean_token_file: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Rotating Osean Firebase ID token file, default OSEAN_ID_TOKEN",
    ),
    trim_host: str | None = typer.Option(
        None, help="Optional separate local IPv4 TCP trim sensor stream"
    ),
    trim_port: int = typer.Option(11051, min=1, max=65535),
    video: list[str] | None = typer.Option(
        None, help="Repeat --video bow=path.mp4 for each camera"
    ),
    log: Path | None = typer.Option(None, exists=True, dir_okay=False),
    start: str | None = typer.Option(
        None, help="First exposure timestamp in sensor log time"
    ),
    route: Path | None = typer.Option(None, exists=True, dir_okay=False),
    enc: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="S-57 .000 or normalized routing GeoJSON",
    ),
    rail_model: Path | None = typer.Option(
        None,
        exists=True,
        file_okay=False,
        help="Local UPerNet ADE20K folder for camera rail filtering",
    ),
    debris_model: Path | None = typer.Option(
        None,
        exists=True,
        file_okay=False,
        help="Local google/siglip-base-patch16-224 folder for surface material hypotheses",
    ),
    canoe: Path | None = typer.Option(
        None,
        exists=True,
        file_okay=False,
        help="Original CANOE sample folder for clocked online inference",
    ),
    canoe_alt: Path | None = typer.Option(
        None,
        exists=True,
        file_okay=False,
        help="Second CANOE recording available for comparison",
    ),
    visual_trial: Path | None = typer.Option(
        None, exists=True, file_okay=False, help="Offline visual route trial directory"
    ),
    landmarks: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Verified fixed landmarks GeoJSON for live learning or read-only replay",
    ),
    voyage_id: str | None = typer.Option(
        None, help="Unique live voyage ID. Reuse across reconnects."
    ),
):
    """Open a local BEV monitor. Wait for input unless a sensor or recording is specified."""
    from contextlib import ExitStack
    from http.server import ThreadingHTTPServer
    import cv2
    import yaml
    from ..route.osean import Config as OseanConfig
    from .profile import Profile
    from .server import Dashboard, handler, gateway

    try:
        cv2.setNumThreads(1)
        path = config or out / "vessel.yaml"
        if not config and not path.exists():
            path = Path("configs/vessel.yaml")
        profile = Profile.load(path)

        if osean_lan is not None and (
            not osean_link or osean_plan is not None or osean_token_file
        ):
            raise ValueError(
                "--osean-lan requires --osean-link without a cloud plan or token"
            )
        if osean_device is not None and osean_link:
            raise ValueError("Choose --osean-device or --osean-link")
        osean = None
        if osean_link:
            osean = OseanConfig.from_link(osean_link, osean_plan, osean_token_file)
        elif osean_device is not None:
            osean = OseanConfig(osean_device, osean_plan, osean_token_file)
        elif osean_plan is not None or osean_token_file:
            raise ValueError("Specify --osean-device or --osean-link")
        if sum((bool(route), resonance, axiom_src is not None, osean is not None)) > 1:
            raise ValueError(
                "Select only one of --route, --resonance, --axiom-src or Osean"
            )
        if video and (axiom or axiom_src is not None or resonance or osean):
            raise ValueError("External navigation inputs require live mode")
        videos = {}
        for spec in video or []:
            name, _, filename = spec.partition("=")
            if (
                name in videos
                or name not in profile.cameras
                or not Path(filename).is_file()
            ):
                raise ValueError(f"Expected unique camera=video, got {spec}")
            videos[name] = Path(filename)
        if bool(videos) != bool(log) or (host and videos) or (start and not videos):
            raise ValueError("Use --host or --video and --log together")
        out.mkdir(parents=True, exist_ok=True)
        if landmarks:
            from ..landmarks.catalog import catalog

            catalog(landmarks)
        if voyage_id is not None and (not voyage_id.strip() or videos):
            raise ValueError("Use a non-empty --voyage-id with live input only")
        app = Dashboard(profile, out, videos, log, start, route, landmarks, voyage_id)
        if enc:
            from .chart import Chart
            from .enc import load

            app.chart = Chart(load(enc))
        app.rail_model = rail_model
        if debris_model:
            if not rail_model:
                raise ValueError("--debris-model requires --rail-model")
            from .material import MaterialModel

            app.material_model = MaterialModel(debris_model)
        app.axiom = axiom or axiom_src is not None
        app.axiom_src = axiom_src
        app.resonance = resonance
        app.osean_config = osean
        if canoe:
            if not rail_model:
                raise ValueError("--canoe requires --rail-model")
            from .realtime import Replay

            app.canoe = Replay(canoe, rail_model, out, app.material_model)
        if canoe_alt:
            if not app.canoe:
                raise ValueError("--canoe-alt requires --canoe")
            app.canoe_alt = Replay(canoe_alt, rail_model, out, app.material_model)
            app.canoe_alt.lock = app.canoe.lock
        if visual_trial:
            app.load_trial(visual_trial)
        if trim_host:
            app.trim_endpoint = gateway(trim_host, trim_port)
        with ExitStack() as stack:
            http = stack.enter_context(
                ThreadingHTTPServer(("127.0.0.1", port), handler(app))
            )
            if osean_lan is not None:
                from ..route.osean_lan import PORT, Underway, serve

                address, _ = gateway(osean_lan, PORT)
                app.underway = Underway(osean.boat)
                qr, _ = stack.enter_context(serve(app.underway, address, out))
                typer.echo(f"오씨안 항해 중 연결 QR (공유 금지)  {qr.resolve()}")
            try:
                app.control(
                    dict(
                        mode="sensor" if host else "replay" if videos else "stop",
                        host=host,
                        port=gateway_port,
                    )
                )
                typer.echo(
                    f"OCC-Net  http://127.0.0.1:{port}  [{app.mode}]  Ctrl+C to stop"
                )
                http.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                app.radar.close()
                app.close()
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from exc
