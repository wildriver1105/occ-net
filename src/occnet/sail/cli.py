"""``occnet sail ...`` commands."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

sail_app = typer.Typer(no_args_is_help=True,
                       help="Sail flying shape (camber, draft, twist) from draft stripes.")
console = Console()

_CFG = typer.Option(None, "--config", "-c", help="Path to sail.yaml (default configs/sail.yaml)")
_DET = typer.Option(None, "--detector", "-d", help="color | yolo (default: from the config)")
_WTS = typer.Option(None, "--weights", "-w", help="YOLO weights (default: from the config)")
_VIEW = typer.Option("main", "--view", help="Which sail's camera this is: main | jib")
_SECTIONS = typer.Option(None, "--sections",
                         help="Save the last frame's sections as JSON, for `occnet sail flow`")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def _detector(cfg, kind, weights):
    from .detect import make_detector

    kind = kind or cfg.detector
    return make_detector(kind, cfg.all_stripes, weights or cfg.yolo_weights,
                         background_max_saturation=cfg.stripe_background_max_saturation), kind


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


def _jib_foot_line(results, cfg, view: str, foot_angle_deg) -> None:
    if view != "jib":
        return
    fa = foot_angle_deg(results, cfg.jib.tack[2])
    if fa is not None:
        side = "starboard" if fa >= 0 else "port"
        console.print(f"jib sheeting angle at the foot ≈ {abs(fa):.1f}° to {side} "
                      "(extrapolated from the stripes; the jib has no boom to measure)")


def _save_sections(path: Optional[Path], cfg, results, view: str, boom) -> None:
    if path is None:
        return
    from .flow import save_sections, sail_record, sections_record

    if not results:
        console.print("[yellow]no sections in the last frame: nothing saved[/yellow]")
        return
    save_sections(path, sections_record(cfg, {view: sail_record(cfg, results, view, boom)}))
    console.print(f"sections -> {path} (run `occnet sail flow` on it, with the other sail's file)")


def _wind_line(out: dict) -> str:
    w = out["input_wind"]
    return (f"AWA {w['awa_deg']:.0f}°, AWS {w['aws']:.1f} m/s at {w['reference_height_m']:.1f} m above the deck, "
            f"heel {w['heel_deg']:.0f}°, boat {w['boat_speed_kt']:.1f} kt; sails to {out['leeward']}")


def _flow_report(out: dict) -> None:
    """Forces of each sail with and without the other, and where its flow changed."""
    from .flow import SAIL_KEYS, interaction

    runs = {r["name"]: r for r in out["runs"]}
    ft = Table(title=f"trimmer flow solver — {_wind_line(out)}")
    for col in ("run", "sail", "area m²", "drive N", "side N", "lift N", "drag N", "lift/drag"):
        ft.add_column(col, justify="right")
    for r in out["runs"]:
        for s in r["sails"]:
            tot = s["total"]
            name = next((n for n, k in SAIL_KEYS.items() if k == s["key"]), s["key"])
            ft.add_row(r["name"], name, f"{s['area']:.1f}", f"{tot['drive']:.0f}", f"{abs(tot['heel']):.0f}",
                       f"{tot['lift']:.0f}", f"{tot['drag']:.0f}", f"{tot['lift'] / max(tot['drag'], 1e-9):.1f}")
        if len(r["sails"]) > 1:
            tot = r["total"]
            ft.add_row(r["name"], "total", "", f"{tot['drive']:.0f}", f"{abs(tot['heel']):.0f}",
                       f"{tot['lift']:.0f}", f"{tot['drag']:.0f}", f"{tot['lift'] / max(tot['drag'], 1e-9):.1f}")
        if not r["settled"]:
            ft.add_row(r["name"], "[yellow]not settled[/yellow]", "", "", "", "", "", "")
    ft.caption = "drive: forward, side: heeling force; body axes, the boat upright in the plane normal to the mast"
    console.print(ft)
    ia = interaction(out)
    if not ia:
        return
    if "main" in runs and "jib" in runs and "both" in runs:
        alone = runs["main"]["total"]["drive"] + runs["jib"]["total"]["drive"]
        both = runs["both"]["total"]["drive"]
        change = f" ({100 * (both / alone - 1):+.0f}% from flying them together)" if abs(alone) > 1e-9 else ""
        console.print(f"together the sails drive {both:.0f} N; each alone {alone:.0f} N in sum{change}")
    for name, d in ia.items():
        st = Table(title=f"{name}: flow at each height, with the other sail (alone)")
        for col in ("height m", "AoA to onset °", "lift coeff.", "lift change", "separated", "note"):
            st.add_column(col, justify="right")
        for row in d["sections"]:
            sep, sep0 = row["separated"] or 0.0, row["separated_alone"] or 0.0
            a0, c0 = row["aoa_alone_deg"], row["cl_alone"]
            dcl = f"{100 * (row['cl'] / c0 - 1):+.0f}%" if c0 and row["active"] else ""
            note = ""
            if sep > 0.5 and sep0 <= 0.5:
                note = "stalls only with the other sail"
            elif sep0 > 0.5 and sep <= 0.5:
                note = "stalls only alone"
            if not row["active"]:
                note = "carries no load here"
            st.add_row(f"{row['height_m']:.1f}",
                       f"{row['aoa_deg']:.1f}" + ("" if a0 is None else f" ({a0:.1f})"),
                       f"{row['cl']:.2f}" + ("" if c0 is None else f" ({c0:.2f})"), dcl,
                       f"{100 * sep:.0f}% ({100 * sep0:.0f}%)", note)
        tg, al = d["together"], d["alone"]
        if al:
            st.caption = (f"lift {tg['lift']:.0f} N vs {al['lift']:.0f} N alone "
                          f"({100 * (tg['lift'] / max(al['lift'], 1e-9) - 1):+.0f}%), drive {tg['drive']:.0f} vs "
                          f"{al['drive']:.0f} N. AoA is to the slice's onset flow (wind at that height less "
                          "the lifting-line downwash of both sails); the other sail's local up- or downwash "
                          "is solved in the slice and shows in the lift coefficient")
        console.print(st)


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
    jib_sag: Optional[float] = typer.Option(None, "--jib-sag",
                                            help="Add a jib with this much forestay sag (m), on its own cameras"),
    flow: bool = typer.Option(False, "--flow", help="Run the measured (stereo) sails through trimmer's "
                                                    "flow solver, together and alone (needs node and trimmer)"),
    trimmer: Optional[Path] = typer.Option(None, "--trimmer", help="trimmer checkout (default $TRIMMER_DIR)"),
) -> None:
    """Measure a synthetic sail with known shape, every available way, against the truth.

    Needs no camera and no calibration. ``--rise`` makes the stripes fly out of
    level, which is the case the single-camera method cannot see.
    """
    import numpy as np

    from .run import demo_scene, mast_truth, run_demo

    comps, extras = run_demo(out, rise_m=rise, weights=weights, bend_m=bend, markers=markers, jib_sag_m=jib_sag)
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
    if "jib" in extras:
        jib, feet = extras["jib"], extras["jib_foot"]
        jt = Table(title=f"jib: forestay sag {100 * jib.forestay_sag_m:.0f} cm, sheeting angle at the foot "
                         f"(extrapolated from the stripes) — true {feet['truth']:.1f}°")
        for col in ("method", "foot angle °", "j25 luff off forestay cm", "j50", "j75"):
            jt.add_column(col, justify="right")
        for dname, sag in extras["jib_sag"].items():
            for m in ("mono", "stereo"):
                fa = feet.get(f"{m}/{dname}")
                cells = ["" for _ in range(3)]
                if m == "stereo":
                    cells = [f"{100 * np.hypot(*sag[n]):.1f}" if n in sag else "" for n in ("j25", "j50", "j75")]
                jt.add_row(f"{m}/{dname}", "" if fa is None else f"{fa:.1f}", *cells)
        true_sag = [100 * np.hypot(*jib.luff_offset(f)) for f in (0.25, 0.5, 0.75)]
        jt.add_row("truth", f"{feet['truth']:.1f}", *(f"{v:.1f}" for v in true_sag))
        console.print(jt)
    bt.add_row("truth", f"{tr['angle_deg']:.2f}", f"{tr['lift_deg']:.2f}")
    console.print(bt)
    from .flow import Wind, run_flow, save_sections

    for dname, rec in extras["sections"].items():
        save_sections(out / f"sections_{dname}.json", rec)
    console.print(f"annotated images, sections_*.json -> {out}/")
    if flow:
        rec = extras["sections"]["color"]
        console.print("flow solver on the stereo/color sections (AWA -30°, AWS 7 m/s, heel 15°, 5.5 kt) ...")
        _flow_report(run_flow(rec, Wind(-30.0, 7.0, 15.0, 5.5), trimmer))


@sail_app.command()
def flow(
    sections: list[Path] = typer.Argument(..., help="Section files from measure/stereo --sections "
                                                     "(one per sail, or one with both)"),
    awa: float = typer.Option(..., "--awa", help="Apparent wind from starboard positive, port negative (or 0..360)"),
    aws: float = typer.Option(..., "--aws", help="Apparent wind speed, m/s"),
    heel: Optional[float] = typer.Option(None, "--heel", help="Heel, degrees"),
    boat_speed: Optional[float] = typer.Option(None, "--boat-speed", help="Speed through water, knots"),
    leeway: float = typer.Option(0.0, "--leeway", help="Course through water minus heading, positive to starboard (°)"),
    wind_height: Optional[float] = typer.Option(
        None, "--wind-height", help="Height of the wind instrument above the deck, m (masthead: the mast "
                                    "height). Default: the sails' centre of area"),
    trimmer: Optional[Path] = typer.Option(None, "--trimmer", help="trimmer checkout (default $TRIMMER_DIR, "
                                                                 "then ../../sail_training/trimmer)"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write the solver output here"),
    wind_frame: str = typer.Option("horizontal", "--wind-frame",
                                   help="horizontal | mast (raw masthead readings, in the plane normal to the mast)"),
    calibration: Optional[Path] = typer.Option(None, "--calibration",
                                               help="Instrument calibration from `occnet sail calibrate`: "
                                                    "corrects AWA, AWS, heel and boat speed first"),
    learn_heel: bool = typer.Option(False, "--learn-heel",
                                    help="--heel is the steady heel the boat sails at: compare the model's heeling "
                                         "moment with the righting moment there, and (with --calibration) learn it"),
    config: Optional[Path] = _CFG,
) -> None:
    """Forces and flow on the measured sails, with trimmer's flow solver.

    With a main and a jib, each sail is also solved alone: the difference is
    what flying them together does (the slot), at each height.
    """
    import json
    from .calibrate import Calibration, wrap180
    from .config import SailConfig
    from .flow import Wind, load_sections, run_flow, side_force_height

    KN = 0.514444
    if wind_frame not in ("horizontal", "mast"):
        raise typer.BadParameter("wind frame must be horizontal or mast")
    awa = wrap180(awa)
    if boat_speed is None:
        console.print("[yellow]STW missing: assuming stationary for shear only. No wind triangle or heel learning.[/yellow]")
    cal = Calibration.load(calibration) if calibration else None
    if cal is not None:
        c = cal.correct({"awa": awa, "aws": aws / KN, "stw": boat_speed, "heel": heel, "leeway": leeway},
                        wind_frame=wind_frame)
        if (any(c[k] is None for k in ("awa", "aws", "leeway")) or (heel is not None and c["heel"] is None)
                or (boat_speed is not None and c["stw"] is None)):
            raise typer.BadParameter("invalid wind, heel, leeway or speed")
        console.print(f"calibrated: AWA {awa:.1f} -> {c['awa']:.1f}°, AWS {aws:.2f} -> {c['aws'] * KN:.2f} m/s")
        awa, aws, heel, boat_speed = c["awa"], c["aws"] * KN, c["heel"], c["stw"]
    rec = load_sections(sections)
    try:
        out = run_flow(rec, Wind(awa, aws, heel or 0.0, boat_speed or 0.0, wind_height, wind_frame, leeway), trimmer)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    _flow_report(out)
    wrong_side = 0 < abs(awa) < 180 and (awa > 0) == (out["leeward"] == "starboard")
    if wrong_side:
        console.print("[yellow]Wind and sails on the same side: check the AWA sign and camera frame.[/yellow]")
    if learn_heel:
        boat = SailConfig.load(config).boat
        run = out["runs"][0]
        side, ce = -run["total"]["heel"], side_force_height(run)
        k = None
        if (run["settled"] and not wrong_side and ce is not None and boat_speed is not None
                and heel is not None and aws > 0):
            k = (cal or Calibration()).learn_aero(heel, side, ce, boat)
        if k is None:
            console.print("[yellow]Heel sample skipped: check convergence, tack, inputs and stability range.[/yellow]")
        else:
            console.print(f"heel balance: side force {side:.0f} N, side-force height {ce:.2f} m, moment scale {k:.2f}")
        if k is not None and cal is not None and calibration is not None:
            cal.save(calibration)
            console.print(f"aero scale now {cal.k_aero:.2f} ± {cal.k_aero * cal.aero_scale.std:.2f} "
                          f"from {cal.aero_scale.n} samples -> {calibration}")
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(out, indent=1))
        console.print(f"solver output -> {json_out}")


@sail_app.command()
def calibrate(
    log: Path = typer.Argument(..., help="Instrument log CSV: t, awa, aws, stw, hdg, sog, cog, heel, optional leeway "
                                         "(seconds, degrees true, knots; blanks allowed)"),
    calibration: Path = typer.Option(Path("data/calib/instruments.json"), "--calibration",
                                     help="Calibration to continue from and save to"),
    corrected: Optional[Path] = typer.Option(None, "--corrected", help="Write the log with corrections applied"),
    at_rest: bool = typer.Option(False, "--at-rest", help="The log is at the dock in no wind: zero the heel"),
    wind_frame: str = typer.Option("horizontal", "--wind-frame", help="Apparent wind plane: horizontal or mast"),
) -> None:
    """Learn instrument corrections from a sailing log, adding to what is already known.

    Log wheel factor and current from GPS; wind angle offset and upwash, and
    heel offset, from legs on opposite tacks. Run it after every sail: each
    log narrows the estimates (the ± column).
    """
    from .calibrate import LOG_FIELDS, Calibration, calibrate_log, read_log, write_log

    if wind_frame not in ("horizontal", "mast"):
        raise typer.BadParameter("wind frame must be horizontal or mast")
    samples = read_log(log)
    cal = Calibration.load(calibration)
    before = cal.summary()
    rejected = cal.speed.rejected
    rows = [] if corrected else None
    if at_rest:
        cal.learn_heel_at_rest([s["heel"] for s in samples if s.get("heel") is not None])
        evidence = []
        if corrected:
            rows = [cal.correct(s, wind_frame=wind_frame) for s in samples]
    else:
        cal, evidence = calibrate_log(samples, cal, corrected=rows, wind_frame=wind_frame)
    cal.save(calibration)
    t = Table(title=f"{log.name}: {len(samples)} samples, {len(evidence)} tack pairs -> {calibration}")
    for col in ("correction", "value", "±", "evidence", "before"):
        t.add_column(col, justify="right")
    labels = {"awa_offset_deg": "wind angle offset °", "twa_error_upwind_deg": "wind angle wide upwind °",
              "twa_error_downwind_deg": "wind angle wide downwind °", "heel_offset_deg": "heel offset °",
              "stw_factor": "log wheel factor", "aero_scale": "flow model scale"}
    for k, label in labels.items():
        v, sd, n = cal.summary()[k]
        b = before[k]
        t.add_row(label, f"{v:.3f}", "" if n == 0 else f"{sd:.3f}", str(n), "" if b[2] == 0 else f"{b[0]:.3f}")
    cs, cd = cal.summary()["current_kn_toward_deg"]
    current = f"{cs:.2f} kn toward {cd:.0f}°" if cal.speed.n > before["stw_factor"][2] else "no new estimate"
    if cal.speed.n > before["stw_factor"][2] and not cal.speed.varied_course:
        current += " (provisional, wheel factor held pending a 30° course change)"
    t.caption = (f"current {current}, rejected speed fixes {cal.speed.rejected - rejected}. "
                 "Corrected: AWA -= offset; |TWA| -= wide; "
                 "heel -= offset; STW *= factor")
    console.print(t)
    if corrected and rows is not None:
        write_log(corrected, rows, (*LOG_FIELDS, "twa", "tws", "twd", "speed_fix_ok"))
        console.print(f"corrected log -> {corrected}")


@sail_app.command()
def simlog(
    out: Path = typer.Argument(..., help="CSV to write"),
    minutes: float = typer.Option(120, "--minutes"),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """A simulated instrument log with known errors, to try `calibrate` on."""
    from .calibrate import InstrumentErrors, simulate_log, write_log

    err = InstrumentErrors()
    write_log(out, simulate_log(minutes, err, seed))
    console.print(f"{out}: {minutes:.0f} min at 1 Hz with {err}")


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
    view: str = _VIEW,
    sections: Optional[Path] = _SECTIONS,
) -> None:
    """Single camera: stripes assumed level at their luff heights (VSPARS-style).

    ``--view jib`` measures the jib from its own camera (``jib.camera``).
    """
    import cv2

    from .config import SailConfig
    from .measure import draw_results
    from .run import foot_angle_deg, mono_frame

    cfg = SailConfig.load(config)
    stripes = cfg.view(view)["stripes"]
    det, kind = _detector(cfg, detector, weights)
    writer, rows, cam, results = None, [], None, []
    for idx, img in _frames(source, max_frames):
        if cam is None:
            cam, calibrated = cfg.camera_model(img.shape[1], img.shape[0], view)
            if not calibrated:
                console.print(f"[yellow]no intrinsics file — assuming a {cfg.hfov_deg:.0f}° pinhole; "
                              "metrics will be rough[/yellow]")
        results, dets, bend, boom = mono_frame(img, cfg, cam, det, view)
        rows += [{"frame": idx, "sail": view, **r.metrics.to_dict(),
                  "twist_vs_boom_deg": r.extra.get("twist_vs_boom_deg")}
                 for r in results]
        rows += _bend_rows(idx, bend) + _boom_rows(idx, boom)
        if out:
            vis = draw_results(img, results, dets, f"{view} mono / {kind} / frame {idx}")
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
    console.print(_table(results, f"{source.name}, {view} (last frame) — {len(results)}/{len(stripes)} stripes"))
    _jib_foot_line(results, cfg, view, foot_angle_deg)
    if view == "main" and cam is not None and cfg.mast_markers.enabled:
        console.print(_bend_table(bend, cfg.luff_m, "mast bend (last frame)"))
    if view == "main" and cam is not None and (line := _boom_line(boom, cfg.boom.enabled)):
        console.print(line)
    if csv:
        _write_csv(csv, rows)
        console.print(f"csv -> {csv}")
    _save_sections(sections, cfg, results, view, boom)


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _named_frames(path: Path, max_frames: Optional[int]):
    """(name, image) from a folder of photos (sorted by name), one image, or a video."""
    import cv2

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."))
        for p in files[:max_frames]:
            img = cv2.imread(str(p))
            if img is None:
                console.print(f"[yellow]skipped unreadable {p.name}[/yellow]")
                continue
            yield p.name, img
    else:
        for idx, img in _frames(path, max_frames):
            yield (path.name if path.suffix.lower() not in VIDEO_EXT else f"{path.stem}:{idx}"), img


@sail_app.command()
def image(
    source: Path = typer.Argument(..., help="A folder of photos, one image, or a video"),
    config: Optional[Path] = _CFG,
    colors: Optional[str] = typer.Option(None, "--colors",
                                         help="Stripe colour name(s), comma-separated (default: the main's stripes)"),
    stripes: Optional[int] = typer.Option(None, "--stripes", "-k", help="Stripes on the sail (default: the main's)"),
    luff: str = typer.Option("right", "--luff", help="Which side of the image the mast is on: left | right"),
    first: str = typer.Option("lower", "--first",
                              help="Number stripes from the lower (foot) or upper one in the image: lower | upper"),
    zero_deg: float = typer.Option(0.0, "--zero-deg", help="Twist zero: subtract this from twist, entry and exit"),
    scale: float = typer.Option(0.25, "--scale", help="Detect on the image scaled by this (big photos)"),
    background: Optional[float] = typer.Option(
        None, "--background-max-sat",
        help="Drop curves whose surroundings are more saturated than this, 0-255 (default: config, else 70)"),
    csv: Optional[Path] = typer.Option(None, "--csv", help="Per-frame, per-stripe metrics as CSV"),
    overlay: Optional[Path] = typer.Option(None, "--overlay", help="Folder for annotated images"),
    reference: Optional[Path] = typer.Option(None, "--reference",
                                             help="Sailemetry output CSV for the same photos: score against it"),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", "-n"),
    video: Optional[Path] = typer.Option(
        None, "--video", help="Write an MP4 with curvature, load and lift drawn on every frame"),
    fps: float = typer.Option(4.0, "--fps", help="Video frame rate"),
    alpha: float = typer.Option(0.0, "--alpha",
                                help="Angle of attack for the load, degrees above each section's ideal incidence"),
) -> None:
    """Sections read straight off the image, for a camera with no measured pose.

    For a camera fixed under the sail and looking up it, lens roughly parallel
    to the stripes (the VSPARS / Sailemetry set-up). Twist is against the
    image's horizontal: set ``--zero-deg`` from a spar. See ``imageplane.py``.
    """
    import cv2

    from .config import SailConfig
    from .detect import ColorStripeDetector
    from .imageplane import compare, draw, load_sailemetry, read_image

    cfg = SailConfig.load(config)
    names = [c.strip() for c in colors.split(",")] if colors else sorted({s.color for s in cfg.stripes})
    k = stripes or len(cfg.stripes)
    bg = background if background is not None else (cfg.stripe_background_max_saturation or 70.0)
    try:
        det = ColorStripeDetector(names, background_max_saturation=bg if bg < 255 else None)
        if luff not in ("left", "right") or first not in ("lower", "upper"):
            raise ValueError("--luff is left|right and --first is lower|upper")
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    results, rows = {}, []
    hud = sink = None
    if video:
        from .hud import Hud, VideoSink, stripe_loads

        hud, sink = Hud(k, alpha), VideoSink(video, fps)
        total = (sum(1 for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."))
                 if source.is_dir() else 0)
        if max_frames:
            total = min(total, max_frames) if total else max_frames
    for i, (name, img) in enumerate(_named_frames(source, max_frames), 1):
        t0 = time.perf_counter()
        secs = read_image(img, det, k, luff=luff, first=first, zero_deg=zero_deg, scale=scale)
        results[name] = secs
        if hud:
            loads = stripe_loads(secs, alpha)
            ms = (time.perf_counter() - t0) * 1000
            sink.write(hud.frame(img, loads, name, i, total or i, ms))
            rows += [{"image": name, **sl.section.row(), "alpha_ideal_deg": sl.load.alpha_ideal_deg,
                      "cl": sl.load.cl, "x_cp_pct": sl.load.x_cp * 100,
                      "kappa_c_max": float(sl.load.kappa_c.max())} for sl in loads]
        else:
            rows += [{"image": name, **s.row()} for s in secs]
        if overlay:
            overlay.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay / (Path(name.replace(":", "_")).stem + ".jpg")), draw(img, secs))
    if sink:
        sink.close()
    if not results:
        raise typer.BadParameter(f"no images in {source}")
    if video:
        console.print(f"video -> {video} ({len(results)} frames at {fps:g} fps)")
    full = sum(len(v) == k for v in results.values())
    console.print(f"{len(results)} frames; all {k} stripes found in {full}")
    t = Table(title=f"median over frames with all {k} stripes")
    for col in ("stripe", "depth %", "draft %", "draft (x) %", "twist °", "entry °", "exit °"):
        t.add_column(col, justify="right")
    for i in range(k):
        vals = [s[i] for s in results.values() if len(s) == k]
        if vals:
            def med(a):
                return f"{np.median([getattr(v, a) for v in vals]):.1f}"

            t.add_row(str(i + 1), med("depth_pct"), med("draft_pct"), med("draft_x_pct"), med("twist_deg"),
                      med("entry_deg"), med("exit_deg"))
    console.print(t)
    if csv:
        _write_csv(csv, rows)
        console.print(f"csv -> {csv}")
    if reference:
        ref = load_sailemetry(reference)
        cmp = compare(results, ref, k)
        if not cmp:
            console.print("[yellow]no frames in common with the reference[/yellow]")
            return
        t = Table(title=f"vs {reference.name}: offset = median(ours - reference); errors after removing it")
        for col in ("stripe", "metric", "frames", "offset", "median |e|", "p90 |e|", "r (5-frame)", "ref p5..p95"):
            t.add_column(col, justify="right")
        for r in cmp:
            t.add_row(str(r["stripe"]), r["metric"], str(r["frames"]), f"{r['offset']:+.2f}", f"{r['median_abs']:.2f}",
                      f"{r['p90_abs']:.2f}", f"{r['r_5']:+.2f}", f"{r['ref_p5']:.1f}..{r['ref_p95']:.1f}")
        console.print(t)
        missing = sorted(n for n in ref if n not in results)
        if missing and len(missing) < len(ref):
            console.print(f"[dim]{len(missing)} reference rows have no photo here[/dim]")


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
    view: str = _VIEW,
    sections: Optional[Path] = _SECTIONS,
) -> None:
    """Two calibrated cameras: stripe planes are solved, not assumed level.

    ``--view jib`` uses the jib's own pair (``jib.stereo``) and reports forestay sag.
    """
    import cv2

    from .config import SailConfig
    from .measure import draw_results
    from .run import foot_angle_deg, stereo_frame

    cfg = SailConfig.load(config)
    stripes = cfg.view(view)["stripes"]
    rig = cfg.stereo_setup(view).rig
    if not Path(rig).exists():
        console.print(f"[red]no stereo calibration at {rig}[/red] — run `occnet calib stereo` first")
        raise typer.Exit(1)
    det, kind = _detector(cfg, detector, weights)
    views, rows, results, last, bend, boom = None, [], [], None, None, None
    for (idx, ia), (_, ib) in zip(_frames(source_a, max_frames), _frames(source_b, max_frames)):
        if views is None:
            views = cfg.stereo_cameras([(ia.shape[1], ia.shape[0]), (ib.shape[1], ib.shape[0])], view)
        results, dets_a, _, bend, boom = stereo_frame(ia, ib, cfg, views, det, view)
        rows += [{"frame": idx, "sail": view, **r.metrics.to_dict(), "plane_tilt_deg": r.extra.get("plane_tilt_deg"),
                  "mast_fwd_m": r.extra.get("mast_fwd_m"), "mast_stbd_m": r.extra.get("mast_stbd_m"),
                  "luff_source": r.extra.get("luff_source"), "rms_px": r.extra.get("rms_px"),
                  "twist_vs_boom_deg": r.extra.get("twist_vs_boom_deg")}
                 for r in results]
        rows += _bend_rows(idx, bend) + _boom_rows(idx, boom)
        last = (ia, ib, dets_a)
    if out and last is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), draw_results(last[0], results, last[2], f"{view} stereo / {kind}"))
    console.print(_table(results, f"{view} stereo (last frame) — {len(results)}/{len(stripes)} stripes"))
    _jib_foot_line(results, cfg, view, foot_angle_deg)
    if view == "main" and cfg.mast_markers.enabled:
        console.print(_bend_table(bend, cfg.luff_m, "mast bend from markers (last frame)"))
    if results and (view == "jib" or cfg.fit_mast_bend or (bend and bend.curve is not None)):
        src = results[0].extra.get("luff_source")
        what = "forestay (sag)" if view == "jib" else "mast line"
        tb = Table(title=f"luff at each stripe, offset from the straight {what} ({src})")
        for col in ("stripe", "height m", "forward cm", "starboard cm"):
            tb.add_column(col, justify="right")
        for r in sorted(results, key=lambda r: r.metrics.height_m):
            tb.add_row(r.metrics.name, f"{r.metrics.height_m:.2f}", f"{100 * r.extra['mast_fwd_m']:+.1f}",
                       f"{100 * r.extra['mast_stbd_m']:+.1f}")
        console.print(tb)
    if view == "main" and views is not None and (line := _boom_line(boom, cfg.boom.enabled)):
        console.print(line)
    if csv:
        _write_csv(csv, rows)
        console.print(f"csv -> {csv}")
    _save_sections(sections, cfg, results, view, boom)
