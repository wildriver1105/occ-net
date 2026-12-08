"""End-to-end runs: one frame, the synthetic demo, and scoring on a dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..geometry import CameraModel
from .config import SailConfig
from .detect import assign_sails, assign_stripes
from .flow import sail_record, sections_record
from .boom import BoomResult, BoomTarget, measure_boom
from .mast import MastCurve, MastMarkers, MastPoint, detect_markers, locate_markers
from .measure import SectionResult, measure_mono, measure_stereo
from .model import MastLine, SailShape, StripeSpec


@dataclass
class MastBend:
    """Mast bend measured from mast markers in one frame."""

    points: list[MastPoint]
    curve: MastCurve | None
    n_expected: int

    def summary(self, z_top: float) -> dict | None:
        return self.curve.max_bend(z_top) if self.curve is not None else None


def measure_mast(images: list[np.ndarray], views: list[tuple[CameraModel, np.ndarray]],
                 spec: MastMarkers, luff: MastLine) -> MastBend | None:
    """Find the mast markers in every view and fit the bend curve."""
    if not spec.enabled:
        return None
    obs = [(cam, T, detect_markers(img, spec, cam, T, luff)) for img, (cam, T) in zip(images, views)]
    points = locate_markers(obs, spec, luff)
    return MastBend(points, MastCurve.fit(points, spec), len(spec.markers))


def add_boom_twist(results: list[SectionResult], boom: BoomResult | None) -> None:
    """Each stripe's twist relative to the boom (twist proper), next to its sheeting angle."""
    if boom is None:
        return
    for r in results:
        r.extra["twist_vs_boom_deg"] = r.metrics.twist_deg - boom.angle_deg


def assign_view(dets, cfg: SailConfig, cam: CameraModel, T: np.ndarray, view: str = "main"):
    """Detections that belong to this view's sail.

    Matched against every configured sail at once, so a main stripe seen through
    the slot from the jib camera (or a jib stripe from the main camera) is
    claimed by its own sail and not mistaken for one of this view's.
    """
    return assign_sails(dets, cfg.sail_lines(), cam, T)[cfg.view(view)["index"]]


def foot_angle_deg(results: list[SectionResult], z_foot: float) -> float | None:
    """Sheeting angle at the foot, extrapolated linearly from the stripes' twist.

    For a jib, which has no boom: roughly the angle of the line from the tack
    to the clew, i.e. where the lead and sheet put the foot.
    """
    if len(results) < 2:
        return None
    z = np.array([r.metrics.height_m for r in results])
    tw = np.array([r.metrics.twist_deg for r in results])
    a, b = np.polyfit(z, tw, 1)
    return float(a * z_foot + b)


CHORD_RANGE = (0.5, 1.6)  # measured chord / chord the sail plan gives at that height


def expected_chord(v: dict, height_m: float) -> float:
    """Chord the sail plan gives ``height_m`` up the luff: straight from foot to head."""
    f = min(max(height_m / v["luff_m"], 0.0), 1.0)
    return v["foot_m"] + (v["head_m"] - v["foot_m"]) * f


def sized_sections(results: list[SectionResult], v: dict, cam: CameraModel, T: np.ndarray) -> list[SectionResult]:
    """Drop sections that are the wrong size for the stripe they were named.

    Two checks, both from sizes known in metres: the chord against the sail
    plan at that height, and the stripe's thickness in the image against its
    tape width at the distance the section was placed (colour detections,
    which measure thickness). A jacket, a sail number or a spinnaker panel in
    a stripe's colour fails one or both.
    """
    from .detect import size_ok

    spec = {s.name: s for s in v["stripes"]}
    eye = T[:3, 3]
    out = []
    for r in results:
        s = spec.get(r.metrics.name)
        if s is None:
            continue
        ratio = r.metrics.chord_m / expected_chord(v, s.height_m)
        if not CHORD_RANGE[0] <= ratio <= CHORD_RANGE[1]:
            continue
        w = r.detection.extra.get("width_px")
        if w is not None:
            depth = float(np.median(np.linalg.norm(r.points_boat - eye, axis=1)))
            if not size_ok(w, s.width_m, depth, cam.fx):
                continue
        r.extra["chord_vs_plan"] = ratio
        out.append(r)
    return out


def tag_sail(results: list[SectionResult], view: str) -> list[SectionResult]:
    for r in results:
        r.extra["sail"] = view
    return results


def mono_frame(image: np.ndarray, cfg: SailConfig, cam: CameraModel, detector, view: str = "main"):
    """One camera: sections, detections, mast bend and boom, when targets are configured.

    ``view`` picks the camera and the sail it measures (``main`` or ``jib``).
    Bend does not change the single-camera sections (each stripe is put in its
    level plane by its own pixels, wherever the luff is), so it is only reported.
    """
    v = cfg.view(view)
    T = v["pose"].matrix()
    dets = detector.detect(image)
    named = assign_view(dets, cfg, cam, T, view)
    res = tag_sail(sized_sections(measure_mono(named, v["heights"], cam, T, cfg.fit_degree), v, cam, T), view)
    bend = boom = None
    if view == "main":
        bend = measure_mast([image], [(cam, T)], cfg.mast_markers, cfg.mast)
        boom = measure_boom([image], [(cam, T)], cfg.boom)
        add_boom_twist(res, boom)
    return res, dets, bend, boom


def stereo_frame(img_a, img_b, cfg: SailConfig, views, detector, view: str = "main"):
    """Two cameras. With mast markers found, each main luff is pinned to their bend curve.

    A jib's luff is always fitted: the forestay sags, and its offset from the
    straight forestay is reported the way mast bend is for the main.
    """
    v = cfg.view(view)
    (cam_a, T_a), (cam_b, T_b) = views
    dets_a, dets_b = detector.detect(img_a), detector.detect(img_b)
    na = assign_view(dets_a, cfg, cam_a, T_a, view)
    nb = assign_view(dets_b, cfg, cam_b, T_b, view)
    bend = boom = None
    if view == "main":
        bend = measure_mast([img_a, img_b], views, cfg.mast_markers, cfg.mast)
    res = measure_stereo(na, nb, v["heights"], v["line"], cam_a, T_a, cam_b, T_b, cfg.fit_degree,
                         fit_luff=cfg.fit_mast_bend or view == "jib",
                         mast_curve=bend.curve if bend else None)
    res = tag_sail(sized_sections(res, v, cam_a, T_a), view)
    if view == "main":
        boom = measure_boom([img_a, img_b], views, cfg.boom)
        add_boom_twist(res, boom)
    return res, dets_a, dets_b, bend, boom


@dataclass
class Comparison:
    method: str
    name: str
    truth: dict
    measured: dict | None

    def err(self, key: str) -> float | None:
        if self.measured is None:
            return None
        return self.measured[key] - self.truth[key]


def compare(method: str, results: list[SectionResult], truth: dict[str, dict]) -> list[Comparison]:
    by = {r.metrics.name: r.metrics.to_dict() for r in results}
    return [Comparison(method, n, t, by.get(n)) for n, t in truth.items()]


def demo_markers(kind: str | None, luff_m: float = 10.0) -> MastMarkers:
    """Mast targets for the demo: six bands, or ArUco plates where they stay readable."""
    from .mast import MarkerSpec

    if not kind:
        return MastMarkers()
    # Keep targets well clear of the stripe heights (25/50/75%): on the mast
    # they sit in front of the luff and would hide the stripe's luff end.
    if kind == "band":
        hs = np.array([0.125, 0.375, 0.625, 0.875]) * luff_m
        return MastMarkers("band", [MarkerSpec(i, float(h)) for i, h in enumerate(hs)], color="yellow")
    if kind == "aruco":
        # A 25 cm marker stays readable from the deck up to about 60% of the mast.
        hs = np.array([0.12, 0.375, 0.6]) * luff_m
        return MastMarkers("aruco", [MarkerSpec(i, float(h)) for i, h in enumerate(hs)], size_m=0.25)
    raise ValueError(f"unknown marker kind {kind!r}")


def default_jib_stripes(jib: SailShape, colors=("red", "blue", "green")) -> list[StripeSpec]:
    """j25/j50/j75 at a quarter, half and three quarters up the jib's luff."""
    return [StripeSpec(f"j{int(f * 100)}", f * jib.luff_m, c) for f, c in zip((0.25, 0.5, 0.75), colors)]


def demo_scene(rise_m: float = 0.0, bend_m: float = 0.0, markers: str | None = None,
               jib_sag_m: float | None = None):
    """The reference synthetic scene: default sail, optional rising leech, mast bend, markers.

    With ``jib_sag_m`` a jib (same colours of stripe as the main) flies in front,
    with that much forestay sag; the config then carries it as ``cfg.jib``.
    """
    from .config import JibConfig
    from .render import default_camera, default_mono_pose, default_stereo_poses

    shape = SailShape(leech_rise_m=(rise_m, rise_m, rise_m * 0.8), mast_bend_m=bend_m)
    cfg = SailConfig(mast_markers=demo_markers(markers, shape.luff_m))
    if jib_sag_m is not None:
        jib = SailShape.jib(forestay_sag_m=jib_sag_m, leech_rise_m=(0.6 * rise_m, 0.6 * rise_m, 0.5 * rise_m))
        cfg.jib = JibConfig(tack=list(jib.tack), head=list(jib.head), stripes=default_jib_stripes(jib))
    else:
        jib = None
    cam = default_camera()
    return shape, cfg, cam, default_mono_pose(shape), default_stereo_poses(shape), jib


def mast_truth(shape: SailShape, z: float) -> np.ndarray:
    """True mast-axis offset from the straight line at height z, boat x/y."""
    return np.array(shape.luff_offset(z / shape.luff_m))


def run_demo(out_dir: str | Path = "out/sail", rise_m: float = 0.2, weights: str | None = None,
             seed: int = 0, bend_m: float = 0.0, markers: str | None = None,
             jib_sag_m: float | None = None):
    """Render the reference scene, measure it every available way.

    Returns the stripe comparisons and a dict of extras: ``mast`` (marker bend
    per method, when ``markers`` is set), ``boom`` (boom angle per method) and
    ``boom_truth``. The demo always puts a band on the boom, 3 m out.

    With ``jib_sag_m`` a jib flies too: the main cameras see it alongside, and
    the jib's own cameras measure it (methods ``jib mono/...``, ``jib stereo/...``);
    extras then hold ``jib`` (the shape) and ``jib_foot`` (sheeting angle at
    the foot, measured and true).
    """
    import cv2

    from .detect import ColorStripeDetector, YoloStripeDetector
    from .measure import draw_results
    from .render import RenderStyle, default_jib_pose, default_jib_stereo_poses, render_sail

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shape, cfg, cam, T_mono, (T_a, T_b), jib = demo_scene(rise_m, bend_m, markers, jib_sag_m)
    jib_pair = (jib, cfg.jib.stripes) if jib is not None else None
    rng = np.random.default_rng(seed)
    style = RenderStyle(noise_sigma=3.0)
    mm = cfg.mast_markers if cfg.mast_markers.enabled else None
    # ArUco plates are aimed at a point between the cameras, as you would rig them.
    aim = (T_a[:3, 3] + T_b[:3, 3]) / 2
    boom = BoomTarget(distance_m=3.0, gooseneck=[float(v) for v in shape.gooseneck])
    kw = dict(mast_markers=mm, face_toward=aim, boom_target=boom, jib=jib_pair)
    img_m = render_sail(shape, cfg.stripes, cam, T_mono, style, rng, **kw).image
    img_a = render_sail(shape, cfg.stripes, cam, T_a, style, rng, **kw).image
    img_b = render_sail(shape, cfg.stripes, cam, T_b, style, rng, **kw).image
    truth = {s.name: shape.truth(s.height_m) for s in cfg.stripes}

    detectors = {"color": ColorStripeDetector(sorted({s.color for s in cfg.all_stripes}),
                                              background_max_saturation=cfg.stripe_background_max_saturation)}
    if weights:
        detectors["yolo"] = YoloStripeDetector(weights)

    bends = {}
    if mm is not None:
        bends["mono"] = measure_mast([img_m], [(cam, T_mono)], mm, cfg.mast)
        bends["stereo"] = measure_mast([img_a, img_b], [(cam, T_a), (cam, T_b)], mm, cfg.mast)
    curve = bends["stereo"].curve if "stereo" in bends else None
    booms = {"mono": measure_boom([img_m], [(cam, T_mono)], boom),
             "stereo": measure_boom([img_a, img_b], [(cam, T_a), (cam, T_b)], boom)}

    comps: list[Comparison] = []
    sails: dict[str, dict] = {}  # per detector: stereo sections of each sail, for the flow solver
    for dname, det in detectors.items():
        named = assign_view(det.detect(img_m), cfg, cam, T_mono)
        vm = cfg.view("main")
        res_m = sized_sections(measure_mono(named, cfg.heights, cam, T_mono, cfg.fit_degree), vm, cam, T_mono)
        comps += compare(f"mono/{dname}", res_m, truth)
        cv2.imwrite(str(out / f"mono_{dname}.png"), draw_results(img_m, res_m, None, f"mono / {dname}"))

        na = assign_view(det.detect(img_a), cfg, cam, T_a)
        nb = assign_view(det.detect(img_b), cfg, cam, T_b)
        res_s = sized_sections(measure_stereo(na, nb, cfg.heights, cfg.mast, cam, T_a, cam, T_b, cfg.fit_degree),
                               vm, cam, T_a)
        comps += compare(f"stereo/{dname}", res_s, truth)
        pair = np.hstack([draw_results(img_a, res_s, None, f"stereo / {dname} (cam A)"), img_b])
        cv2.imwrite(str(out / f"stereo_{dname}.png"), pair)
        if curve is not None:
            res_k = measure_stereo(na, nb, cfg.heights, cfg.mast, cam, T_a, cam, T_b, cfg.fit_degree,
                                   mast_curve=curve)
            comps += compare(f"stereo+markers/{dname}", res_k, truth)
        sails[dname] = {"main": sail_record(cfg, res_s, "main", booms["stereo"])}

    extras = {"mast": bends, "boom": booms, "boom_truth": shape.boom_truth(),
              "sections": {d: sections_record(cfg, s) for d, s in sails.items()}}
    if jib is None:
        return comps, extras

    # The jib, from its own cameras on the foredeck.
    v = cfg.view("jib")
    Tj = default_jib_pose(jib)
    Tja, Tjb = default_jib_stereo_poses(jib)
    imgs = {k: render_sail(shape, cfg.stripes, cam, T, style, rng, jib=jib_pair).image
            for k, T in (("m", Tj), ("a", Tja), ("b", Tjb))}
    jtruth = {s.name: jib.truth(s.height_m) for s in cfg.jib.stripes}
    feet = {"truth": jib.section_params(0.0)["twist_deg"]}
    for dname, det in detectors.items():
        named = assign_view(det.detect(imgs["m"]), cfg, cam, Tj, "jib")
        res_jm = sized_sections(measure_mono(named, v["heights"], cam, Tj, cfg.fit_degree), v, cam, Tj)
        comps += compare(f"jib mono/{dname}", res_jm, jtruth)
        cv2.imwrite(str(out / f"jib_mono_{dname}.png"), draw_results(imgs["m"], res_jm, None, f"jib mono / {dname}"))
        na = assign_view(det.detect(imgs["a"]), cfg, cam, Tja, "jib")
        nb = assign_view(det.detect(imgs["b"]), cfg, cam, Tjb, "jib")
        res_js = sized_sections(measure_stereo(na, nb, v["heights"], v["line"], cam, Tja, cam, Tjb, cfg.fit_degree,
                                              fit_luff=True), v, cam, Tja)
        comps += compare(f"jib stereo/{dname}", res_js, jtruth)
        feet[f"mono/{dname}"] = foot_angle_deg(res_jm, jib.tack[2])
        feet[f"stereo/{dname}"] = foot_angle_deg(res_js, jib.tack[2])
        extras.setdefault("jib_sag", {})[dname] = {
            r.metrics.name: (r.extra["mast_fwd_m"], r.extra["mast_stbd_m"]) for r in res_js}
        sails[dname]["jib"] = sail_record(cfg, res_js, "jib")
    extras.update(jib=jib, jib_foot=feet, sections={d: sections_record(cfg, s) for d, s in sails.items()})
    return comps, extras


def evaluate_dataset(data_dir: str | Path, detector, split: str = "val", limit: int | None = None):
    """Mono measurement on rendered dataset images, scored against their truth files."""
    import cv2

    from .measure import measure_mono

    root = Path(data_dir)
    files = sorted((root / "truth" / split).glob("*.json"))[:limit]
    rows = []
    kp_err = []
    for f in files:
        t = json.loads(f.read_text())
        img = cv2.imread(str(root / "images" / split / f"{f.stem}.jpg"))
        cam = CameraModel.from_dict(t["camera"])
        T = np.array(t["T_boat_cam"])
        stripes = [StripeSpec.from_dict(s) for s in t["stripes"]]
        luff = float(t["shape"]["luff_m"])
        mast = MastLine(top=np.array([0.0, 0.0, luff]))
        named = assign_stripes(detector.detect(img), stripes, cam, T, mast)
        res = {r.metrics.name: r for r in measure_mono(named, {s.name: s.height_m for s in stripes}, cam, T)}
        for tr in t["truth"]:
            r = res.get(tr["name"])
            row = {"image": f.stem, "name": tr["name"], "found": r is not None}
            if r is not None:
                m = r.metrics
                row.update(d_camber=m.camber_pct - tr["camber_pct"], d_draft=m.draft_pct - tr["draft_pct"],
                           d_twist=m.twist_deg - tr["twist_deg"])
                # Detection quality independent of geometry: mean distance from
                # the true keypoints to the detected polyline.
                from .measure import _point_to_polyline

                kp = np.array(tr["keypoints_px"])
                inside = (kp[:, 0] >= 0) & (kp[:, 0] < cam.width) & (kp[:, 1] >= 0) & (kp[:, 1] < cam.height)
                if inside.sum() >= 2:
                    kp_err.append(float(np.median(_point_to_polyline(kp[inside], r.detection.points_px))))
            rows.append(row)
    return rows, kp_err


def summarize(rows: list[dict], kp_err: list[float]) -> dict:
    found = [r for r in rows if r["found"]]
    s = {"stripes": len(rows), "found_pct": 100 * len(found) / max(len(rows), 1),
         "keypoint_px_median": float(np.median(kp_err)) if kp_err else float("nan")}
    for k in ("d_camber", "d_draft", "d_twist"):
        v = np.abs([r[k] for r in found]) if found else np.array([np.nan])
        s[f"{k}_median"] = float(np.median(v))
        s[f"{k}_p90"] = float(np.percentile(v, 90))
    return s
