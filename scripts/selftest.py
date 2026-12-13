"""End-to-end self-test with synthetic data — no cameras required.

Validates the parts that are easy to get subtly wrong and hard to notice on live
video: intrinsic recovery, extrinsic recovery, depth lifting, and occupancy
fusion. Run it after touching anything in calib/, fusion/, or geometry.py.

    uv run python scripts/selftest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from occnet.calib.board import BoardSpec, make_board
from occnet.calib.extrinsics import PairView, calibrate_rig
from occnet.calib.intrinsics import CalibrationSet, calibrate_intrinsics, detect_board
from occnet.config import RigConfig
from occnet.depth.stereo import StereoDepthConfig
from occnet.fusion.grid import GridConfig, OccupancyGrid
from occnet.fusion.lift import lift_depth
from occnet.geometry import PINHOLE, CameraModel, invert, rt_to_matrix, transform_points

W, H = 1280, 720
PASSES: list[str] = []
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASSES if ok else FAILS).append(name)
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}{(' — ' + detail) if detail else ''}")


def truth_camera(name: str, fx: float) -> CameraModel:
    K = np.array([[fx, 0, W / 2 - 6], [0, fx, H / 2 + 4], [0, 0, 1]], float)
    return CameraModel(name=name, width=W, height=H, K=K, dist=np.zeros(5), model=PINHOLE)


def render_board(spec: BoardSpec, cam: CameraModel, T_cam_board: np.ndarray) -> np.ndarray:
    """Project the printed board plane into a virtual camera via a homography."""
    board_px = 1400
    sx = board_px / (spec.squares_x * spec.square_m)
    sy = int(round(spec.squares_y * spec.square_m * sx))
    board_obj, _ = make_board(spec)
    flat = board_obj.generateImage((board_px, sy), marginSize=0, borderBits=1)

    # Board-image pixels -> board metres (board plane is z=0).
    corners_px = np.array([[0, 0], [board_px, 0], [board_px, sy], [0, sy]], np.float32)
    corners_m = np.array(
        [
            [0, 0, 0],
            [spec.squares_x * spec.square_m, 0, 0],
            [spec.squares_x * spec.square_m, spec.squares_y * spec.square_m, 0],
            [0, spec.squares_y * spec.square_m, 0],
        ],
        np.float64,
    )
    pts_cam = transform_points(T_cam_board, corners_m)
    proj = (cam.K @ pts_cam.T).T
    proj = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)

    Hm = cv2.getPerspectiveTransform(corners_px, proj)
    canvas = cv2.warpPerspective(
        flat, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=128
    )
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def board_poses() -> list[np.ndarray]:
    """A spread of board placements covering the frame with strong tilt diversity.

    Tilt is what makes this work. A fronto-parallel board leaves focal length and
    board distance perfectly ambiguous — you can double both and reproject
    identically — so views clustered near head-on give a low reprojection error
    while the focal length is badly wrong. Real captures need the same 20-45
    degree tilts across multiple axes that this generates.
    """
    poses = []
    rng = np.random.default_rng(7)
    tilts = [
        (0.50, 0.0), (-0.50, 0.0), (0.0, 0.50), (0.0, -0.50),
        (0.38, 0.38), (-0.38, 0.38), (0.38, -0.38), (-0.38, -0.38),
        (0.65, 0.15), (0.15, 0.65),
    ]
    for i, (rx, ry) in enumerate(tilts):
        for tx, ty, tz in ((-0.08, -0.06, 0.55), (0.08, 0.06, 0.70), (0.0, 0.0, 0.62)):
            rvec = np.array([rx, ry, rng.uniform(-0.15, 0.15)])
            t = np.array([tx - 0.11, ty - 0.16, tz])
            poses.append(rt_to_matrix(rvec, t))
    return poses


def test_intrinsics(spec: BoardSpec) -> CameraModel | None:
    print("\n[1] intrinsic calibration from synthetic ChArUco views")
    truth = truth_camera("virt", fx=900.0)
    board_obj, detector = make_board(spec)
    cal = CalibrationSet(name="virt")

    for T in board_poses():
        img = render_board(spec, truth, T)
        det = detect_board(img, detector, board_obj)
        if det is not None:
            cal.add(det)

    check("board detected in enough views", len(cal) >= 12, f"{len(cal)} views")
    if len(cal) < 12:
        return None
    check("image coverage is broad", cal.coverage > 0.5, f"{cal.coverage * 100:.0f}%")

    est = calibrate_intrinsics(cal, model=PINHOLE, min_views=8)
    fx_err = abs(est.fx - truth.fx) / truth.fx * 100
    cx_err = abs(est.cx - truth.cx)
    check("reprojection rms below 1 px", est.rms < 1.0, f"{est.rms:.3f} px")
    check("focal length within 2%", fx_err < 2.0, f"{fx_err:.2f}% off ({est.fx:.1f} vs {truth.fx:.1f})")
    check("principal point within 15 px", cx_err < 15, f"{cx_err:.1f} px off")
    return truth


def test_extrinsics(spec: BoardSpec, truth: CameraModel) -> None:
    print("\n[2] rig extrinsics recovery")
    # Ground truth: the second camera sits 12 cm to the right, toed in slightly.
    T_ref_other = rt_to_matrix(np.array([0.0, -0.12, 0.0]), np.array([0.12, 0.0, 0.0]))
    cam_ref = truth_camera("ref", fx=900.0)
    cam_oth = truth_camera("oth", fx=880.0)
    board_obj, detector = make_board(spec)

    views: list[PairView] = []
    for T_ref_board in board_poses():
        T_oth_board = invert(T_ref_other) @ T_ref_board
        d_ref = detect_board(render_board(spec, cam_ref, T_ref_board), detector, board_obj)
        d_oth = detect_board(render_board(spec, cam_oth, T_oth_board), detector, board_obj)
        if d_ref is not None and d_oth is not None:
            views.append(PairView(ref=d_ref, other=d_oth))

    check("shared views collected", len(views) >= 8, f"{len(views)} pairs")
    if len(views) < 8:
        return

    for method in ("stereo", "pnp"):
        rig = calibrate_rig("ref", {"ref": cam_ref, "oth": cam_oth}, {"oth": views}, method=method)
        est = rig.T_rig_cam("oth")
        t_err = np.linalg.norm(est[:3, 3] - T_ref_other[:3, 3]) * 1000
        R_err = np.degrees(
            np.arccos(np.clip((np.trace(est[:3, :3].T @ T_ref_other[:3, :3]) - 1) / 2, -1, 1))
        )
        check(f"{method}: baseline within 5 mm", t_err < 5.0, f"{t_err:.2f} mm error")
        check(f"{method}: rotation within 1 deg", R_err < 1.0, f"{R_err:.3f} deg error")


def synthetic_room(cam: CameraModel, T_world_cam: np.ndarray) -> np.ndarray:
    """Depth map of a box room: back wall, floor, and a slab in the middle."""
    rays = cam.pixel_rays().reshape(-1, 3)
    R = T_world_cam[:3, :3]
    origin = T_world_cam[:3, 3]
    dirs = rays @ R.T

    best = np.full(len(dirs), np.inf)
    # Planes as (normal, offset) with n . x = d, in world coordinates.
    planes = [
        (np.array([0.0, 0.0, 1.0]), 3.0),   # back wall at z = 3
        (np.array([0.0, 1.0, 0.0]), 1.0),   # floor at y = 1 (camera +y is down)
        (np.array([0.0, 0.0, 1.0]), 1.6),   # slab face at z = 1.6
    ]
    for n, d in planes:
        denom = dirs @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (d - origin @ n) / denom
        hit = (denom > 1e-6) & (t > 0)
        if n[2] == 1.0 and d == 1.6:
            # The slab only occupies a window in the middle of the view.
            p = origin + dirs * t[:, None]
            hit &= (np.abs(p[:, 0]) < 0.4) & (np.abs(p[:, 1]) < 0.4)
        best = np.where(hit & (t < best), t, best)

    depth = (best * dirs[:, 2]).astype(np.float32)  # ray length -> z depth
    depth[~np.isfinite(depth)] = 0.0
    return depth.reshape(cam.height, cam.width)


def test_fusion() -> None:
    print("\n[3] depth lifting and occupancy fusion")
    cam = CameraModel.guess("virt", 640, 360, hfov_deg=80.0)
    T_world_cam = np.eye(4)
    depth = synthetic_room(cam, T_world_cam)
    check("synthetic depth is mostly valid", (depth > 0).mean() > 0.9, f"{(depth > 0).mean() * 100:.1f}% valid")

    pts, colors = lift_depth(depth, cam, np.zeros((360, 640, 3), np.uint8), stride=2, max_depth_m=6.0)
    check("lifted a point cloud", len(pts) > 10_000, f"{len(pts)} points")

    # A point at the image centre must land on the slab, straight ahead at 1.6 m.
    centre = depth[180, 320]
    check("centre depth hits the slab at 1.6 m", abs(centre - 1.6) < 0.05, f"{centre:.3f} m")

    grid = OccupancyGrid(
        GridConfig(
            voxel_size=0.05,
            bounds_min=(-2.0, -1.5, 0.0),
            bounds_max=(2.0, 1.5, 3.5),
            device="cpu",
        )
    )
    grid.integrate(pts, T_world_cam[:3, 3])
    stats = grid.stats()
    check("voxels marked occupied", stats["occupied"] > 500, f"{int(stats['occupied'])} voxels")
    check("free space was carved", stats["free"] > stats["occupied"], f"{int(stats['free'])} free")

    occ = grid.occupied_points()
    check("occupied voxels stay inside the volume",
          bool(np.all(occ >= np.array(grid.origin) - 1e-6) and np.all(occ <= grid.bounds_max + 1e-6)),
          f"{len(occ)} voxels")

    # The slab face is at z=1.6; occupied voxels near the optical axis should
    # cluster there rather than at the back wall.
    axis = occ[(np.abs(occ[:, 0]) < 0.2) & (np.abs(occ[:, 1]) < 0.2)]
    if len(axis):
        z_med = float(np.median(axis[:, 2]))
        check("slab surface recovered at the right depth", abs(z_med - 1.6) < 0.15, f"median z = {z_med:.3f} m")
    else:
        check("slab surface recovered at the right depth", False, "no voxels near the optical axis")

    # Free space must be carved in front of the slab, not behind it.
    import torch

    probe = torch.tensor([[0.0, 0.0, 0.8]], dtype=torch.float32)
    flat, inside = grid._flatten(grid._to_voxel(probe))
    if bool(inside[0]):
        p_free = float(torch.sigmoid(grid.log_odds[flat[0]]).item())
        check("space in front of the slab reads as free", p_free < 0.35, f"p(occupied) = {p_free:.3f}")

    mesh = grid.extract_mesh()
    check("marching cubes produced a mesh", mesh is not None and len(mesh.faces) > 100,
          f"{len(mesh.faces)} faces" if mesh is not None else "none")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = grid.save(f"{tmp}/grid.npz")
        reloaded = OccupancyGrid.load(path, device="cpu")
        same = np.allclose(reloaded.probability_volume(), grid.probability_volume(), atol=1e-5)
        check("grid survives a save/load round-trip", same and reloaded.shape == grid.shape)


def test_overlay() -> None:
    print("\n[4] inference overlay rendering")
    from occnet.fusion.grid import fit_bounds
    from occnet.overlay import near_field_mask, render_inference_view

    cam = CameraModel.guess("virt", 640, 360, hfov_deg=80.0)
    depth = synthetic_room(cam, np.eye(4))
    image = np.full((360, 640, 3), 90, np.uint8)

    lo, hi, voxel = fit_bounds(depth, cam.hfov_deg, cam.vfov_deg)
    check("fit_bounds covers the observed depth", hi[2] > float(depth[depth > 0].max()) * 0.9,
          f"z up to {hi[2]:.2f} m, voxel {voxel * 100:.1f} cm")
    n_vox = np.prod(np.ceil((np.array(hi) - np.array(lo)) / voxel))
    check("fit_bounds respects the voxel budget", n_vox <= 3_000_000 * 1.5, f"{n_vox / 1e6:.2f} M voxels")

    # The slab sits at 1.6 m, so a 2 m alert must mark pixels and a 0.5 m one must not.
    hot = near_field_mask(image, depth, 2.0)
    cold = near_field_mask(image, depth, 0.5)
    check("near-field alert marks close surfaces", not np.array_equal(hot, image))
    check("near-field alert ignores distant surfaces", np.array_equal(cold, image))

    grid = OccupancyGrid(
        GridConfig(voxel_size=0.05, bounds_min=(-2.0, -1.5, 0.0), bounds_max=(2.0, 1.5, 3.5), device="cpu")
    )
    pts, _ = lift_depth(depth, cam, None, stride=3, max_depth_m=6.0)
    grid.integrate(pts, np.zeros(3))

    bev = grid.bev()
    check("bev collapses to a 2D map", bev.ndim == 2 and bev.shape == (grid.shape[2], grid.shape[0]),
          f"{bev.shape}")
    check("bev shows occupancy", float(bev.max()) > 0.65, f"max p = {bev.max():.2f}")

    canvas = render_inference_view(
        [("cam0", image, depth), ("cam1", image, depth)],
        bev, 0.05, (-2.0, -1.5, 0.0), (2.0, 1.5, 3.5), alert_m=2.0, row_height=240,
    )
    # Two rows of [rgb | depth] plus a square BEV column on the right.
    check("inference view composes two camera rows", canvas.shape[0] == 480, f"{canvas.shape}")
    check("inference view is not blank", int(canvas.max()) > 0 and float(canvas.std()) > 5)


def test_tracking(spec: BoardSpec) -> None:
    print("\n[5] board pose tracking")
    from occnet.tracking import BoardTracker, TrackingConfig, ViewpointCoverage

    cam = truth_camera("v", fx=900.0)
    tracker = BoardTracker(spec, TrackingConfig(), center_origin=True)
    coverage = ViewpointCoverage()

    pos_errs, rot_errs = [], []
    for rx, ry, tz in [(0.4, 0.0, 0.55), (-0.4, 0.1, 0.65), (0.0, 0.45, 0.6),
                       (0.3, -0.35, 0.7), (0.5, 0.2, 0.5)]:
        T_cam_board = rt_to_matrix(np.array([rx, ry, 0.05]), np.array([-0.11, -0.16, tz]))
        result = tracker.track(render_board(spec, cam, T_cam_board), cam)
        if result is None:
            continue
        T_true = tracker.T_world_board @ invert(T_cam_board)
        pos_errs.append(np.linalg.norm(result.T_world_cam[:3, 3] - T_true[:3, 3]) * 1000)
        R = result.T_world_cam[:3, :3].T @ T_true[:3, :3]
        rot_errs.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        coverage.add(result.T_world_cam)

    check("tracked every view", len(pos_errs) == 5, f"{len(pos_errs)}/5")
    if pos_errs:
        check("camera position within 5 mm", float(np.median(pos_errs)) < 5.0,
              f"{np.median(pos_errs):.2f} mm median")
        check("camera rotation within 0.5 deg", float(np.median(rot_errs)) < 0.5,
              f"{np.median(rot_errs):.3f} deg median")
    check("viewpoint coverage counts distinct directions", coverage.count >= 3,
          f"{coverage.count} bins")

    # A blank frame has no board, and must report loss rather than inventing one.
    blank = tracker.track(np.full((720, 1280, 3), 120, np.uint8), cam)
    check("reports loss on a frame with no board", blank is None)


def test_multiview() -> None:
    print("\n[6] multi-view accumulation in a world frame")
    from occnet.fusion.grid import fit_bounds  # noqa: F401  (import guard)

    cam = CameraModel.guess("virt", 640, 360, hfov_deg=80.0)
    grid = OccupancyGrid(
        GridConfig(
            voxel_size=0.05, bounds_min=(-2.5, -2.0, 0.0), bounds_max=(2.5, 2.0, 3.5),
            device="cpu", carve_stride=2,
        )
    )

    # The same world observed from three camera poses. If pose handling is
    # right the surfaces land on top of each other; if a transform is inverted
    # or applied twice, they scatter and the slab smears.
    poses = [
        np.eye(4),
        rt_to_matrix(np.array([0.0, 0.30, 0.0]), np.array([-0.5, 0.0, 0.0])),
        rt_to_matrix(np.array([0.0, -0.30, 0.0]), np.array([0.5, 0.0, 0.0])),
    ]
    for T_world_cam in poses:
        depth = synthetic_room(cam, T_world_cam)
        pts, _ = lift_depth(depth, cam, None, stride=3, max_depth_m=6.0)
        grid.integrate(transform_points(T_world_cam, pts).astype(np.float32), T_world_cam[:3, 3])

    occ = grid.occupied_points()
    check("accumulated occupancy from three poses", len(occ) > 1000, f"{len(occ)} voxels")

    # The slab face is a world plane at z = 1.6 regardless of viewpoint.
    axis = occ[(np.abs(occ[:, 0]) < 0.2) & (np.abs(occ[:, 1]) < 0.2)]
    if len(axis):
        z_med = float(np.median(axis[:, 2]))
        spread = float(np.percentile(axis[:, 2], 90) - np.percentile(axis[:, 2], 10))
        check("slab stays at the right world depth", abs(z_med - 1.6) < 0.15, f"median z {z_med:.3f} m")
        check("surfaces do not smear across views", spread < 0.5, f"10-90 spread {spread:.3f} m")
    else:
        check("slab stays at the right world depth", False, "no voxels on the axis")

    # BEV must follow the chosen up axis.
    bev_y = grid.bev(up_axis=1)
    bev_z = grid.bev(up_axis=2)
    check("bev honours up_axis=1", bev_y.shape == (grid.shape[2], grid.shape[0]), f"{bev_y.shape}")
    check("bev honours up_axis=2", bev_z.shape == (grid.shape[1], grid.shape[0]), f"{bev_z.shape}")
    check("bev_axes matches the projection", grid.bev_axes(2) == (0, 1))


def test_stereo_setup() -> None:
    print("\n[7] stereo pair ordering and guardrails")
    from occnet.depth.stereo import StereoDepth, order_stereo_pair
    from occnet.geometry import RigCalibration
    from occnet.pipeline import Reconstructor

    cams = {
        "a": CameraModel.guess("a", 640, 360, 68.0),
        "b": CameraModel.guess("b", 640, 360, 68.0),
    }

    def rig_with(dx: float) -> RigCalibration:
        return RigCalibration(
            reference="a", cameras=cams,
            poses={"a": np.eye(4), "b": rt_to_matrix(np.zeros(3), np.array([dx, 0.0, 0.0]))},
        )

    # SGBM needs the physically-left camera first, whichever way they are named.
    check("orders a left-of-b correctly", order_stereo_pair(rig_with(0.15), "a", "b") == ("a", "b"))
    check("orders b left-of-a correctly", order_stereo_pair(rig_with(-0.15), "a", "b") == ("b", "a"))

    rig = rig_with(0.12)
    stereo = StereoDepth(rig, "a", "b", StereoDepthConfig(wls_filter=False))
    err_mm = abs(stereo.baseline_m - 0.12) * 1000
    check("rectified baseline matches the extrinsics", err_mm < 0.5, f"{err_mm:.3f} mm error")

    # Uncalibrated rigs must refuse rather than silently produce zero disparity.
    flat = RigCalibration(reference="a", cameras=cams, poses={"a": np.eye(4), "b": np.eye(4)})
    cfg = RigConfig.load("configs/rig-pair.yaml")
    raised = ""
    try:
        Reconstructor(cfg, flat, mode="both")
    except ValueError as exc:
        raised = str(exc)
    check("refuses stereo without extrinsics", "extrinsics" in raised,
          raised.split("—")[0].strip() or "no error raised")
    check("says how to fix it", "calib stereo" in raised)


def test_sail() -> None:
    print("\n[9] sail shape from draft stripes")
    import tempfile

    from occnet.sail.config import SailConfig
    from occnet.sail.detect import ColorStripeDetector, assign_stripes
    from occnet.sail.measure import measure_mono, measure_stereo
    from occnet.sail.model import MastLine, SailShape, StripeSpec, default_stripes
    from occnet.sail.render import default_camera, default_mono_pose, default_stereo_poses, render_sail
    from occnet.sail.section import section_metrics_3d

    shape = SailShape()
    truth = {z: shape.truth(z) for z in (2.5, 5.0, 7.5)}
    errs = []
    for z, t in truth.items():
        m = section_metrics_3d(shape.section_points(z, 201), assume_horizontal=True)
        errs.append((abs(m.camber_pct - t["camber_pct"]), abs(m.draft_pct - t["draft_pct"]),
                     abs(m.twist_deg - t["twist_deg"])))
    e = np.max(errs, axis=0)
    check("section metrics: camber exact to 0.1 %-chord", e[0] < 0.1, f"max error {e[0]:.3f}")
    check("section metrics: draft within 2 %-chord", e[1] < 2.0,
          f"max error {e[1]:.2f} (cubic fit vs NACA mean line)")
    check("section metrics: twist exact to 0.05 deg", e[2] < 0.05, f"max error {e[2]:.4f}")

    cam = default_camera()
    mast = MastLine(top=np.array([0.0, 0.0, shape.luff_m]))

    def run_mono(sh, stripes):
        T = default_mono_pose(sh)
        img = render_sail(sh, stripes, cam, T).image
        dets = ColorStripeDetector([s.color for s in stripes]).detect(img)
        named = assign_stripes(dets, stripes, cam, T, mast)
        return named, {r.metrics.name: r.metrics for r in
                       measure_mono(named, {s.name: s.height_m for s in stripes}, cam, T)}

    stripes = default_stripes(shape.luff_m)
    named, res = run_mono(shape, stripes)
    check("mono: every stripe found and named", sorted(res) == sorted(s.name for s in stripes),
          f"{sorted(res)}")
    if res:
        dc = max(abs(res[s.name].camber_pct - shape.truth(s.height_m)["camber_pct"]) for s in stripes if s.name in res)
        dt = max(abs(res[s.name].twist_deg - shape.truth(s.height_m)["twist_deg"]) for s in stripes if s.name in res)
        check("mono: camber within 1 %-chord on level stripes", dc < 1.0, f"max error {dc:.2f}")
        check("mono: twist within 1 deg on level stripes", dt < 1.0, f"max error {dt:.2f} deg")

    # Real footage is full of stripe-coloured curves (jackets, ropes, faces).
    # One whose luff end does not point at the mast must not become a section.
    from occnet.sail.detect import StripeDetection
    from occnet.sail.render import project

    T0 = default_mono_pose(shape)
    real = [d for d in named if d.name == "s50"]
    far = shape.surface(0.5, np.linspace(0.3, 1.0, 30)) + np.array([1.5, 3.0, 0.0])  # 3 m off the sail
    fake = StripeDetection(project(cam, T0, far)[0], color="blue")
    kept = assign_stripes(real + [fake], stripes, cam, T0, mast)
    check("detections whose luff end misses the mast are dropped",
          len(kept) == len(real) and all(d is not fake for d in kept), f"kept {[d.name for d in kept]} of real + 1 fake")

    same = [StripeSpec(s.name, s.height_m, "red") for s in stripes]
    named_same, _ = run_mono(shape, same)
    order_ok = [d.name for d in sorted(named_same, key=lambda d: d.height_est_m)] == [s.name for s in same]
    check("same-coloured stripes are told apart by height", order_ok and len(named_same) == 3,
          f"{[(d.name, round(d.height_est_m, 2)) for d in named_same]}")

    tilted = SailShape(leech_rise_m=(0.25, 0.25, 0.2))
    T_a, T_b = default_stereo_poses(tilted)
    det = ColorStripeDetector([s.color for s in stripes])
    na = assign_stripes(det.detect(render_sail(tilted, stripes, cam, T_a).image), stripes, cam, T_a, mast)
    nb = assign_stripes(det.detect(render_sail(tilted, stripes, cam, T_b).image), stripes, cam, T_b, mast)
    st = {r.metrics.name: r.metrics for r in
          measure_stereo(na, nb, {s.name: s.height_m for s in stripes}, mast, cam, T_a, cam, T_b)}
    _, mo = run_mono(tilted, stripes)
    check("stereo: every stripe fitted", len(st) == 3, f"{sorted(st)}")
    if len(st) == 3 and len(mo) == 3:
        tr = {s.name: tilted.truth(s.height_m) for s in stripes}
        sc = max(abs(st[n].camber_pct - tr[n]["camber_pct"]) for n in st)
        stw = max(abs(st[n].twist_deg - tr[n]["twist_deg"]) for n in st)
        mtw = max(abs(mo[n].twist_deg - tr[n]["twist_deg"]) for n in mo)
        check("stereo: camber within 1 %-chord on tilted stripes", sc < 1.0, f"max error {sc:.2f}")
        check("stereo: twist within 1.25 deg on tilted stripes", stw < 1.25, f"max error {stw:.2f} deg")
        check("stereo recovers the twist that mono's level-stripe assumption misses",
              stw < mtw / 2, f"stereo {stw:.2f} vs mono {mtw:.2f} deg")

    # A bent mast moves every luff off the configured straight mast line. The
    # stereo fit frees the luff point, so it must both survive the bend and
    # report it.
    bent = SailShape(mast_bend_m=0.20, mast_side_m=0.08)
    T_a, T_b = default_stereo_poses(bent)
    na = assign_stripes(det.detect(render_sail(bent, stripes, cam, T_a).image), stripes, cam, T_a, mast)
    nb = assign_stripes(det.detect(render_sail(bent, stripes, cam, T_b).image), stripes, cam, T_b, mast)
    sb = {r.metrics.name: r for r in
          measure_stereo(na, nb, {s.name: s.height_m for s in stripes}, mast, cam, T_a, cam, T_b)}
    check("bent mast: every stripe fitted", len(sb) == 3, f"{sorted(sb)}")
    if len(sb) == 3:
        tr = {s.name: bent.truth(s.height_m) for s in stripes}
        bc = max(abs(r.metrics.camber_pct - tr[n]["camber_pct"]) for n, r in sb.items())
        bd = max(abs(r.metrics.draft_pct - tr[n]["draft_pct"]) for n, r in sb.items())
        bt = max(abs(r.metrics.twist_deg - tr[n]["twist_deg"]) for n, r in sb.items())
        off_err = []
        for s in stripes:
            dx, dy = bent.luff_offset(s.height_m / bent.luff_m)
            r = sb[s.name]
            off_err.append(np.hypot(r.extra["mast_fwd_m"] - (-dx), r.extra["mast_stbd_m"] - dy))
        check("bent mast: camber within 1 %-chord", bc < 1.0, f"max error {bc:.2f}")
        check("bent mast: draft within 4 %-chord", bd < 4.0, f"max error {bd:.2f}")
        check("bent mast: twist within 1 deg", bt < 1.0, f"max error {bt:.2f} deg")
        check("bent mast: bend measured within 3 cm at every stripe", max(off_err) < 0.03,
              f"max error {100 * max(off_err):.1f} cm (bend 20 cm fwd, 8 cm side)")

    # Targets on the mast measure the bend directly; stereo then pins each luff
    # to that curve instead of solving for it.
    from occnet.sail.mast import MastCurve, detect_markers, locate_markers
    from occnet.sail.run import demo_markers

    for kind, tol in (("band", 0.01), ("aruco", 0.02)):
        spec = demo_markers(kind, bent.luff_m)
        aim = (T_a[:3, 3] + T_b[:3, 3]) / 2
        imgs = [render_sail(bent, stripes, cam, T, mast_markers=spec, face_toward=aim).image for T in (T_a, T_b)]
        obs = [(cam, T, detect_markers(im, spec, cam, T, mast)) for im, T in zip(imgs, (T_a, T_b))]
        for label, views in (("one camera", obs[:1]), ("two cameras", obs)):
            pts = locate_markers(views, spec, mast)
            err = [np.hypot(*(p.offset - np.array(bent.luff_offset(p.height_m / bent.luff_m)))) for p in pts]
            check(f"{kind} mast markers, {label}: all found, bend within {100 * tol:.0f} cm",
                  len(pts) == len(spec.markers) and max(err, default=1) < tol,
                  f"{len(pts)}/{len(spec.markers)} found, max error {100 * max(err, default=1):.1f} cm")
        if kind == "band":
            curve = MastCurve.fit(locate_markers(obs, spec, mast), spec)
            na = assign_stripes(det.detect(imgs[0]), stripes, cam, T_a, mast)
            nb = assign_stripes(det.detect(imgs[1]), stripes, cam, T_b, mast)
            sk = {r.metrics.name: r.metrics for r in
                  measure_stereo(na, nb, {s.name: s.height_m for s in stripes}, mast, cam, T_a, cam, T_b,
                                 mast_curve=curve)}
            if len(sk) == 3 and len(sb) == 3:
                kt = max(abs(m.twist_deg - tr[n]["twist_deg"]) for n, m in sk.items())
                kc = max(abs(m.camber_pct - tr[n]["camber_pct"]) for n, m in sk.items())
                check("luffs pinned to the marker curve: twist within 0.5 deg, camber within 1 %-chord",
                      kt < 0.5 and kc < 1.0, f"twist {kt:.2f} deg (free luff {bt:.2f}), camber {kc:.2f}")
            else:
                check("luffs pinned to the marker curve: every stripe fitted", False, f"{sorted(sk)}")

    # Boom angle from a band on the boom: one camera intersects its ray with
    # the boom-length sphere round the gooseneck, two cameras triangulate.
    from occnet.sail.boom import BoomTarget, measure_boom

    worst = {1: (0.0, 0.0), 2: (0.0, 0.0)}
    for kw in ({}, {"twist_deg": (12.0, 18.0, 25.0)}, {"twist_deg": (-3.0, 4.0, 12.0)},
               {"leech_rise_m": (0.3, 0.2, 0.2)}):
        sh = SailShape(**kw)
        tgt = BoomTarget(distance_m=3.0, gooseneck=list(sh.gooseneck))
        tb = sh.boom_truth()
        Tm = default_mono_pose(sh)
        Ta, Tb = default_stereo_poses(sh)
        im = {k: render_sail(sh, stripes, cam, T, boom_target=tgt).image for k, T in (("m", Tm), ("a", Ta), ("b", Tb))}
        for n, r in ((1, measure_boom([im["m"]], [(cam, Tm)], tgt)),
                     (2, measure_boom([im["a"], im["b"]], [(cam, Ta), (cam, Tb)], tgt))):
            if r is None or r.n_views != n:
                worst[n] = (99.0, 99.0)
                continue
            worst[n] = (max(worst[n][0], abs(r.angle_deg - tb["angle_deg"])),
                        max(worst[n][1], abs(r.lift_deg - tb["lift_deg"])))
    for n, label in ((1, "one camera"), (2, "two cameras")):
        check(f"boom angle and lift within 0.2 deg, {label}", max(worst[n]) < 0.2,
              f"max error angle {worst[n][0]:.2f}, lift {worst[n][1]:.2f} deg (boom -3..12 deg, lifted to 4 deg)")

    from occnet.sail.mast import orientation_reliable

    sq = np.array([[0, 0], [60, 0], [60, 60], [0, 60]], float)
    check("marker tilt is trusted only when large and seen at an angle",
          not orientation_reliable(sq, np.array([0, 0, 1.0]), np.array([0, 0, 1.0]))
          and not orientation_reliable(sq / 3, np.array([0, 0.5, 0.866]), np.array([0, 0, 1.0]))
          and orientation_reliable(sq, np.array([0, 0.5, 0.866]), np.array([0, 0, 1.0])),
          "head-on or small -> not trusted; 60 px at 30 deg -> trusted")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = SailConfig.load("configs/sail.yaml")
        cfg.save(f"{tmp}/sail.yaml")
        check("sail.yaml parses and round-trips",
              SailConfig.load(f"{tmp}/sail.yaml").to_dict() == cfg.to_dict(),
              f"{len(cfg.stripes)} stripes, luff {cfg.luff_m} m")


def test_jib() -> None:
    print("\n[9b] jib, and main-jib flow")
    import tempfile

    from occnet.sail.config import SailConfig
    from occnet.sail.detect import ColorStripeDetector
    from occnet.sail.flow import Wind, flow_input, leeward_side, run_flow, sail_record, sail_stations, \
        sections_record, side_force_height, trimmer_dir
    from occnet.sail.measure import measure_stereo
    from occnet.sail.render import default_jib_stereo_poses, render_sail
    from occnet.sail.run import assign_view, demo_scene, foot_angle_deg

    # Same stripe colours on both sails: the jib's are told from the main's by
    # which luff line (forestay or mast) each stripe's end lies on.
    shape, cfg, cam, T_m, (T_a, T_b), jib = demo_scene(0.2, 0.0, None, 0.12)
    det = ColorStripeDetector(sorted({s.color for s in cfg.all_stripes}))
    pair = (jib, cfg.jib.stripes)
    main_names = {s.name for s in cfg.stripes}
    jib_names = {s.name for s in cfg.jib.stripes}

    seen = assign_view(det.detect(render_sail(shape, cfg.stripes, cam, T_m, jib=pair).image), cfg, cam, T_m)
    check("main camera with the jib up: main stripes found, none taken from the jib",
          {d.name for d in seen} == main_names, f"{sorted(d.name for d in seen)}")

    v = cfg.view("jib")
    Ta, Tb = default_jib_stereo_poses(jib)
    ia, ib = (render_sail(shape, cfg.stripes, cam, T, jib=pair).image for T in (Ta, Tb))
    na, nb = assign_view(det.detect(ia), cfg, cam, Ta, "jib"), assign_view(det.detect(ib), cfg, cam, Tb, "jib")
    check("jib cameras: only jib stripes named, though the main shows through the slot",
          {d.name for d in na} == jib_names and {d.name for d in nb} == jib_names,
          f"A {sorted(d.name for d in na)}, B {sorted(d.name for d in nb)}")
    res = measure_stereo(na, nb, v["heights"], v["line"], cam, Ta, cam, Tb, cfg.fit_degree, fit_luff=True)
    got = {r.metrics.name: r for r in res}
    check("jib stereo: every stripe fitted", set(got) == jib_names, f"{sorted(got)}")
    if set(got) == jib_names:
        tr = {s.name: jib.truth(s.height_m) for s in cfg.jib.stripes}
        ec = max(abs(got[n].metrics.camber_pct - tr[n]["camber_pct"]) for n in got)
        et = max(abs(got[n].metrics.twist_deg - tr[n]["twist_deg"]) for n in got)
        check("jib stereo: camber within 1 %-chord, twist within 0.5 deg", ec < 1.0 and et < 0.5,
              f"max error camber {ec:.2f}, twist {et:.2f} deg")
        sag = []
        for s in cfg.jib.stripes:
            r = got[s.name]
            true = np.hypot(*jib.luff_offset(s.height_m / jib.luff_m))
            sag.append(abs(np.hypot(r.extra["mast_fwd_m"], r.extra["mast_stbd_m"]) - true))
        check("forestay sag recovered within 2 cm at every stripe", max(sag) < 0.02,
              f"max error {100 * max(sag):.1f} cm (sag {100 * jib.forestay_sag_m:.0f} cm)")
        fa = foot_angle_deg(res, jib.tack[2])
        ft = jib.section_params(0.0)["twist_deg"]
        check("jib sheeting angle at the foot within 2 deg (extrapolated)", fa is not None and abs(fa - ft) < 2,
              f"{fa:.1f} vs true {ft:.1f} deg")

    with tempfile.TemporaryDirectory() as tmp:
        cfg.save(f"{tmp}/sail.yaml")
        back = SailConfig.load(f"{tmp}/sail.yaml")
        check("sail.yaml with a jib round-trips", back.to_dict() == cfg.to_dict() and back.jib.enabled,
              f"{len(back.jib.stripes)} jib stripes, deck at {back.deck_z} m")

    # Flow solver input from true sections of both sails: foot at the tack,
    # head at the head, the main's foot at the boom, leeward side from the twist.
    def true_record(sh, stripes, tack, head):
        return {"tack": [float(v) for v in tack], "head": [float(v) for v in head],
                "sections": [{"name": s.name, "points": sh.section_points(s.height_m).tolist()} for s in stripes]}
    truth = sections_record(cfg, {"main": true_record(shape, cfg.stripes, cfg.mast.base, cfg.mast.top),
                                  "jib": true_record(jib, cfg.jib.stripes, jib.tack, jib.head)})
    truth["sails"]["main"]["boom_angle_deg"] = shape.boom_truth()["angle_deg"]
    side = leeward_side(truth)
    st = sail_stations(truth["sails"]["main"], side)
    sj = sail_stations(truth["sails"]["jib"], side)
    check("flow input: sections from tack to head, boom angle at the main's foot",
          side == 1 and len(st) == 5 and len(sj) == 5
          and abs(st[0].z - cfg.mast.base[2]) < 1e-6 and abs(sj[-1].z - jib.head[2]) < 1e-6
          and abs(np.degrees(st[0].angle) - shape.boom_truth()["angle_deg"]) < 1e-6
          and all(a.z < b.z for a, b in zip(st, st[1:])),
          f"main z {[round(s.z, 2) for s in st]}, jib z {[round(s.z, 2) for s in sj]}")
    inp = flow_input(truth, Wind(-30, 7, 15, 5.5))
    check("flow input: runs together and each sail alone", [r["name"] for r in inp["runs"]] == ["both", "main", "jib"])

    try:
        trimmer_dir()
    except FileNotFoundError:
        print("  skip  flow solver checks (trimmer not found; set TRIMMER_DIR)")
        return
    rec = sections_record(cfg, {"main": sail_record(cfg, [], "main"), "jib": sail_record(cfg, res, "jib")})
    rec["sails"]["main"] = truth["sails"]["main"]
    w = Wind(-30, 7.0, 15, 5.5, 4.0)
    out_t, out_m = run_flow(truth, w), run_flow(rec, w)
    z_side = side_force_height(out_t["runs"][0])
    check("signed side loads close against the solver total", z_side is not None and 0 < z_side < cfg.luff_m)
    import copy

    mirror = copy.deepcopy(truth)
    for sail in mirror["sails"].values():
        for point in [sail["tack"], sail["head"]]:
            point[1] *= -1
        for section in sail["sections"]:
            for point in section["points"]:
                point[1] *= -1
    mirror["sails"]["main"]["boom_angle_deg"] *= -1
    for beta in (0, 5):
        port = out_t if not beta else run_flow(truth, Wind(330, 7, 15, 5.5, 4, leeway_deg=beta), runs=["both"])
        starboard = run_flow(mirror, Wind(30, 7, -15, 5.5, 4, leeway_deg=-beta), runs=["both"])
        a, b = (o["runs"][0]["total"] for o in (port, starboard))
        check(f"mirrored tacks agree with {beta}° leeway",
              a["drive"] > 0 and all(np.isclose(a[k], b[k]) for k in ("drive", "lift", "drag", "heel")),
              f"drive {a['drive']:.2f} vs {b['drive']:.2f} N")
    runs = {r["name"]: {s["key"]: s["total"] for s in r["sails"]} for r in out_t["runs"]}
    gain = runs["both"]["genoa"]["lift"] / runs["jib"]["genoa"]["lift"] - 1
    loss = runs["both"]["main"]["drive"] / runs["main"]["main"]["drive"] - 1
    check("flow: the main lifts the jib and the jib takes drive from the main", gain > 0.2 and loss < -0.1,
          f"jib lift {100 * gain:+.0f}%, main drive {100 * loss:+.0f}% flying together")
    lt = out_t["runs"][0]["total"]["lift"]
    lm = out_m["runs"][0]["total"]["lift"]
    check("flow: measured jib sections give the true shapes' lift within 5%", abs(lm / lt - 1) < 0.05,
          f"{lm:.0f} vs {lt:.0f} N")


def test_calibration() -> None:
    print("\n[9c] instrument calibration, and size gates for real footage")
    import dataclasses
    import math
    import tempfile

    from occnet.sail.calibrate import (BoatParams, Calibration, InstrumentErrors, Tracker, calibrate_log,
                                       simulate_log, wrap180)

    tr = Tracker()
    for z in (2.0, 2.2, 1.9, 2.1):
        tr.update(z, r=0.04)
    check("a calibration estimate rejects an outlier", not tr.update(9.0, r=0.04) and abs(tr.x - 2.05) < 0.1,
          f"{tr.x:.2f} after a 9.0 among ~2.0 ({tr.rejected} rejected)")

    err = InstrumentErrors()
    day1, day2 = simulate_log(60, err, seed=0), simulate_log(120, err, seed=1)
    cal, _ = calibrate_log(day1)
    sd1 = (cal.awa_offset.std, cal.heel_offset.std)
    cal, ev = calibrate_log(day2, cal)
    s = cal.summary()
    cs, cd = s["current_kn_toward_deg"]
    check("log wheel factor within 1% and current within 0.1 kn / 10 deg, from GPS",
          abs(s["stw_factor"][0] / err.stw_factor - 1) < 0.01 and abs(cs - err.current_kn) < 0.1
          and abs(wrap180(cd - err.current_toward)) < 10,
          f"factor {s['stw_factor'][0]:.3f} (true {err.stw_factor}), current {cs:.2f} kn toward {cd:.0f} deg")
    check("wind angle offset within 1 deg and upwind upwash within 1.5 deg, from tack pairs",
          abs(s["awa_offset_deg"][0] - err.awa_offset) < 1 and abs(s["twa_error_upwind_deg"][0] - err.twa_error_upwind) < 1.5,
          f"offset {s['awa_offset_deg'][0]:.2f} (true {err.awa_offset}), upwash {s['twa_error_upwind_deg'][0]:.2f} "
          f"(true {err.twa_error_upwind}) deg")
    check("heel offset within 0.5 deg, from tack pairs", abs(s["heel_offset_deg"][0] - err.heel_offset) < 0.5,
          f"{s['heel_offset_deg'][0]:.2f} (true {err.heel_offset}) deg")
    check("a second session narrows the estimates", cal.awa_offset.std < sd1[0] and cal.heel_offset.std < sd1[1],
          f"wind angle ± {sd1[0]:.2f} -> {cal.awa_offset.std:.2f}, heel ± {sd1[1]:.2f} -> {cal.heel_offset.std:.2f} deg")
    raw = np.array([wrap180(x["awa"] - x["true_awa"]) for x in day2])
    cor = np.array([wrap180(cal.correct(x)["awa"] - x["true_awa"]) for x in day2])
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
    check("corrected wind angle within 2 deg rms (sensor noise 1 deg)", rms(cor) < 2.0,
          f"rms {rms(raw):.2f} -> {rms(cor):.2f} deg")
    with tempfile.TemporaryDirectory() as tmp:
        cal.save(f"{tmp}/cal.json")
        back = Calibration.load(f"{tmp}/cal.json")
        check("calibration saves and resumes", back.to_dict() == cal.to_dict())

    boat = BoatParams()
    k_true, ce, cal_a = 1.21, 4.0, Calibration()
    rng = np.random.default_rng(0)
    h, m = zip(*boat.rm_table)
    for side in (1500.0, 1800.0, 2100.0, 1700.0):
        heel = float(np.interp(k_true * side * (ce + boat.clr_depth_m), m, h)) + rng.normal(0, 0.5)
        cal_a.learn_aero(heel, side, ce, boat)
    check("flow model scale from the heel balance within 5%", abs(cal_a.k_aero / k_true - 1) < 0.05,
          f"{cal_a.k_aero:.3f} (true {k_true}: wind read {100 * (1 - 1 / math.sqrt(k_true)):.0f}% low)")

    # Size gates: the right colour at the right place, but ten times too thick.
    from occnet.sail.detect import ColorStripeDetector
    from occnet.sail.mast import MastMarkers, MarkerSpec, detect_markers
    from occnet.sail.render import render_sail
    from occnet.sail.run import demo_scene, mono_frame

    shape, cfg, cam, T, _, _ = demo_scene(0.0, 0.0, None)
    fat = [dataclasses.replace(st, width_m=0.5) for st in cfg.stripes]
    img = render_sail(shape, fat, cam, T).image
    cfg.camera = type(cfg.camera)(list(T[:3, 3]), list(T[:3, 3] + T[:3, 2]), list(-T[:3, 1]))
    res, dets, _, _ = mono_frame(img, cfg, cam, ColorStripeDetector(sorted({st.color for st in cfg.stripes})))
    check("stripe-coloured bands 50 cm thick are not taken for 5 cm stripes", len(dets) > 0 and not res,
          f"{len(dets)} detections, {len(res)} sections")
    bands = MastMarkers("band", [MarkerSpec(i, h) for i, h in enumerate((1.25, 3.75, 6.25, 8.75))], color="yellow")
    wide = dataclasses.replace(bands, width_m=0.6)
    found = detect_markers(render_sail(shape, cfg.stripes, cam, T, mast_markers=wide).image, bands, cam, T, cfg.mast)
    check("mast-band-coloured blobs 60 cm long are not taken for 5 cm bands", not found, f"{len(found)} found")


def test_instrument_faults() -> None:
    print("\n[9d] onboard data conventions and fault injection")
    from occnet.sail.calibrate import (BoatParams, Calibration, SpeedCurrent, apparent_wind, calibrate_log,
                                       simulate_log, split_legs, true_wind)

    log = [dict(t=i, awa=30 if i < 120 else 330, aws=12, stw=6, sog=6,
                hdg=0 if i < 120 else 90, cog=0 if i < 120 else 90) for i in range(240)]
    check("unsigned sensor angles split 30° and 330° into opposite tacks", len(split_legs(log)) == 2)
    cal = Calibration()
    cal.learn_speed(log)
    speed = cal.speed
    rows = []
    corrupted = log[:-1] + [dict(log[-1], sog=60)]
    replay, _ = calibrate_log(corrupted, corrected=rows)
    check("quarantine a rejected fix in the corrected log and preserve the raw input",
          rows[-1]["speed_fix_ok"] == 0 and rows[-1]["sog"] is None and rows[-1].get("tws") is None
          and corrupted[-1]["sog"] == 60 and replay.speed.k == 1 and replay.speed.current[0] == 0)
    noisy = simulate_log(30, seed=5)
    single = Calibration()
    single.learn_speed(split_legs(noisy)[0])
    multi, _ = calibrate_log(noisy)
    check("heading jitter cannot teach a wheel factor or block a real tack",
          single.speed.k == 1 and not single.speed.varied_course and multi.speed.rejected < 10
          and abs(multi.speed.k - 1.08) < 0.01)
    before = (speed.theta, speed.P, speed.n)
    for bad in [(6, 90, 60, 90), (6, 90, 6, 180), (60, 90, 6, 90), (6, 90, np.nan, 90)]:
        speed.update(*bad)
    check("speed spikes and bad course leave both axes, covariance and wheel factor untouched",
          speed.rejected == 4 and before == (speed.theta, speed.P, speed.n) and speed.update(6, 90, 6, 90))
    check("first GPS spike cannot initialise calibration", not SpeedCurrent().update(6, 0, 60, 0))
    check("old calibration without a rejection count loads", SpeedCurrent(**{"n": 10}).rejected == 0)
    missing = cal.correct(dict(awa=330, aws=12, stw=None, hdg=0, twa=1, twd=1, tws=1))
    stopped = cal.correct(dict(awa=330, aws=12, stw=0, hdg=0))
    check("missing speed clears stale true wind, zero speed is valid",
          missing["awa"] == -30 and all(missing.get(k) is None for k in ("twa", "tws", "twd"))
          and np.isclose(stopped["twa"], -30) and np.isclose(stopped["tws"], 12))
    incomplete, evidence = calibrate_log([dict(s, hdg=None) for s in log])
    check("missing heading skips tack learning", not evidence and not incomplete.speed.n)
    check("true and apparent wind round-trip with leeway",
          np.allclose(true_wind(*apparent_wind(-45, 12, 6, 5), 6, 5), (-45, 12)))
    drifting = Calibration()
    drifting.learn_speed([dict(s, leeway=5, cog=s["hdg"] + 5) for s in log])
    check("known leeway is not learned as current", drifting.speed.current[0] < 1e-8)
    second, _ = calibrate_log([dict(s, hdg=0, cog=0, sog=8) for s in log], cal)
    check("next trip can have a different tide", abs(second.speed.current[0] - 2) < 0.05)
    check("heel outside stability curve cannot teach a scale",
          cal.learn_aero(40, 1400, 4, BoatParams()) is None and not cal.aero_scale.n)


def test_sailing_equations() -> None:
    print("\n[9e] independent reference cases and unseen voyage")
    from occnet.sail.calibrate import Calibration, InstrumentErrors, calibrate_log, simulate_log, wrap180
    from occnet.sail.flow import side_force_height

    # Two opposing transverse loads, 200 N at 3 m and -50 N at 6 m.
    run = {"total": {"heel": -150}, "side_loads": [{"side_n": 200, "height_m": 3},
                                                   {"side_n": -50, "height_m": 6}]}
    check("deck moment is 300 Nm even with a reversed local load", side_force_height(run) == 2)
    run["side_loads"].pop()
    check("incomplete loads cannot calibrate heel", side_force_height(run) is None)

    # 3 forward and 4 transverse at the sensor. With 60° heel the horizontal
    # wind has 8 transverse. Subtract 3 knots forward to get a pure beam wind.
    raw = dict(awa=53.130102354156, aws=5, heel=60, stw=3, hdg=300)
    cal = Calibration()
    beam = cal.correct(raw, wind_frame="mast")
    check("mast plane → horizontal wind → compass, across north",
          np.allclose([beam["twa"], beam["tws"], beam["twd"]], [90, 8, 30])
          and "tws" not in cal.correct(dict(raw, heel=None), wind_frame="mast"))
    cal.twa_error["upwind"].update(2, 1)
    mast = cal.correct(dict(raw, stw=1), wind_frame="mast")
    flat = cal.correct(dict(raw, stw=1, awa=np.degrees(np.arctan2(8, 3)), aws=np.sqrt(73)))
    x, y = flat["aws"] * np.exp(1j * np.radians(flat["awa"])), mast["aws"] * np.exp(1j * np.radians(mast["awa"]))
    check("corrected mast wind is projected back exactly once",
          np.allclose([x.real, 0.5 * x.imag, flat["twa"]], [y.real, y.imag, mast["twa"]]))

    training = simulate_log(60, seed=0)
    once, _ = calibrate_log(training)
    fitted, _ = calibrate_log(training, passes=3)
    check("re-fitting the same legs does not multiply evidence",
          once.awa_offset.n == fitted.awa_offset.n > 0 and np.isclose(once.awa_offset.std, fitted.awa_offset.std)
          and once.speed.n == fitted.speed.n)
    holdout = simulate_log(60, seed=42, err=InstrumentErrors(current_kn=1.5, current_toward=170))
    before = fitted.to_dict()
    predictions = [fitted.correct(row) for row in holdout]
    angle = np.sqrt(np.mean([wrap180(row["twa"] - row["true_twa"]) ** 2 for row in predictions]))
    speed = np.sqrt(np.mean([(row["stw"] - row["true_bs"]) ** 2 for row in predictions]))
    check("frozen calibration on a different tide", angle < 2 and speed < 0.1 and before == fitted.to_dict(),
          f"TWA {angle:.2f}° RMS, STW {speed:.3f} kn RMS")


def test_imageplane() -> None:
    print("\n[9d] sections read off the image (no camera pose), as on real photos")
    import tempfile

    from occnet.sail.config import SailConfig
    from occnet.sail.detect import COLOR_RANGES, ColorStripeDetector
    from occnet.sail.imageplane import compare, load_sailemetry, read_image

    Wi, Hi = 1600, 1200
    img = np.zeros((Hi, Wi, 3), np.uint8)
    img[:] = (200, 140, 60)  # saturated blue sky
    sail = np.array([[1450, 250], [60, 640], [150, 1100], [1500, 1150]], np.int32)
    cv2.fillPoly(img, [sail], (70, 70, 72))  # grey-black cloth
    amber = cv2.cvtColor(np.uint8([[[15, 150, 230]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()

    def section(luff, chord, twist_deg, depth, draft):
        m = (1 - draft) / draft  # t (1-t)^m peaks at t = draft
        t = np.linspace(0, 1, 200)
        f = t * (1 - t) ** m
        y = depth * f / f.max()
        th = np.radians(twist_deg)
        u = np.array([-np.cos(th), np.sin(th)])  # luff on the right, leech down-left for + twist
        n = np.array([u[1], -u[0]])  # camber bulges up in the image
        return np.asarray(luff, float) + chord * (t[:, None] * u + y[:, None] * n)

    truth = [  # bottom to top: (luff px, chord px, twist deg, depth, draft)
        ((1390, 980), 1050, 6.0, 0.10, 0.40),
        ((1330, 700), 800, 11.0, 0.11, 0.38),
        ((1280, 450), 520, 17.0, 0.07, 0.33),
    ]
    for tr in truth:
        cv2.polylines(img, [section(*tr).astype(np.int32)], False, amber, 9, cv2.LINE_AA)
    # A shroud crossing all three stripes, and an amber ribbon flying in the sky.
    cv2.line(img, (700, 1200), (1050, 100), (25, 25, 25), 14, cv2.LINE_AA)
    rib = section((1500, 150), 1200, 3.0, 0.06, 0.45)
    cv2.polylines(img, [rib.astype(np.int32)], False, amber, 9, cv2.LINE_AA)

    def read(join=0.03, bg=70.0, first="lower"):
        det = ColorStripeDetector(["amber"], join_gap_frac=join, background_max_saturation=bg)
        return read_image(img, det, 3, luff="right", first=first, scale=0.5)

    cut = read(join=0.0)
    ok_cut = all(s.chord_px < 0.9 * tr[1] for s, tr in zip(cut, truth)) or len(cut) < 3
    check("a shroud across the stripes cuts them when pieces are not joined", ok_cut,
          f"chords {[round(s.chord_px) for s in cut]} px vs {[t[1] for t in truth]}")
    secs = read()
    chord_err = [abs(s.chord_px / tr[1] - 1) * 100 for s, tr in zip(secs, truth)]
    check("joined across the shroud, each stripe's full chord within 2%",
          len(secs) == 3 and max(chord_err) < 2, f"{len(secs)} stripes, chord errors {np.round(chord_err, 1)}%")
    if len(secs) == 3:
        de = [abs(s.depth_pct - tr[3] * 100) for s, tr in zip(secs, truth)]
        dr = [abs(s.draft_pct - tr[4] * 100) for s, tr in zip(secs, truth)]
        tw = [abs(s.twist_deg - tr[2]) for s, tr in zip(secs, truth)]
        check("depth within 0.3 points, draft within 2.5 points, twist within 0.3 deg",
              max(de) < 0.3 and max(dr) < 2.5 and max(tw) < 0.3,
              f"depth {np.round(de, 2)}, draft {np.round(dr, 1)}, twist {np.round(tw, 2)}")
    noisy = read(bg=None)
    sky = [s for s in noisy if s.points_px[:, 1].mean() < 300]
    check("an amber ribbon against the sky is taken for a stripe without the background check, not with it",
          bool(sky) and all(s.points_px[:, 1].mean() > 300 for s in secs),
          f"{len(sky)} sky curve(s) without, {sum(s.points_px[:, 1].mean() < 300 for s in secs)} with")
    up = read(first="upper")
    check("--first upper numbers from the top stripe",
          len(up) == 3 and abs(up[0].twist_deg - truth[2][2]) < 0.5 and abs(secs[0].twist_deg - truth[0][2]) < 0.5)

    with tempfile.TemporaryDirectory() as tmp:
        rows = ["date,Image Name," + ",".join(f"Stripe {k} {c}" for k in (1, 2, 3) for c in
                ("Twist (deg)", "Max Depth (%)", "Depth Location (%)", "Entry Angle (deg)", "Exit Angle (deg)"))]
        ours = {}
        rng = np.random.default_rng(3)
        for i in range(12):
            name = f"IMG{i:03d}.JPG"
            jit = rng.normal(0, 0.05, 3)
            ours[name] = [type(s)(**{**s.__dict__}) for s in secs]
            vals = []
            for s, j in zip(ours[name], jit):
                s.twist_deg += 2 * np.sin(i / 2) + j
                vals += [s.twist_deg - 4.0, s.depth_pct, s.draft_x_pct, s.entry_deg - 4.0, s.exit_deg - 4.0]
            rows.append(f"t,{name}," + ",".join(f"{v:.3f}" for v in vals))
        Path(f"{tmp}/ref.csv").write_text("\n".join(rows) + "\n")
        ref = load_sailemetry(f"{tmp}/ref.csv")
        cmp = compare(ours, ref, 3)
        tw = [r for r in cmp if r["metric"] == "twist_deg"]
        check("a Sailemetry CSV is read and its twist zero recovered as the offset",
              len(ref) == 12 and len(tw) == 3 and all(abs(r["offset"] - 4.0) < 1e-3 and r["r_5"] > 0.99 for r in tw),
              f"offsets {[round(r['offset'], 3) for r in tw]}, r {[round(r['r_5'], 3) for r in tw]}")

        d = SailConfig().to_dict()
        d["stripe_colors"] = {"teal_tape": [[[80, 80, 80], [95, 255, 255]]]}
        d["stripe_background_max_saturation"] = 60
        d["stripes"] = [{**s, "color": "teal_tape"} for s in d["stripes"]]
        Path(f"{tmp}/sail.yaml").write_text(__import__("yaml").safe_dump(d))
        cfg = SailConfig.load(f"{tmp}/sail.yaml")
        ok = "teal_tape" in COLOR_RANGES and cfg.to_dict()["stripe_colors"] == d["stripe_colors"]
        try:
            ColorStripeDetector(["teal_tape"])
        except ValueError:
            ok = False
        check("a sail's own stripe colour, from its config, works by name and round-trips", ok)


def test_loads() -> None:
    print("\n[9e] curvature and thin-airfoil load of a section, and the video overlay")
    import tempfile

    from occnet.sail.airfoil import load_from_points, section_load
    from occnet.sail.hud import FRAME_H, FRAME_W, Hud, VideoSink, stripe_loads
    from occnet.sail.imageplane import section_from_curve

    h = 0.10
    L = section_load(np.array([4 * h, 0, 0, 0]))  # parabolic arc, 10% deep
    mid = len(L.x) // 2
    check("parabolic arc: ideal incidence 0, cl = 4*pi*h, load centred at half chord, curvature 8h",
          abs(L.alpha_ideal_deg) < 1e-6 and abs(L.cl / (4 * np.pi * h) - 1) < 1e-3 and abs(L.x_cp - 0.5) < 1e-3
          and abs(L.kappa_c[mid] - 8 * h) < 1e-3,
          f"a_id {L.alpha_ideal_deg:.2g}, cl {L.cl:.4f} vs {4 * np.pi * h:.4f}, x_cp {L.x_cp:.4f}, k*c {L.kappa_c[mid]:.4f}")
    L2 = section_load(np.array([4 * h, 0, 0, 0]), alpha_deg=2.0)
    check("2 deg above ideal adds 2*pi*alpha to cl and moves the load forward",
          abs(L2.cl - L.cl - 2 * np.pi * np.radians(2)) < 1e-3 and L2.x_cp < L.x_cp, f"dcl {L2.cl - L.cl:.4f}")

    x = np.linspace(0, 1, 80)
    z = 0.1 * np.sin(np.pi * x**0.7)  # draft forward of 40%
    luff, c, a = np.array([900.0, 400.0]), 600.0, np.radians(15)
    u = np.array([-np.cos(a), np.sin(a)])  # leech to the left of the luff, sloping down
    nrm = np.array([u[1], -u[0]])
    pts = luff + c * (x[:, None] * u + z[:, None] * nrm)
    Lp, side = load_from_points(pts)
    bulge = side * np.array([-u[1], u[0]])
    check("a forward-draft stripe in pixels: positive ideal incidence, load forward of half chord, leeward = bulge",
          Lp.alpha_ideal_deg > 0.5 and Lp.x_cp < 0.5 and bulge @ nrm > 0.99 and 0.8 < Lp.cl < 1.6,
          f"a_id {Lp.alpha_ideal_deg:.2f} deg, cl {Lp.cl:.3f}, x_cp {Lp.x_cp:.3f}")

    img = np.full((1200, 1600, 3), 90, np.uint8)
    sec = section_from_curve(pts, "right", 0.0, index=1)
    hud = Hud(1)
    with tempfile.TemporaryDirectory() as tmp:
        sink = VideoSink(f"{tmp}/v.mp4", 4)
        frames = [hud.frame(img, stripe_loads([sec]), "f", i, 3, 10.0) for i in range(1, 4)]
        for f in frames:
            sink.write(f)
        sink.close()
        cap = cv2.VideoCapture(f"{tmp}/v.mp4")
        n = 0
        while cap.read()[0]:
            n += 1
        cap.release()
        drawn = float(np.abs(frames[0][:, :1234].astype(int) - 90).mean())
    check("the overlay renders 1920x1080 frames with the stripe drawn, and the video plays back",
          frames[0].shape == (FRAME_H, FRAME_W, 3) and n == 3 and drawn > 1.0, f"{n} frames read back")


def test_config() -> None:
    print("\n[10] configuration round-trip")
    import tempfile

    for name in ("configs/rig.yaml", "configs/rig-builtin.yaml"):
        try:
            cfg = RigConfig.load(name)
            check(f"{name} parses", True, f"reference={cfg.reference}, cameras={list(cfg.cameras)}")
        except Exception as exc:  # noqa: BLE001
            check(f"{name} parses", False, str(exc))

    with tempfile.TemporaryDirectory() as tmp:
        cfg = RigConfig()
        cfg.save(f"{tmp}/rig.yaml")
        back = RigConfig.load(f"{tmp}/rig.yaml")
        check("config save/load preserves values",
              back.to_dict() == cfg.to_dict())


def main() -> int:
    spec = BoardSpec()
    print("occnet self-test (synthetic — no cameras needed)")
    truth = test_intrinsics(spec)
    if truth is not None:
        test_extrinsics(spec, truth)
    test_fusion()
    test_overlay()
    test_tracking(spec)
    test_multiview()
    test_stereo_setup()
    test_sail()
    test_jib()
    test_calibration()
    test_instrument_faults()
    test_sailing_equations()
    test_imageplane()
    test_loads()
    test_config()

    print(f"\n{len(PASSES)} passed, {len(FAILS)} failed")
    if FAILS:
        for f in FAILS:
            print(f"  failed: {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
