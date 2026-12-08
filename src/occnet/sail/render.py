"""Render a synthetic sail with draft stripes, plus exact ground truth.

Used three ways: by the self-test (does the measurement recover the known
shape?), by ``occnet sail synth`` (training data for the stripe detector), and
as a demo input when no real footage is at hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..geometry import CameraModel, invert, transform_points
from .model import SailShape, StripeSpec

# Stripe colours as drawn (BGR). The detector's HSV ranges live in detect.py.
STRIPE_BGR = {
    "red": (40, 40, 205),
    "blue": (190, 90, 25),
    "green": (50, 160, 40),
    "black": (35, 35, 35),
    "orange": (25, 125, 240),
    "yellow": (30, 205, 225),
}


def project(cam: CameraModel, T_boat_cam: np.ndarray, pts_boat: np.ndarray):
    """Project boat-frame points to pixels. Returns (uv (N,2), depth (N,))."""
    pc = transform_points(invert(T_boat_cam), np.asarray(pts_boat, float).reshape(-1, 3))
    z = pc[:, 2]
    safe = np.where(z > 1e-6, z, 1e-6)
    if np.any(cam.dist != 0):
        uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)
        uv = uv.reshape(-1, 2)
    else:
        uv = np.stack([cam.fx * pc[:, 0] / safe + cam.cx, cam.fy * pc[:, 1] / safe + cam.cy], axis=1)
    return uv, z


@dataclass
class RenderStyle:
    sky_top: tuple = (235, 200, 150)
    sky_bottom: tuple = (250, 240, 225)
    cloth: tuple = (238, 240, 242)
    light_dir: tuple = (0.3, -0.5, 0.8)
    seams: int = 7
    noise_sigma: float = 2.0
    blur: int = 0
    stripe_jitter: float = 0.0  # random per-stripe colour shift, 0..1
    draw_mast: bool = True

    @classmethod
    def random(cls, rng: np.random.Generator) -> "RenderStyle":
        def jitter(c, a):
            return tuple(int(np.clip(v + rng.uniform(-a, a), 0, 255)) for v in c)

        overcast = rng.random() < 0.3
        top = (205, 205, 205) if overcast else (235, 195, 140)
        cloth_tone = rng.choice([0, 1, 2])  # white dacron, cream, grey laminate
        cloth = [(238, 240, 242), (205, 225, 235), (150, 150, 150)][cloth_tone]
        return cls(
            sky_top=jitter(top, 30),
            sky_bottom=jitter((250, 240, 225), 15),
            cloth=jitter(cloth, 15),
            light_dir=tuple(rng.normal(size=3)),
            seams=int(rng.integers(0, 12)),
            noise_sigma=float(rng.uniform(0.5, 6)),
            blur=int(rng.choice([0, 0, 3, 5])),
            stripe_jitter=float(rng.uniform(0, 0.25)),
        )


@dataclass
class RenderedStripe:
    name: str
    keypoints_px: np.ndarray  # (K,2), luff -> leech, at equal chord fractions
    visible: np.ndarray  # (K,) bool
    points_boat: np.ndarray  # (K,3)
    truth: dict
    thickness_px: float


@dataclass
class RenderResult:
    image: np.ndarray
    stripes: list[RenderedStripe] = field(default_factory=list)


def _sky(w: int, h: int, style: RenderStyle, rng: np.random.Generator) -> np.ndarray:
    a = np.linspace(0, 1, h)[:, None, None]
    img = (1 - a) * np.array(style.sky_top) + a * np.array(style.sky_bottom)
    img = np.broadcast_to(img, (h, w, 3)).astype(np.float32).copy()
    # Soft cloud blobs.
    clouds = cv2.GaussianBlur(rng.random((h // 16 + 1, w // 16 + 1)).astype(np.float32), (0, 0), 1.5)
    clouds = cv2.resize(clouds, (w, h))
    img += (clouds[..., None] - 0.5) * 40
    return img


def render_sail(
    shape: SailShape,
    stripes: list[StripeSpec],
    cam: CameraModel,
    T_boat_cam: np.ndarray,
    style: RenderStyle | None = None,
    rng: np.random.Generator | None = None,
    n_keypoints: int = 11,
    grid=(48, 36),
    mast_markers=None,
    face_toward=None,
    boom_target=None,
    jib=None,
) -> RenderResult:
    """Render the sail, its stripes, boom and mast, and optional mast targets.

    ``mast_markers`` is a :class:`~occnet.sail.mast.MastMarkers`; ArUco plates
    are angled toward ``face_toward`` (default: this camera), the way they
    would be mounted for a deck camera. ``boom_target`` is a
    :class:`~occnet.sail.boom.BoomTarget`: a tape band round the boom.
    ``jib`` is a ``(SailShape, stripes)`` pair rendered in the same scene;
    its stripes follow the main's in ``RenderResult.stripes``.
    """
    rng = rng or np.random.default_rng(0)
    style = style or RenderStyle()
    w, h = cam.width, cam.height
    img = _sky(w, h, style, rng)

    # Every sail's cloth and stripes go into one far-to-near paint list, so a
    # jib in front of the main hides it (and its stripes) the way it would.
    sails = [(shape, stripes)] + ([jib] if jib is not None else [])
    light = np.asarray(style.light_dir, float)
    light /= np.linalg.norm(light) + 1e-9
    cloth = np.array(style.cloth, np.float32)
    ns, nt = grid
    items = []  # (depth, kind, payload)
    for sh, _ in sails:
        S, T = np.meshgrid(np.linspace(0, 1, ns + 1), np.linspace(0, 1, nt + 1), indexing="ij")
        P = sh.surface(S, T)  # (ns+1, nt+1, 3)
        uv, z = project(cam, T_boat_cam, P.reshape(-1, 3))
        uv = uv.reshape(ns + 1, nt + 1, 2)
        z = z.reshape(ns + 1, nt + 1)
        for i in range(ns):
            for j in range(nt):
                zs = z[i:i + 2, j:j + 2]
                if zs.min() < 0.05:
                    continue
                a, b, c = P[i, j], P[i, j + 1], P[i + 1, j]
                nrm = np.cross(b - a, c - a)
                nrm /= np.linalg.norm(nrm) + 1e-12
                shade = 0.55 + 0.45 * abs(float(nrm @ light))
                if style.seams and i % max(1, ns // max(style.seams, 1)) == 0:
                    shade *= 0.93
                poly = np.array([uv[i, j], uv[i, j + 1], uv[i + 1, j + 1], uv[i + 1, j]])
                items.append((float(zs.mean()), "quad", (poly, (cloth * shade).tolist())))

    out = RenderResult(image=img)
    for sh, sts in sails:
        for spec in sts:
            s_frac = spec.height_m / sh.luff_m
            dense = sh.surface(np.full(300, s_frac), np.linspace(0, 1, 300))
            duv, dz = project(cam, T_boat_cam, dense)
            base = np.array(STRIPE_BGR.get(spec.color, STRIPE_BGR["black"]), np.float32)
            color = np.clip(base + rng.uniform(-80, 80, 3) * style.stripe_jitter, 0, 255).tolist()
            th_all = []
            for k in range(len(dense) - 1):
                if dz[k] < 0.05 or dz[k + 1] < 0.05:
                    continue
                th = cam.fx * spec.width_m / dz[k]
                th_all.append(th)
                # Painted just after the cloth it lies on.
                items.append((float(dz[k]) - STRIPE_DEPTH_BIAS_M, "line",
                              (duv[k], duv[k + 1], color, max(1, int(round(th))))))

            tk = np.linspace(0, 1, n_keypoints)
            kp3 = sh.surface(np.full(n_keypoints, s_frac), tk)
            kuv, kz = project(cam, T_boat_cam, kp3)
            vis = (kz > 0.05) & (kuv[:, 0] >= 0) & (kuv[:, 0] < w) & (kuv[:, 1] >= 0) & (kuv[:, 1] < h)
            out.stripes.append(RenderedStripe(
                name=spec.name, keypoints_px=kuv, visible=vis, points_boat=kp3,
                truth=sh.truth(spec.height_m),
                thickness_px=float(np.median(th_all)) if th_all else 0.0,
            ))

    items.sort(key=lambda it: -it[0])
    for _, kind, pl in items:
        if kind == "quad":
            poly, col = pl
            if np.all(np.abs(poly) < 4 * max(w, h)):
                cv2.fillConvexPoly(img, np.round(poly * 16).astype(np.int32), col, lineType=cv2.LINE_AA, shift=4)
        else:
            p0, p1, col, th = pl
            cv2.line(img, tuple(np.round(p0 * 16).astype(int)), tuple(np.round(p1 * 16).astype(int)),
                     col, th, cv2.LINE_AA, shift=4)

    if jib is not None and style.draw_mast:
        # The forestay is the jib's luff: a thin wire along it, sag and all.
        wire = jib[0].surface(np.linspace(-0.02, 1.0, 60), np.zeros(60))
        luv, lz = project(cam, T_boat_cam, wire)
        for k in range(len(wire) - 1):
            if lz[k] > 0.05 and lz[k + 1] > 0.05:
                cv2.line(img, tuple(np.round(luv[k] * 16).astype(int)), tuple(np.round(luv[k + 1] * 16).astype(int)),
                         (55, 55, 55), max(1, int(round(cam.fx * 0.012 / lz[k]))), cv2.LINE_AA, shift=4)

    if style.draw_mast:
        # The boom, straight from the gooseneck through the clew, then the
        # mast just forward of the luff, so the mast occludes the luff ends of
        # the stripes the way a real one does.
        boom = np.stack([shape.boom_point(d) for d in np.linspace(0, shape.boom_length_m, 60)])
        mz = np.linspace(-0.5, shape.luff_m * 1.05, 60)
        mdx, mdy = shape.luff_offset(np.clip(mz / shape.luff_m, 0, 1))
        mast = np.stack([mdx - MAST_FWD_OF_LUFF_M, mdy, mz], 1)
        for line, width_m, col in ((boom, 2 * BOOM_RADIUS_M, (60, 60, 60)),
                                   (mast, 2 * MAST_RADIUS_M, (70, 70, 75))):
            luv, lz = project(cam, T_boat_cam, line)
            for k in range(len(line) - 1):
                if lz[k] < 0.05 or lz[k + 1] < 0.05:
                    continue
                th = max(1, int(round(cam.fx * width_m / lz[k])))
                if th > 4 * max(w, h):
                    continue
                cv2.line(img, tuple(np.round(luv[k] * 16).astype(int)),
                         tuple(np.round(luv[k + 1] * 16).astype(int)), col, th, cv2.LINE_AA, shift=4)

    if boom_target is not None and boom_target.enabled and style.draw_mast:
        _draw_band(img, cam, T_boat_cam,
                   [shape.boom_point(d) for d in np.linspace(boom_target.distance_m - boom_target.width_m / 2,
                                                             boom_target.distance_m + boom_target.width_m / 2, 4)],
                   2 * BOOM_RADIUS_M * 1.06, STRIPE_BGR.get(boom_target.color, STRIPE_BGR["orange"]))

    if mast_markers is not None and mast_markers.enabled and style.draw_mast:
        _draw_mast_markers(img, shape, cam, T_boat_cam, mast_markers,
                           T_boat_cam[:3, 3] if face_toward is None else np.asarray(face_toward, float))

    if style.blur:
        img = cv2.GaussianBlur(img, (style.blur, style.blur), 0)
    img += rng.normal(0, style.noise_sigma, img.shape).astype(np.float32)
    out.image = np.clip(img, 0, 255).astype(np.uint8)
    return out


STRIPE_DEPTH_BIAS_M = 0.2  # draw a stripe after cloth up to this much nearer than it
MAST_FWD_OF_LUFF_M = 0.06  # mast axis sits this far forward of the luff
MAST_RADIUS_M = 0.045
BOOM_RADIUS_M = 0.035


def _draw_band(img, cam, T, pts, diameter_m: float, col) -> None:
    """Tape round a spar: a short thick segment along the spar's axis."""
    pts = np.asarray(pts, float)
    uv, z = project(cam, T, pts)
    if np.any(z < 0.05):
        return
    th = max(1, int(round(cam.fx * diameter_m / z.mean())))
    for k in range(len(pts) - 1):
        cv2.line(img, tuple(np.round(uv[k] * 16).astype(int)), tuple(np.round(uv[k + 1] * 16).astype(int)),
                 col, th, cv2.LINE_8, shift=4)


def mast_axis_point(shape: SailShape, z: float) -> np.ndarray:
    dx, dy = shape.luff_offset(np.clip(z / shape.luff_m, 0, 1))
    return np.array([float(dx) - MAST_FWD_OF_LUFF_M, float(dy), z])


def _draw_mast_markers(img, shape, cam, T, spec, face_toward) -> None:
    from .detect import COLOR_RANGES  # noqa: F401  (colour names are shared)

    if spec.kind == "band":
        col = STRIPE_BGR.get(spec.color, (30, 205, 225))
        for m in spec.markers:
            zs = np.linspace(m.height_m - spec.width_m / 2, m.height_m + spec.width_m / 2, 4)
            pts = np.stack([mast_axis_point(shape, z) for z in zs])
            uv, z = project(cam, T, pts)
            if np.any(z < 0.05):
                continue
            # Slightly wider than the mast, as tape on its surface would be.
            th = max(1, int(round(cam.fx * 2 * spec.mast_radius_m * 1.06 / z.mean())))
            for k in range(len(pts) - 1):
                cv2.line(img, tuple(np.round(uv[k] * 16).astype(int)), tuple(np.round(uv[k + 1] * 16).astype(int)),
                         col, th, cv2.LINE_8, shift=4)
        return

    from .mast import ARUCO_DICTS

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[spec.dictionary])
    px = 200
    border = px // 6
    for m in spec.markers:
        axis = mast_axis_point(shape, m.height_m)
        out = face_toward - axis
        out_h = np.array([out[0], out[1], 0.0])
        out_h /= np.linalg.norm(out_h) + 1e-12
        centre = axis + spec.mast_radius_m * out_h
        n = face_toward - centre
        n /= np.linalg.norm(n)
        right = np.cross(np.array([0.0, 0.0, 1.0]), n)
        right /= np.linalg.norm(right)
        up = np.cross(n, right)
        h = spec.size_m / 2 * (px + 2 * border) / px  # white quiet zone around the code
        quad = np.stack([centre + h * (-right + up), centre + h * (right + up),
                         centre + h * (right - up), centre + h * (-right - up)])
        uv, z = project(cam, T, quad)
        if np.any(z < 0.05):
            continue
        tile = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(dictionary, m.id, px),
                                  border, border, border, border, cv2.BORDER_CONSTANT, value=255)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR).astype(np.float32)
        s = tile.shape[0]
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), uv.astype(np.float32))
        warped = cv2.warpPerspective(tile, H, (img.shape[1], img.shape[0]), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.ones((s, s), np.float32), H, (img.shape[1], img.shape[0]))
        img[:] = img * (1 - mask[..., None]) + warped * mask[..., None]


def default_camera(width: int = 1280, height: int = 960, hfov_deg: float = 100.0) -> CameraModel:
    return CameraModel.guess("sailcam", width, height, hfov_deg=hfov_deg)


def default_target(shape: SailShape) -> np.ndarray:
    """Where the deck cameras aim: low enough to keep the head and the outer
    boom both in a 100 degree frame, so one camera sees stripes and boom angle."""
    f, lw = shape.foot_chord_m, shape.leeward
    return np.array([0.5 * f, 0.3125 * f * lw, 0.2 * shape.luff_m])


def default_mono_pose(shape: SailShape) -> np.ndarray:
    """A VSPARS-like camera: on deck near the mast, looking up at the sail."""
    from .model import look_at

    f, lw = shape.foot_chord_m, shape.leeward
    eye = np.array([0.15 * f, -0.55 * f * lw, -0.5])  # windward deck, below the boom
    target = default_target(shape)
    return look_at(eye, target, up=(1.0, 0.0, 0.0))


def default_stereo_poses(shape: SailShape, baseline_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Two deck cameras either side of the mono position, looking at the same point.

    The baseline runs across the boat (along y). A baseline along the boom is
    the worst choice: the stripes also run along the boom, so the epipolar
    lines run along the stripes and the depth along them is barely observable.
    """
    from .model import look_at

    f, lw = shape.foot_chord_m, shape.leeward
    target = default_target(shape)
    centre = np.array([0.15 * f, -0.55 * f * lw, -0.5])
    off = np.array([0.0, baseline_m / 2, 0.0])
    return (look_at(centre - off, target, up=(1.0, 0.0, 0.0)),
            look_at(centre + off, target, up=(1.0, 0.0, 0.0)))


JIB_EYE = (-2.5, -1.3, -0.5)  # windward foredeck, at the rail
JIB_TARGET = (-1.0, 1.5, 3.0)


def default_jib_pose(jib: SailShape) -> np.ndarray:
    """A deck camera for the jib: on the windward foredeck, facing up and aft.

    One camera per sail, as on racing boats: a camera aft in the cockpit could
    frame both sails, but it looks along the stripes and foreshortens them,
    and from beside the mast the mast itself cuts across the jib's stripes.
    From here the jib is in clear view and the main shows through the slot.
    """
    from .model import look_at

    lw = jib.leeward
    return look_at(np.array(JIB_EYE) * [1, lw, 1], np.array(JIB_TARGET) * [1, lw, 1], up=(-1.0, 0.0, 0.0))


def default_jib_stereo_poses(jib: SailShape, baseline_m: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Two jib cameras, baseline across the boat, like the main's pair."""
    from .model import look_at

    lw = jib.leeward
    eye = np.array(JIB_EYE) * [1, lw, 1]
    target = np.array(JIB_TARGET) * [1, lw, 1]
    off = np.array([0.0, baseline_m / 2, 0.0])
    return (look_at(eye - off, target, up=(-1.0, 0.0, 0.0)), look_at(eye + off, target, up=(-1.0, 0.0, 0.0)))
