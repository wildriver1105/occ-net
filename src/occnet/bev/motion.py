"""Per-exposure residuals. Never modify the stored rig or the vessel attitude."""

from bisect import bisect_left
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry import FISHEYE
from ..route.navigation import Unavailable
from ..route.projection import rotation


def bracket(timeline, key, t, gap):
    stamps = timeline.times.get(key, [])
    i = bisect_left(stamps, t)
    if i == len(stamps) or i == 0 and stamps[0] != t:
        raise Unavailable("missing")
    if (
        stamps[i] == t
        and i + 1 < len(stamps)
        and (not i or stamps[i] - stamps[i - 1] > gap)
    ):
        i += 1
    if not i or stamps[i] - stamps[i - 1] > gap:
        raise Unavailable("gap")
    return stamps[i - 1], stamps[i]


def reading(timeline, key, t, limit, rate):
    a, b = bracket(timeline, key, t, min(0.4, timeline.cfg.attitude_gap_s or 0.4))
    first, last = (np.asarray(timeline.samples[key][x], float) for x in (a, b))
    if not np.isfinite([first, last]).all() or np.max(np.abs([first, last])) > limit:
        raise Unavailable("invalid")
    if np.linalg.norm(last - first) > rate * (b - a) + 0.05:
        raise Unavailable("jump")
    return first + (last - first) * ((t - a) / (b - a))


def gnss_heave(timeline, t, vessel):
    """Remove rotational lever arm, then subtract a trailing local height baseline."""
    # Limit observation age and sampling interval even for survey-grade fixes.
    a, b = bracket(timeline, "altitude", t, 1.2)
    times = timeline.times["altitude"]
    start = bisect_left(times, t - 10)
    stamps = times[start : bisect_left(times, b) + 1]
    if len(stamps) < 9 or a - stamps[0] < 7.5:
        raise Unavailable("warming")
    if np.max(np.diff(stamps)) > 1.2:
        raise Unavailable("gap")
    levels = []
    for stamp in stamps:
        alt, fix, hdop = timeline.samples["altitude"][stamp]
        if alt is None or fix not in (
            "RTK fixed",
            "RTK float",
            "Precise",
            "DGNSS",
            "GNSS fix",
        ):
            raise Unavailable("quality")
        if fix != "RTK fixed" and (
            vessel.heave_mode != "gnss" or hdop is None or not 0 < hdop <= 1.5
        ):
            raise Unavailable("quality")
        if hdop is not None and not 0 < hdop <= 1.5:
            raise Unavailable("quality")
        # Z is down, GNSS altitude is up. The absolute altitude datum cancels.
        pitch = timeline.interpolate("pitch", stamp)
        roll = timeline.interpolate("roll", stamp)
        levels.append(alt + float((rotation(0, pitch, roll) @ vessel.gnss_frd_m)[2]))
    diff = np.diff(levels)
    if np.any(abs(diff) > 2.5 * np.diff(stamps) + 0.12):
        raise Unavailable("jump")
    if len({timeline.samples["altitude"][s][1] for s in stamps}) > 1:
        raise Unavailable("quality")
    baseline = np.median(np.interp(np.linspace(stamps[0], a, 40), stamps, levels))
    value = float(np.interp(t, stamps, levels) - baseline)
    if abs(value) > 2.5:
        raise Unavailable("range")
    return value


def heave(timeline, t, vessel):
    mode = vessel.heave_mode
    if mode == "off":
        return dict(source="off", up_m=None)
    try:
        if (
            mode == "direct"
            or mode == "auto"
            and timeline.times.get("heave", [math.inf])[0] <= t
        ):
            return dict(
                source="direct", up_m=float(reading(timeline, "heave", t, 3, 4))
            )
        return dict(source="gnss", up_m=gnss_heave(timeline, t, vessel))
    except Unavailable as exc:
        return dict(source="unavailable", up_m=None, reason=str(exc))


def horizon(view, image):
    """Fit camera pitch and roll under an explicitly fixed local yaw.

    Search angular columns around the predicted horizon, through the actual lens.
    Fit a plane to rays, not a straight line in distorted image pixels.
    """
    cam = view.cam
    bearing = math.atan2(view.basis[1, 2], view.basis[0, 2])
    span = math.radians(min(55, cam.hfov_deg * 0.41))
    if span < 0.17:
        raise Unavailable("narrow_view")
    az = bearing + np.linspace(-span, span, 81)
    down = np.tan(np.deg2rad(np.linspace(-6, 6, 121)))
    grid = np.empty((len(down), len(az), 3))
    grid[:, :, 0] = np.cos(az)
    grid[:, :, 1] = np.sin(az)
    grid[:, :, 2] = down[:, None]
    rays = grid @ view.basis
    project = cv2.fisheye.projectPoints if cam.model == FISHEYE else cv2.projectPoints
    uv = project(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)[
        0
    ].reshape(*grid.shape[:2], 2)
    valid = (
        (rays[:, :, 2] > 0.1)
        & (uv >= 1).all(2)
        & (uv < [cam.width - 2, cam.height - 2]).all(2)
    )
    strip = cv2.remap(image, uv.astype(np.float32), None, cv2.INTER_LINEAR)
    lum = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(float)
    # Prefer bright sky above darker water. Competing edges, occlusions and
    # broken support across the field must not steer the correction.
    score = lum[:-6] - lum[6:]
    support = np.logical_and.reduce([valid[i : i + len(score)] for i in range(7)])
    score[~support] = -1
    peak = score.argmax(axis=0)
    columns = np.arange(len(az))
    contrast = score[peak, columns]
    far = np.abs(np.arange(len(score))[:, None] - peak) > 9
    rival = np.where(far, score, 0).max(axis=0)
    good = (
        (contrast >= 24)
        & (rival < contrast * 0.65)
        & (peak >= 6)
        & (peak < len(score) - 6)
    )
    if good.sum() < 50:
        raise Unavailable("weak_horizon")
    # Sub-bin interpolation using a local gradient centroid.
    idx = peak[good][None, :] + np.arange(-5, 6)[:, None]
    weights = score[idx, columns[good]].clip(min=0)
    slope = (down[idx + 3] * weights).sum(0) / weights.sum(0)
    x = np.column_stack([np.cos(az[good]), np.sin(az[good])])
    # Deterministic robust fit using well separated pairs.
    left, right = np.triu_indices(len(x), k=len(x) // 2)
    det = x[left, 0] * x[right, 1] - x[left, 1] * x[right, 0]
    params = np.stack(
        [
            (slope[left] * x[right, 1] - slope[right] * x[left, 1]) / det,
            (x[left, 0] * slope[right] - x[right, 0] * slope[left]) / det,
        ]
    )
    residual = np.abs(x @ params - slope[:, None])
    votes = residual < math.tan(math.radians(0.22))
    keep = votes[:, votes.sum(0).argmax()]
    if keep.sum() < max(47, 0.8 * len(x)) or np.ptp(az[good][keep]) < span * 1.5:
        raise Unavailable("ambiguous_horizon")
    fit = np.linalg.lstsq(x[keep], slope[keep], rcond=None)[0]
    normal = np.array([-fit[0], -fit[1], 1.0])
    normal /= np.linalg.norm(normal)
    # At true level the gravity vector in the observed lens frame must
    # equal the fitted normal expressed in the nominal lens frame.
    # Solve n_obs = n_nom @ Ry(pitch) @ Rx(roll). Yaw is unobservable.
    frd = view.basis[:, [2, 0, 1]]
    x0, y0, z0 = frd[2]
    x1, y1, z1 = normal @ frd
    radius = math.hypot(x0, z0)
    if z0 < 0.4 or abs(x1) >= radius:
        raise Unavailable("steep_view")
    pitch = math.atan2(x0, z0) - math.asin(x1 / radius)
    roll = math.atan2(y1, z1) - math.atan2(
        y0, x0 * math.sin(pitch) + z0 * math.cos(pitch)
    )
    if math.hypot(pitch, roll) > math.radians(4):
        raise Unavailable("angle_limit")
    return rotation(0, math.degrees(pitch), math.degrees(roll)), int(keep.sum())


class Motion:
    def __init__(self):
        self.previous = {}

    def correction(self, name, cam, view, frame, timeline):
        mode = cam.flex_mode
        key = "mast/" + name
        if mode == "off":
            return np.eye(3), dict(source="off")
        try:
            if (
                mode == "direct"
                or mode == "auto"
                and timeline.times.get(key, [math.inf])[0] <= frame.time
            ):
                self.previous.pop(name, None)
                return rotation(*reading(timeline, key, frame.time, 8, 35)), dict(
                    source="direct"
                )
            matrix, count = horizon(view, frame.image)
            prior = self.previous.get(name)
            self.previous[name] = (frame.time, matrix)
            if prior is None or not 0 < frame.time - prior[0] <= 0.55:
                return np.eye(3), dict(source="unavailable", reason="confirming")
            delta = Rotation.from_matrix(prior[1].T @ matrix).magnitude()
            if math.degrees(delta) > 0.25 + 10 * (frame.time - prior[0]):
                raise Unavailable("angle_jump")
            return matrix, dict(source="horizon", inliers=count)
        except Unavailable as exc:
            self.previous.pop(name, None)
            return np.eye(3), dict(source="unavailable", reason=str(exc))

    def apply(self, frame, timeline, pose, view, cam, lift):
        """Apply a local FRD residual before measuring contacts or levelling."""
        flex, report = self.correction(frame.camera, cam, view, frame, timeline)
        nominal = view.basis[:, [2, 0, 1]]
        view.basis = (nominal @ flex)[:, [1, 2, 0]]
        displacement = np.zeros(3)
        if cam.pivot_frd_m is not None:
            mount = rotation(cam.yaw_deg, cam.pitch_deg, cam.roll_deg)
            arm = np.subtract(cam.position_frd_m, cam.pivot_frd_m)
            displacement = (mount @ flex @ mount.T - np.eye(3)) @ arm
            view.eye += rotation(pose.heading, pose.pitch, pose.roll) @ displacement
        view.eye[2] -= lift["up_m"] or 0
        if view.eye[2] >= 0:
            raise Unavailable("camera_below_plane")
        report.update(
            delta_ypr_deg=Rotation.from_matrix(flex)
            .as_euler("ZYX", degrees=True)
            .tolist(),
            shift_frd_m=displacement.tolist(),
        )
        return report
