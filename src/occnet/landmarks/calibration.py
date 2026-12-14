"""Estimate transient GNSS translation and optical range scale independently."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..route.navigation import Unavailable, ecef


@dataclass
class Sample:
    t: float
    name: str
    measured: np.ndarray  # unscaled horizontal ray from the camera, metres
    chart: np.ndarray  # chart point relative to the raw camera position
    sigma: float
    origin: np.ndarray
    lever: tuple = (0.0, 0.0)  # horizontal GNSS-to-camera offset before yaw correction


def measure(view, mark, point, t):
    rise = -mark.height - view.eye[2]
    rays = (
        view.rays(point + np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]]))
        @ view.basis.T
    )
    if not np.isfinite(rays).all() or np.any(rays[:, 2] * rise <= 0):
        raise Unavailable("unstable_horizon")
    vectors = rise * rays[:, :2] / rays[:, 2, None]
    scaled = vectors * view.range_scale
    sensitivity = float(np.linalg.norm(scaled[1:] - scaled[0], axis=1).max())
    distance = np.linalg.norm(scaled[0])
    if sensitivity > 3 or distance > view.limit or distance < 5:
        raise Unavailable("unstable_range")
    check = view.project(np.array([[*(scaled[0] + view.eye[:2]), -mark.height]]))[0]
    if not np.isfinite(check).all() or np.linalg.norm(check - point) > 1:
        raise Unavailable("invalid_lens_ray")
    chart = view.local.ne(ecef([mark.lat, mark.lon])) - view.eye[:2]
    if np.linalg.norm(chart - scaled[0]) > 10 + 0.12 * distance:
        raise Unavailable("position_outlier")
    return Sample(
        t,
        mark.name,
        vectors[0],
        chart,
        np.hypot(mark.accuracy, sensitivity),
        view.local.origin,
        tuple(view.eye[:2]),
    )


def rotated(ne, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return ne @ np.array([[c, s], [-s, c]])


def relative(measured, chart, lever, x):
    """Rotate the camera ray and GNSS lever arm together about the antenna."""
    angle = x[3] if len(x) == 4 else 0.0
    return rotated(measured * x[2], angle), chart - x[:2] + lever - rotated(
        lever, angle
    )


def geometry(samples, params):
    return relative(
        np.array([s.measured for s in samples]),
        np.array([s.chart for s in samples]),
        np.array([s.lever for s in samples]),
        params,
    )


def errors(samples, params):
    measured, chart = geometry(samples, params)
    return (
        np.linalg.norm(measured - chart, axis=1),
        np.abs(np.linalg.norm(measured, axis=1) - np.linalg.norm(chart, axis=1)),
    )


def angular_errors(samples, params):
    measured, chart = geometry(samples, params)
    cross = measured[:, 0] * chart[:, 1] - measured[:, 1] * chart[:, 0]
    return np.abs(np.degrees(np.arctan2(cross, (measured * chart).sum(axis=1))))


def fit(samples, current, baseline):
    """Train on earlier frames only. Never drop a difficult validation observation."""
    split = samples[-1].t - 2
    train = [s for s in samples if s.t < split]
    test = [s for s in samples if s.t >= split]
    ids = {s.name for s in train}
    if len(ids) < 2 or len({s.t for s in train}) < 4 or len({s.t for s in test}) < 3:
        return dict(status="insufficient_support")
    if any(
        sum(s.name == name for s in group) < 3
        for group in (train, test)
        for name in ids
    ):
        return dict(status="incomplete_tracks")
    baseline_m = np.linalg.norm(test[-1].origin - train[0].origin)
    if baseline_m < 3:
        return dict(status="insufficient_motion")
    vectors = np.array([s.measured for s in train])
    chart = np.array([s.chart for s in train])
    lengths = np.linalg.norm(chart, axis=1, keepdims=True)
    if np.any(lengths < 5):
        return dict(status="poor_geometry")
    unit = chart / lengths
    # Require separation between different landmarks, not just vessel motion.
    bearings = np.array(
        [unit[[s.name == name for s in train]].mean(axis=0) for name in ids]
    )
    if (
        np.linalg.norm(np.ptp(bearings, axis=0)) < 0.25
        or np.linalg.norm(vectors - vectors.mean(axis=0), axis=1).mean() < 7
    ):
        return dict(status="poor_geometry")
    sigma = np.maximum(0.25, [s.sigma for s in train])

    lever = np.array([s.lever for s in train])
    joint = len(current) == 4
    # Two unknown correspondences can fit a similarity transform exactly.
    # Require a third independent anchor for an effective yaw update.
    if joint and (len(ids) < 3 or np.linalg.norm(np.ptp(bearings, axis=0)) < 0.45):
        return dict(status="insufficient_heading_geometry")

    def residual(x):
        rays, expected = relative(vectors, chart, lever, x)
        if not joint:
            return ((rays - expected) / sigma[:, None]).ravel()
        unit = rays / np.maximum(1.0e-6, np.linalg.norm(rays, axis=1, keepdims=True))
        diff = rays - expected
        radial = (diff * unit).sum(axis=1) / sigma
        across = (diff[:, 0] * unit[:, 1] - diff[:, 1] * unit[:, 0]) / np.maximum(
            0.35, sigma * 0.65
        )
        return np.r_[radial, across]

    result = least_squares(residual, current, loss="soft_l1")
    target = result.x
    if joint and result.success and abs(target[3]) < 0.25:
        # Subpixel anchor jitter alone can resemble a small turn. Refit the
        # translation and scale with zero yaw rather than baking it into heading.
        result = least_squares(
            lambda p: residual(np.r_[p, 0.0]), current[:3], loss="soft_l1"
        )
        target = np.r_[result.x, 0.0]
    if (
        not result.success
        or not np.isfinite(target).all()
        or np.linalg.norm(target[:2]) > 8
        or (joint and abs(target[3]) > 4)
        or abs(target[2] - baseline) > 0.12
        or not 0.75 <= target[2] <= 1.25
    ):
        return dict(status="outside_limits")
    # Limit the applied step as well as the total change from installation settings.
    step = target - current
    trial = current + step / max(
        1.0,
        np.linalg.norm(step[:2]),
        abs(step[2]) / 0.02,
        abs(step[3]) / 0.8 if joint else 0,
    )
    before, radial = errors(test, current)
    after, radial_after = errors(test, trial)
    full, _ = errors(test, target)
    report = dict(
        status="rejected",
        ids=sorted(ids),
        train=len(train),
        validation=len(test),
        baseline_m=float(baseline_m),
        proposal=target.tolist(),
        before_m=float(np.median(before)),
        after_m=float(np.median(after)),
        range_before_m=float(np.median(radial)),
        range_after_m=float(np.median(radial_after)),
    )
    if joint:
        old = np.median(angular_errors(test, current))
        new = np.median(angular_errors(test, trial))
        report.update(bearing_before_deg=float(old), bearing_after_deg=float(new))
        # A consistent existing solution may remain valid even if a trial is worse.
    # A wrong association must not be hidden by the other targets.
    worse = False
    for name in sorted({s.name for s in test}):
        idx = [i for i, s in enumerate(test) if s.name == name]
        uncertainty = np.array([test[i].sigma for i in idx])
        if np.percentile(full[idx] / np.maximum(0.4, uncertainty), 90) > 2.5:
            report["status"] = "inconsistent_landmark"
            return report
        if np.median(after[idx]) > np.median(before[idx]) + 0.1:
            worse = True
    if worse:
        return report
    if (
        np.linalg.norm(step[:2]) < 0.4
        and abs(step[2]) < 0.01
        and (not joint or (abs(step[3]) < 0.4 and old < 0.5))
        and np.median(before) < 1.0
    ):
        report.update(status="stable")
    elif (
        np.median(after) + 0.05 < np.median(before)
        and (not joint or new <= old + 0.03)
        and np.median(radial_after) <= np.median(radial) + 0.02
        and np.percentile(after, 95) <= np.percentile(before, 95)
    ):
        report.update(status="accepted", next=trial.tolist())
    return report
