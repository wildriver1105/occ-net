"""Project the ordered navigation plan independently of visual water candidates."""

import cv2
import numpy as np

from ..route.navigation import Unavailable
from .destination import cross_sections, paint_band


def plan_mask(view, route, reference, hidden=None, *, image=None, beam=None):
    """Return a raster in the source lens so levelling uses the identical warp."""
    mask = np.zeros((view.cam.height, view.cam.width), np.uint8)
    if route is None:
        return mask, dict(status="no_plan")
    runs = []
    try:
        leg, xte, distance, _ = view.plan(
            route, ahead_m=min(150, view.limit), reference_ne=reference, visible_ne=runs
        )
    except Unavailable as exc:
        return mask, dict(status=str(exc))
    width = max(2, round(view.cam.width / 180))
    prior = image.copy() if image is not None and hidden is not None else None
    for run in runs:
        center = view.project(np.column_stack([run, np.zeros(len(run))]))
        cv2.polylines(
            mask,
            [np.rint(center * 256).astype(np.int32)],
            False,
            255,
            width,
            cv2.LINE_AA,
            shift=8,
        )
        if image is not None and beam:
            edges = cross_sections(view, run, beam / 2)
            visible = np.flatnonzero(np.isfinite(edges).all(axis=(0, 2)))
            for indices in np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1):
                if len(indices) > 1:
                    paint_band(image, edges[:, indices])
    if hidden is not None:
        occluded = (
            cv2.resize(
                hidden.astype(np.uint8),
                mask.shape[::-1],
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        mask[occluded] = 0
        if prior is not None:
            image[occluded] = prior[occluded]
    return mask, dict(
        status="projected" if mask.any() else "out_of_view",
        leg=leg,
        xte_m=xte,
        distance_m=distance,
    )


def overlay(image, mask, color=(174, 69, 255)):
    """Reward continuous visible length and central coverage, ignore tiny clips."""
    ys, xs = np.where(mask > 90)
    h, w = mask.shape
    if not len(xs):
        return 0.0
    spans = cv2.connectedComponentsWithStats((mask > 90).astype(np.uint8))[2][1:, 2:4]
    length = np.linalg.norm(spans, axis=1).max() / w
    if length < 0.025:
        return 0.0
    score = length * (1.0 - 0.8 * np.mean(np.abs(xs / w - 0.5)))
    border = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 70
    image[border] = (48, 14, 37)
    alpha = mask[ys, xs, None].astype(np.float32) / 255
    image[ys, xs] = image[ys, xs] * (1 - alpha) + np.array(color) * alpha
    return round(float(score), 4)


class CameraChoice:
    """Hold a usable view unless a challenger wins three consecutive slices."""

    def __init__(self):
        self.current = self.pending = None
        self.streak = 0

    def select(self, scores):
        valid = {k: v for k, v in scores.items() if v > 0}
        best = max(valid, key=valid.get, default=None)
        if self.current not in valid:
            self.current = best
        if best == self.current or valid[best] < 1.25 * valid[self.current]:
            self.pending = None
            self.streak = 0
        else:
            self.streak = self.streak + 1 if best == self.pending else 1
            self.pending = best
            if self.streak >= 3:
                self.current = best
                self.pending = None
                self.streak = 0
        return self.current
