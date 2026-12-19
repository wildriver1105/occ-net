"""Project the ordered navigation plan independently of visual water candidates."""

import cv2
import numpy as np

from ..route.navigation import Unavailable


def plan_mask(view, route, reference, hidden=None):
    """Return a raster in the source lens so levelling uses the identical warp."""
    mask = np.zeros((view.cam.height, view.cam.width), np.uint8)
    if route is None:
        return mask, dict(status="no_plan")
    try:
        leg, xte, distance, paths = view.plan(
            route, ahead_m=min(150, view.limit), reference_ne=reference
        )
    except Unavailable as exc:
        return mask, dict(status=str(exc))
    width = max(2, round(view.cam.width / 180))
    for path in paths:
        cv2.polylines(mask, [path], False, 255, width, cv2.LINE_AA)
    if hidden is not None:
        mask[
            cv2.resize(
                hidden.astype(np.uint8),
                mask.shape[::-1],
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        ] = 0
    return mask, dict(
        status="projected" if mask.any() else "out_of_view",
        leg=leg,
        xte_m=xte,
        distance_m=distance,
    )


def overlay(image, mask):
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
    image[border] = (72, 40, 7)
    image[ys, xs] = (255, 194, 88)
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
