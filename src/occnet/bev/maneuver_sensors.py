"""Assemble read-only manoeuvre inputs at the camera timestamp."""

import math

import numpy as np

from ..route.navigation import Unavailable, delta
from ..sail.calibrate import true_wind
from .maneuver import KNOT, MotionInput, unit
from .reef_trial import channel, read


def vector(timeline, key, t):
    speed, angle, _, ref = channel(timeline, key, t)
    if speed is None or angle is None or not 0 <= angle <= 360 or not 0 <= speed <= 60:
        raise Unavailable("invalid_" + key)
    if ref == "Magnetic":
        variation = timeline.cfg.variation_deg
        if variation is None:
            variation = timeline.held("variation", t, timeline.cfg.variation_ttl_s)
        angle += variation
    elif ref != "True":
        raise Unavailable("invalid_" + key)
    return speed, angle % 360


def at_exposure(timeline, t, heading, limits):
    stw, _ = read(timeline, "stw", t, 60)
    try:
        rot, _, _ = channel(timeline, "rot", t, 0.5)
        if rot is None:
            raise Unavailable("invalid_rot")
        yaw_rate = rot / 60
    except Unavailable as exc:
        if str(exc) != "missing_rot":
            raise
        try:
            yaw_rate = delta(heading, timeline.interpolate("heading", t - 0.3)) / 0.3
        except Unavailable as error:
            raise Unavailable("missing_rot") from error

    try:
        speed, angle, _ = channel(timeline, "wind/True(water)", t)
        apparent = False
    except Unavailable as exc:
        if str(exc) != "missing_wind/True(water)":
            raise
        speed, angle, _ = channel(timeline, "wind/Apparent", t)
        apparent = True
    if (
        angle is None
        or not -180 <= angle <= 360
        or speed is None
        or not 0 <= speed <= 150
    ):
        raise Unavailable("invalid_wind")
    if apparent:
        angle, speed = true_wind(angle, speed, stw)
    wind_from = (heading + angle) % 360
    try:
        current, toward = vector(timeline, "current", t)
        source = "current"
    except Unavailable as exc:
        if str(exc) != "missing_current":
            raise
        # Infer set from residual velocity. Subtract estimated leeway so
        # that projecting the wind in the rollout cannot count it twice.
        sog, cog = vector(timeline, "cogsog", t)
        if sog < 0.5:
            raise Unavailable("invalid_cogsog")
        right = unit(math.radians(heading + 90))
        drift = -limits.windage * speed * unit(math.radians(wind_from))
        residual = (
            sog * unit(math.radians(cog))
            - stw * unit(math.radians(heading))
            - right * (right @ drift)
        )
        current = float(np.linalg.norm(residual))
        toward = math.degrees(math.atan2(residual[1], residual[0])) % 360
        source = "estimated"
    try:
        return MotionInput(
            limits, stw * KNOT, yaw_rate, speed, wind_from, current, toward, source
        )
    except ValueError as exc:
        raise Unavailable("invalid_motion") from exc
