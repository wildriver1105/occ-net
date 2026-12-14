"""Conservative one-to-one association in true bearing and horizontal range."""

import numpy as np

from ..route.navigation import Unavailable, delta
from .calibration import measure


def bearing(ne):
    return float(np.degrees(np.arctan2(ne[1], ne[0])) % 360)


def associate(view, marks, detections, t):
    """Accept only mutually unique best pairs, leaving ambiguous rows unmatched."""
    rows = {}
    costs = np.full((len(marks), len(detections)), np.inf)
    pairs = {}
    for i, (name, mark) in enumerate(marks.items()):
        uv = view.marker(mark.lat, mark.lon, mark.height)
        if not np.isfinite(uv).all():
            continue
        row = rows[name] = dict(
            predicted=uv.tolist(), source="network", status="not_detected"
        )
        for j, hit in enumerate(detections):
            if hit.kind != mark.kind:
                continue
            try:
                sample = measure(view, mark, hit.pixel, t)
            except Unavailable as exc:
                row["status"] = str(exc)
                continue
            chart = bearing(sample.chart)
            observed = bearing(sample.measured)
            diff = delta(observed, chart)
            distance = np.linalg.norm(sample.chart)
            dr = np.linalg.norm(sample.measured) * view.range_scale - distance
            # Allow for small heading/position biases without snapping a ray to the chart.
            angle_limit = min(
                12.0, 4 + np.degrees(np.arctan2(4 + mark.accuracy, distance))
            )
            range_limit = min(16.0, 5 + 0.1 * distance + sample.sigma)
            if abs(diff) > angle_limit or abs(dr) > range_limit:
                row["status"] = "outside_gate"
                continue
            costs[i, j] = np.hypot(diff / angle_limit, dr / range_limit) + 0.25 * (
                1 - hit.score
            )
            pairs[i, j] = dict(
                observed_bearing_deg=observed,
                chart_bearing_deg=chart,
                bearing_error_deg=float(diff),
                range_delta_m=float(dr),
            )
    matches = {}
    for i, name in enumerate(marks):
        if not np.isfinite(costs[i]).any():
            continue
        j = int(costs[i].argmin())
        best = costs[i, j]
        row = rows[name]
        if best > 1:
            row["status"] = "outside_gate"
        elif (
            np.count_nonzero(costs[i] <= best + 0.22) > 1
            or np.count_nonzero(costs[:, j] <= best + 0.22) > 1
        ):
            row["status"] = "ambiguous"
        else:
            row.update(pairs[i, j], association_cost=float(best), status="matched")
            matches[name] = (detections[j].pixel, detections[j].score)
    return rows, matches
