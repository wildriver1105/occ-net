"""Water-contact hypotheses. All image coordinates use the 640 x 360 scene grid."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detour import risk_level
from .debris import Debris, GRID as GRID

BUOY, FLOAT, UNKNOWN = 5, 6, 7
KINDS = {BUOY: "buoy", FLOAT: "floating", UNKNOWN: "unknown"}
GAP = 0.45


@dataclass
class Candidate:
    kind: int
    box: tuple
    contact: tuple
    buoy: int | None = None
    # A point detector by itself provides no evidence of physical width.
    measured: bool = True
    support: np.ndarray | None = None
    wave_edge: bool = False


@dataclass
class Track:
    number: int
    kind: int
    time: float
    xyz: np.ndarray
    width: float | None
    error: float
    hits: int
    reliable: int
    box: tuple
    blocked: bool


def quality(gray, water):
    sample = gray[::4, ::4][water[::4, ::4]]
    if len(sample) < 100:
        return "little_water"
    if np.mean(sample < 22) > 0.5:
        return "dark"
    if np.mean(sample > 240) > 0.35 or np.mean(gray[::4, ::4] >= 245) > 0.33:
        return "glare"
    if float(np.std(sample)) < 8:
        return "low_contrast"
    detail = cv2.Laplacian(gray, cv2.CV_16S)[::4, ::4][water[::4, ::4]]
    if np.mean(np.abs(detail)) < 1.8:
        return "blur"
    return "ok"


def components(binary, kind, water):
    # Compact contrasted patches, plus broad rafts of contiguous colour.
    mask = cv2.morphologyEx(
        binary.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 5) if kind == FLOAT else (3, 3), np.uint8),
    )
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for k, (x, y, w, h, area) in enumerate(stats[1:n], 1):
        if area < 16 or w < 4 or h < 3 or area < 0.25 * w * h:
            continue
        if kind == UNKNOWN and (area < 36 or h < 4 or w > 220 or h > 90):
            continue
        x, y, w, h = map(int, (x, y, w, h))
        if y + h >= 358 or water[y + h : y + h + 4, x : x + w].mean() <= 0.45:
            continue
        roi = np.s_[y : y + h, x : x + w]
        support = (components[roi] == k) & binary[roi]
        result.append(
            Candidate(kind, (x, y, w, h), (x + w // 2, y + h - 1), support=support)
        )
    return result


def distinct_patch(patch, ycc, water):
    """Reject repetitive wave texture before associating a new water proposal."""
    x, y, w, h = patch.box
    roi = np.s_[max(0, y - 10) : y + h + 10, max(0, x - 10) : x + w + 10]
    background = water[roi].copy()
    top, left = min(y, 10), min(x, 10)
    background[top : top + h, left : left + w] = False
    if background.sum() < 32:
        return True
    surround = ycc[roi][background]
    pixels = ycc[y : y + h, x : x + w][patch.support].astype(float)
    if not len(pixels):
        return False
    delta = pixels - np.median(surround, axis=0)
    contrast = np.mean(abs(delta[:, 0]))
    chroma = np.linalg.norm(delta[:, 1:], axis=1)
    light = surround[:, 0]
    compact = patch.support.mean() > 0.65 and pixels[:, 0].std() < 12
    if patch.kind == FLOAT:
        # Green water also satisfies the green-channel test. A broken
        # trough with the local water colour needs independent contrast.
        if not compact and chroma.mean() < 12 and chroma.max() < 25:
            return contrast >= max(32, 2 * light.std())
        return contrast >= 14 or chroma.mean() >= 25 or chroma.max() >= 36
    # The high-pass operator also picks up both flanks of whitecaps.
    # Suppress a diffuse ridge only if its tones recur in nearby water.
    # Keep solid cores, colour outliers and isolated light/dark objects.
    if not compact and chroma.mean() < 14 and light.std() >= 12:
        lo, hi = np.percentile(light, [3, 97])
        outside = (pixels[:, 0] < lo - 8) | (pixels[:, 0] > hi + 8)
        if outside.mean() < 0.25:
            return False
    # A trough along a bright crest may still be a real contact. Preserve
    # tracking and collision checks, flag only the uncertain material.
    patch.wave_edge = bool(
        w >= 2 * h
        and chroma.mean() < 14
        and np.percentile(light, 95) >= 180
        and 75 < np.median(pixels[:, 0]) < 185
        and (not compact or light.std() > 30)
    )
    # Dark troughs amid bright ripples can pass the high-pass detector.
    # Preserve compact dark cores and distinct colours.
    return (
        light.std() < 19
        or chroma.mean() >= 22
        or compact
        or np.mean(pixels[:, 0] < np.percentile(light, 3) - 8) > 0.55
    )


def patches(small, water, visible):
    """Colour islands and compact achromatic outliers, independent of buoy logits."""
    y, cr, cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
    status = quality(y, water)
    if status == "dark":
        # Lift underexposed colour for tentative tracking only. Never use
        # enhanced brightness to clear the original visibility hold.
        white = float(np.percentile(y[::4, ::4], 99))
        if 50 < white < 160:
            small = cv2.convertScaleAbs(small, alpha=min(2.5, 240 / white))
            y, cr, cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
    # Compare with a local surround to discount warm sunsets and shadows.
    local = cv2.blur(cb, (45, 37))
    chroma = (cv2.subtract(local, cb) > 8) & (cb < 111) & (y > 34)
    chroma |= (cv2.absdiff(cr, cv2.blur(cr, (35, 31))) > 18) & (y > 34)
    # Reflected sky can be strongly warm but has little colour contrast
    # relative to neighbouring water. Require saturation or a strong colour edge.
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    vivid = (saturation > 174) | (cv2.absdiff(cr, cv2.blur(cr, (35, 31))) > 28)
    coloured = chroma & vivid & water & (y < 220)
    # Green patches can be much less saturated than bright red/orange floats.
    b, g, r = cv2.split(small)
    coloured |= (
        water & (cv2.subtract(g, np.maximum(b, r)) > 18) & (saturation > 72) & (y > 35)
    )
    result = components(coloured, FLOAT, water)
    # High-contrast compact objects may themselves interrupt the water mask.
    smooth = cv2.blur(y, (3, 3))
    contrast = cv2.absdiff(smooth, cv2.blur(smooth, (23, 23)))
    near = cv2.dilate(water.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    island = near & visible & (contrast > 36) & (smooth < 207)
    island &= (smooth < 63) | (saturation < 86)
    island &= cv2.dilate(coloured.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    result.extend(components(island, UNKNOWN, water))
    ycc = cv2.merge((y, cr, cb))
    return [p for p in result if distinct_patch(p, ycc, water)], status


def compact_float(response, x, y):
    """Resolve a small float near a point detection, including white buoys.

    Threshold against the local water rather than treating an arbitrary
    detector radius as physical size. Reject cropped and elongated glints.
    """
    x0, y0 = max(0, x - 9), max(0, y - 10)
    roi = response[y0 : y + 5, x0 : x + 10]
    _, _, stats, _ = cv2.connectedComponentsWithStats(roi)
    best = None
    for a, b, w, h, area in stats[1:]:
        a, b, w, h, area = map(int, (a, b, w, h, area))
        if not (
            2 <= w <= 12
            and 2 <= h <= 10
            and 0.5 <= w / h <= 3
            and area >= max(4, 0.5 * w * h)
        ):
            continue
        if a == 0 or b == 0 or a + w == roi.shape[1] or b + h == roi.shape[0]:
            continue
        box = (a + x0, b + y0, w, h)
        error = math.hypot(box[0] + w / 2 - x, box[1] + h - y)
        if error < 4 and (best is None or error < best[0]):
            best = (error, box)
    return best[1] if best else None


def proposals(image, maps, hidden, contacts):
    visible = ~hidden & (maps[:, :, 1] < 48) & (maps[:, :, 2] < 128)
    water = visible & (maps[:, :, 0] >= 220)
    found, status = patches(image, water, visible)
    buoys = []
    response = None
    for i, (x, y) in enumerate(contacts):
        if not (0 <= x < 640 and 0 <= y < 359 and visible[y, x]):
            continue
        if water[y : y + 7, max(0, x - 4) : x + 5].mean() < 0.45:
            continue
        # Fuse point detections with an independently measured footprint.
        matches = [
            (j, p)
            for j, p in enumerate(found)
            if p.box[0] - 3 <= x <= p.box[0] + p.box[2] + 3
            and p.box[1] - 3 <= y <= p.box[1] + p.box[3] + 5
        ]
        if matches:
            j, patch = min(matches, key=lambda pair: math.dist(pair[1].contact, (x, y)))
            found.pop(j)
            b = Candidate(BUOY, patch.box, (x, y), i)
        else:
            if response is None:
                grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                response = (
                    (cv2.subtract(grey, cv2.blur(grey, (13, 13))) > 28) & visible
                ).astype(np.uint8)
            # A tiny bright patch on the shoreline can persist across many
            # frames. Require water above it as well as below it before using
            # that patch as independent evidence of the buoy's width.
            surrounded = (
                y >= 6 and water[y - 6 : y - 2, max(0, x - 6) : x + 7].mean() >= 0.4
            )
            box = compact_float(response, x, y) if surrounded else None
            b = Candidate(BUOY, box or (x - 3, y - 3, 7, 7), (x, y), i, box is not None)
        buoys.append(b)
    found.sort(key=lambda p: p.box[2] * p.box[3], reverse=True)
    return buoys + found[:48], status


def measure(view, candidates):
    """Intersect the contact ray with the water. Return apparent transverse span.

    Reject grazing rays, range-limit violations and unstable lens inversions.
    Angular width is evaluated perpendicular to the sight line at contact range.
    """
    if not candidates:
        return []
    scale = np.array([view.cam.width / 640, view.cam.height / 360])
    points = []
    for c in candidates:
        u, v = c.contact
        x, _, w, _ = c.box
        points.append([(u, v), (u, v - 2), (u, v + 2), (x, v), (x + w, v)])
    pixels = np.array(points) * scale
    rays = (view.rays(pixels.reshape(-1, 2)) @ view.basis.T).reshape(-1, 5, 3)
    z = rays[:, :3, 2]
    horizontal = rays[:, :3, :2]
    delta = (
        -view.eye[2] * view.range_scale * horizontal / np.maximum(z[:, :, None], 1e-7)
    )
    distances = np.linalg.norm(delta, axis=2)
    ne = view.eye[:2] + delta[:, 0]
    back = view.project(np.column_stack([ne, np.zeros(len(ne))]))
    results = []
    for i, c in enumerate(candidates):
        d = float(distances[i, 0])
        if not (
            np.isfinite(rays[i]).all()
            and z[i].min() > 0
            and 0.15 < d <= min(view.limit, 120)
            and np.linalg.norm(back[i] - pixels[i, 0]) <= 1
        ):
            continue
        error = float(np.max(np.abs(distances[i] - d)))
        if error > min(12, 0.35 * d):
            continue
        width = None
        if c.measured:
            axis = delta[i, 0] / d
            transverse = np.array([-axis[1], axis[0]])
            side = rays[i, 3:, :2]
            depths = side @ axis
            if depths.min() <= 0 or x == 0 or x + w >= 640:
                # Cropped widths are lower bounds, not measured full spans.
                width = None
            else:
                width = float(abs(np.diff(d * (side @ transverse) / depths)[0]))
            if width is not None and not np.isfinite(width):
                continue
        xyz = view.local.origin + ne[i] @ view.local.axes
        results.append((c, xyz, d, error, width))
    return results


def associate(tracks, observations, now):
    if not tracks or not observations:
        return {}
    distances = np.linalg.norm(
        np.array([t.xyz for t in tracks])[:, None]
        - np.array([o[1] for o in observations]),
        axis=2,
    )
    cost = np.full_like(distances, 1e6)
    for i, t in enumerate(tracks):
        for j, (c, _, _, error, width) in enumerate(observations):
            if t.kind != c.kind:
                continue
            if width and t.width and max(width, t.width) > 3 * min(width, t.width):
                continue
            gate = (
                0.18
                + 2 * (now - t.time)
                + min(1.5, error + t.error)
                + 0.25 * (width or 0)
            )
            if distances[i, j] <= gate:
                cost[i, j] = distances[i, j] / gate
    ii, jj = linear_sum_assignment(cost)
    return {j: tracks[i] for i, j in zip(ii, jj) if cost[i, j] < 1e6}


def block(mask, kind, box, contact):
    x, y, w, h = box
    if kind == BUOY:
        cv2.circle(mask, contact, 8, kind, -1)
    cv2.rectangle(mask, (x - 1, y - 1), (x + w, y + h), kind, -1)


class SurfaceTracker:
    def __init__(self, material_model=None):
        self.debris = Debris(material_model)
        self.tracks = []
        self.serial = 0
        self.last = None

    def update(self, view, now, image, maps, hidden, contacts, *, original=None):
        if self.last is not None and not 0 < now - self.last <= GAP:
            self.tracks.clear()
            self.debris = Debris(self.debris.model)
        self.last = now
        active = [t for t in self.tracks if now - t.time <= GAP]
        candidates, status = proposals(image, maps, hidden, contacts)
        observations = measure(view, candidates)
        matches = associate(active, observations, now)
        mask = np.zeros((360, 640), np.uint8)
        # No stable range is not evidence of free water. Keep unresolved
        # silhouettes out of the route without inventing a metric track.
        measured = {id(o[0]) for o in observations}
        for c in candidates:
            if id(c) not in measured:
                block(mask, 1, c.box, c.contact)
        records = []
        retained = []
        tracks = []
        for j, (c, xyz, d, error, width) in enumerate(observations):
            old = matches.get(j)
            if old is None:
                self.serial += 1
            number = old.number if old else self.serial
            hits = old.hits + 1 if old else 1
            credible = (
                status == "ok"
                and width is not None
                and (c.kind != BUOY or width >= 0.05)
            )
            reliable = (old.reliable if old else 0) + 1 if credible else 0
            if old and width and old.width:
                width = 0.6 * old.width + 0.4 * width
            # Small isolated specks remain observations. Hold credible contacts
            # out of the path before declaring a repeated obstacle hypothesis.
            substantial = c.kind == BUOY or (width is not None and width >= 0.18)
            hazard = bool(reliable >= 3 and substantial)
            if not credible:
                decision = "uncertain"
            elif hazard:
                decision = "obstacle"
            elif hits >= 3:
                decision = "watch"
            else:
                decision = "pending"
            blocked = bool(
                c.kind == BUOY
                or width is None
                or (hits >= 2 and substantial)
                or (old and old.blocked and (width is None or width >= 0.12))
            )
            if blocked:
                # Only repeated, corroborated detections receive the buoy label.
                label = UNKNOWN if c.kind == BUOY and not hazard else c.kind
                block(mask, label, c.box, c.contact)
            if hazard and c.buoy is not None:
                retained.append(c.buoy)
            tracks.append(
                Track(
                    number,
                    c.kind,
                    now,
                    xyz,
                    width,
                    error,
                    hits,
                    reliable,
                    c.box,
                    blocked,
                )
            )
            records.append(
                dict(
                    id=number,
                    kind=KINDS[c.kind],
                    box=c.box,
                    contact=c.contact,
                    hits=hits,
                    distance_m=round(d, 3),
                    width_m=None if width is None else round(width, 3),
                    sensitivity_m=round(error, 3),
                    blocked=blocked,
                    status=decision,
                )
            )
        # Reproject recently missed contacts. A hold is not a new observation.
        used = {t.number for t in matches.values()}
        for old in active:
            if old.number in used:
                continue
            tracks.append(old)
            if not old.blocked or old.hits < 2:
                continue
            ne = view.local.ne(old.xyz)
            uv = view.project(np.array([[*ne, 0.0]]))[0]
            if not np.isfinite(uv).all():
                continue
            u, v = map(round, uv * [640 / view.cam.width, 360 / view.cam.height])
            w, h = old.box[2:]
            box = (u - w // 2, v - h + 1, w, h)
            block(mask, UNKNOWN, box, (u, v))
            records.append(
                dict(
                    id=old.number,
                    kind=KINDS[old.kind],
                    box=box,
                    contact=(u, v),
                    hits=old.hits,
                    distance_m=None,
                    width_m=None,
                    sensitivity_m=None,
                    blocked=True,
                    status="lost",
                )
            )
        for obj in records:
            obj["risk"] = risk_level(obj)
        patches = []
        for o, (c, *_) in zip(records, observations):
            if c.kind == BUOY:
                continue
            x, y, w, _ = c.box
            # Shoreline silhouettes are not flat. Preserve their collision
            # masks, but never extrapolate a mat up a bank or into sky.
            if (
                y < 6
                or (maps[y - 6 : y, x : x + w, 0] >= 220).mean() < 0.45
                or status != "ok"
            ):
                o["material"] = "unknown"
                continue
            patches.append((o, c))
        groups = self.debris.update(
            view,
            now,
            image if original is None else original,
            patches,
            {t.number for t in tracks},
        )
        self.tracks = tracks
        return (
            mask,
            retained,
            dict(
                visibility=status,
                clusters=groups,
                unresolved=len(candidates) - len(observations),
                objects=records,
                raw_buoys=len(contacts),
                confirmed_buoys=len(retained),
                rejected_buoys=len(contacts)
                - sum(o[0].kind == BUOY for o in observations),
            ),
        )
