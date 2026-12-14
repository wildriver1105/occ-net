"""Local live farm overlay, camera panel and auditable observations."""

import json
from dataclasses import asdict
import math
import cv2
import numpy as np

from ..route.navigation import Unavailable
from ..route.projection import View
from .fusion import FarmMap, project_contacts

AMBER = (35, 174, 250)
CORAL = (95, 94, 255)
MINT = (187, 235, 93)
INK = (39, 27, 15)
LIGHT = (246, 239, 229)


def publish(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def panel(image, contacts, positioned, layers, pose, index, status, estimated, mode):
    h, w = image.shape[:2]
    img = np.full((528, 1248, 3), INK, np.uint8)
    scale = min(768 / w, 432 / h)
    view = cv2.resize(
        image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    for c in positioned:
        center = (round(c["u"] * scale), round(c["v"] * scale))
        cv2.circle(view, center, 4, (41, 28, 17), 2, cv2.LINE_AA)
        cv2.circle(view, center, 4, MINT, 1, cv2.LINE_AA)
    y = 48 + (432 - view.shape[0]) // 2
    x = 12 + (768 - view.shape[1]) // 2
    img[y : y + view.shape[0], x : x + view.shape[1]] = view

    def label(pos, text, color=LIGHT, size=0.49):
        cv2.putText(
            img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
        )

    label(
        (15, 31),
        f"{mode.upper()}   /   FRAME {index}    {status.upper()}",
        MINT if pose else AMBER,
        0.56,
    )
    label(
        (15, 509),
        f"{len(contacts)} detections     {len(positioned)} projected     "
        + ("ESTIMATED LENS" if estimated else "CALIBRATED LENS"),
    )
    label((806, 31), "LOCAL MAP   /   N UP     UNVERIFIED", AMBER, 0.54)
    chart = img[48:480, 804:1236]
    chart[:] = (59, 45, 27)
    if pose:
        _, votes, repeated = layers
        half = len(votes) // 2
        active = np.argwhere(votes)
        if len(active):
            extent = int(np.abs(active - half).max())
            crop = min(half, max(50, math.ceil((extent + 10) / 25) * 25))
            sub = slice(half - crop, half + crop + 1)
            votes, repeated = votes[sub, sub], repeated[sub, sub]
        s = 432 / len(votes)
        for interval in (10, 25, 50, 100, 150, 200, 300, 400):
            if 24 < interval * s < 179:
                cv2.circle(
                    chart, (216, 216), round(interval * s), (94, 75, 51), 1, cv2.LINE_AA
                )
                label(
                    (1025 + round(interval * s), 262),
                    f"{interval} m",
                    (194, 171, 148),
                    0.4,
                )
        for mask, color in ((votes > 0, AMBER), (repeated, CORAL)):
            raster = cv2.resize(
                np.flipud(mask).astype(np.uint8),
                (432, 432),
                interpolation=cv2.INTER_NEAREST,
            )
            chart[raster > 0] = (
                chart[raster > 0] * 0.25 + np.array(color) * 0.75
            ).astype(np.uint8)
            contours, _ = cv2.findContours(
                raster, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(chart, contours, -1, color, 1, cv2.LINE_AA)
        a = math.radians(pose.heading)
        vec = np.array([math.sin(a), -math.cos(a)])
        side = np.array([-vec[1], vec[0]])
        tri = np.array(
            [216 + vec * 12, 216 - vec * 7 + side * 6, 216 - vec * 7 - side * 6]
        )
        cv2.fillConvexPoly(chart, tri.astype(np.int32), MINT, cv2.LINE_AA)
        label(
            (815, 71), f"{pose.lat:.6f}   {pose.lon:.6f}     {pose.heading:05.1f} deg"
        )
    else:
        label((883, 255), "MAP PAUSED   /   NO POSE", AMBER, 0.57)
    label((807, 509), "Candidate", AMBER)
    label((943, 509), "Multi-view", CORAL)
    label((1102, 509), "Own vessel", MINT)
    return img


class Mapper:
    def __init__(self, cfg, detector, limits, out, mode):
        self.cfg = cfg
        self.detector = detector
        self.map = FarmMap(limits)
        self.out = out
        self.mode = mode
        self.cam = None
        self.tracker = None
        self.center = np.zeros(2)
        self.features = []
        self.count = 0
        self.aligned = 0
        self.snapshot = None
        self.video_sha256 = None

    def process(self, image, index, t, timeline, name, log):
        if self.cam is None:
            self.cam = self.cfg.camera(*image.shape[1::-1])
        if image.shape[:2] != (self.cam.height, self.cam.width):
            raise ValueError("Recording dimensions changed")
        self.map.expire(t)
        hits = self.detector.predict(image)
        positioned = []
        pose = None
        status = "observing"
        row = dict(
            camera=name,
            frame=index,
            timestamp=t,
            detections=len(hits),
            accepted_view=False,
        )
        try:
            candidate = timeline.pose(t)
            if self.tracker:
                image = image.copy()
                pose, view = self.tracker.process(image, index, t, candidate)
                row.update(raw_pose=asdict(candidate), range_scale=view.range_scale)
            else:
                view = View(candidate, self.cam, self.cfg)
                pose = candidate
            self.aligned += 1
            positioned = project_contacts(view, hits, self.map.limits)
            added = self.map.observe(t, name, view, positioned)
            self.center = self.map.anchor.ne(view.local.origin)
            if added:
                status = "new viewpoint"
            row.update(
                pose=asdict(pose),
                camera_ned_m=view.eye.tolist(),
                camera_to_ned=view.basis.tolist(),
                accepted_view=added,
            )
        except Unavailable as exc:
            status = str(exc)
            if self.tracker and pose is None:
                self.tracker.missing(index, t, status)
        layers = self.map.layers(self.center)
        self.features = self.map.features(*layers)
        row.update(status=status, contacts=positioned, view_count=len(self.map.samples))
        log.write(encode(row) + b"\n")
        log.flush()
        self.snapshot = dict(
            type="FeatureCollection",
            mode=self.mode,
            frame=index,
            timestamp=t,
            estimated_lens=not self.cfg.intrinsics,
            status=status,
            ttl_s=self.map.limits.ttl_s,
            camera=name,
            vessel=asdict(pose) if pose else None,
            views=len(self.map.samples),
            features=self.features,
        )
        if self.tracker and pose:
            self.snapshot.update(
                raw_vessel=asdict(candidate), landmarks=self.tracker.readout
            )
        publish(self.out / "farms.geojson", encode(self.snapshot))
        screen = panel(
            image,
            hits,
            positioned,
            layers,
            pose,
            index,
            status,
            not self.cfg.intrinsics,
            self.mode,
        )
        publish(self.out / "monitor.jpg", cv2.imencode(".jpg", screen)[1].tobytes())
        self.count += 1
        return screen

    def finish(self):
        if self.snapshot is not None and self.mode == "live":
            self.snapshot["status"] = "stopped"
            publish(self.out / "farms.geojson", encode(self.snapshot))
        summary = dict(
            frames=self.count,
            aligned=self.aligned,
            settings=asdict(self.cfg),
            camera=self.cam.to_dict() if self.cam else None,
            limits=asdict(self.map.limits),
            threshold=self.detector.threshold,
            weights_sha256=self.detector.sha256,
            video_sha256=self.video_sha256,
            mode=self.mode,
            landmark_corrections=bool(self.tracker),
        )
        publish(self.out / "summary.json", encode(summary))
