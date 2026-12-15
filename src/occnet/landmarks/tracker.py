"""Optional chart-referenced overlay. Never change raw poses or chart features."""

from collections import Counter
from dataclasses import asdict, replace
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import cv2
import numpy as np

from ..route.navigation import Unavailable, number
from ..route.projection import View
from .calibration import errors, fit, measure, geometry, rotated
from .association import associate
from .catalog import catalog, match


def dump(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n"


class Matcher:
    def __init__(self, path, camera_id, cfg, cam):
        self.marks, digest = catalog(path)
        self.signature = json.loads(
            dump(
                dict(
                    version=1,
                    chart_sha256=digest,
                    camera_id=camera_id,
                    lens=cam.to_dict(),
                    mount=[
                        cfg.height_m,
                        cfg.offset_frd_m,
                        cfg.yaw_deg,
                        cfg.pitch_deg,
                        cfg.roll_deg,
                        cfg.range_scale,
                        *([cfg.gnss_frd_m] if cfg.gnss_frd_m is not None else []),
                    ],
                )
            )
        )
        self.automatic = {name: m for name, m in self.marks.items() if not m.templates}
        self.detector = None
        if self.automatic:
            from .detector import Detector

            self.detector = Detector()
            self.signature.update(
                network_sha256=self.detector.sha256,
                estimate_heading=cfg.landmark_heading,
            )

        self.cfg, self.cam = cfg, cam
        self.tracks = {}
        self.counts = Counter()
        self.active = np.array([0.0, 0.0, cfg.range_scale])
        self.heading = 0.0

    def detect(self, img, view, t):
        rows = {}
        candidates = {}
        self.detections = []
        if self.detector:
            lantern_rows = []
            for mark in self.automatic.values():
                if mark.kind == "lighthouse":
                    _, v = view.marker(mark.lat, mark.lon, mark.height)
                    if np.isfinite(v):
                        lantern_rows.append(v)
            self.detections = self.detector.predict(img, lantern_rows)
            rows, candidates = associate(view, self.automatic, self.detections, t)
        for name, mark in self.marks.items():
            if not mark.templates:
                continue
            uv = view.marker(mark.lat, mark.lon, mark.height)
            if not np.isfinite(uv).all():
                continue
            hit, status = match(
                img, mark.templates, uv, min(140, max(48, self.cam.width // 9))
            )
            rows[name] = dict(predicted=uv.tolist(), status=status, source="photo")
            if hit:
                candidates[name] = hit
        seen = {}
        samples = []
        for name, (point, score) in candidates.items():
            row = rows[name]
            row.update(pixel=point.tolist(), score=score)
            if any(
                other != name and np.linalg.norm(p - point) < 10
                for other, (p, _) in candidates.items()
            ):
                row.update(status="conflict")
                continue
            try:
                sample = measure(view, self.marks[name], point, t)
            except Unavailable as exc:
                row.update(status=str(exc))
                continue
            offset = point - row["predicted"]
            prior, count = self.tracks.get(name, (offset, 0))
            count = count + 1 if np.linalg.norm(offset - prior) < 10 else 1
            seen[name] = offset, count
            raw = np.array([0.0, 0.0, self.cfg.range_scale])
            before, r0 = errors([sample], raw)
            params = np.r_[self.active, self.heading]
            after, r1 = errors([sample], params)
            rays, expected = geometry([sample], params)
            mark = self.marks[name]
            ne = rotated(view.eye[:2], self.heading) + self.active[:2] + rays[0]
            lat, lon = view.local.latlon(ne)
            row.update(
                chart_lat=mark.lat,
                chart_lon=mark.lon,
                lat=lat,
                lon=lon,
                raw_measured_range_m=float(
                    np.linalg.norm(sample.measured) * self.cfg.range_scale
                ),
                status="confirmed" if count >= 3 else "pending",
                raw_error_m=float(before[0]),
                error_m=float(after[0]),
                raw_range_error_m=float(r0[0]),
                range_error_m=float(r1[0]),
                chart_range_m=float(np.linalg.norm(expected[0])),
                measured_range_m=float(
                    np.linalg.norm(sample.measured) * self.active[2]
                ),
                sigma_m=float(sample.sigma),
            )
            if count >= 3:
                samples.append(sample)
        self.tracks = seen
        self.counts.update(row["status"] for row in rows.values())
        return rows, samples


class Tracker(Matcher):
    def __init__(self, path, profile, out, camera_id, cfg, cam):
        super().__init__(path, camera_id, cfg, cam)
        self.profile = profile
        scale = cfg.range_scale
        if profile and profile.exists():
            state = json.loads(profile.read_text())
            scale = number(state["range_scale"])
            if (
                state["signature"] != self.signature
                or abs(scale - cfg.range_scale) > 0.12
                or not 0.75 <= scale <= 1.25
            ):
                raise ValueError(
                    "Landmark profile does not match this chart, camera or installation"
                )
        self.active = np.array([0.0, 0.0, scale])
        self.start_scale = self.validated_scale = scale
        self.out = out
        self.log = (out / "landmarks.jsonl").open("x", buffering=1)
        self.decisions = Counter()
        self.previous = None
        self.saved_scale = scale
        self.saved = False
        self.reset()

    def reset(self):
        self.active[:] = [0, 0, self.validated_scale]
        self.heading = 0.0
        self.tracks = {}
        self.window = []
        self.last_support = None
        self.prior_scale = None
        self.last_checked = None

    def missing(self, index, t, reason):
        self.reset()
        self.counts["no_pose"] += 1
        self.log.write(dump(dict(frame=index, timestamp=t, status=reason)))

    def update(self, samples, t):
        if len(samples) < 2:
            return
        self.last_support = t
        if self.window and t - self.window[-1].t < 0.45:
            return
        self.window.extend(samples)
        if t - self.window[0].t < 6:
            return
        params = self.active
        if (
            self.detector
            and self.cfg.landmark_heading
            and (self.heading or len({s.name for s in self.window}) >= 3)
        ):
            params = np.r_[self.active, self.heading]
        report = fit(self.window, params, self.cfg.range_scale)
        self.window = []
        self.decisions[report["status"]] += 1
        if report["status"] in ("accepted", "stable"):
            self.last_checked = t
            if report["status"] == "accepted":
                self.active[:] = report["next"][:3]
                if len(params) == 4:
                    self.heading = report["next"][3]
            proposed = report["proposal"][2]
            # Only persist scale after two separate, agreeing validation windows.
            if self.prior_scale is not None and abs(proposed - self.prior_scale) < 0.02:
                self.validated_scale = float(self.active[2])
                if self.profile and self.validated_scale != self.saved_scale:
                    self.save()
            self.prior_scale = proposed
        else:
            self.prior_scale = None
            if report["status"] not in ("rejected", "insufficient_motion"):
                self.reset()
        return report

    def save(self):
        self.profile.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=self.profile.parent, delete=False) as temp:
            temp.write(
                dump(dict(signature=self.signature, range_scale=self.validated_scale))
            )
        Path(temp.name).replace(self.profile)
        self.saved_scale = self.validated_scale
        self.saved = True

    def process(self, img, index, t, pose):
        if self.previous is not None and (
            t <= self.previous or t - self.previous > 1.5
        ):
            self.reset()
        self.previous = t
        if self.last_support is not None and t - self.last_support > 2:
            self.reset()
        if self.last_checked is not None and t - self.last_checked > 10:
            self.reset()
        settings = replace(self.cfg, range_scale=float(self.active[2]))
        raw = View(pose, self.cam, settings)
        rows, samples = self.detect(img, raw, t)
        corrected = pose
        if np.any(self.active[:2]) or self.heading:
            lat, lon = raw.local.latlon(self.active[:2])
            corrected = replace(
                pose, lat=lat, lon=lon, heading=(pose.heading + self.heading) % 360
            )
        view = View(corrected, self.cam, settings)
        for name, row in rows.items():
            if row["status"] != "confirmed":
                continue
            mark = self.marks[name]
            prediction = view.marker(mark.lat, mark.lon, mark.height)
            point = tuple(np.rint(row["pixel"]).astype(int))
            if np.isfinite(prediction).all():
                row.update(
                    corrected_prediction=prediction.tolist(),
                    error_px=float(np.linalg.norm(prediction - row["pixel"])),
                )
                target = tuple(np.rint(prediction).astype(int))
                cv2.line(img, point, target, (246, 245, 238), 1, cv2.LINE_AA)
                cv2.circle(img, target, 8, (224, 84, 249), 2, cv2.LINE_AA)
            cv2.drawMarker(img, point, (30, 235, 255), cv2.MARKER_CROSS, 13, 2)
            label = f"{name}  {row['error_m']:.1f}m"
            pos = (
                max(0, min(point[0] - 25, self.cam.width - 110)),
                max(15, point[1] + 23),
            )
            for color, width in (((24, 25, 30), 3), ((238, 245, 245), 1)):
                cv2.putText(
                    img,
                    label,
                    pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    width,
                    cv2.LINE_AA,
                )
        applied = self.active.tolist()
        self.readout = dict(
            matches=len(samples),
            heading_delta_deg=float(self.heading),
            north_m=applied[0],
            east_m=applied[1],
            scale=applied[2],
        )
        mode = "ADJUSTED" if np.any(self.active[:2]) or self.heading else "GNSS"
        text = (
            f"REF {len(samples)}   {mode}   N {applied[0]:+.1f}   E {applied[1]:+.1f} m"
            f"   RANGE x{applied[2]:.3f}   HDG {self.heading:+.2f} deg"
        )
        size = max(0.35, min(0.85, self.cam.width / 1350))
        for color, width in (((24, 25, 30), 4), ((90, 226, 255), 1)):
            cv2.putText(
                img,
                text,
                (12, self.cam.height - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                size,
                color,
                width,
                cv2.LINE_AA,
            )

        decision = self.update(samples, t)
        self.log.write(
            dump(
                dict(
                    frame=index,
                    timestamp=t,
                    raw=asdict(pose),
                    pose=asdict(corrected),
                    applied=applied,
                    heading_delta_deg=self.readout["heading_delta_deg"],
                    detections=[
                        dict(kind=d.kind, pixel=d.pixel.tolist(), score=d.score)
                        for d in self.detections
                    ],
                    observations=rows,
                    decision=decision,
                )
            )
        )
        return corrected, view

    def finish(self):
        self.log.close()
        report = dict(
            signature=self.signature,
            observations=self.counts,
            windows=self.decisions,
            start_scale=self.start_scale,
            end_scale=float(self.active[2]),
            profile_updated=self.saved,
        )
        (self.out / "landmark-report.json").write_text(dump(report))
