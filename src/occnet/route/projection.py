"""Projection onto the local water plane. Boat axes are forward, right, down."""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from ..geometry import CameraModel, FISHEYE, PINHOLE, RATIONAL
from .navigation import Local, Unavailable, ecef


@dataclass
class Settings:
    height_m: float
    hfov_deg: float | None = None
    intrinsics: str | None = None
    yaw_deg: float = 0
    pitch_deg: float = 0
    roll_deg: float = 0
    offset_frd_m: tuple = (0, 0, 0)
    variation_deg: float | None = None
    variation_ttl_s: float = 600
    fix_ttl_s: float = 3
    max_gap_s: float = 1.5
    gps_noise_m: float = 3
    max_speed_mps: float = 20
    max_rate_dps: float = 90
    range_m: float = 300
    range_scale: float = 1.0
    sources: dict = field(default_factory=dict)
    landmark_heading: bool = True
    gnss_frd_m: tuple | None = None
    attitude_gap_s: float | None = None
    offset_s: float = 0.0

    @classmethod
    def load(cls, path: Path, camera="bow"):
        raw = yaml.safe_load(path.read_text())
        if "vessel" in raw:
            from ..bev.profile import Profile

            return Profile.parse(raw, path.parent).settings(camera)
        cfg = cls(**raw)
        if cfg.intrinsics:
            cfg.intrinsics = str(path.parent / cfg.intrinsics)
        return cfg

    def __post_init__(self):
        if self.gnss_frd_m is not None and np.shape(self.gnss_frd_m) != (3,):
            raise ValueError("Invalid antenna position")
        if self.attitude_gap_s is not None and self.attitude_gap_s <= 0:
            raise ValueError("Invalid attitude gap")
        if not isinstance(self.landmark_heading, bool):
            raise ValueError("landmark_heading must be a boolean")
        if not isinstance(self.sources, dict) or len(self.offset_frd_m) != 3:
            raise ValueError("Invalid sources or camera offset")
        for k, v in vars(self).items():
            if (
                v is not None
                and k not in ("intrinsics", "sources")
                and not np.isfinite(v).all()
            ):
                raise ValueError(f"Invalid {k}")
        if (
            min(
                self.height_m,
                self.variation_ttl_s,
                self.fix_ttl_s,
                self.max_gap_s,
                self.max_speed_mps,
                self.max_rate_dps,
            )
            <= 0
            or self.gps_noise_m < 0
        ):
            raise ValueError("Invalid height or sensor limits")
        if not 1 <= self.range_m <= 1000 or abs(self.variation_deg or 0) > 180:
            raise ValueError("Invalid local range or magnetic variation")
        if not 0.75 <= self.range_scale <= 1.25:
            raise ValueError("Invalid horizontal range scale")
        if bool(self.intrinsics) == (self.hfov_deg is not None):
            raise ValueError("Specify exactly one of intrinsics or hfov_deg")
        if self.hfov_deg is not None and not 1 < self.hfov_deg < 179:
            raise ValueError("Check camera field of view")

    def camera(self, w, h):
        if not self.intrinsics:
            return CameraModel.guess("estimated", w, h, self.hfov_deg)
        model = CameraModel.load(self.intrinsics)
        if model.width * h != model.height * w or model.width <= 0:
            raise ValueError(
                "Calibration and recording must have the same aspect ratio"
            )
        if (
            model.model not in (FISHEYE, PINHOLE, RATIONAL)
            or min(model.fx, model.fy) <= 0
            or not np.isfinite(model.K).all()
            or not np.isfinite(model.dist).all()
        ):
            raise ValueError("Invalid camera calibration")
        return model.scaled(w, h)


def rotation(yaw, pitch, roll):
    return Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()


def pixel_rays(cam, pixels):
    undistort = (
        cv2.fisheye.undistortPoints if cam.model == FISHEYE else cv2.undistortPoints
    )
    xy = undistort(np.asarray(pixels, dtype=float).reshape(-1, 1, 2), cam.K, cam.dist)
    return np.column_stack((xy.reshape(-1, 2), np.ones(len(xy))))


class View:
    def __init__(self, pose, cam, cfg):
        self.cam = cam
        self.local = Local(pose.lat, pose.lon)
        boat = rotation(pose.heading, pose.pitch, pose.roll)
        mount = rotation(cfg.yaw_deg, cfg.pitch_deg, cfg.roll_deg)
        # OpenCV axes right, down, forward expressed in local NED.
        self.basis = (boat @ mount)[:, [1, 2, 0]]
        self.eye = boat @ cfg.offset_frd_m
        if cfg.gnss_frd_m is None:
            self.eye[2] -= cfg.height_m + cfg.offset_frd_m[2]
        else:
            # GNSS gives horizontal position only. Rotate the full camera arm
            # about the vessel waterline origin, not about the antenna.
            self.eye[2] += (boat @ cfg.gnss_frd_m)[2]
        if self.eye[2] >= 0:
            raise Unavailable("camera_below_plane")
        self.limit = cfg.range_m
        self.range_scale = cfg.range_scale

    def project(self, points):
        """NED points to pixels. Keep gaps behind, outside the range or lens."""
        rel = points - self.eye
        # Inverse of the horizontal slant correction in water_point(). Do not
        # rescale the GNSS lever arm or change the physical mounting height.
        xyz = (rel / [self.range_scale, self.range_scale, 1]) @ self.basis
        ok = (xyz[:, 2] > 0.1) & (np.linalg.norm(rel[:, :2], axis=1) <= self.limit)
        uv = np.full((len(rel), 2), np.nan)
        if not ok.any():
            return uv
        cam = self.cam
        project = (
            cv2.fisheye.projectPoints if cam.model == FISHEYE else cv2.projectPoints
        )
        image = project(
            xyz[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist
        )[0].reshape(-1, 2)
        # Distortion polynomials can fold outside the calibrated field.
        inside = (
            (image[:, 0] >= 0)
            & (image[:, 0] < cam.width)
            & (image[:, 1] >= 0)
            & (image[:, 1] < cam.height)
        )
        if inside.any() and np.any(cam.dist):
            rays = self.rays(image[inside])
            original = xyz[ok][inside]
            inside[inside] = (
                np.linalg.norm(
                    rays[:, :2] - original[:, :2] / original[:, 2, None], axis=1
                )
                < 0.01
            )
        uv[np.flatnonzero(ok)[inside]] = image[inside]
        return uv

    def rays(self, pixels):
        return pixel_rays(self.cam, pixels)

    def water_point(self, u, v):
        """Only valid for a visible water contact, never the top of a float."""
        ray = self.basis @ self.rays([[u, v]])[0]
        if not np.isfinite(ray).all() or ray[2] <= 0:
            raise Unavailable("above_horizon")
        ne = self.eye[:2] - self.eye[2] * self.range_scale * ray[:2] / ray[2]
        distance = np.linalg.norm(ne - self.eye[:2])
        if distance > self.limit:
            raise Unavailable("beyond_range")
        check = self.project(np.array([[*ne, 0.0]]))[0]
        if not np.isfinite(check).all() or np.linalg.norm(check - [u, v]) > 1:
            raise Unavailable("invalid_lens_ray")
        return (*self.local.latlon(ne), float(distance))

    def marker(self, lat, lon, height):
        xyz = ecef([lat, lon])
        if np.linalg.norm(xyz - self.local.origin) > 100000:
            return np.full(2, np.nan)
        ne = self.local.ne(xyz)
        return self.project(np.array([[*ne, -height]]))[0]

    def plan(self, route_xyz, *, ahead_m=None, reference_ne=None, visible_ne=None):
        """Distance to the finite polyline and the visible parts of its legs."""
        if np.max(np.linalg.norm(route_xyz - self.local.origin, axis=1)) > 100000:
            raise Unavailable("outside_local_chart")
        ne = self.local.ne(route_xyz)
        origins = ne[:-1]
        vec = np.diff(ne, axis=0)
        lengths = np.linalg.norm(vec, axis=1)
        along = vec / lengths[:, None]
        relative = origins if reference_ne is None else origins - reference_ne
        foot = np.clip(-(relative * along).sum(axis=1), 0, lengths)
        nearest = relative + foot[:, None] * along
        distance = np.linalg.norm(nearest, axis=1)
        leg = int(distance.argmin())
        # Signed perpendicular displacement from the nearest leg's extended line.
        xte = along[leg, 1] * relative[leg, 0] - along[leg, 0] * relative[leg, 1]
        paths = []
        extent = self.limit + np.linalg.norm(self.eye[:2])
        if reference_ne is not None:
            extent += np.linalg.norm(reference_ne)
        # Clip by ordered along-route distance, including bends. A camera
        # looking back at the travelled leg must not win view selection.
        chain = np.r_[0.0, np.cumsum(lengths)]
        progress = chain[leg] + foot[leg]
        for i in np.where(distance <= extent)[0]:
            start, end = max(0, foot[i] - extent), min(lengths[i], foot[i] + extent)
            if ahead_m is not None:
                start = max(start, progress - chain[i])
                end = min(end, progress + ahead_m - chain[i])
                if end <= start:
                    continue
            samples = np.linspace(start, end, int(np.ceil((end - start) / 0.5)) + 1)
            path = origins[i] + samples[:, None] * along[i]
            pixels = self.project(np.column_stack((path, np.zeros(len(path)))))
            visible = np.flatnonzero(np.isfinite(pixels[:, 0]))
            for run in np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1):
                if len(run) >= 2:
                    if visible_ne is not None:
                        visible_ne.append(path[run])
                    paths.append(np.rint(pixels[run]).astype(np.int32))
        return leg + 1, float(xte), float(distance[leg]), paths
