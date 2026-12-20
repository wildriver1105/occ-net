"""Vessel frame origin at the hull midpoint on the nominal water plane."""

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
import yaml

from ..geometry import CameraModel
from ..route.projection import Settings, pixel_rays
from .reef_position import validate_positions
from .maneuver import Limits as ManeuverLimits
from .sailing import Polar


def vector(x):
    if np.shape(x) != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected three finite forward / starboard / down coordinates")
    return np.array(x, dtype=float)


@dataclass
class Vessel:
    name: str
    length_m: float
    beam_m: float
    draft_m: float
    gnss_frd_m: list
    heave_mode: str = "auto"
    reef_kn: list[float] = field(default_factory=list)
    reef_plan: str = "main"
    reef_sensors: dict = field(default_factory=dict)
    maneuver: ManeuverLimits | None = None
    polar: Polar | None = None
    own_mmsi: str | None = None
    ais_clearance_m: float = 30.0
    ais_horizon_s: float = 300.0

    def __post_init__(self):
        vector(self.gnss_frd_m)
        if self.own_mmsi is not None and not (
            isinstance(self.own_mmsi, str)
            and len(self.own_mmsi) == 9
            and self.own_mmsi.isascii()
            and self.own_mmsi.isdigit()
            and int(self.own_mmsi) >= 2000000
        ):
            raise ValueError("자선 MMSI는 9자리 숫자로 입력하거나 비워 두세요.")
        for value, maximum in (
            (self.ais_clearance_m, 5000),
            (self.ais_horizon_s, 1800),
        ):
            if type(value) not in (int, float) or not 1 <= value <= maximum:
                raise ValueError(
                    "AIS 이격 거리(1~5000 m)와 예측 시간(1~1800초)을 확인하세요."
                )
        if isinstance(self.polar, dict):
            try:
                self.polar = Polar(**self.polar)
            except TypeError as exc:
                raise ValueError(
                    "폴라 표와 태킹·자이빙·가속·감속 시간을 모두 입력하세요."
                ) from exc
        if self.polar is not None and not isinstance(self.polar, Polar):
            raise ValueError("Invalid sailing polar")
        if isinstance(self.maneuver, dict):
            try:
                self.maneuver = ManeuverLimits(**self.maneuver)
            except TypeError as exc:
                raise ValueError("선회 설정 6개를 모두 확인하세요.") from exc
        if self.maneuver is not None and not isinstance(self.maneuver, ManeuverLimits):
            raise ValueError("Invalid manoeuvre settings")
        if (
            not isinstance(self.reef_plan, str)
            or not self.reef_plan.strip()
            or len(self.reef_plan) > 100
        ):
            raise ValueError("리핑 학습용 세일 조합 이름을 확인하세요.")
        if (
            not isinstance(self.reef_kn, list)
            or len(self.reef_kn) > 3
            or not all(type(x) in (float, int) and 0 < x <= 100 for x in self.reef_kn)
            or any(a >= b for a, b in zip(self.reef_kn, self.reef_kn[1:]))
        ):
            raise ValueError("리핑 기준을 1단부터 오름차순으로 입력하세요 (kn).")
        validate_positions(self.reef_sensors)
        if self.heave_mode not in ("auto", "direct", "gnss", "off"):
            raise ValueError("Invalid heave mode")
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not all(
                math.isfinite(v) and 0 < v < 500
                for v in (self.length_m, self.beam_m, self.draft_m)
            )
        ):
            raise ValueError("Check vessel name, length, beam and draft")


@dataclass
class Camera:
    position_frd_m: list
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    hfov_deg: float | None = None
    intrinsics: str | None = None
    offset_s: float = 0.0
    device: int | None = None
    range_scale: float = 1.0
    flex_mode: str = "auto"
    pivot_frd_m: list | None = None
    device_name: str | None = None

    def __post_init__(self):
        if self.flex_mode not in ("auto", "direct", "horizon", "off"):
            raise ValueError("Invalid mast correction mode")
        if self.pivot_frd_m is not None:
            vector(self.pivot_frd_m)
        if self.device is not None and (
            type(self.device) is not int or self.device < 0
        ):
            raise ValueError("Invalid device index")
        if self.device_name is not None and (
            self.device is None
            or not isinstance(self.device_name, str)
            or not self.device_name.strip()
            or len(self.device_name) > 512
        ):
            raise ValueError("카메라 이름과 장치 번호를 확인하세요.")
        if (
            not -3 <= self.offset_s <= 3
            or not -90 <= self.pitch_deg <= 90
            or not -360 <= self.yaw_deg <= 360
            or not -180 <= self.roll_deg <= 180
        ):
            raise ValueError("Check camera angles and clock offset")


@dataclass
class Profile:
    vessel: Vessel
    cameras: dict[str, Camera]
    sensors: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        return cls.parse(yaml.safe_load(path.read_text()), path.parent)

    @classmethod
    def parse(cls, raw, folder=Path(".")):
        if not isinstance(raw, dict) or set(raw) - {"vessel", "cameras", "sensors"}:
            raise ValueError("Expected vessel, cameras and sensors")
        cameras = raw["cameras"]
        sensors = raw.get("sensors", {})
        if not isinstance(sensors, dict) or set(sensors) - {
            "sources",
            "variation_deg",
            "variation_ttl_s",
            "max_gap_s",
            "attitude_gap_s",
            "fix_ttl_s",
            "gps_noise_m",
            "max_speed_mps",
            "max_rate_dps",
            "range_m",
        }:
            raise ValueError("Unknown sensor setting")
        if not isinstance(cameras, dict) or not cameras:
            raise ValueError("At least one named camera is required")
        result = cls(Vessel(**raw["vessel"]), {}, sensors)
        used = set()
        for name, values in cameras.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 40
                or name == "GPS"
            ):
                raise ValueError("Invalid camera name")
            cam = Camera(**values)
            if cam.device is not None:
                if cam.device in used:
                    raise ValueError("같은 카메라를 여러 위치에 배정할 수 없습니다.")
                used.add(cam.device)
            if cam.intrinsics:
                cam.intrinsics = str((folder / cam.intrinsics).resolve())
            result.cameras[name] = cam
            result.settings(name)
        return result

    def lens_corners(self):
        corners = {}
        for name, cam in self.cameras.items():
            if cam.intrinsics:
                lens = CameraModel.load(cam.intrinsics)
                w, h = lens.width - 1, lens.height - 1
                lens = self.settings(name).camera(w + 1, h + 1)
                rays = pixel_rays(lens, [[0, 0], [w, 0], [w, h], [0, h]])
                if not np.isfinite(rays).all() or np.abs(rays).max() > 100:
                    raise ValueError(f"Check calibration at image corners: {name}")
                corners[name] = rays[:, [2, 0, 1]].tolist()
        return corners

    def settings(self, name):
        if name not in self.cameras:
            raise ValueError(f"Unknown camera {name}")
        cam = self.cameras[name]
        pos = vector(cam.position_frd_m)
        gnss = vector(self.vessel.gnss_frd_m)
        return Settings(
            height_m=float(-pos[2]),
            offset_frd_m=(pos - gnss).tolist(),
            gnss_frd_m=gnss.tolist(),
            yaw_deg=cam.yaw_deg,
            pitch_deg=cam.pitch_deg,
            roll_deg=cam.roll_deg,
            hfov_deg=cam.hfov_deg,
            intrinsics=cam.intrinsics,
            range_scale=cam.range_scale,
            offset_s=cam.offset_s,
            **{"attitude_gap_s": 0.4, **self.sensors},
        )
