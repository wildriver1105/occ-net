"""``configs/sail.yaml``: the sail, its stripes, and where the cameras sit.

Everything is in the boat frame: origin at the tack (mast at boom height), +x
aft along the centreline, +y to starboard, +z up the mast, metres. Camera poses are
given as a position and a point the camera looks at, which is what you can
actually measure on a boat with a tape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..geometry import CameraModel, RigCalibration
from .boom import BoomTarget
from .mast import MastMarkers
from .model import MastLine, StripeSpec, default_stripes, look_at


@dataclass
class CameraPose:
    eye: list[float]
    target: list[float]
    up: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])

    def matrix(self) -> np.ndarray:
        return look_at(self.eye, self.target, self.up)

    def to_dict(self) -> dict:
        return {"eye": list(self.eye), "target": list(self.target), "up": list(self.up)}

    @classmethod
    def from_dict(cls, d: dict) -> "CameraPose":
        return cls(eye=[float(v) for v in d["eye"]], target=[float(v) for v in d["target"]],
                   up=[float(v) for v in d.get("up", [1.0, 0.0, 0.0])])


@dataclass
class StereoSetup:
    rig: str = "data/calib/rig.json"  # from `occnet calib stereo`
    cameras: list[str] = field(default_factory=lambda: ["builtin", "iphone"])
    # Pose of the rig's *reference* camera in the boat frame; the other camera
    # follows from the solved extrinsics.
    reference_pose: CameraPose = field(default_factory=lambda: CameraPose([0.6, -2.7, -0.5], [2.0, 1.25, 2.0]))


@dataclass
class SailConfig:
    luff_m: float = 10.0
    mast_base: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mast_top: list[float] | None = None  # defaults to straight up, luff_m long
    stripes: list[StripeSpec] = field(default_factory=lambda: default_stripes(10.0))
    camera: CameraPose = field(default_factory=lambda: CameraPose([0.6, -2.2, -0.5], [2.0, 1.25, 2.0]))
    intrinsics: str | None = None  # CameraModel json from `occnet calib intrinsics`
    hfov_deg: float = 100.0  # used only when there is no intrinsics file
    stereo: StereoSetup = field(default_factory=StereoSetup)
    detector: str = "color"
    yolo_weights: str | None = None
    fit_degree: int = 3
    # Stereo only: let each stripe's luff point move off the straight mast
    # line, which measures mast bend instead of assuming it away. Costs some
    # twist precision at the top stripe; turn off only for a mast known straight.
    fit_mast_bend: bool = True
    # Targets on the mast itself (tape bands or ArUco). When two or more are
    # found, their bend curve is measured directly and, in stereo, each stripe's
    # luff is pinned to it instead of being solved for.
    mast_markers: MastMarkers = field(default_factory=MastMarkers)
    # A tape band on the boom, for boom angle (sheeting) and lift.
    boom: BoomTarget = field(default_factory=BoomTarget)

    @property
    def mast(self) -> MastLine:
        top = self.mast_top or [self.mast_base[0], self.mast_base[1], self.mast_base[2] + self.luff_m]
        return MastLine(base=np.array(self.mast_base, float), top=np.array(top, float))

    @property
    def heights(self) -> dict[str, float]:
        return {s.name: s.height_m for s in self.stripes}

    def camera_model(self, width: int, height: int) -> tuple[CameraModel, bool]:
        """Intrinsics at this image size, and whether they came from a calibration."""
        if self.intrinsics and Path(self.intrinsics).exists():
            cam = CameraModel.load(self.intrinsics)
            if (cam.width, cam.height) != (width, height):
                cam = cam.scaled(width, height)
            return cam, True
        return CameraModel.guess("sailcam", width, height, hfov_deg=self.hfov_deg), False

    def stereo_cameras(self, sizes: list[tuple[int, int]]):
        """(CameraModel, T_boat_cam) for both stereo cameras, from the solved rig."""
        rig = RigCalibration.load(self.stereo.rig)
        T_boat_ref = self.stereo.reference_pose.matrix()
        out = []
        for name, (w, h) in zip(self.stereo.cameras, sizes):
            cam = rig.cameras[name]
            if (cam.width, cam.height) != (w, h):
                cam = cam.scaled(w, h)
            out.append((cam, T_boat_ref @ rig.T_rig_cam(name)))
        return out

    def to_dict(self) -> dict:
        return {
            "luff_m": self.luff_m,
            "mast_base": list(self.mast_base),
            "mast_top": self.mast_top,
            "stripes": [s.to_dict() for s in self.stripes],
            "camera": self.camera.to_dict(),
            "intrinsics": self.intrinsics,
            "hfov_deg": self.hfov_deg,
            "stereo": {"rig": self.stereo.rig, "cameras": list(self.stereo.cameras),
                       "reference_pose": self.stereo.reference_pose.to_dict()},
            "detector": self.detector,
            "yolo_weights": self.yolo_weights,
            "fit_degree": self.fit_degree,
            "fit_mast_bend": self.fit_mast_bend,
            "mast_markers": self.mast_markers.to_dict(),
            "boom": self.boom.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SailConfig":
        st = d.get("stereo") or {}
        stereo = StereoSetup(
            rig=st.get("rig", StereoSetup.rig),
            cameras=list(st.get("cameras", ["builtin", "iphone"])),
            reference_pose=CameraPose.from_dict(st["reference_pose"]) if "reference_pose" in st
            else StereoSetup().reference_pose,
        )
        luff = float(d.get("luff_m", 10.0))
        return cls(
            luff_m=luff,
            mast_base=[float(v) for v in d.get("mast_base", [0, 0, 0])],
            mast_top=[float(v) for v in d["mast_top"]] if d.get("mast_top") else None,
            stripes=[StripeSpec.from_dict(s) for s in d["stripes"]] if d.get("stripes")
            else default_stripes(luff),
            camera=CameraPose.from_dict(d["camera"]) if d.get("camera") else SailConfig().camera,
            intrinsics=d.get("intrinsics"),
            hfov_deg=float(d.get("hfov_deg", 100.0)),
            stereo=stereo,
            detector=d.get("detector", "color"),
            yolo_weights=d.get("yolo_weights"),
            fit_degree=int(d.get("fit_degree", 3)),
            fit_mast_bend=bool(d.get("fit_mast_bend", True)),
            mast_markers=MastMarkers.from_dict(d.get("mast_markers")),
            boom=BoomTarget.from_dict(d.get("boom")),
        )

    @classmethod
    def load(cls, path: str | Path | None) -> "SailConfig":
        if path is None:
            path = Path("configs/sail.yaml")
            if not path.exists():
                return cls()
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
