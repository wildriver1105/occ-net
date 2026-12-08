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

from .calibrate import BoatParams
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
class JibConfig:
    """The headsail: its forestay, stripes and its own camera(s).

    Off (no stripes) unless configured. Stripe ``height_m`` is measured up the
    jib's luff from the tack, like the main's. The jib gets its own camera:
    one placed to see the main sees the jib end-on or behind the mast.
    """

    tack: list[float] = field(default_factory=lambda: [-3.4, 0.0, -0.55])  # forestay at the stem
    head: list[float] = field(default_factory=lambda: [-0.12, 0.0, 8.6])  # forestay at the mast
    stripes: list[StripeSpec] = field(default_factory=list)
    camera: CameraPose = field(default_factory=lambda: CameraPose([-2.5, -1.3, -0.5], [-1.0, 1.5, 3.0],
                                                                  [-1.0, 0.0, 0.0]))
    stereo: StereoSetup | None = None  # a second calibrated pair aimed at the jib
    intrinsics: str | None = None  # the jib camera's calibration, if not the main's
    foot_m: float = 3.4  # tack to clew: with head_m, the chord a section of this jib can have
    head_m: float = 0.1

    @property
    def enabled(self) -> bool:
        return bool(self.stripes)

    @property
    def line(self) -> MastLine:
        """The straight forestay; sag is measured relative to it."""
        return MastLine(base=np.array(self.tack, float), top=np.array(self.head, float))

    @property
    def luff_m(self) -> float:
        return float(np.linalg.norm(np.subtract(self.head, self.tack)))

    def to_dict(self) -> dict:
        d = {"tack": [float(v) for v in self.tack], "head": [float(v) for v in self.head], "stripes": [s.to_dict() for s in self.stripes],
             "camera": self.camera.to_dict(), "intrinsics": self.intrinsics,
             "foot_m": self.foot_m, "head_m": self.head_m}
        if self.stereo is not None:
            d["stereo"] = _stereo_to_dict(self.stereo)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "JibConfig":
        d = d or {}
        j = cls()
        return cls(
            tack=[float(v) for v in d.get("tack", j.tack)],
            head=[float(v) for v in d.get("head", j.head)],
            stripes=[StripeSpec.from_dict(s) for s in d.get("stripes") or []],
            camera=CameraPose.from_dict(d["camera"]) if d.get("camera") else j.camera,
            stereo=_stereo_from_dict(d["stereo"]) if d.get("stereo") else None,
            intrinsics=d.get("intrinsics"),
            foot_m=float(d.get("foot_m", j.foot_m)),
            head_m=float(d.get("head_m", j.head_m)),
        )


def _boat_from_dict(d: dict | None) -> BoatParams:
    d, b = d or {}, BoatParams()
    return BoatParams(rm_table=[(float(h), float(m)) for h, m in d.get("righting_moment_nm", b.rm_table)],
                      clr_depth_m=float(d.get("clr_depth_m", b.clr_depth_m)))


def _stereo_to_dict(st: StereoSetup) -> dict:
    return {"rig": st.rig, "cameras": list(st.cameras), "reference_pose": st.reference_pose.to_dict()}


def _stereo_from_dict(st: dict | None) -> StereoSetup:
    st = st or {}
    return StereoSetup(
        rig=st.get("rig", StereoSetup.rig),
        cameras=list(st.get("cameras", ["builtin", "iphone"])),
        reference_pose=CameraPose.from_dict(st["reference_pose"]) if "reference_pose" in st
        else StereoSetup().reference_pose,
    )


VIEWS = ("main", "jib")


@dataclass
class SailConfig:
    luff_m: float = 10.0
    # Sail plan: foot length and head width. A section's chord is expected near
    # the straight line between them (roach adds a little at mid-height); a
    # "section" far shorter or longer is something else in the stripe's colour.
    foot_m: float = 4.0
    head_m: float = 0.5
    mast_base: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mast_top: list[float] | None = None  # defaults to straight up, luff_m long
    stripes: list[StripeSpec] = field(default_factory=lambda: default_stripes(10.0))
    camera: CameraPose = field(default_factory=lambda: CameraPose([0.6, -2.2, -0.5], [2.0, 1.25, 2.0]))
    intrinsics: str | None = None  # CameraModel json from `occnet calib intrinsics`
    hfov_deg: float = 100.0  # used only when there is no intrinsics file
    stereo: StereoSetup = field(default_factory=StereoSetup)
    detector: str = "color"
    yolo_weights: str | None = None
    # Stripe tape that no built-in colour matches: name -> [[h,s,v] low, [h,s,v] high]
    # pairs (OpenCV HSV, H 0-180). Stripes, mast bands and the boom band can then
    # use the name. Sample the tape on the cloth, in sun and in shade.
    stripe_colors: dict = field(default_factory=dict)
    # Keep only stripe curves with grey surroundings (HSV saturation below this,
    # 0-255): drops sky, water and skin in the stripe's colour. None: off.
    stripe_background_max_saturation: float | None = None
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
    jib: JibConfig = field(default_factory=JibConfig)
    # Height of the deck at the mast, boat frame (below the main tack). Only the
    # flow solver uses it: the sails' mirror image in the deck is the end plate
    # that keeps the foot loaded.
    deck_z: float = -0.55
    # Stability, for checking the flow model against the heel the boat really
    # takes (`occnet sail flow --learn-heel`).
    boat: BoatParams = field(default_factory=BoatParams)

    @property
    def mast(self) -> MastLine:
        top = self.mast_top or [self.mast_base[0], self.mast_base[1], self.mast_base[2] + self.luff_m]
        return MastLine(base=np.array(self.mast_base, float), top=np.array(top, float))

    @property
    def heights(self) -> dict[str, float]:
        """Main stripes' heights above the origin (their ``height_m`` is up the luff)."""
        return {s.name: self.mast.z_at_distance(s.height_m) for s in self.stripes}

    def sail_lines(self) -> list[tuple[list[StripeSpec], MastLine]]:
        """Every configured sail's stripes and luff line, main first, for assignment."""
        out = [(self.stripes, self.mast)]
        if self.jib.enabled:
            out.append((self.jib.stripes, self.jib.line))
        return out

    def view(self, name: str) -> dict:
        """What a camera view measures: its sail's stripes, luff line, heights, pose."""
        if name == "main":
            return {"index": 0, "stripes": self.stripes, "line": self.mast, "heights": self.heights,
                    "pose": self.camera, "stereo": self.stereo, "luff_m": self.luff_m,
                    "foot_m": self.foot_m, "head_m": self.head_m}
        if name == "jib":
            if not self.jib.enabled:
                raise ValueError("no jib configured: add jib.stripes to sail.yaml")
            line = self.jib.line
            return {"index": 1, "stripes": self.jib.stripes, "line": line,
                    "heights": {s.name: line.z_at_distance(s.height_m) for s in self.jib.stripes},
                    "pose": self.jib.camera, "stereo": self.jib.stereo, "luff_m": self.jib.luff_m,
                    "foot_m": self.jib.foot_m, "head_m": self.jib.head_m}
        raise ValueError(f"unknown view {name!r}; use one of {VIEWS}")

    @property
    def all_stripes(self) -> list[StripeSpec]:
        return self.stripes + (self.jib.stripes if self.jib.enabled else [])

    def camera_model(self, width: int, height: int, view: str = "main") -> tuple[CameraModel, bool]:
        """Intrinsics at this image size, and whether they came from a calibration."""
        path = (self.jib.intrinsics or self.intrinsics) if view == "jib" else self.intrinsics
        if path and Path(path).exists():
            cam = CameraModel.load(path)
            if (cam.width, cam.height) != (width, height):
                cam = cam.scaled(width, height)
            return cam, True
        return CameraModel.guess("sailcam", width, height, hfov_deg=self.hfov_deg), False

    def stereo_setup(self, view: str = "main") -> StereoSetup:
        st = self.view(view)["stereo"]
        if st is None:
            raise ValueError(f"no stereo pair configured for the {view} (jib.stereo in sail.yaml)")
        return st

    def stereo_cameras(self, sizes: list[tuple[int, int]], view: str = "main"):
        """(CameraModel, T_boat_cam) for both stereo cameras, from the solved rig."""
        st = self.stereo_setup(view)
        rig = RigCalibration.load(st.rig)
        T_boat_ref = st.reference_pose.matrix()
        out = []
        for name, (w, h) in zip(st.cameras, sizes):
            cam = rig.cameras[name]
            if (cam.width, cam.height) != (w, h):
                cam = cam.scaled(w, h)
            out.append((cam, T_boat_ref @ rig.T_rig_cam(name)))
        return out

    def to_dict(self) -> dict:
        return {
            "luff_m": self.luff_m,
            "foot_m": self.foot_m,
            "head_m": self.head_m,
            "mast_base": list(self.mast_base),
            "mast_top": self.mast_top,
            "stripes": [s.to_dict() for s in self.stripes],
            "camera": self.camera.to_dict(),
            "intrinsics": self.intrinsics,
            "hfov_deg": self.hfov_deg,
            "stereo": _stereo_to_dict(self.stereo),
            "detector": self.detector,
            "yolo_weights": self.yolo_weights,
            "stripe_colors": {k: [[list(map(int, lo)), list(map(int, hi))] for lo, hi in v]
                              for k, v in self.stripe_colors.items()},
            "stripe_background_max_saturation": self.stripe_background_max_saturation,
            "fit_degree": self.fit_degree,
            "fit_mast_bend": self.fit_mast_bend,
            "mast_markers": self.mast_markers.to_dict(),
            "boom": self.boom.to_dict(),
            "jib": self.jib.to_dict(),
            "deck_z": self.deck_z,
            "boat": {"righting_moment_nm": [list(map(float, r)) for r in self.boat.rm_table],
                     "clr_depth_m": self.boat.clr_depth_m},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SailConfig":
        from .detect import register_colors

        colors = d.get("stripe_colors") or {}
        register_colors(colors)  # names must exist before stripes, bands or the boom use them
        bg = d.get("stripe_background_max_saturation")
        stereo = _stereo_from_dict(d.get("stereo"))
        luff = float(d.get("luff_m", 10.0))
        return cls(
            luff_m=luff,
            foot_m=float(d.get("foot_m", 4.0)),
            head_m=float(d.get("head_m", 0.5)),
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
            stripe_colors=colors,
            stripe_background_max_saturation=float(bg) if bg is not None else None,
            fit_degree=int(d.get("fit_degree", 3)),
            fit_mast_bend=bool(d.get("fit_mast_bend", True)),
            mast_markers=MastMarkers.from_dict(d.get("mast_markers")),
            boom=BoomTarget.from_dict(d.get("boom")),
            jib=JibConfig.from_dict(d.get("jib")),
            deck_z=float(d.get("deck_z", -0.55)),
            boat=_boat_from_dict(d.get("boat")),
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
