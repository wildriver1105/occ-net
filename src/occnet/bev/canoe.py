"""Shared synchronized CANOE input and per-exposure water-path calculation."""

from dataclasses import asdict, dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ..geometry import CameraModel
from ..route.navigation import Pose, ecef
from ..route.projection import View, Settings
from .destination import direct, WaterTrack
from .detour import straight_strip
from .maneuver import KNOT, Limits, MotionInput, unit
from .foreground import RailTracker
from .surface import SurfaceTracker, GRID
from .sailing import Polar


@dataclass(frozen=True)
class Reading:
    utc_us: int
    pose: Pose
    view: View
    ne: np.ndarray
    occlusion: np.ndarray | None = None
    ground_ne: np.ndarray | None = None
    yaw_dps: float = 0.0

    @property
    def position(self):
        return self.pose.lat, self.pose.lon


# Estimate the water plane 15 cm below the median boat origin, not the GNSS altitude.
FREEBOARD = 0.15


# Fixed calibration derived once for this recording, in the dataset's ENU frame.
WATER_Z = -0.26529078013541996
CAM_SHA = "7b3ed7fb9c05e0f8fd859641b758f37ff6283cb2798bd2383e62ca46bc1846a4"


MORNING_SHA = "27f6c8f4a38e1a6032ca3ee658b3e0c172cfe3f639c0f2f35addf2407c29af32"
MORNING_START = 1755780830452512


def samples(folder):
    def read(name):
        return np.loadtxt(folder / (name + "_poses.csv"), skiprows=1, delimiter=",")

    cam, boat, nav = map(read, ("cam_left", "boat", "novatel"))
    if len(cam) != 720 or not np.all(
        (np.diff(cam[:, 0]) > 95000) & (np.diff(cam[:, 0]) < 105000)
    ):
        raise ValueError("Expected the 10 Hz CANOE sample")

    def sync(rows):
        if (
            rows[0, 0] > cam[0, 0]
            or rows[-1, 0] < cam[-1, 0]
            or np.any(np.diff(rows[:, 0]) <= 0)
        ):
            raise ValueError("Navigation timestamps do not cover this clip")
        return np.stack(
            [np.interp(cam[:, 0], rows[:, 0], col) for col in rows.T], axis=1
        )

    gps = np.degrees(sync(nav)[:, -3:-1])
    hull = sync(boat)

    # CANOE uses passive C1 @ C2 @ C3. Independently check with measured velocities.
    def orientation(data):
        basis = Rotation.from_euler("XYZ", -data[:, 4:7]).as_matrix()
        error = np.linalg.norm(
            (basis @ data[:, 13:16, None])[:, :, 0] - data[:, 7:10], axis=1
        )
        if error.max() > 0.01:
            raise ValueError("Unexpected pose convention")
        return basis

    basis = orientation(cam)
    # Convert ENU / forward-left-up into NED / forward-right-down.
    body = orientation(hull)
    forward = body[:, :, 0]
    ned = body[:, [1, 0, 2]].copy()
    ned[:, 2] *= -1
    ned[:, :, 1:] *= -1
    angles = Rotation.from_matrix(ned).as_euler("ZYX", degrees=True)
    heading = np.degrees(np.arctan2(forward[:, 0], forward[:, 1])) % 360
    # FLU angular rates -> FRD -> Euler heading rate at exposure time.
    pitch, roll = np.radians(angles[:, 1:]).T
    yaw_rate = -(hull[:, 11] * np.sin(roll) + hull[:, 12] * np.cos(roll)) / np.cos(
        pitch
    )
    lens = CameraModel(
        "left", 2048, 1152, np.loadtxt(folder / "P_cam.txt")[:3, :3], np.zeros(5)
    )
    water = (
        float(np.median(hull[:, 3]) - FREEBOARD)
        if int(cam[0, 0]) == MORNING_START
        else WATER_Z
    )
    cfg = Settings(height_m=1, hfov_deg=lens.hfov_deg)
    readings = []
    occlusion = canoe_occlusion()
    for i, (lat, lon) in enumerate(gps):
        pose = Pose(lat, lon, heading[i], *angles[i, 1:])
        v = View(pose, lens, cfg)
        v.basis = basis[i, [1, 0, 2]].copy()
        v.basis[2] *= -1
        v.eye = np.r_[cam[i, [2, 1]] - hull[i, [2, 1]], water - cam[i, 3]]
        readings.append(
            Reading(
                int(cam[i, 0]),
                pose,
                v,
                hull[i, [2, 1]],
                occlusion,
                hull[i, [8, 7]],
                float(np.degrees(yaw_rate[i])),
            )
        )
    return readings


# Exclusive labels for the display. Any non-water pixel blocks the search.
WATER, UNCERTAIN, SKY, VESSEL, RAIL, BUOY = range(6)
CONFLICT = 8


def classify(maps, hidden):
    labels = np.where(maps[:, :, 0] < 220, UNCERTAIN, WATER).astype(np.uint8)
    labels[(maps[:, :, 2] >= 128) & (labels != WATER)] = SKY
    labels[maps[:, :, 1] >= 48] = VESSEL
    labels[hidden] = RAIL
    return labels


def straight_conflicts(view, target, labels):
    """Highlight blocked pixels inside the unsmoothed straight reference strip."""
    end = min(np.linalg.norm(target), 21.0, view.limit)
    strip = straight_strip(view, np.zeros(2), target, 3.0, end, 1.2, labels.shape)
    labels[(strip > 0) & (labels != WATER)] |= CONFLICT


def canoe_occlusion():
    """Static camera overlay and bow outline, specific to this CANOE recording."""
    mask = np.zeros((360, 640), np.uint8)
    cv2.rectangle(mask, (0, 315), (356, 359), 1, -1)
    cv2.fillPoly(
        mask,
        [
            np.array(
                [[203, 359], [327, 267], [333, 252], [386, 252], [388, 270], [539, 359]]
            )
        ],
        1,
    )
    return mask.astype(bool)


@dataclass(frozen=True)
class Scenario:
    # Illustrative small powerboat. No wind, current or turning trials in the log.
    limits: Limits = Limits(
        radius_m=4.0,
        yaw_dps=12.0,
        yaw_accel_dps2=6.0,
        lateral_mps2=0.22,
        delay_s=0.5,
        windage=0.015,
    )
    wind_kn: float = 6.0
    wind_from_deg: float = 270.0
    current_kn: float = 0.15
    current_to_deg: float = 135.0

    def at(self, reading):
        current = self.current_kn * KNOT * unit(np.radians(self.current_to_deg))
        # Remove set before estimating forward speed. Apply set only once.
        forward = (reading.ground_ne - current) @ unit(np.radians(reading.pose.heading))
        return MotionInput(
            self.limits,
            max(0.0, float(forward)),
            reading.yaw_dps,
            self.wind_kn,
            self.wind_from_deg,
            self.current_kn,
            self.current_to_deg,
            "scenario",
        )


# Synthetic small-craft polar for counterfactual sailing over the same footage.
# Never assigned to the live vessel profile.
TEST_POLAR = Polar(
    tws_kn=[3, 6, 10, 15],
    twa_deg=[40, 50, 60, 80, 100, 120, 140, 155, 170, 180],
    boat_kn=[
        [0.5, 0.67, 0.76, 0.86, 0.9, 0.85, 0.74, 0.67, 0.53, 0.4],
        [1.05, 1.32, 1.49, 1.68, 1.75, 1.72, 1.57, 1.38, 1.1, 0.83],
        [1.4, 1.75, 2.1, 2.3, 2.5, 2.46, 2.3, 2.1, 1.72, 1.33],
        [1.67, 2.1, 2.5, 2.8, 3.1, 3.2, 3.0, 2.75, 2.3, 1.92],
    ],
    tack_s=4.0,
    gybe_s=2.0,
    response_s=4.0,
    coast_s=18.0,
)


class Calculation:
    def __init__(
        self,
        first,
        destination,
        scenario=Scenario(),
        polar=None,
        material_model=None,
        occupancy=None,
    ):
        self.occupancy = occupancy
        self.polar = polar
        self.sail_track = WaterTrack()
        self.scenario = scenario
        self.first = first
        self.destination = destination
        self.tracker = RailTracker()
        self.surface = SurfaceTracker(material_model)
        self.track = WaterTrack()

    def update(self, i, reading, im, maps, buoys, measurement=None):
        view = reading.view
        _, hidden = self.tracker.update(maps, reading.utc_us / 1e6, im)
        if reading.occlusion is not None:
            hidden |= reading.occlusion
        labels = classify(maps, hidden)
        surface = {}
        if im is not None:
            small = cv2.resize(im, GRID, interpolation=cv2.INTER_AREA)
            objects, _, surface = self.surface.update(
                view, reading.utc_us / 1e6, small, maps, hidden, buoys, original=im
            )
            labels[objects > 0] = objects[objects > 0]
        elif buoys:
            raise ValueError("Contact validation requires the original frame")
        info, route = direct(view.local, reading.pose.heading, self.destination)
        target = view.local.ne(ecef(self.destination))
        info.update(
            **surface,
            frame=i,
            t_s=(reading.utc_us - self.first.utc_us) / 1e6,
            utc_us=reading.utc_us,
            heading_deg=reading.pose.heading,
            pitch_deg=reading.pose.pitch,
            roll_deg=reading.pose.roll,
            position=reading.position,
            track_ne=self.first.view.local.ne(view.local.origin).tolist(),
            eye_height_m=-view.eye[2],
            pixels=[],
            detour=False,
            method=info["status"],
        )
        hazards = None
        if self.occupancy is not None:
            hazards, info["occupancy"] = self.occupancy.update(
                reading, im, maps, hidden, measurement
            )
        motion = None
        if reading.ground_ne is not None and self.scenario is not None:
            motion = self.scenario.at(reading)
            info["motion"] = dict(
                **asdict(motion), sog_kn=float(np.linalg.norm(reading.ground_ne) / KNOT)
            )
        if self.polar is not None:
            info["sail"] = dict(method=info["status"], pixels=[])
        sail = None
        if route is not None:
            uv = view.project(np.array([[*target, 0.0]]))[0]
            if np.isfinite(uv).all():
                info["aim"] = uv.tolist()
            if surface.get("visibility", "ok") != "ok":
                self.track = WaterTrack()
                self.sail_track = WaterTrack()
                if self.polar is not None:
                    info["sail"]["method"] = "visibility"
                info["method"] = "visibility"
                path = None
            else:
                path = self.track.update(
                    info["t_s"],
                    view,
                    np.zeros(2),
                    route[1],
                    labels != WATER,
                    1.2,
                    2.0,
                    objects=surface.get("objects", ()),
                    clusters=surface.get("clusters", ()),
                    heading=reading.pose.heading,
                    motion=motion,
                    hazards=hazards,
                )
                info["method"] = self.track.method
                if self.polar is not None:
                    sail = self.sail_track.update(
                        info["t_s"],
                        view,
                        np.zeros(2),
                        route[1],
                        labels != WATER,
                        1.2,
                        2.0,
                        objects=surface.get("objects", ()),
                        clusters=surface.get("clusters", ()),
                        heading=reading.pose.heading,
                        motion=motion,
                        hazards=hazards,
                        polar=self.polar,
                    )
                    info["sail"]["method"] = self.sail_track.method
                    if sail:
                        info["sail"].update(
                            {
                                k: v.tolist() if isinstance(v, np.ndarray) else v
                                for k, v in sail.items()
                                if k != "ne"
                            }
                        )
            if path:
                info.update(
                    pixels=path["pixels"].tolist(),
                    guide=path.get("guide"),
                    edges=path["edges"].tolist(),
                    outer=path["outer"].tolist(),
                    reach_m=path["reach_m"],
                    offset_m=path["offset_m"],
                    detour=path["detour"],
                    side=path.get("side"),
                    maneuver=path.get("maneuver"),
                )
            if self.occupancy is not None:
                angle = np.radians(reading.pose.heading)
                axes = np.stack((unit(angle), unit(angle + np.pi / 2)))
                for mode, result in (("power", path), ("sail", sail)):
                    if result:
                        info["occupancy"][mode] = (
                            np.rint(result["ne"] @ axes.T * 100).astype(int).tolist()
                        )
            straight_conflicts(view, target, labels)
        info["conflicts"] = np.bincount(
            labels[labels >= CONFLICT] - CONFLICT, minlength=8
        ).tolist()
        return info, labels
