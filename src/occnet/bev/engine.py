"""Water-contact BEV. Only metric observations are evidence. Unmarked cells stay unknown."""

from dataclasses import asdict, dataclass
import base64
import math

import cv2
import numpy as np

from ..farms.fusion import Limits, project_contacts, triangles
from ..geometry import FISHEYE
from ..route.navigation import Local, Unavailable, ecef
from ..route.projection import View, rotation
from .motion import Motion, heave
from .reef import Reef
from .reef_trial import Trials
from .zero import Departure, Reference


@dataclass
class Exposure:
    camera: str
    time: float  # exposure in the same clock as the navigation timeline
    image: np.ndarray
    hits: list | None = None  # injected observations for synthetic replay only


def jpeg(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
    if not ok:
        raise ValueError("Cannot encode frame")
    return base64.b64encode(data).decode()


def level(image, view, heading, pitch):
    """Warp a preview into a roll-free virtual camera. Never detect on the warp."""
    cam = view.cam
    target = rotation(heading, pitch, 0)[:, [1, 2, 0]]
    rotate = target.T @ view.basis
    scale = min(1, 640 / cam.width)
    size = round(cam.width * scale), round(cam.height * scale)
    init = (
        cv2.fisheye.initUndistortRectifyMap
        if cam.model == FISHEYE
        else cv2.initUndistortRectifyMap
    )
    maps = init(cam.K, cam.dist, rotate, cam.scaled(*size).K, size, cv2.CV_32FC1)
    return cv2.remap(image, *maps, cv2.INTER_LINEAR)


def vessel_frame(pose, vessel):
    # GNSS to the vessel origin in the horizontal local tangent plane.
    arm = rotation(pose.heading, pose.pitch, pose.roll) @ vessel.gnss_frd_m
    return Local(pose.lat, pose.lon).latlon(-arm[:2])


class Engine:
    MAX_SKEW = 0.20

    def __init__(
        self,
        profile,
        detector=None,
        route=None,
        *,
        landmarks=None,
        ledger=None,
        demo=False,
    ):
        self.profile = profile
        self.settings = {n: profile.settings(n) for n in profile.cameras}
        self.models = {}
        self.detector = detector
        self.route = route
        self.limits = Limits()
        self.last = {}
        self.motion = Motion()
        self.reef = Reef(profile.vessel.reef_kn or ([16, 22] if demo else []))
        self.trials = Trials(profile)
        self.departure = {name: Departure() for name in profile.cameras}
        self.landmarks = landmarks
        self.ledger = ledger
        self.references = {}

    def finish(self):
        return {name: ref.finish() for name, ref in self.references.items()}

    def missing(self, name):
        self.motion.previous.pop(name, None)
        self.departure[name] = Departure()
        if name in self.references:
            self.references[name].reset()

    def view(self, name, pose, shape):
        h, w = shape[:2]
        cfg = self.settings[name]
        if name not in self.models:
            self.models[name] = cfg.camera(w, h)
        cam = self.models[name]
        if (w, h) != (cam.width, cam.height):
            raise Unavailable("resolution_changed")
        return View(pose, cam, cfg)

    def process(self, frames, timeline, t, *, action=None):
        """Fuse one time slice in a common horizontal plane at reference time t."""
        vessel = self.profile.vessel
        state = dict(
            timestamp=t, vessel=asdict(vessel), cameras={}, cells=[], areas=[], route=[]
        )
        try:
            if hasattr(timeline, "timeline"):
                timeline = timeline.timeline()
            state["reef"] = self.reef.update(timeline, t)
            pose = timeline.pose(t)
        except Unavailable as exc:
            state["sailing"] = self.trials.update(
                None, t, None, {}, {}, self.reef.limits, action
            )
            for name in self.settings:
                self.missing(name)
            return dict(state, status=str(exc))
        center = vessel_frame(pose, vessel)
        origin = Local(*center)
        body = rotation(pose.heading, 0, 0)[:2, :2]
        state.update(
            pose=asdict(pose),
            center=center,
            status="ok",
            heave=heave(timeline, t, vessel),
        )
        wind = state["reef"]
        sailing = state["sailing"] = self.trials.update(
            timeline, t, pose, state["heave"], wind, self.reef.limits, action
        )
        target = sailing["learned"].get("level", 0)
        if target > max(wind.get("level", 0), wind.get("peak_level", 0)):
            wind.update(status="learned", wind_level=wind["level"], level=target)
        if self.route is not None:
            state["route"] = (origin.ne(self.route) @ body).tolist()
        cells = {}
        for frame in frames:
            name = frame.camera
            if name in state["cameras"]:
                raise ValueError("Multiple frames from one camera in a time slice")
            item = state["cameras"][name] = dict(timestamp=frame.time)
            try:
                if not 0 <= t - frame.time <= self.MAX_SKEW:
                    raise Unavailable("out_of_sync")
                if frame.time <= self.last.get(name, -math.inf):
                    raise Unavailable("repeated_frame")
                self.last[name] = frame.time
                at = timeline.pose(frame.time)
                view = self.view(name, at, frame.image.shape)
                item["heave"] = (
                    state["heave"]
                    if frame.time == t
                    else heave(timeline, frame.time, vessel)
                )
                item["flex"] = self.motion.apply(
                    frame, timeline, at, view, self.profile.cameras[name], item["heave"]
                )
            except Unavailable as exc:
                self.missing(name)
                item.update(status=str(exc))
                continue
            cfg = self.settings[name]
            item["zero"] = self.departure[name].check(view, frame, item["flex"])
            if self.landmarks:
                if name not in self.references:
                    self.references[name] = Reference(
                        self.landmarks, self.ledger, self.profile, name, view.cam
                    )
                item["reference"] = self.references[name].observe(
                    frame, view, item["zero"]
                )
            optical = view.basis[:, 2]
            yaw = math.degrees(math.atan2(optical[1], optical[0])) % 360
            xy = (origin.ne(view.local.origin) + view.eye[:2]) @ body
            hits = (
                frame.hits
                if frame.hits is not None
                else self.detector.predict(frame.image)
            )
            positioned = project_contacts(view, hits, self.limits)
            image = frame.image.copy()
            for hit in positioned:
                uv = round(hit["u"]), round(hit["v"])
                cv2.circle(
                    image,
                    uv,
                    max(4, image.shape[1] // 115),
                    (45, 222, 255),
                    1,
                    cv2.LINE_AA,
                )
                fr = origin.ne(ecef([hit["lat"], hit["lon"]])) @ body
                f, r = map(float, fr)
                if abs(f) <= vessel.length_m / 2 and abs(r) <= vessel.beam_m / 2:
                    continue
                key = round(f), round(r)
                cell = cells.setdefault(
                    key, dict(forward_m=key[0], right_m=key[1], sources=[], context=0.0)
                )
                if name not in cell["sources"]:
                    cell["sources"].append(name)
                cell["context"] = max(cell["context"], hit["context"])
            thumb = cv2.resize(
                image, (640, round(640 * image.shape[0] / image.shape[1]))
            )
            item.update(
                status="ok",
                pose=asdict(at),
                height_m=float(-view.eye[2]),
                forward_m=float(xy[0]),
                right_m=float(xy[1]),
                heading_deg=yaw,
                latlon=view.local.latlon(view.eye[:2]),
                lens="calibrated" if cfg.intrinsics else "estimated",
                hfov_deg=view.cam.hfov_deg,
                contacts=positioned,
                detected=len(hits),
                raw=jpeg(thumb),
                level=jpeg(level(image, view, yaw, cfg.pitch_deg)),
            )
        state["cells"] = list(cells.values())
        if cells:
            state["areas"] = [
                p.tolist()
                for p in triangles(
                    np.array(list(cells), float),
                    np.array([c["context"] for c in cells.values()]),
                    self.limits,
                )
            ]
        return state
