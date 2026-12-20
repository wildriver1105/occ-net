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
from .traffic import Traffic
from .colregs import Watch
from .occupancy import Field, Hazards, columns
from .maneuver_sensors import at_exposure
from .destination import direct, WaterTrack, paint_band
from .foreground import RailTracker
from .surface import SurfaceTracker, GRID
from .route_view import CameraChoice, plan_mask, overlay
from .reef import Reef
from .reef_trial import Trials
from .zero import Departure, Reference


@dataclass
class Exposure:
    camera: str
    time: float  # exposure in the same clock as the navigation timeline
    image: np.ndarray
    hits: list | None = None  # injected observations for synthetic replay only
    depth_m: np.ndarray | None = None  # optional simultaneous rectified optical Z


def jpeg(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
    if not ok:
        raise ValueError("Cannot encode frame")
    return base64.b64encode(data).decode()


def level_maps(view, heading, pitch):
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
    return init(cam.K, cam.dist, rotate, cam.scaled(*size).K, size, cv2.CV_32FC1)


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
        scene=None,
        material_model=None,
    ):
        self.profile = profile
        self.watch = Watch()
        self.settings = {n: profile.settings(n) for n in profile.cameras}
        self.models = {}
        self.fields = {}
        self.detector = detector
        self.route = route
        self.scene = scene
        self.material_model = material_model
        self.sailing = {n: WaterTrack() for n in profile.cameras}
        self.water = {n: WaterTrack() for n in profile.cameras}
        self.surfaces = {
            n: SurfaceTracker(self.material_model) for n in profile.cameras
        }
        self.rails = {n: RailTracker() for n in profile.cameras}
        self.choices = {k: CameraChoice() for k in ("raw", "level")}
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
        self.water[name] = WaterTrack()
        self.sailing[name] = WaterTrack()
        self.rails[name] = RailTracker()
        self.surfaces[name] = SurfaceTracker(self.material_model)
        self.motion.previous.pop(name, None)
        self.fields.pop(name, None)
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

    def process(
        self,
        frames,
        timeline,
        t,
        *,
        action=None,
        destination=None,
        propulsion=("power",),
        radar=None,
        observations=None,
        chart=None,
        crossing=False,
        osean=None,
    ):
        """Fuse one time slice in a common horizontal plane at reference time t."""
        vessel = self.profile.vessel
        state = dict(
            timestamp=t,
            vessel=asdict(vessel),
            propulsion=propulsion,
            cameras={},
            cells=[],
            areas=[],
            route=[],
        )
        if osean is not None:
            state["osean"], follower = osean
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
            for choice in self.choices.values():
                choice.select({})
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
        route = self.route
        if osean is not None:
            route = destination = None
            if follower is not None:
                destination = follower.guide(
                    state["osean"], origin, body, pose, timeline.cfg, t
                )
        if destination is not None:
            state["destination"], route = direct(origin, pose.heading, destination)
        if route is not None:
            state["route"] = (origin.ne(route) @ body).tolist()
        layer = (
            radar.sample(t, timeline, vessel, origin, pose.heading)
            if radar is not None
            else None
        )
        traffic = Traffic(timeline, t, origin, vessel)
        traffic.radar(layer, body)
        observations = observations or {}
        self.watch.evaluate(
            traffic, t, pose.heading, timeline, observations, commit=False
        )
        window = None
        if chart is not None:
            window = chart.local(origin, vessel, crossing)
            window.protect(traffic)
            state["chart"] = window.report(body)
            if destination is not None and route is not None:
                state["chart"]["warning"] = window.reference_warning(
                    origin.ne(route[1])
                )
        state["traffic"] = traffic.report(body)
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
            exposure_origin = Local(*vessel_frame(at, vessel))
            ref = view.local.ne(exposure_origin.origin)
            traffic_at = (
                traffic
                if frame.time == t
                else Traffic(timeline, frame.time, exposure_origin, vessel)
            )
            if traffic_at is not traffic and traffic_at.ships:
                if layer is not None and observations:
                    frame_layer = radar.sample(
                        frame.time, timeline, vessel, exposure_origin, at.heading
                    )
                    traffic_at.radar(frame_layer, rotation(at.heading, 0, 0)[:2, :2])
                self.watch.evaluate(
                    traffic_at,
                    frame.time,
                    at.heading,
                    timeline,
                    observations,
                    commit=False,
                )
            image = frame.image.copy()
            hidden = None
            hazards = None
            detected = len(hits)
            if self.scene is not None and frame.hits is None:
                h, w = image.shape[:2]
                maps = cv2.resize(self.scene.predict(image), (640, 360))
                _, hidden = self.rails[name].update(maps, frame.time, image)

                contacts = [
                    (int(hit.u * 640 / w), int(hit.v * 360 / h)) for hit in hits
                ]
                small = cv2.resize(image, GRID, interpolation=cv2.INTER_AREA)
                obstacles, verified, surface = self.surfaces[name].update(
                    view,
                    frame.time,
                    small,
                    maps,
                    hidden,
                    contacts,
                    original=frame.image,
                )
                item.update(surface)
                hits = [hits[i] for i in verified]
                item["ignored_buoy_hits"] = detected - len(hits)
                if (
                    frame.depth_m is not None
                    and not np.any(view.cam.dist)
                    and view.range_scale == 1
                ):
                    if name not in self.fields:
                        self.fields[name] = Field()
                    hazards, item["occupancy"] = self.fields[name].estimate(
                        frame.time,
                        view,
                        at.heading,
                        *columns(view, frame.depth_m, maps, hidden),
                    )
                else:
                    self.fields.pop(name, None)
                if surface["visibility"] == "ok":
                    traffic_at.camera(name, view, ref, maps, hidden, image)
                    if traffic_at is not traffic:
                        # Never transfer evidence to a newer AIS report.
                        seen = {
                            s.mmsi: s for s in traffic_at.ships if s.info["cameras"]
                        }
                        for ship in traffic.ships:
                            old = seen.get(ship.mmsi)
                            if (
                                old
                                and abs(
                                    t
                                    - ship.info["age_s"]
                                    - (frame.time - old.info["age_s"])
                                )
                                < 1e-6
                            ):
                                ship.info["cameras"].append(name)
                hidden |= (
                    (maps[:, :, 0] < 220) | (maps[:, :, 1] >= 48) | (obstacles > 0)
                )
                if surface["visibility"] != "ok":
                    hidden[:] = True
                for cluster in surface.get("clusters", ()):
                    for mode, color in (
                        ("power", (60, 135, 255)),
                        ("sail", (190, 222, 63)),
                    ):
                        poly = cluster[mode]["polygon"]
                        if mode in propulsion and poly:
                            points = np.rint(
                                np.array(poly) * [w / 640, h / 360]
                            ).astype(np.int32)
                            cv2.polylines(
                                image,
                                [points],
                                True,
                                color,
                                max(1, w // 700),
                                cv2.LINE_AA,
                            )
                for obj in surface["objects"]:
                    if obj["hits"] < 2 or obj["kind"] == "buoy":
                        continue
                    x, y, bw, bh = obj["box"]
                    color = (
                        (60, 90, 255)
                        if obj["status"] == "obstacle"
                        else (220, 220, 220)
                    )
                    cv2.ellipse(
                        image,
                        (int((x + bw / 2) * w / 640), int((y + bh / 2) * h / 360)),
                        (max(5, int(bw * w / 1280)), max(5, int(bh * h / 720))),
                        0,
                        0,
                        360,
                        color,
                        2,
                    )
            positioned = project_contacts(view, hits, self.limits)
            if osean is not None and item.get("visibility") == "ok" and positioned:
                # Projected buoy contacts constrain the same swept hull as radar.
                buoy_ne = view.local.ne(ecef([[h["lat"], h["lon"]] for h in positioned]))
                hazards = Hazards.fuse(hazards, buoy_ne)
            if layer is not None:
                # Register to one common hull-centred map, then move the
                # fused columns into this camera's GNSS tangent plane.
                visual = [
                    origin.ne(ecef([hit["lat"], hit["lon"]])) @ body
                    for hit in positioned
                ]
                if hazards is not None and hazards.solids is not None:
                    visual.extend(
                        (hazards.solids.data + origin.ne(view.local.origin)) @ body
                    )
                layer.match(visual)
                radar_ne = layer.occupied() @ body.T + view.local.ne(origin.origin)
                hazards = Hazards.fuse(hazards, radar_ne)
                item["radar_columns"] = len(radar_ne)
            active = route
            if destination is not None and route is not None:
                _, active = direct(exposure_origin, at.heading, destination)
            sail_mask = None
            if active is not None and destination is not None and hidden is not None:
                chart_at = window
                if chart is not None and frame.time != t:
                    chart_at = chart.local(exposure_origin, vessel, crossing)
                    chart_at.protect(traffic_at)
                motion = None
                hold = None
                if item["visibility"] != "ok":
                    hold = "visibility"
                elif vessel.maneuver is not None:
                    try:
                        motion = at_exposure(
                            timeline, frame.time, at.heading, vessel.maneuver
                        )
                        item["motion"] = asdict(motion)
                    except Unavailable as exc:
                        hold = str(exc)

                def candidate(tracks, reason, polar=None):
                    if reason:
                        tracks[name] = WaterTrack()
                        return None, dict(status="unverified", method=reason)
                    path = tracks[name].update(
                        frame.time,
                        view,
                        ref,
                        active[1],
                        hidden,
                        vessel.beam_m,
                        vessel.length_m,
                        objects=item.get("objects", ()),
                        clusters=item.get("clusters", ()),
                        heading=at.heading,
                        motion=motion,
                        polar=polar,
                        hazards=hazards,
                        traffic=traffic_at if traffic_at.ships else None,
                        chart=chart_at,
                    )
                    result = dict(status="unverified", method=tracks[name].method)
                    if result["method"] == "chart_hold":
                        result["chart_reason"] = chart_at.refused[
                            "sail" if polar else "power"
                        ]
                    if path is not None:
                        local = origin.ne(view.local.origin) + path["ne"]
                        result.update(
                            status="water",
                            detour=path["detour"],
                            side=path.get("side"),
                            maneuver=path.get("maneuver"),
                            bow_gap_m=(path.get("guide") or {}).get("bow_gap_m"),
                            reach_m=path["reach_m"],
                            candidate=(local @ body).tolist(),
                        )
                        if polar:
                            result["sailing"] = path["sailing"]
                    return path, result

                def paint(path, sailing=False):
                    line = np.zeros(image.shape[:2], np.uint8)
                    if path is not None:
                        paint_band(
                            image,
                            path["edges"],
                            path["outer"],
                            sailing=sailing,
                            guide=path.get("guide"),
                        )
                        pixels = np.rint(path["pixels"] * 256).astype(np.int32)
                        cv2.polylines(
                            line,
                            [pixels],
                            False,
                            255,
                            max(3, w // 150),
                            cv2.LINE_AA,
                            shift=8,
                        )
                        if sailing and plan.get("candidate"):
                            # Leave the motor track visible even on a shared leg.
                            for k in range(1, len(pixels), 4):
                                cv2.polylines(
                                    line,
                                    [pixels[k : k + 2]],
                                    False,
                                    0,
                                    max(5, w // 120),
                                    cv2.LINE_AA,
                                    shift=8,
                                )
                    return line

                power, plan = candidate(
                    self.water, hold if "power" in propulsion else "disabled"
                )
                mask = paint(power)
                if "sail" in propulsion:
                    reason = hold
                    if vessel.polar is None:
                        reason = "missing_polar"
                    elif vessel.maneuver is None:
                        reason = "missing_limits"
                    sail, plan["sail"] = candidate(self.sailing, reason, vessel.polar)
                    if sail is not None:
                        sail_mask = paint(sail, True)
                else:
                    self.sailing[name] = WaterTrack()
            else:
                if destination is not None and "power" not in propulsion:
                    mask = np.zeros(image.shape[:2], np.uint8)
                    plan = dict(status="unverified", method="disabled")
                elif (
                    destination is not None
                    and active is not None
                    and (traffic_at.ships or chart is not None)
                ):
                    # A destination reference without a scene has no timed sweep.
                    mask = np.zeros(image.shape[:2], np.uint8)
                    plan = dict(status="unverified", method="missing_scene")
                else:
                    mask, plan = plan_mask(
                        view, active, ref, hidden, image=image, beam=vessel.beam_m
                    )
                if destination is not None and "sail" in propulsion:
                    plan["sail"] = dict(status="unverified", method="missing_scene")
            item["plan"] = plan
            for hit in positioned:
                uv = round(hit["u"]), round(hit["v"])
                cv2.circle(mask, uv, max(6, image.shape[1] // 80), 0, -1)
                if sail_mask is not None:
                    cv2.circle(sail_mask, uv, max(6, image.shape[1] // 80), 0, -1)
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
            warp = level_maps(view, yaw, cfg.pitch_deg)
            leveled = cv2.remap(image, *warp, cv2.INTER_LINEAR)
            plan["raw"] = overlay(thumb, cv2.resize(mask, thumb.shape[1::-1]))
            plan["level"] = overlay(leveled, cv2.remap(mask, *warp, cv2.INTER_LINEAR))
            if sail_mask is not None:
                for key, out, lines in (
                    ("raw", thumb, cv2.resize(sail_mask, thumb.shape[1::-1])),
                    ("level", leveled, cv2.remap(sail_mask, *warp, cv2.INTER_LINEAR)),
                ):
                    plan[key] = max(
                        plan[key], overlay(out, lines, color=(212, 240, 65))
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
                detected=detected,
                raw=jpeg(thumb),
                level=jpeg(leveled),
            )
        self.watch.passing = traffic.passing
        if layer is not None:
            state["radar_layer"] = layer.report()
        state["route_camera"] = {
            k: choice.select(
                {n: c.get("plan", {}).get(k, 0) for n, c in state["cameras"].items()}
            )
            for k, choice in self.choices.items()
        }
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
