"""Clocked, latest-only CANOE replay. No recorded inference or route input."""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import threading
import time

import cv2
import numpy as np

from ..farms.mapper import encode
from .occupancy import StereoReplay
from .canoe import (
    CAM_SHA,
    MORNING_SHA,
    MORNING_START,
    Calculation,
    samples,
    Scenario,
    TEST_POLAR,
)
from .foreground import Scene


class Latest:
    """One pending exposure, always paired with its original sensor reading."""

    def __init__(self):
        self.condition = threading.Condition()
        self.item = None
        self.done = False
        self.error = None

    def put(self, item):
        with self.condition:
            self.item = item
            self.condition.notify()

    def finish(self, error=None):
        with self.condition:
            self.done = True
            self.error = error
            self.condition.notify()

    def __iter__(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.done or self.item is not None)
                if self.error:
                    raise self.error
                if self.item is None:
                    return
                item, self.item = self.item, None
            yield item


def produce(cap, readings, start, stop, latest):
    try:
        for i, reading in enumerate(readings):
            due = start + (reading.utc_us - readings[0].utc_us) / 1e6
            if stop.wait(max(0, due - time.monotonic())):
                break
            begin = time.monotonic()
            ok, image = cap.read()
            if not ok or image.shape[:2] != (1152, 2048):
                raise ValueError(f"원본 프레임 {i}을 읽지 못했습니다.")
            latest.put((i, reading, image, due, begin, time.monotonic()))
    except Exception as exc:
        latest.finish(exc)
    else:
        latest.finish()


def pack(ext, image, options=()):
    ok, buf = cv2.imencode(ext, image, options)
    if not ok:
        raise ValueError("영상 인코딩 실패")
    return base64.b64encode(buf).decode("ascii")


def predict_buoys(detector, im):
    small = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
    return [(round(hit.u), round(hit.v)) for hit in detector.predict(small)]


def predict(executor, scene, detector, im):
    contacts = executor.submit(predict_buoys, detector, im)
    maps = cv2.resize(scene.predict(im), (640, 360))
    return maps, contacts.result()


def infer(frames, results, stop, executor, scene, detector, stereo=None):
    """Start the next inference while the previous route is drawn and sent."""
    try:
        for item in frames:
            if stop.is_set():
                break
            taken = time.monotonic()
            pair = executor.submit(stereo.measure, item[1], item[2]) if stereo else None
            maps, buoys = predict(executor, scene, detector, item[2])
            measurement = pair.result() if pair else None
            results.put((*item, taken, maps, buoys, time.monotonic(), measurement))
    except Exception as exc:
        results.finish(exc)
    else:
        results.finish()


def ms(start, end):
    return round(1000 * (end - start), 2)


def surface_summary(rows):
    records = [o for r in rows for o in r.get("objects", [])]
    return dict(
        raw_buoys=sum(r.get("raw_buoys", 0) for r in rows),
        rejected_buoys=sum(r.get("rejected_buoys", 0) for r in rows),
        confirmed_buoys=sum(r.get("confirmed_buoys", 0) for r in rows),
        visibility_holds=sum(r.get("visibility", "ok") != "ok" for r in rows),
        cluster_frames=sum(
            any(not z["held"] and len(z["ids"]) > 1 for z in r.get("clusters", ()))
            for r in rows
        ),
        different_buffers=sum(
            any(
                not z["held"] and z["power"]["margin_m"] != z["sail"]["margin_m"]
                for z in r.get("clusters", ())
            )
            for r in rows
        ),
        obstacle_tracks={
            kind: len(
                {
                    o["id"]
                    for o in records
                    if o["status"] == "obstacle" and o["kind"] == kind
                }
            )
            for kind in ("buoy", "floating", "unknown")
        },
    )


def summary(rows, total, elapsed):
    stats = {}
    for key in ("decode_ms", "wait_ms", "ai_ms", "route_ms", "pack_ms", "server_ms"):
        values = [r[key] for r in rows]
        stats[key] = dict(
            mean=round(float(np.mean(values)), 2),
            p50=round(float(np.median(values)), 2),
            p95=round(float(np.percentile(values, 95)), 2),
            max=max(values),
        )
    return dict(
        type="summary",
        total=total,
        processed=len(rows),
        skipped=total - len(rows),
        fps=round(len(rows) / elapsed, 2),
        elapsed_s=round(elapsed, 3),
        timing=stats,
        occupancy_frames=sum(
            r.get("occupancy", {}).get("status") == "ok" for r in rows
        ),
        crest_frames=sum(bool(r.get("occupancy", {}).get("crest_cells")) for r in rows),
        solid_frames=sum(bool(r.get("occupancy", {}).get("solid_cells")) for r in rows),
        routes=sum(bool(r["pixels"]) for r in rows),
        detours=sum(r["detour"] for r in rows),
        replans=sum(r.get("method") == "replan" for r in rows),
        maneuver_holds=sum(
            r.get("method") in ("turn_limit", "slow", "no_maneuver") for r in rows
        ),
        sail_routes=sum(bool(r.get("sail", {}).get("pixels")) for r in rows),
        both=sum(
            bool(r["pixels"]) and bool(r.get("sail", {}).get("pixels")) for r in rows
        ),
        sailing_actions={
            key: sum(
                r.get("sail", {}).get("sailing", {}).get("action") == key for r in rows
            )
            for key in ("hold", "tack", "gybe")
        },
        surface=surface_summary(rows),
    )


class Replay:
    def __init__(self, folder, model, out, material_model=None):
        self.stereo = folder / "stereo"
        if not (self.stereo / "T_cam_left_cam_right.txt").is_file():
            self.stereo = None
        self.video = folder / "cam.mp4"
        with self.video.open("rb") as fp:
            digest = hashlib.sha256()
            for block in iter(lambda: fp.read(1024 * 1024), b""):
                digest.update(block)
        self.sha = digest.hexdigest()
        if self.sha not in (CAM_SHA, MORNING_SHA):
            raise ValueError("Expected the original CANOE sample cam.mp4")
        self.readings = samples(folder)
        self.sequence = (
            "2025-08-21-11-31" if self.sha == MORNING_SHA else "2025-08-21-19-16"
        )
        self.material_model = material_model
        if (self.sha == MORNING_SHA) != (self.readings[0].utc_us == MORNING_START):
            raise ValueError("CANOE video and pose log are from different sequences")
        self.model = model
        self.out = out
        self.lock = threading.Lock()
        self.models = None

    def stream(self, enabled, wind_from_deg=270):
        if type(wind_from_deg) not in (float, int) or not 0 <= wind_from_deg < 360:
            raise ValueError("시험 풍향은 0~359°로 지정하세요.")
        if not self.lock.acquire(blocking=False):
            raise ValueError("다른 창에서 계산 중입니다. 잠시 후 다시 실행하세요.")
        try:
            if not enabled():
                raise ValueError("시연 또는 정지 모드에서만 실행할 수 있습니다.")
            with ThreadPoolExecutor(max_workers=2) as executor:
                yield from self.run(executor, enabled, wind_from_deg)
        except (ImportError, RuntimeError, OSError, cv2.error) as exc:
            raise ValueError(f"실시간 시험 실패 · {exc}") from exc
        finally:
            self.lock.release()

    def run(self, executor, enabled, wind_from_deg):
        init = time.monotonic()
        yield dict(type="loading")
        import torch
        from ..farms.detect import Detector

        if self.models is None:
            torch.set_num_threads(2 if torch.backends.mps.is_available() else 3)
            self.models = Scene(self.model), Detector()
        scene, detector = self.models
        predict(executor, scene, detector, np.zeros((1152, 2048, 3), np.uint8))
        first, last = self.readings[0], self.readings[-1]
        calc = Calculation(
            first,
            last.position,
            Scenario(wind_from_deg=wind_from_deg),
            TEST_POLAR,
            self.material_model,
            StereoReplay(self.stereo) if self.stereo else None,
        )
        folder = self.out / datetime.now().strftime("canoe-%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True)
        meta = dict(
            type="ready",
            wind_from_deg=wind_from_deg,
            polar="CANOE-test-v1",
            total=len(self.readings),
            device=scene.device,
            recording=self.video.name,
            sha256=self.sha,
            sequence=self.sequence,
            occupancy_model="stereo-synthetic-v1" if self.stereo else None,
            material_model="siglip" if self.material_model else None,
            destination=last.position,
            input_hz=round(
                (len(self.readings) - 1) * 1e6 / (last.utc_us - first.utc_us), 3
            ),
            warmup_ms=ms(init, time.monotonic()),
            run=folder.name,
        )
        yield meta
        frames, results = Latest(), Latest()
        stop = threading.Event()
        cap = cv2.VideoCapture(str(self.video))
        rows = []
        start = time.monotonic()
        wall = time.time()
        producer = threading.Thread(
            target=produce, args=(cap, self.readings, start, stop, frames), daemon=True
        )
        worker = threading.Thread(
            target=infer,
            args=(frames, results, stop, executor, scene, detector, calc.occupancy),
            daemon=True,
        )
        worker.start()
        producer.start()
        try:
            with (folder / "frames.jsonl").open("wb") as fp:
                for (
                    i,
                    reading,
                    im,
                    due,
                    begin,
                    decoded,
                    taken,
                    maps,
                    buoys,
                    inferred,
                    measurement,
                ) in results:
                    if not enabled():
                        raise ValueError("입력 모드 변경으로 시험을 종료했습니다.")
                    planning = time.monotonic()
                    info, labels = calc.update(i, reading, im, maps, buoys, measurement)
                    planned = time.monotonic()
                    image = pack(
                        ".jpg",
                        cv2.resize(im, (1088, 612)),
                        [cv2.IMWRITE_JPEG_QUALITY, 87],
                    )
                    # Lossless RGB = class bits, water score, vessel score.
                    mask = pack(
                        ".png", cv2.merge((maps[:, :, 1], maps[:, :, 0], labels))
                    )
                    ready = time.monotonic()
                    info.update(
                        type="frame",
                        due_ms=round(1000 * (wall + (due - start)), 2),
                        decode_ms=ms(begin, decoded),
                        wait_ms=ms(decoded, taken) + ms(inferred, planning),
                        ai_ms=ms(taken, inferred),
                        route_ms=ms(planning, planned),
                        pack_ms=ms(planned, ready),
                        server_ms=ms(due, ready),
                        processed=len(rows) + 1,
                        skipped=i - len(rows),
                        fps=round((len(rows) + 1) / (ready - start), 2),
                    )
                    rows.append(info)
                    fp.write(encode(info) + b"\n")
                    yield dict(info, image=image, mask=mask)
        finally:
            stop.set()
            producer.join()
            worker.join()
            cap.release()
        report = {**meta, **summary(rows, len(self.readings), ready - start)}
        (folder / "summary.json").write_bytes(encode(report))
        yield report
