"""Resolve AVFoundation inputs at connection time, independently of vessel geometry."""

from dataclasses import replace
import subprocess
import time

import cv2

from ..capture import CameraRig, CaptureConfig
from ..devices import list_devices, FFmpegMissing
from .engine import jpeg


def scan():
    try:
        return [device for device in list_devices() if device.usable]
    except subprocess.TimeoutExpired as exc:
        raise ValueError("카메라 검색 시간이 초과됐습니다. 다시 검색하세요.") from exc
    except FFmpegMissing as exc:
        raise ValueError("카메라 검색에 필요한 FFmpeg를 설치하세요.") from exc


def resolve(devices, index, name=None):
    if type(index) is not int or index < 0:
        raise ValueError("장치 번호를 확인하세요.")
    if name is not None:
        matches = [d for d in devices if d.name == name]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"{name} 연결을 확인하고 다시 검색하세요.")
    for device in devices:
        if device.index == index and (name is None or name == device.name):
            return device
    raise ValueError(f"장치 {index}을 찾을 수 없습니다. 카메라 설정을 확인하세요.")


def selector(devices, device):
    # FFmpeg selects by name prefix. Use the verified index for ambiguous names.
    name = device.name
    if (
        ":" in name
        or name[:1].isdigit()
        or sum(d.name.startswith(name) for d in devices) != 1
    ):
        return replace(device, name="")
    return device


def assignments(profile):
    cameras = {n: c for n, c in profile.cameras.items() if c.device is not None}
    if not cameras:
        return {}
    devices = scan()
    result = {}
    used = set()
    for mount, camera in cameras.items():
        d = resolve(devices, camera.device, camera.device_name)
        if d.index in used:
            raise ValueError("같은 카메라가 두 위치에 지정됐습니다. 다시 배정하세요.")
        used.add(d.index)
        result[mount] = selector(devices, d)
    return result


def preview(index, name):
    """One short, unrecorded preview, without a gateway or synthetic pose."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("먼저 카메라를 선택하세요.")
    devices = scan()
    device = resolve(devices, index, name)
    if device.index != index:
        raise ValueError("장치 번호가 바뀌었습니다. 다시 검색하세요.")
    rig = CameraRig(
        {"preview": selector(devices, device)},
        CaptureConfig(backend="ffmpeg", startup_timeout=8),
    )
    try:
        rig.start()
        end = time.monotonic() + 60
        last = None
        while time.monotonic() < end:
            bundle = rig.read()
            if not bundle or time.monotonic() - bundle["preview"].timestamp > 2:
                raise ValueError("카메라가 응답하지 않습니다. 연결을 확인하세요.")
            frame = bundle["preview"]
            if frame.index != last:
                last = frame.index
                image = cv2.resize(
                    frame.image, (640, 360), interpolation=cv2.INTER_AREA
                )
                yield {"frame": jpeg(image)}
            time.sleep(0.12)
    except (OSError, RuntimeError, cv2.error) as exc:
        raise ValueError(
            "영상을 열 수 없습니다. macOS 카메라 권한, 다른 앱의 사용 여부와 "
            "1280×720 30fps 지원 여부를 확인하세요."
        ) from exc
    finally:
        rig.stop()
