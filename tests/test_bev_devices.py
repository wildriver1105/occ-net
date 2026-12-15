"""Camera setup does not require SeaTalk, a physical camera or a running model."""

from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from occnet.bev import devices
from occnet.bev.profile import Profile
from occnet.bev.server import Dashboard
from occnet.capture import Frame
from occnet.devices import Device

PROFILE = Path(__file__).resolve().parents[1] / "configs/vessel.yaml"
BUILTIN = Device(0, "MacBook Camera", "builtin")
PHONE = Device(1, "iPhone Camera", "iphone")


class CameraSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = Profile.load(PROFILE)
        self.app = Dashboard(self.profile, self.root)
        self.addCleanup(self.app.close)
        scan = patch.object(
            devices,
            "list_devices",
            return_value=[
                BUILTIN,
                PHONE,
                Device(2, "Capture screen 0", "other", True),
                Device(3, "Desk View", "other"),
            ],
        )
        self.scan = scan.start()
        self.addCleanup(scan.stop)

    def test_discovery_and_preview_validation(self):
        with patch.object(devices, "CameraRig") as rig:
            self.assertEqual(devices.scan(), [BUILTIN, PHONE])
            for index, name in [
                (False, BUILTIN.name),
                (1, BUILTIN.name),
                (2, "Capture screen 0"),
                (3, "Desk View"),
                (0, None),
            ]:
                with self.assertRaises(ValueError):
                    next(self.app.preview(dict(index=index, name=name)))
            rig.assert_not_called()
            self.assertFalse(self.app.preview_lock.locked())

    def test_video_preview_releases_camera_without_saving(self):
        with patch.object(devices, "CameraRig") as rig:
            rig.return_value.read.return_value = {
                "preview": Frame(np.zeros((360, 640, 3), np.uint8), time.monotonic(), 0)
            }
            with closing(self.app.preview(asdict(PHONE))) as frames:
                self.assertTrue(next(frames)["frame"].startswith("/9j/"))
                self.assertTrue(self.app.preview_lock.locked())
                self.assertEqual(rig.call_args.args[0]["preview"], PHONE)
            rig.return_value.stop.assert_called_once()
            self.assertFalse(self.app.preview_lock.locked())
            self.assertFalse(list(self.root.iterdir()))

    def test_open_failure_and_busy(self):
        with patch.object(devices, "CameraRig") as rig:
            rig.return_value.start.side_effect = RuntimeError("permission denied")
            with self.assertRaisesRegex(ValueError, "권한"):
                next(self.app.preview(asdict(BUILTIN)))
            rig.return_value.stop.assert_called_once()
            self.assertFalse(self.app.preview_lock.locked())
            with patch.object(self.app, "worker") as worker:
                self.app.mode = "live"
                worker.is_alive.return_value = True
                with self.assertRaisesRegex(ValueError, "수신"):
                    next(self.app.preview(asdict(PHONE)))
            rig.assert_called_once()

    def test_save_reorder_disconnect_and_duplicate(self):
        cam = self.profile.cameras["bow"]
        cam.device_name = BUILTIN.name
        self.app.control(
            dict(mode="stop", profile=asdict(self.profile), check_devices=True)
        )
        saved = Profile.load(self.root / "vessel.yaml")
        self.assertEqual(devices.assignments(saved), {"bow": BUILTIN})
        moved = Device(4, BUILTIN.name, "builtin")
        self.scan.return_value = [Device(0, "USB", "other"), moved]
        self.assertEqual(devices.assignments(saved), {"bow": moved})
        with self.assertRaisesRegex(ValueError, "번호"):
            self.app.control(
                dict(mode="stop", profile=asdict(saved), check_devices=True)
            )
        saved.cameras["starboard"].device = 4
        with self.assertRaisesRegex(ValueError, "같은 카메라"):
            devices.assignments(saved)
        self.scan.return_value = [PHONE]
        with self.assertRaisesRegex(ValueError, "연결"):
            devices.assignments(saved)
        self.assertFalse(list(self.root.glob("prior-*")))

    def test_ambiguous_names_and_unassigned_mounts(self):
        self.scan.return_value = [Device(i, "USB Camera", "other") for i in range(2)]
        for i, cam in enumerate(self.profile.cameras.values()):
            cam.device = i
            cam.device_name = "USB Camera"
        picked = devices.assignments(self.profile)
        self.assertEqual([d.index for d in picked.values()], [0, 1])
        self.assertTrue(all(d.name == "" for d in picked.values()))
        for cam in self.profile.cameras.values():
            cam.device = None
        with self.assertRaises(ValueError):
            Profile.parse(asdict(self.profile))
        for cam in self.profile.cameras.values():
            cam.device_name = None
        self.assertEqual(devices.assignments(self.profile), {})
        with self.assertRaisesRegex(ValueError, "배정"):
            self.app.control(dict(mode="live", host="127.0.0.1", port=11050))
