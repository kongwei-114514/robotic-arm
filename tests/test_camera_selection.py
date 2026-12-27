"""Camera selection must not fall back to the wrong workbench lens."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from team import camera, config


class CameraSelectionTest(unittest.TestCase):
    @patch("team.config.load_local", return_value={"camera": {"index": 3}})
    def test_local_index(self, _):
        self.assertEqual(config.camera_index(), 3)

    def test_black_pictures_are_followed_by_opening_again(self):
        black, good = np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 90, np.uint8)
        caps = [Mock(read=Mock(return_value=(True, f))) for f in (black, black, black, good)]
        with patch("team.camera._open_capture", side_effect=[caps[0], None, *caps[1:]]):
            cam = camera.Camera(0).open()
        self.assertIs(cam.cap, caps[3])
        for cap in caps[:3]:
            cap.release.assert_called_once()

    @patch("team.config.load_local", return_value={
        "camera": {"usb_vid": 0x32E4, "usb_pid": 0x9422, "index": 1}
    })
    @patch("cv2_enumerate_cameras.enumerate_cameras")
    def test_usb_match(self, enumerate_devices, _):
        target = SimpleNamespace(vid=0x32E4, pid=0x9422, index=4)
        other = SimpleNamespace(vid=0x32E4, pid=0x9420, index=1)
        enumerate_devices.return_value = [target, other]
        self.assertEqual(config.camera_index(), 4)
        enumerate_devices.return_value = [other]
        with self.assertRaises(SystemExit):
            config.camera_index()

    @patch("team.config.load_local", return_value={
        "camera": {"usb_vid": 0x32E4, "usb_pid": 0x9422, "usb_path": "USB-PORT-B"}
    })
    @patch("cv2_enumerate_cameras.enumerate_cameras")
    def test_usb_path_selects_one_of_two_identical_cameras(self, enumerate_devices, _):
        other = SimpleNamespace(vid=0x32E4, pid=0x9422, path="usb-port-a", index=1)
        target = SimpleNamespace(vid=0x32E4, pid=0x9422, path="usb-port-b", index=2)
        enumerate_devices.return_value = [other, target]
        self.assertEqual(config.camera_index(), 2)
        target.index = 5
        self.assertEqual(config.camera_index(), 5)
        enumerate_devices.return_value = [other]
        with self.assertRaises(SystemExit):
            config.camera_index()
