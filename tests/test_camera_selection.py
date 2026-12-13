"""Camera selection must not fall back to the wrong workbench lens."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from team import camera, config


class CameraSelectionTest(unittest.TestCase):
    def test_explicit_index_never_scans(self):
        self.assertEqual(camera._camera_order(0, 3), [0, 0, 0])

    @patch("team.config.load_local", return_value={"camera": {"index": 3}})
    def test_local_index_never_scans(self, _):
        self.assertEqual(camera._camera_order(None, 2), [3, 3])

    @patch("team.config.load_local", return_value={"camera": {"usb_vid": 0x32E4}})
    def test_partial_usb_id_fails(self, _):
        with self.assertRaises(SystemExit):
            config.camera_index()

    @patch("team.config.load_local", return_value={
        "camera": {"usb_vid": 0x32E4, "usb_pid": 0x9422, "index": 1}
    })
    @patch("cv2_enumerate_cameras.enumerate_cameras")
    def test_usb_match_must_be_unique(self, enumerate_devices, _):
        target = SimpleNamespace(vid=0x32E4, pid=0x9422, index=4)
        other = SimpleNamespace(vid=0x32E4, pid=0x9420, index=1)
        enumerate_devices.return_value = [target, other]
        self.assertEqual(camera._camera_order(None, 2), [4, 4])
        for devices in ([other], [target, target]):
            enumerate_devices.return_value = devices
            with self.assertRaises(SystemExit):
                config.camera_index()
