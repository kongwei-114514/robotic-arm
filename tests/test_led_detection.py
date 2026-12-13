"""Offline checks for the camera's 5x5 Atom LED difference detector."""
import unittest

import cv2
import numpy as np

from team.calibration import detect_led


class LedDetectionTest(unittest.TestCase):
    def test_small_fragment_does_not_move_center(self):
        for radius in (4, 10, 17):
            with self.subTest(radius=radius):
                off = np.zeros((360, 360, 3), np.uint8)
                on = off.copy()
                for i in range(-2, 3):
                    for j in range(-2, 3):
                        cv2.circle(on, (180 + i * 4 * radius, 180 + j * 4 * radius),
                                   radius, (0, 210, 0), -1)
                # A disconnected 2x2 patch next to the bottom-right dot.
                x = 180 + 10 * radius
                y = 180 + 8 * radius
                on[y:y+2, x:x+2, 1] = 140
                result = detect_led(on, off)
                self.assertEqual(result["dots"], 25)
                np.testing.assert_allclose(result["uv"], [180, 180], atol=0.01)

    def test_no_change_means_no_detection(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[10:40, 20:60, 1] = 255
        self.assertIsNone(detect_led(frame, frame))

    def test_does_not_discard_an_extra_full_size_dot(self):
        off = np.zeros((200, 200, 3), np.uint8)
        on = off.copy()
        for i in range(26):
            cv2.circle(on, (20 + (i % 5) * 24, 20 + (i // 5) * 24), 6, (0, 255, 0), -1)
        self.assertEqual(detect_led(on, off)["dots"], 26)
