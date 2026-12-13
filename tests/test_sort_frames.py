"""Synthetic worktop checks, no access to the camera or controller."""

import unittest
from unittest.mock import Mock

import numpy as np

from scripts.sort_blocks import (
    APPROACH_Z,
    PICK_CENTERS,
    cat_route,
    intrusion,
    lift_confirmed,
    plan_route,
    tip,
)


class ImageChangeTest(unittest.TestCase):
    def setUp(self):
        self.background = np.zeros((1080, 1920, 3), np.uint8)
        self.background[::2] = 160
        self.pose = cat_route(163, -111)[0][172]
        model = Mock()
        model.project.return_value = np.array([[930.0, 615.0]])
        model.camera_center.return_value = np.array([199.0, -120.0, 318.57])
        self.carried = (model, self.pose, "cat")

    def test_light_change_at_red_bin(self):
        self.background[300:508, 1470:1581] = [88, 67, 215]
        frame = self.background.copy()
        frame[300:508, 1470:1581] = [54, 39, 147]
        intrusion(frame, [self.background])
        # A new patch of another colour at that same location still trips.
        frame[300:508, 1470:1581] = [85, 100, 149]
        with self.assertRaisesRegex(RuntimeError, "unexpected change"):
            intrusion(frame, [self.background])

    def test_block_must_be_in_projected_position(self):
        frame = self.background.copy()
        frame[605:655, 920:985] = [52, 46, 160]
        intrusion(frame, [self.background], self.carried)
        with self.assertRaisesRegex(RuntimeError, "unexpected change"):
            intrusion(frame, [self.background])
        frame[55:125, 54:144] = [52, 46, 160]
        with self.assertRaisesRegex(RuntimeError, "unexpected change"):
            intrusion(frame, [self.background], self.carried)


class MotionTest(unittest.TestCase):
    def test_each_route_covers_the_requested_bin(self):
        for name, expected in [("cat", [187, 47]), ("clock", [118, -270])]:
            with self.subTest(block=name):
                route = plan_route(name, PICK_CENTERS[name])
                self.assertLess(np.linalg.norm(tip(route.cross[-1], 96.24)[:2] - expected), 5.0)
                self.assertTrue(np.allclose(route.approach[-1], route.heights[APPROACH_Z[name][0]]))
                self.assertTrue(np.allclose(route.back[0], route.cross[-2]))

    def test_moved_block_requires_new_plan(self):
        with self.assertRaisesRegex(RuntimeError, "pick location moved"):
            plan_route("cat", [142, -123])

    def test_lift_observations(self):
        # An excellent match to an unmoved texture means the block stayed put.
        self.assertTrue(lift_confirmed((0.9149, 9, 21, 1.16)))
        self.assertTrue(lift_confirmed((0.9015, 7, 16, 1.12)))
        self.assertFalse(lift_confirmed((0.9628, 0, 0, 1.0)))
        self.assertFalse(lift_confirmed((0.7424, 0, 0, 1.0)))
