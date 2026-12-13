"""Reproduce the archived 48-point fit without the robot or the original images."""

import unittest

import numpy as np

from scripts.fit_calibration import load_points
from team import ROOT, calibration, kinematics


class CalibrationGridTest(unittest.TestCase):
    def test_grid_projection(self):
        path = ROOT / "data/calib/led_20261212_205629.jsonl"
        meta, xyz, uv, ids = load_points([path], led_to_flange=71.41)
        self.assertEqual(len(set(ids)), 48)
        errors = calibration.loo_errors("dlt", xyz, uv, tuple(meta["image_size"]))
        self.assertAlmostEqual(float(errors.mean()), 0.14, places=2)
        self.assertAlmostEqual(float(errors.max()), 0.41, places=2)

    def test_vertical_tool_and_legacy_points(self):
        q = [0., 0., -90., 0., 0., 0.]
        p = kinematics.fk(q)
        np.testing.assert_allclose(kinematics.led_position(p, q, 71.41), p, atol=1e-6)
        np.testing.assert_allclose(kinematics.led_position(p, None, 0.), p)
        with self.assertRaises(ValueError):
            kinematics.led_position(p, None, 71.41)
