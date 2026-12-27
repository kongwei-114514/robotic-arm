"""Offline checks for the calibration replay and the guarded joint move."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import arm_cli, fit_calibration, led_calibrate
from scripts.led_calibrate import SAG, measure, recorded_points
from team import ROOT, calibration, kinematics, robot

GRID = ROOT / "data/calib/led_20261212_205629.jsonl"
CAMERA_MOUNT = np.array([199.0, -120.0, 390.0])


class ProfileSelectionTest(unittest.TestCase):
    def test_fit_requires_explicit_samples_and_never_reuses_existing_output(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "bench.json"
        out.write_bytes(calibration.CAL_FILE.read_bytes())
        for args, error in [([], "LED"), (["--only-led-to-tip", "150"], "--out"),
                            ([str(GRID)], "--led-to-flange"),
                            ([str(GRID), "--out", str(out)], "已存在")]:
            with self.subTest(args=args), patch("sys.argv", ["fit_calibration.py", *args]), \
                    redirect_stderr(io.StringIO()) as err, patch.object(fit_calibration, "load_points") as load:
                with self.assertRaises(SystemExit):
                    fit_calibration.main()
                self.assertIn(error, err.getvalue())
                load.assert_not_called()
        self.assertEqual(out.read_bytes(), calibration.CAL_FILE.read_bytes())

    @patch("team.robot.connect")
    def test_replay_never_guesses_a_grid(self, connect):
        for source in (None, "combined report", ["a", "b"]):
            with self.subTest(source=source), patch.object(calibration, "load", return_value=(None, {"source": source})):
                with self.assertRaisesRegex(SystemExit, "--replay FILE"):
                    led_calibrate.replay(Mock(replay="", zone_clear=True))
        connect.assert_not_called()

    @patch("team.robot.connect")
    def test_hover_rejects_pixel_outside_selected_zone_before_connection(self, connect):
        model, info = calibration.load(calibration.CAL_FILE)
        info["zone_px"] = [100, 100, 500, 500]
        args = ["arm_cli.py", "hover-pixel", "900", "600", "--contact-z", "120"]
        with patch.object(calibration, "load", return_value=(model, info)), patch("sys.argv", args):
            with self.assertRaisesRegex(SystemExit, "not on the wooden board"):
                arm_cli.main()
        connect.assert_not_called()


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.points = recorded_points(GRID)

    def test_order_is_high_to_low_with_small_steps(self):
        z = [p["cmd"][2] for p in self.points]
        self.assertEqual(len(z), 48)
        self.assertEqual(z, sorted(z, reverse=True))
        steps = [np.abs(np.subtract(a["command_angles"], b["command_angles"])).max()
                 for a, b in zip(self.points, self.points[1:])]
        self.assertLess(max(steps), 20)

    def test_paths_stay_above_the_layer_and_off_the_camera(self):
        previous = list(robot.HUB_ANGLES)
        for p in self.points:
            path = kinematics.joint_path(previous, p["command_angles"])
            self.assertGreater(path[:, 2].min(), p["cmd"][2] - SAG)
            self.assertGreater(np.linalg.norm(path - CAMERA_MOUNT, axis=1).min(), 100)
            previous = p["command_angles"]


class MeasureTest(unittest.TestCase):
    @patch("scripts.led_calibrate.time.sleep")
    def test_incomplete_matrix_is_measured_again(self, _):
        good = {"dots": 25}
        with patch("scripts.led_calibrate.calibration.detect_led", side_effect=[{"dots": 1}, None, good]) as detect:
            self.assertIs(measure(Mock(), Mock())[2], good)
            self.assertEqual(detect.call_count, 3)


class ToolCenterTest(unittest.TestCase):
    def test_offset_cup_reaches_the_measured_block_center(self):
        center = np.array([152.57, 4.97, 23.0])
        cup = np.array([9.097, -0.901, 81.037])
        angles = kinematics.ik_tool_tip(center, cup, tilt=-8.0)
        self.assertIsNotNone(angles)
        transform = kinematics.flange_transform(angles)
        measured = transform[:3, 3] + transform[:3, :3] @ cup
        np.testing.assert_allclose(measured, center, atol=0.25)


class SafeMoveTest(unittest.TestCase):
    def arm(self, *readings):
        mc = Mock()
        last = list(readings[-1])
        values = [list(r) for r in readings]
        mc.get_angles.side_effect = lambda: values.pop(0) if values else last
        mc.get_coords.side_effect = lambda: [150.0, 0.0, 240.0, 180.0, 0.0, -45.0]
        clock = iter(np.arange(0, 1000, 0.2))
        for target, value in (("time.sleep", Mock()), ("time.time", lambda: float(next(clock)))):
            p = patch(f"team.robot.{target}", value)
            p.start()
            self.addCleanup(p.stop)
        return mc

    def test_low_path_is_refused_without_motion(self):
        mc = self.arm(robot.HUB_ANGLES)
        low = next(p for p in recorded_points(GRID) if p["cmd"][2] == 142)
        with self.assertRaisesRegex(RuntimeError, "not moving"):
            robot.move_joints_safe(mc, low["command_angles"])
        mc.send_angles.assert_not_called()

    def test_arrives(self):
        target = [a + 5 for a in robot.HUB_ANGLES]
        angles, _ = robot.move_joints_safe(self.arm(robot.HUB_ANGLES, target), target)
        self.assertEqual(angles, target)

    def test_stray_joint_stops_the_arm(self):
        stray = list(robot.HUB_ANGLES)
        stray[0] -= 20
        mc = self.arm(robot.HUB_ANGLES, stray)
        with self.assertRaisesRegex(RuntimeError, "unexpected motion"):
            robot.move_joints_safe(mc, [a + 5 for a in robot.HUB_ANGLES])
        mc.stop.assert_called_once()

    def test_sagged_joint_is_sent_there_again(self):
        target = [a + 5 for a in robot.HUB_ANGLES]
        sagged = [*target[:3], target[3] - 10, *target[4:]]
        mc = self.arm(robot.HUB_ANGLES, *[sagged] * 12, target)
        self.assertEqual(robot.move_joints_safe(mc, target)[0], target)
        self.assertIn(mc.send_angles.call_count, (2, 3))
        mc.stop.assert_not_called()

    def test_sunk_arm_may_go_up(self):
        low = next(p for p in recorded_points(GRID) if p["cmd"][2] == 142)["command_angles"]
        self.assertEqual(robot.move_joints_safe(self.arm(low, robot.HUB_ANGLES), robot.HUB_ANGLES)[0], list(robot.HUB_ANGLES))

    def test_stuck_arm_is_reported(self):
        mc = self.arm(robot.HUB_ANGLES)
        with self.assertRaisesRegex(RuntimeError, "not reached"):
            robot.move_joints_safe(mc, [a + 15 for a in robot.HUB_ANGLES])
        mc.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
