"""Regression tests for an inclined camera and the removable suction head. No robot or API."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import main
from scripts.fit_block_plane import fit_plane
from team import ROOT, blocks, calibration, config, kinematics, picker, robot


class BenchModelTest(unittest.TestCase):
    def test_local_and_explicit_profile_precedence(self):
        with patch.object(config, "load_local", return_value={"bench": {"calibration": "runs/local.json"}}):
            self.assertEqual(config.active_calibration(), ROOT / "runs/local.json")
            self.assertEqual(config.active_calibration(Path("other.json")), Path("other.json"))

    def test_unselected_bench_does_not_use_the_archived_profile(self):
        for local in ({}, {"bench": "lab"}, {"bench": {}}, {"bench": {"calibration": "  "}}):
            with self.subTest(local=local), patch.object(config, "load_local", return_value=local):
                with self.assertRaisesRegex(SystemExit, "--calibration"):
                    calibration.load()

    def test_invalid_selection_stops_before_opening_devices(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        broken = directory / "broken.json"
        broken.write_text('{"model": {}}', encoding="utf-8")
        # Even if a local profile is set, a bad command-line override must not fall back.
        settings = {"bench": {"calibration": str(calibration.CAL_FILE)}}
        camera = self.enterContext(patch("main.camera.Camera"))
        connect = self.enterContext(patch("main.robot.connect"))
        with patch.object(config, "load_local", return_value=settings):
            for f in (directory / "missing.json", directory, broken):
                with self.subTest(path=f), patch("sys.argv", ["main.py", "--calibration", str(f)]):
                    with self.assertRaisesRegex(SystemExit, "标定文件"):
                        main.main()
        camera.assert_not_called()
        connect.assert_not_called()

    def test_reference_photo_follows_the_selected_profile(self):
        profile = Path("profiles/a.json")
        self.assertEqual(config.reference_photo(profile, {}), Path("profiles/a.empty.jpg"))
        info = {"background": "runs/reference.jpg"}
        self.assertEqual(config.reference_photo(profile, info), ROOT / info["background"])
        self.assertEqual(config.reference_photo(profile, info, Path("b.jpg")), Path("b.jpg"))

    def test_save_empty_then_switch_workbenches(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        a, b = directory / "a.json", directory / "b.json"
        for profile in (a, b):
            profile.write_bytes(calibration.CAL_FILE.read_bytes())
        camera = self.enterContext(patch("main.camera.Camera"))
        connect = self.enterContext(patch("main.robot.connect"))
        camera.return_value.__enter__.return_value.frame.return_value = np.zeros((20, 30, 3), np.uint8)
        with patch("sys.argv", ["main.py", "--calibration", str(a), "--save-empty"]):
            main.main()
        self.assertTrue((directory / "a.empty.jpg").is_file())
        camera.return_value.__exit__.assert_called_once()
        with patch("sys.argv", ["main.py", "--calibration", str(b)]), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                main.main()
        self.assertIn("b.empty.jpg", err.getvalue())
        camera.assert_called_once()
        connect.assert_not_called()

    def test_optical_plane_and_camera_ray_intersect(self):
        m, info = calibration.load(calibration.CAL_FILE)
        xyz = [147., -83., -47.9]
        uv = m.project([xyz])[0]
        approx = m.to_plane([uv], -50.)[0]
        info["optical_top_plane"] = {"coefficients": [.1, 0., -62.6], "bounds_mm": [-50., -45.]}
        b = blocks.apply_top_plane(m, info, {"xy": approx, "uv": uv})
        np.testing.assert_allclose(b["xy"], xyz[:2], atol=.02)
        self.assertAlmostEqual(blocks.top_z(info, b), xyz[2], places=2)

    def test_camera_only_profile_allows_preview_but_cannot_move_arm(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        profile = folder / "bench.json"
        profile.write_bytes(calibration.CAL_FILE.read_bytes())
        main.camera.write_jpg(profile.with_suffix(".empty.jpg"), np.zeros((20, 30, 3), np.uint8))
        argv = ["main.py", "--calibration", str(profile)]
        connect = self.enterContext(patch("main.robot.connect"))
        camera = self.enterContext(patch("main.camera.Camera"))
        with patch("sys.argv", argv), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                main.main()
        for field in ("tool_center_in_flange_mm", "pick_heights_mm", "bin_layout"):
            self.assertIn(field, err.getvalue())
        camera.assert_not_called()
        with patch("sys.argv", [*argv, "--look"]), patch("main.run_session") as preview:
            main.main()
            preview.assert_called_once()
        connect.assert_not_called()

    def test_broken_edges_need_a_visible_label_on_white_board(self):
        # Neighbouring cube sides sometimes enclose a brownish shadow.
        model = Mock()
        model.to_plane.side_effect = lambda uv, z: np.asarray(uv) / 2.
        model.project.side_effect = lambda xyz: 2. * np.asarray(xyz)[:, :2]
        info = dict(zone_px=[0, 0, 320, 320], block_top_model_z_mm=-45., white_board_faces=True)
        empty = np.full((320, 320, 3), 230, np.uint8)
        frame = empty.copy()
        cv2.rectangle(frame, (120, 120), (198, 198), (107, 129, 160), -1)
        self.assertEqual(len(blocks.find_blocks(frame, empty, model, info)), 1)
        for i in (120, 198):
            cv2.line(frame, (150, i), (168, i), (230, 230, 230), 10)
            cv2.line(frame, (i, 150), (i, 168), (230, 230, 230), 10)
        self.assertEqual(blocks.find_blocks(frame, empty, model, info), [])
        cv2.circle(frame, (159, 159), 14, (22, 45, 199), -1)
        self.assertEqual(len(blocks.find_blocks(frame, empty, model, info)), 1)

    def test_fit_uses_observations_not_a_fixed_height(self):
        rows = [dict(xy=[x, y], z=.05*x-.01*y-55) for x in (150, 170, 210) for y in (-35, 35)]
        fit = fit_plane(rows)
        np.testing.assert_allclose(fit["coefficients"], [.05, -.01, -55], atol=1e-6)
        self.assertLess(np.abs(fit["loo_errors_mm"]).max(), 1e-6)


class ContactTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("team.picker.time.sleep"))
        self.xy = np.array([199.5, -40.])
        data = dict(led_to_tip_mm=152.447, led_to_flange_mm=71.41,
                    tool_center_in_flange_mm=[9.097, -.901, 81.037],
                    pick_heights_mm=dict(hover=116.04, lowest=96.03, push_to=101.03,
                                         approach=[112.04, 108.04, 105.04], contact_max=107.04,
                                         settle_seconds=.8))
        self.p = picker.Picker(Mock(), None, None, data)
        self.p.z = self.p.hover_read
        self.p.log = Mock()

    def replay(self, readings):
        values = iter(readings)

        def step(xy, z, *args, **kwargs):
            self.p.last_angles = self.p.angles_for(*xy, z)
            return [0., 0., next(values)], xy

        self.p.go = Mock(side_effect=step)
        self.p.pose = Mock(return_value=([0.]*6, [0., 0., readings[-1]], self.xy))
        self.p.height_correction = Mock(return_value=0.)
        return self.p.calibrated_descent(self.xy)[1]

    def test_drift_after_pump_start_corrected_once_before_descent(self):
        # Reproduce the second apple's measured free-air drift after pump start.
        drift = np.array([-3.66, -.61])
        self.p.go = Mock(return_value=([0., 0., 118.8], self.xy + .35 * drift))
        c, tip = self.p._trim_hover(self.xy, [0., 0., 118.96], self.xy + drift)
        self.p._trim_hover(self.xy, c, self.xy + drift)
        self.p.go.assert_called_once()
        np.testing.assert_allclose(self.p.offset, -.65 * drift)
        self.assertLess(np.linalg.norm(tip - self.xy), 2.)

    def test_no_sideways_correction_at_contact_or_outside_reach(self):
        self.p.go = Mock()
        self.p._trim_hover(self.xy, [0., 0., 106.], self.xy + [6., 0.])
        self.p._trim_hover(self.xy, [0., 0., 117.], self.xy + [12., 0.])
        self.p.angles_for = Mock(return_value=None)
        self.p._trim_hover(self.xy, [0., 0., 117.], self.xy + [5., 0.])
        self.p.go.assert_not_called()
        np.testing.assert_array_equal(self.p.offset, np.zeros(2))

    def test_pump_drift_outside_block_aborts_before_descent(self):
        self.p.go = Mock(return_value=([0., 0., 116.], self.xy + [12., 0.]))
        self.assertFalse(self.p.calibrated_descent(self.xy)[1])
        self.p.go.assert_called_once()

    def test_reference_contact_never_adds_hover_sag_to_push_target(self):
        self.assertTrue(self.replay([113.44, 110., 108.8, 107.6, 105.1]))
        self.assertEqual(self.p.go.call_args.args[1], 101.03)
        self.assertTrue(self.p.go.call_args.kwargs["single"])

    def test_resistance_above_seal_band_is_not_enough(self):
        self.assertFalse(self.replay([113.44, 113.1, 111.3, 109.9, 109.22]))

    def test_no_contact_in_free_air(self):
        self.assertFalse(self.replay([116., 112., 108., 105., 101.]))

    def test_active_voltage_warning_stops_before_motion(self):
        self.p.info["start_checks"] = dict(min_v=[6.]*6, max_v=[13.]*6)
        self.p.hub_angles = [0.]*6
        self.p.pose = Mock(return_value=([0.]*6, kinematics.fk([0.]*6), self.xy))
        mc = self.p.mc
        mc.is_moving.return_value = mc.get_error_information.return_value = mc.is_free_mode.return_value = 0
        mc.is_power_on.return_value = mc.is_all_servo_enable.return_value = 1
        mc.get_servo_voltages.return_value = [12.4]*3 + [7.7]*3
        mc.get_servo_data.side_effect = [1, 1, 0, 0, 0, 0]
        with self.assertRaises(robot.Blocked):
            self.p.check_start()
        mc.send_angles.assert_not_called()
        mc.set_basic_output.assert_not_called()

    def test_release_requires_a_changed_cup_and_bin_in_the_same_view(self):
        model = Mock()
        model.project.side_effect = lambda points: np.asarray(points)[:, :2]
        destination = {"center": [105., 95.], "deg": 0.}
        corners = [[x, y, z] for x in (145., 177.) for y in (80., 108.) for z in (120., 160.)]
        info = {"led_to_flange_mm": 71.41}
        empty = np.full((200, 200, 3), 40, np.uint8)
        holding = empty.copy()
        holding[80:109, 145:178] = (30, 70, 220)
        deposited = empty.copy()
        deposited[80:110, 94:120] = (30, 70, 220)
        self.assertTrue(picker.release_evidence(empty, holding, deposited, model, info, destination, corners)["confirmed"])
        self.assertFalse(picker.release_evidence(empty, holding, holding, model, info, destination, corners)["confirmed"])
        self.assertFalse(picker.release_evidence(empty, holding, empty, model, info, destination, corners)["confirmed"])
        self.assertFalse(picker.release_evidence(deposited, holding, deposited, model, info, destination, corners)["confirmed"])

    def test_verification_needs_a_bin_change_and_clear_source(self):
        model = Mock()
        model.project.return_value = np.array([[5, 5], [5, 95], [95, 95], [95, 5]])
        empty = np.zeros((100, 100, 3), np.uint8)
        taken = empty.copy()
        taken[24:69, 25:70, 2] = 180
        info = {"bin_layout": {"rim_z_mm": 102.}}
        destination = dict(center=[136., -148.], deg=0.)
        block = dict(xy=self.xy)
        ok = picker.check_transfer(empty, taken, model, info, block, destination, [])
        fail = picker.check_transfer(taken, taken, model, info, block, destination, [dict(xy=self.xy + [16, -4])])
        self.assertTrue(ok["bin_changed"] and not ok["source_occupied"])
        self.assertTrue(fail["source_occupied"] and not fail["bin_changed"])

    def test_height_correction_matches_the_tool_transform(self):
        q = self.p.angles_for(*self.xy, 116.)
        t = kinematics.flange_transform(q)
        self.assertAlmostEqual(t[2, 3] + self.p.height_correction(q), 116., delta=.25)
        self.p.tilt = -12.
        q = self.p.angles_for(142.5, 22., 105.)
        t = kinematics.flange_transform(q)
        np.testing.assert_allclose(t[:3, 3] + t[:3, :3] @ self.p.tool_center,
                                   [142.5, 22., 105.-self.p.tool], atol=.25)


if __name__ == "__main__":
    unittest.main()
