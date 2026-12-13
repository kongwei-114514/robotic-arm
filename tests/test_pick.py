"""Pick logic against a simulated arm and block, and the block locator on drawn cubes."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from team import bins, blocks, calibration, kinematics, picker, robot

XY = np.array([149.0, -104.3])


class FakeArm:
    """Ends short of the command like the real arm, and is held up by a springy surface at `top`."""

    # reading - command at Z142_R4_C2 of data/calib/led_20261212_205629.jsonl
    SAG = np.array([-1.21, -0.68, -1.58, -1.43, -0.70, -0.51])

    def __init__(self, top=119.5, sag=1.0, at=XY):
        self.at = at
        self.q, self.top, self.sag = list(robot.HUB_ANGLES), top, self.SAG * sag
        self.backlash, self.last = 0.0, list(robot.HUB_ANGLES)
        self.lowest, self.outputs, self.visited = 999.0, [], []

    def send_angles(self, target, speed):
        target = np.array(target, float)
        q = target + self.sag
        if target[2] < self.last[2]:  # J3 stops elsewhere when it comes from the other side
            q[2] += self.backlash
        self.last = target
        z = kinematics.fk(q)[2]
        if z < self.top and np.linalg.norm(kinematics.fk(q)[:2] - self.at) < 25:
            lift = 0.7 * (self.top - z)  # the surface pushes straight up
            q = q + (kinematics.ik_tip(*self.at, 54) - kinematics.ik_tip(*self.at, 44)) / 10 * lift
        self.q = q.tolist()
        self.visited.append(self.q)
        self.lowest = min(self.lowest, float(kinematics.fk(q)[2]))

    def get_angles(self):
        return list(self.q)

    def get_coords(self):
        return [*kinematics.fk(self.q), 180.0, 0.0, -45.0]

    def set_basic_output(self, pin, value):
        self.outputs.append((pin, value))

    def stop(self):
        raise AssertionError("the arm was stopped")


RECORDED = {  # runs of 2026-12-13, command z: (reading, tip error x, y)
    "pick_003616": {
        160: (152.3, -0.5, -0.8), 156: (151.4, 2.2, -1.6), 152: (146.8, 1.3, -2.3), 148: (143.6, 1.8, -2.4), 144: (139.5, 2.0, -2.7),
        140: (135.4, 1.7, -2.6), 136: (132.2, 2.4, -2.6), 132: (128.0, 2.2, -2.5), 130: (127.1, 4.0, -2.3), 128: (123.8, 2.2, -2.3),
        127: (124.6, 3.7, -2.2), 125: (121.6, 3.1, -2.2), 124: (119.8, 2.7, -1.5), 123: (119.5, 3.3, -1.7), 122: (118.9, 3.6, -1.4),
        121: (119.5, 4.5, -1.7), 120: (118.9, 5.3, -1.9),
    },
    "pick_003848": {
        160: (153.2, 0.8, 0.4), 156: (150.9, 2.1, -0.5), 152: (147.7, 0.3, -0.8), 148: (143.5, 0.2, -0.8), 144: (139.3, -0.0, -0.6),
        140: (136.0, 1.0, -1.1), 136: (131.7, -1.2, -0.2), 132: (128.4, 0.9, -0.4), 130: (126.5, 1.1, -0.4), 128: (124.3, 0.9, -0.6),
        126: (122.7, 1.4, 0.0), 125: (123.2, 2.3, -0.1), 124: (124.1, 3.8, -0.2), 122: (119.4, 2.4, 0.4), 121: (119.0, 2.9, 0.3),
        120: (119.0, 2.9, 0.4), 119: (118.1, 3.9, 0.3),
    },
    "pick_004755": {
        160: (153.1, 0.7, -0.3), 156: (153.6, 2.9, -1.3), 152: (147.9, -1.6, -1.1), 148: (143.7, -0.7, -1.3), 144: (139.0, -1.5, -1.0),
        140: (136.9, 1.3, -1.1), 136: (135.3, 0.6, -1.5), 132: (128.7, -2.1, -0.9), 130: (126.2, -0.3, 1.0), 128: (125.4, 1.2, 1.2),
        126: (123.1, 1.1, 1.3), 125: (123.9, 2.5, 1.3), 124: (120.9, 0.8, 1.2), 123: (119.4, 0.6, 2.2), 122: (119.4, 1.9, 2.0),
        121: (119.3, 2.0, 2.2), 120: (118.7, 2.8, 1.9), 119: (119.3, 3.8, 1.8), 118: (118.1, 3.8, 1.7), 117: (117.6, 4.6, 1.8),
        116: (117.5, 5.4, 1.5),
    },
}


class SimCase(unittest.TestCase):
    BLOCK = {"xy": XY.tolist(), "deg": 16.0, "side": 39.0}

    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch("time.sleep"))
        clock = iter(np.arange(0, 1e5, 0.2))
        self.enterContext(patch("team.robot.time.time", lambda: float(next(clock))))
        self.model, self.info = calibration.load()
        self.run_dir = Path(tmp.name)

    def job(self, arm):
        job = picker.Picker(arm, Mock(), self.run_dir, self.info)
        job.photo = Mock(return_value=None)
        return job


class PickTest(SimCase):
    def test_pick_and_place(self):
        for sag in (0.3, 0.7, 1.0, 1.3):
            for top in (118.5, 119.5, 121.0):
                for backlash in (0.0, 2.6) if sag >= 0.7 else (0.0,):  # the real arm always ends below the command
                    with self.subTest(sag=sag, top=top, backlash=backlash):
                        arm = FakeArm(top, sag)
                        arm.backlash = backlash
                        job = self.job(arm)
                        self.assertTrue(job.pick(self.BLOCK))
                        self.assertTrue(job.maybe_held)
                        self.assertNotIn((robot.PUMP_PIN, 1), arm.outputs)
                        job.place(XY)
                        self.assertFalse(job.maybe_held)
                        self.assertIn((robot.PUMP_PIN, 1), arm.outputs)
                        self.assertGreaterEqual(arm.lowest, picker.FLOOR_Z - 0.5)

    def test_a_few_mm_off_do_not_stop_the_pick(self):
        job = self.job(FakeArm())
        job.correct = lambda error: None  # never gets closer than the first try
        with patch.object(picker, "TYPICAL_OFFSET", (6.0, 2.0)):
            self.assertTrue(job.pick(self.BLOCK))

    def test_recover_goes_up_before_it_goes_home(self):
        arm = FakeArm()
        job = self.job(arm)
        job.choose_tilt(XY)
        job.go(XY, 140.0, 10, 116)
        job.recover()
        self.assertGreater(min(kinematics.fk(q)[2] for q in arm.visited[-2:]), 170)
        self.assertFalse(job.maybe_held)

    def test_recorded_descents_stop_once_sealed(self):
        for name, rows in RECORDED.items():
            with self.subTest(run=name):
                job, z_of = self.job(Mock()), sorted(rows)
                job.go = lambda xy, z, speed, min_z: (
                    [0, 0, float(np.interp(z, z_of, [rows[k][0] for k in z_of]))], XY)
                z, c, rise = job.descend(XY, picker.PRESS)
                self.assertGreaterEqual(z, 118)
                self.assertLess(c[2], 120)

    def test_block_close_to_the_base_is_picked_with_a_lean(self):
        near = np.array([100.9, -104.4])
        job = self.job(FakeArm(at=near))
        self.assertTrue(job.pick({**self.BLOCK, "xy": near.tolist()}))
        self.assertLess(job.tilt, 0)

    def test_whole_board_is_in_reach(self):
        top = calibration.surface_z(blocks.CONTACT_Z, self.info["led_to_tip_mm"])
        x0, y0, x1, y1 = 820, 480, 1300, 900  # px, centers of blocks standing on the board
        leans = {}
        for u in np.linspace(x0, x1, 7):
            for v in np.linspace(y0, y1, 7):
                leans[u, v] = picker.lean_for(self.model.to_plane([(u, v)], top)[0], 76.24)
                self.assertIsNotNone(leans[u, v], (u, v))
        self.assertEqual(leans[x0, y0], 0.0)
        self.assertLess(leans[x0, y1], -8.0)  # low in the picture = close to the base

    def test_lowest_row_is_picked_and_dropped(self):
        for at in ((100.9, -104.4), (85.0, -95.0), (75.0, -100.0)):
            with self.subTest(at=at):
                job, block = self.job(FakeArm(at=np.array(at))), {**self.BLOCK, "xy": list(at)}
                self.assertTrue(job.pick(block))
                self.assertTrue(job.drop({"center": [21.4, -189.2], "deg": 47.9}, block)["dropped"])

    def test_far_too_close_is_skipped_without_motion(self):
        arm = FakeArm()
        with self.assertRaises(picker.Unreachable):
            self.job(arm).pick({**self.BLOCK, "xy": [40.0, -60.0]})
        self.assertEqual(arm.get_angles(), list(robot.HUB_ANGLES))

    def test_missing_block_stops_at_the_floor(self):
        arm = FakeArm(top=50.0)
        self.assertFalse(self.job(arm).pick(self.BLOCK))
        self.assertGreaterEqual(arm.lowest, picker.FLOOR_Z - 0.5)


class BinTest(SimCase):
    BINS = {"red": {"center": [137.8, -276.0], "deg": 52.8}, "green": {"center": [37.2, -200.6], "deg": 57.5},
            "gray": {"center": [289.0, -21.0], "deg": 48.1}, "on A": {"center": [196.0, 41.0], "deg": 56.0}}

    def run_bin(self, arm, bin_, views=(True,)):
        """`views`: what the camera reports each time it checks that the pick place is empty."""
        job, self.released = self.job(arm), []
        original = robot.pump_off

        def pump_off(mc, **kw):
            self.released.append(job.held.middle(mc.q)[:2])
            original(mc, **kw)

        with patch.object(robot, "pump_off", pump_off):
            self.assertTrue(job.pick(self.BLOCK))
            return job.drop(bin_, self.BLOCK, Mock(side_effect=views))

    def test_drops_into_every_bin(self):
        for name, bin_ in self.BINS.items():
            for sag in (0.3, 1.0):
                with self.subTest(bin=name, sag=sag):
                    result = self.run_bin(FakeArm(sag=sag), bin_)
                    self.assertTrue(result["dropped"])
                    self.assertEqual(len(self.released), 1)
                    self.assertLess(np.linalg.norm(self.released[0] - bin_["center"]), picker.BIN_TOLERANCE)

    def test_gray_bin_from_the_right_side_goes_around_the_camera(self):
        at = (109.3, -149.4)
        job, block = self.job(FakeArm(at=np.array(at))), {**self.BLOCK, "xy": list(at)}
        self.assertTrue(job.pick(block))
        self.assertTrue(job.drop({"center": [306.0, -28.0], "deg": 55.6}, block)["dropped"])

    def test_hidden_view_does_not_release_the_block(self):
        result = self.run_bin(FakeArm(), self.BINS["green"], [False, True])
        self.assertTrue(result["dropped"])
        self.assertLess(np.linalg.norm(self.released[0] - self.BINS["green"]["center"]), picker.BIN_TOLERANCE)

    def test_block_left_on_the_board(self):
        self.assertFalse(self.run_bin(FakeArm(), self.BINS["green"], [False, False])["picked"])

    def test_low_path_over_the_rim_is_refused(self):
        held = bins.Held(kinematics.ik_tip(*XY, 43), XY, 16.0, 76.24)
        low = bins.over_bin(self.BINS["green"], held, bins.RIM_H - 10)
        with self.assertRaisesRegex(RuntimeError, "above the rim"):
            bins.check_path(self.BINS["green"], [kinematics.ik_tip(*XY, 100), low], held)


class LocateTest(unittest.TestCase):
    def test_top_face_center_of_drawn_cubes(self):
        model, info = calibration.load()
        top = calibration.surface_z(blocks.CONTACT_Z, info["led_to_tip_mm"])
        empty = np.full((1080, 1920, 3), (90, 150, 200), np.uint8)
        for x, y, deg in ((149, -104, 20), (170, -130, 65), (130, -95, 0)):
            frame = empty.copy()
            outline = blocks.cube_outline(model, x, y, deg, 39.0, top)
            cv2.fillConvexPoly(frame, np.rint(outline).astype(np.int32), (200, 80, 60))
            found = blocks.find_blocks(frame, empty, model, info)
            self.assertEqual(len(found), 1)
            self.assertLess(np.linalg.norm(np.subtract(found[0]["xy"], [x, y])), 1.0)

    def test_touching_blocks_are_separated(self):
        model, info = calibration.load()
        top = calibration.surface_z(blocks.CONTACT_Z, info["led_to_tip_mm"])
        empty = np.full((1080, 1920, 3), (90, 150, 200), np.uint8)
        frame = empty.copy()
        wanted = [(130, -80), (169, -80), (130, -119), (169, -119)]
        for x, y in wanted:
            cv2.fillConvexPoly(frame, np.rint(blocks.cube_outline(model, x, y, 0, 39.0, top)).astype(np.int32), (200, 80, 60))
        found = np.array([b["xy"] for b in blocks.find_blocks(frame, empty, model, info)])
        self.assertEqual(len(found), 4)
        for xy in wanted:
            self.assertLess(np.linalg.norm(found - xy, axis=1).min(), 3.0)


if __name__ == "__main__":
    unittest.main()
