"""Pick logic against a simulated arm and block, and the block locator on drawn cubes."""

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from team import bins, blocks, calibration, kinematics, picker, robot

XY = np.array([149.0, -104.3])


class FakeArm:
    """Ends short of the command like the real arm, and is held up by a springy surface at `top`."""

    # reading - command at Z142_R4_C2 of data/calib/led_20261212_205629.jsonl
    SAG = np.array([-1.21, -0.68, -1.58, -1.43, -0.70, -0.51])

    def __init__(self, top=119.5, sag=1.0, at=XY, follow=1.0):
        self.at, self.follow = at, follow  # follow: part of the remaining way done between two readings
        self.q, self.top, self.sag = list(robot.HUB_ANGLES), top, self.SAG * sag
        self.goal = self.q
        self.backlash, self.last = 0.0, list(robot.HUB_ANGLES)
        self.lowest, self.outputs, self.visited = 999.0, [], []
        self.pump_on_z = []

    def send_angles(self, target, speed, _async=False):
        target = np.array(target, float)
        q = target + self.sag
        if target[2] < self.last[2]:  # J3 stops elsewhere when it comes from the other side
            q[2] += self.backlash
        self.last = target
        z = kinematics.fk(q)[2]
        if z < self.top and np.linalg.norm(kinematics.fk(q)[:2] - self.at) < 25:
            lift = 0.7 * (self.top - z)  # the surface pushes straight up
            q = q + (kinematics.ik_tip(*self.at, 54) - kinematics.ik_tip(*self.at, 44)) / 10 * lift
        self.goal = q.tolist()
        if self.follow == 1.0:
            self.q = self.goal
        self.visited.append(self.goal)
        self.lowest = min(self.lowest, float(kinematics.fk(q)[2]))

    def get_angles(self):
        if self.follow < 1.0:
            self.q = (np.array(self.q) + self.follow * np.subtract(self.goal, self.q)).tolist()
        return list(self.q)

    def get_coords(self):
        return [*kinematics.fk(self.q), 180.0, 0.0, -45.0]

    def set_basic_output(self, pin, value):
        self.outputs.append((pin, value))
        if (pin, value) == (robot.PUMP_PIN, 0):
            self.pump_on_z.append(self.get_coords()[2])

    def set_fresh_mode(self, mode):
        self.fresh_mode = mode

    def stop(self):
        raise AssertionError("the arm was stopped")


class RecordedArm(FakeArm):
    """Heights of a recorded run: command z -> reading. On the block it gives way by 0.3 mm per mm."""

    def __init__(self, rows):
        super().__init__()
        low = min(rows)
        rows = {200: (192.0,), **rows, low - 20: (rows[low][0] - 6.0,)}
        self.zs, self.readings = sorted(rows), [rows[z][0] for z in sorted(rows)]

    def send_angles(self, target, speed, _async=False):
        x, y, z = kinematics.fk(target)
        reading = float(np.interp(z, self.zs, self.readings))
        self.q = kinematics.ik_tip(x, y, reading - 76.24).tolist()
        self.lowest = min(self.lowest, reading)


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
        self.model, self.info = calibration.load(calibration.CAL_FILE)
        self.run_dir = Path(tmp.name)

    def job(self, arm, off=(0.0, 0.0)):
        """A Picker on `arm`, its TYPICAL_OFFSET `off` mm away from cancelling the arm's sideways error over the block.

        The pick does not correct at the hover any more (2026-12-20): only the offset learned beforehand aims the cup,
        as for the real arm (2-5 mm off at the hover on 2026-12-20). The fake arm's sag alone puts it up to 14 mm off.
        """
        (self.run_dir / "probe").mkdir(exist_ok=True)
        probe = picker.Picker(copy.deepcopy(arm), None, self.run_dir / "probe", self.info)
        probe.offset = np.zeros(2)
        probe.choose_tilt(arm.at)
        _, tip = probe.go(arm.at, picker.HOVER_READ + 5, 15, picker.LOWEST_Z)
        self.enterContext(patch.object(picker, "TYPICAL_OFFSET", tuple(np.subtract(arm.at, tip) + off)))
        return picker.Picker(arm, lambda: np.zeros((9, 16, 3), np.uint8), self.run_dir, self.info)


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
                        self.assertGreaterEqual(arm.lowest, picker.LOWEST_Z)

    def test_pump_starts_close_to_the_block_and_the_cup_is_pressed_on(self):
        for sag in (0.3, 0.7, 1.0, 1.3):
            for top in (118.5, 119.5, 121.0):
                for follow in (1.0, 0.5, 0.3):  # 0.3: the arm trails the command by more than 2 mm
                    with self.subTest(sag=sag, top=top, follow=follow):
                        arm = FakeArm(top, sag, follow=follow)
                        job = self.job(arm)
                        self.assertTrue(job.pick(self.BLOCK))
                        self.assertEqual(len(arm.pump_on_z), 1)
                        self.assertLess(abs(arm.pump_on_z[0] - picker.HOVER_READ), 3)
                        self.assertLess(arm.lowest, top - 2.5)
                        self.assertGreaterEqual(arm.lowest, picker.LOWEST_Z)
                        self.assertEqual(arm.fresh_mode, 0)
                        record = json.loads([s for s in (job.run / "log.jsonl").read_text().splitlines() if '"descent"' in s][-1])
                        push = top - (record["trace"][-1][0] + record["free"])
                        self.assertTrue(9 < push < 15, push)

    def test_arm_that_sinks_when_the_pump_starts_is_brought_back(self):
        """2026-12-17: J4 dropped 10 deg on its own, the flange 13 mm, and the run was aborted."""
        for drop in (5.0, 10.0):
            with self.subTest(drop=drop):
                arm = FakeArm()

                def output(pin, value, arm=arm, original=arm.set_basic_output, drop=drop):
                    original(pin, value)
                    if (pin, value) == (robot.PUMP_PIN, 0):
                        arm.q[3] -= drop

                arm.set_basic_output = output
                self.assertTrue(self.job(arm).pick(self.BLOCK))
                self.assertNotIn((robot.PUMP_PIN, 1), arm.outputs)

    def test_pick_goes_straight_down_without_sideways_corrections(self):
        """2026-12-20: corrections at the hover did not bring the cup closer, tilted it, and a block fell off on the way."""
        job = self.job(FakeArm(), off=(4.0, -3.0))  # 5 mm off: nothing corrects it, the cup is still on the top face
        self.assertTrue(job.pick(self.BLOCK))
        log = [json.loads(s) for s in (job.run / "log.jsonl").read_text().splitlines()]
        self.assertEqual(len({tuple(e["command"][:2]) for e in log if e["event"] == "at"}), 1)  # one place, up and down
        self.assertGreater([e["aim"] for e in log if e["event"] == "contact"][0], 3.0)  # the 5 mm stayed

    def test_cup_that_would_miss_the_top_face_is_not_lowered(self):
        arm = FakeArm()
        job = self.job(arm, off=(12.0, 0.0))
        self.assertFalse(job.pick(self.BLOCK))
        self.assertNotIn((robot.PUMP_PIN, 0), arm.outputs)  # the pump never started
        self.assertGreater(arm.lowest, picker.HOVER_READ - 5)

    def test_recover_goes_up_before_it_goes_home(self):
        arm = FakeArm()
        job = self.job(arm)
        job.choose_tilt(XY)
        job.go(XY, 140.0, 10, 116)
        job.recover()
        self.assertGreater(min(kinematics.fk(q)[2] for q in arm.visited[-2:]), 170)
        self.assertFalse(job.maybe_held)

    def test_recorded_descents_are_pressed_on(self):
        for name, rows in RECORDED.items():
            with self.subTest(run=name):
                arm = RecordedArm(rows)
                self.assertTrue(self.job(arm).pick(self.BLOCK))
                self.assertLess(arm.lowest, 118.5)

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
        for follow in (1.0, 0.5, 0.3):
            for sag in (0.3, 1.0, 1.3):
                with self.subTest(follow=follow, sag=sag):
                    arm = FakeArm(top=50.0, sag=sag, follow=follow)
                    self.assertFalse(self.job(arm).pick(self.BLOCK))
                    self.assertGreaterEqual(arm.lowest, picker.LOWEST_Z)


class BinTest(SimCase):
    BINS = {"red": {"center": [137.8, -276.0], "deg": 52.8}, "green": {"center": [37.2, -200.6], "deg": 57.5},
            "gray": {"center": [289.0, -21.0], "deg": 48.1}, "on A": {"center": [196.0, 41.0], "deg": 56.0}}

    def run_bin(self, arm, bin_):
        job, self.released = self.job(arm), []
        original = robot.pump_off

        def pump_off(mc, **kw):
            self.released.append(job.held.middle(mc.q)[:2])
            original(mc, **kw)

        with patch.object(robot, "pump_off", pump_off):
            self.assertTrue(job.pick(self.BLOCK))
            return job.drop(bin_, self.BLOCK)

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

    def test_low_path_over_the_rim_is_refused(self):
        held = bins.Held(kinematics.ik_tip(*XY, 43), XY, 16.0, 76.24)
        low = bins.over_bin(self.BINS["green"], held, bins.RIM_H - 10)
        with self.assertRaisesRegex(RuntimeError, "above the rim"):
            bins.check_path(self.BINS["green"], [kinematics.ik_tip(*XY, 100), low], held)


class LocateTest(unittest.TestCase):
    def test_top_face_center_of_drawn_cubes(self):
        model, info = calibration.load(calibration.CAL_FILE)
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
        model, info = calibration.load(calibration.CAL_FILE)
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
