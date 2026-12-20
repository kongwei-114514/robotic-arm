"""Pick a block anywhere on the board and put it into a bin or somewhere else on the board.

Deviations are normal here (joint backlash, sag, a bin that was nudged). The
limits below follow from the sizes of the parts; inside them a deviation is
corrected or only logged, never a reason to stop. What does stop the arm is what
can break hardware: too low (LOWEST_Z), over the rim too low, joint limits,
motion that does not follow the command.
"""
import datetime
import json
import time

import numpy as np

from . import bins, blocks, calibration, camera, kinematics, robot, say

CUP_RADIUS = 10.0  # mm, estimated, not measured
AIM_TOLERANCE = bins.BLOCK / 2 - CUP_RADIUS  # ~10 mm: the cup is still completely on the top face
BIN_TOLERANCE = bins.HALF_OPEN - bins.BLOCK / 2  # 14 mm: the block still falls through the opening

# Flange heights in mm. Every block top is touched near 120.
TRAVEL_Z = 200.0  # commanded, for moving sideways
HOVER_READ = 125.0  # reading, ~5 mm above a block top: the aim is corrected and the pump starts here
STEP, STEP_TIME, STEP_SPEED = 1.0, 0.1, 20  # mm, s: the way down is one flowing motion, no waiting between the steps
PUSH_TO = 108.0  # down to where the arm would be here without the block, 12 mm of push: 15 mm bent the
#                  suction head on 2026-12-02, 7 mm only just held the block on 2026-12-17
PLACE_TO = 112.0  # the same for putting a held block down
PRESS = 3.0  # mm held up at the end = there is a block. On 2026-12-17 a block held the arm up by 5 mm. The steps on
#              the way say nothing: the cup is soft, the arm moves ~0.8 mm per mm on a block as in free air
LOWEST_Z = 104.0  # lowest reading allowed; the cup is then still 20 mm above the board
TYPICAL_OFFSET = (2.7, -3.4)  # command correction every hover of 2026-12-13 started with
PICK_JOINT_MAX = np.array([100.0, 100.0, 144.0, 130.0, 20.0, 170.0])
CARRY_LOW, DROP_LOW = bins.RIM_H + 28, bins.RIM_H + 5  # lowest block corner: commanded while carrying, real when letting go
DROP_TURN = {"D": -14.0}  # deg, the drop point turned about the arm base; minus = J1 further round (clockwise from above).
# Bin D stands half out of the picture, so its center is found ~30 mm towards the board (--look 2026-12-19/20:
# x 41..49, y -174..-187, its square is at 24, -198). On 2026-12-20 a block let go there stuck on the rim corner
# nearest the board; with 8 deg (~26 mm at that radius) blocks fell in, and the user asked for ~2 cm more away
# from the board: 14 deg (~45 mm). Estimates, checked on the arm.


LEANS = (0.0, -4.0, -8.0, -12.0, -16.0, -20.0)  # deg; minus = the cup leans towards the base


def lean_for(xy, tool, offset=TYPICAL_OFFSET):
    """How far the tool must lean to pick a block at `xy`, or None if it is out of reach.

    Upright where the joints allow it. Close to the base (low in the picture) J3 would
    pass its limit, so the tool leans towards the base: with up to 20 deg the whole
    board can be reached. First used for the dog at (101, -104) mm on 2026-12-13.
    """
    x, y = np.asarray(xy) + offset
    for lean in LEANS:
        q = [kinematics.ik_tip(x, y, z - tool, lean) for z in (PUSH_TO, TRAVEL_Z)]
        if all(v is not None and np.all(np.abs(v) < PICK_JOINT_MAX - [0, 0, 2, 0, 0, 0]) for v in q):
            return lean
    return None


class Unreachable(Exception):
    """Found out before the arm goes low: skip this block or bin, the arm is fine."""


class Picker:
    def __init__(self, mc, take_frame, run, info):
        self.mc, self.take_frame, self.run, self.info = mc, take_frame, run, info
        self.tool = info["led_to_tip_mm"] - info["led_to_flange_mm"]
        self.offset = np.array(TYPICAL_OFFSET)
        self.tilt = 0.0  # lean of the tool, only used for blocks close to the base
        self.maybe_held = False

    # ------------------------------------------------------------ small steps

    def log(self, event, **data):
        with (self.run / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.datetime.now().isoformat(), "event": event, **data}, ensure_ascii=False) + "\n")

    def pose(self):
        """(angles, coords, tip xy): the tip follows the real tilt of the wrist."""
        a, c = robot.read(self.mc.get_angles), robot.read(self.mc.get_coords)
        if a is None or c is None:
            raise RuntimeError("no pose reading")
        return a, c, np.array(c[:2]) + self.tool * kinematics.flange_transform(a)[:2, 2]

    def go(self, xy, z, speed, min_z):
        """Tool down, cup above/at `xy` (+ the learned correction). Returns (coords, tip xy).

        All heights are flange heights of an upright tool; leaning lowers the flange a little.
        """
        x, y = np.asarray(xy) + self.offset
        lower = self.tool * (1 - np.cos(np.radians(self.tilt)))
        q = kinematics.ik_tip(x, y, z - self.tool, self.tilt)
        if q is None or np.any(np.abs(q) > PICK_JOINT_MAX):
            raise Unreachable(f"({x:.0f}, {y:.0f}, {z:.0f}) mm is out of reach")
        robot.move_joints_safe(self.mc, q, speed, min_z=min_z - lower)
        a, c, tip = self.pose()
        c = [c[0], c[1], c[2] + lower, *c[3:]]
        self.log("at", command=[round(float(x), 2), round(float(y), 2), z], angles=a, coords=c, tip=tip.round(2).tolist())
        return c, tip

    def choose_tilt(self, xy):
        lean = lean_for(xy, self.tool, self.offset)
        if lean is None:
            raise Unreachable(f"block at {np.round(xy).tolist()} mm is out of reach")
        self.tilt = lean

    def joints(self, q, speed, min_z=175):
        robot.move_joints_safe(self.mc, q, speed, min_z=min_z)
        a, c, _ = self.pose()
        self.log("joints", command=np.round(q, 2).tolist(), angles=a, coords=c)
        return a

    def hub(self, speed=25):
        robot.move_joints_safe(self.mc, robot.HUB_ANGLES, speed)

    def recover(self):
        """After a failed step: pump off (a held block just drops, no harm), straight up, hub."""
        say("关泵，抬起，回到起始位置……")
        self.release()
        a, c, tip = self.pose()
        if c[2] < 185:
            q = kinematics.ik_tip(*tip, TRAVEL_Z - self.tool, self.tilt)
            robot.move_joints_safe(self.mc, q, 12, min_z=c[2] - 4)
        self.hub(20)

    def suck(self):
        self.mc.set_basic_output(robot.VALVE_PIN, 1)
        robot.pump_on(self.mc)
        time.sleep(0.5)
        self.log("pump_on", coords=robot.read(self.mc.get_coords))

    def release(self):
        robot.pump_off(self.mc, release=0.7)
        self.maybe_held = False

    # ------------------------------------------------------------ pick

    def hover(self, xy):
        """Above `xy`, then straight down to HOVER_READ. Returns the aim error read there (mm).

        No sideways corrections (2026-12-20): they never brought the cup much closer (still 6-7 mm off at
        contact), they tilted the soft cup, and a block then fell off on the way to the bin.
        Keeps the command height `z` and the sag `free` (reading - command in free air) for `descend`.
        """
        c, _ = self.go(xy, TRAVEL_Z, 25, 170)
        self.z = round(HOVER_READ + min(TRAVEL_Z - c[2], 13.0), 1)  # the sag up there is about the sag down here
        c, tip = self.go(xy, self.z, 15, LOWEST_Z)
        self.free = float(c[2] - self.z)
        return float(np.linalg.norm(np.asarray(xy) - tip))

    def descend(self, xy, push_to):
        """From the hover straight down in small quick steps to where the arm would be at `push_to` in free air.

        Returns (coords, touched): touched if the arm ends at least PRESS mm higher than that.
        """
        c, _ = self.go(xy, self.z, 8, LOWEST_Z)  # an arm that sank when the pump started comes back first
        x, y = np.asarray(xy) + self.offset
        lower = self.tool * (1 - np.cos(np.radians(self.tilt)))
        trace, started = [(self.z, c[2])], time.time()
        self.mc.set_fresh_mode(1)  # always the latest command: nothing may queue up
        try:
            for z in np.arange(self.z - STEP, push_to - self.free - STEP, -STEP):
                tick = time.time()
                q = kinematics.ik_tip(x, y, z - self.tool, self.tilt)
                if q is None or np.any(np.abs(q) > PICK_JOINT_MAX):
                    break
                self.mc.send_angles(q.tolist(), STEP_SPEED, _async=True)  # the driver would wait up to 0.45 s for a reply
                a = robot.read(self.mc.get_angles, tries=3)
                if a is None:
                    raise RuntimeError("no joint reading on the way down")
                trace.append((float(z), float(kinematics.fk(a)[2]) + lower))
                if trace[-1][1] < LOWEST_Z:
                    self.log("sank", reading=trace[-1][1])
                    break
                time.sleep(max(0.0, STEP_TIME - (time.time() - tick)))
        finally:
            self.mc.set_fresh_mode(0)
        seconds = time.time() - started
        time.sleep(0.5)
        _, c, _ = self.pose()
        c = [c[0], c[1], c[2] + lower, *c[3:]]
        rise = c[2] - trace[-1][0] - self.free
        self.log("descent", free=round(self.free, 1), rise=round(float(rise), 1), seconds=round(seconds, 2), coords=c,
                 trace=[[round(v, 1) for v in row] for row in trace])
        return c, bool(rise >= PRESS)

    def up(self, xy):
        self.go(xy, 140.0, 10, LOWEST_Z)
        self.go(xy, TRAVEL_Z, 20, LOWEST_Z)

    def pick(self, block):
        """Hover, suck, lift. Returns False if nothing was touched; whether the block came along is for the camera to say."""
        xy = np.array(block["xy"])
        self.offset = np.array(TYPICAL_OFFSET)
        self.choose_tilt(xy)
        say(f"移到方块正上方 {np.round(xy).astype(int).tolist()} mm……")
        aim = self.hover(xy)
        if aim > AIM_TOLERANCE:
            print(f"  aim off by {aim:.0f} mm: the cup would miss the top face", flush=True)
            self.log("missed", aim=aim)
            return False
        say("开泵，直着往下压……")
        self.suck()
        c, touched = self.descend(xy, PUSH_TO)
        self.contact_angles, _, tip = self.pose()
        self.log("contact", touched=touched, coords=c, aim=aim, tip_off=round(float(np.linalg.norm(tip - xy)), 1))
        if not touched:
            print(f"  no contact down to {c[2]:.1f} mm", flush=True)
            robot.pump_off(self.mc)
            self.up(xy)
            return False
        print(f"  contact at {c[2]:.1f} mm, cup {np.linalg.norm(tip - xy):.1f} mm from the block center", flush=True)
        self.maybe_held = True
        self.held = bins.Held(self.contact_angles, xy, block["deg"], self.tool)
        say("抬起……")
        self.up(xy)
        return True

    # ------------------------------------------------------------ put down

    def drop(self, bin_, block):
        """Carry the held block over the bin and let go. Returns {"picked", "dropped", "bin_error_mm"}."""
        turn = np.radians(DROP_TURN.get(bin_.get("slot"), 0.0))
        if turn:
            rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            bin_ = {**bin_, "center": (rot @ np.array(bin_["center"])).round(1).tolist()}
        held, center = self.held, np.array(bin_["center"])
        lifted = robot.read(self.mc.get_angles)
        x, y = np.array(block["xy"]) * 150 / np.linalg.norm(block["xy"])
        retract = kinematics.ik_tip(x, y, CARRY_LOW + bins.BLOCK + 5, 6.0)
        try:
            over, tilt, back, via = bins.plan(bin_, held, CARRY_LOW, [lifted, retract], robot.HUB_ANGLES, BIN_TOLERANCE)
        except RuntimeError as exc:
            self.place(block["xy"])
            raise Unreachable(str(exc)) from None
        self.log("plan", bin=bin_, tilt=tilt, back=np.round(back, 1).tolist(), via=len(via))
        say(f"搬到 {bin_.get('color', '')} 桶（{bin_.get('slot', '')}）上方……")
        self.joints(retract, 22, 170)
        for q in via:
            self.joints(q, 25, 195)
        a = self.joints(over, 25, 195)
        camera.write_jpg(self.run / "over_bin.jpg", self.take_frame())  # only for the record
        # Correct position and sag once from the reading, then let go wherever that ends inside the tolerance.
        shift = back + (center + back - held.middle(a)[:2])
        low = DROP_LOW + (CARRY_LOW - held.corners(a)[:, 2].min())
        try:
            q = bins.over_bin(bin_, held, low, tilt, shift)
            bins.check_path(bin_, [a, q], held)
        except RuntimeError as exc:  # e.g. a far bin: no reach left for the correction
            self.log("no_correction", reason=str(exc))
        else:
            a = self.joints(q, 12, 195)
        error = float(np.linalg.norm(held.middle(a)[:2] - center))
        print(f"  over the bin: block {error:.1f} mm from the middle of the opening", flush=True)
        if error > BIN_TOLERANCE:
            self.log("bin_missed", error=error)
            say("离桶口中心太远，不松手，放回台面……")
            for q in (*via[::-1], retract):
                self.joints(q, 20, 195)
            self.place(block["xy"])
            return {"picked": True, "dropped": False, "bin_error_mm": round(error, 1)}
        say("松开，回到起始位置……")
        self.release()
        self.log("dropped", error=error)
        for q in (over, *via[::-1]):
            self.joints(q, 20, 195)
        self.hub()
        return {"picked": True, "dropped": True, "bin_error_mm": round(error, 1)}

    def place(self, xy):
        """Put the held block down with its center at `xy` on the board."""
        say(f"放回台面 {np.round(xy).astype(int).tolist()} mm……")
        self.hover(xy)
        c, _ = self.descend(xy, PLACE_TO)
        self.release()
        self.log("placed", coords=c, xy=list(map(float, xy)))
        self.up(xy)
        self.hub()


def spot_is_clear(frame, empty, model, info, block):
    """True if the middle of where the block stood looks like the empty board (neighbours may have moved a little)."""
    import cv2

    top = calibration.surface_z(blocks.CONTACT_Z, info["led_to_tip_mm"])
    spot = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(spot, np.rint(blocks.top_face(model, *block["xy"], block["deg"], 24.0, top)).astype(np.int32), 1)
    return float(blocks.changed_mask(frame, empty)[spot > 0].mean()) < 0.4
