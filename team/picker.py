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

from . import bins, blocks, camera, kinematics, robot, say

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


def lean_for(xy, tool, offset=TYPICAL_OFFSET, tool_center=None, push_to=PUSH_TO):
    """How far the tool must lean to pick a block at `xy`, or None if it is out of reach.

    Upright where the joints allow it. Close to the base (low in the picture) J3 would
    pass its limit, so the tool leans towards the base: with up to 20 deg the whole
    board can be reached. First used for the dog at (101, -104) mm on 2026-12-13.
    """
    x, y = np.asarray(xy) + offset
    for lean in LEANS:
        q = [kinematics.ik_tip(x, y, z - tool, lean) if tool_center is None else
             kinematics.ik_tool_tip([x, y, z - tool], tool_center, lean) for z in (push_to, TRAVEL_Z)]
        if all(v is not None and np.all(np.abs(v) < PICK_JOINT_MAX - [0, 0, 2, 0, 0, 0]) for v in q):
            return lean
    return None


class Unreachable(Exception):
    """Found out before the arm goes low: skip this block or bin, the arm is fine."""


class Picker:
    def __init__(self, mc, take_frame, run, info, model=None):
        self.mc, self.take_frame, self.run, self.info = mc, take_frame, run, info
        self.model = model
        self.drop_reference = None
        self.tool = info["led_to_tip_mm"] - info["led_to_flange_mm"]
        tip = info.get("tool_center_in_flange_mm")
        self.tool_center = None if tip is None else np.array(tip, dtype=float)
        self.default_offset = np.array(TYPICAL_OFFSET) if tip is None else np.zeros(2)
        self.offset = self.default_offset.copy()
        heights = info.get("pick_heights_mm", {})
        self.heights = heights
        self.hover_read = heights.get("hover", HOVER_READ)
        self.push_to = heights.get("push_to", PUSH_TO)
        self.place_to = heights.get("place_to", PLACE_TO)
        self.lowest = heights.get("lowest", LOWEST_Z)
        self.hub_angles = info.get("hub_angles", robot.HUB_ANGLES)
        self.layout = dict(info.get("bin_layout", {}))
        if tip is not None:
            self.layout["tool_center"] = tip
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
        rotation = kinematics.flange_transform(a)[:3, :3]
        offset = self.tool * rotation[:, 2] if self.tool_center is None else rotation @ self.tool_center
        return a, c, np.array(c[:2]) + offset[:2]

    def angles_for(self, x, y, z):
        if self.tool_center is None:
            return kinematics.ik_tip(x, y, z - self.tool, self.tilt)
        return kinematics.ik_tool_tip([x, y, z - self.tool], self.tool_center, self.tilt)

    def height_correction(self, angles):
        if self.tool_center is None:
            return self.tool * (1 - np.cos(np.radians(self.tilt)))
        return self.tool + kinematics.flange_transform(angles)[2, :3] @ self.tool_center

    def go(self, xy, z, speed, min_z, single=False):
        """Tool down, cup above/at `xy` (+ the learned correction). Returns (coords, tip xy).

        All heights are flange heights of an upright tool; leaning lowers the flange a little.
        """
        x, y = np.asarray(xy) + self.offset
        q = self.angles_for(x, y, z)
        if q is None or np.any(np.abs(q) > PICK_JOINT_MAX):
            raise Unreachable(f"({x:.0f}, {y:.0f}, {z:.0f}) mm is out of reach")
        robot.move_joints_safe(self.mc, q, speed, min_z=min_z - self.height_correction(q), tries=1 if single else 3)
        a, c, tip = self.pose()
        self.last_angles = a
        c = [c[0], c[1], c[2] + self.height_correction(a), *c[3:]]
        self.log("at", command=[round(float(x), 2), round(float(y), 2), z], angles=a, coords=c, tip=tip.round(2).tolist())
        return c, tip

    def choose_tilt(self, xy):
        lean = lean_for(xy, self.tool, self.offset, self.tool_center, self.push_to)
        if lean is None:
            raise Unreachable(f"block at {np.round(xy).tolist()} mm is out of reach")
        self.tilt = lean

    def joints(self, q, speed, min_z=175):
        robot.move_joints_safe(self.mc, q, speed, min_z=min_z)
        a, c, _ = self.pose()
        self.log("joints", command=np.round(q, 2).tolist(), angles=a, coords=c)
        return a

    def check_start(self):
        """Only for a workbench configured to start at its measured standby pose."""
        checks = self.info.get("start_checks")
        if not checks:
            return
        a, c, _ = self.pose()
        if (self.mc.is_moving() != 0 or np.max(np.abs(np.subtract(a, self.hub_angles))) > 2.5
                or np.linalg.norm(kinematics.fk(a) - c[:3]) > 3):
            raise robot.Blocked("arm is not stationary at its calibrated start pose")
        if [self.mc.is_power_on(), self.mc.is_all_servo_enable(), self.mc.get_error_information(), self.mc.is_free_mode()] != [1, 1, 0, 0]:
            raise robot.Blocked("controller status changed")
        volts = robot.read(self.mc.get_servo_voltages)
        status = [self.mc.get_servo_data(i, 65) for i in range(1, 7)]
        expected_states = checks.get("servo_states", [[0] * 6])
        if (volts is None or not np.all(np.isfinite(volts)) or np.any(np.less(volts, checks["min_v"]))
                or np.any(np.greater(volts, checks["max_v"])) or status not in expected_states):
            raise robot.Blocked(f"check servo status {status}, voltage {volts}")

    def hub(self, speed=25):
        if "hub_angles" in self.info:
            angles = robot.read(self.mc.get_angles)
            if angles is not None and np.max(np.abs(np.subtract(angles, self.hub_angles))) < 2.5:
                return
        robot.move_joints_safe(self.mc, self.hub_angles, speed)

    def recover(self):
        """After a failed step: pump off (a held block just drops, no harm), straight up, hub."""
        say("关泵，抬起，回到起始位置……")
        self.release()
        a, c, tip = self.pose()
        if c[2] < 185:
            q = self.angles_for(*tip, TRAVEL_Z)
            if q is None:
                raise Unreachable("cannot lift back to travel height")
            robot.move_joints_safe(self.mc, q, 12, min_z=c[2] - 4)
        self.hub(20)

    def suck(self):
        self.mc.set_basic_output(robot.VALVE_PIN, 1)
        robot.pump_on(self.mc)
        time.sleep(0.5)
        self.log("pump_on", coords=robot.read(self.mc.get_coords))

    def release(self, seconds=0.7):
        robot.pump_off(self.mc, release=seconds)
        self.maybe_held = False

    # ------------------------------------------------------------ pick

    def _trim_hover(self, xy, c, tip):
        """Allow one small XY adjustment before descent, including drift after pump start."""
        distance = np.linalg.norm(np.asarray(xy) - tip)
        if (not np.array_equal(self.offset, self.default_offset)
                or c[2] <= self.heights["contact_max"] + 4. or not 3. < distance <= AIM_TOLERANCE):
            return c, tip
        correction = (np.asarray(xy) - tip) * min(.65, 4. / distance)
        target = np.asarray(xy) + self.offset + correction
        # Keep the same tilt throughout the pick, even at the near edge of the board.
        for level in (TRAVEL_Z, 140., self.z, *self.heights["approach"], self.push_to):
            q = self.angles_for(*target, level)
            if q is None or np.any(np.abs(q) > PICK_JOINT_MAX):
                return c, tip
        self.offset += correction
        return self.go(xy, self.z, 8, self.lowest)

    def hover(self, xy):
        """Above `xy`, then straight down to HOVER_READ. Returns the aim error read there (mm).

        The measured contact profile permits one adjustment in free air. Legacy profiles
        keep the same horizontal target all the way down.
        Keeps the command height `z` and the sag `free` (reading - command in free air) for `descend`.
        """
        c, _ = self.go(xy, TRAVEL_Z, 25, 170)
        self.z = round(self.hover_read + min(TRAVEL_Z - c[2], 13.0), 1)
        if self.heights.get("approach"):
            # Mirror the reference test. Do not propagate sag from the travel pose down to the cup.
            self.go(xy, 140., 14, self.hover_read)
            self.z = self.hover_read
        c, tip = self.go(xy, self.z, 15, self.lowest)
        if self.heights.get("approach"):
            c, tip = self._trim_hover(xy, c, tip)
        self.free = float(c[2] - self.z)
        return float(np.linalg.norm(np.asarray(xy) - tip))

    def descend(self, xy, push_to):
        """From the hover straight down in small quick steps to where the arm would be at `push_to` in free air.

        Returns (coords, touched): touched if the arm ends at least PRESS mm higher than that.
        """
        c, _ = self.go(xy, self.z, 8, self.lowest)  # an arm that sank when the pump started comes back first
        x, y = np.asarray(xy) + self.offset
        trace, started = [(self.z, c[2])], time.time()
        self.mc.set_fresh_mode(1)  # always the latest command: nothing may queue up
        try:
            for z in np.arange(self.z - STEP, push_to - self.free - STEP, -STEP):
                tick = time.time()
                q = self.angles_for(x, y, z)
                if q is None or np.any(np.abs(q) > PICK_JOINT_MAX):
                    break
                self.mc.send_angles(q.tolist(), STEP_SPEED, _async=True)  # the driver would wait up to 0.45 s for a reply
                a = robot.read(self.mc.get_angles, tries=3)
                if a is None:
                    raise RuntimeError("no joint reading on the way down")
                trace.append((float(z), float(kinematics.fk(a)[2]) + self.height_correction(a)))
                if trace[-1][1] < self.lowest:
                    self.log("sank", reading=trace[-1][1])
                    break
                time.sleep(max(0.0, STEP_TIME - (time.time() - tick)))
        finally:
            self.mc.set_fresh_mode(0)
        seconds = time.time() - started
        time.sleep(0.5)
        a, c, _ = self.pose()
        c = [c[0], c[1], c[2] + self.height_correction(a), *c[3:]]
        rise = c[2] - trace[-1][0] - self.free
        self.log("descent", free=round(self.free, 1), rise=round(float(rise), 1), seconds=round(seconds, 2), coords=c,
                 trace=[[round(v, 1) for v in row] for row in trace])
        return c, bool(rise >= PRESS)

    def calibrated_descent(self, xy):
        """Replay measured absolute TCP levels, with a settled read after each move.

        Hover sag is used to detect resistance, never added to the final target.
        All Z limits are expressed as the flange height of an upright suction cup.
        """
        levels = [*self.heights["approach"], self.push_to]
        if not self.lowest < self.push_to or any(a <= b for a, b in zip([self.z, *levels], levels)):
            raise Unreachable("invalid contact profile")
        started = time.monotonic()
        c, tip = self.go(xy, self.z, 8, self.lowest)
        c, tip = self._trim_hover(xy, c, tip)
        self.free = float(c[2] - self.z)
        self.log("pump_hover", tip_delta=(tip - xy).round(2).tolist(), offset=self.offset.tolist())
        if np.linalg.norm(tip - xy) > AIM_TOLERANCE:
            return c, False
        trace = []
        rise = 0.
        while levels:
            z = levels.pop(0)
            if c[2] <= self.push_to or c[2] <= self.lowest + STEP:
                break
            if rise >= PRESS / 2:
                # Split the step when the wrist is already deflected. Leave
                # room for the next reading inside the 5 degree tracking limit.
                def can_reach(level):
                    next_q = self.angles_for(*(xy + self.offset), level)
                    return next_q is not None and np.max(np.abs(next_q - self.last_angles)) <= 4.5

                if not can_reach(z):
                    halfway = (trace[-1][0] + z) / 2
                    if halfway - z < .5 or not can_reach(halfway):
                        self.log("contact_limited", measured=c[2], next_target=z)
                        break
                    levels.insert(0, z)
                    z = halfway
            c, tip = self.go(xy, z, 9, self.lowest, single=True)
            rise = float(c[2] - z - self.free)
            off = tip - xy
            trace.append([z, round(c[2], 2), *off.round(2).tolist()])
            self.log("probe", target=z, measured=c[2], tip_delta=off.round(2).tolist(), rise=rise)
            if c[2] < self.lowest:
                raise robot.Blocked("cup below calibrated floor")
            if rise >= PRESS and c[2] <= self.heights["contact_max"]:
                break
            if rise >= 9.0 or (rise < PRESS and np.linalg.norm(off) > AIM_TOLERANCE):
                break
        if not trace:
            raise Unreachable("cup already too low at hover")
        time.sleep(self.heights["settle_seconds"])
        a, c, tip = self.pose()
        c = [*c[:2], float(c[2] + self.height_correction(a)), *c[3:]]
        if c[2] < self.lowest:
            raise robot.Blocked("cup below calibrated floor")
        rise = float(c[2] - trace[-1][0] - self.free)
        self.log("descent", free=self.free, rise=rise, seconds=round(time.monotonic() - started, 2),
                 coords=c, tip_delta=(tip - xy).round(2).tolist(), trace=trace)
        return c, bool(rise >= PRESS and c[2] <= self.heights["contact_max"])

    def up(self, xy):
        self.go(xy, 140.0, 10, self.lowest)
        self.go(xy, TRAVEL_Z, 20, self.lowest)

    def pick(self, block):
        """Hover, suck, lift. Returns False if nothing was touched; whether the block came along is for the camera to say."""
        xy = np.array(block["xy"])
        self.offset = self.default_offset.copy()
        self.choose_tilt(xy)
        say(f"移到方块正上方 {np.round(xy).astype(int).tolist()} mm……")
        aim = self.hover(xy)
        if aim > AIM_TOLERANCE:
            print(f"  aim off by {aim:.0f} mm: the cup would miss the top face", flush=True)
            self.log("missed", aim=aim)
            if self.heights.get("approach"):
                self.up(xy)
            return False
        say("开泵，直着往下压……")
        self.suck()
        if self.heights.get("approach"):
            c, touched = self.calibrated_descent(xy)
        else:
            c, touched = self.descend(xy, self.push_to)
        self.contact_angles, _, tip = self.pose()
        self.log("contact", touched=touched, coords=c, aim=aim, tip_off=round(float(np.linalg.norm(tip - xy)), 1),
                 tip_delta=(tip - xy).round(2).tolist(), target=xy.tolist(), angles=self.contact_angles,
                 top_model_z=blocks.top_z(self.info, block), offset=self.offset.tolist())
        if not touched:
            print(f"  no contact down to {c[2]:.1f} mm", flush=True)
            self.release()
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
        turn = np.radians(self.layout.get("drop_turn_deg", DROP_TURN).get(bin_.get("slot"), 0.0))
        rim = self.layout.get("rim_z_mm", bins.RIM_H)
        carry_low = rim + self.layout.get("carry_clearance_mm", CARRY_LOW - bins.RIM_H)
        drop_low = rim + self.layout.get("release_clearance_mm", DROP_LOW - bins.RIM_H)
        if turn:
            rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            bin_ = {**bin_, "center": (rot @ np.array(bin_["center"])).round(1).tolist()}
        if self.model is not None and self.drop_reference is None:
            raise robot.Blocked("缺少投放前的桶口照片")
        held, center = self.held, np.array(bin_["center"])
        lifted = robot.read(self.mc.get_angles)
        x, y = np.array(block["xy"]) * 150 / np.linalg.norm(block["xy"])
        retract = kinematics.ik_tip(x, y, carry_low + bins.BLOCK + 5, 6.0)
        try:
            over, tilt, back, via = bins.plan(bin_, held, carry_low, [lifted, retract], self.hub_angles,
                                                    BIN_TOLERANCE, layout=self.layout)
        except RuntimeError as exc:
            self.place(block["xy"])
            raise Unreachable(str(exc)) from None
        self.log("plan", bin=bin_, tilt=tilt, back=np.round(back, 1).tolist(), via=len(via))
        say(f"搬到 {bin_.get('color', '')} 桶（{bin_.get('slot', '')}）上方……")
        self.joints(retract, 22, 170)
        for q in via:
            self.joints(q, 25, 195)
        a = self.joints(over, 25, 195)
        over_frame = self.take_frame()
        camera.write_jpg(self.run / "over_bin.jpg", over_frame)
        if self.heights.get("approach"):
            camera.write_jpg(self.run / f"over_bin_{datetime.datetime.now():%H%M%S_%f}.jpg", over_frame)
        # Correct position and sag once from the reading, then let go wherever that ends inside the tolerance.
        shift = back + (center + back - held.middle(a)[:2])
        low = drop_low + (carry_low - held.corners(a)[:, 2].min())
        try:
            q = bins.over_bin(bin_, held, low, tilt, shift)
            bins.check_path(bin_, [a, q], held, layout=self.layout)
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
        say("在桶口松开，确认方块落下……")
        if self.model is None:
            self.release()
            self.log("release_commanded", error=error)
        else:
            before = self.take_frame()
            stamp = datetime.datetime.now().strftime("%H%M%S_%f")
            camera.write_jpg(self.run / f"release_{stamp}_before.jpg", before)
            for attempt, seconds in enumerate((1.2, 2.0), 1):
                self.release(seconds)
                self.log("release_commanded", error=error, attempt=attempt)
                after = self.take_frame()
                camera.write_jpg(self.run / f"release_{stamp}_after_{attempt}.jpg", after)
                evidence = release_evidence(self.drop_reference, before, after, self.model, self.info,
                                            bin_, held.corners(a))
                self.log("release_check", attempt=attempt, **evidence)
                if evidence["confirmed"]:
                    break
            else:
                raise robot.Blocked("桶口画面未确认方块落下，机械臂停在桶上方")
        say("回到起始位置……")
        for q in (over, *via[::-1]):
            self.joints(q, 20, 195)
        self.hub()
        return {"picked": True, "dropped": True, "bin_error_mm": round(error, 1),
                "release_confirmed": self.model is not None}

    def place(self, xy):
        """Put the held block down with its center at `xy` on the board."""
        say(f"放回台面 {np.round(xy).astype(int).tolist()} mm……")
        self.hover(xy)
        c, _ = self.descend(xy, self.place_to)
        self.release()
        self.log("placed", coords=c, xy=list(map(float, xy)))
        self.up(xy)
        self.hub()


def release_evidence(reference, before, after, model, info, destination, held_corners):
    """Compare the held block and exposed bin interior with the wrist stationary."""
    import cv2

    def region(points):
        mask = np.zeros(after.shape[:2], np.uint8)
        hull = cv2.convexHull(np.rint(model.project(points)).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
        return mask

    offset = info["led_to_flange_mm"]
    rim = info.get("bin_layout", {}).get("rim_z_mm", bins.RIM_H)
    opening = region(bins._square(*destination["center"], destination["deg"], bins.HALF_OPEN - 4., rim))
    outline = np.asarray(held_corners, float) - [0., 0., offset]
    held = region(outline)
    held_center = cv2.erode(held, np.ones((9, 9), np.uint8)).astype(bool)
    exposed = (opening > 0) & (cv2.dilate(held, np.ones((15, 15), np.uint8)) == 0)
    smooth = [cv2.GaussianBlur(f, (7, 7), 0) for f in (reference, before, after)]
    static = cv2.absdiff(smooth[1], smooth[2]).max(axis=2)
    arrived = (cv2.absdiff(smooth[0], smooth[2]).max(axis=2) > 30) & (static > 24) & exposed
    # Use a connected patch of new pixels so exposure changes and scattered noise
    # do not qualify. Require the same patch to have changed during the release.
    count, _, stats, _ = cv2.connectedComponentsWithStats(arrived.astype(np.uint8))
    patch = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
    cup_change = float((static[held_center] > 30).mean()) if held_center.any() else 0.
    bin_patch = patch / max(1, int(opening.sum()))
    return {"cup_change": round(cup_change, 4), "bin_patch": round(bin_patch, 4),
            "confirmed": bool(cup_change >= .16 and bin_patch >= .018)}


def check_transfer(before, after, model, info, block, destination, remaining):
    """Separate a release command from camera evidence of a transfer on the white bench."""
    import cv2

    old_xy = np.asarray(block["xy"])
    nearby = min((np.linalg.norm(old_xy - b["xy"]) for b in remaining), default=np.inf)
    rim = info["bin_layout"]["rim_z_mm"]
    opening = bins._square(*destination["center"], destination["deg"], bins.HALF_OPEN - 5., rim)
    polygon = np.rint(model.project(opening)).astype(np.int32)
    roi = np.zeros(before.shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, polygon, 1)
    on = roi.astype(bool)
    change = 0.
    if np.any(on):
        delta = cv2.absdiff(cv2.GaussianBlur(before, (7, 7), 0), cv2.GaussianBlur(after, (7, 7), 0))
        change = float((delta[on].max(axis=1) > 32).mean())
    return {"source_occupied": bool(nearby < bins.BLOCK * .70), "bin_change": round(change, 4),
            "bin_changed": change > .05}


def spot_is_clear(frame, empty, model, info, block):
    """True if the middle of where the block stood looks like the empty board (neighbours may have moved a little)."""
    import cv2

    top = blocks.top_z(info, block)
    spot = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(spot, np.rint(blocks.top_face(model, *block["xy"], block["deg"], 24.0, top)).astype(np.int32), 1)
    return float(blocks.changed_mask(frame, empty, info.get("zone_px", blocks.ZONE_PX))[spot > 0].mean()) < 0.4
