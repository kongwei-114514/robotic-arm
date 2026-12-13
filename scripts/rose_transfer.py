"""Check a saved image of the rose block and plan a move to the upper-right patch.

The command line only analyzes an image. Transfer is a supervised bench experiment.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from team import board_motion as bm
from team import calibration, camera, robot, rose
from team import kinematics as k
from team.board_motion import check, log

PICK_Z = (181, 161, 146, 134, 127, 123, 121, 119, 118)
PLACE_Z = (181, 161, 143, 134, 128)
DEST = [1195, 556]  # projected top, not the point on the wood
BIAS = np.array([6.0, -1.6])  # local approach compensation, not a universal tool offset


def plan(frame):
    model, info = calibration.load()
    det = rose.locate(frame, model, info)
    center = np.array(det["uv"])
    check(np.linalg.norm(center - [1139, 727]) < 19, "rose outside checked pickup area")
    wood = cv2.GaussianBlur(frame[444:610, 1083:1268], (5, 5), 1)
    b, g, r = cv2.split(wood.astype(np.int16))
    bare = ((r - g > 30) & (g - b > 19) & (r > 100)).mean()
    edges = (cv2.Canny(wood, 45, 110) > 0).mean()
    check(bare > 0.95 and edges < 0.015, f"destination is not empty ({bare=}, {edges=})")
    # These travel bounds were checked for this camera, handedness and tool.
    source = np.round(np.array(det["xy_mm"]) + BIAS, 1)
    dest = np.round(model.to_plane(DEST, det["model_z"])[0] + BIAS, 1)
    check(
        np.linalg.norm(source - [120, -125]) < 5 and np.linalg.norm(dest - [147.5, -159]) < 2,
        "calibration or target has changed",
    )
    points = {"entry": [148.0, -123.0, 190.0], "exit": [158.0, -138.0, 189.0]}
    points.update({f"p{z}": [*source, z] for z in PICK_Z})
    points.update({f"d{z}": [*dest, z] for z in PLACE_Z})
    points.update({f"cross{i}": [*p, 181] for i, p in enumerate(np.linspace(source, dest, 4)[1:3])})
    poses = {name: bm.solve(*point) for name, point in points.items()}
    seq = ["entry"] + [f"p{z}" for z in PICK_Z] + ["p134", "p146", "p161", "p181", "cross0", "cross1"]
    seq += [f"d{z}" for z in PLACE_Z] + ["d143", "d161", "d181", "exit"]
    tracks = [bm.home, *bm.outward] + [poses[t] for t in seq] + [bm.test, *bm.inward]
    for a, q in zip(tracks, tracks[1:]):
        check(max(abs(q - a)) < 16.2 and np.all(abs(q) < [39, 55, 135, 68, 32, 86]), "unverified joint step")
        path = k.joint_path(a, q, 31)
        check(
            np.all(path.min(axis=0) > [15, -168, 117]) and np.all(path.max(axis=0) < [235, 0, 425]),
            "path outside the registered workspace",
        )
    return dict(detection=det, pick=source.tolist(), drop=dest.tolist(), target_uv=DEST, points=points)


def check_view(frame, start):
    """Supplementary scene-change alarm. It cannot establish personnel clearance."""
    check(frame is not None and frame.shape == (1080, 1920, 3), "bad camera frame")
    view = frame[::3, ::3]
    check(30 < view.mean() < 190 and view.std() > 25, "exposure")
    b, g, r = cv2.split(view.astype(np.int16))
    delta = np.max(cv2.absdiff(view, start[::3, ::3]), axis=2)
    change = (r - g > 34) & (g - b < 25) & (g - b > -30) & (r > 89) & (delta > 26)
    mask = cv2.morphologyEx(change.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Pink print can be visible while held. Bound its area and travel separately.
    inside = mask[145:307, 337:465]
    check(int(inside.sum()) * 9 < 29300, "unexpected area around the flower")
    inside[:] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    largest = int(stats[1:, 4].max()) * 9 if n > 1 else 0
    check(largest < 950 and int(mask.sum()) * 9 < 2900, f"unexpected scene change {largest}")


class Transfer:
    def __init__(self, mc, cam, reference, run):
        self.mc, self.cam, self.ref, self.run = mc, cam, reference, run
        bm.folder = run
        self.a, self.c = bm.verified(mc)
        self.targets = {}
        self.possible_load = False
        check(mc.check_async_or_sync() == 1, "controller mode")
        temps = mc.get_servo_temps()
        check(
            isinstance(temps, list) and len(temps) == 6 and min(temps) > 0 and max(temps) < 55, "temperature"
        )

    def observe(self, name=None):
        f = self.cam.frame(flush=3 if name else 0)
        try:
            check_view(f, self.ref)
        except Exception:
            camera.write_jpg(self.run / "interruption.jpg", f)
            raise
        if name:
            camera.write_jpg(self.run / (name + ".jpg"), f)
            log(event="capture", name=name, coords=self.c.tolist())
        return f

    def go(self, key, speed):
        q = self.targets[key] if isinstance(key, str) else key
        name = key if isinstance(key, str) else "transit"
        log(event="step", name=name)
        self.a, self.c = bm.travel(self.a, [q], speed, self.mc, self.observe)
        log(event="result", name=name, coords=self.c.tolist(), angles=self.a.tolist())
        return self.c

    def approach(self):
        check(max(abs(self.a)) < 2.2 and self.c[2] > 412, "not at upright start")
        self.job = plan(self.observe("before"))
        print("identified", self.job["detection"], "pick", self.job["pick"], "drop", self.job["drop"])
        for key, xyz in self.job["points"].items():
            self.targets[key] = bm.match(self.mc, *xyz, bm.test)
            time.sleep(0.05)
        self.save()
        frame = self.observe("ready")
        check(np.linalg.norm(np.subtract(plan(frame)["pick"], self.job["pick"])) < 1, "rose moved")
        diff = cv2.absdiff(frame, self.ref)
        check(
            diff[380:1040, 660:1350].mean() < 9 and (diff[::3, ::3].max(axis=2) > 55).mean() < 0.015,
            "scene changed",
        )
        for q in bm.outward:
            self.go(q, 12)
        for key in ("entry", "p181", "p161", "p146", "p134"):
            self.go(key, 11 if key not in ("p146", "p134") else 8)
        self.observe("aligned")
        self.save()
        print("aligned", self.a, self.c)

    def save(self):
        state = dict(
            job=self.job,
            angles=self.a.tolist(),
            coords=self.c.tolist(),
            targets={t: q.tolist() for t, q in self.targets.items()},
        )
        (self.run / "plan.json").write_text(json.dumps(state, indent=2), encoding="utf8")

    def resume(self):
        state = json.loads((self.run / "plan.json").read_text(encoding="utf8"))
        self.job = state["job"]
        self.targets = {key: np.array(q) for key, q in state["targets"].items()}
        check(
            max(abs(self.a - state["angles"])) < 1.2 and np.linalg.norm(self.c[:3] - state["coords"][:3]) < 2,
            "arm changed while idle",
        )
        self.observe()

    def check_tip(self, limit):
        axis = k.flange_transform(self.a)[:3, 2]
        tip = self.c[:2] + 76.24 * axis[:2]
        delta = tip - self.job["detection"]["xy_mm"]
        print("tip delta", delta.round(1))
        log(event="tip", xy=tip.tolist(), delta=delta.tolist())
        check(np.linalg.norm(delta) < limit and axis[2] < -0.994, "tip outside target")

    def release(self):
        try:
            robot.pump_off(self.mc, release=0.8)
        finally:
            self.mc.set_basic_output(robot.PUMP_PIN, 1)
            time.sleep(0.10)
            self.mc.set_basic_output(robot.VALVE_PIN, 1)
        log(event="pump_off")
        print("pump off")

    def pickup(self):
        check(
            max(abs(self.a - self.targets["p134"])) < 2.5 and 127 < self.c[2] < 134,
            "unexpected approach pose",
        )
        self.check_tip(9)
        start = self.observe("pre_pick")
        anchor = camera.imread_unicode(self.run / "aligned.jpg")
        check(cv2.absdiff(start, anchor)[438:817, 872:1285].mean() < 14, "scene no longer aligned")
        check((robot.PUMP_PIN, robot.VALVE_PIN) == (5, 2), "unexpected pump setup")
        self.mc.set_basic_output(2, 1)
        time.sleep(0.1)
        robot.pump_on(self.mc)
        log(event="pump_on")
        time.sleep(0.25)
        free = self.c[2] - 134
        xy = self.c[:2].copy()
        rise = 0.0
        for z in PICK_Z[4:]:
            if self.c[2] < 116.6 or z + free < 114.2:
                break
            last = self.c[2]
            self.go(f"p{z}", 6 if z >= 123 else 4)
            self.check_tip(10.8)
            check(np.linalg.norm(self.c[:2] - xy) < 3.5 and self.c[2] < last + 0.8, "unexpected motion")
            offset = self.c[2] - z
            if z == 127:
                check(-4.6 < offset < 0.2, "unexpected sag")
                free = (free + offset) * 0.5
            rise = offset - free
            log(event="down", z=z, free=free, rise=rise, coords=self.c.tolist())
            print("pickup", z, self.c[:3], "rise", round(rise, 2))
            if rise >= 2.75 or self.c[2] <= 116.65:
                break
        bottom = self.c[2]
        self.observe("bottom")
        time.sleep(0.5)
        if rise < 1.25 or not 116.0 < bottom < 122:
            print("no contact confirmation")
            return False
        self.possible_load = True
        self.go("p134", 7)
        check(2 < self.c[2] - bottom < 17, "lift readback")
        self.go("p146", 8)
        self.observe("lift")
        self.go("p161", 9)
        f = self.observe("lift_check")
        uv = self.job["detection"]["uv"]
        score, dx, dy, scale = track_corner(start, f, uv)
        log(event="tracking", score=score, dx=dx, dy=dy, scale=scale, dz=self.c[2] - bottom)
        held = bool(
            self.c[2] - bottom > 23 and score > 0.61 and -8 < dx < 80 and 12 < dy < 95 and scale >= 1.02
        )
        print("lift evidence", score, dx, dy, scale, "transfer", held)
        if not held:
            self.go("p146", 8)
            self.go("p134", 7)
            if self.c[2] > 125:
                self.go("p123", 5)
            self.possible_load = False
            return False
        return True

    def carry(self):
        self.go("p181", 10)
        check(166 < self.c[2] < 186, "insufficient carrying clearance")
        self.observe("high")
        for key in ("cross0", "cross1", "d181"):
            self.go(key, 9)
            check(166 < self.c[2] < 191, "transport Z outside bounds")
            self.observe(key)
        for key in ("d161", "d143", "d134"):
            self.go(key, 8 if key != "d134" else 6)
            check(np.linalg.norm(self.c[:2] - self.job["drop"]) < 9 and self.c[2] > 120, "placement drift")
        if self.c[2] > 129 and self.c[2] - 6 > 121.5:
            self.go("d128", 5)
        print("release height", self.c)
        self.observe("release")

    def retreat(self, carried):
        route = ["d143", "d161", "d181", "exit"] if carried else ["p134", "p146", "p161", "p181", "entry"]
        for i, key in enumerate(route):
            self.go(key, 8 if i < 2 else 11)
            if i == 1:
                self.observe("withdraw")
        for q in [bm.test, *bm.inward]:
            self.go(q, 11)
        readings = [bm.verified(self.mc) for _ in range(3)]
        check(all(max(abs(a)) < 2.5 and c[2] > 410 for a, c in readings), "home error")
        self.save()
        end = self.observe("after")
        result = dict(
            moving=self.mc.is_moving(),
            errors=self.mc.get_error_information(),
            servo=self.mc.get_servo_status(),
            states=[[a.tolist(), c.tolist()] for a, c in readings],
            markers=camera.markers(end),
            carried=carried,
        )
        (self.run / "home.json").write_text(json.dumps(result, indent=2))
        print("home", result)
        return end

    def finish(self):
        carried = False
        try:
            if self.pickup():
                self.carry()
                carried = True
        except BaseException as exc:
            try:
                self.mc.stop()
            finally:
                if self.possible_load:
                    log(event="hold", reason=str(exc))
                    print("Stopped with possible load. Pump left on for supervised recovery.")
                else:
                    self.release()
            raise
        self.release()
        self.possible_load = False
        time.sleep(0.32)
        final = self.retreat(carried)
        self.verify(final, carried)

    def verify(self, final, carried):
        model, info = calibration.load()
        det = rose.locate(final, model, info)
        expected = model.to_plane(DEST, det["model_z"])[0]
        delta = np.subtract(det["xy_mm"], self.job["detection"]["xy_mm"])
        error = np.linalg.norm(np.subtract(det["xy_mm"], expected))
        ok = bool(carried and error < 12 and np.linalg.norm(delta) > 25 and det["uv"][0] > 1070)
        result = dict(
            rose=det,
            travel_mm=round(float(np.linalg.norm(delta)), 2),
            destination_error_mm=round(float(error), 2),
            confirmed=ok,
        )
        (self.run / "verification.json").write_text(json.dumps(result, indent=2))
        print("verification", result)
        check(ok, "placement not confirmed")


def track_corner(start, lifted, uv):
    # The top left of the sticker stays visible to the overhead camera.
    u, v = uv
    x, y = u - 91, v - 97
    corner = start[y : y + 62, x : x + 55]
    search = lifted[y - 30 : y + 192, x - 35 : x + 172]
    hits = []
    for s in (0.96, 1.0, 1.04, 1.08, 1.12, 1.16, 1.2):
        patch = cv2.resize(corner, None, fx=s, fy=s)
        match = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (i, j) = cv2.minMaxLoc(match)
        hits.append((round(score, 4), i - 35, j - 30, s))
    return max(hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="local 1920 x 1080 overview")
    args = parser.parse_args()
    frame = camera.imread_unicode(args.reference)
    job = plan(frame)
    print("OFFLINE ONLY")
    print(json.dumps(job, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
