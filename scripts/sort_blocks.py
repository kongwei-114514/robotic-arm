"""Offline route preview and supervised sorting components for the 280 M5 bench.

Running this file never opens a serial port or camera. Units are mm and degrees.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from math import acos, atan2, cos, degrees, radians, sin, sqrt
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from team import board_motion as bm
from team import calibration as cal
from team import camera, robot
from team import kinematics as k
from team.board_motion import check


def calc(x, y, z, tilt=0, yaw=-45):
    # desired free (uncompressed) lip center
    l = 110.4
    m = 96.0
    t = radians(tilt)
    rho2 = x * x + y * y - 63.4**2
    if rho2 <= 0:
        return None
    rho = sqrt(rho2)
    a = atan2(y, x) + atan2(63.4, rho)
    r3 = rho - 75.05 * cos(t) - 121.84 * sin(t)
    z3 = z - 139.32 - 75.05 * sin(t) + 121.84 * cos(t)
    v = (z3 * z3 + r3 * r3 - l * l - m * m) / (2 * l * m)
    if abs(v) > 1:
        return None
    c = -acos(v)
    b = atan2(-r3, z3) - atan2(m * sin(c), l + m * cos(c))
    return np.array(
        [degrees(a), degrees(b), degrees(c), -90 + tilt - degrees(c + b), 0.0, degrees(a) + yaw]
    ).round(2)


def tip(q, dist=76.24):
    T = k.flange_transform(q)
    return T[:3, 3] + dist * T[:3, 2]


def low(q, margin=0):
    t = k.flange_transform(q)
    return (t[:3, 3] + 116.24 * t[:3, 2])[2] - (28.3 + margin) * np.linalg.norm(t[:2, 2])


def locate(f, ref, names=("cat", "clock")):
    check(
        all(image is not None and image.shape == (1080, 1920, 3) for image in (f, ref)),
        "expected two 1920 x 1080 workbench frames",
    )
    sift = cv2.SIFT_create(contrastThreshold=0.025)
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    a = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(g)
    mask[385:1050, 665:1360] = 255
    kp, ds = sift.detectAndCompute(g, mask)
    check(ds is not None and len(ds) >= 2, "no usable keypoints in work area")
    out = {}
    for name, (x, y) in dict(cat=(979, 532), clock=(1014, 924)).items():
        if name not in names:
            continue
        k0, d0 = sift.detectAndCompute(a[y - 74 : y + 74, x - 74 : x + 74], None)
        check(d0 is not None, name + " missing reference features")
        rows = [p for p, q in cv2.BFMatcher().knnMatch(d0, ds, k=2) if p.distance < 0.72 * q.distance]
        check(len(rows) >= 8, name + " not enough matches")
        xs = np.float32([k0[t.queryIdx].pt for t in rows]) - 74
        ys = np.float32([kp[t.trainIdx].pt for t in rows])
        M, good = cv2.estimateAffinePartial2D(xs, ys, ransacReprojThreshold=3.0)
        check(
            M is not None
            and good.sum() >= 7
            and good.mean() > 0.53
            and 0.91 < np.linalg.norm(M[0, :2]) < 1.12,
            name + " unreliable transform",
        )
        out[name] = dict(
            uv=M[:, 2].round(2).tolist(),
            rotation=round(np.degrees(np.arctan2(M[1, 0], M[0, 0])), 2),
            matches=int(good.sum()),
        )
    return out


def intrusion(f, refs, carried=None):
    check(f is not None and f.shape == (1080, 1920, 3), "camera image missing")
    v = f[::3, ::3]
    check(30 < v.mean() < 190 and v.std() > 25, "camera exposure")
    b, g, r = cv2.split(v.astype(np.int16))
    d = np.minimum.reduce([np.max(cv2.absdiff(v, j[::3, ::3]), axis=2) for j in refs])
    mask = (r - g > 34) & (g - b < 25) & (g - b > -30) & (r > 89) & (d > 26)
    # The white arm changes auto-exposure. Match paint already present at
    # the same pixel on the red bin and neighbouring blocks across exposures.
    static_red = (r > 1.55 * g) & (r > 1.42 * b)
    for ref in refs:
        rb, gg, rr = cv2.split(ref[::3, ::3].astype(np.int16))
        old_red = (rr > 1.50 * gg) & (rr > 1.36 * rb) & (rr > 88)
        mask &= ~(static_red & old_red)
    if carried is not None:
        model, q, name = carried
        # Predict the space occupied by the 40 mm block. Only subtract its
        # observed paint/sticker colours within that projection.
        check(name in ("cat", "clock"), "unknown object")
        yy, xx = np.ogrid[: v.shape[0], : v.shape[1]]
        if name == "cat":
            paint = ((r > 1.65 * g) & (r > 1.48 * b)) | ((r > 1.32 * g) & (g - b < 8) & (r > 160))
        else:
            paint = (r > 125) & (g > 85) & (g > 1.55 * b) & (r > g)
        for distance in (76.0, 96.0, 116.0):
            p = tip(q, distance) - [0.0, 0.0, 71.41]
            u, w = model.project(p)[0]
            scale = 1470.0 / (model.camera_center()[2] - p[2])
            near = (xx * 3 - u) ** 2 + (yy * 3 - w) ** 2 < (41 * scale) ** 2
            mask &= ~(near & paint)
    openm = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(openm)
    largest = int(stats[1:, 4].max()) * 9 if n > 1 else 0
    total = int(openm.sum()) * 9
    check(largest < 950 and total < 2900, f"unexpected change {largest} / {total}")


class WorkView(camera.Camera):
    def open(self):
        from cv2_enumerate_cameras import enumerate_cameras

        for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_DSHOW):
            ids = [c.index for c in enumerate_cameras(api) if (c.vid, c.pid) == (0x32E4, 0x9422)]
            if len(ids) != 1:
                continue
            ix = ids[0]
            print("camera", api, ix)
            cap = cv2.VideoCapture(ix, api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                for j in range(2):
                    f = camera._read(cap, 8)
                    if f is None:
                        break
                    aligned = getattr(self, "aligned", None)
                    if (
                        f.shape == (1080, 1920, 3)
                        and f.std() > 24
                        and (
                            2 in camera.markers(f)
                            or (aligned is not None and registered_by_labels(f, aligned))
                        )
                    ):
                        self.index, self.cap = ix, cap
                        return self
                    print("frame", f.shape, f.mean(), f.std())
                cap.release()
            time.sleep(1.3)
        raise RuntimeError("no live registered camera")


def q_down(x, y, z):
    r = calc(x, y, z - 76.24)
    check(r is not None, "unavailable")
    return r


def cat_route(x=163.0, y=-111.2):
    d = {
        z: q_down(x, y, z)
        for z in [206, 184, 163, 144, 133, 126, 119, 118, 141, 156, 172, 190, 208, 225, 237]
    }
    cross = [
        q_down(164, -108, 237),
        q_down(169, -92, 247),
        q_down(172, -72, 254),
        calc(179, -53, 183, 4, -47),
        calc(183, -29, 190, 5, -50),
        calc(184, -8, 193, 6, -53),
        calc(185, 17, 196, 7, -57),
        calc(185, 45, 199, 7, -61),
    ]
    return d, cross


def registered_by_labels(f, ref):
    # The hose can hide tag 2 while the clock occludes tag 1.
    for y, Y, x, X in [(300, 415, 753, 1244), (188, 445, 1300, 1435), (698, 910, 506, 629)]:
        a = f[y:Y, x:X]
        b = ref[y:Y, x:X]
        if cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.90:
            return False
    return True


def same_layout(a, b):
    # Normalized correlation tolerates camera exposure changes.
    def crop(f):
        return cv2.cvtColor(f[395:1010, 685:1350], cv2.COLOR_BGR2GRAY)

    return float(cv2.matchTemplate(crop(a), crop(b), cv2.TM_CCOEFF_NORMED)[0, 0]) > 0.965


def validate_station(f, after_blue=False):
    mark = camera.markers(f)
    check(2 in mark and np.linalg.norm(np.subtract(mark[2], [799, 473])) < 4, "registration")
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    blue = hsv[590:1050, :420]
    red = hsv[85:610, 1490:]
    if not after_blue:
        present = (blue[:, :, 0] > 99) & (blue[:, :, 0] < 132) & (blue[:, :, 1] > 115)
        check(np.mean(present) > 0.62, "blue bin A")
        for x0, y0 in ((60, 750), (290, 764)):
            edge = present[:, x0 : x0 + 50].mean(axis=1) > 0.70
            check(edge.any() and abs(590 + np.argmax(edge) - y0) < 19, "blue rim moved")
    check(np.mean(((red[:, :, 0] < 10) | (red[:, :, 0] > 165)) & (red[:, :, 1] > 120)) > 0.59, "red bin C")
    # The opposite rim is partly outside the image. Check the two visible
    # lower-edge segments of the red rim against the surveyed position.
    for x0, y0 in ((1720, 593), (1850, 582)):
        roi = hsv[510:640, x0 : x0 + 50]
        present = ((roi[:, :, 0] < 10) | (roi[:, :, 0] > 165)) & (roi[:, :, 1] > 120)
        lines = np.flatnonzero(present.mean(axis=1) > 0.7)
        check(len(lines) > 0 and abs(510 + lines[-1] - y0) < 19, "red rim moved")
    return mark


PICK_CENTERS = {"cat": np.array([158.0, -115.0]), "clock": np.array([89.0, -120.0])}
PICK_OFFSETS = {"cat": np.array([5.0, 3.8]), "clock": np.array([5.7, -2.2])}
CONTACT_Z = {"cat": 118, "clock": 119}
APPROACH_Z = {"cat": (133, 126), "clock": (136, 127)}
BIN_CENTERS = {"cat": np.array([187.0, 47.0]), "clock": np.array([118.0, -270.0])}
LIFT_BIAS = np.array([0, 1.45, 1.3, 0.6, 0, 0])


def bounds(q):
    check(np.all(np.abs(q) < [59, 57, 144, 70, 33, 101]), "joint envelope")
    T = k.flange_transform(q)
    x, y, z = T[:3, 3]
    n = T[:3, 2]
    check(114.2 < z < 427 and 15 < x < 229 and -253 < y < 64, "station bounds")
    if z < 178:
        check(
            min(np.linalg.norm([x, y] - PICK_CENTERS[key] - PICK_OFFSETS[key]) for key in PICK_CENTERS) < 18
            and n[2] < -0.990,
            "not on the vertical pick corridor",
        )
    if y > -45 or y < -180:
        check(z > 220 and low(q, 7) > 124, "below carry height near bins")
    if y > -15 or y < -202:
        check(low(q, 7) > 129, "insufficient clearance above rim")
    if z < 340:
        led = T[:3, 3] - 71.41 * n
        check(np.linalg.norm(led - [199, -120, 390]) > 72, "camera mount clearance")


def preflight(steps):
    for a, b in zip(steps, steps[1:]):
        check(max(abs(a - b)) < 16.1, f"unplanned jump {a} to {b}")
        for q in np.linspace(a, b, 31):
            bounds(q)


@dataclass
class Route:
    name: str
    pick: np.ndarray
    heights: dict
    links: list
    approach: list
    lift: list
    cross: list
    back: list

    def validate(self, start):
        d = self.heights
        z0, z1 = APPROACH_Z[self.name]
        last = self.cross[-1]
        check(
            np.linalg.norm(tip(last, 96.24)[:2] - BIN_CENTERS[self.name]) < 13 and 129 < low(last, 7) < 168,
            "planned release outside bin",
        )
        bottom = d[CONTACT_Z[self.name]]
        preflight([start, *self.approach, d[z1], bottom])
        for bias in (0.0, LIFT_BIAS):
            up = [d[z] + bias for z in self.lift]
            preflight([bottom, *up, *self.cross])
            # Also verify the fallback if the block did not lift.
            retreat = [d[z] for z in self.lift[1::-1]]
            if self.lift[0] != z0:
                retreat.append(d[z0])
            preflight([up[2], *retreat, d[z1]])
        preflight([last, *self.back, bm.test, *bm.inward])


def plan_route(name, xy, start=bm.home):
    check(name in PICK_CENTERS, "unknown object")
    check(np.linalg.norm(np.asarray(xy) - PICK_CENTERS[name]) < 3, "pick location moved")
    pick = np.round(np.asarray(xy) + PICK_OFFSETS[name], 1)
    if name == "cat":
        d, cross = cat_route(*pick)
        links = []
        down = [206, 184, 163, 144, 133]
        lift = [141, 156, 172, 190, 208, 225]
        back_z = [225, 208]
    else:
        d, links, cross = clock_route(*pick)
        down = [189, 170, 152, 136]
        lift = [136, 151, 170, 190, 209, 227, 241, 253, 265]
        back_z = [265, 253, 241, 227, 209, 190]
    approach = [*bm.outward, *links, *[d[z] for z in down]]
    back = [*cross[-2::-1], *[d[z] for z in back_z], *links[::-1]]
    plan = Route(name, pick, d, links, approach, lift, cross, back)
    plan.validate(start)
    return plan


def identify(frame, reference, model, meta, names=("cat", "clock")):
    found = locate(frame, reference, names)
    for det in found.values():
        det["xy"] = model.to_plane(det["uv"], 120.0 - meta["led_to_tip_mm"])[0].round(2).tolist()
    return found


def lift_confirmed(match):
    score, dx, dy, scale = match
    return bool(score > 0.56 and scale >= 1.04 and 3 < np.hypot(dx, dy) < 110)


class Sorting:
    def __init__(self, mc, cam, run, reference, *, backgrounds=None):
        """Use reviewed background frames from this bench, separate from sticker templates."""
        self.mc, self.cam, self.run, self.reference = mc, cam, run, reference
        bm.folder = run
        if backgrounds is None:
            backgrounds = [camera.imread_unicode(p) for p in sorted(run.glob("background*.jpg"))]
        self.refs = list(backgrounds)
        check(
            self.refs and all(f is not None and f.shape == (1080, 1920, 3) for f in self.refs),
            "supply reviewed 1920 x 1080 background frames for this station",
        )
        self.a, self.c = bm.verified(mc, bounds)
        self.model, self.meta = cal.load()
        self.name = "cat"
        self.pumping = False
        self.loaded = False
        temps = mc.get_servo_temps()
        check(
            isinstance(temps, list) and len(temps) == 6 and min(temps) > 0 and max(temps) < 55,
            "unexpected temperature",
        )

    def observe(self, name=None, angles=None):
        f = self.cam.frame(flush=3 if name else 0)
        expected = (self.model, self.a if angles is None else angles, self.name) if self.pumping else None
        try:
            intrusion(f, self.refs, expected)
        except Exception:
            camera.write_jpg(self.run / ("stop_" + str(time.time_ns()) + ".jpg"), f)
            raise
        if name:
            camera.write_jpg(self.run / (self.name + "_" + name + ".jpg"), f)
            bm.log(
                event="snapshot", name=self.name + "_" + name, coords=self.c.tolist(), angles=self.a.tolist()
            )
        return f

    def move(self, steps, speed, compensation=None):
        def observe():
            self.observe()

        observe.with_angles = lambda q: self.observe(angles=q)
        for q in steps:
            self.a, self.c = bm.travel(self.a, [q], speed, self.mc, observe, bounds, compensation)

    def checkpoint(self, stage, reason=None):
        path = self.run / "transfer_state.json"
        state = dict(
            stage=stage,
            name=self.name,
            pump_requested=self.pumping,
            may_have_load=self.loaded,
            reason=reason,
            updated=time.time(),
            last_confirmed_angles=self.a.tolist(),
            last_confirmed_coords=self.c.tolist(),
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf8")
        tmp.replace(path)
        bm.log(event="state", **state)

    def start_check(self):
        path = self.run / "transfer_state.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf8"))
            check(
                not saved["may_have_load"] and not saved["pump_requested"] and saved["stage"] == "home",
                "unfinished cycle, inspect before recovery",
            )
        check(max(abs(self.a)) < 2.4 and self.c[2] > 410, "not upright")

    def fault(self, exc):
        # A stopped arm can still be carrying a block. Never vent midair.
        try:
            self.mc.stop()
        except Exception as err:
            print("stop unconfirmed", repr(err))
        try:
            time.sleep(0.25)
            self.a, self.c = bm.verified(self.mc, bounds)
            print("stopped at", self.a, self.c)
        except BaseException as err:
            print("last pose not confirmed", repr(err))
        if self.loaded:
            print("HOLD: possible load, suction left on. No automatic restart.")
            self.checkpoint("hold", str(exc))
        elif self.pumping:
            self.off()
            self.checkpoint("stopped", str(exc))
        else:
            self.checkpoint("stopped", str(exc))

    def release_check(self):
        self.a, self.c = bm.verified(self.mc, bounds)
        xy = tip(self.a, 96.24)[:2]
        goal = BIN_CENTERS[self.name]
        error = float(np.linalg.norm(xy - goal))
        clearance = float(low(self.a, 7))
        bm.log(
            event="release_check",
            object=self.name,
            xy=xy.tolist(),
            error=error,
            min_corner_z=clearance,
            coords=self.c.tolist(),
        )
        check(error < 13 and 129 < clearance < 168, "outside release area")
        self.observe("destination")
        self.checkpoint("over_bin")

    def verify_poses(self, poses):
        for q in poses:
            bounds(q)
            c = bm.read6(lambda q=q: self.mc.angles_to_coords(q.tolist()))
            check(np.linalg.norm(k.fk(q) - c[:3]) < 0.45, "controller disagrees with forward kinematics")
            time.sleep(0.045)

    def start_cat(self):
        self.start_check()
        f = self.observe("initial")
        validate_station(f)
        check(any(same_layout(f, r) for r in self.refs), "layout changed")
        found = identify(f, self.reference, self.model, self.meta)
        plans = {name: plan_route(name, det["xy"], self.a) for name, det in found.items()}
        print("objects", found)
        route = plans["cat"]
        approach = route.approach
        self.verify_poses([*route.heights.values(), *route.cross])
        (self.run / "objects.json").write_text(json.dumps(found, indent=2))
        check(same_layout(self.observe("ready"), f), "scene changed")
        self.checkpoint("approaching")
        self.move(approach[:-2], 12)
        self.move(approach[-2:], 8)
        self.observe("aligned")
        print("aligned", self.a, self.c, "tip", tip(self.a))

    def output(self, pin, signal):
        ack = self.mc.set_basic_output(pin, signal)
        bm.log(event="gpio", pin=pin, signal=signal, reply=repr(ack))
        check(ack == 1, f"no BASIC acknowledgement on pin {pin}")

    def off(self):
        try:
            self.output(robot.PUMP_PIN, 1)
            time.sleep(0.08)
            self.output(robot.VALVE_PIN, 0)
            time.sleep(0.8)
        finally:
            try:
                self.output(robot.PUMP_PIN, 1)
            finally:
                time.sleep(0.08)
                self.output(robot.VALVE_PIN, 1)
        self.pumping = False
        self.loaded = False
        self.checkpoint("vented")
        bm.log(event="pump_off", name=self.name, coords=self.c.tolist())
        print("pump off", self.name)

    def pick(self, d, det, z0, z1):
        check((robot.PUMP_PIN, robot.VALVE_PIN) == (5, 2), "pump setup")
        check(max(abs(self.a - d[z0])) < 2.65 and 125 < self.c[2] < 138, "approach interrupted")
        error = lambda: float(np.linalg.norm(tip(self.a)[:2] - det["xy"]))
        check(error() < 9.5, "outside pickup area")
        f = self.observe("pre_pick")
        check(
            same_layout(f, camera.imread_unicode(self.run / (self.name + "_aligned.jpg"))), "target changed"
        )
        self.output(robot.VALVE_PIN, 1)
        time.sleep(0.1)
        self.pumping = True
        self.checkpoint("starting_pump")
        self.output(robot.PUMP_PIN, 0)
        bm.log(event="pump_on", name=self.name)
        self.move([d[z1]], 7)
        baseline = self.c[2] - z1
        check(-5.0 < baseline < 0.5 and self.c[2] > 120.8 and error() < 9.8, "check above block")
        xy = self.c[:2].copy()
        z = CONTACT_Z[self.name]
        self.move([d[z]], 7)
        rise = self.c[2] - z - baseline
        print("contact", self.c, "delta", round(error(), 2), "rise", round(rise, 2))
        bm.log(
            event="contact",
            name=self.name,
            rise=rise,
            error=error(),
            coords=self.c.tolist(),
            angles=self.a.tolist(),
        )
        self.observe("bottom")
        check(
            np.linalg.norm(self.c[:2] - xy) < 4.1
            and error() < 10.5
            and 116 < self.c[2] < 122.8
            and 1.15 < rise < 6.75,
            "unconfirmed seal",
        )
        time.sleep(0.42)
        return self.c[2]

    def deliver(self, d, cross, det, order):
        name = self.name
        z0, z1 = APPROACH_Z[name]
        start = camera.imread_unicode(self.run / (name + "_aligned.jpg"))
        preflight([self.a, d[z1], d[CONTACT_Z[name]], *[d[z] for z in order], *cross])
        try:
            bottom = self.pick(d, det, z0, z1)
            lift_bias = LIFT_BIAS
            self.loaded = True
            self.checkpoint("lifting")
            self.move([d[z] for z in order[:3]], 9, lift_bias)
            f = self.observe("lift")
            hit = lifted_match(start, f, name, det["uv"])
            print("evidence", name, hit, "dz", round(self.c[2] - bottom, 1))
            bm.log(event="lift", name=name, match=hit, dz=self.c[2] - bottom)
            check(self.c[2] - bottom > 33, "unexpected lift distance")
            if not lift_confirmed(hit):
                print("inconclusive lift, lowering in place")
                self.move([d[z] for z in order[1::-1]], 8)
                # Do not step directly from the second lift pose to the surface.
                if z0 != order[0]:
                    self.move([d[z0]], 7)
                self.move([d[z1]], 6)
                self.observe("returned")
                self.loaded = False
                raise RuntimeError("lift evidence uncertain")
            self.checkpoint("carrying")
            self.move([d[z] for z in order[3:]], 11, lift_bias)
            self.observe("high")
            self.move(cross[:2], 10)
            self.observe("travelling")
            self.move(cross[2:-1], 10)
            self.observe("rim")
            self.move([cross[-1]], 8)
            self.observe("over")
            print("over bin", name, "lip", tip(self.a).round(1), "lowest estimate", round(low(self.a, 7), 1))
            self.release_check()
        except BaseException as exc:
            self.fault(exc)
            raise
        else:
            self.off()
        time.sleep(0.35)
        self.observe("released")

    def home(self, steps):
        self.move([*steps, bm.test, *bm.inward], 12)
        a, c = bm.verified(self.mc)
        check(max(abs(a)) < 2.6 and c[2] > 410, "end pose")
        result = dict(
            angles=a.tolist(),
            coords=c.tolist(),
            moving=self.mc.is_moving(),
            error=self.mc.get_error_information(),
            status=self.mc.get_servo_status(),
        )
        (self.run / (self.name + "_home.json")).write_text(json.dumps(result, indent=2))
        print("home", result)
        check(
            result["moving"] == 0 and result["error"] == 0 and result["status"] == [0] * 6,
            "home status unknown",
        )
        self.checkpoint("home")
        f = self.cam.frame(flush=5)
        camera.write_jpg(self.run / (self.name + "_after.jpg"), f)
        try:
            intrusion(f, self.refs)
        except RuntimeError as err:
            bm.log(event="stationary_view_notice", reason=str(err))
            print("stationary view changed, inspect before next cycle")

    def cat_blue(self):
        found = json.loads((self.run / "objects.json").read_text())
        det = found["cat"]
        route = plan_route("cat", det["xy"])
        self.deliver(route.heights, route.cross, det, route.lift)
        self.home(route.back)

    def clock_red(self):
        self.name = "clock"
        self.start_check()
        check((self.run / "check_blue.jpg").exists(), "blue bin not verified")
        verified_blue = camera.imread_unicode(self.run / "check_blue.jpg")
        check(verified_blue is not None and verified_blue.shape == (1080, 1920, 3), "bad verification frame")
        self.refs.append(verified_blue)
        overview = self.observe("initial")
        validate_station(overview, after_blue=True)
        check(same_layout(overview, verified_blue), "layout changed after blue")
        target = identify(overview, self.reference, self.model, self.meta, ("clock",))["clock"]
        route = plan_route("clock", target["xy"], self.a)
        x, y = route.pick
        enter = route.approach
        self.verify_poses([*route.links, *route.heights.values(), *route.cross])
        print("clock", target, "pick", x, y)
        bm.log(event="clock_plan", target=target, pick=[x, y])
        check(same_layout(self.observe("ready"), overview), "moved before start")
        self.checkpoint("approaching")
        self.move(enter[:-2], 12)
        self.move(enter[-2:], 8)
        self.observe("aligned")
        print("aligned", self.c, "tip", tip(self.a))
        self.deliver(route.heights, route.cross, target, route.lift)
        self.home(route.back)


def clock_route(x=94.7, y=-122.2):
    d = {z: q_down(x, y, z) for z in [189, 170, 152, 136, 127, 119, 118, 151, 190, 209, 227, 241, 253, 265]}
    links = [q_down(143, -121, 194), q_down(122, -122, 191)]
    cross = [
        calc(102, -139, 195, 4, -42),
        calc(104, -159, 200, 8, -39),
        calc(106, -179, 204, 13, -36),
        calc(108, -201, 207, 18, -34),
        calc(108, -221, 210, 23, -31),
        calc(109, -241, 210, 28, -28),
        calc(111, -255, 210, 32, -26),
        calc(113, -264, 207, 34, -25),
    ]
    return d, links, cross


def lifted_match(frame, raised, name, uv):
    u, v = np.rint(uv).astype(int)
    x, y = (u - 99, v - 65) if name == "cat" else (u - 66, v - 97)
    box = frame[y : y + 65, x : x + (42 if name == "cat" else 67)]
    region = raised[y - 48 : y + 195, x - 48 : x + 175]
    fits = []
    for scale in [0.96, 1.0, 1.04, 1.08, 1.12, 1.16, 1.2, 1.24, 1.28, 1.32]:
        patch = cv2.resize(box, None, fx=scale, fy=scale)
        _, value, _, (i, j) = cv2.minMaxLoc(cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED))
        fits.append((round(value, 4), i - 48, j - 48, scale))
    return max(fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="local image of the current board")
    parser.add_argument("--reference", type=Path, help="reviewed sticker template frame for this bench")
    args = parser.parse_args()
    if bool(args.scene) != bool(args.reference):
        parser.error("--scene and --reference must be provided together")
    centers = PICK_CENTERS
    if args.scene:
        scene = camera.imread_unicode(args.scene)
        ref = camera.imread_unicode(args.reference)
        validate_station(scene)
        detections = identify(scene, ref, *cal.load())
        centers = {name: obj["xy"] for name, obj in detections.items()}
    print("OFFLINE ONLY -", "local images" if args.scene else "recorded block centers")
    for name, bin_name in [("cat", "blue A"), ("clock", "red C")]:
        route = plan_route(name, centers[name])
        print(
            name,
            "->",
            bin_name,
            "pick XY",
            route.pick,
            "contact Z",
            CONTACT_Z[name],
            "planned block center XYZ",
            tip(route.cross[-1], 96.24).round(1),
        )


if __name__ == "__main__":
    main()
