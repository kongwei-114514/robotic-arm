"""Bounded joint commands for the registered M5 bench. Never move on import."""

import datetime
import json
import time
from contextlib import closing, nullcontext

import numpy as np

from team import kinematics as k
from team import robot
from team.config import find_arm_port

folder = None  # set by the runner before issuing a command
home = np.zeros(6)
entry = np.array([-29.79, -7.32, -65.28, -26.54, -21.79, -23.2])
test = np.array([-18.38, -9.73, -78.85, -1.4, 0.0, -63.38])
outward = [q.round(2) for q in np.linspace(home, entry, 7)[1:]] + [
    q.round(2) for q in np.linspace(entry, test, 5)[1:]
]
inward = outward[-2::-1] + [home]


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def log(**vals):
    with (folder / "motion.jsonl").open("a", encoding="utf8") as out:
        print(json.dumps({"time": datetime.datetime.now().isoformat(), **vals}), file=out, flush=True)


def read6(fn):
    v = fn()
    check(isinstance(v, list) and len(v) == 6 and np.isfinite(v).all(), f"{fn.__name__} returned {v}")
    return np.array(v, dtype=float)


def verified(mc, workspace=None):
    flags = []
    for fn in (
        mc.is_controller_connected,
        mc.is_power_on,
        mc.is_all_servo_enable,
        mc.is_free_mode,
        mc.is_moving,
        mc.get_error_information,
    ):
        flags.append(fn())
        time.sleep(0.022)
    check(flags == [1, 1, 1, 0, 0, 0], f"controller flags {flags}")
    check(mc.get_servo_status() == [0] * 6, "servo abnormality or failed read")
    time.sleep(0.045)
    a = read6(mc.get_angles)
    time.sleep(0.048)
    c = read6(mc.get_coords)
    check(np.linalg.norm(k.fk(a) - c[:3]) < 2.0, f"inconsistent coordinates {a} {c}")
    if workspace is not None:
        workspace(a)
        return a, c
    check(114.2 < c[2] < 427 and 15 < c[0] < 235 and -168 < c[1] < 0, f"outside expected region {c}")
    if c[2] < 162:
        check(
            102 < c[0] < 170
            and -168 < c[1] < -106
            and abs(c[3]) > 173
            and abs(c[4]) < 7
            and abs(c[5] + 45) < 7,
            "unexpected XY or tilt",
        )
    return a, c


def arm(serial_id):
    port = find_arm_port()
    from serial.tools import list_ports

    check(
        serial_id and any(p.device == port and p.serial_number == serial_id for p in list_ports.comports()),
        "wrong arm",
    )
    return closing(robot.connect(port))


def send_once(mc, b, speed):
    from pymycobot.common import ProtocolCode

    read = mc._read

    def bounded_read(genre, *args, **kwargs):
        if genre != ProtocolCode.SEND_ANGLES:
            return read(genre, *args, **kwargs)
        kwargs["timeout"] = 2.35
        data = read(genre, *args, **kwargs)
        check(data and len(data) >= 5 and data[3] == genre, f"missing/unexpected motion reply {data!r}")
        return data

    mc._read = bounded_read
    try:
        return mc.send_angles(b.tolist(), int(speed))
    finally:
        mc._read = read


def travel(expected, targets, speed, active, observe, workspace=None, lift_compensation=None):
    check(1 <= speed <= 14, "speed")
    with nullcontext(active) as mc:
        a, c = verified(mc, workspace)
        check(mc.check_async_or_sync() == 1, "unexpected controller mode")

        check(max(abs(a - np.array(expected))) < 1.6, "start differs")
        time.sleep(0.15)
        check(max(abs(a - read6(mc.get_angles))) < 0.6, "not still")
        for b in targets:
            intended = np.round(np.array(b), 2)
            b = intended
            if lift_compensation is not None:
                check(workspace is not None, "load correction requires route checks")
                b = np.round(intended + lift_compensation, 2)
                check(
                    np.all(abs(b - intended) <= [0.01, 1.61, 1.61, 0.91, 0.01, 0.01]),
                    "excessive load correction",
                )
                check(k.fk(b)[2] >= k.fk(intended)[2] and k.fk(intended)[2] > 133, "invalid lift correction")
            check(max(abs(b - a)) < 18.4, "step exceeds bounds")
            path = k.joint_path(a, intended, 31)
            if workspace is not None:
                for intermediate in np.linspace(a, b, 31):
                    workspace(intermediate)
                workspace(intended)
            else:
                check(np.all(np.abs(b) < [39, 55, 135, 68, 32, 86]), "angle exceeds bounds")
                check(
                    min(path[:, 2]) > 114.2
                    and max(path[:, 2]) < 425
                    and min(path[:, 0]) > 15
                    and max(path[:, 0]) < 235
                    and min(path[:, 1]) > -168
                    and max(path[:, 1]) < 0,
                    "path outside limits",
                )
                if min(path[:, 2]) < 162:
                    check(
                        min(path[:, 0]) > 102 and max(path[:, 0]) < 170 and max(path[:, 1]) < -106,
                        "low path outside work area",
                    )
            observe()
            log(
                event="before",
                angles=a.tolist(),
                coords=c.tolist(),
                command=b.tolist(),
                intended=intended.tolist(),
                speed=speed,
            )
            try:
                check(mc.is_moving() == 0, "not idle")
                time.sleep(0.045)
                t = time.monotonic()
                ack = send_once(mc, b, speed)
                ack_time = round(time.monotonic() - t, 3)
                log(event="reply", code=ack, elapsed=ack_time)

                check(ack == 1, "controller did not acknowledge")
                still = 0
                prev = a
                samples = []
                while True:
                    time.sleep(0.12)
                    q = read6(mc.get_angles)
                    if workspace is not None:
                        workspace(q)
                    xyz = k.fk(q)
                    elapsed = time.monotonic() - t
                    samples.append([round(elapsed, 3), q.tolist()])
                    check(
                        np.max(q - np.maximum(a, b)) < 4.0 and np.max(np.minimum(a, b) - q) < 4.0,
                        "angle outside trajectory",
                    )
                    check(
                        xyz[2] > 114.2
                        and xyz[2] < 427
                        and min(path[:, 2]) - 16 < xyz[2] < max(path[:, 2]) + 12,
                        "unexpected height",
                    )
                    check(np.min(np.linalg.norm(path - xyz, axis=1)) < 18, "unexpected path drift")
                    if len(samples) % 2 == 0:
                        if hasattr(observe, "with_angles"):
                            observe.with_angles(q)
                        else:
                            observe()
                    if len(samples) % 3 == 0:
                        time.sleep(0.045)
                        check(mc.get_error_information() == 0, "error status or communication loss")
                    still = still + 1 if max(abs(q - prev)) < 0.28 else 0
                    prev = q
                    check(elapsed < 9, "movement timeout")
                    if elapsed >= 0.68 and still >= 3:
                        time.sleep(0.06)
                        moving = mc.is_moving()
                        check(moving in (0, 1), f"bad motion status {moving}")
                        if moving == 0:
                            break
                time.sleep(0.11)
                a, c = verified(mc, workspace)
                maxerr = float(max(abs(a - b)))
                print("settled", c[:3], "error", round(maxerr, 2))
                log(
                    event="settled",
                    angles=a.tolist(),
                    coords=c.tolist(),
                    max_error_deg=maxerr,
                    samples=samples,
                )
                check(maxerr < 3.8 and np.linalg.norm(c[:3] - path[-1]) < 16, "target not reached")
            except BaseException as exc:
                print("stopping", exc)
                mc.stop()
                time.sleep(0.4)
                print(
                    "after stop", mc.get_angles(), mc.get_coords(), mc.is_moving(), mc.get_error_information()
                )
                log(event="stop", reason=str(exc))
                raise
        return a, c


def solve(x, y, z, seed=test):
    def down(t):
        a, b, c = t
        return np.array([a, b, c, -90.0 - b - c, 0.0, a - 45.0])

    t = np.array(seed[:3], float)
    target = np.array([x, y, z])
    for _ in range(20):
        p = k.fk(down(t))
        if np.linalg.norm(p - target) < 0.001:
            break
        J = np.column_stack([(k.fk(down(t + h)) - p) / 0.001 for h in np.eye(3) * 0.001])
        t += np.linalg.solve(J, target - p)
    q = down(t).round(2)
    check(
        np.linalg.norm(k.fk(q) - target) < 0.1 and np.all(abs(q) < [40, 60, 142, 95, 10, 90]),
        "offline IK failed or outside limits",
    )
    return q


def match(mc, x, y, z, seed):
    target = [x, y, z, *robot.DOWN]
    q = mc.solve_inv_kinematics(list(map(float, target)), list(map(float, seed)))
    check(isinstance(q, list) and len(q) == 6, "no IK")
    time.sleep(0.065)
    c = read6(lambda: mc.angles_to_coords(q))
    log(event="ik", target=target, command=q, forward=c.tolist())
    check(
        np.linalg.norm(c[:3] - [x, y, z]) < 0.5 and abs(c[3]) > 179 and abs(c[4]) < 1 and abs(c[5] + 45) < 1,
        "bad rpy",
    )
    check(
        max(abs(solve(x, y, z, np.array(seed)) - q)) < 0.25 and np.linalg.norm(k.fk(q) - [x, y, z]) < 0.3,
        "FK mismatch",
    )
    return np.array(q)
