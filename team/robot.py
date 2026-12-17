"""Helpers around pymycobot for the myCobot 280 M5 + suction pump.

Behaviour learned on the real arm (see doc/lessons_learned.md):
- Measured z sits 5-10 mm BELOW the command in free air, more when the arm is
  extended. So "wait until measured == command" never finishes: wait until the
  arm has SETTLED instead (goto). When the measured position itself matters,
  close the loop on the reading (move_corrected).
- Build every command from the previous *command*, never from the measured
  pose, or the error adds up step after step.
- When the tool touches something, (measured z - command z) RISES above its
  free-air value. That rise is the contact signal (descend). "It stopped
  moving" is not, because the arm is springy and keeps creeping down; and an
  absolute "measured > command + 3" fires only after 8-13 mm of over-push.
- There is no pressure/vacuum sensor on the suction head.
"""
import json
import statistics
import time

from .config import resolve_port
from .teach import TEACH_FILE

PUMP_PIN, VALVE_PIN = 5, 2  # Basic GPIO, active low (0 = on / open)
DOWN = (180.0, 0.0, -45.0)  # rx, ry, rz: tool pointing straight down. Use the SAME for calibration and picking.
ENTRY = (150.0, 0.0, 250.0)  # known-good first pose from home; out of the overhead camera's view
# Joint angles of ENTRY as solved from home (2026-12-02). Use these instead of the
# coordinates as the hub between places: send_coords picks the IK solution closest
# to the current pose, and from an odd pose it flipped the elbow (J3 +71, J4 -108).
HUB_ANGLES = (24.16, 10.72, -71.71, -31.28, 0.26, -19.07)
LED_ON, LED_OFF = (0, 255, 0), (0, 0, 0)


class Blocked(RuntimeError):
    """The arm does not follow the command: it hit something or a servo gave way. Trying again would hit it again."""


def fmt(v):
    return "(" + ", ".join(f"{x:.1f}" for x in v) + ")"


def connect(port=None):
    from pymycobot import MyCobot280

    mc = MyCobot280(resolve_port(port), 115200)
    time.sleep(0.5)
    if mc.is_controller_connected() != 1:
        raise SystemExit("Atom not connected - check power and Transponder > USB UART mode.")
    return mc


def read(fn, tries=10):
    """Call mc.get_angles / mc.get_coords until it returns 6 numbers."""
    for _ in range(tries):
        v = fn()
        if isinstance(v, list) and len(v) == 6:
            return v
        time.sleep(0.1)
    return None


def wait_until(mc, done, timeout):
    """Poll until done(angles, coords) is True. Returns (angles, coords, reached)."""
    t0 = time.time()
    angles = coords = None
    while time.time() - t0 < timeout:
        angles, coords = read(mc.get_angles), read(mc.get_coords)
        if angles and coords and done(angles, coords):
            return angles, coords, True
        time.sleep(0.25)
    return angles, coords, False


def move_angles(mc, target, speed, timeout=20, tol=3.0):
    mc.send_angles(target, speed)
    return wait_until(mc, lambda a, c: max(abs(x - y) for x, y in zip(a, target)) <= tol, timeout)


def wait_settled(mc, target=None, timeout=15.0, eps=0.5, poll=0.2):
    """Poll until the arm stops moving. Returns (angles, coords, settled).

    Settled = two consecutive readings within `eps` mm of each other, and either
    within 25 mm of `target` or more than 3 s after the call (so a reading taken
    before the motion has started does not count as arrived).
    """
    t0 = time.time()
    last, still, coords = None, 0, None
    while time.time() - t0 < timeout:
        coords = read(mc.get_coords)
        if coords:
            near = target is None or max(abs(c - t) for c, t in zip(coords[:3], target[:3])) < 25
            if last and max(abs(c - p) for c, p in zip(coords[:3], last[:3])) < eps and (near or time.time() - t0 > 3):
                still += 1
                if still >= 2:
                    return read(mc.get_angles), coords, True
            else:
                still = 0
            last = coords
        time.sleep(poll)
    return read(mc.get_angles), coords, False


def goto(mc, target, speed, mode=0, timeout=15.0, min_time=0.6):
    """send_coords, then wait until the arm has settled (it never exactly arrives: it sags).

    Returns (angles, coords, settled). Compare coords with target yourself.
    """
    mc.send_coords([float(v) for v in target], int(speed), mode)
    time.sleep(min_time)
    return wait_settled(mc, target, timeout)


def move_joints_safe(mc, target, speed=15, min_z=175.0, margin=15.0, tol=5.0, timeout=25.0, tries=3):
    """Joint move that is checked before it starts and watched while it runs.

    `min_z` is the lowest flange height allowed, sag included (the arm sits up
    to 13 mm below the command): refuses without motion if forward kinematics
    predicts a lower path, and stops the arm if a reading gets there. An arm
    that has already sunk below `min_z` may still move, as long as it goes up.
    A joint that ends more than `tol` deg from the target (it sagged or was
    nudged) is sent there again, up to `tries` times. What stops the arm is a
    joint more than `margin` deg outside the start-target range, or one that
    never arrives. Returns (angles, coords) once settled.
    """
    from .kinematics import fk, joint_path

    start = read(mc.get_angles)
    if start is None:
        raise RuntimeError("no joint reading - not moving")
    target = [float(v) for v in target]
    height = float(fk(start)[2])
    if height < min_z:
        min_z = height - 3
    low = float(joint_path(start, target)[:, 2].min())
    if low < min_z:
        raise RuntimeError(f"not moving: the path would dip to z={low:.0f} (< {min_z:.0f})")
    settle = 0.7 if max(abs(a - b) for a, b in zip(start, target)) < 8 else 1.5  # s before "not moving" counts as arrived
    lo = [min(a, b) - margin for a, b in zip(start, target)]
    hi = [max(a, b) + margin for a, b in zip(start, target)]
    try:
        for _ in range(tries):
            mc.send_angles(target, int(speed))
            t0, still, prev = time.time(), 0, start
            while time.time() - t0 < timeout:
                time.sleep(0.15)
                a = read(mc.get_angles)
                if a is None or any(not l <= v <= h for l, v, h in zip(lo, a, hi)) or fk(a)[2] < min_z:
                    raise Blocked(f"unexpected motion, angles {a}")
                still = still + 1 if max(abs(x - y) for x, y in zip(a, prev)) < 0.15 else 0
                prev = a
                if time.time() - t0 > settle and still >= 4:
                    break
            if max(abs(x - y) for x, y in zip(prev, target)) <= tol:
                break
        else:
            raise Blocked(f"target {target} not reached, angles {prev}")
    except BaseException:
        mc.stop()
        raise
    return prev, read(mc.get_coords)


def move_corrected(mc, target, speed, iters=3, tol=1.0, max_corr=15.0, log=print):
    """Bring the MEASURED x, y, z to `target` despite sag: command += target - measured, repeated.

    Only for poses at least ~10 mm away from any surface: the command ends up
    below the target. The correction is capped at `max_corr` mm per axis.
    Returns (command, angles, coords).
    """
    cmd = [float(v) for v in target]
    angles, coords, _ = goto(mc, cmd, speed)
    for i in range(iters):
        if not coords:
            break
        err = [t - c for t, c in zip(target[:3], coords[:3])]
        if max(abs(e) for e in err) <= tol:
            break
        for k in range(3):
            cmd[k] = target[k] + max(-max_corr, min(max_corr, cmd[k] - target[k] + err[k]))
        log(f"  correction {i + 1}: measured {fmt(coords[:3])} -> command {fmt(cmd[:3])}")
        angles, coords, _ = goto(mc, cmd, min(speed, 15))
    return cmd, angles, coords


def move_angles_corrected(mc, target, speed, target_coords=None, iters=3, tol=0.5, max_corr=5.0, log=print):
    """Reach taught joint angles despite gravity sag: command += target - measured, repeated.

    Hand-taught poses are read with the servos limp (no load); replayed with
    torque the joints stop 1-2 deg short and the tool ends ~9 mm low. The
    correction is capped at `max_corr` deg per joint. Returns (command, angles, coords).
    """
    target = [float(v) for v in target]
    cmd = list(target)
    mc.send_angles(cmd, int(speed))
    time.sleep(0.6)
    angles, coords, _ = wait_settled(mc, target_coords, timeout=20)
    for i in range(iters):
        if not angles:
            break
        err = [t - a for t, a in zip(target, angles)]
        if max(abs(e) for e in err) <= tol:
            break
        cmd = [t + max(-max_corr, min(max_corr, c - t + e)) for t, c, e in zip(target, cmd, err)]
        log(f"  correction {i + 1}: joint error {[round(e, 2) for e in err]}")
        mc.send_angles(cmd, min(int(speed), 15))
        time.sleep(0.6)
        angles, coords, _ = wait_settled(mc, target_coords, timeout=10)
    return cmd, angles, coords


def follow(mc, waypoints, speed, blend=3.0, last_speed=None, target_coords=None, timeout=20.0):
    """Joint-space waypoints WITHOUT stopping in between (blending).

    The next waypoint is sent as soon as every joint is within `blend` deg of
    the current one (or the arm has stopped short of it), so the arm flows
    through the corners instead of stopping, sagging and being corrected at
    each. Only the last waypoint is waited for (until settled). Send
    sag-compensated commands (learned with move_angles_corrected) so the arm
    needs no correction at the end. Returns (angles, coords, seconds).
    """
    t_start = time.time()
    for i, q in enumerate(waypoints):
        last = i == len(waypoints) - 1
        mc.send_angles([float(v) for v in q], int(last_speed if (last and last_speed) else speed))
        if last:
            break
        t0, prev = time.time(), None
        while time.time() - t0 < timeout:
            a = read(mc.get_angles, tries=2)
            if a:
                if max(abs(x - y) for x, y in zip(a, q)) < blend:
                    break
                if prev and time.time() - t0 > 0.8 and max(abs(x - y) for x, y in zip(a, prev)) < 0.1:
                    break  # stopped short of the waypoint (dead band / sag): go on
                prev = a
            time.sleep(0.05)
    time.sleep(0.3)
    angles, coords, _ = wait_settled(mc, target_coords, timeout)
    return angles, coords, time.time() - t_start


def go_hub(mc, speed=20, min_z=180.0, iters=1):
    """Joint-space move to HUB_ANGLES: same arm configuration every time (no IK choice).

    Refuses (no motion) if forward kinematics predicts that the joint move from
    the current pose would dip below `min_z` on the way (e.g. after the arm was
    locked in an odd hand-held pose).
    """
    from .kinematics import joint_path

    cur = read(mc.get_angles)
    if cur:
        low = float(joint_path(cur, HUB_ANGLES)[:, 2].min())
        if low < min_z:
            raise SystemExit(f"not moving to the hub: the path would dip to z={low:.0f} (< {min_z:.0f}). "
                             "Move the arm higher by hand (release/lock) first.")
    return move_angles_corrected(mc, HUB_ANGLES, speed, target_coords=[*ENTRY, *DOWN], iters=iters, log=lambda s: None)


def pump_on(mc):
    mc.set_basic_output(PUMP_PIN, 0)


def pump_off(mc, release=1.0):
    mc.set_basic_output(PUMP_PIN, 1)
    time.sleep(0.05)
    mc.set_basic_output(VALVE_PIN, 0)  # open the valve so the object drops
    time.sleep(release)
    mc.set_basic_output(VALVE_PIN, 1)


def set_led(mc, rgb):
    """Colour of the Atom's 5x5 LED matrix, e.g. LED_ON / LED_OFF."""
    mc.set_color(*rgb)


def descend(mc, x, y, z_start, step, z_floor, rxyz=DOWN, threshold=3.0, baseline_steps=2,
            max_drift=5.0, speed=10, log=print):
    """Step straight down from COMMAND z_start until contact, the floor, or drift.

    Contact: (measured z - command z) rises more than `threshold` mm above its
    free-air baseline, the median over the first `baseline_steps` steps. During
    those first steps, measured ABOVE command by `threshold` also counts.
    Floor: `z_floor` is a MEASURED height (e.g. the taught surface - 4 mm). We
    stop before the free-air position (command + baseline) would go below it.
    Drift: stop if measured x/y move more than `max_drift` mm (tilting/sliding).

    Start at least baseline_steps * step + 5 mm above the expected contact, and
    only near a TAUGHT height: blind probing pushed cubes and bent the head.
    Returns (coords at contact or None, list of per-step records).
    """
    z_cmd, offsets, steps = float(z_start), [], []
    baseline = x0 = y0 = None
    while True:
        mc.send_coords([x, y, z_cmd, *rxyz], speed, 0)
        time.sleep(1.0)
        _, c, _ = wait_settled(mc, None, timeout=5)
        if not c:
            log("STOP: no reading from the arm")
            return None, steps
        off = c[2] - z_cmd
        if x0 is None:
            x0, y0 = c[0], c[1]
        drift = max(abs(c[0] - x0), abs(c[1] - y0))
        if len(offsets) < baseline_steps:
            offsets.append(off)
            rise, contact = None, off > threshold
            if len(offsets) == baseline_steps:
                baseline = statistics.median(offsets)
        else:
            rise = off - baseline
            contact = rise > threshold
        steps.append({"cmd_z": z_cmd, "coords": c, "offset": off, "rise": rise, "drift": drift})
        tail = f"rise={rise:+5.1f}" if rise is not None else "baseline step"
        log(f"  cmd z={z_cmd:6.1f} -> measured z={c[2]:6.1f}  measured-cmd={off:+5.1f}  {tail}  xy drift={drift:.1f}")
        if contact:
            log(f"CONTACT at measured z={c[2]:.1f}")
            return c, steps
        if drift > max_drift:
            log(f"STOP: x/y drifted {drift:.1f} mm - the tip is tilting or sliding")
            return None, steps
        nxt = z_cmd - step
        free = nxt + (baseline if baseline is not None else off)
        if free < z_floor:
            log(f"STOP: the next free-air position {free:.1f} would be below the floor {z_floor:.1f} (no contact)")
            return None, steps
        z_cmd = nxt


def leave_home(mc, speed=20):
    """From the upright home pose, go to ENTRY with the tool pointing down. No-op if already low."""
    cur = read(mc.get_coords)
    if cur is None or cur[2] > 300:
        return goto(mc, [*ENTRY, *DOWN], speed)
    return None


def go_home(mc, speed=20):
    """Lift to z >= 200 first if low (don't sweep through the cubes), then all joints to 0."""
    cur = read(mc.get_coords)
    if cur and cur[2] < 200:
        goto(mc, [cur[0], cur[1], 220, *cur[3:]], 15)
    return move_angles(mc, [0, 0, 0, 0, 0, 0], speed)


def release_all(mc):
    """Make every joint limp so the arm can be moved by hand. HOLD THE ARM FIRST: it drops."""
    mc.release_all_servos()


def lock_all(mc):
    """Re-enable torque on every joint so the arm holds its current pose."""
    mc.focus_all_servos()


def record(mc, label, note="", image=None, path=TEACH_FILE):
    """Append the current angles + coords to data/teach/records.jsonl and return the record."""
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "angles": read(mc.get_angles),
        "coords": read(mc.get_coords),
        "note": note,
        "image": image,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
