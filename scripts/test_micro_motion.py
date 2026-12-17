"""Micro-motion test for the myCobot 280 M5.

Moves each joint by a few degrees (one at a time, slowly), waits until it gets
there, then sends it back. At the end the whole arm returns to the pose it
started in.

Run with the media-cog env (arm on external power, Transponder > USB UART):
    D:\\miniconda3\\envs\\media-cog\\python.exe scripts/test_micro_motion.py [--port COM13] [--delta 5] [--speed 20] [--yes]

Press Ctrl+C at any time to stop the arm.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from pymycobot import MyCobot280  # noqa: E402

from team.config import resolve_port  # noqa: E402

TOL = 2.0  # degrees: close enough to count as "reached"
TIMEOUT = 8.0  # seconds to wait for each move
LIMIT_MARGIN = 3.0  # stay this far inside each joint's limit


def read_angles(mc, tries=10):
    for _ in range(tries):
        a = mc.get_angles()
        if isinstance(a, list) and len(a) == 6:
            return a
        time.sleep(0.1)
    raise RuntimeError("could not read joint angles")


def wait_joint(mc, joint, target):
    """Poll until `joint` is within TOL of `target`. Returns (angle, seconds) or (None, TIMEOUT)."""
    t0 = time.time()
    while time.time() - t0 < TIMEOUT:
        a = mc.get_angles()
        if isinstance(a, list) and len(a) == 6 and abs(a[joint - 1] - target) <= TOL:
            return a[joint - 1], time.time() - t0
        time.sleep(0.15)
    return None, TIMEOUT


def wait_pose(mc, target):
    t0 = time.time()
    while time.time() - t0 < TIMEOUT * 2:
        a = mc.get_angles()
        if isinstance(a, list) and len(a) == 6 and max(abs(x - y) for x, y in zip(a, target)) <= TOL:
            return a
        time.sleep(0.15)
    return read_angles(mc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="default: config/local.toml or auto-detect")
    ap.add_argument("--delta", type=float, default=5.0, help="degrees per joint (max 10)")
    ap.add_argument("--speed", type=int, default=20, help="1-100, keep it low")
    ap.add_argument("--yes", action="store_true", help="skip the 'press Enter' prompt")
    args = ap.parse_args()
    delta = min(abs(args.delta), 10.0)
    speed = max(1, min(args.speed, 40))

    mc = MyCobot280(resolve_port(args.port), 115200)
    time.sleep(0.5)

    if mc.is_controller_connected() != 1:
        raise SystemExit("Atom not connected - check power and Transponder > USB UART mode.")
    if mc.is_power_on() != 1:
        raise SystemExit("Servos are not powered (is_power_on != 1). Not moving anything.")

    start = read_angles(mc)
    limits = [(mc.get_joint_min_angle(j), mc.get_joint_max_angle(j)) for j in range(1, 7)]
    print("Start angles:", start)
    print("Joint limits:", limits)

    plan = []
    for j in range(1, 7):
        lo, hi = limits[j - 1]
        cur = start[j - 1]
        tgt = cur + delta if cur + delta <= hi - LIMIT_MARGIN else cur - delta
        if not (lo + LIMIT_MARGIN <= tgt <= hi - LIMIT_MARGIN):
            tgt = None  # too close to both limits, skip
        plan.append(tgt)
    print("Plan (target per joint):", plan)

    if not args.yes:
        input(f"Each joint moves by {delta} deg at speed {speed}. Clear the area, then press Enter... ")

    results = []
    try:
        for j in range(1, 7):
            tgt = plan[j - 1]
            if tgt is None:
                results.append((j, start[j - 1], None, None, None, "skipped (near limit)"))
                continue
            mc.send_angle(j, tgt, speed)
            reached, dt = wait_joint(mc, j, tgt)
            mc.send_angle(j, start[j - 1], speed)
            back, _ = wait_joint(mc, j, start[j - 1])
            ok = reached is not None and back is not None
            results.append((j, start[j - 1], tgt, reached, dt, "OK" if ok else "TIMEOUT"))
            print(f"J{j}: {start[j-1]:8.2f} -> {tgt:8.2f}  reached={reached}  t={dt:.1f}s  back={back}")
    except KeyboardInterrupt:
        print("\nCtrl+C - stopping arm")
        mc.stop()
    else:
        mc.send_angles(start, speed)
        wait_pose(mc, start)
    finally:
        end = read_angles(mc)
        err = [round(e - s, 2) for e, s in zip(end, start)]
        print("\nJoint  start     target    reached   time  result")
        for j, s, t, r, dt, res in results:
            t_s = f"{t:8.2f}" if t is not None else "     -  "
            r_s = f"{r:8.2f}" if r is not None else "     -  "
            dt_s = f"{dt:4.1f}s" if dt is not None else "   - "
            print(f"J{j}   {s:8.2f}  {t_s}  {r_s}  {dt_s}  {res}")
        print("End angles:   ", end)
        print("Return error: ", err, "(deg)")
        mc._serial_port.close()


if __name__ == "__main__":
    main()
