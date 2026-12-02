"""Move the myCobot 280 M5 back to a known pose (default: all joints 0 = upright).

Run with the media-cog env (arm on external power, Transponder > USB UART):
    D:\\miniconda3\\envs\\media-cog\\python.exe scripts/reset_arm.py [--port COM13] [--speed 20]
    D:\\miniconda3\\envs\\media-cog\\python.exe scripts/reset_arm.py --angles 0 0 0 0 0 0

If the arm is low over the board, lift it first (arm_cli.py coords ... with a
high z) so the joint-space move back to zero cannot sweep through the cubes.
Press Ctrl+C to stop the arm immediately.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from pymycobot import MyCobot280  # noqa: E402

from team.config import resolve_port  # noqa: E402

TOL = 3.0  # degrees (J4 settles ~3 deg off zero under gravity; 2 deg gave false "NOT REACHED")
TIMEOUT = 30.0  # seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="default: config/local.toml or auto-detect")
    ap.add_argument("--speed", type=int, default=20, help="1-100, keep it low")
    ap.add_argument("--angles", type=float, nargs=6, default=[0, 0, 0, 0, 0, 0])
    args = ap.parse_args()
    speed = max(1, min(args.speed, 50))
    target = list(args.angles)

    mc = MyCobot280(resolve_port(args.port), 115200)
    time.sleep(0.5)
    if mc.is_controller_connected() != 1:
        raise SystemExit("Atom not connected - check power and Transponder > USB UART mode.")
    if mc.is_power_on() != 1:
        raise SystemExit("Servos are not powered (is_power_on != 1).")

    mc.set_basic_output(5, 1)  # make sure the pump is off
    start = mc.get_angles()
    print("start :", start)
    print("target:", target, f"speed={speed}")

    t0 = time.time()
    last = start
    try:
        mc.send_angles(target, speed)
        while time.time() - t0 < TIMEOUT:
            a = mc.get_angles()
            if isinstance(a, list) and len(a) == 6:
                last = a
                print(f"  {time.time() - t0:4.1f}s {a}")
                if max(abs(x - y) for x, y in zip(a, target)) <= TOL:
                    break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Ctrl+C - stopping arm")
        mc.stop()
    finally:
        err = [round(x - y, 2) for x, y in zip(last, target)]
        ok = max(abs(e) for e in err) <= TOL
        print("final :", last)
        print("error :", err, "->", "OK" if ok else "NOT REACHED")
        mc._serial_port.close()


if __name__ == "__main__":
    main()
