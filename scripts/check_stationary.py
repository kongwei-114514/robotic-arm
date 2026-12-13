"""Check the configured camera and arm at their current pose, without joint motion.

    python scripts/check_stationary.py          # read only, save a local board photo
    python scripts/check_stationary.py --blink  # also blink the green Atom LED

No arm movement, pump, servo changes or calibration files. Keep at least one
board marker visible. The optional blink leaves the Atom LED green.
"""
import argparse
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.led_calibrate import measure  # noqa: E402
from team import ROOT, calibration, camera, robot  # noqa: E402
from team.config import camera_index, resolve_port  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blink", action="store_true", help="turn the Atom LED off briefly, then green")
    args = parser.parse_args()
    port, index = resolve_port(), camera_index()
    if index is None:
        raise SystemExit("Select an overhead camera in config/local.toml first.")
    with camera.Camera(index) as cam, closing(robot.connect(port)) as mc:
        frame = cam.frame()
        markers = camera.markers(frame)
        print(f"Camera {index} {frame.shape[1]}x{frame.shape[0]} | markers {markers}")
        print(f"{port} | Atom {mc.get_system_version()} | power {mc.is_power_on()} | servos {mc.is_all_servo_enable()}")
        angles, coords = robot.read(mc.get_angles), robot.read(mc.get_coords)
        print(f"angles {angles}\ncoords {coords}")
        if not angles or not coords:
            raise SystemExit("Missing pose data. Check Transponder > USB UART and Atom power.")
        if not set(markers).intersection(camera.KNOWN_MARKERS):
            raise SystemExit("Uncover marker 2 (top left) or 1 (bottom right).")
        captures = ROOT / "data" / "captures"
        print(camera.write_jpg(captures / "overhead_check.jpg", frame))
        if not args.blink:
            return
        if mc.is_moving() != 0:
            raise SystemExit("Standstill not confirmed. Skipping LED test.")
        try:
            on, _, led = measure(mc, cam)
        finally:
            robot.set_led(mc, robot.LED_ON)
        after = robot.read(mc.get_angles)
        if not after:
            raise SystemExit("Lost joint-angle feedback during the LED check.")
        delta = max(abs(a - b) for a, b in zip(angles, after))
        print(f"Maximum joint readback change: {delta:.2f} deg")
        if not led:
            raise SystemExit("No green LED detected in the on/off image difference.")
        print(f"LED center {robot.fmt(led['uv'])} px | dots {led['dots']}/25")
        print(camera.write_jpg(captures / "led_stationary.jpg", calibration.draw_led(on, led)))
        if led["dots"] != 25:
            print("Check the LED photo for missing or extra dots before calibration.")


if __name__ == "__main__":
    main()
