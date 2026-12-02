"""LED self-calibration of the overhead camera (doc/teaching_calibration.md section 2).

The arm visits a grid above the Camera Zone with the tool pointing down. At each
point it records get_coords() and finds the Atom LED in the image by switching
the LED off and on (difference of the two frames).

  python scripts/led_calibrate.py --test          # one point (220, 10, 200): is the LED found? cubes may stay
  python scripts/led_calibrate.py --zone-clear    # full grid 4x4 x heights 200/165/130, Camera Zone EMPTY

Output: data/calib/led_<time>.jsonl (commit it) and photos in runs/<date>/ledcal_<time>/.
Next:   python scripts/fit_calibration.py --led-to-tip D

Safety: grid layers below z=175 need --zone-clear (nothing on the board under the grid).
The arm starts and ends at home. Ctrl+C stops it where it is.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, calibration, camera, robot  # noqa: E402

LIMITS = {"x": (150.0, 280.0), "y": (-120.0, 120.0), "z": (110.0, 260.0)}
Z_SAFE_WITH_CUBES = 175.0  # cube tops were touched at z~118 (bent-head data): keep >50 mm above


def snake_grid(x_rng, y_rng, nx, ny):
    def lin(a, b, n):
        return [a] if n == 1 else [a + (b - a) * i / (n - 1) for i in range(n)]

    pts = []
    for i, x in enumerate(lin(*x_rng, nx)):
        ys = lin(*y_rng, ny)
        pts += [(round(x, 1), round(y, 1)) for y in (ys if i % 2 == 0 else ys[::-1])]
    return pts


def measure(mc, cam, settle=0.3):
    """(frame_on, frame_off, detection) at the current pose."""
    robot.set_led(mc, robot.LED_OFF)
    time.sleep(settle)
    off = cam.frame()
    robot.set_led(mc, robot.LED_ON)
    time.sleep(settle)
    on = cam.frame()
    return on, off, calibration.detect_led(on, off)


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="one point only, nothing written to data/calib")
    ap.add_argument("--test-pose", type=float, nargs=3, default=[220.0, 10.0, 200.0], metavar=("X", "Y", "Z"))
    ap.add_argument("--zone-clear", action="store_true", help="confirm the Camera Zone is empty (needed below z=175)")
    ap.add_argument("--x", type=float, nargs=2, default=[180.0, 250.0])
    ap.add_argument("--y", type=float, nargs=2, default=[-45.0, 65.0])
    ap.add_argument("--nx", type=int, default=4)
    ap.add_argument("--ny", type=int, default=4)
    ap.add_argument("--z", type=float, nargs="+", default=[200.0, 165.0, 130.0])
    ap.add_argument("--speed", type=int, default=20)
    ap.add_argument("--port")
    ap.add_argument("--index", type=int, default=None)
    args = ap.parse_args()
    speed = max(1, min(args.speed, 30))

    if args.test:
        pts, zs = [tuple(args.test_pose[:2])], [args.test_pose[2]]
    else:
        pts, zs = snake_grid(args.x, args.y, args.nx, args.ny), sorted(args.z, reverse=True)
    for x, y in pts:
        for z in zs:
            for name, v in (("x", x), ("y", y), ("z", z)):
                lo, hi = LIMITS[name]
                if not lo <= v <= hi:
                    raise SystemExit(f"{name}={v} outside the allowed range {LIMITS[name]}")
    if min(zs) < Z_SAFE_WITH_CUBES and not args.zone_clear:
        raise SystemExit(f"heights below {Z_SAFE_WITH_CUBES} need an EMPTY Camera Zone: clear it, then add --zone-clear")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shots = camera.run_dir() / (f"ledtest_{stamp}" if args.test else f"ledcal_{stamp}")
    data_file = (shots / "points.jsonl") if args.test else (ROOT / "data" / "calib" / f"led_{stamp}.jsonl")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    total = len(pts) * len(zs)
    print(f"{total} point(s): x/y grid {len(pts)} x heights {zs}, speed {speed}")
    print(f"data -> {rel(data_file)}\nphotos -> {rel(shots)}")

    mc = robot.connect(args.port)
    with camera.Camera(args.index) as cam, data_file.open("w", encoding="utf-8") as out:
        found = 0
        try:
            ref = cam.frame()  # arm at home -> board unobstructed
            meta = {
                "type": "meta", "time": stamp, "camera": cam.index, "image_size": [ref.shape[1], ref.shape[0]],
                "markers": camera.markers(ref), "rxyz": list(robot.DOWN), "speed": speed, "start_coords": robot.read(mc.get_coords),
                "reference": rel(camera.write_jpg(shots / "reference.jpg", ref)),
            }
            out.write(json.dumps(meta) + "\n")
            print(f"camera {cam.index}, markers {meta['markers']}")

            robot.leave_home(mc, speed)
            i = 0
            for li, z in enumerate(zs):
                for x, y in (pts if li % 2 == 0 else pts[::-1]):
                    i += 1
                    target = [x, y, z, *robot.DOWN]
                    _, _, settled = robot.goto(mc, target, speed)
                    time.sleep(0.3)  # let it stop swaying
                    angles, coords = robot.read(mc.get_angles), robot.read(mc.get_coords)
                    on, off, det = measure(mc, cam)
                    found += det is not None
                    img = camera.write_jpg(shots / f"p{i:03d}.jpg", calibration.draw_led(on, det))
                    rec = {"type": "point", "i": i, "cmd": target, "coords": coords, "angles": angles,
                           "settled": settled, "led": det, "image": rel(img)}
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    led = f"LED ({det['uv'][0]:.1f}, {det['uv'][1]:.1f}) {det['dots']} dots {det['size']}px" if det else "LED NOT FOUND"
                    print(f"[{i:2d}/{total}] cmd {robot.fmt(target[:3])} measured {robot.fmt(coords[:3]) if coords else None} {led}")
                    if args.test:
                        camera.write_jpg(shots / "off.jpg", off)
                        single = calibration.detect_led(on)
                        print(f"  single-frame detection (no LED-off frame): {single}")
                        print(f"  on/off difference detection:              {det}")
            print("going home")
            robot.go_home(mc, speed)
        except KeyboardInterrupt:
            mc.stop()
            print("Ctrl+C - arm stopped where it is. Move it home with: scripts/arm_cli.py home")
        finally:
            try:
                robot.set_led(mc, robot.LED_ON)
            finally:
                mc._serial_port.close()
    print(f"done: LED found at {found} of {total} point(s)")
    if not args.test:
        print(f"next: python scripts/fit_calibration.py {rel(data_file)} --led-to-tip D")


if __name__ == "__main__":
    main()
