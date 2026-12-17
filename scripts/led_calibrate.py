"""LED self-calibration of the overhead camera (doc/teaching_calibration.md section 2).

The arm visits a grid above the Camera Zone with the tool pointing down. At each
point it records get_coords() and finds the Atom LED in the image by switching
the LED off and on (difference of the two frames).

Current bench (arm and zone as on 2026-12-12), start from the hub pose (arm_cli.py hub):
  python scripts/led_calibrate.py --check                  # 2 high points: does config/calibration.json still fit? cubes may stay
  python scripts/led_calibrate.py --replay --zone-clear    # repeat the recorded 48-point grid, Camera Zone EMPTY (~5 min)

New grid for another layout (starts and ends at home):
  python scripts/led_calibrate.py --test          # one point (220, 10, 200): is the LED found? cubes may stay
  python scripts/led_calibrate.py --zone-clear    # grid 4x4 x heights 200/165/130, Camera Zone EMPTY

Output: data/calib/led_<time>.jsonl (commit it) and photos in runs/<date>/ledcal_<time>/.
Next:   python scripts/fit_calibration.py          (keeps the tool lengths of the existing calibration)

Safety: grid layers below z=175 need --zone-clear (nothing on the board under the grid).
Do not touch the camera during a run: the board markers are compared at every
point and a shift is reported. Ctrl+C stops the arm where it is.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, calibration, camera, kinematics, robot  # noqa: E402

LIMITS = {"x": (150.0, 280.0), "y": (-120.0, 120.0), "z": (110.0, 260.0)}
Z_SAFE_WITH_CUBES = 175.0  # cube tops were touched at z~118 (bent-head data): keep >50 mm above
SAG = 18.0  # replay: lowest reading allowed below a commanded height (measured sag: 7.8-13 mm)
CHECK_POINTS = ("Z200_R4_C2", "Z200_R4_C4")  # high, near the arm, away from the cables
CHECK_LIMIT_MM = 1.0  # mean error below this: keep the calibration (doc/teaching_calibration.md section 2.4)


def snake_grid(x_rng, y_rng, nx, ny):
    def lin(a, b, n):
        return [a] if n == 1 else [a + (b - a) * i / (n - 1) for i in range(n)]

    pts = []
    for i, x in enumerate(lin(*x_rng, nx)):
        ys = lin(*y_rng, ny)
        pts += [(round(x, 1), round(y, 1)) for y in (ys if i % 2 == 0 else ys[::-1])]
    return pts


def measure(mc, cam, settle=0.3, tries=3):
    """(frame_on, frame_off, detection) at the current pose.

    Repeats when not all 25 dots are found: the LED command occasionally does
    not take effect, then both frames look the same and the difference picks up
    some other change in the picture (2026-12-13, 1 of 48 points).
    """
    for _ in range(tries):
        robot.set_led(mc, robot.LED_OFF)
        time.sleep(settle)
        off = cam.frame()
        robot.set_led(mc, robot.LED_ON)
        time.sleep(settle)
        on = cam.frame()
        det = calibration.detect_led(on, off)
        if det and det["dots"] == 25:
            break
    return on, off, det


def recorded_points(path):
    """Points of a recorded grid (label, cmd, command_angles), highest layer first, each layer in a snake."""
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    layers = {}
    for r in rows:
        if r["type"] == "point":
            if not r.get("command_angles") or not r.get("label"):
                raise SystemExit(f"{path} has no command_angles / labels: cannot replay it")
            layers.setdefault(r["cmd"][2], []).append(r)

    def snake(r):
        row, col = (int(s[1:]) for s in r["label"].split("_")[1:])
        return row, col if row % 2 else -col

    out = []
    for i, z in enumerate(sorted(layers, reverse=True)):
        pts = sorted(layers[z], key=snake)
        out += pts if i % 2 == 0 else pts[::-1]
    return out


def visit(mc, cam, shots, i, r, reference, speed):
    """Go to a recorded point and measure the LED there. Returns the new record."""
    robot.move_joints_safe(mc, r["command_angles"], speed, min_z=r["cmd"][2] - SAG)
    time.sleep(0.5)  # let it stop swaying
    angles, coords = robot.read(mc.get_angles), robot.read(mc.get_coords)
    on, off, det = measure(mc, cam)
    seen = camera.markers(off)
    moved = [m for m in seen if m in reference and max(abs(a - b) for a, b in zip(seen[m], reference[m])) > 2.5]
    img = camera.write_jpg(shots / f"{r['label']}.jpg", calibration.draw_led(on, det))
    led = f"LED ({det['uv'][0]:.1f}, {det['uv'][1]:.1f}) {det['dots']} dots" if det else "LED NOT FOUND"
    print(f"[{i:2d}] {r['label']} measured {robot.fmt(coords[:3])} {led}"
          + (f"  WARNING: marker {moved} moved - was the camera or the board touched?" if moved else ""), flush=True)
    return {"type": "point", "i": i, "label": r["label"], "time": datetime.datetime.now().isoformat(),
            "cmd": r["cmd"], "command_angles": r["command_angles"], "coords": coords, "angles": angles,
            "settled": True, "led": det, "markers": seen, "moved": moved, "image": rel(img)}


def leave_grid(mc, pts, speed):
    """From a grid point: straight up to the highest layer over the last point, then to the hub."""
    here = robot.read(mc.get_angles)
    top = max(r["cmd"][2] for r in pts)
    above = min((r for r in pts if r["cmd"][2] == top), key=lambda r: max(abs(a - b) for a, b in zip(here, r["command_angles"])))
    z = float(kinematics.fk(here)[2])
    robot.move_joints_safe(mc, above["command_angles"], speed, min_z=min(z - 3, top - SAG))
    robot.move_joints_safe(mc, robot.HUB_ANGLES, speed)


def replay(args):
    """--check (2 high points, compares with the calibration) or --replay (whole recorded grid, new data file)."""
    model, info = calibration.load()
    path = Path(args.replay or info["source"][0])
    pts = recorded_points(path if path.is_absolute() else ROOT / path)
    if args.check:
        pts = [r for r in pts if r["label"] in CHECK_POINTS]
        if len(pts) != len(CHECK_POINTS):
            raise SystemExit(f"{path} does not contain {CHECK_POINTS}")
    elif not args.zone_clear:
        raise SystemExit("the grid goes down to the cubes: EMPTY the Camera Zone, move the cables away, then add --zone-clear")
    speed = min(args.speed, 15)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shots = camera.run_dir() / (f"ledcheck_{stamp}" if args.check else f"ledcal_{stamp}")
    data_file = (shots / "points.jsonl") if args.check else (ROOT / "data" / "calib" / f"led_{stamp}.jsonl")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(pts)} point(s) from {rel(ROOT / path)}, speed {speed}\ndata -> {rel(data_file)}")

    mc, errors, recs = robot.connect(args.port), [], []
    try:
        start = robot.read(mc.get_angles)
        if start is None or max(abs(a - b) for a, b in zip(start, robot.HUB_ANGLES)) > 4:
            raise SystemExit(f"start from the hub pose (python scripts/arm_cli.py hub), now at {start}")
        with camera.Camera(args.index) as cam, data_file.open("w", encoding="utf-8") as out:
            ref = cam.frame()  # the hub pose is outside the picture
            reference = camera.markers(ref)
            calibration.print_marker_shift(reference)
            out.write(json.dumps({
                "type": "meta", "time": stamp, "camera": cam.index, "image_size": [ref.shape[1], ref.shape[0]],
                "markers": reference, "rxyz": list(robot.DOWN), "speed": speed, "start_coords": robot.read(mc.get_coords),
                "reference": rel(camera.write_jpg(shots / "reference.jpg", ref)), "replay_of": rel(ROOT / path)}) + "\n")
            for i, r in enumerate(pts, 1):
                rec = visit(mc, cam, shots, i, r, reference, speed)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                recs.append(rec)
                if rec["led"]:
                    xyz = kinematics.led_position(rec["coords"], rec["angles"], info.get("led_to_flange_mm", 0.0))
                    errors.append(float(calibration.plane_errors(model, [xyz], [rec["led"]["uv"]])[0]))
            leave_grid(mc, pts, speed)
    except KeyboardInterrupt:
        mc.stop()
        print("Ctrl+C - arm stopped where it is")
        return
    finally:
        try:
            robot.set_led(mc, robot.LED_ON)
        finally:
            mc._serial_port.close()
    if not errors:
        raise SystemExit("LED not found at any point")
    print(f"error of the CURRENT calibration at these points: mean {sum(errors) / len(errors):.2f} mm, max {max(errors):.2f} mm")
    if args.check:
        print("calibration OK, no need to recalibrate" if sum(errors) / len(errors) < CHECK_LIMIT_MM else
              f"calibration is OFF (mean >= {CHECK_LIMIT_MM:g} mm): run --replay --zone-clear, then scripts/fit_calibration.py")
    else:
        touched = [r["label"] for r in recs if r["moved"]]
        if touched:
            print(f"WARNING: markers moved at {len(touched)} point(s), first {touched[0]}: repeat the run, do not fit this file")
        else:
            print(f"next: python scripts/fit_calibration.py {rel(data_file)}")


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="2 high points of the recorded grid: does the current calibration still fit?")
    ap.add_argument("--replay", nargs="?", const="", default=None, metavar="FILE",
                    help="repeat a recorded grid (default: the data file of config/calibration.json)")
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
    if args.check or args.replay is not None:
        return replay(args)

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
