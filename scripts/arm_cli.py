"""Step-by-step tool for driving the arm, teaching by hand, and looking through the camera.

Each call does one thing, so a pick-and-place can be done and debugged one
step at a time. Port / camera index come from config/local.toml or
auto-detection (team/config.py). Run from the repo root with the media-cog env:

  Look
    python scripts/arm_cli.py status
    python scripts/arm_cli.py snap [--name NAME] [--index 2]     # runs/<date>/NAME.jpg + ArUco markers
  Move (each move waits until the arm has settled; it sags 5-10 mm below the command)
    python scripts/arm_cli.py angles A1 A2 A3 A4 A5 A6 [--speed 20]
    python scripts/arm_cli.py coords X Y Z [RX RY RZ] [--speed 20] [--corrected]   # default tool-down 180 0 -45
    python scripts/arm_cli.py home [--speed 20]                  # lifts to z>=200 first if it is low
    python scripts/arm_cli.py hub                                # fixed joint pose above the zone (no IK choice)
    python scripts/arm_cli.py taught LABEL [--corrected]         # replay a taught record's joint angles (+ sag fix)
    python scripts/arm_cli.py descend X Y Z_START --floor Z [--step 2]   # only near a TAUGHT height
  Pump / LED
    python scripts/arm_cli.py pump on|off
    python scripts/arm_cli.py led on|off
  Calibrated (set [bench].calibration in config/local.toml, see doc/teaching_calibration.md)
    python scripts/arm_cli.py where U V --contact-z Z            # pixel -> arm (x, y) on that surface, no motion
    python scripts/arm_cli.py hover-pixel U V --contact-z Z [--above 30]   # hover over that pixel
  Teach by hand (see doc/teaching_calibration.md)
    python scripts/arm_cli.py release --holding    # joints go limp: HOLD THE ARM FIRST
    python scripts/arm_cli.py record LABEL [--note TEXT] [--snap]   # append to data/teach/records.jsonl
    python scripts/arm_cli.py lock                 # joints hold the current pose again

--contact-z is the z that get_coords() reports when the suction tip touches
that surface (taught, e.g. a cube_*_top record). Ctrl+C stops the arm.
"""
import argparse
import time
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import calibration, camera, picker, robot, teach  # noqa: E402


def report(tag, angles, coords, reached, target=None):
    print(f"{tag}: {'settled' if reached else 'NOT settled (timeout)'}")
    print(f"  angles = {angles}")
    print(f"  coords = {coords}")
    if target is not None and coords:
        diff = [c - t for c, t in zip(coords[:3], target[:3])]
        print(f"  measured - command (x, y, z) = {robot.fmt(diff)}")
        if max(abs(diff[0]), abs(diff[1])) > 15 or abs(diff[2]) > 20:
            print("  WARNING: far from the command - the arm probably did NOT go there (out of reach / no IK solution?)")


def pixel_target(args):
    """Arm (x, y) of pixel (U, V) on the surface the tip touches at --contact-z."""
    if len(args.vals) != 2 or args.contact_z is None:
        raise SystemExit(f"usage: {args.cmd} U V --contact-z Z  (Z = get_coords() z when the tip touches that surface)")
    model, cal = calibration.load()
    d = args.led_to_tip if args.led_to_tip is not None else cal.get("led_to_tip_mm")
    if d is None:
        raise SystemExit("LED-to-tip distance unknown: pass --led-to-tip D or run fit_calibration.py --out PROFILE --only-led-to-tip D")
    u, v = (float(s) for s in args.vals)
    x, y = model.to_plane([[u, v]], calibration.surface_z(args.contact_z, d))[0]
    ox, oy = cal.get("tool_offset_xy", [0.0, 0.0])
    target = float(x + ox), float(y + oy)
    if args.cmd == "hover-pixel":
        if not cal.get("zone_px") or cal.get("led_to_flange_mm") is None:
            raise SystemExit("悬停前请核对当前工作台的 zone_px 和 led_to_flange_mm。")
        x0, y0, x1, y1 = cal["zone_px"]
        if not (x0 <= u <= x1 and y0 <= v <= y1):
            raise SystemExit("this pixel is not on the wooden board: the arm would come down on a bin")
        tool = d - cal["led_to_flange_mm"]
        if picker.lean_for(target, tool, (0, 0)) != 0:
            raise SystemExit(f"({target[0]:.0f}, {target[1]:.0f}) mm is out of reach with the tool upright")
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("vals", nargs="*")
    ap.add_argument("--port")
    ap.add_argument("--speed", type=int, default=20)
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--corrected", action="store_true", help="coords / taught: close the loop on the measured position / angles (sag)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--floor", type=float, default=None, help="descend: lowest MEASURED z (taught surface - 4)")
    ap.add_argument("--contact-z", type=float, default=None)
    ap.add_argument("--above", type=float, default=30.0)
    ap.add_argument("--led-to-tip", type=float, default=None)
    ap.add_argument("--holding", action="store_true", help="confirm someone is holding the arm (release)")
    ap.add_argument("--note", default="")
    ap.add_argument("--snap", action="store_true", help="record: also save a camera frame")
    args = ap.parse_args()
    speed = max(1, min(args.speed, 40))

    if args.cmd == "snap":
        with camera.Camera(args.index) as cam:
            frame, idx = cam.frame(), cam.index
        name = args.name or datetime.datetime.now().strftime("snap_%H%M%S")
        print(f"camera {idx}: saved", camera.save(frame, name))
        print("markers", camera.markers(frame))
        return
    if args.cmd in ("where", "hover-pixel"):
        x, y = pixel_target(args)
    if args.cmd == "where":
        print(f"pixel ({args.vals[0]}, {args.vals[1]}) on the surface touched at z={args.contact_z} -> arm x={x:.1f} y={y:.1f}")
        return

    mc = robot.connect(args.port)
    try:
        if args.cmd == "status":
            print("power", mc.is_power_on(), "| all servos enabled", mc.is_all_servo_enable())
            print("angles", robot.read(mc.get_angles))
            print("coords", robot.read(mc.get_coords))
        elif args.cmd == "angles":
            report("angles", *robot.move_angles(mc, [float(v) for v in args.vals], speed))
        elif args.cmd == "coords":
            target = [float(v) for v in args.vals]
            if len(target) == 3:
                target += list(robot.DOWN)
            if len(target) != 6:
                raise SystemExit("usage: coords X Y Z [RX RY RZ]")
            if args.corrected:
                cmd, a, c = robot.move_corrected(mc, target, speed)
                print(f"command {robot.fmt(cmd[:3])} to reach measured {robot.fmt(target[:3])}")
                report("coords", a, c, True, target)
            else:
                report("coords", *robot.goto(mc, target, speed, args.mode), target)
        elif args.cmd == "home":
            report("home", *robot.go_home(mc, speed))
        elif args.cmd == "hub":
            cmd, a, c = robot.go_hub(mc, speed)
            report("hub", a, c, True, [*robot.ENTRY, *robot.DOWN])
        elif args.cmd == "taught":
            if len(args.vals) != 1:
                raise SystemExit("usage: taught LABEL [--corrected]   (replays the taught joint angles)")
            rec = teach.latest_record(args.vals[0])
            if args.corrected:
                cmd, a, c = robot.move_angles_corrected(mc, rec["angles"], speed, target_coords=rec["coords"])
                ok = True
                print(f"  final joint command = {[round(x, 2) for x in cmd]}")
            else:
                mc.send_angles(rec["angles"], speed)
                time.sleep(0.6)
                a, c, ok = robot.wait_settled(mc, rec["coords"], timeout=20)
            report(f"taught {rec['label']} ({rec['time']})", a, c, ok, rec["coords"])
            if a:
                print(f"  joint error vs taught = {[round(x - y, 2) for x, y in zip(a, rec['angles'])]}")
        elif args.cmd == "descend":
            if args.floor is None or len(args.vals) != 3:
                raise SystemExit("usage: descend X Y Z_START --floor Z [--step 2]   (floor = taught surface - 4)")
            x, y, z0 = (float(v) for v in args.vals)
            robot.descend(mc, x, y, z0, step=args.step, z_floor=args.floor)
        elif args.cmd == "pump":
            (robot.pump_on if args.vals[0] == "on" else robot.pump_off)(mc)
            print("pump", args.vals[0])
        elif args.cmd == "led":
            robot.set_led(mc, robot.LED_ON if args.vals[0] == "on" else robot.LED_OFF)
            print("led", args.vals[0])
        elif args.cmd == "hover-pixel":
            z = args.contact_z + max(args.above, 20.0)
            print(f"pixel ({args.vals[0]}, {args.vals[1]}) -> hover at measured ({x:.1f}, {y:.1f}, {z:.1f})")
            robot.leave_home(mc, speed)
            cur = robot.read(mc.get_coords)
            if cur and cur[2] < 200:
                robot.goto(mc, [cur[0], cur[1], 220, *robot.DOWN], 15)
            robot.goto(mc, [x, y, max(z, 220), *robot.DOWN], speed)  # travel high, then go down
            cmd, a, c = robot.move_corrected(mc, [x, y, z, *robot.DOWN], min(speed, 15))
            print(f"command {robot.fmt(cmd[:3])}")
            report("hover", a, c, True, [x, y, z])
        elif args.cmd == "release":
            if not args.holding:
                raise SystemExit("The arm drops when released. Hold it, then run: release --holding")
            robot.release_all(mc)
            print("all servos released - move the arm by hand, then `record LABEL` and `lock`")
        elif args.cmd == "lock":
            robot.lock_all(mc)
            print("all servos locked at", robot.read(mc.get_angles))
        elif args.cmd == "record":
            if not args.vals:
                raise SystemExit("usage: record LABEL [--note TEXT] [--snap]")
            image = None
            if args.snap:
                with camera.Camera() as cam:
                    frame = cam.frame()
                image = str(camera.save(frame, f"teach_{args.vals[0]}").relative_to(camera.ROOT))
            rec = robot.record(mc, args.vals[0], note=args.note, image=image)
            print("recorded ->", robot.TEACH_FILE.relative_to(camera.ROOT))
            print(" ", rec)
        else:
            raise SystemExit(f"unknown command {args.cmd}")
    except KeyboardInterrupt:
        mc.stop()
        print("Ctrl+C - stopped")
    finally:
        mc._serial_port.close()


if __name__ == "__main__":
    main()
