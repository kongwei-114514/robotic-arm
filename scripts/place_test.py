"""Placing test with cubes handed over by a person (no vision yet).

  python scripts/place_test.py bin_A bin_C5 bin_D bin_L2 --mode learn    # stop-and-correct, learns commands
  python scripts/place_test.py bin_A bin_C5 bin_D bin_L2                 # smooth (default)

For each route in data/teach/routes.json (scripts/make_route.py):
hub -> pump on -> wait (a person sticks a cube on the suction cup) -> route
waypoints -> release -> back out along the route only until the tool is
--lift mm above the release point -> hub.

--mode learn   every waypoint: move, settle, correct the gravity sag (joint
               error), settle again. The corrected commands are saved in the
               route: "cmd_in" (going in, cube on) and "cmd_out" (backing out,
               empty). Jerky, but it measures what to send.
--mode smooth  sends the learned commands and blends through the waypoints
               without stopping (robot.follow); slower last segment; one check
               at the release point (corrects, and updates cmd_in, only if a
               joint is off by more than 1 deg). Falls back to the taught
               angles where nothing was learned yet (then it ends ~8 mm low).

Before moving, every route's hub->first-waypoint and back-out->hub joint
moves are checked with forward kinematics (refuses if they dip below z=180).
A log goes to runs/<date>/place_<time>.jsonl.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, camera, kinematics, robot  # noqa: E402

ROUTES = ROOT / "data" / "teach" / "routes.json"
MIN_Z = 180.0


def quiet(_):
    pass


def back_out_indices(wps, lift):
    """Waypoints to back out through after releasing: until `lift` mm above the release point."""
    z_release, out = wps[-1]["coords"][2], []
    for i in range(len(wps) - 2, -1, -1):
        out.append(i)
        if wps[i]["coords"][2] >= z_release + lift:
            break
    return out


def check_paths(name, wps, back):
    last_out = wps[back[-1]]["angles"] if back else wps[-1]["angles"]
    lows = {"hub -> first waypoint": kinematics.joint_path(robot.HUB_ANGLES, wps[0]["angles"])[:, 2].min(),
            "back out -> hub": kinematics.joint_path(last_out, robot.HUB_ANGLES)[:, 2].min()}
    for what, z in lows.items():
        if z < MIN_Z:
            raise SystemExit(f"{name}: {what} would dip to z={z:.0f} (< {MIN_Z:.0f}) - not running")


def diff(c, wp):
    return [round(m - t, 1) for m, t in zip(c[:3], wp["coords"][:3])] if c else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("routes", nargs="+")
    ap.add_argument("--mode", choices=["smooth", "learn"], default="smooth")
    ap.add_argument("--wait", type=float, default=5.0)
    ap.add_argument("--speed", type=int, default=15)
    ap.add_argument("--last-speed", type=int, default=10, help="smooth: speed of the last segment into the release point")
    ap.add_argument("--blend", type=float, default=3.0, help="smooth: send the next waypoint when within this many deg")
    ap.add_argument("--lift", type=float, default=25.0, help="after releasing, back out until this many mm above the release point")
    ap.add_argument("--port")
    args = ap.parse_args()

    routes = json.loads(ROUTES.read_text(encoding="utf-8"))
    for name in args.routes:
        if name not in routes:
            raise SystemExit(f"no route {name} in {ROUTES}")
        wps = routes[name]["waypoints"]
        check_paths(name, wps, back_out_indices(wps, args.lift))
        if args.mode == "smooth" and not all("cmd_in" in w for w in wps):
            print(f"note: {name} has no learned commands yet (run --mode learn): using taught angles, it will end ~8 mm low")

    stamp = datetime.datetime.now().strftime("%H%M%S")
    log_path = camera.run_dir() / f"place_{stamp}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8")
    changed = False
    mc = robot.connect(args.port)
    try:
        robot.lock_all(mc)
        print(f"servos locked - mode {args.mode}")
        time.sleep(0.5)
        robot.go_hub(mc, args.speed, iters=1 if args.mode == "learn" else 0)
        for name in args.routes:
            wps = routes[name]["waypoints"]
            back = back_out_indices(wps, args.lift)
            robot.pump_on(mc)
            print(f"[{name}] pump ON - stick a cube on now ({args.wait:.0f} s)")
            time.sleep(args.wait)
            t0 = time.time()
            if args.mode == "learn":
                for i, wp in enumerate(wps):
                    cmd, a, c = robot.move_angles_corrected(mc, wp["angles"], args.speed, wp["coords"],
                                                            iters=3 if i == len(wps) - 1 else 2, log=quiet)
                    wp["cmd_in"] = [round(v, 2) for v in cmd]
                    print(f"    W{i} at {robot.fmt(c[:3]) if c else None}  diff {diff(c, wp)}  learned cmd_in")
                changed = True
            else:
                cmds = [w.get("cmd_in", w["angles"]) for w in wps]
                a, c, secs = robot.follow(mc, cmds, args.speed, args.blend, args.last_speed, wps[-1]["coords"])
                err = [t - m for t, m in zip(wps[-1]["angles"], a)] if a else [0] * 6
                print(f"    went in ({len(wps)} waypoints) in {secs:.1f} s; release point at {robot.fmt(c[:3]) if c else None}  diff {diff(c, wps[-1])}")
                if max(abs(e) for e in err) > 1.0:
                    new = [round(q + e, 2) for q, e in zip(cmds[-1], err)]
                    print(f"    joint error {[round(e, 2) for e in err]} > 1 deg: correcting once and updating cmd_in")
                    mc.send_angles(new, args.last_speed)
                    time.sleep(0.6)
                    a, c, _ = robot.wait_settled(mc, wps[-1]["coords"], 10)
                    wps[-1]["cmd_in"] = new
                    changed = True
                    print(f"    release point now {robot.fmt(c[:3]) if c else None}  diff {diff(c, wps[-1])}")
            t_in = time.time() - t0
            robot.pump_off(mc)
            print(f"[{name}] released")
            t1 = time.time()
            if args.mode == "learn":
                for i in back:
                    cmd, a2, c2 = robot.move_angles_corrected(mc, wps[i]["angles"], args.speed, wps[i]["coords"], iters=2, log=quiet)
                    wps[i]["cmd_out"] = [round(v, 2) for v in cmd]
                    print(f"    back W{i} at {robot.fmt(c2[:3]) if c2 else None}  diff {diff(c2, wps[i])}  learned cmd_out")
                robot.go_hub(mc, args.speed)
            else:
                cmds = [wps[i].get("cmd_out", wps[i]["angles"]) for i in back] + [list(robot.HUB_ANGLES)]
                robot.follow(mc, cmds, args.speed, args.blend, target_coords=[*robot.ENTRY, *robot.DOWN])
            t_out = time.time() - t1
            print(f"[{name}] in {t_in:.1f} s, release 1.0 s, back to hub {t_out:.1f} s")
            log.write(json.dumps({"route": name, "mode": args.mode, "release_coords": c, "release_diff": diff(c, wps[-1]),
                                  "t_in": round(t_in, 2), "t_out": round(t_out, 2)}) + "\n")
            log.flush()
        print("done")
    except KeyboardInterrupt:
        mc.stop()
        print("Ctrl+C - arm stopped")
    finally:
        mc._serial_port.close()
        log.close()
        if changed:
            for name in args.routes:
                routes[name]["learned"] = datetime.datetime.now().isoformat(timespec="seconds")
            ROUTES.write_text(json.dumps(routes, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"learned commands saved -> {ROUTES.relative_to(ROOT)}")
        print(f"log -> {log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
