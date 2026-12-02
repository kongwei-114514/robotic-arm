"""Record the arm's joint angles and coordinates while a person moves it by hand.

  python scripts/record_traj.py LABEL [--seconds 40] [--hz 5] [--release-holding] [--note TEXT]

--release-holding  release all servos first: someone MUST be holding the arm.
Writes data/teach/traj_<LABEL>_<time>.jsonl: a meta line, then one line per
sample {"t", "angles", "coords"}. Prints a status line about once a second.
Does NOT lock the servos at the end: keep holding the arm, then run
`scripts/arm_cli.py lock`. Ctrl+C ends the recording early (the file is kept).
"""
import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, robot  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--release-holding", action="store_true", help="release the servos first (HOLD THE ARM)")
    ap.add_argument("--note", default="")
    ap.add_argument("--port")
    args = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ROOT / "data" / "teach" / f"traj_{args.label}_{stamp}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    mc = robot.connect(args.port)
    n, last_print, samples = 0, -1.0, []
    try:
        with path.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "meta", "label": args.label, "time": stamp, "note": args.note,
                                "released": args.release_holding, "hz": args.hz}, ensure_ascii=False) + "\n")
            if args.release_holding:
                robot.release_all(mc)
                print("servos RELEASED - recording now, move the arm by hand", flush=True)
            t0 = time.time()
            while (t := time.time() - t0) < args.seconds:
                a, c = robot.read(mc.get_angles, tries=2), robot.read(mc.get_coords, tries=2)
                if a and c:
                    f.write(json.dumps({"t": round(t, 3), "angles": a, "coords": c}) + "\n")
                    n += 1
                    samples.append(c)
                    if t - last_print >= 1.0:
                        last_print = t
                        print(f"{t:5.1f}s  xyz {robot.fmt(c[:3])}  r={math.hypot(c[0], c[1]):5.1f}  "
                              f"rx/ry {c[3]:6.1f}/{c[4]:5.1f}  J {[round(x, 1) for x in a]}", flush=True)
                time.sleep(max(0.0, 1.0 / args.hz - (time.time() - t0 - t)))
    except KeyboardInterrupt:
        print("Ctrl+C - recording ended early")
    finally:
        mc._serial_port.close()
    rate = n / max(args.seconds, 1e-6)
    print(f"{n} samples (~{rate:.1f} Hz) -> {path.relative_to(ROOT)}")
    if samples:
        zs = [c[2] for c in samples]
        rs = [math.hypot(c[0], c[1]) for c in samples]
        print(f"z range {min(zs):.1f} .. {max(zs):.1f}   reach r range {min(rs):.1f} .. {max(rs):.1f}")
    if args.release_holding:
        print("servos are STILL RELEASED - keep holding, then run: scripts/arm_cli.py lock")


if __name__ == "__main__":
    main()
