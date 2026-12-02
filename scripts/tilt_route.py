"""Make a more tilted copy of a placing route: add degrees to J4 (wrist pitch) per waypoint.

  python scripts/tilt_route.py bin_C bin_C2 --dj4 2:5 3:10 4:10 5:10 6:10

J4 + tilts the suction tip AWAY from the base (checked on the arm and with
forward kinematics), which also lifts the flange ~1.5 mm per degree. The
changed waypoints get their coordinates from forward kinematics (team/kinematics.py).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, kinematics, robot  # noqa: E402

ROUTES = ROOT / "data" / "teach" / "routes.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dj4", nargs="+", required=True, metavar="INDEX:DEG")
    args = ap.parse_args()

    routes = json.loads(ROUTES.read_text(encoding="utf-8"))
    deltas = {int(k): float(v) for k, v in (s.split(":") for s in args.dj4)}
    wps = json.loads(json.dumps(routes[args.src]["waypoints"]))  # deep copy
    for i, d in deltas.items():
        w = wps[i]
        before = list(w["angles"])
        w["angles"][3] = round(w["angles"][3] + d, 2)
        for key in ("cmd_in", "cmd_out"):  # keep the learned sag compensation, moved to the new angles
            if key in w:
                w[key] = [round(n + (c - o), 2) for n, c, o in zip(w["angles"], w[key], before)]
        w["coords"] = [round(float(v), 1) for v in kinematics.fk(w["angles"])] + w["coords"][3:]
        w["note"] = f"J4 {d:+g} deg vs {args.src}; coords from forward kinematics"
    routes[args.dst] = {"source": f"{args.src} with J4 deltas {deltas}", "waypoints": wps}
    ROUTES.write_text(json.dumps(routes, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"route {args.dst}: {len(wps)} waypoint(s) -> {ROUTES.relative_to(ROOT)}")
    for i, w in enumerate(wps):
        print(f"  W{i}: {robot.fmt(w['coords'][:3])}  J4 {w['angles'][3]:6.1f}{'  (changed)' if i in deltas else ''}")


if __name__ == "__main__":
    main()
