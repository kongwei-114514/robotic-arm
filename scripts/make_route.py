"""Make a placing route (joint-angle waypoints) from teaching data -> data/teach/routes.json.

  python scripts/make_route.py bin_C --traj data/teach/traj_X.jsonl --t 23.2 26.2 27.2 28.2 29.2 30.2 33.3
  python scripts/make_route.py bin_A --record bin_A

--traj + --t: the samples of a hand-carried trajectory (scripts/record_traj.py)
nearest to these times; the last one is where the cube is released.
--record: a single taught pose from data/teach/records.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, robot, teach  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--traj")
    ap.add_argument("--t", type=float, nargs="+")
    ap.add_argument("--record")
    args = ap.parse_args()

    if args.traj and args.t:
        rows = [json.loads(s) for s in Path(args.traj).read_text(encoding="utf-8").splitlines() if s.strip()]
        samples = [r for r in rows if "t" in r]
        wps = []
        for t in args.t:
            s = min(samples, key=lambda r: abs(r["t"] - t))
            wps.append({"t": s["t"], "angles": s["angles"], "coords": s["coords"]})
        source = f"{Path(args.traj).as_posix()} t={args.t}"
    elif args.record:
        rec = teach.latest_record(args.record)
        wps = [{"angles": rec["angles"], "coords": rec["coords"]}]
        source = f"records.jsonl {args.record} ({rec['time']})"
    else:
        raise SystemExit("give --traj FILE --t T1 T2 ... or --record LABEL")

    routes = teach.load_routes()
    routes[args.name] = {"source": source, "waypoints": wps}
    teach.save_routes(routes)
    print(f"route {args.name}: {len(wps)} waypoint(s) -> {teach.ROUTES_FILE.relative_to(ROOT)}")
    for w in wps:
        print(f"  {robot.fmt(w['coords'][:3])}  angles {[round(a, 1) for a in w['angles']]}")


if __name__ == "__main__":
    main()
