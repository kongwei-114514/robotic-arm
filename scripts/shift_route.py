"""Move waypoints of a placing route toward / away from the base, keeping height and tool tilt.

  python scripts/shift_route.py bin_C4 bin_C5 --dr 3:-5 4:-8 5:-10 6:-10      # mm, negative = toward the base

J2, J3, J4 are parallel pitch joints, so the tool's tilt depends only on
J2 + J3 + J4. For each waypoint, J2 and J3 are solved (Newton, forward
kinematics) so the flange moves `dr` mm along the horizontal radial direction
at the same z, and J4 takes -(dJ2 + dJ3) so the tilt stays exactly the same.
J1, J5, J6 are unchanged. Coordinates come from forward kinematics.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, kinematics, robot  # noqa: E402

ROUTES = ROOT / "data" / "teach" / "routes.json"


def apply(q, d2, d3):
    q = np.array(q, float)
    q[1] += d2
    q[2] += d3
    q[3] -= d2 + d3
    return q


def shift(q0, dr):
    p0 = kinematics.fk(q0)
    radial = p0[:2] / np.hypot(*p0[:2])
    target = np.r_[p0[:2] + dr * radial, p0[2]]

    def err(d):  # (radial error, z error); tangential is fixed by J1
        p = kinematics.fk(apply(q0, *d))
        e = p - target
        return np.array([e[:2] @ radial, e[2]])

    d = np.zeros(2)
    for _ in range(20):
        e = err(d)
        if np.abs(e).max() < 0.05:
            break
        J = np.column_stack([(err(d + h) - e) / 1e-3 for h in np.eye(2) * 1e-3])
        d -= np.linalg.solve(J, e)
    return apply(q0, *d), err(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dr", nargs="+", required=True, metavar="INDEX:MM")
    args = ap.parse_args()

    routes = json.loads(ROUTES.read_text(encoding="utf-8"))
    deltas = {int(k): float(v) for k, v in (s.split(":") for s in args.dr)}
    wps = json.loads(json.dumps(routes[args.src]["waypoints"]))
    for i, dr in deltas.items():
        w = wps[i]
        q, e = shift(w["angles"], dr)
        old = kinematics.fk(w["angles"])
        new = kinematics.fk(q)
        before = list(w["angles"])
        w["angles"] = [round(float(v), 2) for v in q]
        for key in ("cmd_in", "cmd_out"):  # keep the learned sag compensation, moved to the new angles
            if key in w:
                w[key] = [round(n + (c - o), 2) for n, c, o in zip(w["angles"], w[key], before)]
        w["coords"] = [round(float(v), 1) for v in new] + w["coords"][3:]
        w["note"] = (w.get("note", "") + f"; shifted {dr:+g} mm radially vs {args.src}").lstrip("; ")
        print(f"  W{i}: r {np.hypot(*old[:2]):6.1f} -> {np.hypot(*new[:2]):6.1f}  z {old[2]:6.1f} -> {new[2]:6.1f}  "
              f"J2 {np.subtract(q, routes[args.src]['waypoints'][i]['angles'])[1]:+5.2f} "
              f"J3 {np.subtract(q, routes[args.src]['waypoints'][i]['angles'])[2]:+5.2f} "
              f"J4 {np.subtract(q, routes[args.src]['waypoints'][i]['angles'])[3]:+5.2f}  (solver residual {np.abs(e).max():.2f} mm)")
    routes[args.dst] = {"source": f"{args.src} shifted radially {deltas} mm", "waypoints": wps}
    ROUTES.write_text(json.dumps(routes, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"route {args.dst}: {len(wps)} waypoint(s) -> {ROUTES.relative_to(ROOT)}")
    for i, w in enumerate(wps):
        print(f"  W{i}: {robot.fmt(w['coords'][:3])}{'  (shifted)' if i in deltas else ''}")


if __name__ == "__main__":
    main()
