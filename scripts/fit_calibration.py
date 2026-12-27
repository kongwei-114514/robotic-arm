"""Fit the overhead camera model from LED calibration data (doc/teaching_calibration.md section 2).

  python scripts/fit_calibration.py FILE [FILE ...] --led-to-tip D --led-to-flange L
  python scripts/fit_calibration.py --out PROFILE --only-led-to-tip D

Fits 'dlt' (linear) and 'pinhole_k1k2' (with radial distortion), drops LED
misdetections, prints reprojection (px) and plane (mm) errors including
leave-one-out, saves the model with the smaller leave-one-out error to
config/benches/<first input stem>.json or --out, and draws runs/<date>/calib_overlay.jpg
(green = observed LED, red = model).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT, calibration, camera, kinematics  # noqa: E402


def repo_path(f):
    """Path relative to the repo when inside it (portable between laptops), else absolute."""
    p = Path(f).resolve()
    return str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).replace("\\", "/")


def load_points(files, led_to_flange=0.0):
    meta, xyz, uv, ids = None, [], [], []
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["type"] == "meta":
                meta = r
            elif r.get("led") and r.get("coords"):
                xyz.append(kinematics.led_position(r["coords"], r.get("angles"), led_to_flange))
                uv.append(r["led"]["uv"])
                ids.append(f"{Path(f).stem}#{r['i']}")
    return meta, np.array(xyz, float), np.array(uv, float), ids


def stats(e):
    return {"mean": round(float(np.mean(e)), 2), "max": round(float(np.max(e)), 2)}


def overlay(meta, model, xyz, uv, path):
    import cv2

    if not meta or not meta.get("reference"):
        return None
    reference = ROOT / meta["reference"]
    if not reference.is_file():
        print("Reference frame is local to the capture PC. Skipping overlay.")
        return None
    img = camera.imread_unicode(reference)
    if img is None:
        return None
    pred = model.project(xyz)
    for (u, v), (pu, pv) in zip(uv, pred):
        cv2.line(img, (int(u), int(v)), (int(pu), int(pv)), (0, 255, 255), 2)
        cv2.circle(img, (int(u), int(v)), 7, (0, 255, 0), 2)
        cv2.drawMarker(img, (int(pu), int(pv)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(img, f"{model.kind}: green = observed LED, red = model", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return camera.write_jpg(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--led-to-flange", type=float, help="correct each sample for actual LED tilt (mm)")
    ap.add_argument("--skip-overlay", action="store_true", help="fit without the local reference image")
    ap.add_argument("--led-to-tip", type=float, default=None, help="D: LED face to suction tip along the tool axis (mm)")
    ap.add_argument("--only-led-to-tip", type=float, default=None, help="only update D in the existing calibration")
    ap.add_argument("--kind", choices=["auto", *calibration.KINDS], default="auto")
    ap.add_argument("--out", type=Path, help="output profile, required for --only-led-to-tip")
    args = ap.parse_args()

    def check_tip(tip, flange):
        if tip is not None and (not np.isfinite(tip) or tip <= (flange or 0)):
            ap.error("LED 到吸嘴尖的距离 D 应大于 LED 到法兰的距离 L。")

    if args.only_led_to_tip is not None:
        if not args.out or args.files or args.led_to_tip is not None or args.led_to_flange is not None:
            ap.error("--only-led-to-tip requires --out PROFILE and no sample files")
        out = args.out
        _, data = calibration.load(out)
        check_tip(args.only_led_to_tip, data.get("led_to_flange_mm"))
        data["led_to_tip_mm"] = args.only_led_to_tip
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"led_to_tip_mm = {args.only_led_to_tip} -> {out}")
        return

    if not args.files:
        ap.error("请指定本次采集的 LED 采样文件，例如 data/calib/led_<时间>.jsonl。")
    files = args.files
    out = args.out or ROOT / "config" / "benches" / (Path(files[0]).stem + ".json")
    if out.exists():
        ap.error(f"标定文件已存在，请用 --out 指定新文件以保留原有参数：{out}")
    distance = args.led_to_flange
    if distance is None or not np.isfinite(distance) or distance < 0:
        ap.error("请用 --led-to-flange L 指定 LED 到法兰的距离（毫米）。")
    check_tip(args.led_to_tip, distance)
    for file in files:
        if not Path(file).is_file():
            ap.error(f"找不到 LED 采样文件：{file}")
    meta, xyz, uv, ids = load_points(files, distance)
    size = tuple(meta["image_size"]) if meta else (1920, 1080)
    print(f"{len(xyz)} points with an LED from {[str(f) for f in files]}")
    if len(xyz) < 12:
        raise SystemExit("fewer than 12 points: not enough for a reliable fit")
    if np.ptp(xyz[:, 2]) < 20:
        raise SystemExit("all points within 20 mm in z: need at least two heights for a 3D camera model")

    # Drop LED misdetections one at a time: the worst point, if far above the rest, then refit
    # (a bad point drags the fit, so its neighbours look bad too until it is gone).
    dropped = []
    while len(xyz) > 12:
        e = calibration.reprojection_errors(calibration.fit("dlt", xyz, uv, size), xyz, uv)
        worst = int(np.argmax(e))
        if e[worst] <= max(5.0, 4 * np.median(e)):
            break
        print(f"dropping outlier {ids[worst]}: reprojection {e[worst]:.1f} px (median {np.median(e):.1f})")
        dropped.append(ids.pop(worst))
        xyz, uv = np.delete(xyz, worst, 0), np.delete(uv, worst, 0)

    results = {}
    for kind in calibration.KINDS:
        try:
            m = calibration.fit(kind, xyz, uv, size)
            results[kind] = (m, {
                "reprojection_px": stats(calibration.reprojection_errors(m, xyz, uv)),
                "plane_mm": stats(calibration.plane_errors(m, xyz, uv)),
                "loo_plane_mm": stats(calibration.loo_errors(kind, xyz, uv, size)),
            })
        except Exception as exc:  # the distortion fit can fail on poor data
            print(f"{kind}: fit failed ({exc!r})")
    print(f"\n{'model':14s} {'reproj px mean/max':>20s} {'plane mm mean/max':>20s} {'LOO mm mean/max':>18s}")
    for kind, (m, s) in results.items():
        r, p, lo = s["reprojection_px"], s["plane_mm"], s["loo_plane_mm"]
        print(f"{kind:14s} {r['mean']:9.2f} / {r['max']:6.2f} {p['mean']:10.2f} / {p['max']:6.2f} {lo['mean']:9.2f} / {lo['max']:6.2f}")

    kind = min(results, key=lambda k: results[k][1]["loo_plane_mm"]["mean"]) if args.kind == "auto" else args.kind
    model, errs = results[kind]
    c = model.camera_center()
    print(f"\nchosen: {kind}; camera center in arm coordinates ~ ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) mm (model z)")
    verdict = "OK" if errs["loo_plane_mm"]["mean"] < 2.0 else "NOT GOOD ENOUGH (target: leave-one-out mean < 2 mm)"
    print(f"leave-one-out plane error {errs['loo_plane_mm']['mean']:.2f} mm mean, {errs['loo_plane_mm']['max']:.2f} mm max -> {verdict}")

    extra = {
        "source": [repo_path(f) for f in files],
        "n_points": int(len(xyz)), "dropped": dropped, "errors": errs,
        "image_size": list(size),
        "camera_index_at_calibration": meta.get("camera") if meta else None,
        "markers_at_calibration": meta.get("markers") if meta else None,
        "rxyz": meta.get("rxyz") if meta else None,
        "led_to_tip_mm": args.led_to_tip,
        "led_to_flange_mm": distance,
    }
    print(f"saved -> {calibration.save(model, extra, path=out)}")
    if args.led_to_tip is None:
        print(f'LED-to-tip distance missing. After measuring D, run python scripts/fit_calibration.py --out "{out}" --only-led-to-tip D')
    if args.skip_overlay:
        return
    img = overlay(meta, model, xyz, uv, camera.run_dir() / "calib_overlay.jpg")
    if img:
        print(f"overlay -> {img}")


if __name__ == "__main__":
    main()
