"""Estimate the effective optical block-top plane from paired bench captures without moving the arm."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from team import ROOT, blocks, calibration, camera, config  # noqa: E402


def measure(first, second, left, right, block, info):
    z0 = blocks.top_z(info)
    sift = cv2.SIFT_create()
    pairs = []
    for model, image in ((first, left), (second, right)):
        polygon = blocks.top_face(model, *block["xy"], block["deg"], 35., z0)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 255)
        kp, des = sift.detectAndCompute(image, mask)
        if des is None or len(kp) < 5:
            return None
        pairs.append((kp, des))
    (a, da), (b, db) = pairs
    matches = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < .73 * q.distance]
    if len(matches) < 6:
        return None
    uv = np.array([a[p.queryIdx].pt for p in matches])
    uv2 = np.array([b[p.trainIdx].pt for p in matches])
    _, valid = cv2.findHomography(uv, uv2, cv2.RANSAC, 3.5)
    if valid is None:
        return None

    def rect(m, v):
        return cv2.undistortPoints(v.reshape(-1, 1, 2), m.K, m.dist, P=m.K).reshape(-1, 2).T

    h = cv2.triangulatePoints(first.P, second.P, rect(first, uv), rect(second, uv2)).T
    xyz = h[:, :3] / h[:, 3:]
    residual = np.maximum(np.linalg.norm(first.project(xyz) - uv, axis=1),
                          np.linalg.norm(second.project(xyz) - uv2, axis=1))
    zs = xyz[(valid.ravel() == 1) & (residual < 3.) & (np.abs(xyz[:, 2] - z0) < 15.), 2]
    if len(zs) < 6:
        return None
    low, mid, high = np.percentile(zs, [25, 50, 75])
    if high - low > 5.:
        return None
    return dict(xy=block["xy"], uv=block["uv"], matches=len(zs), z=float(mid), iqr=float(high-low))


def fit_plane(rows):
    xyz = np.array([[*r["xy"], r["z"]] for r in rows])
    design = np.c_[xyz[:, :2], np.ones(len(rows))]
    if len(rows) < 5 or np.linalg.matrix_rank(design) < 3:
        raise ValueError("need at least five top faces spread across the board")

    def solve(keep):
        return np.linalg.lstsq(design[keep], xyz[keep, 2], rcond=None)[0]

    err = [float(v @ solve(np.arange(len(rows)) != i) - xyz[i, 2]) for i, v in enumerate(design)]
    return dict(coefficients=solve(slice(None)).tolist(), loo_errors_mm=err,
                bounds_mm=[float(xyz[:, 2].min()), float(xyz[:, 2].max())])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", type=Path)
    ap.add_argument("pairs", type=Path, nargs="+", help="left.jpg right.jpg [left2.jpg right2.jpg ...]")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    if len(args.pairs) % 2:
        ap.error("incomplete pair")
    first, info = calibration.load(args.profile)
    stereo = json.loads((ROOT / info["secondary"]["calibration"]).read_text(encoding="utf8"))
    second = calibration.CameraModel.from_dict(stereo["cameras"]["secondary"]["model"])
    empty = camera.imread_unicode(config.reference_photo(args.profile, info))
    rows = []
    # Locate the top faces before fitting. Do not feed a previous optical correction back into the fit.
    info.pop("optical_top_plane", None)
    for left, right in zip(args.pairs[::2], args.pairs[1::2]):
        first_frame, second_frame = map(camera.imread_unicode, (left, right))
        for block in blocks.find_blocks(first_frame, empty, first, info):
            row = measure(first, second, first_frame, second_frame, block, info)
            if row:
                rows.append(dict(pair=left.name, **row))
    plane = fit_plane(rows)
    for row in rows:
        xy = first.to_plane([row["uv"]], row["z"])[0]
        row["xy_delta_mm"] = np.round(xy - row["xy"], 3).tolist()
    report = dict(plane=plane, observations=rows, led_to_flange_mm=info["led_to_flange_mm"])
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(len(rows), "surfaces", plane)


if __name__ == "__main__":
    main()
