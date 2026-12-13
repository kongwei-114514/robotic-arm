"""Fixed overhead view, ~40 mm square sticker blocks. No hardware actions."""

import cv2
import numpy as np

from . import calibration, camera


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_registration(frame, info):
    require(frame is not None and frame.shape == (1080, 1920, 3), "wrong image size")
    seen = camera.markers(frame)
    for key in camera.KNOWN_MARKERS:
        ref = info["markers_at_calibration"][str(key)]
        require(
            key in seen and np.linalg.norm(np.subtract(seen[key], ref)) <= calibration.MARKER_LIMIT_PX,
            f"marker {key} hidden or displaced",
        )
    return seen


def rose_candidates(frame):
    """Select a single round pink print with detailed petals and a deeper red center."""
    # Search the entire board, including the perspective shift at cube-top height.
    left, top = 650, 360
    board = frame[top:1080, left:1370]
    b, g, _ = cv2.split(board.astype(np.int16))
    h, s, v = cv2.split(cv2.cvtColor(board, cv2.COLOR_BGR2HSV))
    pink = ((h < 7) | (h > 163)) & (s > 30) & (v > 118) & (g - b < 22)
    mask = cv2.morphologyEx(pink.astype("uint8"), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    results = []
    for x, y, w, height, area in stats[1:].tolist():
        if not (
            125 < w < 186
            and 125 < height < 186
            and 0.82 < w / height < 1.22
            and 0.55 < area / (w * height) < 0.95
        ):
            continue
        u, v0 = x + w // 2, y + height // 2
        rows, cols = slice(v0 - 70, v0 + 70), slice(u - 70, u + 70)
        patch = board[rows, cols]
        if patch.shape[:2] != (140, 140):
            continue
        yy, xx = np.ogrid[-70:70, -70:70]
        radius = xx**2 + yy**2
        inner, outer = radius < 36**2, (radius > 48**2) & (radius < 67**2)
        sat = s[rows, cols]
        contrast = float(sat[inner].mean() - sat[outer].mean())
        detail = float((cv2.Canny(cv2.GaussianBlur(patch, (5, 5), 1), 45, 105)[inner] > 0).mean())
        fraction = float(pink[rows, cols][radius < 65**2].mean())
        if contrast < 12 or detail < 0.06 or fraction < 0.74:
            continue
        u, v0 = u + left, v0 + top
        results.append(
            dict(
                uv=[u, v0],
                bbox=[u - 83, v0 - 83, u + 83, v0 + 83],
                contrast=round(contrast, 2),
                edges=round(detail, 3),
                pink=round(fraction, 3),
            )
        )
    return results


def locate(frame, model, info):
    seen = check_registration(frame, info)
    matches = rose_candidates(frame)
    require(len(matches) == 1, f"expected one rose, found {len(matches)}")
    det = matches[0]
    require(info.get("led_to_tip_mm") and info.get("led_to_flange_mm"), "missing tool geometry")
    z = calibration.surface_z(120.0, info["led_to_tip_mm"])
    point = model.to_plane(det["uv"], z)[0]
    return dict(**det, markers=seen, model_z=z, xy_mm=point.round(2).tolist())
