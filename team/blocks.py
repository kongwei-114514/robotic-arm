"""Find sticker blocks on the Camera Zone with the calibrated overhead camera (no learning, no motion).

A block is a cube standing on the board. The picture shows its top face and,
away from the point below the camera, also its sides, so the center of the
colour blob is NOT the center of the top face. Here the whole cube is projected
through the camera model and its outline is matched to the changed region
between the picture and one of the empty board. That gives the top-face center
directly in arm millimetres.
"""
import numpy as np

from . import calibration

SIDE = 40.0  # nominal block edge, mm
CONTACT_Z = 120.0  # flange z when the uncompressed cup just touches a block top (doc/calibration_20261212.md)
ZONE_PX = (735, 395, 1385, 990)  # x0, y0, x1, y1: the wooden board in the picture, and a block hanging over its right edge


def cube_outline(model, x, y, deg, side, top_z):
    """Convex outline (px) of a cube with its top-face center at arm (x, y)."""
    import cv2

    t = np.radians(deg)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2 @ r.T + [x, y]
    corners = np.vstack([np.c_[square, np.full(4, z)] for z in (top_z, top_z - side)])
    return cv2.convexHull(model.project(corners).astype(np.float32)).reshape(-1, 2)


def changed_mask(frame, empty):
    """Pixels of the board that differ from the empty board, ignoring soft shadows."""
    import cv2

    a, b = (cv2.GaussianBlur(f, (5, 5), 0).astype(np.float32) + 8 for f in (frame, empty))
    ratio = a / b
    gain = np.median(ratio[ZONE_PX[1]:ZONE_PX[3], ZONE_PX[0]:ZONE_PX[2]].reshape(-1, 3), axis=0)  # auto-exposure
    ratio = np.log(ratio / gain)
    tint = ratio.max(axis=2) - ratio.min(axis=2)  # a shadow darkens all channels alike, an object does not
    mask = ((tint > 0.22) | (np.abs(ratio).max(axis=2) > 0.75)).astype(np.uint8)
    zone = np.zeros_like(mask)
    zone[ZONE_PX[1]:ZONE_PX[3], ZONE_PX[0]:ZONE_PX[2]] = 1
    mask = cv2.morphologyEx(mask & zone, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def _iou(outline, mask):
    import cv2

    img = np.zeros_like(mask)
    cv2.fillConvexPoly(img, np.rint(outline * 8).astype(np.int32), 1, shift=3)
    inter = int((img & mask).sum())
    return inter / max(1, int(img.sum()) + int(mask.sum()) - inter)


def fit_cube(model, mask, top_z, side=None):
    """Best (x, y, deg, side, iou) for the single region in `mask`. Free edge length unless `side` is given."""
    import cv2

    m = cv2.moments(mask, binaryImage=True)
    x, y = model.to_plane([[m["m10"] / m["m00"], m["m01"] / m["m00"]]], top_z)[0]

    def score(p):
        return _iou(cube_outline(model, *p, top_z), mask)

    best = max(([x, y, a, side or SIDE] for a in range(0, 90, 6)), key=score)
    value = score(best)
    step = np.array([4.0, 4.0, 4.0, 0.0 if side else 2.0])
    while step[0] > 0.05:  # pattern search: the overlap has no useful gradient
        moved = False
        for i in range(4):
            for s in (step[i], -step[i]):
                if not s:
                    continue
                p = list(best)
                p[i] += s
                v = score(p)
                if v > value:
                    best, value, moved = p, v, True
        if not moved:
            step = step / 2
    return (*best, value)


def fit_group(model, mask, top_z, n, side=39.0, scale=4):
    """`n` touching cubes whose outlines together cover the region in `mask`. Returns ([(x, y, deg)], score).

    The score is the overlap of the union with the region, minus the share of top
    faces that overlap each other (two cubes cannot be in the same place).
    """
    import cv2

    ys, xs = np.nonzero(mask)
    x0, y0 = xs.min() - 20, ys.min() - 20
    small = cv2.resize(mask[max(0, y0):ys.max() + 20, max(0, x0):xs.max() + 20], None, fx=1 / scale, fy=1 / scale,
                       interpolation=cv2.INTER_AREA)
    origin = np.array([max(0, x0), max(0, y0)])

    def draw(polys):
        img = np.zeros(small.shape, np.uint8)
        for q in polys:
            one = np.zeros_like(img)
            cv2.fillConvexPoly(one, np.rint((q - origin) / scale * 16).astype(np.int32), 1, shift=4)
            img += one
        return img

    def score(p):
        p = p.reshape(n, 3)
        union = draw([cube_outline(model, *c, side, top_z) for c in p]) > 0
        tops = draw([top_face(model, *c, side, top_z) for c in p])
        inter = (union & (small > 0)).sum()
        overlap = np.maximum(tops.astype(int) - 1, 0).sum() / max(1, (tops > 0).sum())
        return inter / max(1, union.sum() + (small > 0).sum() - inter) - overlap

    plane = model.to_plane(np.c_[xs, ys][:: max(1, len(xs) // 1500)].astype(float), top_z).astype(np.float32)
    best, value = None, -1.0
    angles = np.arange(0, 90, 15)
    for seed in range(3):
        cv2.setRNGSeed(seed)
        _, _, centers = cv2.kmeans(plane, n, None, (3, 30, 0.1), 3, cv2.KMEANS_PP_CENTERS)
        starts = [np.c_[centers, np.full(n, a)].ravel() for a in angles]
        for p in sorted(starts, key=score, reverse=True)[:2]:
            v, step = score(p), 6.0
            while step > 0.2:
                moved = False
                for i in range(3 * n):
                    for d in (step, -step):
                        q = p.copy()
                        q[i] += d
                        w = score(q)
                        if w > v:
                            p, v, moved = q, w, True
                if not moved:
                    step /= 2
            if v > value:
                best, value = p, v
    return [tuple(float(v) for v in c) for c in best.reshape(n, 3)], float(value)


def top_face(model, x, y, deg, side, top_z):
    """The four corners (px) of the top face, in order."""
    t = np.radians(deg)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2 @ r.T + [x, y]
    return model.project(np.c_[square, np.full(4, top_z)]).astype(np.float32)


def find_blocks(frame, empty, model, info, min_iou=0.85):
    """Blocks on the board: list of {"xy", "uv", "deg", "side", "iou"} (top-face center), best fit first.

    A region that one cube does not explain is fitted with several touching cubes.
    """
    import cv2

    top_z = calibration.surface_z(CONTACT_Z, info["led_to_tip_mm"])
    n, labels, stats, _ = cv2.connectedComponentsWithStats(changed_mask(frame, empty))
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8000:
            continue
        region = (labels == i).astype(np.uint8)
        x, y, deg, side, iou = fit_cube(model, region, top_z)
        found = [(x, y, deg, side, iou)] if iou >= min_iou and abs(side - SIDE) < 5 else []
        if not found:
            face = cv2.contourArea(top_face(model, x, y, 0, 39.0, top_z))
            guesses = {k for k in (round(area / face), round(area / face / 1.15)) if 2 <= k <= 8}
            fits = [(*fit_group(model, region, top_z, k), k) for k in guesses]
            cubes, value, _ = max(fits, key=lambda f: f[1], default=([], 0, 0))
            if value >= min_iou:
                found = [(*c, 39.0, value) for c in cubes]
        for x, y, deg, side, iou in found:
            uv = model.project([[x, y, top_z]])[0]
            out.append({"xy": [round(float(x), 2), round(float(y), 2)], "uv": uv.round(1).tolist(),
                        "deg": round(float(deg % 90), 1), "side": round(float(side), 1), "iou": round(float(iou), 3)})
    return sorted(out, key=lambda b: -b["iou"])


def draw_blocks(frame, blocks, model, info):
    import cv2

    out = frame.copy()
    top_z = calibration.surface_z(CONTACT_Z, info["led_to_tip_mm"])
    for b in blocks:
        cv2.polylines(out, [np.rint(cube_outline(model, *b["xy"], b["deg"], b["side"], top_z)).astype(int)], True, (0, 0, 255), 2)
        cv2.drawMarker(out, tuple(int(round(v)) for v in b["uv"]), (0, 255, 0), cv2.MARKER_CROSS, 40, 2)
    return out
