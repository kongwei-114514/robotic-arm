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


def top_z(info, block=None):
    if block is not None and "top_model_z" in block:
        return block["top_model_z"]
    if "block_top_model_z_mm" in info:
        return info["block_top_model_z_mm"]
    return calibration.surface_z(CONTACT_Z, info["led_to_tip_mm"])


def apply_top_plane(model, info, block):
    """Adjust the optical intersection only. Stereo extrapolation is not a mechanical Z command."""
    plane = info.get("optical_top_plane")
    if not plane:
        return block
    xy = np.asarray(block["xy"])
    for _ in range(3):
        z = float(np.clip(np.dot(plane["coefficients"], [*xy, 1.]), *plane["bounds_mm"]))
        xy = model.to_plane([block["uv"]], z)[0]
    return {**block, "top_model_z": round(z, 3), "xy": xy.round(2).tolist()}


def cube_outline(model, x, y, deg, side, top_z):
    """Convex outline (px) of a cube with its top-face center at arm (x, y)."""
    import cv2

    t = np.radians(deg)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2 @ r.T + [x, y]
    corners = np.vstack([np.c_[square, np.full(4, z)] for z in (top_z, top_z - side)])
    return cv2.convexHull(model.project(corners).astype(np.float32)).reshape(-1, 2)


def changed_mask(frame, empty, zone_px=ZONE_PX):
    """Pixels of the board that differ from the empty board, ignoring soft shadows."""
    import cv2

    a, b = (cv2.GaussianBlur(f, (5, 5), 0).astype(np.float32) + 8 for f in (frame, empty))
    ratio = a / b
    x0, y0, x1, y1 = zone_px
    gain = np.median(ratio[y0:y1, x0:x1].reshape(-1, 3), axis=0)  # auto-exposure
    ratio = np.log(ratio / gain)
    tint = ratio.max(axis=2) - ratio.min(axis=2)  # a shadow darkens all channels alike, an object does not
    mask = ((tint > 0.22) | (np.abs(ratio).max(axis=2) > 0.75)).astype(np.uint8)
    zone = np.zeros_like(mask)
    zone[y0:y1, x0:x1] = 1
    mask = cv2.morphologyEx(mask & zone, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def _iou(outline, mask):
    import cv2

    img = np.zeros_like(mask)
    cv2.fillConvexPoly(img, np.rint(outline * 8).astype(np.int32), 1, shift=3)
    inter = int((img & mask).sum())
    return inter / max(1, int(img.sum()) + int(mask.sum()) - inter)


def fit_cube(model, mask, top_z):
    """Best (x, y, deg, side, iou) for the single region in `mask`."""
    import cv2

    m = cv2.moments(mask, binaryImage=True)
    x, y = model.to_plane([[m["m10"] / m["m00"], m["m01"] / m["m00"]]], top_z)[0]

    def score(p):
        return _iou(cube_outline(model, *p, top_z), mask)

    best = max(([x, y, a, SIDE] for a in range(0, 90, 6)), key=score)
    value = score(best)
    step = np.array([4.0, 4.0, 4.0, 2.0])
    while step[0] > 0.05:  # pattern search: the overlap has no useful gradient
        moved = False
        for i in range(4):
            for s in (step[i], -step[i]):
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


def _white_board_faces(frame, empty, model, info):
    """Match a square rim at the measured block-top plane, even when white labels blend into the board."""
    import cv2

    z = top_z(info)
    x0, y0, x1, y1 = info["zone_px"]
    corners = model.to_plane([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], z)
    lo, hi = np.floor(corners.min(0)) - 2, np.ceil(corners.max(0)) + 2
    scale = 2  # pixels/mm on the rectified plane
    y, x = np.mgrid[lo[1]:hi[1]:1/scale, lo[0]:hi[0]:1/scale]
    uv = model.project(np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]).reshape(*x.shape, 2).astype(np.float32)
    flat = cv2.remap(frame, uv, None, cv2.INTER_LINEAR)
    old = cv2.remap(empty, uv, None, cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(flat, (3, 3), 0)
    edge = np.maximum.reduce([cv2.Canny(ch, 16, 44) for ch in cv2.split(a)])
    old_edge = np.maximum.reduce([cv2.Canny(ch, 16, 44) for ch in cv2.split(cv2.GaussianBlur(old, (3, 3), 0))])
    edge[cv2.dilate(old_edge, np.ones((5, 5), np.uint8)) > 0] = 0
    if not edge.any():
        return []
    near = np.exp(-(cv2.distanceTransform(255 - edge, cv2.DIST_L2, 5) / 2.7)**2)
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    delta = (a.astype(np.float32) + 8) / (old.astype(np.float32) + 8)
    fg = (hsv[:, :, 1] > 63) | (hsv[:, :, 2] < 140)
    changed = fg & ((delta.min(2) < .76) | (delta.max(2) > 1.32))
    inside = cv2.boxFilter(changed.astype(np.float32), -1, (44, 44))
    # Shadows between adjacent blocks can form four edges. Prefer a printed
    # or coloured centre when two overlapping squares compete.
    ink = cv2.boxFilter(((hsv[:, :, 1] > 105) | (hsv[:, :, 2] < 112)).astype(np.float32), -1, (35, 35))

    def rect(pos, angle):
        return (tuple(pos), (36., 36.), angle)

    results = []
    for deg in range(0, 90, 3):
        kernel = np.zeros((117, 117), np.uint8)
        box = cv2.boxPoints(((58., 58.), (39 * scale, 39 * scale), deg))
        cv2.polylines(kernel, [np.rint(box * 16).astype(np.int32)], True, 1, 1, shift=4)
        scores = cv2.filter2D(near, -1, kernel.astype(np.float32) / kernel.sum(), borderType=cv2.BORDER_CONSTANT)
        # The rims of neighbouring blocks can outline a patch of shadow.
        # A weak rim needs evidence of print/colour in its own central 17.5 mm.
        # A clear square can still be a plain face with no central markings.
        supported = (scores > .78) | ((scores > .68) & (ink > .06))
        peaks = (scores == cv2.dilate(scores, np.ones((13, 13), np.uint8))) & supported & (inside > .15)
        rows, cols = np.nonzero(peaks)
        for r, c in zip(rows, cols):
            results.append((float(scores[r, c] + .23 * ink[r, c]), float(scores[r, c]), float(x[r, c]), float(y[r, c]), deg))
    out = []
    for _, score, x, y, deg in sorted(results, reverse=True):
        # Two full top faces cannot occupy the same area. Shrink slightly for worn edges.
        if any(cv2.rotatedRectangleIntersection(rect([x, y], deg), rect(b["xy"], b["deg"]))[0] for b in out):
            continue
        center = model.project([[x, y, z]])[0]
        out.append(dict(xy=[x, y], uv=center.round(1).tolist(), deg=deg, side=39., edge_fit=round(score, 3)))
    return out


def stable_faces(current, previous):
    """Use the observed face nearest the median of three stationary views.

    Keep the most recent inventory and order. Never average disjoint cubes
    or mix the pixel centre, angle and tilt correction of different fits.
    """
    out = []
    for face in current:
        xy = np.asarray(face["xy"])
        samples = [face]
        for view in previous:
            near = [b for b in view if np.linalg.norm(xy - b["xy"]) < SIDE / 5]
            if len(near) == 1:
                samples.append(near[0])
        if len(samples) == 3:
            median = np.median([b["xy"] for b in samples], axis=0)
            face = min(samples, key=lambda b: np.linalg.norm(median - b["xy"]))
        out.append(face)
    return out


def find_blocks(frame, empty, model, info):
    """Blocks on the board: list of {"xy", "uv", "deg", "side", "iou"} (top-face center), best fit first.

    A region that one cube does not explain is fitted with several touching cubes.
    """
    import cv2

    if info.get("white_board_faces"):
        return [apply_top_plane(model, info, b) for b in _white_board_faces(frame, empty, model, info)]
    height = top_z(info)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(changed_mask(frame, empty, info.get("zone_px", ZONE_PX)))
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8000:
            continue
        region = (labels == i).astype(np.uint8)
        x, y, deg, side, iou = fit_cube(model, region, height)
        found = [(x, y, deg, side, iou)] if iou >= 0.70 and abs(side - SIDE) < 5 else []
        if not found:
            face = cv2.contourArea(top_face(model, x, y, 0, 39.0, height))
            guesses = {k for k in (round(area / face), round(area / face / 1.15)) if 2 <= k <= 8}
            fits = [(*fit_group(model, region, height, k), k) for k in guesses]
            cubes, value, _ = max(fits, key=lambda f: f[1], default=([], 0, 0))
            if value >= 0.80:
                found = [(*c, 39.0, value) for c in cubes]
        for x, y, deg, side, iou in found:
            uv = model.project([[x, y, height]])[0]
            out.append({"xy": [round(float(x), 2), round(float(y), 2)], "uv": uv.round(1).tolist(),
                        "deg": round(float(deg % 90), 1), "side": round(float(side), 1), "iou": round(float(iou), 3)})
    return [apply_top_plane(model, info, b) for b in sorted(out, key=lambda b: -b["iou"])]
