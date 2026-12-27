"""Bins on the bench: where they stand (from one overhead photo) and a checked path to drop a block in.

The bins get moved, so a route taught once is not reusable: on 2026-12-13 the
routes of 2026-12-02 ended on the wooden board. `find` locates every bin in the
current picture: red, green and blue by colour, then all of them (gray too) by
lining up the projected rim with the edges in the picture.
"""
import numpy as np

from . import kinematics

LED_TO_FLANGE = 71.41  # height above the arm base - this = model z (doc/calibration_20261212.md)
BOARD_H = 5.0  # board surface above the arm base (block top 43.8 - edge 39)
RIM_H = 127.0  # rim above the arm base
HALF_OPEN = 33.5  # half the inner width of the opening
HALF_OUTER = 43.0  # half the outer width, lip included (fitted to photos of 2026-12-13)
HALF_FOOT = 26.0
BLOCK = 39.0
CAMERA = np.array([199.0, -120.0, 390.0])  # overhead lens
JOINT_MAX = np.array([165, 135, 145, 130, 150, 175])


# Printed squares of the bench, middle in arm mm. The arm base is at the bottom of the picture.
SLOTS = {"loading": (306.0, -13.0), "A": (206.0, 51.0), "C": (123.0, -270.0), "D": (24.0, -198.0)}
HUES = {"red": ((0, 8), (169, 180), 110, 70), "green": ((56, 97), None, 55, 30), "blue": ((99, 127), None, 120, 50)}


def _square(x, y, deg, half, height):
    t = np.radians(deg)
    u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    return np.array([[*(np.array([x, y]) + half * (a * u + b * v)), height - LED_TO_FLANGE]
                     for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def _silhouette(model, pose, shape, scale, board_z=BOARD_H, rim_z=RIM_H):
    import cv2

    pts = model.project(np.vstack([_square(*pose, HALF_FOOT, board_z), _square(*pose, HALF_OUTER, rim_z)]))
    img = np.zeros((shape[0] // scale, shape[1] // scale), np.uint8)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    cv2.fillConvexPoly(img, np.rint(hull / scale * 16).astype(np.int32), 1, shift=4)
    return img > 0


def _climb(score, pose, steps, stop):
    """Pattern search from `pose`; `steps` are the first step sizes for x, y, deg."""
    best, value, steps = list(pose), score(pose), np.array(steps, float)
    while steps[0] > stop:
        moved = False
        for k in range(3):
            for d in (steps[k], -steps[k]):
                q = list(best)
                q[k] += d
                w = score(q)
                if w > value:
                    best, value, moved = q, w, True
        if not moved:
            steps /= 2
    return best, value


def _color_hull(frame, color, zone=(700, 395, 1305, 995)):
    """Filled convex outline of the biggest region of this colour off the wooden board, or None."""
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV))
    first, second, low_s, low_v = HUES[color]
    hue = (h >= first[0]) & (h <= first[1])
    if second:
        hue |= (h >= second[0]) & (h <= second[1])
    mask = (hue & (s > low_s) & (v > low_v)).astype(np.uint8)
    x0, y0, x1, y1 = zone
    mask[y0:y1, x0:x1] = 0  # stickers on the board have colours too
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 40000:
        return None
    ys, xs = np.nonzero(labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    out = np.zeros_like(mask)
    cv2.fillConvexPoly(out, cv2.convexHull(np.c_[xs, ys].astype(np.int32)), 1)
    return out


def _edge_score(frame, model, visible=0.2, rim_z=RIM_H):
    """score(pose): how much of the projected rim (inner and outer line) lies on picture edges, 0..1."""
    import cv2

    lines = np.max([cv2.Canny(c, 25, 60) for c in cv2.split(cv2.GaussianBlur(frame, (5, 5), 0))], axis=0)
    far = cv2.distanceTransform(255 - lines, cv2.DIST_L2, 5)
    near = np.exp(-((far / 5.0) ** 2))
    h, w = lines.shape

    def score(pose):
        total, count = 0.0, 0
        for half, weight in ((HALF_OPEN, 2.0), (HALF_OUTER, 1.0)):
            c = _square(*pose, half, rim_z)
            side = np.linspace(0.12, 0.88, 24)[:, None]  # the corners are round
            line = np.vstack([c[i] + side * (c[(i + 1) % 4] - c[i]) for i in range(4)])
            px = np.rint(model.project(line)).astype(int)
            px = px[(px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)]
            total += weight * near[px[:, 1], px[:, 0]].sum()
            count += weight * len(px)
        return total / count if count > visible * 288 else 0.0

    return score


def find(frame, model, scale=4, info=None):
    """Bins in the picture: {color: {"center", "deg", "slot", "fit"}} (arm mm; `fit` is the rim/edge agreement)."""
    import cv2

    info = info or {}
    layout = info.get("bin_layout", {})
    slots = layout.get("slots", SLOTS)
    board_z, rim_z = layout.get("board_z_mm", BOARD_H), layout.get("rim_z_mm", RIM_H)
    edges, out = _edge_score(frame, model, rim_z=rim_z), {}
    for color in HUES:
        mask = _color_hull(frame, color, info.get("zone_px", (700, 395, 1305, 995)))
        if mask is None:
            continue
        small = cv2.resize(mask, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA) > 0

        def overlap(pose):
            img = _silhouette(model, pose, mask.shape, scale, board_z, rim_z)
            return (img & small).sum() / max(1, (img | small).sum())

        starts = sorted(((x, y, a) for x, y in slots.values() for a in range(0, 90, 15)), key=overlap)[-6:]
        pose, value = max((_climb(overlap, p, (12, 12, 12), 0.2) for p in starts), key=lambda r: r[1])
        if value < 0.85:
            continue
        near = [(pose[0] + dx, pose[1] + dy, pose[2] + da) for dx in (-4, 0, 4) for dy in (-4, 0, 4) for da in (-5, 0, 5)]
        refined, fit = max((_climb(edges, p, (2, 2, 2), 0.2) for p in sorted(near, key=edges)[-5:]), key=lambda r: r[1])
        if fit > 0.35 and np.linalg.norm(np.subtract(refined, pose)[:2]) < 9:
            pose = refined
        out[color] = _entry(pose, fit, color, slots)
    taken = [b["slot"] for b in out.values()]
    gray = [(x + dx, y + dy, a) for s, (x, y) in slots.items() if s not in taken
            for dx in range(-30, 31, 6) for dy in range(-30, 31, 6) for a in range(0, 90, 10)]
    edges = _edge_score(frame, model, visible=0.6, rim_z=rim_z)
    tries = [_climb(edges, p, (3, 3, 5), 0.2) for p in sorted(gray, key=edges)[-12:]]
    pose, fit = max(tries, key=lambda r: r[1], default=(None, 0))
    if fit > 0.5:
        out["gray"] = _entry(pose, fit, "gray", slots)
    return out


def _entry(pose, fit, color, slots=SLOTS):
    xy = np.array(pose[:2])
    slot = min(slots, key=lambda s: np.linalg.norm(xy - slots[s]))
    return {"center": xy.round(1).tolist(), "deg": round(float(pose[2] % 90), 1), "slot": slot, "fit": round(float(fit), 2),
            "color": color}


def draw(frame, found, model, info=None):
    import cv2

    layout = (info or {}).get("bin_layout", {})
    out = frame.copy()
    for b in found.values():
        for half, height, color in ((HALF_OPEN, layout.get("rim_z_mm", RIM_H), (0, 255, 255)),
                                    (HALF_FOOT, layout.get("board_z_mm", BOARD_H), (255, 0, 255))):
            px = np.rint(model.project(_square(*b["center"], b["deg"], half, height))).astype(np.int32)
            cv2.polylines(out, [px], True, color, 3)
    return out


class Held:
    """A block on the suction cup, described in the flange frame (found at the moment of contact)."""

    def __init__(self, angles, block_xy, block_deg, tool):
        T = kinematics.flange_transform(angles)
        top = T[:3, 3] + tool * T[:3, 2]
        self.center = (T[:3, :3].T @ (np.array([*block_xy, top[2]]) - T[:3, 3]))[:2]
        self.phi = np.degrees(np.arctan2(T[1, 0], T[0, 0])) - block_deg  # the tool z axis points down
        self.tool = tool

    def corners(self, angles):
        """The 8 corners in arm coordinates."""
        T, t = kinematics.flange_transform(angles), np.radians(self.phi)
        square = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * BLOCK / 2
        xy = square @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + self.center
        pts = np.vstack([np.c_[xy, np.full(4, d), np.ones(4)] for d in (self.tool, self.tool + BLOCK)])
        return (pts @ T.T)[:, :3]

    def middle(self, angles):
        return self.corners(angles).mean(axis=0)

    def yaw(self, angles):
        p = self.corners(angles)
        return float(np.degrees(np.arctan2(*(p[2] - p[0])[1::-1])) - 45) % 90


def in_bin_frame(bin_, pts):
    t = np.radians(-bin_["deg"])
    return (np.asarray(pts)[:, :2] - bin_["center"]) @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T


def over_bin(bin_, held, low, tilt=6.0, shift=(0.0, 0.0)):
    """Joint angles with the block centered over the opening, turned square to it, lowest corner at height `low`."""
    target = np.array(bin_["center"]) + shift
    tip, z, yaw = target.copy(), low + BLOCK + 3, -45.0
    for _ in range(8):
        q = kinematics.ik_tip(*tip, z, tilt, yaw)
        if q is None:
            raise RuntimeError(f"bin at {bin_['center']} is out of reach")
        turn = (bin_["deg"] - held.yaw(q) + 45) % 90 - 45  # the shorter way round
        yaw -= turn
        tip += target - held.middle(q)[:2]
        z += low - held.corners(q)[:, 2].min()
    return q


def plan(bin_, held, low, start, end, tolerance, layout=None):
    """A clear way over the bin: (joint angles, tilt, shift, poses in between).

    Upright if possible; far bins need a tilt, and at the edge of the reach the
    block may stop short of the middle, within `tolerance`. If the direct move
    passes the camera or a rim, the arm first turns towards the bin while pulled in.
    """
    center, reason = np.array(bin_["center"]), "out of reach"
    for short in np.arange(0, tolerance - 3, 3.0):  # 3 mm are left for the arm's own error
        for tilt in (6.0, 12.0, 18.0, 24.0, 30.0, 34.0):
            back = -short * center / np.linalg.norm(center)
            for radius in (None, 150, 130):
                try:
                    q, via = over_bin(bin_, held, low, tilt, back), []
                    if radius:
                        turned = kinematics.ik_tip(*(center * radius / np.linalg.norm(center)), low + BLOCK + 5, 6.0)
                        turned[5] = q[5]
                        via = [turned]
                    check_path(bin_, [*start, *via, q], held, layout=layout)
                    check_path(bin_, [q, *via[::-1], end], layout=layout)
                    return q, tilt, back, via
                except RuntimeError as exc:
                    reason = str(exc)
    raise RuntimeError(f"no way to the {bin_.get('color', '')} bin at {bin_['center']}: {reason}")


def check_path(bin_, poses, held=None, tool=76.24, layout=None):
    """Raise unless every joint move between `poses` is clear of the rim, the camera and the joint limits.

    Outside the opening the lowest point must be 8 mm above the rim. Returns the smallest rim clearance (mm).
    """
    layout = layout or {}
    cameras = np.atleast_2d(layout.get("camera_centers", CAMERA))
    rim_z = layout.get("rim_z_mm", RIM_H)
    tip = np.asarray(layout.get("tool_center", [0., 0., tool]))
    margin = np.inf
    for a, b in zip(poses, poses[1:]):
        for s in np.linspace(0, 1, 61):
            q = (1 - s) * np.asarray(a, float) + s * np.asarray(b, float)
            T = kinematics.flange_transform(q)
            if np.any(np.abs(q) > JOINT_MAX):
                raise RuntimeError(f"joint limit at {q.round(1)}")
            led = T[:3, 3] - 71.41 * T[:3, 2]
            if np.min(np.linalg.norm(led - cameras, axis=1)) < 70:
                raise RuntimeError(f"too close to the camera at {led.round(0)}")
            pts = held.corners(q) if held else (T[:3, 3] + T[:3, :3] @ tip)[None] + np.array(
                [[12, 12, 0], [12, -12, 0], [-12, -12, 0], [-12, 12, 0]])
            p = np.abs(in_bin_frame(bin_, pts))
            inside = p.max() < HALF_OPEN - 3
            over = np.any(p.max(axis=1) < HALF_OUTER + 6) or np.all(p.min(axis=0) < HALF_OUTER)
            if over and not inside:
                margin = min(margin, pts[:, 2].min() - rim_z)
                if margin < 8:
                    raise RuntimeError(f"only {margin:.0f} mm above the rim at {q.round(1)}")
    return float(margin)
