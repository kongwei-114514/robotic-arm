"""Camera model of the overhead camera, fitted from the Atom LED (doc/teaching_calibration.md section 2).

With the tool pointing straight down (robot.DOWN), the Atom's LED matrix sits on
the tool axis and faces the camera. The arm visits a grid at a few heights; at
every point get_coords() gives (x, y, z) and the camera sees the LED at (u, v).
A 3x4 projection matrix fitted to these pairs maps a pixel to (x, y) on ANY
horizontal plane, so the board and the cube tops need no separate calibration.

Heights: the model's z is the z that get_coords() reports for the pose whose
LED is seen. A surface that the suction tip touches when the arm reports
z_contact lies at model height  z_contact - D,  with D = distance from the LED
face to the suction tip along the tool axis (ruler). See surface_z().
"""
import datetime
import json
from pathlib import Path

import numpy as np

from . import ROOT, config

CAL_FILE = ROOT / "config" / "calibration.json"  # Archived profile for explicit offline replays.
KINDS = ("dlt", "pinhole_k1k2")


# ---------------------------------------------------------------- LED detection

def detect_led(on, off=None, thresh=50, min_px=30):
    """Pixel center of the Atom LED matrix (5x5 dots), or None.

    With an LED-off frame `off` (same pose), the green-channel increase isolates
    the LED, whatever else is green in the picture. Without it, bright saturated
    green is used (less robust: green cards fool it). Lit dots are grouped by
    single-linkage (gap < 3 dot diameters); the biggest group is the matrix and
    its center is the mean of the dot centers (each dot counts once, so a
    brighter dot does not pull the center).
    Returns {"uv": [u, v], "size": matrix width px, "dots": n, "px": lit pixels}.
    """
    import cv2

    on = on.astype(np.int16)
    if off is not None:
        d = on - off.astype(np.int16)
        mask = (d[:, :, 1] > thresh) & (d[:, :, 1] >= d[:, :, 2])  # green rose at least as much as red (saturated dots rise equally)
    else:
        b, g, r = on[:, :, 0], on[:, :, 1], on[:, :, 2]
        mask = (g > 150) & (g - np.maximum(b, r) > thresh)
    mask = mask.astype(np.uint8)
    if mask.sum() < min_px:
        return None
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4]
    keep = sorted(keep, key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:300]
    if not keep:
        return None
    c = cents[keep]
    area = stats[keep, cv2.CC_STAT_AREA].astype(float)
    link = 3.0 * np.median(np.sqrt(area))
    group = list(range(len(keep)))  # union-find

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    dist = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    for i, j in zip(*np.nonzero(np.triu(dist < link, 1))):
        group[root(i)] = root(j)
    roots = np.array([root(i) for i in range(len(keep))])
    best = max(set(roots), key=lambda r: area[roots == r].sum())
    sel = roots == best
    if off is not None:
        # Tiny fragments at a dot's edge can otherwise count as a full extra
        # emitter and pull the mean several pixels off center. Scale with the
        # observed dot area, since the LED changes size with the arm's height.
        sel &= area >= 0.2 * np.median(area[sel])
    if area[sel].sum() < min_px:
        return None
    pts = c[sel]
    size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) + np.sqrt(area[sel]).mean())
    return {"uv": [float(pts[:, 0].mean()), float(pts[:, 1].mean())], "size": int(round(size)),
            "dots": int(sel.sum()), "px": int(area[sel].sum())}


def draw_led(frame, det, color=(0, 0, 255)):
    """Copy of frame with the detected LED center marked."""
    import cv2

    out = frame.copy()
    if det:
        u, v = (int(round(x)) for x in det["uv"])
        r = max(10, det["size"] // 2)
        cv2.circle(out, (u, v), r, color, 3)
        cv2.drawMarker(out, (u, v), color, cv2.MARKER_CROSS, 40, 2)
        cv2.putText(out, f"LED ({u}, {v}) {det['dots']} dots, {det['size']}px", (u + r + 10, v), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return out


# ---------------------------------------------------------------- model

class CameraModel:
    """P = K [R | t] (with optional radial distortion `dist`, OpenCV order)."""

    def __init__(self, P, K=None, dist=None, R=None, t=None, kind="dlt"):
        self.P = np.asarray(P, float)
        self.K = None if K is None else np.asarray(K, float)
        self.dist = None if dist is None else np.asarray(dist, float).ravel()
        self.R = None if R is None else np.asarray(R, float)
        self.t = None if t is None else np.asarray(t, float).ravel()
        self.kind = kind

    @property
    def distorted(self):
        return self.dist is not None and bool(np.any(self.dist != 0))

    def project(self, xyz):
        """(N, 3) arm coordinates -> (N, 2) pixels."""
        X = np.atleast_2d(np.asarray(xyz, float))
        if self.distorted:
            import cv2

            uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), cv2.Rodrigues(self.R)[0], self.t, self.K, self.dist)
            return uv.reshape(-1, 2)
        h = np.c_[X, np.ones(len(X))] @ self.P.T
        return h[:, :2] / h[:, 2:]

    def to_plane(self, uv, z):
        """(N, 2) pixels -> (N, 2) arm (x, y) on the horizontal plane(s) at model height z."""
        x = np.atleast_2d(np.asarray(uv, float))
        if self.distorted:
            import cv2

            x = cv2.undistortPoints(x.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        zs = np.broadcast_to(np.asarray(z, float), (len(x),))
        out = []
        for (u, v), zi in zip(x, zs):
            H = np.c_[self.P[:, 0], self.P[:, 1], self.P[:, 2] * zi + self.P[:, 3]]
            w = np.linalg.solve(H, [u, v, 1.0])
            out.append(w[:2] / w[2])
        return np.array(out)

    def camera_center(self):
        """Camera position in arm coordinates (mm)."""
        _, _, Vt = np.linalg.svd(self.P)
        c = Vt[-1]
        return c[:3] / c[3]

    def to_dict(self):
        lst = lambda a: None if a is None else np.asarray(a).tolist()  # noqa: E731
        return {"kind": self.kind, "P": lst(self.P), "K": lst(self.K), "dist": lst(self.dist), "R": lst(self.R), "t": lst(self.t)}

    @classmethod
    def from_dict(cls, d):
        return cls(d["P"], d.get("K"), d.get("dist"), d.get("R"), d.get("t"), d.get("kind", "dlt"))


def _norm_matrix(p):
    c = p.mean(axis=0)
    s = np.sqrt(p.shape[1]) / np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    T = np.eye(p.shape[1] + 1)
    T[:-1, :-1] *= s
    T[:-1, -1] = -s * c
    return T


def fit_dlt(xyz, uv):
    """3x4 projection matrix from >= 6 non-coplanar points (normalized DLT)."""
    X, x = np.asarray(xyz, float), np.asarray(uv, float)
    if len(X) < 6:
        raise ValueError("need at least 6 points")
    T3, T2 = _norm_matrix(X), _norm_matrix(x)
    Xh = np.c_[X, np.ones(len(X))] @ T3.T
    xh = np.c_[x, np.ones(len(x))] @ T2.T
    rows = []
    for Xi, (u, v, w) in zip(Xh, xh):
        rows.append(np.r_[np.zeros(4), -w * Xi, v * Xi])
        rows.append(np.r_[w * Xi, np.zeros(4), -u * Xi])
    P = np.linalg.inv(T2) @ np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4) @ T3
    P /= np.linalg.norm(P[2, :3])
    if (P @ np.r_[X.mean(axis=0), 1.0])[2] < 0:  # points in front of the camera
        P = -P
    return P


def decompose(P):
    """K (upper triangular, K[2,2]=1), R, t with P ~ K [R | t]."""
    import cv2

    K, R, C = cv2.decomposeProjectionMatrix(np.asarray(P, float))[:3]
    K = K / K[2, 2]
    C = (C[:3] / C[3]).ravel()
    return K, R, -R @ C


def fit(kind, xyz, uv, image_size=(1920, 1080)):
    """Fit a CameraModel of `kind`: 'dlt' (linear, no distortion) or 'pinhole_k1k2'
    (square pixels, radial k1 k2, refined by cv2.calibrateCamera from the DLT start)."""
    P = fit_dlt(xyz, uv)
    K, R, t = decompose(P)
    if kind == "dlt":
        return CameraModel(P, K, None, R, t, "dlt")
    if kind != "pinhole_k1k2":
        raise ValueError(kind)
    import cv2

    f = (K[0, 0] + K[1, 1]) / 2
    K0 = np.array([[f, 0, K[0, 2]], [0, f, K[1, 2]], [0, 0, 1]], float)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    obj = [np.asarray(xyz, np.float32).reshape(-1, 1, 3)]
    img = [np.asarray(uv, np.float32).reshape(-1, 1, 2)]
    _, K2, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, tuple(int(s) for s in image_size), K0, np.zeros(5), flags=flags)
    R2 = cv2.Rodrigues(rvecs[0])[0]
    t2 = tvecs[0].ravel()
    return CameraModel(K2 @ np.c_[R2, t2], K2, dist.ravel(), R2, t2, "pinhole_k1k2")


def plane_errors(model, xyz, uv):
    """Per point: distance (mm) between the arm's (x, y) and the pixel back-projected onto its own height."""
    X = np.asarray(xyz, float)
    return np.linalg.norm(model.to_plane(uv, X[:, 2]) - X[:, :2], axis=1)


def reprojection_errors(model, xyz, uv):
    """Per point: pixel distance between the observed and the projected LED."""
    return np.linalg.norm(model.project(xyz) - np.asarray(uv, float), axis=1)


def loo_errors(kind, xyz, uv, image_size=(1920, 1080)):
    """Leave-one-out plane error (mm): fit without point i, test on point i."""
    X, x = np.asarray(xyz, float), np.asarray(uv, float)
    out = []
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        m = fit(kind, X[keep], x[keep], image_size)
        out.append(float(plane_errors(m, X[i:i + 1], x[i:i + 1])[0]))
    return np.array(out)


def surface_z(z_contact, led_to_tip):
    """Model height of a surface that the tip touches when get_coords() reports z_contact."""
    return z_contact - led_to_tip


# ---------------------------------------------------------------- file

def save(model, extra=None, *, path):
    path = Path(path)
    data = {"saved": datetime.datetime.now().isoformat(timespec="seconds"), "model": model.to_dict()}
    data.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load(path=None):
    """Load the explicitly selected profile, including for tools outside main.py."""
    path = config.active_calibration() if path is None else Path(path)
    if not path.is_file():
        raise SystemExit(f"找不到标定文件 {path}，请检查路径或为当前工作台重新标定。")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        model = CameraModel.from_dict(data["model"])
        if model.P.shape != (3, 4) or not np.isfinite(model.P).all() or np.linalg.matrix_rank(model.P) < 3:
            raise ValueError("expected a finite 3x4 projection matrix")
        tip, flange = data.get("led_to_tip_mm"), data.get("led_to_flange_mm")
        if flange is not None and (not np.isfinite(flange) or flange < 0):
            raise ValueError("invalid LED-to-flange distance")
        if tip is not None and (not np.isfinite(tip) or tip <= (flange or 0)):
            raise ValueError("invalid LED-to-tip distance")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise SystemExit(f"无法读取标定文件 {path}，请检查标定结果。") from exc
    return model, data


def missing_motion_settings(info):
    """An optical fit alone is enough to preview a scene, not to drive a different arm."""
    fields = ["zone_px", "block_top_model_z_mm", "tool_center_in_flange_mm", "hub_angles"]
    missing = [k for k in fields if info.get(k) is None]
    heights = info.get("pick_heights_mm") or {}
    keys = ["hover", "push_to", "place_to", "lowest"]
    if heights.get("approach"):
        keys.extend(["contact_max", "settle_seconds"])
    missing.extend(f"pick_heights_mm.{k}" for k in keys if heights.get(k) is None)
    if info.get("bins_calibrated", True):
        layout = info.get("bin_layout") or {}
        for k in ("slots", "board_z_mm", "rim_z_mm", "camera_centers", "drop_turn_deg"):
            if layout.get(k) is None:
                missing.append(f"bin_layout.{k}")
    return missing
