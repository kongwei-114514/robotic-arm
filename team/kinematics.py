"""Forward kinematics of the myCobot 280 M5 (doc/teaching_calibration.md section 5).

With the M5 dimensions this matches get_coords() in x/y; z needs a constant
+8.1 mm (the firmware's base height differs from the drawing). Checked on 405
readings on 2026-12-02. The PDF's frame diagram (d4=64.62, d5=73.18, d6=48.6)
is the Pi version and is ~11 mm off.
"""
import numpy as np

# (theta offset, d, a, alpha) per joint, mm / rad
DH = [(0, 131.22, 0, np.pi / 2), (-np.pi / 2, 0, -110.4, 0), (0, 0, -96.0, 0),
      (-np.pi / 2, 63.4, 0, np.pi / 2), (np.pi / 2, 75.05, 0, -np.pi / 2), (0, 45.6, 0, 0)]
Z_OFFSET = 8.1


def flange_transform(angles_deg):
    """M5 base to flange. Column 2 is the unit vector toward the suction cup."""
    angles_deg = np.asarray(angles_deg, dtype=float)
    if angles_deg.shape != (6,) or not np.isfinite(angles_deg).all():
        raise ValueError("expected six finite joint angles")
    T = np.eye(4)
    T[2, 3] = Z_OFFSET
    for q, (off, d, a, al) in zip(np.radians(angles_deg), DH):
        th = q + off
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])
    return T


def fk(angles_deg):
    """Joint angles (deg) -> flange position (mm) in get_coords() terms."""
    return flange_transform(angles_deg)[:3, 3]


def led_position(coords, angles, distance):
    """LED center in the calibration frame whose Z equals flange Z when vertical."""
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("invalid distance from LED to flange")
    xyz = np.asarray(coords[:3], float)
    if not distance:
        return xyz
    axis = flange_transform(angles)[:3, 2]
    return xyz - distance * (axis + [0., 0., 1.])


def joint_path(a, b, n=21):
    """Flange positions along a straight joint-space move from angles a to b (what send_angles does)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.array([fk((1 - s) * a + s * b) for s in np.linspace(0, 1, n)])
