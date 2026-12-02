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


def fk(angles_deg):
    """Joint angles (deg) -> flange position (mm) in get_coords() terms."""
    T = np.eye(4)
    for q, (off, d, a, al) in zip(np.radians(angles_deg), DH):
        th = q + off
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])
    return T[:3, 3] + [0, 0, Z_OFFSET]


def joint_path(a, b, n=21):
    """Flange positions along a straight joint-space move from angles a to b (what send_angles does)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.array([fk((1 - s) * a + s * b) for s in np.linspace(0, 1, n)])
