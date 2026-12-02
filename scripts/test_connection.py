"""Read-only connection test for the myCobot 280 M5.

Run with the media-cog env from the repo root:
    D:\\miniconda3\\envs\\media-cog\\python.exe scripts/test_connection.py [PORT]

The arm must be on external power and in Transponder > USB UART mode.
Nothing here moves the arm or changes its settings.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from pymycobot import MyCobot280  # noqa: E402

from team.config import resolve_port  # noqa: E402

PORT = resolve_port(sys.argv[1] if len(sys.argv) > 1 else None)
BAUD = 115200

CHECKS = [
    ("Atom connected", "is_controller_connected"),  # 1 = yes, 0 = no, -1 = error
    ("Atom firmware", "get_system_version"),
    ("Servos powered", "is_power_on"),  # 1 = on, 0 = off, -1 = error
    ("Joint angles (deg)", "get_angles"),
    ("End coords [x,y,z,rx,ry,rz]", "get_coords"),
]


def main():
    print(f"Opening {PORT} @ {BAUD} ...")
    mc = MyCobot280(PORT, BAUD)
    time.sleep(0.5)
    for label, method in CHECKS:
        try:
            value = getattr(mc, method)()
        except Exception as exc:  # keep going so we see every check
            value = f"ERROR: {exc!r}"
        print(f"{label:30s} {value}")
    mc._serial_port.close()


if __name__ == "__main__":
    main()
