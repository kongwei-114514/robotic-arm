"""TEAM project code: shared helpers for the myCobot 280 M5 and the overhead camera.

    team.config  - per-computer settings (serial port, camera index)
    team.robot   - connecting, moving, pump, contact-sensing descent, teaching
    team.camera  - grabbing a verified board frame, ArUco markers, saving images
    team.calibration - LED detection, camera model, pixel <-> arm coordinates
    team.kinematics  - forward kinematics, joint-path checks
    team.teach       - taught poses and placing routes (data/teach)
    team.vlm         - the large model's part of main.py --vlm: block inventory, choosing by number
    team.board_motion, team.rose - bounded motion and the rose detector of the
                       2026-12-12 bench experiments (scripts/sort_blocks.py, rose_transfer.py)
"""
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root


def say(text):
    """One progress line on the console, with the time: what the program is doing now."""
    print(f"  {datetime.datetime.now():%H:%M:%S} {text}", flush=True)
