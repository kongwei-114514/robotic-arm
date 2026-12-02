"""TEAM project code: shared helpers for the myCobot 280 M5 and the overhead camera.

    team.config  - per-computer settings (serial port, camera index)
    team.robot   - connecting, moving, pump, contact-sensing descent, teaching
    team.camera  - grabbing a verified board frame, ArUco markers, saving images
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
