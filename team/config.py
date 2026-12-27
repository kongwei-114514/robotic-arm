"""Per-computer settings: the arm's serial port and the overhead camera index.

These differ between team members' laptops, so they are NOT hard-coded. A value
is taken from, in order:

1. the command-line flag (e.g. ``--port COM5``),
2. ``config/local.toml`` (git-ignored; copy ``config/local.example.toml``),
3. auto-detection (the arm's USB-serial chip).
"""
import tomllib

from . import ROOT

LOCAL_FILE = ROOT / "config" / "local.toml"

# USB-serial chips used by the myCobot 280 M5 Basic: CH9102 (WCH), CP2104 (Silicon Labs).
ARM_USB_IDS = {(0x1A86, 0x55D4), (0x10C4, 0xEA60)}


def load_local():
    """Return the parsed config/local.toml, or {} if this computer has none."""
    if LOCAL_FILE.exists():
        with LOCAL_FILE.open("rb") as f:
            return tomllib.load(f)
    return {}


def active_calibration(override=None):
    """An explicit path wins. Never silently replace a missing local profile with the old one."""
    from pathlib import Path

    if override is not None:
        return Path(override)
    setting = load_local().get("bench", {}).get("calibration", "config/calibration.json")
    return ROOT / setting


def find_arm_port():
    from serial.tools import list_ports

    hits = [p.device for p in list_ports.comports() if (p.vid, p.pid) in ARM_USB_IDS]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise SystemExit(
            "Arm not found: no CH9102/CP2104 serial port. Plug in the USB cable, "
            "or set [robot] port in config/local.toml, or pass --port."
        )
    raise SystemExit(f"Several possible arm ports {hits}: set [robot] port in config/local.toml or pass --port.")


def resolve_port(cli_port=None):
    """Serial port of the arm: CLI flag > config/local.toml > auto-detect."""
    if cli_port:
        return cli_port
    port = load_local().get("robot", {}).get("port")
    return port or find_arm_port()


def camera_index():
    """Resolve a configured USB device each time, since DirectShow indices change."""
    cfg = load_local().get("camera", {})
    path = cfg.get("usb_path")
    if "usb_vid" not in cfg and not path:
        return cfg.get("index")
    import cv2
    from cv2_enumerate_cameras import enumerate_cameras

    wanted = (cfg["usb_vid"], cfg["usb_pid"]) if "usb_vid" in cfg else None
    for c in enumerate_cameras(cv2.CAP_DSHOW):
        if wanted is not None and (c.vid, c.pid) != wanted:
            continue
        if path and (c.path or "").casefold() != path.casefold():
            continue
        return c.index
    raise SystemExit("configured overhead camera not found: check its USB connection and camera settings")
