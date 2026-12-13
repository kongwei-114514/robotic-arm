"""Environment check for the route-1 pipeline (no model downloads).

1. Imports and versions of the key packages.
2. Probes the selected overhead camera, or scans indices if none is configured.
3. Looks for ArUco / AprilTag markers in each frame and reports which
   dictionary matches (needed later for hand-eye calibration). Only frames
   that contain a marker (i.e. see the board) are saved to
   data/captures/probe_cam<i>.jpg.

Run with the media-cog env:
    D:\\miniconda3\\envs\\media-cog\\python.exe scripts/check_env.py [--max-index 5]
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import team`

from team import ROOT  # noqa: E402

PACKAGES = ["numpy", "cv2", "torch", "torchvision", "transformers", "open_clip", "PIL", "pymycobot"]

# Dictionaries to try, most common first.
ARUCO_DICTS = [
    "DICT_4X4_50", "DICT_5X5_50", "DICT_6X6_50", "DICT_7X7_50",
    "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11", "DICT_APRILTAG_25h9",
    "DICT_APRILTAG_16h5", "DICT_4X4_1000", "DICT_5X5_1000", "DICT_6X6_1000",
]


def check_imports():
    print("== packages")
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  {name:14s} {getattr(mod, '__version__', '?')}")
        except Exception as exc:
            print(f"  {name:14s} MISSING ({exc.__class__.__name__}: {exc})")
    try:
        import torch
        print(f"  torch threads={torch.get_num_threads()} cuda={torch.cuda.is_available()}")
    except Exception:
        pass


def detect_markers(cv2, img):
    aruco = cv2.aruco
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hits = []
    for dname in ARUCO_DICTS:
        if not hasattr(aruco, dname):
            continue
        dictionary = aruco.getPredefinedDictionary(getattr(aruco, dname))
        detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and len(ids):
            centers = [tuple(int(v) for v in c[0].mean(axis=0)) for c in corners]
            hits.append((dname, ids.flatten().tolist(), centers))
    return hits


def probe_cameras(max_index, out_dir):
    import cv2

    from team.camera import write_jpg
    from team.config import camera_index

    print("== cameras (OpenCV, CAP_DSHOW)")
    if max_index <= 0:
        return
    selected = camera_index()
    for i in ([selected] if selected is not None else range(max_index)):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"  index {i}: cannot open")
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        frame = None
        t0 = time.time()
        for _ in range(30):  # let auto-exposure settle
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        if frame is None:
            print(f"  index {i}: opened but no frame")
            continue
        h, w = frame.shape[:2]
        print(f"  index {i}: {w}x{h} mean={frame.mean():.0f} ({time.time() - t0:.1f}s)")
        try:
            hits = detect_markers(cv2, frame)
        except Exception as exc:
            print(f"    aruco check failed: {exc!r}")
            continue
        if hits:
            for dname, ids, centers in hits:
                print(f"    markers {dname}: ids={ids} centers(px)={centers}")
            # Only frames that see the board are saved, so the laptop's
            # front camera never writes pictures of people to disk.
            path = write_jpg(Path(out_dir) / f"probe_cam{i}.jpg", frame)
            print(f"    saved -> {path}")
        else:
            print("    markers: none found (frame not saved)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-index", type=int, default=5,
                    help="0 skips cameras, otherwise limits the scan when no camera is configured")
    ap.add_argument("--out", default=str(ROOT / "data" / "captures"))
    args = ap.parse_args()
    check_imports()
    probe_cameras(args.max_index, args.out)


if __name__ == "__main__":
    main()
