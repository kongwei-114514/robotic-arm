"""Overhead camera helpers.

Behaviour learned on this PC (see doc/lessons_learned.md):
- OpenCV/DirectShow camera indices are NOT stable: select the camera by its USB
  id in config/local.toml. The first pictures can be black; Camera opens it again.
- Use write_jpg / imread_unicode for paths with non-ASCII characters.
- Opening the camera and letting auto-exposure settle takes 1-3 s. For many
  frames in a row (calibration, the pipeline), keep it open with `Camera`.
"""
import datetime

from . import ROOT
from .config import camera_index

ARUCO_DICT = "DICT_6X6_50"


def _open_capture(index):
    import cv2

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cap


def _read(cap, n):
    """Read n frames and return the last good one (None if none)."""
    frame = None
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frame = f
    return frame


def markers(frame):
    """{marker_id: [u, v]} centers of the board's ArUco markers."""
    import cv2

    aruco = cv2.aruco
    det = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, ARUCO_DICT)), aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.flatten()):
            out[int(i)] = [round(float(v), 1) for v in c[0].mean(axis=0)]
    return out


def imread_unicode(path):
    import cv2
    import numpy as np

    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_jpg(path, frame):
    """cv2.imwrite replacement that works on non-ASCII Windows paths."""
    import cv2

    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("jpeg encode failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return path


def run_dir():
    """runs/<today>/ (git-ignored)."""
    return ROOT / "runs" / datetime.date.today().isoformat()


def save(frame, name):
    """Save to runs/<date>/<name>.jpg (git-ignored) and return the path."""
    return write_jpg(run_dir() / f"{name}.jpg", frame)


class Camera:
    """The overhead camera kept open, so a fresh frame takes ~0.3 s instead of 1-3 s.

        with Camera() as cam:
            frame = cam.frame()

    Right after opening, the device sometimes gives black pictures; then it is
    opened again. Nothing is saved unless the caller saves it.
    """

    def __init__(self, index=None, warmup=30):
        self.index, self.warmup, self.cap = index, warmup, None
        self._use_config = index is None

    def open(self):
        for _ in range(10):
            if self._use_config:
                # A USB reconnect can renumber both DirectShow cameras between attempts.
                self.index = camera_index()
            if self.index is None:
                raise SystemExit("no overhead camera chosen: set [camera] in config/local.toml")
            cap = _open_capture(self.index)
            f = _read(cap, self.warmup) if cap else None
            if f is not None and f.mean() > 20:  # bench photos: 74-104, black: 0
                self.cap = cap
                return self
            if cap:
                cap.release()
            print(f"  camera {self.index}: no picture yet, opening it again", flush=True)
        raise SystemExit(f"camera {self.index} gives no picture: check its USB cable, close other camera programs")

    def frame(self, flush=6):
        """A fresh frame: read `flush` frames so none comes from the driver's buffer."""
        f = _read(self.cap, flush + 1)
        if f is None:  # the driver dropped it: open it again, as at the start (up to 10 tries)
            print(f"  camera {self.index}: stopped giving frames, opening it again", flush=True)
            self.close()
            f = _read(self.open().cap, flush + 1)
        if f is None:
            raise RuntimeError(f"camera {self.index} stopped giving frames")
        return f

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
