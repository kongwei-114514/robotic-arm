"""Overhead camera helpers.

Behaviour learned on this PC (see doc/lessons_learned.md):
- OpenCV/DirectShow camera indices are NOT stable: select the camera by its USB
  id in config/local.toml. The first pictures can be black; Camera opens it again.
- cv2.imwrite / cv2.imread silently fail on paths with non-ASCII characters
  (this repo lives under D:\\course\\媒体与认知\\...). Use write_jpg / imread_unicode.
- Opening the camera and letting auto-exposure settle takes 1-3 s. For many
  frames in a row (calibration, the pipeline), keep it open with `Camera`.
"""
import datetime
import threading
import time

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


class Recording:
    """Capture continuously from the same camera used for recognition."""

    def __init__(self, cap, path, first, fps=20.):
        import cv2

        self.cap, self.fps = cap, fps
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, first.shape[1::-1])
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(f"无法创建录像 {path}")
        self.condition = threading.Condition()
        self.latest, self.sequence = first, 0
        self.stopping = False
        self.failure = None
        self.thread = threading.Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        started = time.monotonic()
        written = 0
        try:
            self.writer.write(self.latest)
            written += 1
            while not self.stopping:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    raise RuntimeError("录像相机停止出图")
                with self.condition:
                    self.latest = frame
                    self.sequence += 1
                    self.condition.notify_all()
                target = 1 + int((time.monotonic() - started) * self.fps)
                while written < target:
                    self.writer.write(frame)
                    written += 1
        except Exception as exc:
            with self.condition:
                self.failure = exc
                self.condition.notify_all()
        finally:
            self.writer.release()

    def frame(self, flush):
        with self.condition:
            target = self.sequence + flush + 1
            fresh = self.condition.wait_for(lambda: self.sequence >= target or self.failure is not None, 3.)
            if self.failure is not None:
                raise RuntimeError("录像相机读取失败") from self.failure
            if not fresh:
                raise RuntimeError("录像相机取图超时")
            return self.latest.copy()

    def close(self):
        self.stopping = True
        self.thread.join()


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
        self.recording = None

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
        if self.recording is not None:
            return self.recording.frame(flush)
        f = _read(self.cap, flush + 1)
        if f is None:  # the driver dropped it: open it again, as at the start (up to 10 tries)
            print(f"  camera {self.index}: stopped giving frames, opening it again", flush=True)
            self.close()
            f = _read(self.open().cap, flush + 1)
        if f is None:
            raise RuntimeError(f"camera {self.index} stopped giving frames")
        return f

    def record(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        first = self.frame()
        self.recording = Recording(self.cap, path, first)

    def close(self):
        if self.recording is not None:
            self.recording.close()
            self.recording = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
