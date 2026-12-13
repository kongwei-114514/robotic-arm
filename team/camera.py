"""Overhead camera helpers.

Behaviour learned on this PC (see doc/lessons_learned.md):
- OpenCV/DirectShow camera indices are NOT stable: the same index sometimes
  returned the OBS virtual camera or a black frame. Always verify the frame
  shows the board (is_board / grab_board / Camera).
- cv2.imwrite / cv2.imread silently fail on paths with non-ASCII characters
  (this repo lives under D:\\course\\媒体与认知\\...). Use write_jpg / imread_unicode.
- Opening the camera and letting auto-exposure settle takes 1-3 s. For many
  frames in a row (calibration, the pipeline), keep it open with `Camera`.
"""
import datetime

from . import ROOT
from .config import camera_index

REF_FILE = ROOT / "data" / "captures" / "board_ref.jpg"  # machine-local reference frame (git-ignored)
REF_ROI = (80, 560, 150, 620)  # y0, y1, x0, x1: "Loading Area" corner, far from the arm's path
ARUCO_DICT = "DICT_6X6_50"
KNOWN_MARKERS = (2, 1)  # top-left, bottom-right of the Camera Zone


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


def grab(index=None, warmup=30):
    """One 1920x1080 MJPEG frame from camera `index` (after `warmup` frames for auto-exposure)."""
    if index is None:
        index = camera_index(2)
    cap = _open_capture(index)
    if cap is None:
        raise SystemExit(f"cannot open camera {index}")
    frame = _read(cap, warmup)
    cap.release()
    if frame is None:
        raise SystemExit(f"camera {index} gave no frame")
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


def board_similarity(frame):
    """Correlation of the Loading-Area corner with the reference frame (None if no reference)."""
    import cv2
    import numpy as np

    if not REF_FILE.exists():
        return None
    ref = imread_unicode(REF_FILE)
    y0, y1, x0, x1 = REF_ROI

    def patch(img):
        g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (64, 64)).astype(np.float32)
        return (g - g.mean()) / (g.std() + 1e-6)

    return float((patch(frame) * patch(ref)).mean())


def is_board(frame):
    """(ok, markers, similarity): ok if a known marker is visible, or (when the arm
    hides both) the Loading-Area corner matches the reference frame."""
    m = markers(frame)
    sim = board_similarity(frame)
    return any(k in m for k in KNOWN_MARKERS) or (sim is not None and sim > 0.8), m, sim


def _camera_order(index, tries):
    """Only scan other lenses when no device has been selected."""
    selected = camera_index() if index is None else index
    if selected is not None:
        return [selected] * tries
    return [2] * tries + [0, 1, 3, 4]


def grab_board(index=None, warmup=30, tries=3, log=print):
    """Grab one frame that really shows the board. Returns (frame, camera_index, markers)."""
    for i in _camera_order(index, tries):
        try:
            f = grab(i, warmup)
        except SystemExit:
            continue
        ok, m, sim = is_board(f)
        if ok:
            return f, i, m
        log(f"  camera {i}: not the board view (markers {sorted(m)}, similarity={sim}), trying again")
    raise SystemExit("no camera shows the board")


class Camera:
    """The overhead camera kept open, so a fresh frame takes ~0.3 s instead of 1-3 s.

        with Camera() as cam:
            frame = cam.frame()

    The device is checked (is_board) when it is opened. Frames are only kept in
    memory; nothing is saved unless the caller saves it.
    """

    def __init__(self, index=None, warmup=30, log=print):
        self.index, self.warmup, self.log, self.cap = index, warmup, log, None

    def open(self):
        for i in _camera_order(self.index, 2):
            cap = _open_capture(i)
            if cap is None:
                continue
            f = _read(cap, self.warmup)
            if f is not None:
                ok, m, sim = is_board(f)
                if ok:
                    self.cap, self.index = cap, i
                    return self
                self.log(f"  camera {i}: not the board view (markers {sorted(m)}, similarity={sim})")
            cap.release()
        raise SystemExit("no camera shows the board")

    def frame(self, flush=6):
        """A fresh frame: read `flush` frames so none comes from the driver's buffer."""
        f = _read(self.cap, flush + 1)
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
