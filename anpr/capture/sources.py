"""Frame sources with one interface: open(), read() -> Frame, close().

* V4L2Source: USB webcam in MJPEG; frames are kept as the camera's own JPEG bytes, so
  saving needs no decode/encode (only motion analysis decodes, a few frames per second).
* VideoFileSource / FolderSource: for tests and demos without a camera. With pace=False
  they run as fast as possible and stamp frames with a simulated clock.

read() raises SourceError when the source fails (camera unplugged, read error) and
returns None at the natural end of a file/folder.
"""
import glob
import logging
import os
import re
import subprocess
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)


class SourceError(RuntimeError):
    pass


class Frame(object):
    __slots__ = ("ts", "jpeg", "image", "_gray")

    def __init__(self, ts, jpeg=None, image=None):
        self.ts = ts          # wall-clock capture time (epoch seconds)
        self.jpeg = jpeg      # bytes, when the source delivers JPEG
        self.image = image    # BGR ndarray, when the source delivers decoded pixels
        self._gray = None

    def to_jpeg(self, quality=90):
        if self.jpeg is None:
            ok, buf = cv2.imencode(".jpg", self.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise SourceError("JPEG encode failed")
            self.jpeg = buf.tobytes()
        return self.jpeg

    def gray(self, width, height):
        """Small greyscale version for motion analysis (cached)."""
        if self._gray is None:
            if self.image is not None:
                g = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            else:
                g = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    raise SourceError("corrupt JPEG from camera")
            self._gray = cv2.resize(g, (width, height), interpolation=cv2.INTER_AREA)
        return self._gray

    def to_image(self):
        if self.image is None:
            self.image = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)
        return self.image


def device_index(device):
    """'/dev/video0' -> 0; '1' -> 1."""
    m = re.search(r"(\d+)$", str(device))
    if not m:
        raise ValueError("bad camera device %r" % device)
    return int(m.group(1))


def apply_v4l2_controls(device, controls):
    """Set V4L2 controls with v4l2-ctl. Returns list of (name, ok, message)."""
    results = []
    for name, value in sorted((controls or {}).items()):
        try:
            out = subprocess.run(["v4l2-ctl", "-d", str(device), "-c", "%s=%s" % (name, value)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5)
            msg = out.stdout.decode("utf-8", "replace").strip()
            results.append((name, out.returncode == 0, msg))
        except (OSError, subprocess.SubprocessError) as exc:
            results.append((name, False, str(exc)))
    for name, ok, msg in results:
        if not ok:
            log.warning("camera control %s not applied: %s", name, msg)
    return results


class V4L2Source(object):
    kind = "camera"

    def __init__(self, device="/dev/video0", width=1920, height=1080, fps=30, controls=None):
        self.device, self.width, self.height, self.fps = device, int(width), int(height), int(fps)
        self.controls = controls or {}
        self.cap = None
        self.raw = False
        self.resolution = None
        self.control_results = []

    def describe(self):
        return "%s %dx%d@%d MJPEG" % (self.device, self.width, self.height, self.fps)

    def open(self):
        self.close()
        if not os.path.exists(str(self.device)) and str(self.device).startswith("/dev/"):
            raise SourceError("%s not present" % self.device)
        cap = cv2.VideoCapture(device_index(self.device), cv2.CAP_V4L2)
        if not cap.isOpened():
            raise SourceError("cannot open %s" % self.device)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        self.raw = bool(cap.set(cv2.CAP_PROP_CONVERT_RGB, 0))
        self.cap = cap
        self.resolution = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        # Controls after the stream is configured: some only apply in the active mode.
        self.control_results = apply_v4l2_controls(self.device, self.controls)
        log.info("camera open: %s (actual %dx%d, raw=%s)", self.describe(), self.resolution[0],
                 self.resolution[1], self.raw)

    def read(self):
        if self.cap is None:
            raise SourceError("camera not open")
        ok, f = self.cap.read()
        ts = time.time()
        if not ok or f is None:
            raise SourceError("camera read failed")
        if f.ndim == 2 and f.shape[0] == 1:  # raw MJPEG buffer
            buf = f.reshape(-1)
            if buf.size < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
                raise SourceError("camera returned non-JPEG data")
            return Frame(ts, jpeg=buf.tobytes())
        return Frame(ts, image=f)

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class VideoFileSource(object):
    kind = "video"

    def __init__(self, path, pace=True, loop=False, start_ts=None):
        self.path, self.pace, self.loop = path, pace, loop
        self.start_ts = start_ts
        self.cap = None
        self.resolution = None

    def describe(self):
        return "video %s" % self.path

    def open(self):
        self.close()
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise SourceError("cannot open video %s" % self.path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.resolution = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.n = 0
        self.t0 = self.start_ts if self.start_ts is not None else time.time()

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            if not self.loop:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
            if not ok:
                return None
        ts = self.t0 + self.n / self.fps
        self.n += 1
        if self.pace:
            delay = ts - time.time()
            if delay > 0:
                time.sleep(delay)
            ts = time.time()
        return Frame(ts, image=f)

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FolderSource(object):
    """Images from a folder in name order, each shown for `hold` frames at `fps`."""
    kind = "folder"

    def __init__(self, path, fps=10.0, hold=1, pace=True, loop=False, start_ts=None):
        self.path, self.fps, self.hold = path, float(fps), max(1, int(hold))
        self.pace, self.loop, self.start_ts = pace, loop, start_ts
        self.files = []
        self.resolution = None

    def describe(self):
        return "folder %s" % self.path

    def open(self):
        exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        self.files = sorted(set(f for e in exts for f in glob.glob(os.path.join(self.path, e))))
        if not self.files:
            raise SourceError("no images in %s" % self.path)
        self.i = 0
        self.n = 0
        self.t0 = self.start_ts if self.start_ts is not None else time.time()
        self._cache = (None, None)

    def read(self):
        idx = self.i // self.hold
        if idx >= len(self.files):
            if not self.loop:
                return None
            self.i, idx = 0, 0
        path = self.files[idx]
        if self._cache[0] != path:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise SourceError("cannot read %s" % path)
            data = None
            if path.lower().endswith((".jpg", ".jpeg")):
                with open(path, "rb") as fh:
                    data = fh.read()
            self._cache = (path, (img, data))
        img, data = self._cache[1]
        self.resolution = (img.shape[1], img.shape[0])
        ts = self.t0 + self.n / self.fps
        self.i += 1
        self.n += 1
        if self.pace:
            delay = ts - time.time()
            if delay > 0:
                time.sleep(delay)
            ts = time.time()
        return Frame(ts, jpeg=data, image=img)

    def close(self):
        pass


def make_source(spec, settings, pace=True):
    """'camera' | 'video:<path>' | 'folder:<path>[@fps]' -> source object."""
    if spec in (None, "", "camera"):
        return V4L2Source(settings["camera.device"], settings["camera.width"], settings["camera.height"],
                          settings["camera.fps"], settings["camera.controls"])
    kind, _, arg = spec.partition(":")
    if kind == "video":
        return VideoFileSource(arg, pace=pace, loop=True)
    if kind == "folder":
        path, _, fps = arg.partition("@")
        return FolderSource(path, fps=float(fps or 10), hold=int(float(fps or 10) * 2), pace=pace, loop=True)
    raise ValueError("unknown source %r" % spec)
