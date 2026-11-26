"""Atomic JPEG writer for incoming/ with back-pressure and a free-space guard.

File name: AAAAMMDD-HHMMSS-mmm_<seq>.jpg (local time of capture; the recognizer takes the
capture time from the name). Written as .tmp and renamed, so the recognizer never reads a
partial file.
"""
import os
import time

from anpr.common import atomic

SAVED, DROPPED_BACKLOG, DROPPED_DISK, DROPPED_ERROR = "saved", "backlog", "disk", "error"


def frame_name(ts, seq):
    lt = time.localtime(ts)
    ms = int(round((ts - int(ts)) * 1000)) % 1000
    return "%s-%03d_%06d.jpg" % (time.strftime("%Y%m%d-%H%M%S", lt), ms, seq % 1000000)


def parse_frame_ts(name):
    """Inverse of frame_name (local time) -> epoch seconds, or None."""
    base = os.path.basename(name)
    try:
        stamp, ms = base[:15], int(base[16:19])
        return time.mktime(time.strptime(stamp, "%Y%m%d-%H%M%S")) + ms / 1000.0
    except (ValueError, IndexError):
        return None


def free_bytes(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


class IncomingWriter(object):
    def __init__(self, directory, max_files=50, min_free_bytes=2 * 1024 ** 3, free_fn=free_bytes):
        self.directory = directory
        self.max_files = int(max_files)
        self.min_free_bytes = int(min_free_bytes)
        self.free_fn = free_fn
        self.seq = 0
        self.counts = {SAVED: 0, DROPPED_BACKLOG: 0, DROPPED_DISK: 0, DROPPED_ERROR: 0}
        self.last_error = None
        self.low_disk = False

    def pending(self):
        try:
            return sum(1 for n in os.listdir(self.directory) if n.endswith(".jpg"))
        except OSError:
            return 0

    def write(self, ts, jpeg_bytes):
        if self.pending() >= self.max_files:
            return self._count(DROPPED_BACKLOG)
        try:
            self.low_disk = self.free_fn(self.directory) < self.min_free_bytes
        except OSError:
            self.low_disk = False
        if self.low_disk:
            return self._count(DROPPED_DISK)
        self.seq += 1
        path = os.path.join(self.directory, frame_name(ts, self.seq))
        try:
            atomic.write_bytes(path, jpeg_bytes)
        except (IOError, OSError) as exc:
            self.last_error = str(exc)
            return self._count(DROPPED_ERROR)
        self._count(SAVED)
        return SAVED

    def _count(self, what):
        self.counts[what] += 1
        return what
