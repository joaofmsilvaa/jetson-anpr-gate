"""anpr-capture: camera -> motion -> incoming/ (docs/DESIGN.md 7.1).

Knows nothing about AI. Saves candidate JPEGs at capture.motion_fps while there is
movement and at capture.idle_fps otherwise, writes a RAM preview for the dashboard, and
keeps a status file (/dev/shm/anpr/capture.json) that doubles as heartbeat. If the camera
fails it retries every 2 s; the service itself never exits on camera errors.
"""
import logging
import signal
import time

from anpr.capture import motion as motion_mod
from anpr.capture.sources import SourceError, V4L2Source, make_source
from anpr.capture.writer import SAVED, IncomingWriter
from anpr.common import atomic
from anpr.common.sdnotify import Notifier

log = logging.getLogger(__name__)

RETRY_S = 2.0
STATUS_EVERY_S = 1.0
SETTINGS_EVERY_S = 5.0
HEARTBEAT_EVERY_S = 5.0
CAMERA_KEYS = ("camera.device", "camera.width", "camera.height", "camera.fps", "camera.controls")


class Scheduler(object):
    """Emit at most `rate` events per second on a capture-time axis, without drift."""

    def __init__(self, rate=0.0, tolerance=0.02):
        self.rate = float(rate)
        self.tolerance = tolerance
        self.next_ts = None

    def set_rate(self, rate):
        if float(rate) != self.rate:
            self.rate = float(rate)
            self.next_ts = None

    def reset(self):
        self.next_ts = None

    def due(self, ts):
        if self.rate <= 0:
            return False
        period = 1.0 / self.rate
        if self.next_ts is None or ts - self.next_ts > period:  # first call or fell behind
            self.next_ts = ts
        if ts + self.tolerance >= self.next_ts:
            self.next_ts += period
            return True
        return False


class CaptureService(object):
    def __init__(self, paths, settings_store, source_spec="camera", pace=True, notifier=None,
                 free_fn=None, heartbeat_fn=None):
        self.paths = paths
        self.store = settings_store
        self.source_spec = source_spec
        self.pace = pace
        self.notifier = notifier or Notifier()
        self.heartbeat_fn = heartbeat_fn  # called with the status dict every HEARTBEAT_EVERY_S
        self._last_heartbeat = 0.0
        self.settings_version, self.settings = self.store.snapshot()
        self.source = None
        self.motion = motion_mod.MotionDetector()
        kw = {} if free_fn is None else {"free_fn": free_fn}
        self.writer = IncomingWriter(paths.incoming, **kw)
        self.analysis = Scheduler()
        self.saver = Scheduler()
        self.previewer = Scheduler()
        self.was_moving = False
        self.stop_requested = False
        self.state = "starting"
        self.last_error = None
        self.frames_in = 0
        self._fps_window = [time.monotonic(), 0, 0.0]  # start, frames, measured fps
        self._last_status = 0.0
        self._last_settings = time.monotonic()
        self._apply_settings()

    # ---- settings -----------------------------------------------------------------
    def _apply_settings(self):
        s = self.settings
        self.motion.configure(s["motion.pixel_delta"], s["motion.threshold"], s["motion.hold_s"],
                              s["motion.background_alpha"])
        self.analysis.set_rate(s["motion.analysis_fps"])
        self.previewer.set_rate(s["capture.preview_fps"])
        self.writer.max_files = s["capture.max_incoming"]
        self.writer.min_free_bytes = int(s["disk.min_free_gb"] * 1024 ** 3)

    def reload_settings(self):
        version, new = self.store.snapshot()
        if version == self.settings_version:
            return False
        camera_changed = any(new[k] != self.settings[k] for k in CAMERA_KEYS)
        self.settings_version, self.settings = version, new
        self._apply_settings()
        if camera_changed and isinstance(self.source, V4L2Source):
            log.info("camera settings changed; reopening")
            self._close_source()
        return True

    # ---- source handling ------------------------------------------------------------
    def _open_source(self):
        src = make_source(self.source_spec, self.settings, pace=self.pace)
        src.open()
        self.source = src
        self.motion.reset()
        self.analysis.reset()
        self.saver.reset()
        self.state = "running"
        self.last_error = None

    def _close_source(self):
        if self.source is not None:
            try:
                self.source.close()
            except Exception:  # pragma: no cover - best effort
                pass
            self.source = None

    # ---- per-frame logic ------------------------------------------------------------
    def process(self, frame):
        """Handle one frame. Returns the writer result when a frame was saved/dropped."""
        ts = frame.ts
        self.frames_in += 1
        if self.analysis.due(ts):
            self.motion.update(frame.gray(motion_mod.WIDTH, motion_mod.HEIGHT), ts)
        moving = self.motion.moving(ts)
        if moving != self.was_moving:
            self.was_moving = moving
            self.saver.reset()  # save immediately when movement starts
        s = self.settings
        self.saver.set_rate(s["capture.motion_fps"] if moving else s["capture.idle_fps"])
        result = None
        if self.saver.due(ts):
            result = self.writer.write(ts, frame.to_jpeg())
            if result != SAVED:
                log.debug("frame dropped: %s", result)
        if self.previewer.due(ts):
            try:
                atomic.write_bytes(self.paths.preview, frame.to_jpeg())
            except (IOError, OSError) as exc:
                log.warning("preview write failed: %s", exc)
        return result

    # ---- status ---------------------------------------------------------------------
    def status(self):
        now = time.monotonic()
        start, n, fps = self._fps_window
        if now - start >= 2.0:
            fps = (self.frames_in - n) / (now - start)
            self._fps_window = [now, self.frames_in, fps]
        res = getattr(self.source, "resolution", None) if self.source else None
        c = self.writer.counts
        return {
            "ts": time.time(),
            "state": self.state,
            "source": self.source.describe() if self.source else self.source_spec,
            "resolution": list(res) if res else None,
            "fps_in": round(fps, 1),
            "motion": self.was_moving,
            "motion_fraction": round(self.motion.last_fraction, 4),
            "saved": c["saved"],
            "dropped_backlog": c["backlog"],
            "dropped_disk": c["disk"],
            "dropped_error": c["error"],
            "low_disk": self.writer.low_disk,
            "pending": self.writer.pending(),
            "last_error": self.last_error,
            "settings_version": self.settings_version,
        }

    def write_status(self, force=False):
        now = time.monotonic()
        if not force and now - self._last_status < STATUS_EVERY_S:
            return
        self._last_status = now
        st = self.status()
        try:
            atomic.write_json(self.paths.capture_status, st)
        except (IOError, OSError) as exc:
            log.warning("status write failed: %s", exc)
        self.notifier.status("%s, %s fps, saved %d" % (st["state"], st["fps_in"], st["saved"]))
        if self.heartbeat_fn is not None and (force or now - self._last_heartbeat >= HEARTBEAT_EVERY_S):
            self._last_heartbeat = now
            try:
                self.heartbeat_fn(st)
            except Exception as exc:  # database busy/locked must not stop capture
                log.warning("heartbeat failed: %s", exc)

    # ---- main loop ------------------------------------------------------------------
    def _housekeeping(self):
        self.notifier.watchdog()
        self.write_status()
        now = time.monotonic()
        if now - self._last_settings >= SETTINGS_EVERY_S:
            self._last_settings = now
            try:
                self.reload_settings()
            except Exception as exc:  # a broken settings store must not stop capture
                log.warning("settings reload failed: %s", exc)

    def _wait(self, seconds):
        end = time.monotonic() + seconds
        while not self.stop_requested and time.monotonic() < end:
            self._housekeeping()
            time.sleep(0.2)

    def run(self, max_frames=None, duration=None):
        t_end = None if duration is None else time.monotonic() + duration
        self.notifier.ready("starting")
        try:
            while not self.stop_requested:
                if t_end is not None and time.monotonic() >= t_end:
                    break
                if max_frames is not None and self.frames_in >= max_frames:
                    break
                if self.source is None:
                    try:
                        self._open_source()
                    except (SourceError, OSError, ValueError) as exc:
                        self._camera_failed(exc)
                        continue
                try:
                    frame = self.source.read()
                except SourceError as exc:
                    self._close_source()
                    self._camera_failed(exc)
                    continue
                if frame is None:  # end of a finite file/folder source
                    break
                self.process(frame)
                self._housekeeping()
        finally:
            self._close_source()
            self.state = "stopped"
            self.write_status(force=True)
            self.notifier.stopping()

    def _camera_failed(self, exc):
        if self.state != "camera_offline" or str(exc) != self.last_error:
            log.warning("camera offline: %s (retrying every %.0f s)", exc, RETRY_S)
        self.state = "camera_offline"
        self.last_error = str(exc)
        self.was_moving = False
        self.write_status(force=True)
        self._wait(RETRY_S)

    def request_stop(self, *_):
        self.stop_requested = True


def install_signal_handlers(service):
    signal.signal(signal.SIGTERM, service.request_stop)
    signal.signal(signal.SIGINT, service.request_stop)
