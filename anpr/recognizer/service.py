"""anpr-recognizer: incoming/ -> plate reads -> passages/votes -> events, failures, gate.

Processes incoming/*.jpg in name order (= capture order). Knows nothing about cameras.
Applies the actions of logic.passage.PassageTracker:
  Delete -> remove the image file
  Decide -> look the text up in `plates`, record an event, keep the plate crop in
            events/AAAA/MM/DD/<id>.jpg, set the gate (1 for allowed, otherwise 0)
  Fail   -> move the best image to failed/FAIL_<reason>_<AAAAMMDD-HHMMSS>_<guess>.jpg with
            the crop and a JSON next to it, and record a `failures` row
Any error leaves the gate at 0.
Also runs the dashboard's test jobs (test_jobs table, images in jobs/): one image, no voting,
recorded as a `test` event; the gate is never touched.
"""
import json
import logging
import os
import time

import cv2
import numpy as np

from anpr.capture.writer import parse_frame_ts
from anpr.common import atomic
from anpr.common.sdnotify import Notifier
from anpr.logic import plates
from anpr.logic.passage import Config, Decide, Delete, Fail, ImageResult, PassageTracker, Read
from anpr.recognizer.gate import DbShmGate
from anpr.storage import repo

log = logging.getLogger(__name__)

SETTINGS_EVERY_S = 5.0
HEARTBEAT_EVERY_S = 5.0
METRICS_EVERY_S = 10.0
MAX_CONSECUTIVE_ERRORS = 20


def build_reads(plate_reads):
    """inference PlateRead list -> logic Read list (validity, normalisation, LT correction)."""
    out = []
    for pr in plate_reads:
        raw = pr.ocr.text
        ok = plates.is_valid(raw)
        text = plates.lithuanian_fix(raw, pr.ocr.country, pr.ocr.region_prob) if ok else raw
        crop = pr.crop.copy() if pr.crop is not None and pr.crop.size else None
        out.append(Read(text, pr.ocr.confidence, pr.det.score, pr.ocr.country, pr.ocr.region_prob or 0.0,
                        raw_text=raw, box=pr.det.box, crop=crop, text_ok=ok))
    return out


def _p95(values):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95))


class Metrics(object):
    """Per-minute aggregates written to the `metrics` table."""

    def __init__(self):
        self.minute = None
        self._reset(None)

    def _reset(self, minute):
        self.minute = minute
        self.images = self.detections = self.decisions = self.failures = 0
        self.det, self.ocr, self.total = [], [], []
        self.dropped_base = None
        self.dropped = 0

    def add_image(self, timings, detected):
        self.images += 1
        self.detections += 1 if detected else 0
        self.det.append(timings.get("detect_ms", 0.0))
        self.ocr.append(timings.get("ocr_ms", 0.0))
        self.total.append(timings.get("total_ms", 0.0))

    def values(self):
        avg = lambda v: (sum(v) / len(v)) if v else None  # noqa: E731
        return {"images": self.images, "detections": self.detections, "decisions": self.decisions,
                "failures": self.failures, "dropped": self.dropped,
                "det_ms_avg": avg(self.det), "det_ms_p95": _p95(self.det),
                "ocr_ms_avg": avg(self.ocr), "ocr_ms_p95": _p95(self.ocr),
                "total_ms_avg": avg(self.total), "total_ms_p95": _p95(self.total)}

    def roll(self, now, conn, capture_dropped):
        """Write the current minute; start a new one when the minute changed."""
        minute = int(now // 60) * 60
        if self.minute is None:
            self.minute = minute  # first call: counts gathered so far belong to this minute
        if capture_dropped is not None:
            if self.dropped_base is None:
                self.dropped_base = capture_dropped
            self.dropped = max(0, capture_dropped - self.dropped_base)
        if self.images or self.decisions or self.failures or self.dropped:
            repo.put_metrics(conn, self.minute, self.values())
        if minute != self.minute:
            base = capture_dropped
            self._reset(minute)
            self.dropped_base = base


class Recognizer(object):
    def __init__(self, paths, conn, reader, settings_store, gate=None, notifier=None, clock=time.time):
        self.paths, self.conn, self.reader = paths, conn, reader
        self.store = settings_store
        self.clock = clock
        self.notifier = notifier or Notifier()
        self.gate = gate or DbShmGate(conn, paths.gate_state)
        self.settings_version, self.settings = self.store.snapshot()
        self.tracker = PassageTracker(Config.from_settings(self.settings))
        self.metrics = Metrics()
        self.stop_requested = False
        self.processed = 0
        self.consecutive_errors = 0
        self.last_error = None
        self._last = {"settings": 0.0, "heartbeat": 0.0, "metrics": 0.0}
        self._apply_reader_settings()
        self.clear_work()
        self.gate.close(self.clock())  # start at 0

    # ---- settings -----------------------------------------------------------------------
    def _apply_reader_settings(self):
        s = self.settings
        r = self.reader
        if hasattr(r, "detector"):
            r.detector.score_threshold = s["recognition.det_threshold"]
        if hasattr(r, "crop_margin"):
            r.crop_margin = s["recognition.crop_margin"]
        if hasattr(r, "max_plates"):
            r.max_plates = s["recognition.max_plates"]

    def reload_settings(self):
        version, new = self.store.snapshot()
        if version == self.settings_version:
            return False
        self.settings_version, self.settings = version, new
        self.tracker.cfg = Config.from_settings(new)
        self._apply_reader_settings()
        log.info("settings reloaded (version %s)", version)
        return True

    # ---- file handling ------------------------------------------------------------------
    def pending_files(self):
        try:
            names = [n for n in os.listdir(self.paths.incoming) if n.endswith(".jpg")]
        except OSError:
            return []
        return [os.path.join(self.paths.incoming, n) for n in sorted(names)]

    def _rel(self, path):
        return os.path.relpath(path, self.paths.data)

    def take(self, path):
        """Move an image from incoming/ to work/ so it is processed exactly once."""
        dest = os.path.join(self.paths.work, os.path.basename(path))
        os.rename(path, dest)
        return dest

    def clear_work(self):
        """Images left in work/ by a crash belong to a passage that no longer exists."""
        for n in os.listdir(self.paths.work):
            self._remove(os.path.join(self.paths.work, n))

    def process_file(self, path):
        """Take one image from incoming/ and apply the resulting actions."""
        now = self.clock()
        ts = parse_frame_ts(path)
        if ts is None:
            ts = os.path.getmtime(path)
        path = self.take(path)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            log.warning("unreadable image removed: %s", path)
            self._remove(path)
            return []
        reads = self.reader.read(img)
        self.metrics.add_image(getattr(self.reader, "last_timings", {}), bool(reads))
        actions = self.tracker.feed(ImageResult(path, ts, build_reads(reads)), self.clock())
        self.apply(actions, now)
        self.processed += 1
        return actions

    def apply(self, actions, now=None):
        now = self.clock() if now is None else now
        for a in actions:
            if isinstance(a, Delete):
                self._remove(a.path)
            elif isinstance(a, Decide):
                self._decide(a)
            elif isinstance(a, Fail):
                self._fail(a)

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)
        except OSError:
            pass

    def _decide(self, d):
        now = self.clock()
        row = repo.lookup_plate(self.conn, d.text)
        if row is None:
            decision, reason, plate_id = 0, "unknown", None
        elif row["status"] == "allowed":
            decision, reason, plate_id = 1, "allowed", row["id"]
        else:
            decision, reason, plate_id = 0, "blocked", row["id"]
        det_model, ocr_model = getattr(self.reader, "model_names", ("", ""))
        event_id = repo.insert_event(
            self.conn, ts=d.image.ts, source="camera", plate_text=d.text, country=d.country,
            country_prob=d.country_prob, ocr_conf=d.best.conf, votes=d.votes, decision=decision,
            reason=reason, plate_id=plate_id, latency_ms=max(0.0, (now - d.passage_start) * 1000.0),
            detector_model=det_model, ocr_model=ocr_model)
        if decision == 1:
            self.gate.open(event_id, self.settings["gate.open_seconds"], now)
        else:
            self.gate.close(now, event_id)  # a refusal always shows 0 (fail-safe)
        thumb = self._save_event_crop(event_id, d.image.ts, d.best.crop)
        if thumb:
            repo.set_event_thumb(self.conn, event_id, thumb)
        self.metrics.decisions += 1
        log.info("decision %d for %s (%s, %s %.2f, votes %d/%d, %.0f ms)", decision, d.text, reason,
                 d.country, d.country_prob, d.votes, d.total_valid, (now - d.passage_start) * 1000.0)
        return event_id

    def _save_event_crop(self, event_id, ts, crop):
        if crop is None:
            return None
        day = time.strftime("%Y/%m/%d", time.localtime(ts))
        d = os.path.join(self.paths.events, day)
        if not os.path.isdir(d):
            os.makedirs(d)
        path = os.path.join(d, "%d.jpg" % event_id)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        atomic.write_bytes(path, buf.tobytes())
        return self._rel(path)

    def _fail(self, f):
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(f.image.ts))
        guess = plates.normalize(f.guess) or "none"
        base = "FAIL_%s_%s_%s" % (f.reason, stamp, guess)
        dest = os.path.join(self.paths.failed, base + ".jpg")
        n = 2
        while os.path.exists(dest):
            dest = os.path.join(self.paths.failed, "%s_%d.jpg" % (base, n))
            n += 1
        stem = dest[:-4]
        try:
            os.rename(f.image.path, dest)
        except OSError as exc:
            log.warning("cannot archive failure %s: %s", f.image.path, exc)
            return None
        best = f.image.best_read
        crop_path = None
        if best is not None and best.crop is not None:
            ok, buf = cv2.imencode(".jpg", best.crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                crop_path = stem + "_crop.jpg"
                atomic.write_bytes(crop_path, buf.tobytes())
        meta = {"reason": f.reason, "capture_ts": f.image.ts, "guess": f.guess, "guess_country": f.guess_country,
                "best": best.as_dict() if best else None,
                "reads": [dict(r.as_dict(), ts=ts) for ts, r in f.reads],
                "models": list(getattr(self.reader, "model_names", ("", ""))),
                "thresholds": {"min_ocr_conf": self.settings["recognition.min_ocr_conf"],
                               "votes_k": self.settings["recognition.votes_k"],
                               "consensus": self.settings["recognition.consensus"]}}
        atomic.write_json(stem + ".json", meta)
        fid = repo.insert_failure(self.conn, f.image.ts, f.reason, self._rel(dest),
                                  self._rel(crop_path) if crop_path else None, meta, f.guess, f.guess_country)
        self.metrics.failures += 1
        log.info("failure %s archived as %s", f.reason, os.path.basename(dest))
        return fid

    # ---- test jobs (dashboard "Test image") ----------------------------------------------
    def process_jobs(self, limit=1):
        """Run pending test jobs. One image, no voting; never touches the gate."""
        rows = repo.pending_test_jobs(self.conn, limit)
        for row in rows:
            try:
                status, result = self.run_test_job(row)
            except Exception as exc:
                log.exception("test job %s failed", row["id"])
                status, result = "error", {"error": "%s: %s" % (type(exc).__name__, exc)}
            repo.finish_test_job(self.conn, row["id"], status, result)
        return len(rows)

    def run_test_job(self, row):
        img = cv2.imread(os.path.join(self.paths.data, row["image_path"]), cv2.IMREAD_COLOR)
        if img is None:
            return "error", {"error": "unreadable image"}
        reads = build_reads(self.reader.read(img))
        timings = dict(getattr(self.reader, "last_timings", {}))
        min_conf = self.settings["recognition.min_ocr_conf"]
        good = [r for r in reads if r.text_ok and r.conf >= min_conf]
        result = {"width": img.shape[1], "height": img.shape[0], "timings": timings,
                  "reads": [r.as_dict() for r in reads], "min_conf": min_conf,
                  "votes_k": self.settings["recognition.votes_k"], "best": None,
                  "decision": None, "reason": None, "event_id": None}
        if not good:
            result["reason"] = ("noplate" if not reads else
                                "invalid_text" if not any(r.text_ok for r in reads) else "low_confidence")
            return "done", result
        best = max(good, key=lambda r: r.score)
        result["best"] = reads.index(best)
        row_p = repo.lookup_plate(self.conn, best.text)
        if row_p is None:
            decision, reason, plate_id = 0, "unknown", None
        elif row_p["status"] == "allowed":
            decision, reason, plate_id = 1, "allowed", row_p["id"]
        else:
            decision, reason, plate_id = 0, "blocked", row_p["id"]
        det_model, ocr_model = getattr(self.reader, "model_names", ("", ""))
        now = self.clock()
        event_id = repo.insert_event(
            self.conn, ts=now, source="test", plate_text=best.text, country=best.country,
            country_prob=best.country_prob, ocr_conf=best.conf, votes=1, decision=decision, reason=reason,
            plate_id=plate_id, latency_ms=timings.get("total_ms"), detector_model=det_model, ocr_model=ocr_model)
        thumb = self._save_event_crop(event_id, now, best.crop)
        if thumb:
            repo.set_event_thumb(self.conn, event_id, thumb)
        result.update(decision=decision, reason=reason, event_id=event_id)
        log.info("test job %d: %s -> %d (%s)", row["id"], best.text, decision, reason)
        return "done", result

    # ---- loop -----------------------------------------------------------------------------
    def _capture_dropped(self):
        st = atomic.read_json(self.paths.capture_status)
        if not st:
            return None
        return st.get("dropped_backlog", 0) + st.get("dropped_disk", 0) + st.get("dropped_error", 0)

    def housekeeping(self, force=False):
        now = self.clock()
        # Close a passage by time only when nothing is waiting: with a backlog, the gap is
        # judged on capture times by feed() (processing lag must not split passages).
        if self.tracker.passage is not None and not self.pending_files():
            self.apply(self.tracker.tick(now), now)
        self.gate.tick(now)
        mono = time.monotonic()
        if force or mono - self._last["settings"] >= SETTINGS_EVERY_S:
            self._last["settings"] = mono
            try:
                self.reload_settings()
            except Exception as exc:
                log.warning("settings reload failed: %s", exc)
        if force or mono - self._last["metrics"] >= METRICS_EVERY_S:
            self._last["metrics"] = mono
            self.metrics.roll(now, self.conn, self._capture_dropped())
        if force or mono - self._last["heartbeat"] >= HEARTBEAT_EVERY_S:
            self._last["heartbeat"] = mono
            repo.heartbeat(self.conn, "recognizer", self.status())
        self.notifier.watchdog()

    def status(self):
        return {"backends": list(getattr(self.reader, "backend_names", ())),
                "warnings": list(getattr(self.reader, "warnings", [])),
                "models": list(getattr(self.reader, "model_names", ())),
                "processed": self.processed, "pending": len(self.pending_files()),
                "passage_open": self.tracker.passage is not None,
                "gate": self.gate.state, "last_error": self.last_error}

    def poll_once(self, max_files=10):
        """Process up to max_files pending images; returns how many were processed."""
        n = self.process_jobs()  # a person is waiting for these: before the camera backlog
        for path in self.pending_files()[:max_files]:
            try:
                self.process_file(path)
                self.consecutive_errors = 0
            except Exception as exc:
                self.consecutive_errors += 1
                self.last_error = "%s: %s" % (type(exc).__name__, exc)
                log.exception("error processing %s", path)
                self.gate.close(self.clock())
                self._remove(path)  # never retry a poison image forever
                self._remove(os.path.join(self.paths.work, os.path.basename(path)))
                if self.consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    raise
            n += 1
            self.housekeeping()
        self.housekeeping()
        return n

    def run(self, duration=None):
        t_end = None if duration is None else time.monotonic() + duration
        self.notifier.ready("running")
        try:
            while not self.stop_requested and (t_end is None or time.monotonic() < t_end):
                if self.poll_once() == 0:
                    time.sleep(0.05)
        finally:
            self.apply(self.tracker.flush())
            self.gate.close(self.clock())
            self.housekeeping(force=True)
            self.notifier.stopping()

    def request_stop(self, *_):
        self.stop_requested = True
