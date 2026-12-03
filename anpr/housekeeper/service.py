"""anpr-housekeeper: disk budget and clean-up (docs/DESIGN.md 7.8). Runs once per timer tick.

Order of work (each step is safe to repeat; nothing in dataset/ is ever removed):
  1. orphans: incoming/ images older than storage.orphan_minutes (too old to decide anyway),
     jobs/ test images older than max(orphan, 60) minutes, stale *.tmp files
  2. events/ retention: plate photos older than storage.events_keep_days (event rows are kept)
  3. failed/ quota: oldest pending failures removed (status 'discarded', no reviewer) above
     storage.failed_quota_gb
  4. image budget: events/ + failed/ + jobs/ + dataset/ above storage.images_budget_gb ->
     oldest event photos, then oldest pending failures (dataset/ is human work: only counted)
  5. database: metrics older than 30 days, test jobs older than 7 days; weekly VACUUM
"""
import logging
import os
import time

from anpr.storage import repo

log = logging.getLogger(__name__)

GB = 1024.0 ** 3
JOB_MIN_KEEP_S = 3600
METRICS_KEEP_S = 30 * 86400
TEST_JOBS_KEEP_S = 7 * 86400
VACUUM_EVERY_S = 7 * 86400
TMP_MAX_AGE_S = 3600


def _size(path):
    try:
        return os.lstat(path).st_size
    except OSError:
        return 0


def _remove(path):
    try:
        size = os.lstat(path).st_size
        os.remove(path)
        return size
    except OSError:
        return 0


def dir_bytes(path):
    total = 0
    for root, _dirs, names in os.walk(path):
        for n in names:
            total += _size(os.path.join(root, n))
    return total


def _remove_empty_dirs(top):
    for root, dirs, names in os.walk(top, topdown=False):
        if root != top and not dirs and not names:
            try:
                os.rmdir(root)
            except OSError:
                pass


class Housekeeper(object):
    def __init__(self, paths, conn, settings, clock=time.time):
        self.paths, self.conn, self.s, self.clock = paths, conn, settings, clock
        self.report = {"orphans": 0, "events_expired": 0, "failed_quota": 0, "budget_events": 0,
                       "budget_failed": 0, "freed_bytes": 0, "vacuum": False}

    # ---- helpers ---------------------------------------------------------------------------
    def _failure_files(self, row):
        out = []
        for rel in (row["image_path"], row["crop_path"]):
            if rel:
                out.append(os.path.join(self.paths.data, rel))
        if row["image_path"]:
            out.append(os.path.join(self.paths.data, row["image_path"])[:-4] + ".json")
        return out

    def _drop_failure(self, row):
        freed = sum(_remove(f) for f in self._failure_files(row))
        repo.set_failure_status(self.conn, row["id"], "discarded", None)
        self.report["freed_bytes"] += freed
        return freed

    def _drop_event_photo(self, row):
        freed = _remove(os.path.join(self.paths.data, row["thumb_path"]))
        self.conn.execute("UPDATE events SET thumb_path = NULL WHERE id = ?", (row["id"],))
        self.report["freed_bytes"] += freed
        return freed

    # ---- steps -----------------------------------------------------------------------------
    def orphans(self, now):
        limit = self.s["storage.orphan_minutes"] * 60.0
        rules = [(self.paths.incoming, limit), (self.paths.jobs, max(limit, JOB_MIN_KEEP_S))]
        for d, max_age in rules:
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for n in names:
                p = os.path.join(d, n)
                try:
                    age = now - os.path.getmtime(p)
                except OSError:
                    continue
                if age > max_age or (n.endswith(".tmp") and age > min(max_age, TMP_MAX_AGE_S)):
                    self.report["freed_bytes"] += _remove(p)
                    self.report["orphans"] += 1
        # stray temporary files elsewhere (interrupted atomic writes)
        for d in (self.paths.failed, self.paths.events, self.paths.dataset_images):
            for root, _dirs, names in os.walk(d):
                for n in names:
                    p = os.path.join(root, n)
                    if n.endswith(".tmp") and now - os.path.getmtime(p) > TMP_MAX_AGE_S:
                        self.report["freed_bytes"] += _remove(p)
                        self.report["orphans"] += 1

    def events_retention(self, now):
        cutoff = now - self.s["storage.events_keep_days"] * 86400.0
        rows = self.conn.execute("SELECT id, thumb_path FROM events WHERE ts < ? AND thumb_path IS NOT NULL",
                                 (cutoff,)).fetchall()
        for row in rows:
            self._drop_event_photo(row)
        self.report["events_expired"] += len(rows)
        _remove_empty_dirs(self.paths.events)

    def failed_quota(self):
        quota = self.s["storage.failed_quota_gb"] * GB
        used = dir_bytes(self.paths.failed)
        if used <= quota:
            return
        for row in repo.pending_failures(self.conn, 100000):
            if used <= quota:
                break
            used -= self._drop_failure(row)
            self.report["failed_quota"] += 1

    def image_budget(self):
        budget = self.s["storage.images_budget_gb"] * GB
        used = sum(dir_bytes(os.path.join(self.paths.data, d)) for d in ("events", "failed", "jobs", "dataset"))
        if used <= budget:
            return
        while used > budget:
            rows = self.conn.execute("SELECT id, thumb_path FROM events WHERE thumb_path IS NOT NULL"
                                     " ORDER BY ts, id LIMIT 500").fetchall()
            if not rows:
                break
            for row in rows:
                used -= self._drop_event_photo(row)
                self.report["budget_events"] += 1
                if used <= budget:
                    break
        if used > budget:
            for row in repo.pending_failures(self.conn, 100000):
                if used <= budget:
                    break
                used -= self._drop_failure(row)
                self.report["budget_failed"] += 1
        _remove_empty_dirs(self.paths.events)

    def database(self, now):
        self.conn.execute("DELETE FROM metrics WHERE minute < ?", (now - METRICS_KEEP_S,))
        self.conn.execute("DELETE FROM test_jobs WHERE ts < ?", (now - TEST_JOBS_KEEP_S,))
        stamp = os.path.join(self.paths.data, ".last_vacuum")
        try:
            last = os.path.getmtime(stamp)
        except OSError:
            last = 0.0
        if now - last > VACUUM_EVERY_S:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.conn.execute("VACUUM")
            with open(stamp, "w") as fh:
                fh.write("%f\n" % now)
            self.report["vacuum"] = True

    def run(self):
        now = self.clock()
        self.orphans(now)
        self.events_retention(now)
        self.failed_quota()
        self.image_budget()
        self.database(now)
        r = self.report
        dropped = r["failed_quota"] + r["budget_failed"]
        if dropped or r["budget_events"]:
            repo.audit(self.conn, None, "housekeeper_removed",
                       {"failures": dropped, "event_photos": r["budget_events"] + r["events_expired"]})
        repo.heartbeat(self.conn, "housekeeper", dict(r, ts=now))
        log.info("housekeeping: %s", r)
        return r
