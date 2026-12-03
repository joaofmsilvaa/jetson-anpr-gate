"""Gate output (docs/DESIGN.md 7.3): the single 0/1 signal.

`GateOutput` is the interface a future GPIO/relay adapter implements. The current
implementation stores the state in SQLite (read by the dashboard) and mirrors it to
/dev/shm/anpr/gate.json. The stored `until` makes the signal fail-safe: readers treat the
gate as 0 once `until` has passed, even if the recognizer died while it was open.
"""
import logging

from anpr.common import atomic
from anpr.storage import repo

log = logging.getLogger(__name__)


class GateOutput(object):
    def open(self, event_id, seconds, now):
        raise NotImplementedError

    def close(self, now, event_id=None):
        raise NotImplementedError

    def tick(self, now):
        """Called often; closes the gate when the open time has passed."""


class DbShmGate(GateOutput):
    def __init__(self, conn, shm_path):
        self.conn, self.shm_path = conn, shm_path
        self.state, self.until, self.event_id = 0, None, None

    def _write(self, state, since, until, event_id):
        self.state, self.until, self.event_id = state, until, event_id
        repo.set_gate(self.conn, state, since, until, event_id)
        try:
            atomic.write_json(self.shm_path, {"state": state, "since": since, "until": until,
                                              "event_id": event_id})
        except (IOError, OSError) as exc:
            log.warning("gate mirror write failed: %s", exc)

    def open(self, event_id, seconds, now):
        self._write(1, now, now + float(seconds), event_id)
        log.info("gate 1 (event %s) for %.1f s", event_id, seconds)

    def close(self, now, event_id=None):
        if self.state != 0 or event_id is not None:
            self._write(0, now, None, event_id if event_id is not None else self.event_id)
            log.info("gate 0%s", " (event %s)" % event_id if event_id is not None else "")

    def tick(self, now):
        if self.state == 1 and self.until is not None and now >= self.until:
            self.close(now)
