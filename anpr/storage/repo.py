"""Small data-access functions over the schema in storage/db.py."""
import json
import time

from anpr.common import settings as settings_mod
from anpr.storage.db import connect, transaction


def _now():
    return time.time()


# ---- plates ------------------------------------------------------------------------------

def lookup_plate(conn, text):
    return conn.execute("SELECT * FROM plates WHERE plate_text = ?", (text,)).fetchone()


def add_plate(conn, text, status, country=None, owner_name=None, notes=None, created_by=None):
    now = _now()
    cur = conn.execute(
        "INSERT INTO plates (plate_text, country, owner_name, notes, status, created_at, updated_at, created_by)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (text, country, owner_name, notes, status, now, now, created_by))
    return cur.lastrowid


# ---- events / failures ------------------------------------------------------------------------

EVENT_FIELDS = ("ts", "source", "plate_text", "country", "country_prob", "ocr_conf", "votes", "decision",
                "reason", "plate_id", "thumb_path", "latency_ms", "detector_model", "ocr_model")


def insert_event(conn, **fields):
    cols = [k for k in EVENT_FIELDS if k in fields]
    cur = conn.execute("INSERT INTO events (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                       [fields[k] for k in cols])
    return cur.lastrowid


def set_event_thumb(conn, event_id, thumb_path):
    conn.execute("UPDATE events SET thumb_path = ? WHERE id = ?", (thumb_path, event_id))


def recent_events(conn, limit=10):
    return conn.execute("SELECT * FROM events ORDER BY ts DESC, id DESC LIMIT ?", (limit,)).fetchall()


def insert_failure(conn, ts, reason, image_path, crop_path, meta, best_guess, guess_country):
    cur = conn.execute(
        "INSERT INTO failures (ts, reason, image_path, crop_path, meta_json, best_guess, guess_country)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (ts, reason, image_path, crop_path, json.dumps(meta, sort_keys=True), best_guess, guess_country))
    return cur.lastrowid


# ---- gate --------------------------------------------------------------------------------

def set_gate(conn, state, since, until=None, event_id=None):
    conn.execute("UPDATE gate_state SET state = ?, since = ?, until = ?, event_id = ? WHERE id = 1",
                 (int(state), since, until, event_id))


def get_gate(conn, now=None):
    """Effective gate state: 1 only while `until` is in the future (fail-safe if nobody closes it)."""
    now = _now() if now is None else now
    row = conn.execute("SELECT state, since, until, event_id FROM gate_state WHERE id = 1").fetchone()
    state = 1 if row["state"] == 1 and row["until"] is not None and row["until"] > now else 0
    return {"state": state, "since": row["since"] if state == row["state"] else row["until"],
            "until": row["until"] if state else None, "event_id": row["event_id"]}


# ---- heartbeats / metrics -------------------------------------------------------------------

def heartbeat(conn, service, info=None, ts=None):
    conn.execute("INSERT OR REPLACE INTO heartbeats (service, ts, info_json) VALUES (?, ?, ?)",
                 (service, _now() if ts is None else ts, json.dumps(info or {}, sort_keys=True)))


def heartbeats(conn):
    out = {}
    for row in conn.execute("SELECT service, ts, info_json FROM heartbeats"):
        out[row["service"]] = {"ts": row["ts"], "info": json.loads(row["info_json"] or "{}")}
    return out


METRIC_FIELDS = ("images", "detections", "det_ms_avg", "det_ms_p95", "ocr_ms_avg", "ocr_ms_p95",
                 "total_ms_avg", "total_ms_p95", "decisions", "failures", "dropped")


def put_metrics(conn, minute, values):
    cols = ["minute"] + [k for k in METRIC_FIELDS if k in values]
    conn.execute("INSERT OR REPLACE INTO metrics (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                 [minute] + [values[k] for k in cols[1:]])


# ---- settings ----------------------------------------------------------------------------

def settings_version(conn):
    return conn.execute("SELECT version FROM settings_version WHERE id = 1").fetchone()[0]


def settings_overrides(conn):
    out = {}
    for row in conn.execute("SELECT key, value_json FROM settings"):
        try:
            out[row["key"]] = json.loads(row["value_json"])
        except ValueError:
            pass
    return out


def set_setting(conn, key, value, user_id=None):
    value = settings_mod.coerce(key, value)  # raises on invalid values
    with transaction(conn):
        conn.execute("INSERT OR REPLACE INTO settings (key, value_json, updated_at, updated_by) VALUES (?, ?, ?, ?)",
                     (key, json.dumps(value), _now(), user_id))
        conn.execute("UPDATE settings_version SET version = version + 1 WHERE id = 1")


def reset_setting(conn, key):
    with transaction(conn):
        conn.execute("DELETE FROM settings WHERE key = ?", (key,))
        conn.execute("UPDATE settings_version SET version = version + 1 WHERE id = 1")


class DbSettingsStore(object):
    """Settings source backed by the `settings` table (cheap version check before reading)."""

    def __init__(self, db_path_or_conn):
        self.conn = connect(db_path_or_conn) if isinstance(db_path_or_conn, str) else db_path_or_conn

    def snapshot(self):
        version = settings_version(self.conn)
        return version, settings_mod.merged(settings_overrides(self.conn))
