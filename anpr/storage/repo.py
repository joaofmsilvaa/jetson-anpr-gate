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


def recent_events(conn, limit=10, source=None):
    if source:
        return conn.execute("SELECT * FROM events WHERE source = ? ORDER BY ts DESC, id DESC LIMIT ?",
                            (source, limit)).fetchall()
    return conn.execute("SELECT * FROM events ORDER BY ts DESC, id DESC LIMIT ?", (limit,)).fetchall()


def list_events(conn, ts_from=None, ts_to=None, plate=None, decision=None, source=None, limit=50, offset=0):
    """Filtered, newest first. plate matches anywhere in the text. Returns (rows, total)."""
    where, args = [], []
    if ts_from is not None:
        where.append("ts >= ?"); args.append(ts_from)
    if ts_to is not None:
        where.append("ts < ?"); args.append(ts_to)
    if plate:
        where.append("plate_text LIKE ?"); args.append("%" + plate.replace("%", "").replace("_", "") + "%")
    if decision in (0, 1):
        where.append("decision = ?"); args.append(decision)
    if source in ("camera", "test"):
        where.append("source = ?"); args.append(source)
    w = (" WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute("SELECT COUNT(*) FROM events" + w, args).fetchone()[0]
    rows = conn.execute("SELECT * FROM events" + w + " ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
                        args + [limit, offset]).fetchall()
    return rows, total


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


# ---- users -------------------------------------------------------------------------------

def create_user(conn, username, password_hash, role, must_change_password=False):
    cur = conn.execute(
        "INSERT INTO users (username, password_hash, role, active, must_change_password, created_at)"
        " VALUES (?, ?, ?, 1, ?, ?)", (username, password_hash, role, int(bool(must_change_password)), _now()))
    return cur.lastrowid


def get_user(conn, user_id):
    return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def get_user_by_name(conn, username):
    return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def set_password(conn, user_id, password_hash, must_change=False):
    conn.execute("UPDATE users SET password_hash = ?, must_change_password = ? WHERE id = ?",
                 (password_hash, int(bool(must_change)), user_id))


def touch_login(conn, user_id):
    conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (_now(), user_id))


# ---- plates (dashboard) ------------------------------------------------------------------------

def list_plates(conn, query="", status=None, limit=50, offset=0):
    where, args = [], []
    if query:
        where.append("(plate_text LIKE ? OR owner_name LIKE ? OR notes LIKE ?)")
        like = "%" + query.replace("%", "").replace("_", "") + "%"
        args += [like, like, like]
    if status in ("allowed", "blocked"):
        where.append("status = ?")
        args.append(status)
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute("SELECT COUNT(*) FROM plates" + sql_where, args).fetchone()[0]
    rows = conn.execute("SELECT * FROM plates" + sql_where + " ORDER BY plate_text LIMIT ? OFFSET ?",
                        args + [limit, offset]).fetchall()
    return rows, total


def get_plate(conn, plate_id):
    return conn.execute("SELECT * FROM plates WHERE id = ?", (plate_id,)).fetchone()


def update_plate(conn, plate_id, text, status, country=None, owner_name=None, notes=None):
    conn.execute("UPDATE plates SET plate_text = ?, status = ?, country = ?, owner_name = ?, notes = ?,"
                 " updated_at = ? WHERE id = ?", (text, status, country, owner_name, notes, _now(), plate_id))


def delete_plate(conn, plate_id):
    conn.execute("DELETE FROM plates WHERE id = ?", (plate_id,))


def get_event(conn, event_id):
    return conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()


# ---- audit -------------------------------------------------------------------------------------

def audit(conn, user_id, action, details=None):
    conn.execute("INSERT INTO audit_log (ts, user_id, action, details_json) VALUES (?, ?, ?, ?)",
                 (_now(), user_id, action, json.dumps(details or {}, sort_keys=True)))


# ---- failures review / dataset --------------------------------------------------------------

def count_pending_failures(conn):
    return conn.execute("SELECT COUNT(*) FROM failures WHERE status = 'pending'").fetchone()[0]


def pending_failures(conn, limit=200):
    return conn.execute("SELECT * FROM failures WHERE status = 'pending' ORDER BY ts, id LIMIT ?",
                        (limit,)).fetchall()


def get_failure(conn, failure_id):
    return conn.execute("SELECT * FROM failures WHERE id = ?", (failure_id,)).fetchone()


def neighbour_failures(conn, failure):
    """(previous_id, next_id) among pending failures, in queue order (ts, id)."""
    prev = conn.execute("SELECT id FROM failures WHERE status = 'pending' AND (ts < ? OR (ts = ? AND id < ?))"
                        " ORDER BY ts DESC, id DESC LIMIT 1", (failure["ts"], failure["ts"], failure["id"])).fetchone()
    nxt = conn.execute("SELECT id FROM failures WHERE status = 'pending' AND (ts > ? OR (ts = ? AND id > ?))"
                       " ORDER BY ts, id LIMIT 1", (failure["ts"], failure["ts"], failure["id"])).fetchone()
    return (prev[0] if prev else None), (nxt[0] if nxt else None)


def set_failure_status(conn, failure_id, status, user_id):
    conn.execute("UPDATE failures SET status = ?, reviewed_by = ?, reviewed_at = ?, image_path = NULL,"
                 " crop_path = NULL WHERE id = ?", (status, user_id, _now(), failure_id))


def add_dataset_item(conn, crop_path, plate_text, country, failure_id, user_id):
    cur = conn.execute("INSERT INTO dataset_items (crop_path, plate_text, country, failure_id, created_at, created_by)"
                       " VALUES (?, ?, ?, ?, ?, ?)", (crop_path, plate_text, country, failure_id, _now(), user_id))
    return cur.lastrowid


# ---- test jobs ("Test image") -------------------------------------------------------------------

def create_test_job(conn, image_path, user_id):
    cur = conn.execute("INSERT INTO test_jobs (ts, user_id, image_path) VALUES (?, ?, ?)",
                       (_now(), user_id, image_path))
    return cur.lastrowid


def get_test_job(conn, job_id):
    return conn.execute("SELECT * FROM test_jobs WHERE id = ?", (job_id,)).fetchone()


def pending_test_jobs(conn, limit=1):
    return conn.execute("SELECT * FROM test_jobs WHERE status = 'pending' ORDER BY id LIMIT ?", (limit,)).fetchall()


def finish_test_job(conn, job_id, status, result):
    conn.execute("UPDATE test_jobs SET status = ?, result_json = ? WHERE id = ?",
                 (status, json.dumps(result, sort_keys=True), job_id))


def metrics_since(conn, minute_from):
    return conn.execute("SELECT * FROM metrics WHERE minute >= ? ORDER BY minute", (minute_from,)).fetchall()


# ---- users (admin) -----------------------------------------------------------------------------

def list_users(conn):
    return conn.execute("SELECT * FROM users ORDER BY username COLLATE NOCASE").fetchall()


def count_active_admins(conn):
    return conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1").fetchone()[0]


def set_user_role(conn, user_id, role):
    conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def set_user_active(conn, user_id, active):
    conn.execute("UPDATE users SET active = ? WHERE id = ?", (int(bool(active)), user_id))


# ---- settings (admin) --------------------------------------------------------------------------

def save_settings(conn, values, user_id=None):
    """Store several overrides at once (one version bump). values: key -> already coerced value;
    a value of None removes the override (back to the default)."""
    now = _now()
    with transaction(conn):
        for key, value in values.items():
            if value is None:
                conn.execute("DELETE FROM settings WHERE key = ?", (key,))
            else:
                conn.execute("INSERT OR REPLACE INTO settings (key, value_json, updated_at, updated_by)"
                             " VALUES (?, ?, ?, ?)", (key, json.dumps(value), now, user_id))
        conn.execute("UPDATE settings_version SET version = version + 1 WHERE id = 1")


# ---- audit (admin) -----------------------------------------------------------------------------

def list_audit(conn, action=None, user_id=None, limit=50, offset=0):
    where, args = [], []
    if action:
        where.append("a.action = ?"); args.append(action)
    if user_id:
        where.append("a.user_id = ?"); args.append(user_id)
    w = (" WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute("SELECT COUNT(*) FROM audit_log a" + w, args).fetchone()[0]
    rows = conn.execute("SELECT a.*, u.username FROM audit_log a LEFT JOIN users u ON u.id = a.user_id" + w +
                        " ORDER BY a.ts DESC, a.id DESC LIMIT ? OFFSET ?", args + [limit, offset]).fetchall()
    return rows, total


def audit_actions(conn):
    return [r[0] for r in conn.execute("SELECT DISTINCT action FROM audit_log ORDER BY action")]


# ---- dataset (admin) ---------------------------------------------------------------------------

def dataset_counts(conn):
    """[(country or None, count)] most frequent first."""
    return conn.execute("SELECT country, COUNT(*) AS n FROM dataset_items GROUP BY country"
                        " ORDER BY n DESC, country").fetchall()


def dataset_rows(conn):
    return conn.execute("SELECT * FROM dataset_items ORDER BY id").fetchall()
