"""SQLite storage: connection setup and schema migrations (docs/DESIGN.md 7.5).

SQLite on the Nano is 3.22, older than several popular SQL features (upsert, clauses that give back
inserted rows, window functions, dropping columns). tests/test_storage.py lists them and fails if
any appears in the code; use INSERT OR REPLACE and lastrowid instead.

Timestamps are REAL epoch seconds. One writer per table where possible:
recognizer -> events, failures, gate_state, metrics; web -> users, plates, settings,
dataset_items, audit_log; every service -> its own heartbeats row.
"""
import contextlib
import os
import sqlite3

MIGRATIONS = [
    # 1: initial schema
    """
    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('admin', 'operator')),
        active INTEGER NOT NULL DEFAULT 1,
        must_change_password INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        last_login_at REAL
    );
    CREATE TABLE plates (
        id INTEGER PRIMARY KEY,
        plate_text TEXT NOT NULL UNIQUE,
        country TEXT,
        owner_name TEXT,
        notes TEXT,
        status TEXT NOT NULL CHECK (status IN ('allowed', 'blocked')),
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        created_by INTEGER REFERENCES users(id)
    );
    CREATE TABLE events (
        id INTEGER PRIMARY KEY,
        ts REAL NOT NULL,
        source TEXT NOT NULL CHECK (source IN ('camera', 'test')),
        plate_text TEXT,
        country TEXT,
        country_prob REAL,
        ocr_conf REAL,
        votes INTEGER,
        decision INTEGER NOT NULL CHECK (decision IN (0, 1)),
        reason TEXT NOT NULL,
        plate_id INTEGER,
        thumb_path TEXT,
        latency_ms REAL,
        detector_model TEXT,
        ocr_model TEXT
    );
    CREATE INDEX events_ts ON events(ts);
    CREATE INDEX events_plate ON events(plate_text);
    CREATE TABLE failures (
        id INTEGER PRIMARY KEY,
        ts REAL NOT NULL,
        reason TEXT NOT NULL,
        image_path TEXT,
        crop_path TEXT,
        meta_json TEXT,
        best_guess TEXT,
        guess_country TEXT,
        status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'labeled', 'discarded')),
        reviewed_by INTEGER REFERENCES users(id),
        reviewed_at REAL
    );
    CREATE INDEX failures_status ON failures(status, ts);
    CREATE TABLE dataset_items (
        id INTEGER PRIMARY KEY,
        crop_path TEXT NOT NULL,
        plate_text TEXT NOT NULL,
        country TEXT,
        failure_id INTEGER,
        created_at REAL NOT NULL,
        created_by INTEGER REFERENCES users(id)
    );
    CREATE TABLE settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at REAL NOT NULL,
        updated_by INTEGER
    );
    CREATE TABLE settings_version (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        version INTEGER NOT NULL
    );
    INSERT INTO settings_version (id, version) VALUES (1, 0);
    CREATE TABLE gate_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        state INTEGER NOT NULL CHECK (state IN (0, 1)),
        since REAL NOT NULL,
        until REAL,
        event_id INTEGER
    );
    INSERT INTO gate_state (id, state, since) VALUES (1, 0, 0);
    CREATE TABLE heartbeats (
        service TEXT PRIMARY KEY,
        ts REAL NOT NULL,
        info_json TEXT
    );
    CREATE TABLE metrics (
        minute INTEGER PRIMARY KEY,
        images INTEGER NOT NULL DEFAULT 0,
        detections INTEGER NOT NULL DEFAULT 0,
        det_ms_avg REAL, det_ms_p95 REAL,
        ocr_ms_avg REAL, ocr_ms_p95 REAL,
        total_ms_avg REAL, total_ms_p95 REAL,
        decisions INTEGER NOT NULL DEFAULT 0,
        failures INTEGER NOT NULL DEFAULT 0,
        dropped INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY,
        ts REAL NOT NULL,
        user_id INTEGER,
        action TEXT NOT NULL,
        details_json TEXT
    );
    CREATE INDEX audit_ts ON audit_log(ts);
    CREATE TABLE test_jobs (
        id INTEGER PRIMARY KEY,
        ts REAL NOT NULL,
        user_id INTEGER,
        image_path TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'error')),
        result_json TEXT
    );
    """,
]

SCHEMA_VERSION = len(MIGRATIONS)


def connect(path, timeout=5.0):
    """Open the database (creating directories), WAL mode, busy timeout, migrations applied."""
    d = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(d):
        os.makedirs(d)
    conn = sqlite3.connect(path, timeout=timeout, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = %d" % int(timeout * 1000))
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    migrate(conn)
    return conn


@contextlib.contextmanager
def transaction(conn):
    """BEGIN IMMEDIATE ... COMMIT (ROLLBACK on error). Connections are in autocommit mode."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def migrate(conn):
    """Apply pending migrations; safe when several services start at once."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current >= SCHEMA_VERSION:
        return current
    with transaction(conn):
        current = conn.execute("PRAGMA user_version").fetchone()[0]  # re-check under the lock
        for version in range(current, SCHEMA_VERSION):
            for stmt in _split(MIGRATIONS[version]):
                conn.execute(stmt)
            conn.execute("PRAGMA user_version = %d" % (version + 1))
    return SCHEMA_VERSION


def _split(script):
    """Split a migration script into statements (no ';' inside our literals)."""
    return [s.strip() for s in script.split(";") if s.strip()]
