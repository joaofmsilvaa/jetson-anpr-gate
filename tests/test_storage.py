"""SQLite schema, migrations, settings store, gate state; SQL compatibility with SQLite 3.22."""
import os
import re
import sqlite3
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr.common.settings import DEFAULTS  # noqa: E402
from anpr.storage import db, repo  # noqa: E402

FORBIDDEN = [
    (re.compile(r"ON\s+CONFLICT[^;]*DO\s+(UPDATE|NOTHING)", re.I), "UPSERT needs SQLite 3.24"),
    (re.compile(r"\bRETURNING\b", re.I), "RETURNING needs SQLite 3.35"),
    (re.compile(r"\bOVER\s*\(", re.I), "window functions need SQLite 3.25"),
    (re.compile(r"DROP\s+COLUMN", re.I), "DROP COLUMN needs SQLite 3.35"),
    (re.compile(r"RENAME\s+COLUMN", re.I), "RENAME COLUMN needs SQLite 3.25"),
]


@pytest.fixture
def conn(tmp_path):
    return db.connect(str(tmp_path / "anpr.db"))


def test_runtime_sqlite_is_the_nano_one():
    # the real target; if this fails we are not on the Nano and the grep below matters more
    assert sqlite3.sqlite_version_info >= (3, 22, 0)


def test_no_sql_beyond_sqlite_3_22_in_code():
    bad = []
    for base, _, files in os.walk(os.path.join(ROOT, "anpr")):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(base, f)
            with open(path) as fh:
                text = fh.read()
            for rx, why in FORBIDDEN:
                for m in rx.finditer(text):
                    bad.append("%s: %r (%s)" % (os.path.relpath(path, ROOT), m.group(0), why))
    assert not bad, "\n".join(bad)


def test_migrations_create_schema_and_are_idempotent(tmp_path):
    path = str(tmp_path / "a.db")
    c1 = db.connect(path)
    assert c1.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
    assert c1.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    tables = set(r[0] for r in c1.execute("SELECT name FROM sqlite_master WHERE type='table'"))
    for t in ("users", "plates", "events", "failures", "dataset_items", "settings", "gate_state", "heartbeats",
              "metrics", "audit_log", "test_jobs", "settings_version"):
        assert t in tables
    c2 = db.connect(path)  # second service opening the same db
    assert c2.execute("SELECT COUNT(*) FROM gate_state").fetchone()[0] == 1


def test_plate_lookup_is_exact(conn):
    repo.add_plate(conn, "KOO990", "allowed", "LT")
    repo.add_plate(conn, "GMZ396", "blocked")
    assert repo.lookup_plate(conn, "KOO990")["status"] == "allowed"
    assert repo.lookup_plate(conn, "GMZ396")["status"] == "blocked"
    assert repo.lookup_plate(conn, "KOO99") is None
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_plate(conn, "KOO990", "blocked")
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_plate(conn, "XYZ111", "maybe")


def test_gate_is_fail_safe_after_until(conn):
    repo.set_gate(conn, 1, 100.0, 105.0, 7)
    assert repo.get_gate(conn, now=102.0)["state"] == 1
    g = repo.get_gate(conn, now=106.0)
    assert g["state"] == 0 and g["since"] == 105.0


def test_settings_store_versions(conn):
    store = repo.DbSettingsStore(conn)
    v0, s0 = store.snapshot()
    assert s0 == DEFAULTS
    repo.set_setting(conn, "recognition.votes_k", 4)
    v1, s1 = store.snapshot()
    assert v1 == v0 + 1 and s1["recognition.votes_k"] == 4
    with pytest.raises(ValueError):
        repo.set_setting(conn, "recognition.noplate_enabled", "maybe")
    repo.reset_setting(conn, "recognition.votes_k")
    assert store.snapshot()[1]["recognition.votes_k"] == DEFAULTS["recognition.votes_k"]


def test_heartbeat_replaces_row(conn):
    repo.heartbeat(conn, "capture", {"fps": 30}, ts=1.0)
    repo.heartbeat(conn, "capture", {"fps": 29}, ts=2.0)
    hb = repo.heartbeats(conn)
    assert hb["capture"] == {"ts": 2.0, "info": {"fps": 29}}
