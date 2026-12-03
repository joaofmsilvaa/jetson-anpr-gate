"""Dashboard tests (Flask test client, temporary data dir)."""
import os
import re
import sys
import time

import pytest
from werkzeug.security import generate_password_hash

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr.common.paths import Paths  # noqa: E402
from anpr.storage import db, repo  # noqa: E402
from anpr.web.app import LOGIN_MAX_FAILS, create_app  # noqa: E402

PW = "correct-horse"


@pytest.fixture
def env(tmp_path):
    paths = Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()
    app = create_app(paths, testing=True)
    conn = db.connect(paths.db)
    repo.create_user(conn, "admin", generate_password_hash(PW), "admin")
    return app, paths, conn


def csrf(client, url="/login"):
    html = client.get(url).get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def login(client, username="admin", password=PW):
    token = csrf(client)
    return client.post("/login", data={"username": username, "password": password, "csrf_token": token})


@pytest.fixture
def client(env):
    app = env[0]
    c = app.test_client()
    assert login(c).status_code == 302
    return c


def test_pages_require_login(env):
    c = env[0].test_client()
    for url in ("/live", "/plates", "/plates/new", "/preview.jpg"):
        r = c.get(url)
        assert r.status_code == 302 and "/login" in r.headers["Location"]
    assert c.get("/api/live").status_code == 401


def test_login_wrong_password_and_lockout(env):
    app, _paths, conn = env
    c = app.test_client()
    r = login(c, password="nope")
    assert r.status_code == 401 and b"Wrong username or password" in r.data
    for _ in range(LOGIN_MAX_FAILS - 1):
        login(c, password="nope")
    r = login(c)  # right password, but locked now
    assert r.status_code == 429
    actions = [row["action"] for row in conn.execute("SELECT action FROM audit_log")]
    assert actions.count("login_failed") == LOGIN_MAX_FAILS


def test_post_without_csrf_is_rejected(client, env):
    conn = env[2]
    r = client.post("/plates/new", data={"plate_text": "AB123", "status": "allowed"})
    assert r.status_code == 302
    assert repo.lookup_plate(conn, "AB123") is None


def test_open_redirect_blocked(env):
    c = env[0].test_client()
    token = csrf(c)
    r = c.post("/login?next=//evil.example", data={"username": "admin", "password": PW, "csrf_token": token})
    assert r.headers["Location"].endswith("/live")


def test_plate_crud_normalises_and_audits(client, env):
    conn = env[2]
    token = csrf(client, "/plates/new")
    r = client.post("/plates/new", data={"plate_text": "koo-990", "status": "allowed", "country": "LT",
                                         "owner_name": "Test", "csrf_token": token})
    assert r.status_code == 302
    row = repo.lookup_plate(conn, "KOO990")
    assert row is not None and row["status"] == "allowed" and row["country"] == "LT"

    # duplicate refused
    r = client.post("/plates/new", data={"plate_text": "KOO 990", "status": "blocked", "csrf_token": token})
    assert r.status_code == 400 and b"already in the list" in r.data
    # invalid refused
    r = client.post("/plates/new", data={"plate_text": "X", "status": "allowed", "csrf_token": token})
    assert r.status_code == 400

    # search finds it with spaces / lower case
    assert b"KOO990" in client.get("/plates?q=koo+990").data
    assert b"KOO990" in client.get("/plates?q=koo").data
    assert b"KOO990" not in client.get("/plates?status=blocked").data

    # edit -> blocked
    r = client.post("/plates/%d/edit" % row["id"], data={"plate_text": "KOO990", "status": "blocked",
                                                       "country": "LT", "csrf_token": token})
    assert r.status_code == 302 and repo.lookup_plate(conn, "KOO990")["status"] == "blocked"

    # delete asks first, then deletes
    assert b"Delete plate KOO990?" in client.get("/plates/%d/delete" % row["id"]).data
    r = client.post("/plates/%d/delete" % row["id"], data={"csrf_token": token})
    assert r.status_code == 302 and repo.lookup_plate(conn, "KOO990") is None

    actions = [r_["action"] for r_ in conn.execute("SELECT action FROM audit_log ORDER BY id")]
    assert actions[-3:] == ["plate_added", "plate_edited", "plate_deleted"]


def test_format_warning_shown(client):
    token = csrf(client, "/plates/new")
    r = client.post("/plates/new", data={"plate_text": "AB12", "status": "allowed", "country": "EE",
                                         "csrf_token": token}, follow_redirects=True)
    assert b"usually look like" in r.data


def test_api_live_gate_and_events(client, env):
    _app, _paths, conn = env
    now = time.time()
    pid = repo.add_plate(conn, "5AU5341", "allowed", "CZ")
    eid = repo.insert_event(conn, ts=now, source="camera", plate_text="5AU5341", country="CZ", country_prob=0.99,
                            ocr_conf=0.97, votes=3, decision=1, reason="allowed", plate_id=pid)
    repo.set_gate(conn, 1, now, now + 5, eid)
    repo.heartbeat(conn, "recognizer", {"backends": ["tensorrt", "tensorrt"], "pending": 0})
    repo.heartbeat(conn, "capture", {"state": "running", "resolution": [1920, 1080], "fps_in": 15})
    d = client.get("/api/live").get_json()
    assert d["gate"]["state"] == 1 and d["gate"]["display"] == "open"
    assert d["gate"]["event"]["plate"] == "5AU5341" and d["gate"]["event"]["reason_text"] == "Allowed"
    assert d["health"]["camera"]["level"] == "ok" and d["health"]["recognition"]["level"] == "ok"
    assert len(d["events"]) == 1

    # refusal shows red for a few seconds, then plain closed
    eid2 = repo.insert_event(conn, ts=now, source="camera", plate_text="ZZ999", decision=0, reason="unknown")
    repo.set_gate(conn, 0, time.time(), None, eid2)
    d = client.get("/api/live").get_json()
    assert d["gate"]["state"] == 0 and d["gate"]["display"] == "refused"
    assert d["gate"]["event"]["in_list"] is False


def test_api_live_unknown_when_recognizer_stopped(client, env):
    conn = env[2]
    repo.heartbeat(conn, "recognizer", {"backends": ["tensorrt"]}, ts=time.time() - 120)
    d = client.get("/api/live").get_json()
    assert d["gate"]["display"] == "unknown" and d["health"]["recognition"]["level"] == "bad"


def test_live_page_and_preview(client, env):
    paths = env[1]
    html = client.get("/live").get_data(as_text=True)
    assert 'id="gate-digit"' in html and "live.js" in html
    assert client.get("/preview.jpg").status_code == 404
    with open(paths.preview, "wb") as fh:
        fh.write(b"\xff\xd8fakejpeg\xff\xd9")
    r = client.get("/preview.jpg")
    assert r.status_code == 200 and r.headers["Cache-Control"] == "no-store"


def test_media_only_serves_events(client, env):
    paths = env[1]
    os.makedirs(os.path.join(paths.data, "events", "2026"), exist_ok=True)
    with open(os.path.join(paths.data, "events", "2026", "1.jpg"), "wb") as fh:
        fh.write(b"x")
    assert client.get("/media/events/2026/1.jpg").status_code == 200
    assert client.get("/media/anpr.db").status_code == 404
    assert client.get("/media/events/../anpr.db").status_code == 404


def test_must_change_password(env):
    app, _paths, conn = env
    repo.create_user(conn, "op", generate_password_hash("temporary1"), "operator", must_change_password=True)
    c = app.test_client()
    login(c, "op", "temporary1")
    r = c.get("/plates")
    assert r.status_code == 302 and r.headers["Location"].endswith("/password")
    token = csrf(c, "/password")
    r = c.post("/password", data={"current": "temporary1", "new": "short", "repeat": "short", "csrf_token": token})
    assert r.status_code == 400
    r = c.post("/password", data={"current": "temporary1", "new": "operator-pw", "repeat": "operator-pw",
                                  "csrf_token": token})
    assert r.status_code == 302
    assert c.get("/plates").status_code == 200


def test_logout(client):
    token = csrf(client, "/live")
    client.post("/logout", data={"csrf_token": token})
    assert client.get("/live").status_code == 302


def test_create_user_cli(tmp_path):
    import subprocess
    data = str(tmp_path / "d")
    r = subprocess.run([sys.executable, "-m", "anpr.web", "--data-dir", data, "--shm-dir", str(tmp_path / "s"),
                        "create-user", "boss", "--password-stdin"], input=b"long-password\n",
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    conn = db.connect(Paths(data, str(tmp_path / "s")).db)
    assert repo.get_user_by_name(conn, "boss")["role"] == "admin"


def test_healthz_needs_no_login(env):
    r = env[0].test_client().get("/healthz")
    assert r.status_code == 200 and r.data == b"ok"
