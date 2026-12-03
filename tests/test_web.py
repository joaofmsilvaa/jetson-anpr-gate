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


# ---- stage 6 pages ----------------------------------------------------------------------------

def add_failure(paths, conn, guess="KO0990", crop=True, ts=None):
    import cv2
    import numpy as np
    ts = ts or time.time()
    stem = os.path.join(paths.failed, "FAIL_low_confidence_x_%s_%d" % (guess, int(ts * 1000) % 100000))
    cv2.imwrite(stem + ".jpg", np.zeros((40, 80, 3), np.uint8))
    with open(stem + ".json", "w") as fh:
        fh.write("{}")
    crop_rel = None
    if crop:
        cv2.imwrite(stem + "_crop.jpg", np.zeros((20, 60, 3), np.uint8))
        crop_rel = os.path.relpath(stem + "_crop.jpg", paths.data)
    meta = {"reads": [{"text": guess, "conf": 0.5, "country": "LT", "text_ok": True}]}
    fid = repo.insert_failure(conn, ts, "low_confidence", os.path.relpath(stem + ".jpg", paths.data), crop_rel,
                              meta, guess, "LT")
    return fid, stem


def test_review_save_moves_crop_to_dataset(client, env):
    _app, paths, conn = env
    f1, stem1 = add_failure(paths, conn, ts=time.time() - 10)
    f2, _ = add_failure(paths, conn, guess="ABC123")
    assert b'class="badge"' in client.get("/live").data
    r = client.get("/review")
    assert r.headers["Location"].endswith("/review/%d" % f1)
    html = client.get("/review/%d" % f1).get_data(as_text=True)
    assert 'value="KO0990"' in html and "1 of 2" in html
    token = csrf(client, "/review/%d" % f1)
    r = client.post("/review/%d/save" % f1, data={"plate_text": "koo 990", "country": "LT", "csrf_token": token})
    assert r.headers["Location"].endswith("/review/%d" % f2)  # goes to the next one
    item = conn.execute("SELECT * FROM dataset_items").fetchone()
    assert item["plate_text"] == "KOO990" and item["country"] == "LT" and item["failure_id"] == f1
    assert os.path.exists(os.path.join(paths.data, item["crop_path"]))
    assert not any(os.path.exists(stem1 + s) for s in (".jpg", "_crop.jpg", ".json"))
    assert repo.get_failure(conn, f1)["status"] == "labeled"
    # a second save of the same failure is refused politely
    r = client.post("/review/%d/save" % f1, data={"plate_text": "KOO990", "csrf_token": token})
    assert r.headers["Location"].endswith("/review")


def test_review_discard_and_invalid_text(client, env):
    _app, paths, conn = env
    fid, stem = add_failure(paths, conn)
    token = csrf(client, "/review/%d" % fid)
    r = client.post("/review/%d/save" % fid, data={"plate_text": "!", "csrf_token": token})
    assert r.headers["Location"].endswith("/review/%d" % fid) and repo.get_failure(conn, fid)["status"] == "pending"
    r = client.post("/review/%d/discard" % fid, data={"csrf_token": token})
    assert r.headers["Location"].endswith("/review")
    assert repo.get_failure(conn, fid)["status"] == "discarded" and not os.path.exists(stem + ".jpg")
    assert b"Nothing to review" in client.get("/review", follow_redirects=True).data
    actions = [r_["action"] for r_ in conn.execute("SELECT action FROM audit_log")]
    assert "failure_discarded" in actions


def test_review_without_crop_cannot_be_saved(client, env):
    _app, paths, conn = env
    fid, _ = add_failure(paths, conn, crop=False)
    assert b"cannot become training data" in client.get("/review/%d" % fid).data
    token = csrf(client, "/review/%d" % fid)
    client.post("/review/%d/save" % fid, data={"plate_text": "KOO990", "csrf_token": token})
    assert repo.get_failure(conn, fid)["status"] == "pending"


def test_events_filters(client, env):
    conn = env[2]
    day = time.mktime(time.strptime("2026-11-20", "%Y-%m-%d"))
    repo.insert_event(conn, ts=day + 3600, source="camera", plate_text="KOO990", decision=1, reason="allowed")
    repo.insert_event(conn, ts=day + 7200, source="test", plate_text="MES424", decision=0, reason="unknown")
    repo.insert_event(conn, ts=day + 86400 * 2, source="camera", plate_text="GGR144", decision=0, reason="blocked")
    html = client.get("/events").get_data(as_text=True)
    assert "3 event(s)" in html
    assert "2 event(s)" in client.get("/events?decision=0").get_data(as_text=True)
    html = client.get("/events?from=2026-11-20&to=2026-11-20").get_data(as_text=True)
    assert "KOO990" in html and "MES424" in html and "GGR144" not in html
    html = client.get("/events?source=test").get_data(as_text=True)
    assert "MES424" in html and "KOO990" not in html
    assert "KOO990" in client.get("/events?plate=koo-99").get_data(as_text=True)
    assert "No events match" in client.get("/events?plate=ZZZ").get_data(as_text=True)


def test_test_image_upload_creates_job(client, env):
    import io
    import cv2
    import numpy as np
    _app, paths, conn = env
    ok, buf = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))
    token = csrf(client, "/test")
    r = client.post("/test", data={"csrf_token": token, "image": (io.BytesIO(buf.tobytes()), "car.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 302
    job = conn.execute("SELECT * FROM test_jobs").fetchone()
    assert job["status"] == "pending" and job["image_path"].startswith("jobs/") and job["image_path"].endswith(".png")
    assert os.path.exists(os.path.join(paths.data, job["image_path"]))
    d = client.get("/api/test/%d" % job["id"]).get_json()
    assert d["status"] == "pending" and d["image"]
    assert client.get(d["image"]).status_code == 200
    repo.finish_test_job(conn, job["id"], "done", {"reads": [], "reason": "noplate", "decision": None, "best": None,
                                                    "width": 20, "height": 20, "votes_k": 3})
    d = client.get("/api/test/%d" % job["id"]).get_json()
    assert d["status"] == "done" and d["reason_text"] == "Movement without any plate found."
    assert b"test.js" in client.get("/test/%d" % job["id"]).data
    # not an image
    r = client.post("/test", data={"csrf_token": token, "image": (io.BytesIO(b"hello"), "x.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and conn.execute("SELECT COUNT(*) FROM test_jobs").fetchone()[0] == 1


def test_test_job_stale_when_recognizer_down(client, env):
    conn = env[2]
    jid = repo.create_test_job(conn, "jobs/none.jpg", None)
    conn.execute("UPDATE test_jobs SET ts = ? WHERE id = ?", (time.time() - 60, jid))
    assert client.get("/api/test/%d" % jid).get_json()["stale"] is True


def test_system_page(client, env):
    conn = env[2]
    now = time.time()
    repo.heartbeat(conn, "recognizer", {"backends": ["tensorrt", "tensorrt"], "models": ["d.onnx", "o.onnx"]})
    repo.put_metrics(conn, int(now // 60) * 60 - 60, {"images": 10, "detections": 4, "det_ms_avg": 40.0,
                                                       "det_ms_p95": 55.0, "total_ms_avg": 70.0, "total_ms_p95": 90.0})
    html = client.get("/system").get_data(as_text=True)
    assert "System status" in html and "anpr-recognizer" in html and "tensorrt / tensorrt" in html
    assert "40 ms" in html and "55 ms" in html


def test_latency_summary_weights_by_images():
    from anpr.web.sysinfo import latency_summary
    rows = [{"images": 1, "detections": 1, "decisions": 0, "failures": 0, "dropped": 0, "det_ms_avg": 100.0,
             "det_ms_p95": 100.0, "ocr_ms_avg": None, "ocr_ms_p95": None, "total_ms_avg": 100.0, "total_ms_p95": 100.0},
            {"images": 3, "detections": 0, "decisions": 1, "failures": 0, "dropped": 2, "det_ms_avg": 40.0,
             "det_ms_p95": 50.0, "ocr_ms_avg": None, "ocr_ms_p95": None, "total_ms_avg": 40.0, "total_ms_p95": 50.0}]
    s = latency_summary(rows)
    assert s["images"] == 4 and s["dropped"] == 2 and s["det_avg"] == 55.0 and s["det_p95"] == 100.0
    assert s["ocr_avg"] is None


# ---- stage 7: admin pages ---------------------------------------------------------------------

def operator_client(env):
    app, _paths, conn = env
    repo.create_user(conn, "op", generate_password_hash("operator-pw"), "operator")
    c = app.test_client()
    login(c, "op", "operator-pw")
    return c


def test_admin_pages_are_admin_only(env, client):
    op = operator_client(env)
    for url in ("/settings", "/users", "/audit"):
        assert client.get(url).status_code == 200
        assert op.get(url).status_code == 403
    token = csrf(op, "/live")
    assert op.post("/system/power", data={"mode": "1", "csrf_token": token}).status_code == 403
    assert b"/settings" not in op.get("/live").data and b"/settings" in client.get("/live").data


def test_settings_save_validate_reset(client, env):
    conn = env[2]
    html = client.get("/settings").get_data(as_text=True)
    assert "Equal readings needed" in html and "Default: 3" in html
    token = csrf(client, "/settings")
    v0 = repo.settings_version(conn)
    # one bad value -> nothing saved, error shown next to the field
    r = client.post("/settings", data={"csrf_token": token, "recognition.votes_k": "5",
                                       "recognition.consensus": "2"})
    assert r.status_code == 400 and b"must be between 0.5 and 1.0" in r.data and b'aria-invalid="true"' in r.data
    assert repo.settings_version(conn) == v0 and repo.settings_overrides(conn) == {}
    # good values (comma decimal accepted); unchanged fields are not stored
    r = client.post("/settings", data={"csrf_token": token, "recognition.votes_k": "4", "recognition.consensus": "0,7",
                                       "camera.device": "/dev/video0", "recognition.noplate_enabled": "on"})
    assert r.status_code == 302
    assert repo.settings_overrides(conn) == {"recognition.votes_k": 4, "recognition.consensus": 0.7,
                                             "recognition.noplate_enabled": True}
    assert repo.settings_version(conn) == v0 + 1
    # an absent checkbox means off; setting a value equal to the default removes the override
    r = client.post("/settings", data={"csrf_token": token, "recognition.votes_k": "3"})
    assert repo.settings_overrides(conn) == {"recognition.consensus": 0.7}
    # reset one
    client.post("/settings/reset/recognition.consensus", data={"csrf_token": token})
    assert repo.settings_overrides(conn) == {}
    rows = conn.execute("SELECT details_json FROM audit_log WHERE action = 'settings_changed'").fetchall()
    assert len(rows) == 3 and '"from": 3' in rows[0][0]


def test_settings_dict_field(client, env):
    conn = env[2]
    token = csrf(client, "/settings")
    r = client.post("/settings", data={"csrf_token": token, "camera.controls": "{not json"})
    assert r.status_code == 400 and b"JSON object" in r.data
    r = client.post("/settings", data={"csrf_token": token, "camera.controls": '{"focus_auto": 0, "focus_absolute": 10}'})
    assert r.status_code == 302
    assert repo.settings_overrides(conn)["camera.controls"] == {"focus_auto": 0, "focus_absolute": 10}


def test_users_create_role_and_last_admin(client, env):
    app, _paths, conn = env
    token = csrf(client, "/users")
    r = client.post("/users/new", data={"csrf_token": token, "username": "bad name!", "password": "longenough"})
    assert r.status_code == 400
    r = client.post("/users/new", data={"csrf_token": token, "username": "maria", "role": "operator",
                                        "password": "temporary-1"})
    assert r.status_code == 302
    maria = repo.get_user_by_name(conn, "maria")
    assert maria["role"] == "operator" and maria["must_change_password"] == 1
    assert client.post("/users/new", data={"csrf_token": token, "username": "maria",
                                           "password": "temporary-1"}).status_code == 400
    admin = repo.get_user_by_name(conn, "admin")
    # the only admin cannot be demoted nor disabled, and nobody can disable themself
    client.post("/users/%d/role" % admin["id"], data={"csrf_token": token, "role": "operator"})
    assert repo.get_user(conn, admin["id"])["role"] == "admin"
    client.post("/users/%d/deactivate" % admin["id"], data={"csrf_token": token})
    assert repo.get_user(conn, admin["id"])["active"] == 1
    # promote maria, then the first admin may be demoted
    client.post("/users/%d/role" % maria["id"], data={"csrf_token": token, "role": "admin"})
    assert repo.get_user(conn, maria["id"])["role"] == "admin"
    assert repo.count_active_admins(conn) == 2


def test_disabled_user_is_signed_out_and_password_reset(client, env):
    app, _paths, conn = env
    op = operator_client(env)
    assert op.get("/live").status_code == 200
    uid = repo.get_user_by_name(conn, "op")["id"]
    token = csrf(client, "/users")
    client.post("/users/%d/deactivate" % uid, data={"csrf_token": token})
    assert op.get("/live").status_code == 302                     # existing session no longer works
    assert login(app.test_client(), "op", "operator-pw").status_code == 403
    client.post("/users/%d/activate" % uid, data={"csrf_token": token})
    client.post("/users/%d/password" % uid, data={"csrf_token": token, "password": "brand-new-pw"})
    c = app.test_client()
    assert login(c, "op", "brand-new-pw").status_code == 302
    assert c.get("/live").headers["Location"].endswith("/password")  # must choose their own
    actions = [r["action"] for r in conn.execute("SELECT action FROM audit_log")]
    assert {"user_deactivated", "user_activated", "user_password_reset"} <= set(actions)


def test_audit_page_filters(client, env):
    conn = env[2]
    repo.audit(conn, None, "housekeeper_removed", {"failures": 2})
    html = client.get("/audit").get_data(as_text=True)
    assert "housekeeper_removed" in html and "system" in html and "login" in html
    html = client.get("/audit?action=housekeeper_removed").get_data(as_text=True)
    assert "Entries: 1" in html


def test_power_mode_uses_sudo_nvpmodel(client, env, monkeypatch):
    from anpr.web import views_admin
    calls = []

    class Done(object):
        returncode, stdout = 0, b""

    def fake_run(cmd, **kw):
        if "-m" in cmd:  # ignore the System page's own "nvpmodel -q"
            calls.append(cmd)
        return Done()
    monkeypatch.setattr(views_admin.subprocess, "run", fake_run)
    token = csrf(client, "/system")
    r = client.post("/system/power", data={"mode": "1", "csrf_token": token}, follow_redirects=True)
    assert calls == [["sudo", "-n", "/usr/sbin/nvpmodel", "-m", "1"]] and b"Power mode is now 5W" in r.data
    client.post("/system/power", data={"mode": "7", "csrf_token": token})
    assert len(calls) == 1
    Done.returncode = 1
    r = client.post("/system/power", data={"mode": "0", "csrf_token": token}, follow_redirects=True)
    assert b"could not be changed" in r.data


# ---- stage 8: dataset export --------------------------------------------------------------------

def test_dataset_page_and_export(client, env):
    import csv as csv_mod
    import io
    import zipfile
    _app, paths, conn = env
    assert b"There is no training data yet" in client.get("/dataset").data
    for i, (text, cc) in enumerate([("KOO990", "LT"), ("FM5463", "LV"), ("AB123", None), ("GONE1", "LT")]):
        rel = "dataset/images/%06d_%s.jpg" % (i, text)
        if text != "GONE1":
            with open(os.path.join(paths.data, rel), "wb") as fh:
                fh.write(b"\xff\xd8jpeg%d" % i)
        repo.add_dataset_item(conn, rel, text, cc, None, None)
    from anpr.models import manage
    for name in ("v1-orig", "ocr-new"):  # one without MODEL.json, one installed by the tool
        os.makedirs(os.path.join(paths.models, name))
    manage.write_meta(os.path.join(paths.models, "ocr-new"),
                      {"installed_at": 1.7e9, "source": "anpr-model.zip", "local_eval": {"after": {"plate_acc": 0.955}}})
    os.symlink("ocr-new", os.path.join(paths.models, "current"))
    html = client.get("/dataset").get_data(as_text=True)
    assert "v1-orig" in html and "95.5%" in html and "anpr-model.zip" in html and "In use" in html
    assert "Plates: 4" in html and "Lithuania (LT)" in html and "Not set" in html
    token = csrf(client, "/dataset")
    r = client.post("/dataset/export.zip", data={"csrf_token": token})
    assert r.status_code == 200 and r.mimetype == "application/zip"
    assert "attachment" in r.headers["Content-Disposition"]
    zf = zipfile.ZipFile(io.BytesIO(r.get_data()))
    rows = list(csv_mod.DictReader(io.StringIO(zf.read("labels.csv").decode())))
    assert [(x["plate_text"], x["plate_region"]) for x in rows] == [("KOO990", "Lithuania"), ("FM5463", "Latvia"),
                                                                    ("AB123", "Unknown")]
    assert all(x["image_path"] in zf.namelist() for x in rows) and "README.txt" in zf.namelist()
    r.close()
    assert not [n for n in os.listdir(paths.data) if n.startswith(".export-")]  # temp file removed
    audit = conn.execute("SELECT details_json FROM audit_log WHERE action = 'dataset_exported'").fetchone()
    assert '"items": 3' in audit[0] and '"missing": 1' in audit[0]
    nb = client.get("/dataset/notebook.ipynb")
    assert nb.status_code == 200 and "attachment" in nb.headers["Content-Disposition"]
    assert __import__("json").loads(nb.get_data(as_text=True))["nbformat"] == 4
    nb.close()
    op = operator_client(env)
    assert op.get("/dataset").status_code == 403
    assert op.get("/dataset/notebook.ipynb").status_code == 403
