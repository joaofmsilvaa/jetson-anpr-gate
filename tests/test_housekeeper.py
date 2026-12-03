"""anpr-housekeeper: orphans, retention, failed quota, image budget, database upkeep."""
import os
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr.common import settings as settings_mod  # noqa: E402
from anpr.common.paths import Paths  # noqa: E402
from anpr.housekeeper.service import Housekeeper  # noqa: E402
from anpr.storage import db, repo  # noqa: E402

NOW = 1796000000.0
KB = 1024


@pytest.fixture
def env(tmp_path):
    paths = Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()
    return paths, db.connect(paths.db)


def S(**kw):
    s = dict(settings_mod.DEFAULTS)
    s.update(dict(("storage." + k, v) for k, v in kw.items()))
    return s


def write(path, size, age_s=0.0):
    d = os.path.dirname(path)
    if not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "wb") as fh:
        fh.write(b"x" * size)
    os.utime(path, (NOW - age_s, NOW - age_s))
    return path


def event_with_photo(paths, conn, ts, size=10 * KB):
    eid = repo.insert_event(conn, ts=ts, source="camera", plate_text="AB123", decision=1, reason="allowed")
    rel = "events/%s/%d.jpg" % (time.strftime("%Y/%m/%d", time.localtime(ts)), eid)
    write(os.path.join(paths.data, rel), size)
    repo.set_event_thumb(conn, eid, rel)
    return eid, rel


def failure(paths, conn, ts, size=100 * KB):
    stem = os.path.join(paths.failed, "FAIL_low_confidence_%d" % int(ts))
    write(stem + ".jpg", size)
    write(stem + "_crop.jpg", 1 * KB)
    write(stem + ".json", 100)
    fid = repo.insert_failure(conn, ts, "low_confidence", os.path.relpath(stem + ".jpg", paths.data),
                              os.path.relpath(stem + "_crop.jpg", paths.data), {}, "AB123", "")
    return fid, stem


def run(paths, conn, settings):
    return Housekeeper(paths, conn, settings, clock=lambda: NOW).run()


def test_orphans(env):
    paths, conn = env
    old_in = write(os.path.join(paths.incoming, "old.jpg"), 10, age_s=11 * 60)
    new_in = write(os.path.join(paths.incoming, "new.jpg"), 10, age_s=60)
    job_30m = write(os.path.join(paths.jobs, "test_a.png"), 10, age_s=30 * 60)   # still shown to the user
    job_2h = write(os.path.join(paths.jobs, "test_b.png"), 10, age_s=2 * 3600)
    tmp_failed = write(os.path.join(paths.failed, "x.json.tmp"), 10, age_s=2 * 3600)
    r = run(paths, conn, S())
    assert not os.path.exists(old_in) and os.path.exists(new_in)
    assert os.path.exists(job_30m) and not os.path.exists(job_2h)
    assert not os.path.exists(tmp_failed)
    assert r["orphans"] == 3


def test_event_photos_expire_but_events_stay(env):
    paths, conn = env
    old_id, old_rel = event_with_photo(paths, conn, NOW - 91 * 86400)
    new_id, new_rel = event_with_photo(paths, conn, NOW - 5 * 86400)
    r = run(paths, conn, S(events_keep_days=90))
    assert r["events_expired"] == 1
    assert repo.get_event(conn, old_id)["thumb_path"] is None and repo.get_event(conn, old_id) is not None
    assert not os.path.exists(os.path.join(paths.data, old_rel))
    assert not os.path.isdir(os.path.dirname(os.path.join(paths.data, old_rel)))  # empty day folder removed
    assert repo.get_event(conn, new_id)["thumb_path"] == new_rel


def test_failed_quota_drops_oldest_pending(env):
    paths, conn = env
    ids = [failure(paths, conn, NOW - 1000 + i)[0] for i in range(5)]  # ~101 kB each
    labeled, lstem = failure(paths, conn, NOW - 2000)
    repo.set_failure_status(conn, labeled, "labeled", None)
    for suffix in (".jpg", "_crop.jpg", ".json"):  # the review removes the files of a labeled failure
        os.remove(lstem + suffix)
    quota_gb = 330.0 * KB / 1024 ** 3  # room for 3 of the 5 pending
    r = run(paths, conn, S(failed_quota_gb=quota_gb))
    statuses = [repo.get_failure(conn, i)["status"] for i in ids]
    # ~101 kB each: 505 -> 404 -> 303 kB, under the 330 kB quota after the two oldest
    assert statuses == ["discarded", "discarded", "pending", "pending", "pending"]
    assert r["failed_quota"] == 2
    assert repo.get_failure(conn, ids[0])["reviewed_by"] is None
    audit = conn.execute("SELECT action FROM audit_log").fetchall()
    assert [a["action"] for a in audit] == ["housekeeper_removed"]


def test_budget_removes_event_photos_first_and_never_dataset(env):
    paths, conn = env
    ds = write(os.path.join(paths.dataset_images, "000001_AB123.jpg"), 200 * KB)
    photos = [event_with_photo(paths, conn, NOW - 3600 * (10 - i), size=50 * KB) for i in range(4)]
    fid, _ = failure(paths, conn, NOW - 100, size=50 * KB)
    budget_gb = 330.0 * KB / 1024 ** 3   # dataset 200 + photos 200 + failure ~51 = ~451 kB
    r = run(paths, conn, S(images_budget_gb=budget_gb))
    assert os.path.exists(ds)
    assert r["budget_events"] == 3   # 451 -> 401 -> 351 -> 301 kB
    kept = [repo.get_event(conn, eid)["thumb_path"] for eid, _ in photos]
    assert kept[:3] == [None, None, None] and kept[3] is not None  # oldest first
    assert repo.get_failure(conn, fid)["status"] == "pending"


def test_budget_falls_back_to_failures(env):
    paths, conn = env
    write(os.path.join(paths.dataset_images, "a.jpg"), 300 * KB)
    fid, stem = failure(paths, conn, NOW - 100, size=100 * KB)
    r = run(paths, conn, S(images_budget_gb=350.0 * KB / 1024 ** 3))
    assert r["budget_failed"] == 1 and repo.get_failure(conn, fid)["status"] == "discarded"
    assert not os.path.exists(stem + ".jpg")


def test_database_upkeep_and_heartbeat(env):
    paths, conn = env
    repo.put_metrics(conn, int(NOW - 40 * 86400), {"images": 1})
    repo.put_metrics(conn, int(NOW - 60), {"images": 1})
    repo.create_test_job(conn, "jobs/x.jpg", None)
    conn.execute("UPDATE test_jobs SET ts = ?", (NOW - 8 * 86400,))
    r = run(paths, conn, S())
    assert r["vacuum"] is True
    assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM test_jobs").fetchone()[0] == 0
    assert "housekeeper" in repo.heartbeats(conn)
    assert run(paths, conn, S())["vacuum"] is False  # weekly, not every run


def test_cli_runs_once(tmp_path):
    import subprocess
    data = str(tmp_path / "d")
    r = subprocess.run([sys.executable, "-m", "anpr.housekeeper", "--data-dir", data, "--shm-dir", str(tmp_path / "s")],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT)
    assert r.returncode == 0, r.stdout
    assert b"housekeeping" in r.stdout


def test_settings_ranges_and_messages():
    c = settings_mod.coerce
    assert c("recognition.consensus", "0,75") == 0.75 and c("camera.fps", "15.0") == 15
    for key, bad in (("recognition.consensus", "1.5"), ("recognition.votes_k", "0"), ("camera.fps", "abc"),
                     ("camera.device", " "), ("storage.events_keep_days", "2.5")):
        with pytest.raises(ValueError):
            c(key, bad)
    for key, value in settings_mod.DEFAULTS.items():
        assert c(key, value) == value
