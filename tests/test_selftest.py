"""Self-test helpers that do not need the hardware: frame choice, box overlap, job round trip and cleanup."""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr import selftest  # noqa: E402
from anpr.common.paths import Paths  # noqa: E402
from anpr.storage import db, repo  # noqa: E402


def test_sample_images_takes_middle_frames(tmp_path):
    for label, n in (("ABC123", 20), ("XY99", 1), ("_NONE", 5)):
        d = tmp_path / label
        d.mkdir()
        for i in range(n):
            (d / ("%03d.jpg" % i)).write_bytes(b"x")
    (tmp_path / "manifest.csv").write_text("x")
    got = selftest.sample_images(str(tmp_path), 3)
    names = [(os.path.basename(p), label) for p, label in got]
    assert names == [("005.jpg", "ABC123"), ("009.jpg", "ABC123"), ("014.jpg", "ABC123"), ("000.jpg", "XY99")]


def test_iou():
    assert selftest.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert selftest.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(selftest.iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3.0) < 1e-9


def test_jobs_round_trip_and_cleanup(tmp_path):
    paths = Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()
    conn = db.connect(paths.db)
    src = os.path.join(ROOT, "tests", "assets", "cz_5AU5341_fastalpr.png")
    jobs = selftest.Jobs(paths, conn)
    job = jobs.submit(src)
    row = repo.get_test_job(conn, job)
    assert row["status"] == "pending" and os.path.exists(os.path.join(paths.data, row["image_path"]))
    # what the recognizer does: a test event with a thumbnail, then the result
    thumb = "events/selftest_thumb.jpg"
    open(os.path.join(paths.data, thumb), "wb").close()
    eid = repo.insert_event(conn, ts=1.0, source="test", plate_text="5AU5341", country="CZ", country_prob=0.9,
                            ocr_conf=0.99, votes=1, decision=0, reason="unknown", plate_id=None, latency_ms=90,
                            detector_model="d", ocr_model="o")
    repo.set_event_thumb(conn, eid, thumb)
    camera_eid = repo.insert_event(conn, ts=2.0, source="camera", plate_text="KOO990", country="LT", country_prob=0.9,
                                   ocr_conf=0.99, votes=3, decision=1, reason="allowed", plate_id=None, latency_ms=900,
                                   detector_model="d", ocr_model="o")
    repo.finish_test_job(conn, job, "done", {"event_id": eid, "reads": [], "best": None})
    status, res = jobs.wait(job, timeout=1)
    assert status == "done" and res["event_id"] == eid
    assert jobs.wait(jobs.submit(src), timeout=0.2)[0] == "timeout"
    assert jobs.cleanup() == (2, 1)
    assert not os.listdir(paths.jobs) and not os.path.exists(os.path.join(paths.data, thumb))
    left = [r[0] for r in conn.execute("SELECT id FROM events")]
    assert left == [camera_eid]  # only the self-test's own test event is removed
    json.dumps(res)


def test_report_result():
    rep = selftest.Report()
    rep.add(selftest.PASS, "a", "x")
    rep.add(selftest.WARN, "b", "y")
    assert rep.result == selftest.PASS
    rep.add(selftest.FAIL, "c", "z")
    assert rep.result == selftest.FAIL
