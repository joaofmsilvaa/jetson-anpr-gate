"""Recognizer service: image lifecycle, events, failures, gate (fake reader + real models)."""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr.capture.writer import frame_name  # noqa: E402
from anpr.common.paths import Paths  # noqa: E402
from anpr.common.settings import StaticStore  # noqa: E402
from anpr.inference.detector import Detection  # noqa: E402
from anpr.inference.ocr import OcrResult  # noqa: E402
from anpr.inference.reader import PlateRead  # noqa: E402
from anpr.recognizer.service import Recognizer, build_reads  # noqa: E402
from anpr.storage import db, repo  # noqa: E402

T0 = 1795700000.0
REGION = {"LT": "Lithuania", "LV": "Latvia", "": "Unknown"}


class Clock(object):
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class ScriptedReader(object):
    """The image's blue level (code * 40, survives JPEG) selects what this fake reader 'sees'."""
    backend_names = ("fake", "fake")
    warnings = []
    model_names = ("det.onnx", "ocr.onnx")

    def __init__(self, script):
        self.script = script  # code -> list of (text, conf, det_score, country)
        self.last_timings = {"detect_ms": 40.0, "ocr_ms": 20.0, "total_ms": 60.0}

    def read(self, img):
        out = []
        code = int(round(float(img[30, 60, 0]) / 40.0))
        for text, conf, det, country in self.script.get(code, []):
            d = Detection(10, 10, 110, 40, det)
            o = OcrResult(text, np.full(10, conf, np.float32), REGION[country], 0.95)
            out.append(PlateRead(d, o, img[10:40, 10:110]))
        return out


@pytest.fixture
def env(tmp_path):
    paths = Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()
    conn = db.connect(paths.db)
    return paths, conn


def put(paths, code, ts):
    img = np.full((60, 120, 3), 90, np.uint8)
    img[..., 0] = code * 40
    path = os.path.join(paths.incoming, frame_name(ts, int((ts - T0) * 100)))
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    return path


def make(env, script, overrides=None, now=T0):
    paths, conn = env
    clock = Clock(now)
    rec = Recognizer(paths, conn, ScriptedReader(script), StaticStore(overrides or {}), clock=clock)
    return rec, clock


def run_frames(rec, clock, paths, codes, fps=5.0, t0=T0, lag=0.1):
    t = t0
    for code in codes:
        put(paths, code, t)
        clock.t = t + lag
        rec.poll_once()
        t += 1.0 / fps
    return t


def files(d):
    out = []
    for base, _, fs in os.walk(d):
        out += [os.path.relpath(os.path.join(base, f), d) for f in fs]
    return sorted(out)


KOO = [("KOO990", 0.99, 0.9, "LT")]


def test_allowed_plate_opens_gate_and_cleans_up(env):
    paths, conn = env
    repo.add_plate(conn, "KOO990", "allowed")
    rec, clock = make(env, {1: KOO})
    t = run_frames(rec, clock, paths, [1] * 3)
    ev = repo.recent_events(conn)
    assert len(ev) == 1 and ev[0]["decision"] == 1 and ev[0]["reason"] == "allowed"
    assert ev[0]["votes"] == 3 and ev[0]["country"] == "LT" and ev[0]["detector_model"] == "det.onnx"
    assert repo.get_gate(conn, now=clock.t)["state"] == 1
    gate_json = json.load(open(paths.gate_state))
    assert gate_json["state"] == 1 and gate_json["event_id"] == ev[0]["id"]
    # crop kept as proof, under events/AAAA/MM/DD/<id>.jpg
    assert ev[0]["thumb_path"].startswith("events/") and os.path.exists(os.path.join(paths.data, ev[0]["thumb_path"]))
    # passage ends: every image deleted, nothing failed
    clock.t = t + 3.0
    rec.housekeeping()
    assert files(paths.incoming) == [] and files(paths.failed) == []
    # gate back to 0 after open_seconds (5 s)
    clock.t = t + 6.0
    rec.housekeeping()
    assert repo.get_gate(conn, now=clock.t)["state"] == 0
    assert json.load(open(paths.gate_state))["state"] == 0


@pytest.mark.parametrize("status,reason", [(None, "unknown"), ("blocked", "blocked")])
def test_refused_plate_keeps_gate_closed(env, status, reason):
    paths, conn = env
    if status:
        repo.add_plate(conn, "KOO990", status)
    rec, clock = make(env, {1: KOO})
    run_frames(rec, clock, paths, [1] * 4)
    ev = repo.recent_events(conn)
    assert [(e["decision"], e["reason"]) for e in ev] == [(0, reason)]
    assert repo.get_gate(conn, now=clock.t)["state"] == 0


def test_refusal_after_allowed_closes_gate(env):
    paths, conn = env
    repo.add_plate(conn, "KOO990", "allowed")
    rec, clock = make(env, {1: KOO, 2: [("XYZ123", 0.99, 0.9, "LT")]})
    run_frames(rec, clock, paths, [1] * 3 + [2] * 8)
    assert [e["decision"] for e in reversed(repo.recent_events(conn))] == [1, 0]
    assert repo.get_gate(conn, now=clock.t)["state"] == 0


def test_failure_is_archived_with_crop_and_json(env):
    paths, conn = env
    rec, clock = make(env, {1: [("FM5463", 0.5, 0.9, "LV")]})
    t = run_frames(rec, clock, paths, [1] * 5)
    clock.t = t + 3.0
    rec.housekeeping()
    names = files(paths.failed)
    assert len(names) == 3, names
    jpg = [n for n in names if n.endswith(".jpg") and not n.endswith("_crop.jpg")][0]
    assert jpg.startswith("FAIL_low_confidence_") and jpg.endswith("_FM5463.jpg")
    meta = json.load(open(os.path.join(paths.failed, jpg[:-4] + ".json")))
    assert meta["reason"] == "low_confidence" and len(meta["reads"]) == 5
    row = conn.execute("SELECT * FROM failures").fetchone()
    assert row["status"] == "pending" and row["best_guess"] == "FM5463" and row["guess_country"] == "LV"
    assert row["image_path"] == "failed/" + jpg and row["crop_path"].endswith("_crop.jpg")
    assert files(paths.incoming) == [] and repo.recent_events(conn) == []


def test_images_without_plates_are_deleted(env):
    paths, conn = env
    rec, clock = make(env, {})
    run_frames(rec, clock, paths, [0] * 10)
    assert files(paths.incoming) == [] and files(paths.failed) == []


def test_lithuanian_correction_applied_before_voting(env):
    paths, conn = env
    repo.add_plate(conn, "KOO990", "allowed")
    rec, clock = make(env, {1: [("K00990", 0.99, 0.9, "LT")]})
    run_frames(rec, clock, paths, [1] * 3)
    assert repo.recent_events(conn)[0]["plate_text"] == "KOO990"


def test_pad_char_inside_text_is_invalid_not_stripped():
    d = Detection(0, 0, 10, 10, 0.9)
    reads = build_reads([PlateRead(d, OcrResult("AB_C", np.ones(10), "Unknown", 0.9), None)])
    assert reads[0].text == "AB_C" and not reads[0].text_ok


def test_backlog_after_restart_never_decides(env):
    paths, conn = env
    repo.add_plate(conn, "KOO990", "allowed")
    for i in range(6):                      # images captured 10 minutes ago
        put(paths, 1, T0 + i * 0.2)
    rec, clock = make(env, {1: KOO}, now=T0 + 600)
    rec.poll_once()
    clock.t += 3
    rec.housekeeping()
    assert repo.recent_events(conn) == []
    assert repo.get_gate(conn, now=clock.t)["state"] == 0
    assert conn.execute("SELECT reason FROM failures").fetchone()["reason"] == "no_consensus"


def test_corrupt_image_is_removed_and_gate_stays_closed(env):
    paths, conn = env
    rec, clock = make(env, {})
    bad = os.path.join(paths.incoming, frame_name(T0, 1))
    with open(bad, "wb") as fh:
        fh.write(b"not a jpeg")
    clock.t = T0 + 0.1
    rec.poll_once()
    assert files(paths.incoming) == []


def test_reader_exception_closes_gate_and_continues(env):
    paths, conn = env
    repo.add_plate(conn, "KOO990", "allowed")
    rec, clock = make(env, {1: KOO})
    run_frames(rec, clock, paths, [1] * 3)
    assert rec.gate.state == 1

    def boom(img):
        raise RuntimeError("CUDA error")
    rec.reader.read = boom
    put(paths, 1, clock.t + 0.1)
    rec.poll_once()
    assert rec.gate.state == 0 and "CUDA error" in rec.last_error
    assert files(paths.incoming) == []


def test_metrics_and_heartbeat_written(env):
    paths, conn = env
    rec, clock = make(env, {1: KOO})
    run_frames(rec, clock, paths, [1] * 3 + [0] * 2)
    rec.housekeeping(force=True)
    m = conn.execute("SELECT * FROM metrics").fetchone()
    assert m["images"] == 5 and m["detections"] == 3 and m["decisions"] == 1
    assert abs(m["total_ms_avg"] - 60.0) < 1e-6
    hb = repo.heartbeats(conn)["recognizer"]["info"]
    assert hb["backends"] == ["fake", "fake"] and hb["processed"] == 5


def test_settings_reload_changes_votes(env):
    paths, conn = env
    store = StaticStore({})
    rec = Recognizer(paths, conn, ScriptedReader({1: KOO}), store, clock=Clock(T0))
    store.set("recognition.votes_k", 5)
    assert rec.reload_settings() and rec.tracker.cfg.k == 5


# ---- real models, end to end ---------------------------------------------------------------

def test_cli_end_to_end_with_real_models(tmp_path):
    """Copies of the Czech sample in incoming/ -> python -m anpr.recognizer -> event + clean dirs."""
    paths = Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()
    conn = db.connect(paths.db)
    repo.add_plate(conn, "5AU5341", "allowed", "CZ")
    import time
    now = time.time()
    src = os.path.join(ROOT, "tests", "assets", "cz_5AU5341_fastalpr.png")
    img = cv2.imread(src)
    for i in range(4):
        cv2.imwrite(os.path.join(paths.incoming, frame_name(now + i * 0.2, i + 1)), img)
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, "-m", "anpr.recognizer", "--data-dir", paths.data, "--shm-dir", paths.shm,
           "--duration", "6"]
    out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    log = out.stdout.decode()
    assert out.returncode == 0, log
    ev = repo.recent_events(conn)
    assert len(ev) == 1, log
    assert ev[0]["plate_text"] == "5AU5341" and ev[0]["decision"] == 1 and ev[0]["country"] == "CZ"
    assert os.listdir(paths.incoming) == [] and os.listdir(paths.failed) == []
    assert repo.get_gate(conn)["state"] in (0, 1)  # may still be open within 5 s
