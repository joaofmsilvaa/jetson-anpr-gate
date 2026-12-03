"""Capture service tests: scheduling, motion, writer, service loop (no camera needed)."""
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr.capture import service as service_mod  # noqa: E402
from anpr.capture.motion import MotionDetector  # noqa: E402
from anpr.capture.service import CaptureService, Scheduler  # noqa: E402
from anpr.capture.sources import Frame, SourceError, device_index  # noqa: E402
from anpr.capture.writer import (DROPPED_BACKLOG, DROPPED_DISK, SAVED,  # noqa: E402
                                 IncomingWriter, frame_name, parse_frame_ts)
from anpr.common.paths import Paths  # noqa: E402
from anpr.common.settings import DEFAULTS, StaticStore, coerce, merged  # noqa: E402

T0 = 1795700000.0  # fixed capture clock


def blank(v=100, w=640, h=360):
    return np.full((h, w, 3), v, np.uint8)


def with_square(x, w=640, h=360):
    img = blank(w=w, h=h)
    cv2.rectangle(img, (x, 100), (x + 120, 260), (255, 255, 255), -1)
    return img


@pytest.fixture
def paths(tmp_path):
    return Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()


# ---- scheduler -----------------------------------------------------------------------

@pytest.mark.parametrize("rate,expected", [(5.0, 50), (0.5, 5), (10.0, 100), (0.0, 0)])
def test_scheduler_rate_from_30fps_input(rate, expected):
    s = Scheduler(rate)
    n = sum(s.due(T0 + i / 30.0) for i in range(300))  # 10 s
    assert abs(n - expected) <= 1


def test_scheduler_recovers_after_gap():
    s = Scheduler(5.0)
    assert s.due(T0)
    assert s.due(T0 + 60)  # long gap: no burst of catch-up events
    assert not s.due(T0 + 60.05)


# ---- motion --------------------------------------------------------------------------

def test_motion_static_scene_is_quiet():
    m = MotionDetector()
    g = np.full((180, 320), 100, np.uint8)
    for i in range(20):
        m.update(g, T0 + i * 0.1)
    assert not m.moving(T0 + 2)
    assert m.last_fraction == 0.0


def test_motion_detects_change_and_holds():
    m = MotionDetector(hold_s=2.0)
    g = np.full((180, 320), 100, np.uint8)
    m.update(g, T0)
    moved = g.copy()
    moved[50:120, 100:200] = 250  # ~12% of pixels
    m.update(moved, T0 + 0.1)
    assert m.moving(T0 + 0.1)
    assert m.moving(T0 + 2.0)
    assert not m.moving(T0 + 2.2)


def test_motion_ignores_small_noise():
    m = MotionDetector(threshold=0.01)
    g = np.full((180, 320), 100, np.uint8)
    m.update(g, T0)
    noisy = g.copy()
    noisy[0:5, 0:50] = 255  # 250 px = 0.4%
    m.update(noisy, T0 + 0.1)
    assert not m.moving(T0 + 0.1)


# ---- writer --------------------------------------------------------------------------

def test_frame_name_roundtrip():
    ts = T0 + 0.123
    name = frame_name(ts, 7)
    assert name.endswith("-123_000007.jpg") and len(name) == len("20261126-120000-123_000007.jpg")
    assert abs(parse_frame_ts(name) - ts) < 0.002
    assert parse_frame_ts("FAIL_x.jpg") is None


def test_writer_saves_atomically_and_in_time_order(tmp_path):
    w = IncomingWriter(str(tmp_path), free_fn=lambda p: 10 ** 12)
    for i in range(3):
        assert w.write(T0 + i * 0.2, b"\xff\xd8jpeg\xff\xd9") == SAVED
    names = sorted(os.listdir(str(tmp_path)))
    assert len(names) == 3 and all(n.endswith(".jpg") for n in names)
    assert [parse_frame_ts(n) for n in names] == sorted(parse_frame_ts(n) for n in names)


def test_writer_backpressure(tmp_path):
    w = IncomingWriter(str(tmp_path), max_files=2, free_fn=lambda p: 10 ** 12)
    assert [w.write(T0 + i, b"x") for i in range(3)] == [SAVED, SAVED, DROPPED_BACKLOG]
    assert w.counts[DROPPED_BACKLOG] == 1


def test_writer_low_disk_guard(tmp_path):
    w = IncomingWriter(str(tmp_path), min_free_bytes=2 * 1024 ** 3, free_fn=lambda p: 1024 ** 3)
    assert w.write(T0, b"x") == DROPPED_DISK
    assert w.low_disk and os.listdir(str(tmp_path)) == []


# ---- settings ------------------------------------------------------------------------

def test_settings_merge_and_coerce():
    s = merged({"camera.width": "1280", "motion.threshold": "bad", "unknown": 1})
    assert s["camera.width"] == 1280
    assert s["motion.threshold"] == DEFAULTS["motion.threshold"]
    assert "unknown" not in s
    with pytest.raises(ValueError):
        coerce("camera.width", 12.5)


def test_device_index():
    assert device_index("/dev/video2") == 2
    assert device_index("0") == 0


# ---- service ---------------------------------------------------------------------------

def make_service(paths, overrides=None):
    return CaptureService(paths, StaticStore(overrides or {}), "camera", free_fn=lambda p: 10 ** 12)


def feed(svc, images, fps=30.0, t0=T0):
    for i, img in enumerate(images):
        svc.process(Frame(t0 + i / fps, image=img))


def test_service_idle_vs_motion_rates(paths):
    svc = make_service(paths, {"capture.max_incoming": 10000})
    feed(svc, [blank()] * 300)  # 10 s static
    idle_saved = svc.writer.counts[SAVED]
    assert 4 <= idle_saved <= 6  # 0.5 fps (+ the first frame)
    # 4 s of a moving square, then 4 s static again
    moving = [with_square(20 + (i * 4) % 400) for i in range(120)]
    feed(svc, moving + [blank()] * 120, t0=T0 + 10)
    during = svc.writer.counts[SAVED] - idle_saved
    # ~5 fps for 4 s of movement + up to ~2 s while the running-average background
    # forgets the square + 2 s hold = 30..40, plus ~1 idle frame afterwards
    assert 26 <= during <= 42
    assert not svc.was_moving  # movement ended once the scene was static again
    assert os.path.exists(paths.preview)


def test_service_settings_reload_changes_rates(paths):
    store = StaticStore({"capture.idle_fps": 0.0, "capture.max_incoming": 10000})
    svc = CaptureService(paths, store, "camera", free_fn=lambda p: 10 ** 12)
    feed(svc, [blank()] * 90)
    assert svc.writer.counts[SAVED] == 0
    store.set("capture.idle_fps", 2.0)
    assert svc.reload_settings()
    feed(svc, [blank()] * 90, t0=T0 + 3)
    assert 5 <= svc.writer.counts[SAVED] <= 7


class FailingSource(object):
    kind = "camera"
    resolution = None
    opens = 0

    def __init__(self, *a, **k):
        pass

    def describe(self):
        return "failing"

    def open(self):
        FailingSource.opens += 1
        raise SourceError("/dev/video9 not present")

    def close(self):
        pass


def test_service_survives_missing_camera(paths, monkeypatch):
    monkeypatch.setattr(service_mod, "make_source", lambda *a, **k: FailingSource())
    monkeypatch.setattr(service_mod, "RETRY_S", 0.1)
    FailingSource.opens = 0
    svc = make_service(paths)
    svc.run(duration=1.5)  # retries every 0.1 s; generous for a loaded Nano
    assert FailingSource.opens >= 3  # kept retrying
    with open(paths.capture_status) as fh:
        st = json.load(fh)
    assert st["state"] == "stopped" and "not present" in st["last_error"]


def test_capture_cli_with_folder_source(tmp_path):
    """End to end: python -m anpr.capture reading a folder writes JPEGs to incoming/."""
    data, shm = tmp_path / "data", tmp_path / "shm"
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, "-m", "anpr.capture", "--source", "folder:%s@10" % os.path.join(ROOT, "tests", "assets"),
           "--data-dir", str(data), "--shm-dir", str(shm), "--duration", "2.5",
           "--set", "capture.idle_fps=2", "--set", "disk.min_free_gb=0"]
    out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    assert out.returncode == 0, out.stdout.decode()
    files = sorted(os.listdir(str(data / "incoming")))
    assert len(files) >= 3 and all(f.endswith(".jpg") for f in files)
    img = cv2.imread(str(data / "incoming" / files[0]))
    assert img is not None and img.shape[2] == 3
    st = json.loads((shm / "capture.json").read_text())
    assert st["state"] == "stopped" and st["saved"] == len(files)
    from anpr.storage import db, repo
    hb = repo.heartbeats(db.connect(str(data / "anpr.db")))
    assert hb["capture"]["info"]["state"] == "stopped"
