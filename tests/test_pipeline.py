"""Integration (docs/DESIGN.md 9): folder source -> anpr.capture -> incoming/ -> anpr.recognizer
-> event, gate state and files in the right folders. Two real processes, real models."""
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from anpr.common.paths import Paths  # noqa: E402
from anpr.storage import db, repo  # noqa: E402


def test_capture_and_recognizer_processes_end_to_end(tmp_path):
    paths = Paths(str(tmp_path / "data"), str(tmp_path / "shm")).ensure()
    conn = db.connect(paths.db)
    repo.add_plate(conn, "5AU5341", "allowed", "CZ")
    # a folder "video": the Czech car photo shown for 3 s
    frames = tmp_path / "frames"
    frames.mkdir()
    os.symlink(os.path.join(ROOT, "tests", "assets", "cz_5AU5341_fastalpr.png"), str(frames / "a.png"))
    env = dict(os.environ, PYTHONPATH=ROOT)
    common = ["--data-dir", paths.data, "--shm-dir", paths.shm]
    # Both processes are forked now, before the recognizer child loads its models: forking this
    # (large) pytest process later can fail with ENOMEM on a 4 GB Nano. The capture waits for a
    # flag file and starts only once the recognizer is ready.
    go = str(tmp_path / "go")
    cap_cmd = " ".join([sys.executable, "-m", "anpr.capture", "--source", "folder:%s@10" % frames,
                        "--duration", "3", "--set", "capture.idle_fps=5", "--set", "disk.min_free_gb=0"] + common)
    cap = subprocess.Popen(["/bin/sh", "-c", 'while [ ! -e "%s" ]; do sleep 0.2; done; exec %s' % (go, cap_cmd)],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    rec = subprocess.Popen([sys.executable, "-m", "anpr.recognizer", "--duration", "60"] + common, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        # wait until the recognizer has loaded its models (heartbeat), then start capturing
        deadline = time.time() + 90
        while "recognizer" not in repo.heartbeats(conn) and time.time() < deadline:
            time.sleep(0.5)
        assert "recognizer" in repo.heartbeats(conn)
        open(go, "w").close()
        cap_out = cap.communicate(timeout=60)[0].decode()
        assert cap.returncode == 0, cap_out
        deadline = time.time() + 20
        while not repo.recent_events(conn) and time.time() < deadline:
            time.sleep(0.3)
        ev = repo.recent_events(conn)
        assert len(ev) == 1
        assert ev[0]["plate_text"] == "5AU5341" and ev[0]["decision"] == 1 and ev[0]["reason"] == "allowed"
        assert ev[0]["thumb_path"] and os.path.exists(os.path.join(paths.data, ev[0]["thumb_path"]))
        assert repo.get_gate(conn)["state"] == 1 or time.time() - ev[0]["ts"] > 5
        # after the passage ends nothing is left behind and nothing failed
        deadline = time.time() + 10
        while (os.listdir(paths.incoming) or os.listdir(paths.work)) and time.time() < deadline:
            time.sleep(0.3)
        assert os.listdir(paths.incoming) == [] and os.listdir(paths.work) == []
        assert os.listdir(paths.failed) == []
    finally:
        if cap.poll() is None:
            cap.kill()
        rec.terminate()
        out = rec.communicate(timeout=30)[0].decode()
    assert rec.returncode == 0, out
    assert repo.get_gate(conn)["state"] == 0 or "gate 1" in out
