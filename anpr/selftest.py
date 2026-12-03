"""On-device self-test (docs/DESIGN.md 8): clear PASS/FAIL with an explanation per check.

Runs against the installed, running system, as the `anpr` user (tools/jetson_selftest.sh does that):
  1. versions        L4T, Python, TensorRT, OpenCV, numpy, ONNX Runtime
  2. services        anpr-capture / -recognizer / -web active, housekeeper timer
  3. health          camera, recognition, disk, temperature (the System page's checks)
  4. models          active version complete; recognizer running with TensorRT
  5. end to end      sample images go through the running recognizer as test jobs (TensorRT,
                     gate untouched); the expected plate must be read
  6. TensorRT vs CPU the same images read here with ONNX Runtime; texts and boxes compared
  7. latency/power   per power mode (MAXN and 5W): input power idle and while reading, and
                     reading latency; the original mode is always restored

The test events it causes are removed afterwards; a JSON report is kept in <data>/selftest/.
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time

import cv2

from anpr.common.paths import Paths
from anpr.models import manage
from anpr.storage import db, repo
from anpr.web import health, sysinfo

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BUILTIN = [(os.path.join(ROOT, "tests", "assets", "cz_5AU5341_fastalpr.png"), "5AU5341")]
SERVICES = ("anpr-capture", "anpr-recognizer", "anpr-web")
NVPMODEL = "/usr/sbin/nvpmodel"
MODES = (("0", "MAXN"), ("1", "5W"))
JOB_TIMEOUT_S = 30.0
LATENCY_WARN_MS = 500.0  # per image; K=2..3 reads must fit in the 1.5 s decision target

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


class Report(object):
    def __init__(self):
        self.checks = []
        self.data = {}

    def add(self, status, name, detail):
        self.checks.append({"status": status, "name": name, "detail": detail})
        print("%-4s  %-16s %s" % (status, name, detail))
        sys.stdout.flush()

    @property
    def result(self):
        sts = [c["status"] for c in self.checks]
        return FAIL if FAIL in sts else PASS


# ---- helpers ------------------------------------------------------------------------------------

def run(cmd, timeout=15):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, str(exc)


def l4t_release():
    try:
        with open("/etc/nv_tegra_release") as fh:
            first = fh.readline()  # "# R32 (release), REVISION: 7.6, GCID: ..."
        major = first.split("(")[0].strip("# ").strip()
        rev = first.split("REVISION:")[1].split(",")[0].strip()
        return "%s.%s" % (major, rev)
    except (IOError, OSError, IndexError):
        return None


def power_mode_id():
    rc, out = run(["nvpmodel", "-q"])
    lines = [l.strip() for l in out.splitlines() if l.strip() and not l.startswith("NVPM")]
    for i, l in enumerate(lines):
        if l.startswith("NV Power Mode:") and i + 1 < len(lines) and lines[i + 1].isdigit():
            return lines[i + 1]
    return None


def set_power_mode(mode):
    cmd = [NVPMODEL, "-m", mode] if os.geteuid() == 0 else ["sudo", "-n", NVPMODEL, "-m", mode]
    rc, out = run(cmd, timeout=30)
    sysinfo.forget("power_mode")
    return rc == 0, out.strip()


def input_power_mw():
    rails = sysinfo.power_rails()
    if not rails:
        return None
    for name, mw in rails:
        if "IN" in name.upper():  # POM_5V_IN: total board input
            return mw
    return sum(mw for _, mw in rails)


def sample_power(seconds, step=0.2, busy_fn=None):
    """Mean input power (W) over `seconds`; busy_fn() is called between samples to keep load up."""
    vals, end = [], time.time() + seconds
    while time.time() < end:
        mw = input_power_mw()
        if mw is not None:
            vals.append(mw / 1000.0)
        if busy_fn:
            busy_fn()
        else:
            time.sleep(step)
    return (sum(vals) / len(vals)) if vals else None


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(union) if union > 0 else 0.0


def sample_images(session, per_label):
    """samples/<session>/<LABEL>/*.jpg -> [(path, label)], `per_label` frames spread over each label."""
    out = []
    for label in sorted(os.listdir(session)):
        d = os.path.join(session, label)
        if not os.path.isdir(d) or label.startswith("_"):
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if not files:
            continue
        # frames from the middle half: at the start and end of a recording the car is still moving in or out
        lo, hi = len(files) // 4, max(len(files) // 4, (3 * len(files)) // 4 - 1)
        n = min(per_label, hi - lo + 1)
        idx = [lo + int(round(i * (hi - lo) / float(n - 1))) for i in range(n)] if n > 1 else [(lo + hi) // 2]
        out += [(os.path.join(d, files[i]), label) for i in sorted(set(idx))]
    return out


class Jobs(object):
    """Submit images to the running recognizer as test jobs; remember what to clean up."""

    def __init__(self, paths, conn):
        self.paths, self.conn = paths, conn
        self.files, self.events, self.n = [], [], 0

    def submit(self, src):
        self.n += 1
        ext = os.path.splitext(src)[1].lower() or ".jpg"
        rel = "jobs/selftest_%d_%d%s" % (os.getpid(), self.n, ext)
        dst = os.path.join(self.paths.data, rel)
        shutil.copyfile(src, dst + ".tmp")
        os.rename(dst + ".tmp", dst)
        self.files.append(dst)
        return repo.create_test_job(self.conn, rel, None)

    def wait(self, job_id, timeout=JOB_TIMEOUT_S):
        end = time.time() + timeout
        while time.time() < end:
            row = repo.get_test_job(self.conn, job_id)
            if row["status"] != "pending":
                res = json.loads(row["result_json"] or "{}")
                if res.get("event_id"):
                    self.events.append(res["event_id"])
                return row["status"], res
            time.sleep(0.05)
        return "timeout", {}

    def cleanup(self):
        for f in self.files:
            if os.path.exists(f):
                os.remove(f)
        for eid in self.events:
            row = self.conn.execute("SELECT thumb_path FROM events WHERE id = ? AND source = 'test'", (eid,)).fetchone()
            if row is None:
                continue
            if row["thumb_path"]:
                p = os.path.join(self.paths.data, row["thumb_path"])
                if os.path.exists(p):
                    os.remove(p)
            self.conn.execute("DELETE FROM events WHERE id = ? AND source = 'test'", (eid,))
        return len(self.files), len(self.events)


# ---- checks -------------------------------------------------------------------------------------

def check_versions(rep):
    v = {"l4t": l4t_release(), "python": platform.python_version()}
    for mod, attr in (("tensorrt", "__version__"), ("cv2", "__version__"), ("numpy", "__version__"),
                      ("onnxruntime", "__version__"), ("flask", "__version__")):
        try:
            v[mod] = getattr(__import__(mod), attr)
        except Exception as exc:  # report every missing piece, not just the first
            v[mod] = None
            v[mod + "_error"] = str(exc)
    rep.data["versions"] = v
    missing = [m for m in ("tensorrt", "cv2", "numpy", "onnxruntime", "flask") if not v.get(m)]
    txt = "L4T %s, Python %s, TensorRT %s, OpenCV %s, numpy %s, ONNX Runtime %s" % (
        v["l4t"], v["python"], v["tensorrt"], v["cv2"], v["numpy"], v["onnxruntime"])
    if missing:
        rep.add(FAIL, "versions", "cannot import %s; re-run deploy/setup_jetson.sh" % ", ".join(missing))
    elif not (v["l4t"] or "").startswith("R32.7") or not str(v["tensorrt"]).startswith("8.2"):
        rep.add(FAIL, "versions", txt + " (expected L4T R32.7 with TensorRT 8.2; see docs/ENVIRONMENT.md)")
    else:
        rep.add(PASS, "versions", txt)


def check_services(rep):
    states = {}
    for s in SERVICES + ("anpr-housekeeper.timer",):
        states[s] = run(["systemctl", "is-active", s])[1].strip() or "unknown"
    rep.data["services"] = states
    down = [s for s, st in states.items() if st != "active"]
    if down:
        rep.add(FAIL, "services", "not running: %s (journalctl -u <name> -n 50 shows why)" %
                ", ".join("%s=%s" % (s, states[s]) for s in down))
    else:
        rep.add(PASS, "services", "all active (capture, recognizer, web, housekeeper timer)")
    return not [s for s in down if s in ("anpr-recognizer",)]


def check_health(rep, conn, paths, settings):
    h = health.collect(conn, paths, settings)
    rep.data["health"] = h
    for key, name in (("camera", "camera"), ("recognition", "recognition"), ("disk", "disk"), ("temp", "temperature")):
        item = h.get(key) or {}
        st = {"ok": PASS, "warn": WARN, "bad": FAIL}.get(item.get("level"), WARN)
        rep.add(st, name, "%s%s" % (item.get("text", "?"), (" (%s)" % item["detail"]) if item.get("detail") else ""))
    return h


def check_models(rep, paths, conn):
    versions = manage.list_versions(paths.models)
    active = [v for v in versions if v["active"]]
    hb = (repo.heartbeats(conn).get("recognizer") or {}).get("info") or {}
    rep.data["models"] = {"active": active[0]["name"] if active else None, "recognizer_models": hb.get("models"),
                          "backends": hb.get("backends")}
    if not active:
        rep.add(FAIL, "models", "no active model version in %s; re-run deploy/setup_jetson.sh" % paths.models)
        return None
    if not active[0]["complete"]:
        rep.add(FAIL, "models", "active version %s is missing files" % active[0]["name"])
        return None
    backends = hb.get("backends") or []
    if "tensorrt" not in backends:
        rep.add(FAIL, "models", "version %s, but the recognizer runs on %s instead of TensorRT" %
                (active[0]["name"], "/".join(backends) or "nothing"))
    else:
        rep.add(PASS, "models", "version %s, recognizer on TensorRT" % active[0]["name"])
    return os.path.join(paths.models, active[0]["name"])


def check_end_to_end(rep, jobs, images):
    results = []
    for path, expected in images:
        if not os.access(path, os.R_OK):
            results.append({"image": path, "expected": expected, "status": "unreadable"})
            continue
        t0 = time.time()
        status, res = jobs.wait(jobs.submit(path))
        reads = res.get("reads") or []
        best = reads[res["best"]] if res.get("best") is not None else None
        results.append({"image": path, "expected": expected, "status": status, "wall_ms": (time.time() - t0) * 1000,
                        "text": best["text"] if best else None, "reason": res.get("reason"),
                        "total_ms": (res.get("timings") or {}).get("total_ms"), "reads": reads})
    rep.data["end_to_end"] = results
    done = [r for r in results if r["status"] == "done"]
    if len(done) < len(results):
        bad = [r for r in results if r["status"] != "done"]
        rep.add(FAIL, "end to end", "%d of %d images not processed (%s); is anpr-recognizer running?" % (
            len(bad), len(results), ", ".join(sorted(set(r["status"] for r in bad)))))
        return results
    builtin = results[0]
    ok = [r for r in results if r["text"] == r["expected"]]
    lat = sorted(r["total_ms"] for r in done if r["total_ms"] is not None)
    txt = "%d/%d single photos read correctly (at the gate several photos are combined); reading %s ms median" % (
        len(ok), len(results), "%.0f" % statistics.median(lat) if lat else "?")
    if builtin["text"] != builtin["expected"]:
        rep.add(FAIL, "end to end", "reference photo read as %r (%s), expected %s" % (
            builtin["text"], builtin["reason"], builtin["expected"]))
    elif len(results) > 1 and len(ok) < 0.7 * len(results):
        wrong = ["%s->%s" % (r["expected"], r["text"] or r["reason"]) for r in results if r["text"] != r["expected"]]
        rep.add(WARN, "end to end", txt + "; misses: " + ", ".join(wrong[:8]))
    else:
        rep.add(PASS, "end to end", txt)
    return results


def check_trt_vs_cpu(rep, version_dir, settings, e2e):
    from anpr.inference.reader import PlateReader
    try:
        reader = PlateReader.from_models_dir(version_dir, version_dir, prefer="cpu",
                                             det_threshold=settings["recognition.det_threshold"],
                                             crop_margin=settings["recognition.crop_margin"],
                                             max_plates=settings["recognition.max_plates"])
    except Exception as exc:
        rep.add(FAIL, "TensorRT vs CPU", "cannot load the models with ONNX Runtime: %s" % exc)
        return
    rows, same_text, ious, cpu_ms = [], 0, [], []
    min_conf = settings["recognition.min_ocr_conf"]
    for r in e2e:
        if r["status"] != "done":
            continue
        img = cv2.imread(r["image"])
        t0 = time.time()
        cpu = reader.read(img)
        cpu_ms.append((time.time() - t0) * 1000)
        trt_texts = sorted(x["raw_text"] for x in r["reads"])
        cpu_texts = sorted(p.ocr.text for p in cpu)
        same = trt_texts == cpu_texts
        same_text += same
        # FP16 may change a low-confidence read; it matters only if one side was sure enough to decide
        confs = [x["conf"] for x in r["reads"]] + [p.ocr.confidence for p in cpu]
        significant = not same and max(confs or [0.0]) >= min_conf
        best_iou = None
        if r["reads"] and cpu:
            best_iou = max(iou(r["reads"][0]["box"], list(p.det.box)) for p in cpu)
            ious.append(best_iou)
        rows.append({"image": os.path.basename(r["image"]), "tensorrt": trt_texts, "cpu": cpu_texts, "iou": best_iou,
                     "significant": significant})
    rep.data["trt_vs_cpu"] = {"images": rows, "cpu_ms_median": statistics.median(cpu_ms) if cpu_ms else None}
    n = len(rows)
    if not n:
        rep.add(SKIP, "TensorRT vs CPU", "no images processed")
        return
    txt = "same texts on %d/%d images, box overlap %.2f min; CPU %.0f ms vs TensorRT %.0f ms per image" % (
        same_text, n, min(ious) if ious else 0.0, statistics.median(cpu_ms),
        statistics.median([r["total_ms"] for r in e2e if r.get("total_ms") is not None] or [0]))
    diff = ["%s: %s vs %s" % (x["image"], x["tensorrt"], x["cpu"]) for x in rows if x["significant"]]
    if same_text < n and not diff:
        txt += " (the differences are low-confidence reads that are rejected anyway)"
    if not diff and (not ious or min(ious) > 0.85):
        rep.add(PASS, "TensorRT vs CPU", txt)
    else:
        rep.add(WARN, "TensorRT vs CPU", txt + ("; differs: " + "; ".join(diff[:5]) if diff else ""))


def measure_mode(jobs, image, idle_s, busy_s):
    time.sleep(3.0)  # let clocks settle after a mode change
    idle = sample_power(idle_s)
    lat, state = [], {"job": None}

    def keep_busy():
        if state["job"] is None:
            state["job"] = jobs.submit(image)
        row = repo.get_test_job(jobs.conn, state["job"])
        if row["status"] != "pending":
            res = json.loads(row["result_json"] or "{}")
            if res.get("event_id"):
                jobs.events.append(res["event_id"])
            t = (res.get("timings") or {}).get("total_ms")
            if t is not None:
                lat.append(t)
            state["job"] = None
        time.sleep(0.1)

    busy = sample_power(busy_s, busy_fn=keep_busy)
    if state["job"] is not None:
        jobs.wait(state["job"])
    lat.sort()
    return {"idle_w": idle, "busy_w": busy, "reads": len(lat),
            "latency_ms_median": statistics.median(lat) if lat else None,
            "latency_ms_p95": lat[int(0.95 * (len(lat) - 1))] if lat else None}


def check_power(rep, jobs, image, all_modes, idle_s=5.0, busy_s=10.0):
    if input_power_mw() is None:
        rep.add(WARN, "power", "power sensor not readable; latency only (re-run deploy/setup_jetson.sh)")
    original = power_mode_id()
    modes = [m for m in MODES if all_modes or m[0] == original] or [MODES[0]]
    out = {}
    try:
        for mode, name in modes:
            if mode != power_mode_id():
                ok, msg = set_power_mode(mode)
                if not ok:
                    rep.add(WARN, "power " + name, "cannot switch power mode: %s" % msg)
                    continue
            m = measure_mode(jobs, image, idle_s, busy_s)
            out[name] = m
            fmt = lambda x, f: (f % x) if x is not None else "?"  # noqa: E731
            txt = "input %s W idle, %s W reading; %d reads, %s ms median, %s ms p95" % (
                fmt(m["idle_w"], "%.1f"), fmt(m["busy_w"], "%.1f"), m["reads"],
                fmt(m["latency_ms_median"], "%.0f"), fmt(m["latency_ms_p95"], "%.0f"))
            slow = m["latency_ms_p95"] is None or m["latency_ms_p95"] > LATENCY_WARN_MS
            rep.add(WARN if slow else PASS, "power " + name, txt + (" (slower than %.0f ms)" % LATENCY_WARN_MS
                                                                    if slow else ""))
    finally:
        if original is not None and power_mode_id() != original:
            ok, msg = set_power_mode(original)
            if not ok:
                rep.add(FAIL, "power", "could not restore power mode %s: %s" % (original, msg))
    rep.data["power"] = {"original_mode": original, "modes": out}


def main():
    ap = argparse.ArgumentParser(description="ANPR on-device self-test")
    ap.add_argument("--data-dir")
    ap.add_argument("--shm-dir")
    ap.add_argument("--samples", help="a recorded session (samples/<name>) with one folder per plate")
    ap.add_argument("--per-label", type=int, default=3, help="frames per plate from --samples (default 3)")
    ap.add_argument("--one-mode", action="store_true", help="measure only the current power mode")
    ap.add_argument("--quick", action="store_true", help="skip latency and power measurements")
    args = ap.parse_args()

    paths = Paths(args.data_dir, args.shm_dir)
    conn = db.connect(paths.db)
    _, settings = repo.DbSettingsStore(conn).snapshot()
    rep = Report()
    started = time.time()
    print("ANPR self-test  %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))

    check_versions(rep)
    recognizer_up = check_services(rep)
    check_health(rep, conn, paths, settings)
    version_dir = check_models(rep, paths, conn)

    images = list(BUILTIN)
    if args.samples:
        extra = sample_images(args.samples, args.per_label)
        if not extra:
            rep.add(WARN, "samples", "no plate folders with images in %s" % args.samples)
        images += extra
    jobs = Jobs(paths, conn)
    try:
        if recognizer_up and version_dir:
            e2e = check_end_to_end(rep, jobs, images)
            check_trt_vs_cpu(rep, version_dir, settings, e2e)
            if args.quick:
                rep.add(SKIP, "power", "--quick")
            else:
                check_power(rep, jobs, BUILTIN[0][0], all_modes=not args.one_mode)
        else:
            rep.add(SKIP, "end to end", "needs the recognizer and an active model")
    finally:
        files, events = jobs.cleanup()
        rep.data["cleanup"] = {"job_files": files, "test_events": events}

    result = rep.result
    warns = sum(1 for c in rep.checks if c["status"] == WARN)
    rep.data.update(result=result, checks=rep.checks, started=started, seconds=round(time.time() - started, 1))
    out_dir = os.path.join(paths.data, "selftest")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    out = os.path.join(out_dir, "selftest-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(out, "w") as fh:
        json.dump(rep.data, fh, indent=2, sort_keys=True, default=str)
    repo.audit(conn, None, "selftest", {"result": result, "warnings": warns, "report": os.path.basename(out)})
    print("\nRESULT: %s%s   (%.0f s; report %s)" % (result, " with %d warning(s)" % warns if warns else "",
                                                   time.time() - started, out))
    failed = [c for c in rep.checks if c["status"] == FAIL]
    for c in failed:
        print("  FAIL %s: %s" % (c["name"], c["detail"]))
    sys.exit(0 if result == PASS else 1)


if __name__ == "__main__":
    main()
