"""Model versions on the Nano: list, evaluate, install a fine-tuned OCR model, activate, roll back.

    python -m anpr.models list
    sudo -u anpr python -m anpr.models evaluate [package.zip]      accuracy on the local dataset
    sudo python -m anpr.models install package.zip [--label NAME] [--yes] [--force]
    sudo python -m anpr.models activate <version>
    sudo python -m anpr.models rollback

install/activate/rollback restart anpr-recognizer (the gate stays at 0 meanwhile, ~10 s; an
install also stops it for the ~3 min engine build). Run them with sudo, from /opt/anpr/app.
"""
import argparse
import json
import os
import pwd
import shutil
import subprocess
import sys
import time

from anpr.common.paths import Paths
from anpr.inference.reader import DETECTOR_SIZE
from anpr.models import manage
from anpr.models.manage import ModelError
from anpr.storage import db, repo

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SMOKE_IMAGE = os.path.join(ROOT, "tests", "assets", "cz_5AU5341_fastalpr.png")
SERVICE = "anpr-recognizer"
ACCURACY_TOLERANCE = 0.02  # refuse a model more than 2 points worse on the local dataset (unless --force)


def pct(x):
    return "  -  " if x is None else "%5.1f%%" % (100.0 * x)


def systemctl(*args):
    return subprocess.call(["systemctl"] + list(args))


def service_known():
    return subprocess.call(["systemctl", "cat", SERVICE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def wait_for_recognizer(conn, since, timeout=150):
    """Wait for a heartbeat newer than `since`; returns its info or None."""
    end = time.time() + timeout
    while time.time() < end:
        hb = repo.heartbeats(conn).get("recognizer")
        if hb and hb["ts"] > since:
            return hb["info"]
        time.sleep(1.0)
    return None


def chown_anpr(path):
    if os.geteuid() != 0:
        return
    try:
        pw = pwd.getpwnam("anpr")
    except KeyError:
        return
    for base, dirs, files in os.walk(path):
        for n in [base] + [os.path.join(base, x) for x in dirs + files]:
            os.lchown(n, pw.pw_uid, pw.pw_gid)


def need_root():
    if os.geteuid() != 0:
        sys.exit("run with sudo: it changes /var/lib/anpr/models and restarts %s" % SERVICE)


def restart_and_check(conn, use_service):
    if not use_service:
        return
    t0 = time.time()
    systemctl("restart", SERVICE)
    print("waiting for the recognizer to load the models ...")
    info = wait_for_recognizer(conn, t0)
    if info is None:
        print("WARNING: the recognizer did not report back within 150 s. Check: journalctl -u %s -n 50" % SERVICE)
    elif "tensorrt" not in (info.get("backends") or []):
        print("WARNING: the recognizer runs without TensorRT (%s). Consider: rollback" % info.get("backends"))
    else:
        print("recognizer running with %s" % " / ".join(info["backends"]))


# ---- commands ----------------------------------------------------------------------------------

def cmd_list(paths, conn, args):
    versions = manage.list_versions(paths.models)
    if not versions:
        print("no model versions in %s" % paths.models)
    for v in versions:
        m = v["meta"]
        mark = "*" if v["active"] else ("p" if v["previous"] else " ")
        acc = m.get("local_eval", {}).get("after", {}).get("plate_acc")
        print("%s %-34s %-10s %s%s" % (mark, v["name"], "complete" if v["complete"] else "INCOMPLETE",
                                       m.get("source", ""), ("  local acc " + pct(acc)) if acc is not None else ""))
    print("(* active, p previous)")


def cmd_evaluate(paths, conn, args):
    cur = os.path.join(paths.models, "current")
    items = manage.dataset_items(conn, paths.data)
    if not items:
        sys.exit("the local dataset is empty: label some images on the Review page first")
    print("local dataset: %d plates" % len(items))
    res = manage.evaluate(os.path.join(cur, manage.OCR_ONNX), os.path.join(cur, manage.OCR_CONFIG), items)
    print("current model : plates %s  countries %s" % (pct(res["plate_acc"]), pct(res["country_acc"])))
    if args.package:
        import tempfile
        work = tempfile.mkdtemp(prefix="anpr-eval-")
        try:
            onnx, cfg, _extra = manage.unpack(args.package, work)
            manage.check_plate_config(cfg, os.path.join(cur, manage.OCR_CONFIG))
            data, _rep = manage.prepare_ocr_onnx(open(onnx, "rb").read())
            prepared = os.path.join(work, "new.onnx")
            with open(prepared, "wb") as fh:
                fh.write(data)
            new = manage.evaluate(prepared, cfg, items)
            print("new model     : plates %s  countries %s" % (pct(new["plate_acc"]), pct(new["country_acc"])))
        finally:
            shutil.rmtree(work, ignore_errors=True)


def cmd_install(paths, conn, args):
    if not args.no_service:
        need_root()
    cur = os.path.realpath(os.path.join(paths.models, "current"))
    if not os.path.isdir(cur):
        sys.exit("no current model version in %s (run deploy/setup_jetson.sh first)" % paths.models)
    work = manage.temp_workdir(paths.models)
    use_service = service_known() and not args.no_service
    stopped = False
    vdir = None
    try:
        print("1/6 checking the package")
        onnx, cfg, extra = manage.unpack(args.package, work)
        manage.check_plate_config(cfg, os.path.join(cur, manage.OCR_CONFIG))
        with open(onnx, "rb") as fh:
            data, report = manage.prepare_ocr_onnx(fh.read())
        prepared = os.path.join(work, "new.onnx")
        with open(prepared, "wb") as fh:
            fh.write(data)
        print("    ONNX ok (%d nodes; input %s -> float, opset %s -> %d)" % (
            report["nodes"], report["input_type_was"], report["opset_was"], manage.TARGET_OPSET))

        print("2/6 measuring accuracy on the local dataset (CPU)")
        items = manage.dataset_items(conn, paths.data)
        before = after = None
        if items:
            before = manage.evaluate(os.path.join(cur, manage.OCR_ONNX), os.path.join(cur, manage.OCR_CONFIG), items)
            after = manage.evaluate(prepared, cfg, items)
            print("    %d plates   current %s   new %s   (countries %s -> %s)" % (
                len(items), pct(before["plate_acc"]), pct(after["plate_acc"]),
                pct(before["country_acc"]), pct(after["country_acc"])))
            print("    note: plates the model was trained on are included, so this is a sanity check;"
                  " the notebook's validation numbers are the real measure")
            if after["plate_acc"] < before["plate_acc"] - ACCURACY_TOLERANCE and not args.force:
                raise ModelError("the new model reads fewer local plates correctly; not installed (--force to override)")
        else:
            print("    the local dataset is empty: no local measurement")
        if extra:
            print("    notebook results: %s" % json.dumps(extra.get("summary", extra), sort_keys=True)[:300])

        if not args.yes:
            ans = input("Install it? The gate stays at 0 for about 4 minutes while the engine is built. [y/N] ")
            if ans.strip().lower() not in ("y", "yes", "s", "sim"):
                print("not installed")
                return

        name = manage.new_version_name(paths.models, args.label)
        meta = {"name": name, "source": os.path.basename(args.package), "installed_at": time.time(),
                "based_on": os.path.basename(cur), "prepare": report, "notebook": extra,
                "local_eval": {"before": before, "after": after}, "status": "building"}
        vdir = manage.stage_version(paths.models, cur, data, cfg, meta, name)
        print("3/6 new version %s" % name)

        if use_service:
            print("4/6 stopping %s and building the TensorRT engine (about 3 minutes)" % SERVICE)
            systemctl("stop", SERVICE)
            stopped = True
        else:
            print("4/6 building the TensorRT engine (about 3 minutes)")
        env = dict(os.environ, DET_SIZES=str(DETECTOR_SIZE))  # detector engine is copied and up to date
        rc = subprocess.call([os.path.join(ROOT, "tools", "build_engines.sh"), vdir, vdir], env=env, cwd=ROOT)
        if rc != 0:
            raise ModelError("the TensorRT engine build failed; see %s/*.engine.log" % vdir)

        print("5/6 testing the new version with TensorRT")
        backends, texts = manage.smoke_test(vdir, SMOKE_IMAGE)
        print("    backends %s, read %s on the test photo" % (" / ".join(backends), texts or "nothing"))
        if "tensorrt" not in backends:
            raise ModelError("the new version did not load with TensorRT")
        meta.update(status="ready", smoke={"backends": backends, "texts": texts})
        manage.write_meta(vdir, meta)
        chown_anpr(vdir)

        print("6/6 switching to %s" % name)
        old = manage.activate(paths.models, name)
        repo.audit(conn, None, "model_installed", {"version": name, "previous": os.path.basename(old or ""),
                                                   "source": meta["source"], "via": "cli"})
        print("installed. Previous version kept: %s (undo with: rollback)" % os.path.basename(old or "-"))
    except ModelError as exc:
        if vdir:
            m = manage.read_meta(vdir)
            m["status"] = "failed: %s" % exc
            manage.write_meta(vdir, m)
            chown_anpr(vdir)
        sys.exit("NOT INSTALLED: %s" % exc)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if stopped:  # always bring the recognizer back (on the new version if it was activated)
            restart_and_check(conn, use_service)


def cmd_activate(paths, conn, args):
    need_root()
    try:
        old = manage.activate(paths.models, args.version)
    except ModelError as exc:
        sys.exit(str(exc))
    repo.audit(conn, None, "model_activated", {"version": args.version, "previous": old, "via": "cli"})
    print("active: %s (previous: %s)" % (args.version, old))
    restart_and_check(conn, service_known())


def cmd_rollback(paths, conn, args):
    need_root()
    try:
        prev = manage.rollback(paths.models)
    except ModelError as exc:
        sys.exit(str(exc))
    repo.audit(conn, None, "model_rollback", {"version": prev, "via": "cli"})
    print("active again: %s" % prev)
    restart_and_check(conn, service_known())


def main():
    ap = argparse.ArgumentParser(description="ANPR model versions")
    ap.add_argument("--data-dir")
    ap.add_argument("--shm-dir")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    e = sub.add_parser("evaluate")
    e.add_argument("package", nargs="?")
    i = sub.add_parser("install")
    i.add_argument("package")
    i.add_argument("--label", help="short name added to the version folder")
    i.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    i.add_argument("--force", action="store_true", help="install even if it reads fewer local plates")
    i.add_argument("--no-service", action="store_true", help="do not stop/restart anpr-recognizer (tests)")
    a = sub.add_parser("activate")
    a.add_argument("version")
    sub.add_parser("rollback")
    args = ap.parse_args()
    # line-buffered output so our steps and the engine build log appear in order
    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", 1)
    if not args.cmd:
        ap.print_help()
        return
    paths = Paths(args.data_dir, args.shm_dir)
    conn = db.connect(paths.db)
    try:
        {"list": cmd_list, "evaluate": cmd_evaluate, "install": cmd_install, "activate": cmd_activate,
         "rollback": cmd_rollback}[args.cmd](paths, conn, args)
    finally:
        conn.close()
        fix_db_owner(paths.db)


def fix_db_owner(db_path):
    """Under sudo, SQLite may have created anpr.db-wal/-shm as root; the services must own them."""
    if os.geteuid() != 0:
        return
    try:
        pw = pwd.getpwnam("anpr")
    except KeyError:
        return
    for f in (db_path, db_path + "-wal", db_path + "-shm"):
        if os.path.exists(f) and os.stat(f).st_uid == 0:
            os.chown(f, pw.pw_uid, pw.pw_gid)


if __name__ == "__main__":
    main()
