"""Stage 6 pages: Events, Review (failures -> dataset), Test image, System status.

Registered by app.create_app with its helpers (h.get_db, h.current_user, h.audit, h.login_required,
h.settings, h.event_dict, h.fmt_time, h.paths). The web process never runs inference: test images
go to jobs/ + test_jobs and the recognizer answers.
"""
import calendar
import imghdr
import json
import os
import secrets
import shutil
import time

from flask import abort, flash, jsonify, redirect, render_template, request, url_for

from anpr.logic import plates as plate_rules
from anpr.storage import repo
from anpr.web import health, sysinfo
from anpr.web.strings import T, t
from anpr.web.views_admin import POWER_MODES

EVENTS_PAGE = 50
JOB_KEEP_S = 3600          # uploaded test images are removed after an hour
JOB_STALE_S = 15.0         # pending longer than this while the recognizer is down -> tell the user
REASONS = ("low_confidence", "no_consensus", "invalid_text", "noplate", "too_late")


def _parse_day(value, end=False):
    """'YYYY-MM-DD' (local time) -> epoch seconds of 00:00 (or of the next day when end=True)."""
    try:
        tm = time.strptime(value, "%Y-%m-%d")
    except (TypeError, ValueError):
        return None
    ts = time.mktime(tm)
    return ts + 86400 if end else ts


def register(app, h):
    paths = h.paths

    def failed_files(row):
        """Image, crop and JSON of a failure (absolute paths that may not exist)."""
        out = []
        for rel in (row["image_path"], row["crop_path"]):
            if rel:
                out.append(os.path.join(paths.data, rel))
        if row["image_path"]:
            out.append(os.path.join(paths.data, row["image_path"])[:-4] + ".json")
        return out

    def remove_files(files):
        for f in files:
            try:
                os.remove(f)
            except OSError:
                pass

    @app.context_processor
    def inject_counts():
        u = h.current_user()
        return {"review_count": repo.count_pending_failures(h.get_db()) if u else 0}

    # ---- events ----------------------------------------------------------------------------
    @app.route("/events")
    @h.login_required
    def events():
        a = request.args
        f = {"from": a.get("from") or "", "to": a.get("to") or "", "plate": (a.get("plate") or "").strip(),
             "decision": a.get("decision") or "", "source": a.get("source") or ""}
        page = max(1, a.get("page", 1, type=int))
        dec = {"1": 1, "0": 0}.get(f["decision"])
        rows, total = repo.list_events(h.get_db(), _parse_day(f["from"]), _parse_day(f["to"], end=True),
                                       plate_rules.normalize(f["plate"]) or None, dec, f["source"] or None,
                                       EVENTS_PAGE, (page - 1) * EVENTS_PAGE)
        pages = max(1, (total + EVENTS_PAGE - 1) // EVENTS_PAGE)
        args = dict((k, v) for k, v in f.items() if v)
        return render_template("events.html", rows=[h.event_dict(r) for r in rows], total=total, f=f,
                               page=page, pages=pages, args=args)

    # ---- review --------------------------------------------------------------------------------
    @app.route("/review")
    @h.login_required
    def review():
        rows = repo.pending_failures(h.get_db(), 1)
        if rows:
            return redirect(url_for("review_item", failure_id=rows[0]["id"]))
        return render_template("review_empty.html")

    def next_after(row):
        prev_id, next_id = repo.neighbour_failures(h.get_db(), row)
        target = next_id or prev_id
        return redirect(url_for("review_item", failure_id=target) if target else url_for("review"))

    @app.route("/review/<int:failure_id>")
    @h.login_required
    def review_item(failure_id):
        conn = h.get_db()
        row = repo.get_failure(conn, failure_id)
        if row is None or row["status"] != "pending":
            flash(t("review_gone"), "info")
            return redirect(url_for("review"))
        try:
            meta = json.loads(row["meta_json"] or "{}")
        except ValueError:
            meta = {}
        prev_id, next_id = repo.neighbour_failures(conn, row)
        position = conn.execute("SELECT COUNT(*) FROM failures WHERE status = 'pending' AND (ts < ? OR (ts = ? AND id <= ?))",
                                (row["ts"], row["ts"], row["id"])).fetchone()[0]
        reads = sorted(meta.get("reads") or [], key=lambda r: -r.get("conf", 0))[:8]
        return render_template("review.html", row=row, meta=meta, reads=reads, prev_id=prev_id, next_id=next_id,
                               position=position, total=repo.count_pending_failures(conn),
                               guess=plate_rules.normalize(row["best_guess"]),
                               reason_text=t("fail_" + row["reason"]) if row["reason"] in REASONS else row["reason"])

    @app.route("/review/<int:failure_id>/save", methods=["POST"])
    @h.login_required
    def review_save(failure_id):
        conn = h.get_db()
        row = repo.get_failure(conn, failure_id)
        if row is None or row["status"] != "pending":
            flash(t("review_gone"), "info")
            return redirect(url_for("review"))
        text = plate_rules.normalize(request.form.get("plate_text"))
        country = (request.form.get("country") or "").upper() or None
        if not plate_rules.is_valid(text):
            flash(t("plate_invalid"), "error")
            return redirect(url_for("review_item", failure_id=failure_id))
        if not row["crop_path"] or not os.path.exists(os.path.join(paths.data, row["crop_path"])):
            flash(t("review_no_crop"), "error")
            return redirect(url_for("review_item", failure_id=failure_id))
        name = "%06d_%s.jpg" % (failure_id, text)
        dest = os.path.join(paths.dataset_images, name)
        shutil.copyfile(os.path.join(paths.data, row["crop_path"]), dest + ".tmp")
        os.rename(dest + ".tmp", dest)
        u = h.current_user()
        repo.add_dataset_item(conn, os.path.relpath(dest, paths.data), text, country, failure_id, u["id"])
        files = failed_files(row)
        repo.set_failure_status(conn, failure_id, "labeled", u["id"])
        remove_files(files)
        h.audit("failure_labeled", failure_id=failure_id, plate=text, country=country, guess=row["best_guess"])
        flash(t("review_saved", plate=text), "ok")
        return next_after(row)

    @app.route("/review/<int:failure_id>/discard", methods=["POST"])
    @h.login_required
    def review_discard(failure_id):
        conn = h.get_db()
        row = repo.get_failure(conn, failure_id)
        if row is None or row["status"] != "pending":
            flash(t("review_gone"), "info")
            return redirect(url_for("review"))
        files = failed_files(row)
        repo.set_failure_status(conn, failure_id, "discarded", h.current_user()["id"])
        remove_files(files)
        h.audit("failure_discarded", failure_id=failure_id, reason=row["reason"])
        flash(t("review_discarded"), "ok")
        return next_after(row)

    # ---- test image ------------------------------------------------------------------------------
    def prune_jobs(now):
        try:
            names = os.listdir(paths.jobs)
        except OSError:
            return
        for n in names:
            p = os.path.join(paths.jobs, n)
            try:
                if now - os.path.getmtime(p) > JOB_KEEP_S:
                    os.remove(p)
            except OSError:
                pass

    @app.route("/test", methods=["GET", "POST"])
    @h.login_required
    def test_image():
        if request.method == "POST":
            f = request.files.get("image")
            data = f.read() if f else b""
            kind = imghdr.what(None, data[:64]) if data else None
            if kind not in ("jpeg", "png"):
                flash(t("test_bad_file"), "error")
                return render_template("test.html"), 400
            now = time.time()
            prune_jobs(now)
            name = "test_%s_%s.%s" % (time.strftime("%Y%m%d-%H%M%S", time.localtime(now)), secrets.token_hex(4),
                                      "jpg" if kind == "jpeg" else "png")
            dest = os.path.join(paths.jobs, name)
            with open(dest + ".tmp", "wb") as fh:
                fh.write(data)
            os.rename(dest + ".tmp", dest)
            job_id = repo.create_test_job(h.get_db(), os.path.relpath(dest, paths.data), h.current_user()["id"])
            h.audit("test_image", job_id=job_id, bytes=len(data))
            return redirect(url_for("test_result", job_id=job_id))
        return render_template("test.html")

    @app.errorhandler(413)
    def too_large(_e):
        flash(t("test_too_large"), "error")
        return render_template("test.html"), 413

    def job_view(row, now):
        result = json.loads(row["result_json"]) if row["result_json"] else None
        stale = False
        if row["status"] == "pending" and now - row["ts"] > JOB_STALE_S:
            hb = repo.heartbeats(h.get_db()).get("recognizer")
            stale = hb is None or now - hb["ts"] > health.HEARTBEAT_STALE_S
        image = os.path.join(paths.data, row["image_path"])
        out = {"id": row["id"], "status": row["status"], "stale": stale, "result": result,
               "image": url_for("media", rel=row["image_path"]) if os.path.exists(image) else None}
        if result and result.get("reason"):
            r = result["reason"]
            out["reason_text"] = t("reason_" + r) if ("reason_" + r) in T else t("fail_" + r) if r in REASONS else r
        return out

    @app.route("/test/<int:job_id>")
    @h.login_required
    def test_result(job_id):
        row = repo.get_test_job(h.get_db(), job_id)
        if row is None:
            abort(404)
        return render_template("test_result.html", job=job_view(row, time.time()))

    @app.route("/api/test/<int:job_id>")
    @h.login_required
    def api_test(job_id):
        row = repo.get_test_job(h.get_db(), job_id)
        if row is None:
            return jsonify(error=t("not_found")), 404
        return jsonify(job_view(row, time.time()))

    # ---- system ------------------------------------------------------------------------------
    @app.route("/system")
    @h.login_required
    def system():
        conn = h.get_db()
        now = time.time()
        hb = repo.heartbeats(conn)
        services = []
        for name in ("capture", "recognizer", "web"):
            b = hb.get(name)
            age = (now - b["ts"]) if b else None
            services.append({"name": name, "age": age, "info": b["info"] if b else {},
                             "ok": age is not None and age <= health.HEARTBEAT_STALE_S})
        hour = int(now // 60) * 60 - 3600
        lat = sysinfo.latency_summary(repo.metrics_since(conn, hour))
        mem = sysinfo.memory()
        temps = health.read_temperatures()
        return render_template(
            "system.html", services=services, lat=lat, mem=mem, temps=sorted(temps.items()),
            temp_warn=health.TEMP_WARN_C, temp_crit=health.TEMP_CRIT_C,
            cpu=sysinfo.cpu_usage(), gpu=sysinfo.gpu_load(), power=sysinfo.power_rails(),
            power_mode=sysinfo.power_mode(), power_modes=POWER_MODES, storage=sysinfo.storage(paths, h.settings()), models=sysinfo.models_installed(paths),
            health=health.collect(conn, paths, h.settings(), now), now=now)
