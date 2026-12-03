"""anpr-web: Flask dashboard (docs/DESIGN.md 7.6). Does no inference.

Security: PBKDF2 password hashes (werkzeug), signed HttpOnly/SameSite=Lax session cookie,
CSRF token on every POST, login rate limiting, audit log of every data change.
"""
import functools
import os
import secrets
import threading
import time

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request, send_file,
                   send_from_directory, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from anpr.common.paths import Paths
from anpr.inference.regions import REGION_ISO
from anpr.logic import plates as plate_rules
from anpr.storage import db, repo
from anpr.web import health, views_admin, views_ops
from anpr.web.strings import T, t

GATE_REFUSAL_SHOW_S = 5.0     # red "not allowed" shown this long after a refusal
LOGIN_MAX_FAILS, LOGIN_WINDOW_S, LOGIN_LOCK_S = 5, 300, 60
MIN_PASSWORD = 8
PAGE_SIZE = 50
MEDIA_DIRS = ("events", "failed", "jobs", "dataset")

COUNTRIES = sorted(((iso, name) for name, iso in REGION_ISO.items() if iso), key=lambda x: x[1])


class LoginLimiter(object):
    """In-memory failed-login counter per (username, address)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.fails = {}  # key -> [count, first_ts, locked_until]

    def locked_for(self, key, now):
        with self.lock:
            rec = self.fails.get(key)
            if rec and rec[2] > now:
                return int(rec[2] - now) + 1
        return 0

    def failed(self, key, now):
        with self.lock:
            rec = self.fails.get(key)
            if rec is None or now - rec[1] > LOGIN_WINDOW_S:
                rec = [0, now, 0.0]
            rec[0] += 1
            if rec[0] >= LOGIN_MAX_FAILS:
                rec = [0, now, now + LOGIN_LOCK_S]
            self.fails[key] = rec

    def succeeded(self, key):
        with self.lock:
            self.fails.pop(key, None)


def load_secret_key(path):
    """Persistent random key (0600) so sessions survive restarts."""
    try:
        with open(path, "rb") as fh:
            key = fh.read()
            if len(key) >= 32:
                return key
    except IOError:
        pass
    key = secrets.token_bytes(48)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    return key


def create_app(paths=None, testing=False):
    paths = (paths or Paths()).ensure()
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=load_secret_key(os.path.join(paths.data, "secret_key")),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=12 * 3600,
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        TESTING=testing,
        SEND_FILE_MAX_AGE_DEFAULT=300,
    )
    app.paths = paths
    app.limiter = LoginLimiter()
    db.connect(paths.db).close()  # run migrations once at start

    # ---- per-request database ------------------------------------------------------------
    def get_db():
        if "db" not in g:
            g.db = db.connect(paths.db)
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    def settings():
        return repo.DbSettingsStore(get_db()).snapshot()[1]

    def current_user():
        if "user" not in g:
            uid = session.get("uid")
            row = repo.get_user(get_db(), uid) if uid else None
            g.user = row if row is not None and row["active"] else None
        return g.user

    def audit(action, **details):
        u = current_user()
        repo.audit(get_db(), u["id"] if u else None, action, details)

    # ---- CSRF --------------------------------------------------------------------------------
    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    @app.before_request
    def check_csrf():
        if request.method == "POST":
            sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                if request.path.startswith("/api/"):
                    return jsonify(error=t("csrf_failed")), 400
                flash(t("csrf_failed"), "error")
                return redirect(request.path)

    # ---- auth decorators -------------------------------------------------------------------------
    def login_required(view=None, role=None):
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a, **kw):
                u = current_user()
                if u is None:
                    if request.path.startswith("/api/"):
                        return jsonify(error=t("login_required")), 401
                    flash(t("login_required"), "info")
                    return redirect(url_for("login", next=request.path))
                if u["must_change_password"] and request.endpoint not in ("password", "logout"):
                    return redirect(url_for("password"))
                if role and u["role"] != role:
                    abort(403)
                return fn(*a, **kw)
            return wrapper
        return deco(view) if view else deco

    @app.context_processor
    def inject():
        return {"T": T, "t": t, "csrf_token": csrf_token, "user": current_user(),
                "countries": COUNTRIES}

    @app.template_filter("dt")
    def fmt_time(ts, fmt="%Y-%m-%d %H:%M:%S"):
        return time.strftime(fmt, time.localtime(ts)) if ts else ""

    # ---- login / logout / password -------------------------------------------------------------
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            key = (username.lower(), request.remote_addr)
            now = time.time()
            wait = app.limiter.locked_for(key, now)
            if wait:
                flash(t("login_locked", seconds=wait), "error")
                return render_template("login.html", username=username), 429
            row = repo.get_user_by_name(get_db(), username)
            if row is None or not check_password_hash(row["password_hash"], password):
                app.limiter.failed(key, now)
                repo.audit(get_db(), row["id"] if row else None, "login_failed", {"username": username})
                flash(t("login_failed"), "error")
                return render_template("login.html", username=username), 401
            if not row["active"]:
                flash(t("login_inactive"), "error")
                return render_template("login.html", username=username), 403
            app.limiter.succeeded(key)
            session.clear()
            session.permanent = True
            session["uid"] = row["id"]
            repo.touch_login(get_db(), row["id"])
            repo.audit(get_db(), row["id"], "login", {})
            nxt = request.args.get("next") or ""
            if not nxt.startswith("/") or nxt.startswith("//"):
                nxt = url_for("live")
            return redirect(nxt)
        return render_template("login.html", username="")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        flash(t("logged_out"), "info")
        return redirect(url_for("login"))

    @app.route("/password", methods=["GET", "POST"])
    @login_required
    def password():
        u = current_user()
        if request.method == "POST":
            cur = request.form.get("current") or ""
            new = request.form.get("new") or ""
            rep = request.form.get("repeat") or ""
            error = None
            if not check_password_hash(u["password_hash"], cur):
                error = "pw_wrong_current"
            elif len(new) < MIN_PASSWORD:
                error = "pw_too_short"
            elif new != rep:
                error = "pw_mismatch"
            elif new == cur:
                error = "pw_same"
            if error:
                flash(t(error), "error")
                return render_template("password.html"), 400
            repo.set_password(get_db(), u["id"], generate_password_hash(new), must_change=False)
            audit("password_changed")
            flash(t("pw_changed"), "ok")
            return redirect(url_for("live"))
        return render_template("password.html")

    @app.route("/healthz")
    def healthz():
        """Unauthenticated liveness probe (used by the service's own watchdog thread)."""
        get_db().execute("SELECT 1").fetchone()
        return "ok", 200, {"Content-Type": "text/plain", "Cache-Control": "no-store"}

    # ---- live ------------------------------------------------------------------------------------
    @app.route("/")
    def index():
        return redirect(url_for("live"))

    @app.route("/live")
    @login_required
    def live():
        return render_template("live.html")

    def event_dict(row):
        if row is None:
            return None
        return {"id": row["id"], "ts": row["ts"], "time": fmt_time(row["ts"], "%H:%M:%S"),
                "date": fmt_time(row["ts"], "%Y-%m-%d"),
                "plate": row["plate_text"], "country": row["country"] or "",
                "country_prob": row["country_prob"], "confidence": row["ocr_conf"], "votes": row["votes"],
                "decision": row["decision"], "reason": row["reason"], "source": row["source"],
                "reason_text": t("reason_" + row["reason"]) if ("reason_" + row["reason"]) in T else row["reason"],
                "thumb": url_for("media", rel=row["thumb_path"]) if row["thumb_path"] else None,
                "latency_ms": row["latency_ms"], "in_list": row["plate_id"] is not None}

    def gate_view(conn, now, hlth):
        gate = repo.get_gate(conn, now)
        last = repo.get_event(conn, gate["event_id"]) if gate["event_id"] else None
        if hlth["recognition"]["level"] == "bad":
            display = "unknown"
        elif gate["state"] == 1:
            display = "open"
        elif last is not None and last["decision"] == 0 and gate["since"] and now - gate["since"] < GATE_REFUSAL_SHOW_S:
            display = "refused"
        else:
            display = "closed"
        return dict(gate, display=display, event=event_dict(last))

    @app.route("/api/live")
    @login_required
    def api_live():
        conn = get_db()
        now = time.time()
        hlth = health.collect(conn, paths, settings(), now)
        return jsonify(now=now, gate=gate_view(conn, now, hlth), health=hlth,
                       events=[event_dict(r) for r in repo.recent_events(conn, 10, source="camera")],
                       preview=os.path.exists(paths.preview))

    @app.route("/api/gate")
    @login_required
    def api_gate():
        g_ = repo.get_gate(get_db())
        return jsonify(state=g_["state"], since=g_["since"], event_id=g_["event_id"])

    @app.route("/preview.jpg")
    @login_required
    def preview():
        if not os.path.exists(paths.preview):
            abort(404)
        resp = send_file(paths.preview, mimetype="image/jpeg", max_age=0)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/media/<path:rel>")
    @login_required
    def media(rel):
        # Serve only inside the allowed top folders; send_from_directory alone would accept
        # "events/../anpr.db" because the result is still under the data dir.
        top, _, sub = rel.partition("/")
        if top not in MEDIA_DIRS or not sub:
            abort(404)
        return send_from_directory(os.path.join(paths.data, top), sub, max_age=3600)

    # ---- plates -------------------------------------------------------------------------------
    @app.route("/plates")
    @login_required
    def plates_list():
        q = (request.args.get("q") or "").strip()
        status = request.args.get("status") or ""
        page = max(1, request.args.get("page", 1, type=int))
        offset = (page - 1) * PAGE_SIZE
        rows, total = repo.list_plates(get_db(), q, status or None, PAGE_SIZE, offset)  # LIKE ignores case
        norm = plate_rules.normalize(q)
        if q and not rows and norm and norm != q:  # "koo 990" -> KOO990
            rows, total = repo.list_plates(get_db(), norm, status or None, PAGE_SIZE, offset)
        pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        return render_template("plates.html", rows=rows, total=total, q=q, status=status, page=page, pages=pages)

    def plate_form_values():
        f = request.form
        return {"plate_text": plate_rules.normalize(f.get("plate_text")),
                "country": (f.get("country") or "").upper() or None,
                "owner_name": (f.get("owner_name") or "").strip() or None,
                "notes": (f.get("notes") or "").strip() or None,
                "status": f.get("status") if f.get("status") in ("allowed", "blocked") else "allowed"}

    def save_plate(values, plate_id=None):
        """Validate and save; returns (ok, error_key)."""
        conn = get_db()
        text = values["plate_text"]
        if not plate_rules.is_valid(text):
            return False, t("plate_invalid")
        other = repo.lookup_plate(conn, text)
        if other is not None and other["id"] != plate_id:
            return False, t("plate_exists", plate=text)
        u = current_user()
        if plate_id is None:
            plate_id = repo.add_plate(conn, text, values["status"], values["country"], values["owner_name"],
                                      values["notes"], u["id"])
            audit("plate_added", plate=text, status=values["status"], country=values["country"])
        else:
            before = repo.get_plate(conn, plate_id)
            repo.update_plate(conn, plate_id, text, values["status"], values["country"], values["owner_name"],
                              values["notes"])
            audit("plate_edited", plate=text, before={k: before[k] for k in ("plate_text", "status", "country")},
                  status=values["status"], country=values["country"])
        example = plate_rules.format_warning(text, values["country"])
        if example:
            flash(t("plate_format_warning", country=values["country"], example=example, plate=text), "warn")
        else:
            flash(t("plate_saved", plate=text), "ok")
        return True, None

    @app.route("/plates/new", methods=["GET", "POST"])
    @login_required
    def plate_new():
        if request.method == "POST":
            values = plate_form_values()
            ok, error = save_plate(values)
            if ok:
                return redirect(url_for("plates_list", q=values["plate_text"]))
            flash(error, "error")
            return render_template("plate_form.html", values=values, plate_id=None), 400
        values = {"plate_text": plate_rules.normalize(request.args.get("plate")),
                  "country": (request.args.get("country") or "").upper() or None,
                  "owner_name": None, "notes": None, "status": "allowed"}
        return render_template("plate_form.html", values=values, plate_id=None)

    @app.route("/plates/<int:plate_id>/edit", methods=["GET", "POST"])
    @login_required
    def plate_edit(plate_id):
        row = repo.get_plate(get_db(), plate_id)
        if row is None:
            flash(t("plate_not_found"), "error")
            return redirect(url_for("plates_list"))
        if request.method == "POST":
            values = plate_form_values()
            ok, error = save_plate(values, plate_id)
            if ok:
                return redirect(url_for("plates_list", q=values["plate_text"]))
            flash(error, "error")
            return render_template("plate_form.html", values=values, plate_id=plate_id), 400
        return render_template("plate_form.html", values=dict(row), plate_id=plate_id)

    @app.route("/plates/<int:plate_id>/delete", methods=["GET", "POST"])
    @login_required
    def plate_delete(plate_id):
        row = repo.get_plate(get_db(), plate_id)
        if row is None:
            flash(t("plate_not_found"), "error")
            return redirect(url_for("plates_list"))
        if request.method == "POST":
            repo.delete_plate(get_db(), plate_id)
            audit("plate_deleted", plate=row["plate_text"], status=row["status"])
            flash(t("plate_deleted", plate=row["plate_text"]), "ok")
            return redirect(url_for("plates_list"))
        return render_template("plate_delete.html", row=row)

    # ---- stage 6 pages (events, review, test image, system) ------------------------------------
    class Helpers(object):
        pass
    hlp = Helpers()
    hlp.paths, hlp.get_db, hlp.current_user, hlp.audit = paths, get_db, current_user, audit
    hlp.login_required, hlp.settings, hlp.event_dict, hlp.fmt_time = login_required, settings, event_dict, fmt_time
    views_ops.register(app, hlp)
    views_admin.register(app, hlp)

    # ---- errors ----------------------------------------------------------------------------------
    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("error.html", message=t("forbidden")), 403

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("error.html", message=t("not_found")), 404

    @app.errorhandler(500)
    def server_error(_e):
        return render_template("error.html", message=t("error_text")), 500

    return app
