"""Stage 7 admin pages: Settings, Users, Audit log, power mode (docs/DESIGN.md 7.6).

Only role 'admin' may open them. Every change is written to the audit log.
"""
import csv
import io
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile

from flask import flash, redirect, render_template, request, send_file, url_for
from werkzeug.security import generate_password_hash

from anpr.common import settings as settings_mod
from anpr.inference.regions import ISO_REGION
from anpr.storage import repo
from anpr.web.strings import SETTING_GROUPS, SETTING_LABELS, t

USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,32}$")
MIN_PASSWORD = 8
AUDIT_PAGE = 50
POWER_MODES = {"0": "MAXN (10 W)", "1": "5W"}
NVPMODEL = "/usr/sbin/nvpmodel"


def setting_groups():
    """[(group label, [(key, label, help, default, type name)])] in SPEC order."""
    groups = []
    for prefixes, label in SETTING_GROUPS:
        prefixes = (prefixes,) if isinstance(prefixes, str) else prefixes
        items = []
        for key, default, typ, help_ in settings_mod.SPEC:
            if key.split(".", 1)[0] in prefixes:
                items.append({"key": key, "label": SETTING_LABELS.get(key, key), "help": help_, "default": default,
                              "type": typ.__name__, "range": settings_mod.RANGES.get(key)})
        if items:
            groups.append((label, items))
    return groups


def display_value(value):
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


def register(app, h):
    admin = h.login_required(role="admin")
    register_dataset(app, h)

    # ---- settings -----------------------------------------------------------------------------
    @app.route("/settings", methods=["GET", "POST"])
    @admin
    def settings_page():
        conn = h.get_db()
        current = h.settings()
        overrides = repo.settings_overrides(conn)
        errors, form = {}, {}
        if request.method == "POST":
            changes = {}
            for key, default, typ, _help in settings_mod.SPEC:
                if typ is bool:
                    raw = request.form.get(key) == "on"
                else:
                    raw = request.form.get(key)
                    if raw is None:
                        continue
                    form[key] = raw
                try:
                    value = json.loads(raw) if typ is dict else raw
                    value = settings_mod.coerce(key, value)
                except ValueError as exc:
                    errors[key] = str(exc).replace(key, SETTING_LABELS.get(key, key)) if "must" in str(exc) or "cannot" in str(exc) \
                        else t("settings_bad_json")
                    continue
                except TypeError:
                    errors[key] = t("settings_bad_json")
                    continue
                if value != current[key]:
                    changes[key] = None if value == default else value
            if errors:
                flash(t("settings_errors", n=len(errors)), "error")
                return render_template("settings.html", groups=setting_groups(), current=current, overrides=overrides,
                                       errors=errors, form=form, display=display_value), 400
            if changes:
                repo.save_settings(conn, changes, h.current_user()["id"])
                h.audit("settings_changed", changes=dict((k, {"from": current[k],
                                                               "to": v if v is not None else settings_mod.DEFAULTS[k]})
                                                          for k, v in changes.items()))
                flash(t("settings_saved", n=len(changes)), "ok")
            else:
                flash(t("settings_unchanged"), "info")
            return redirect(url_for("settings_page"))
        return render_template("settings.html", groups=setting_groups(), current=current, overrides=overrides,
                               errors=errors, form=form, display=display_value)

    @app.route("/settings/reset/<key>", methods=["POST"])
    @admin
    def settings_reset(key):
        if key not in settings_mod.DEFAULTS:
            flash(t("not_found"), "error")
            return redirect(url_for("settings_page"))
        before = h.settings()[key]
        repo.save_settings(h.get_db(), {key: None}, h.current_user()["id"])
        h.audit("settings_changed", changes={key: {"from": before, "to": settings_mod.DEFAULTS[key]}})
        flash(t("settings_reset_done", name=SETTING_LABELS.get(key, key)), "ok")
        return redirect(url_for("settings_page") + "#" + key.replace(".", "-"))

    # ---- users ------------------------------------------------------------------------------------
    def users_view(status=200, form=None):
        return render_template("users.html", users=repo.list_users(h.get_db()), form=form or {}), status

    @app.route("/users")
    @admin
    def users():
        return users_view()

    @app.route("/users/new", methods=["POST"])
    @admin
    def user_new():
        conn = h.get_db()
        f = request.form
        username = (f.get("username") or "").strip()
        role = f.get("role") if f.get("role") in ("admin", "operator") else "operator"
        pw = f.get("password") or ""
        form = {"username": username, "role": role}
        if not USERNAME_RE.match(username):
            flash(t("user_bad_name"), "error")
            return users_view(400, form)
        if repo.get_user_by_name(conn, username) is not None:
            flash(t("user_exists", name=username), "error")
            return users_view(400, form)
        if len(pw) < MIN_PASSWORD:
            flash(t("pw_too_short"), "error")
            return users_view(400, form)
        uid = repo.create_user(conn, username, generate_password_hash(pw), role, must_change_password=True)
        h.audit("user_created", user_id=uid, username=username, role=role)
        flash(t("user_created", name=username), "ok")
        return redirect(url_for("users"))

    def guard_last_admin(row, new_role=None, deactivate=False):
        """True when the change would leave no active administrator."""
        if row["role"] != "admin" or not row["active"]:
            return False
        losing = deactivate or (new_role is not None and new_role != "admin")
        return losing and repo.count_active_admins(h.get_db()) <= 1

    @app.route("/users/<int:user_id>/<action>", methods=["POST"])
    @admin
    def user_action(user_id, action):
        conn = h.get_db()
        row = repo.get_user(conn, user_id)
        me = h.current_user()
        if row is None:
            flash(t("not_found"), "error")
            return redirect(url_for("users"))
        name = row["username"]
        if action == "role":
            role = request.form.get("role")
            if role not in ("admin", "operator") or role == row["role"]:
                return redirect(url_for("users"))
            if guard_last_admin(row, new_role=role):
                flash(t("user_last_admin"), "error")
                return redirect(url_for("users"))
            repo.set_user_role(conn, user_id, role)
            h.audit("user_role_changed", user_id=user_id, username=name, before=row["role"], after=role)
            flash(t("user_role_saved", name=name, role=role), "ok")
        elif action in ("deactivate", "activate"):
            active = action == "activate"
            if not active and user_id == me["id"]:
                flash(t("user_not_self"), "error")
                return redirect(url_for("users"))
            if not active and guard_last_admin(row, deactivate=True):
                flash(t("user_last_admin"), "error")
                return redirect(url_for("users"))
            repo.set_user_active(conn, user_id, active)
            h.audit("user_activated" if active else "user_deactivated", user_id=user_id, username=name)
            flash(t("user_activated" if active else "user_deactivated", name=name), "ok")
        elif action == "password":
            pw = request.form.get("password") or ""
            if len(pw) < MIN_PASSWORD:
                flash(t("pw_too_short"), "error")
                return redirect(url_for("users"))
            repo.set_password(conn, user_id, generate_password_hash(pw), must_change=True)
            h.audit("user_password_reset", user_id=user_id, username=name)
            flash(t("user_password_reset", name=name), "ok")
        return redirect(url_for("users"))

    # ---- audit log --------------------------------------------------------------------------
    @app.route("/audit")
    @admin
    def audit_log():
        conn = h.get_db()
        action = request.args.get("action") or ""
        user_id = request.args.get("user", type=int)
        page = max(1, request.args.get("page", 1, type=int))
        rows, total = repo.list_audit(conn, action or None, user_id, AUDIT_PAGE, (page - 1) * AUDIT_PAGE)
        items = []
        for r in rows:
            try:
                details = json.loads(r["details_json"] or "{}")
            except ValueError:
                details = {"raw": r["details_json"]}
            items.append({"ts": r["ts"], "user": r["username"] or (t("audit_system") if r["user_id"] is None else "#%d" % r["user_id"]),
                          "action": r["action"], "details": details})
        pages = max(1, (total + AUDIT_PAGE - 1) // AUDIT_PAGE)
        args = dict((k, v) for k, v in (("action", action), ("user", user_id)) if v)
        return render_template("audit.html", items=items, total=total, page=page, pages=pages, args=args,
                               actions=repo.audit_actions(conn), users=repo.list_users(conn), action=action,
                               user_id=user_id)

    # ---- power mode ---------------------------------------------------------------------------
    @app.route("/system/power", methods=["POST"])
    @admin
    def power_mode():
        mode = request.form.get("mode")
        if mode not in POWER_MODES:
            flash(t("power_bad_mode"), "error")
            return redirect(url_for("system"))
        try:
            out = subprocess.run(["sudo", "-n", NVPMODEL, "-m", mode], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=20)
            ok = out.returncode == 0
            detail = out.stdout.decode("utf-8", "replace").strip()[-300:]
        except (OSError, subprocess.SubprocessError) as exc:
            ok, detail = False, str(exc)
        h.audit("power_mode_changed" if ok else "power_mode_failed", mode=POWER_MODES[mode], detail=detail if not ok else "")
        from anpr.web import sysinfo
        sysinfo.forget("power_mode")
        if ok:
            flash(t("power_changed", mode=POWER_MODES[mode]), "ok")
        else:
            flash(t("power_failed"), "error")
        return redirect(url_for("system"))


EXPORT_README = """Training data exported from the ANPR gate dashboard.

images/      plate crops as cut by the system (the same input the reading model sees)
labels.csv   image_path, plate_text, plate_region  (fast-plate-ocr annotations format;
             paths are relative to this file; plate_region uses the model's region names,
             "Unknown" when no country was given)

Use it with notebooks/finetune_ocr_colab.ipynb, then install the result on the Nano with:
  sudo /opt/anpr/venv/bin/python -m anpr.models install <package.zip>   (run in /opt/anpr/app)
"""


NOTEBOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "notebooks",
                        "finetune_ocr_colab.ipynb")


def build_export(paths, rows, out_path):
    """Write the dataset ZIP; returns (items written, items skipped because the image is missing)."""
    written = skipped = 0
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["image_path", "plate_text", "plate_region"])
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as zf:  # JPEGs do not compress further
        for r in rows:
            src = os.path.join(paths.data, r["crop_path"])
            if not os.path.exists(src):
                skipped += 1
                continue
            name = "images/" + os.path.basename(src)
            zf.write(src, name)
            w.writerow([name, r["plate_text"], ISO_REGION.get(r["country"] or "", "Unknown")])
            written += 1
        zf.writestr("labels.csv", buf.getvalue())
        zf.writestr("README.txt", EXPORT_README)
    return written, skipped


def register_dataset(app, h):
    admin = h.login_required(role="admin")
    paths = h.paths

    @app.route("/dataset")
    @admin
    def dataset_page():
        from anpr.models import manage
        from anpr.web import sysinfo
        conn = h.get_db()
        counts = [{"iso": r["country"] or "", "name": ISO_REGION.get(r["country"] or "", t("dataset_no_country")),
                   "n": r["n"]} for r in repo.dataset_counts(conn)]
        size, _files = sysinfo.dir_size(paths.dataset)
        versions = manage.list_versions(paths.models)
        for v in versions:
            v["local_acc"] = ((v["meta"].get("local_eval") or {}).get("after") or {}).get("plate_acc")
        return render_template("dataset.html", counts=counts, total=sum(c["n"] for c in counts), size=size,
                               versions=versions,
                               warn_gb=h.settings()["storage.dataset_warn_gb"])

    @app.route("/dataset/notebook.ipynb")
    @admin
    def dataset_notebook():
        return send_file(NOTEBOOK, mimetype="application/x-ipynb+json", as_attachment=True,
                         download_name=os.path.basename(NOTEBOOK), max_age=0)

    @app.route("/dataset/export.zip", methods=["POST"])
    @admin
    def dataset_export():
        rows = repo.dataset_rows(h.get_db())
        if not rows:
            flash(t("dataset_empty"), "error")
            return redirect(url_for("dataset_page"))
        fd, tmp = tempfile.mkstemp(prefix=".export-", suffix=".zip", dir=paths.data)
        os.close(fd)
        try:
            written, skipped = build_export(paths, rows, tmp)
        except Exception:
            os.remove(tmp)
            raise
        h.audit("dataset_exported", items=written, missing=skipped)
        # open, then unlink: the open file stays readable and nothing is left on the card,
        # even if the download is interrupted
        fh = open(tmp, "rb")
        os.remove(tmp)
        return send_file(fh, mimetype="application/zip", as_attachment=True,
                         download_name="anpr-dataset-%s.zip" % time.strftime("%Y%m%d-%H%M"), max_age=0)
