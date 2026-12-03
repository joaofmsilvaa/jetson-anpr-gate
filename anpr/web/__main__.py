"""anpr-web entry point.

    python -m anpr.web serve [--host 0.0.0.0] [--port 8080]
    python -m anpr.web create-user <username> [--role admin|operator]   (asks the password)
"""
import argparse
import getpass
import logging
import sys

from werkzeug.security import generate_password_hash

from anpr.common.paths import Paths
from anpr.common.sdnotify import Notifier
from anpr.storage import db, repo


def serve(args):
    import threading
    import urllib.request
    import waitress
    from anpr.web.app import create_app

    paths = Paths(args.data_dir, args.shm_dir)
    app = create_app(paths)
    notifier = Notifier()

    probe = "http://127.0.0.1:%d/healthz" % args.port

    def heartbeat():
        """Ping the systemd watchdog only while the HTTP server really answers."""
        conn = db.connect(paths.db)
        while True:
            threading.Event().wait(min(5.0, notifier.watchdog_interval))
            try:
                with urllib.request.urlopen(probe, timeout=5) as resp:
                    alive = resp.status == 200
            except Exception as exc:
                logging.warning("self-check failed: %s", exc)
                alive = False
            if not alive:
                continue
            notifier.watchdog(force=True)
            try:
                repo.heartbeat(conn, "web", {"port": args.port})
            except Exception as exc:  # pragma: no cover
                logging.warning("heartbeat failed: %s", exc)

    th = threading.Thread(target=heartbeat)
    th.daemon = True
    th.start()
    notifier.ready("serving on %s:%d" % (args.host, args.port))  # READY before the loop; probe starts after 5 s
    logging.info("dashboard on http://%s:%d", args.host, args.port)
    waitress.serve(app, host=args.host, port=args.port, threads=6, ident="anpr")


def create_user(args):
    paths = Paths(args.data_dir, args.shm_dir).ensure()
    conn = db.connect(paths.db)
    if repo.get_user_by_name(conn, args.username):
        sys.exit("user %s already exists" % args.username)
    pw = args.password_stdin and sys.stdin.readline().rstrip("\n")
    if not pw:
        pw = getpass.getpass("Password for %s: " % args.username)
        if pw != getpass.getpass("Repeat password: "):
            sys.exit("passwords differ")
    if len(pw) < 8:
        sys.exit("password must have at least 8 characters")
    uid = repo.create_user(conn, args.username, generate_password_hash(pw), args.role,
                           must_change_password=args.must_change)
    repo.audit(conn, None, "user_created", {"username": args.username, "role": args.role, "via": "cli"})
    print("created %s user %s (id %d)" % (args.role, args.username, uid))


def main():
    ap = argparse.ArgumentParser(description="ANPR web dashboard")
    ap.add_argument("--data-dir")
    ap.add_argument("--shm-dir")
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    c = sub.add_parser("create-user")
    c.add_argument("username")
    c.add_argument("--role", default="admin", choices=["admin", "operator"])
    c.add_argument("--must-change", action="store_true", help="ask for a new password at first sign-in")
    c.add_argument("--password-stdin", action="store_true", help="read the password from stdin (scripts)")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    if args.cmd == "create-user":
        create_user(args)
    else:
        if args.cmd is None:
            args.host, args.port = "0.0.0.0", 8080
        serve(args)


if __name__ == "__main__":
    main()
