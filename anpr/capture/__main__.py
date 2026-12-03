"""Run the capture service: python -m anpr.capture [--source camera|video:F|folder:D[@fps]]"""
import argparse
import json
import logging

from anpr.capture.service import CaptureService, install_signal_handlers
from anpr.common.paths import Paths
from anpr.common.settings import DefaultsStore, StaticStore
from anpr.storage import db, repo
from anpr.storage.repo import DbSettingsStore


def main():
    ap = argparse.ArgumentParser(description="ANPR capture service")
    ap.add_argument("--source", default="camera", help="camera | video:<file> | folder:<dir>[@fps]")
    ap.add_argument("--data-dir", help="default $ANPR_DATA_DIR or /var/lib/anpr")
    ap.add_argument("--shm-dir", help="default $ANPR_SHM_DIR or /dev/shm/anpr")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override a setting, e.g. --set camera.width=1280")
    ap.add_argument("--duration", type=float, help="stop after N seconds (tests)")
    ap.add_argument("--no-db", action="store_true", help="defaults only, no database (no heartbeat)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    paths = Paths(args.data_dir, args.shm_dir).ensure()
    conn = None
    if args.no_db:
        store = DefaultsStore()
    else:
        conn = db.connect(paths.db)
        store = DbSettingsStore(conn)
    if args.set:  # command-line overrides on top of the stored settings (tests, experiments)
        overrides = dict(store.snapshot()[1])
        for item in args.set:
            k, _, v = item.partition("=")
            try:
                overrides[k] = json.loads(v)
            except ValueError:
                overrides[k] = v
        store = StaticStore(overrides)
    heartbeat_fn = (lambda st: repo.heartbeat(conn, "capture", st)) if conn is not None else None
    service = CaptureService(paths, store, args.source, heartbeat_fn=heartbeat_fn)
    install_signal_handlers(service)
    service.run(duration=args.duration)


if __name__ == "__main__":
    main()
