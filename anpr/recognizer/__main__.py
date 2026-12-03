"""Run the recognizer service: python -m anpr.recognizer"""
import argparse
import logging
import os
import signal

from anpr.common.paths import Paths
from anpr.inference.reader import PlateReader
from anpr.recognizer.service import Recognizer
from anpr.storage import db
from anpr.storage.repo import DbSettingsStore

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main():
    ap = argparse.ArgumentParser(description="ANPR recognizer service")
    ap.add_argument("--data-dir", help="default $ANPR_DATA_DIR or /var/lib/anpr")
    ap.add_argument("--shm-dir", help="default $ANPR_SHM_DIR or /dev/shm/anpr")
    ap.add_argument("--models", default=os.environ.get("ANPR_MODELS_DIR", os.path.join(ROOT, "models", "prepared")))
    ap.add_argument("--engines", default=os.environ.get("ANPR_ENGINES_DIR", os.path.join(ROOT, "models", "engines")))
    ap.add_argument("--backend", default="auto", choices=["auto", "tensorrt", "cpu"])
    ap.add_argument("--duration", type=float, help="stop after N seconds (tests)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    paths = Paths(args.data_dir, args.shm_dir).ensure()
    conn = db.connect(paths.db)
    store = DbSettingsStore(conn)
    _, s = store.snapshot()
    reader = PlateReader.from_models_dir(args.models, args.engines, prefer=args.backend,
                                         det_threshold=s["recognition.det_threshold"],
                                         crop_margin=s["recognition.crop_margin"],
                                         max_plates=s["recognition.max_plates"])
    for w in reader.warnings:
        logging.warning("%s", w)
    rec = Recognizer(paths, conn, reader, store)
    signal.signal(signal.SIGTERM, rec.request_stop)
    signal.signal(signal.SIGINT, rec.request_stop)
    rec.run(duration=args.duration)


if __name__ == "__main__":
    main()
