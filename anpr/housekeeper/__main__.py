"""anpr-housekeeper entry point (one run; started every 10 minutes by anpr-housekeeper.timer)."""
import argparse
import logging

from anpr.common.paths import Paths
from anpr.housekeeper.service import Housekeeper
from anpr.storage import db, repo


def main():
    ap = argparse.ArgumentParser(description="ANPR disk budget and clean-up (one run)")
    ap.add_argument("--data-dir")
    ap.add_argument("--shm-dir")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    paths = Paths(args.data_dir, args.shm_dir).ensure()
    conn = db.connect(paths.db)
    _version, settings = repo.DbSettingsStore(conn).snapshot()
    Housekeeper(paths, conn, settings).run()


if __name__ == "__main__":
    main()
