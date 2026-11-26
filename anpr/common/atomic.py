"""Atomic file writes: write to a temporary name in the same directory, then rename.

Readers (the recognizer, the web server) therefore never see half-written files. Files
being written end in `.tmp` and are ignored by everyone else.
"""
import json
import os

TMP_SUFFIX = ".tmp"


def write_bytes(path, data, fsync=False):
    tmp = path + TMP_SUFFIX
    with open(tmp, "wb") as fh:
        fh.write(data)
        if fsync:
            fh.flush()
            os.fsync(fh.fileno())
    os.rename(tmp, path)


def write_json(path, obj, fsync=False):
    write_bytes(path, json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"), fsync)


def read_json(path, default=None):
    try:
        with open(path, "rb") as fh:
            return json.loads(fh.read().decode("utf-8"))
    except (IOError, OSError, ValueError):
        return default
