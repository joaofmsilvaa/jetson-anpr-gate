"""Filesystem layout (docs/DESIGN.md section 6).

Data lives under ANPR_DATA_DIR (default /var/lib/anpr); volatile state under ANPR_SHM_DIR
(default /dev/shm/anpr) so previews and status never touch the SD card.
"""
import os

DEFAULT_DATA_DIR = "/var/lib/anpr"
DEFAULT_SHM_DIR = "/dev/shm/anpr"


class Paths(object):
    def __init__(self, data_dir=None, shm_dir=None):
        self.data = os.path.abspath(data_dir or os.environ.get("ANPR_DATA_DIR") or DEFAULT_DATA_DIR)
        self.shm = os.path.abspath(shm_dir or os.environ.get("ANPR_SHM_DIR") or DEFAULT_SHM_DIR)
        j = os.path.join
        self.db = j(self.data, "anpr.db")
        self.incoming = j(self.data, "incoming")
        self.jobs = j(self.data, "jobs")
        self.work = j(self.data, "work")  # images taken from incoming/ by the recognizer
        self.failed = j(self.data, "failed")
        self.events = j(self.data, "events")
        self.dataset = j(self.data, "dataset")
        self.dataset_images = j(self.dataset, "images")
        self.models = j(self.data, "models")
        self.preview = j(self.shm, "preview.jpg")
        self.capture_status = j(self.shm, "capture.json")
        self.gate_state = j(self.shm, "gate.json")

    def ensure(self):
        for d in (self.data, self.shm, self.incoming, self.jobs, self.work, self.failed, self.events,
                  self.dataset_images, self.models):
            if not os.path.isdir(d):
                os.makedirs(d)
        return self
