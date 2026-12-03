"""Runtime settings: defaults + overrides (docs/DESIGN.md sections 7 and 13).

Every setting has a default, a type and a one-line explanation (shown on the Settings
page). Overrides come from a store; services poll `snapshot()` and reload when the version
changes. Until the database exists (stage 4), `DefaultsStore` serves the defaults only.
"""

# key: (default, type, help)
SPEC = [
    # camera
    ("camera.device", "/dev/video0", str, "Video device of the USB webcam."),
    ("camera.width", 1920, int, "Capture width in pixels (MJPEG)."),
    ("camera.height", 1080, int, "Capture height in pixels (MJPEG)."),
    ("camera.fps", 30, int, "Frames per second requested from the camera."),
    ("camera.controls", {"focus_auto": 1, "exposure_auto": 3, "white_balance_temperature_auto": 1,
                         "backlight_compensation": 0}, dict,
     "V4L2 controls applied every time the camera opens (the webcam remembers the last values)."),
    # motion
    ("motion.analysis_fps", 10.0, float, "How many frames per second are checked for motion."),
    ("motion.pixel_delta", 25, int, "Grey-level change (0-255) for a pixel to count as changed."),
    ("motion.threshold", 0.01, float, "Fraction of changed pixels that means movement (0.01 = 1%)."),
    ("motion.hold_s", 2.0, float, "Seconds the movement state lasts after the last movement."),
    ("motion.background_alpha", 0.05, float, "How fast the background adapts (0-1)."),
    # capture
    ("capture.motion_fps", 5.0, float, "Images saved per second while there is movement."),
    ("capture.idle_fps", 0.5, float, "Images saved per second without movement (0 = off)."),
    ("capture.max_incoming", 50, int, "Stop saving when this many images wait to be processed."),
    ("capture.preview_fps", 2.0, float, "Preview images per second for the dashboard (kept in RAM)."),
    ("disk.min_free_gb", 2.0, float, "Stop saving images when the card has less free space than this."),
    # recognition (docs/DESIGN.md 7.3; values tuned on recordings, see docs/PLAN.md)
    ("recognition.det_threshold", 0.4, float, "Minimum detector score for a plate box (0-1)."),
    ("recognition.crop_margin", 0.08, float, "Extra border around the plate box before reading it (0.08 = 8%)."),
    ("recognition.max_plates", 3, int, "Plates read per image at most."),
    ("recognition.min_ocr_conf", 0.60, float,
     "A read counts as a vote only if every character is at least this sure (0-1)."),
    ("recognition.votes_k", 3, int, "Equal reads needed before deciding."),
    ("recognition.consensus", 0.60, float, "Share of the reads the winning text must have (0.6 = 60%)."),
    ("recognition.passage_gap_s", 1.5, float, "Seconds without a plate that end a passage."),
    ("recognition.passage_max_s", 15.0, float, "Longest passage in seconds."),
    ("recognition.cooldown_s", 10.0, float, "The same plate is not decided again within this many seconds."),
    ("recognition.noplate_enabled", False, bool,
     "Keep one image per minute when there is movement but no plate is found (to find detector misses)."),
    ("gate.open_seconds", 5.0, float, "How long the gate signal stays at 1 after an allowed plate."),
    # storage (docs/DESIGN.md 7.8; applied by anpr-housekeeper every 10 minutes)
    ("storage.images_budget_gb", 8.0, float, "Space all saved images may use together; the oldest are removed above it."),
    ("storage.events_keep_days", 90, int, "Days the plate photo of each decision is kept."),
    ("storage.failed_quota_gb", 3.0, float, "Space for images waiting for review; the oldest are removed above it."),
    ("storage.dataset_warn_gb", 2.0, float, "Warn on the dashboard when the training data is larger than this."),
    ("storage.orphan_minutes", 10, int, "Unprocessed or test images older than this many minutes are removed."),
]

# Allowed range (inclusive) for numbers; values outside are refused with a clear message.
RANGES = {
    "camera.width": (160, 4096), "camera.height": (120, 2160), "camera.fps": (1, 60),
    "motion.analysis_fps": (1.0, 30.0), "motion.pixel_delta": (1, 255), "motion.threshold": (0.0001, 0.5),
    "motion.hold_s": (0.0, 30.0), "motion.background_alpha": (0.001, 1.0),
    "capture.motion_fps": (0.5, 15.0), "capture.idle_fps": (0.0, 5.0), "capture.max_incoming": (5, 500),
    "capture.preview_fps": (0.0, 10.0), "disk.min_free_gb": (0.5, 50.0),
    "recognition.det_threshold": (0.05, 0.99), "recognition.crop_margin": (0.0, 0.5),
    "recognition.max_plates": (1, 10), "recognition.min_ocr_conf": (0.0, 1.0), "recognition.votes_k": (1, 10),
    "recognition.consensus": (0.5, 1.0), "recognition.passage_gap_s": (0.3, 10.0),
    "recognition.passage_max_s": (2.0, 120.0), "recognition.cooldown_s": (0.0, 600.0),
    "gate.open_seconds": (0.5, 120.0),
    "storage.images_budget_gb": (0.5, 200.0), "storage.events_keep_days": (1, 3650),
    "storage.failed_quota_gb": (0.1, 100.0), "storage.dataset_warn_gb": (0.1, 100.0),
    "storage.orphan_minutes": (2, 1440),
}

DEFAULTS = dict((k, d) for k, d, _, _ in SPEC)
TYPES = dict((k, t) for k, _, t, _ in SPEC)
HELP = dict((k, h) for k, _, _, h in SPEC)


def coerce(key, value):
    """Convert value to the setting's type; raises ValueError/TypeError when impossible."""
    t = TYPES[key]
    if t is dict:
        if not isinstance(value, dict):
            raise TypeError("%s must be an object" % key)
        return dict(value)
    if t is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "on", "off"):
            return value.strip().lower() in ("true", "1", "on")
        raise ValueError("%s must be true or false" % key)
    if t is int and isinstance(value, float) and not value.is_integer():
        raise ValueError("%s must be a whole number" % key)
    if t in (int, float) and isinstance(value, str):
        value = value.strip().replace(",", ".")
        if t is int and value.endswith(".0"):
            value = value[:-2]
    try:
        out = t(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be %s" % (key, "a whole number" if t is int else "a number" if t is float else "text"))
    if t is str:
        out = out.strip()
        if not out:
            raise ValueError("%s cannot be empty" % key)
    rng = RANGES.get(key)
    if rng and not (rng[0] <= out <= rng[1]):
        raise ValueError("%s must be between %s and %s" % (key, rng[0], rng[1]))
    return out


def merged(overrides):
    out = dict(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k in TYPES:
            try:
                out[k] = coerce(k, v)
            except (TypeError, ValueError):
                pass  # keep the default for an invalid stored value
    return out


class DefaultsStore(object):
    """Settings source with no overrides."""

    def snapshot(self):
        return 0, dict(DEFAULTS)


class StaticStore(object):
    """Fixed overrides (tests, command-line runs)."""

    def __init__(self, overrides=None, version=1):
        self.overrides = dict(overrides or {})
        self.version = version

    def set(self, key, value):
        self.overrides[key] = value
        self.version += 1

    def snapshot(self):
        return self.version, merged(self.overrides)
