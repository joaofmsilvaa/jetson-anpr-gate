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
]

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
    if t is int and isinstance(value, float) and not value.is_integer():
        raise ValueError("%s must be an integer" % key)
    return t(value)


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
