"""System health for the dashboard: services (heartbeats), disk, temperature.

Each indicator is {"level": ok|warn|bad, "text": short words, "detail": technical detail}.
Levels are always shown with text and an icon, never by colour alone.
"""
import glob
import os
import time

from anpr.storage import repo
from anpr.web.strings import t

HEARTBEAT_STALE_S = 20.0
TEMP_WARN_C, TEMP_CRIT_C = 75.0, 85.0


def read_temperatures():
    """Thermal zones -> {name: celsius}. Jetson Nano exposes CPU/GPU/PLL/... zones in /sys."""
    temps = {}
    for zone in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(os.path.join(zone, "type")) as fh:
                name = fh.read().strip()
            with open(os.path.join(zone, "temp")) as fh:
                milli = int(fh.read().strip())
        except (IOError, OSError, ValueError):
            continue
        if name.lower().startswith("pmic") or milli <= 0 or milli > 150000:
            continue  # PMIC reports a fixed 50 C / 100 C; not a real sensor
        temps[name.replace("-therm", "")] = milli / 1000.0
    return temps


def disk_free(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize, st.f_blocks * st.f_frsize


def _service(hb, name, now):
    h = hb.get(name)
    if h is None:
        return None, None
    return now - h["ts"], h["info"]


def collect(conn, paths, settings, now=None):
    now = time.time() if now is None else now
    hb = repo.heartbeats(conn)
    out = {}

    age, info = _service(hb, "capture", now)
    if age is None or age > HEARTBEAT_STALE_S:
        out["camera"] = {"level": "bad", "text": t("health_stopped"),
                         "detail": "no capture heartbeat" if age is None else "last heartbeat %.0f s ago" % age}
    elif info.get("state") != "running":
        out["camera"] = {"level": "bad", "text": t("health_offline"), "detail": info.get("last_error") or ""}
    else:
        res = info.get("resolution") or ["?", "?"]
        out["camera"] = {"level": "ok", "text": t("health_ok"),
                         "detail": "%sx%s, %s fps" % (res[0], res[1], info.get("fps_in"))}

    age, info = _service(hb, "recognizer", now)
    if age is None or age > HEARTBEAT_STALE_S:
        out["recognition"] = {"level": "bad", "text": t("health_stopped"),
                              "detail": "no recognizer heartbeat" if age is None else "last heartbeat %.0f s ago" % age}
    elif "tensorrt" not in (info.get("backends") or []):
        out["recognition"] = {"level": "warn", "text": t("health_slow"),
                              "detail": "; ".join(info.get("warnings") or []) or "CPU backend"}
    else:
        out["recognition"] = {"level": "ok", "text": t("health_ok"),
                              "detail": "TensorRT, %s waiting" % info.get("pending", 0)}

    try:
        free, total = disk_free(paths.data)
        gb = free / 1024.0 ** 3
        low = gb < settings["disk.min_free_gb"]
        out["disk"] = {"level": "bad" if low else ("warn" if gb < 2 * settings["disk.min_free_gb"] else "ok"),
                       "text": t("health_low_disk") if low else t("health_free", gb="%.1f" % gb),
                       "detail": "%.1f of %.1f GB free" % (gb, total / 1024.0 ** 3)}
        if not low and "storage.dataset_warn_gb" in settings:
            from anpr.web import sysinfo  # cached folder sizes (30 s)
            ds = [f for f in sysinfo.storage(paths, settings)["folders"] if f["name"] == "dataset"]
            if ds and ds[0]["bytes"] > settings["storage.dataset_warn_gb"] * 1024.0 ** 3:
                out["disk"] = {"level": "warn", "text": t("health_dataset_big"),
                               "detail": "dataset/ %.1f GB (warning above %s GB); see the Dataset page"
                                         % (ds[0]["bytes"] / 1024.0 ** 3, settings["storage.dataset_warn_gb"])}
    except OSError as exc:
        out["disk"] = {"level": "bad", "text": t("health_offline"), "detail": str(exc)}

    temps = read_temperatures()
    if temps:
        hottest = max(temps.values())
        level = "bad" if hottest >= TEMP_CRIT_C else ("warn" if hottest >= TEMP_WARN_C else "ok")
        text = {"ok": "%.0f °C" % hottest, "warn": t("health_hot"), "bad": t("health_critical")}[level]
        out["temp"] = {"level": level, "text": text,
                       "detail": ", ".join("%s %.0f °C" % kv for kv in sorted(temps.items()))}
    else:
        out["temp"] = {"level": "warn", "text": "?", "detail": "no thermal sensors"}
    return out
