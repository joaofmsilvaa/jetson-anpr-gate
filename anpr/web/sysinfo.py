"""Hardware and storage figures for the System page (Jetson Nano sysfs/procfs; all optional)."""
import glob
import os
import subprocess
import threading
import time

GPU_LOAD = "/sys/devices/gpu.0/load"   # per mille
INA_GLOB = "/sys/bus/i2c/drivers/ina3221x/*/iio:device*"


_lock = threading.Lock()
_cache = {}


def _cached(key, ttl, fn):
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = fn()
    with _lock:
        _cache[key] = (now, value)
    return value


def forget(key):
    with _lock:
        _cache.pop(key, None)


def _read(path):
    with open(path) as fh:
        return fh.read().strip()


def _cpu_times():
    out = []
    with open("/proc/stat") as fh:
        for line in fh:
            if line.startswith("cpu") and line[3].isdigit():
                v = [int(x) for x in line.split()[1:]]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                out.append((sum(v), idle))
    return out


def cpu_usage(sample_s=0.25):
    """Per-core busy percentage over a short sample."""
    a = _cpu_times()
    time.sleep(sample_s)
    b = _cpu_times()
    res = []
    for (t0, i0), (t1, i1) in zip(a, b):
        dt = t1 - t0
        res.append(round(100.0 * (1.0 - (i1 - i0) / float(dt)), 0) if dt > 0 else 0.0)
    return res


def gpu_load():
    try:
        return int(_read(GPU_LOAD)) / 10.0
    except (IOError, OSError, ValueError):
        return None


def memory():
    info = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) * 1024
    return {"total": info.get("MemTotal", 0), "available": info.get("MemAvailable", 0),
            "swap_total": info.get("SwapTotal", 0), "swap_free": info.get("SwapFree", 0)}


def power_rails():
    """INA3221 rails -> [(name, milliwatts)]; None when the sensor is absent or unreadable."""
    for dev in sorted(glob.glob(INA_GLOB)):
        rails = []
        for i in range(3):
            try:
                name = _read(os.path.join(dev, "rail_name_%d" % i))
                mw = int(_read(os.path.join(dev, "in_power%d_input" % i)))
            except (IOError, OSError, ValueError):
                return None
            rails.append((name, mw))
        return rails
    return None


def power_mode():
    def query():
        try:
            out = subprocess.run(["nvpmodel", "-q"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 timeout=5).stdout.decode("utf-8", "replace")
        except (OSError, subprocess.SubprocessError):
            return None
        for line in out.splitlines():
            if line.startswith("NV Power Mode:"):
                return line.split(":", 1)[1].strip()
        return None
    return _cached("power_mode", 30.0, query)


def dir_size(path):
    total, files = 0, 0
    for root, _dirs, names in os.walk(path):
        for n in names:
            try:
                total += os.lstat(os.path.join(root, n)).st_size
                files += 1
            except OSError:
                pass
    return total, files


def storage(paths, settings):
    """Folder sizes against the limits in Settings (docs/DESIGN.md 7.8). Cached 30 s."""
    limits = {"failed": settings["storage.failed_quota_gb"], "dataset": settings["storage.dataset_warn_gb"]}

    def compute():
        rows = []
        for name in ("events", "failed", "dataset", "incoming", "jobs"):
            size, files = dir_size(os.path.join(paths.data, name))
            rows.append({"name": name, "bytes": size, "files": files})
        st = os.statvfs(paths.data)
        return {"folders": rows, "images_total": sum(r["bytes"] for r in rows),
                "free": st.f_bavail * st.f_frsize, "size": st.f_blocks * st.f_frsize}
    out = dict(_cached("storage:" + paths.data, 30.0, compute))
    out["folders"] = [dict(r, quota_gb=limits.get(r["name"])) for r in out["folders"]]
    out["budget_gb"] = settings["storage.images_budget_gb"]
    out["events_keep_days"] = settings["storage.events_keep_days"]
    return out


def models_installed(paths):
    cur = os.path.join(paths.models, "current")
    try:
        active = os.readlink(cur)
    except OSError:
        active = None
    try:
        versions = sorted(n for n in os.listdir(paths.models)
                          if n != "current" and os.path.isdir(os.path.join(paths.models, n)))
    except OSError:
        versions = []
    return {"active": active, "versions": versions}


def latency_summary(rows):
    """Aggregate per-minute metric rows: image-weighted averages, worst-minute p95, totals."""
    images = sum(r["images"] for r in rows)
    out = {"minutes": len(rows), "images": images,
           "detections": sum(r["detections"] for r in rows), "decisions": sum(r["decisions"] for r in rows),
           "failures": sum(r["failures"] for r in rows), "dropped": sum(r["dropped"] for r in rows)}
    for k in ("det", "ocr", "total"):
        w = [(r["images"], r[k + "_ms_avg"]) for r in rows if r[k + "_ms_avg"] is not None and r["images"]]
        n = sum(a for a, _ in w)
        out[k + "_avg"] = (sum(a * b for a, b in w) / n) if n else None
        p = [r[k + "_ms_p95"] for r in rows if r[k + "_ms_p95"] is not None]
        out[k + "_p95"] = max(p) if p else None
    return out
