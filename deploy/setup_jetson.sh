#!/bin/bash
# Install (or update) the ANPR system on this Jetson Nano. Idempotent: run again after `git pull`.
#
#   sudo deploy/setup_jetson.sh            # from the repository folder
#
# What it does (docs/DESIGN.md section 8):
#   1. apt packages; service user `anpr` (group video for the webcam)
#   2. code -> /opt/anpr/app, venv /opt/anpr/venv (--system-site-packages for tensorrt/cv2/numpy),
#      pinned pip packages, ONNX Runtime wheel from NVIDIA (sha256 checked)
#   3. data folders under /var/lib/anpr; models under /var/lib/anpr/models/<version> + `current` link;
#      TensorRT engines copied from models/engines/ if they were built on this Nano, otherwise built (~15 min)
#   4. journald size limit; sudoers rule for the power mode (nvpmodel -m 0|1 only); systemd units
#      installed, enabled and (re)started, housekeeper timer (anpr-web also makes the power sensor
#      readable at each start)
#   5. first administrator account, if there is none (asks for a password)
set -euo pipefail

SRC=$(cd "$(dirname "$0")/.." && pwd)
APP=/opt/anpr/app
VENV=/opt/anpr/venv
DATA=/var/lib/anpr
MODEL_VERSION=${MODEL_VERSION:-v1-yolo9t512-cct-s-v2}
ORT_URL=https://nvidia.box.com/shared/static/pmsqsiaw4pg9qrbeckcbymho6c01jj4z.whl
ORT_WHL=onnxruntime_gpu-1.11.0-cp36-cp36m-linux_aarch64.whl
ORT_SHA=c46bc2d74396a12a596de295616094738f07dc0a0aa837be1647d17a997218cf
SERVICES="anpr-capture anpr-recognizer anpr-web"

step() { printf '\n== %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo: sudo $0"
grep -q "R32 (release), REVISION: 7" /etc/nv_tegra_release 2>/dev/null \
    || die "needs JetPack 4.6.x (L4T R32.7); see docs/ENVIRONMENT.md"

step "1/5 packages and service user"
missing=""
for p in python3-venv python3-pip rsync; do dpkg -s "$p" >/dev/null 2>&1 || missing="$missing $p"; done
if [ -n "$missing" ]; then apt-get update && apt-get install -y $missing; else echo "apt packages present"; fi
if ! id anpr >/dev/null 2>&1; then
    useradd --system --home-dir "$DATA" --no-create-home --shell /usr/sbin/nologin --groups video anpr
    echo "created user anpr"
else
    usermod -aG video anpr
fi

step "2/5 code and Python environment"
mkdir -p /opt/anpr
rsync -a --delete --exclude .git --exclude .venv --exclude samples --exclude models/engines \
      --exclude models/download --exclude '__pycache__' --exclude '*.pyc' --exclude .pytest_cache \
      "$SRC/" "$APP/"
chown -R root:root "$APP"
chmod -R a+rX "$APP"
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" -m pip install -q --upgrade "pip==21.3.1"
"$VENV/bin/python" -m pip install -q -r "$APP/requirements.txt"
if ! "$VENV/bin/python" -c "import onnxruntime" 2>/dev/null; then
    mkdir -p /var/cache/anpr
    whl=/var/cache/anpr/$ORT_WHL
    if [ ! -s "$whl" ]; then wget -q -O "$whl.tmp" "$ORT_URL"; mv "$whl.tmp" "$whl"; fi
    echo "$ORT_SHA  $whl" | sha256sum -c - || die "ONNX Runtime wheel checksum mismatch ($whl)"
    "$VENV/bin/python" -m pip install -q "$whl"
fi
"$VENV/bin/python" -c "import tensorrt, cv2, numpy, flask, waitress, onnxruntime; print('python env ok: TensorRT', tensorrt.__version__, '/ ONNX Runtime', onnxruntime.__version__)"

step "3/5 data folders and models"
install -d -o anpr -g anpr -m 0750 "$DATA" "$DATA/models"
mdir="$DATA/models/$MODEL_VERSION"
install -d -o anpr -g anpr -m 0750 "$mdir"
for f in yolo-v9-t-512-license-plates-end2end_op16.onnx cct_s_v2_global_f32in.onnx cct_s_v2_global_plate_config.yaml; do
    [ -s "$SRC/models/prepared/$f" ] || die "missing models/prepared/$f"
    cmp -s "$SRC/models/prepared/$f" "$mdir/$f" || install -o anpr -g anpr -m 0640 "$SRC/models/prepared/$f" "$mdir/$f"
done
need_build=0
for f in yolo-v9-t-512-license-plates-end2end_op16 cct_s_v2_global_f32in; do
    if [ -s "$mdir/$f.engine" ] && [ "$mdir/$f.engine" -nt "$mdir/$f.onnx" ]; then continue; fi
    # engines built in this repository on this same Nano are valid here
    if [ -s "$SRC/models/engines/$f.engine" ] && [ "$SRC/models/engines/$f.engine" -nt "$SRC/models/prepared/$f.onnx" ]; then
        install -o anpr -g anpr -m 0640 "$SRC/models/engines/$f.engine" "$mdir/$f.engine"
    else
        need_build=1
    fi
done
if [ "$need_build" = 1 ]; then
    echo "building TensorRT engines (about 15 minutes; do not run other heavy jobs)"
    systemctl stop anpr-recognizer 2>/dev/null || true
    DET_SIZES=512 "$APP/tools/build_engines.sh" "$mdir" "$mdir"
    chown anpr:anpr "$mdir"/*.engine*
fi
# keep a version installed later with `python -m anpr.models install` (a fine-tuned OCR model);
# set the link only on the first install or if it points at nothing
if [ -d "$DATA/models/current" ] && [ "$(readlink "$DATA/models/current")" != "$MODEL_VERSION" ]; then
    echo "keeping the active model version (switch with: python -m anpr.models activate $MODEL_VERSION)"
else
    ln -sfn "$MODEL_VERSION" "$DATA/models/current.tmp" && mv -T "$DATA/models/current.tmp" "$DATA/models/current"
fi
echo "models: $(readlink "$DATA/models/current")"

step "4/5 journald limit and systemd services"
install -d /etc/systemd/journald.conf.d
cat > /etc/systemd/journald.conf.d/anpr.conf <<'EOF'
[Journal]
SystemMaxUse=200M
MaxRetentionSec=1month
EOF
systemctl restart systemd-journald
rm -f /etc/tmpfiles.d/anpr.conf  # replaced by ExecStartPre in anpr-web.service (tmpfiles ignored the sysfs links)
# power mode switch from the dashboard: sudo limited to "nvpmodel -m 0|1" (checked before install)
visudo -cqf "$APP/deploy/sudoers/anpr" || die "deploy/sudoers/anpr is not valid"
install -m 0440 -o root -g root "$APP/deploy/sudoers/anpr" /etc/sudoers.d/anpr
for s in $SERVICES anpr-housekeeper; do install -m 0644 "$APP/deploy/systemd/$s.service" /etc/systemd/system/; done
install -m 0644 "$APP/deploy/systemd/anpr-housekeeper.timer" /etc/systemd/system/
systemctl daemon-reload
systemctl enable $SERVICES >/dev/null
systemctl enable --now anpr-housekeeper.timer >/dev/null
systemctl restart $SERVICES
sleep 3
for s in $SERVICES anpr-housekeeper.timer; do printf '%-24s %s\n' "$s" "$(systemctl is-active "$s" || true)"; done

step "5/5 first administrator"
users=$(cd "$APP" && sudo -u anpr "$VENV/bin/python" -c "
from anpr.storage import db
print(db.connect('$DATA/anpr.db').execute('SELECT COUNT(*) FROM users').fetchone()[0])")
if [ "$users" = 0 ]; then
    if [ -t 0 ]; then
        read -r -p "Username for the first administrator [admin]: " name
        cd "$APP" && sudo -u anpr ANPR_DATA_DIR="$DATA" ANPR_SHM_DIR=/dev/shm/anpr \
            "$VENV/bin/python" -m anpr.web create-user "${name:-admin}" --role admin
    else
        echo "no users yet; create one with:"
        echo "  cd $APP && sudo -u anpr ANPR_DATA_DIR=$DATA $VENV/bin/python -m anpr.web create-user admin"
    fi
else
    echo "$users user(s) already exist"
fi

ips=$(hostname -I 2>/dev/null || true)
printf '\nDone. Dashboard: http://192.168.55.1:8080 (micro-USB) or http://<IP>:8080 (network: %s)\n' "$ips"
echo "Logs: journalctl -u anpr-recognizer -f"
echo "Check everything (about 1 minute): $APP/tools/jetson_selftest.sh"
