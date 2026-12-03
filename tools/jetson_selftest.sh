#!/bin/sh
# On-device self-test of the installed system: versions, services, camera, models, end to end,
# TensorRT vs CPU, latency and power in MAXN and 5W. Ends with PASS or FAIL and the reasons.
#
#   tools/jetson_selftest.sh                          (about 1 minute)
#   tools/jetson_selftest.sh --samples ~/anpr/samples/sessao1   also read recorded frames
#   tools/jetson_selftest.sh --one-mode | --quick     do not switch power mode | skip power
#
# Runs as the service user `anpr` (asks for your sudo password). While it runs, the power mode
# changes for about 20 s and the original mode is restored at the end; the gate is not touched.
set -e
APP=/opt/anpr/app
[ -d "$APP/anpr" ] || { echo "not installed: run sudo deploy/setup_jetson.sh first" >&2; exit 2; }
# make --samples paths absolute before changing user and folder
args=""
for a in "$@"; do
    if [ -e "$a" ]; then a=$(readlink -f "$a"); fi
    args="$args '$(printf %s "$a" | sed "s/'/'\\\\''/g")'"
done
eval "set -- $args"
cd "$APP"
exec sudo -u anpr ANPR_DATA_DIR=/var/lib/anpr /opt/anpr/venv/bin/python -m anpr.selftest "$@"
