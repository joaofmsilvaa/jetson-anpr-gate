#!/bin/bash
# One-off: upgrade JetPack 4.6 (L4T R32.6.1) to the latest R32.7.x (JetPack 4.6.6) via apt.
# Run with: sudo bash deploy/upgrade_jetpack_r32.7.sh 2>&1 | tee ~/anpr-upgrade.log
set -euo pipefail
SRC=/etc/apt/sources.list.d/nvidia-l4t-apt-source.list
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
cp -n "$SRC" "$SRC.bak-r32.6"
sed -i 's/r32\.6/r32.7/g' "$SRC"
cat "$SRC"
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get -y -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold dist-upgrade
apt-get -y install v4l-utils sqlite3 python3-pip python3-venv
echo "=== done; reboot now: sudo reboot ==="
cat /etc/nv_tegra_release
