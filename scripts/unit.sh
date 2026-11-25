#!/usr/bin/env bash
# install | remove the motiond systemd user unit, pointing at this checkout.
# MuJoCo steps in-process; a run holds one model copy (a few MB for 20 parts),
# so 1 GiB is generous. Swap is off so a runaway shows up as an OOM, not a crawl.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
unit="$dir/anvil-motion.service"
state=$(systemctl --user is-system-running 2>/dev/null || true)
have_systemd() { [[ $state == running || $state == degraded ]]; }
# ANVIL_MOTION_NO_UNIT=1: sandbox installs (scratch XDG dirs) skip the unit, because
# systemd reads the real ~/.config, not the scratch one.
if [ -n "${ANVIL_MOTION_NO_UNIT:-}" ]; then echo "anvil-motion: unit skipped (ANVIL_MOTION_NO_UNIT)" >&2; exit 0; fi
case ${1:-install} in
  install)
    if ! have_systemd; then echo "anvil-motion: no systemd user manager; start it with: anvil-motion serve" >&2; exit 0; fi
    mkdir -p "$dir"
    cat > "$unit" <<UNIT
[Unit]
Description=anvil-motion service (motiond, ws://127.0.0.1:7881)

[Service]
ExecStart=$repo/.venv/bin/anvil-motion serve
Restart=on-failure
# a stop lets batch runs finish (60 s at most, ANVIL_MOTION_DRAIN_S) and records the rest as interrupted
TimeoutStopSec=90
MemoryMax=1G
MemorySwapMax=0
Environment=ANVIL_MOTION_HOME=${ANVIL_MOTION_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/anvil-motion}

[Install]
WantedBy=default.target
UNIT
    systemctl --user daemon-reload
    systemctl --user enable --now anvil-motion.service >/dev/null 2>&1
    systemctl --user restart anvil-motion.service
    echo "anvil-motion: unit installed and (re)started" >&2 ;;
  remove)
    if have_systemd; then systemctl --user disable --now anvil-motion.service >/dev/null 2>&1 || true; fi
    rm -f "$unit"; if have_systemd; then systemctl --user daemon-reload; fi
    echo "anvil-motion: unit removed" >&2 ;;
esac
