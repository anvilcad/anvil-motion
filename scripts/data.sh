#!/usr/bin/env bash
# remove-time question about anvil-motion's own data directory.
# Runs recorded for a project live next to the project (<dir>/.anvil-motion/) and are
# never touched here. $ANVIL_MOTION_HOME holds runs of spec-less sessions only.
set -euo pipefail
home="${ANVIL_MOTION_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/anvil-motion}"
[ -d "$home" ] || exit 0
if [ -t 0 ]; then
  read -r -p "anvil-motion: delete recorded runs in $home? [y/N] " a
  if [[ $a == [yY]* ]]; then rm -rf -- "$home"; echo "anvil-motion: deleted $home" >&2; exit 0; fi
fi
echo "anvil-motion: kept $home (recorded runs are user data)" >&2
