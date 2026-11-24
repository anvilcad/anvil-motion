#!/usr/bin/env bash
# progress.sh "label" "typical duration" CMD...: run CMD so a wait is never silent (Bogdan,
# 2026-11-24: progress "everywhere where there is a wait").
# On a terminal the command's own progress shows (uv draws download bars with sizes and
# speed). Without one (ownbox --yes, agents) a heartbeat prints the elapsed time every 5 s
# next to the measured typical duration, because the command itself prints nothing until done.
set -uo pipefail
label=$1 typical=$2; shift 2
if [ -t 2 ]; then exec "$@"; fi
echo "$label: started (typical: $typical)" >&2
"$@" & pid=$!
SECONDS=0
while kill -0 "$pid" 2>/dev/null; do
  sleep 1
  if (( SECONDS % 5 == 0 )) && kill -0 "$pid" 2>/dev/null; then echo "$label: ${SECONDS}s elapsed (typical: $typical)" >&2; fi
done
wait "$pid"; rc=$?
echo "$label: done in ${SECONDS}s (exit $rc)" >&2
exit $rc
