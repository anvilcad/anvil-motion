#!/usr/bin/env bash
# test-engine.sh [COMMIT]: a private anvil engine for tests/test_engine_path.py, pinned to the
# commit the app runs against (default below), in a worktree outside the anvil checkout.
# Prints the anvil-engine binary path; export it as ANVIL_ENGINE_BIN.
set -euo pipefail
commit=${1:-2facf67}
anvil=${ANVIL_REPO:-$HOME/data/anvil}
root=${ANVIL_MOTION_TEST_ENGINES:-${XDG_CACHE_HOME:-$HOME/.cache}/anvil-motion/engines}
wt="$root/$commit"
if [ ! -x "$wt/engine/.venv/bin/anvil-engine" ]; then
  mkdir -p "$root"
  [ -d "$wt" ] || git -C "$anvil" worktree add -q --detach "$wt" "$commit"
  (cd "$wt/engine" && scripts_dir=$(dirname "$0") && uv sync --frozen -q) >&2
fi
echo "$wt/engine/.venv/bin/anvil-engine"
