#!/usr/bin/env bash
# test-engine.sh [COMMIT]: the anvil engine for tests/test_engine_path.py. Without COMMIT, the
# ownbox-INSTALLED engine (what users run, and no 1 GB checkout to keep); with COMMIT, a private
# worktree pinned to it, outside the anvil checkout.
# Prints the anvil-engine binary path; export it as ANVIL_ENGINE_BIN. The test runs it with its own
# --project and ANVIL_DATA in a temporary directory, so the installed engine's data is not touched.
set -euo pipefail
installed=${OWNBOX_TOOLS:-$HOME/.local/share/ownbox/tools}/anvil/engine/.venv/bin/anvil-engine
if [ -z "${1:-}" ] && [ -x "$installed" ]; then echo "$installed"; exit 0; fi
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
