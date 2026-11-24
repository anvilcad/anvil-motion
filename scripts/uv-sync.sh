#!/usr/bin/env bash
# uv sync with GitHub credentials for anvil-motion's private git dependencies (anvil-lang).
#   scripts/uv-sync.sh ARGS...   (same arguments as uv sync)
# Copied from anvil install/uv-sync.sh (15cdce9), where it was found and fixed by manager-18.
# uv fetches git dependencies with plain git, which on a machine where only `gh` is
# logged in has no credentials ("could not read Username", seen on the laptop
# 2026-11-24). This lends git gh's credential helper for this one command through
# GIT_CONFIG_* env variables; the user's git config is not touched.
set -euo pipefail
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  n=${GIT_CONFIG_COUNT:-0}
  export "GIT_CONFIG_KEY_$n=credential.https://github.com.helper"
  export "GIT_CONFIG_VALUE_$n=!gh auth git-credential"
  export GIT_CONFIG_COUNT=$((n + 1))
else
  echo "anvil-motion: gh is not logged in; private git dependencies need git credentials for github.com" >&2
fi
export GIT_TERMINAL_PROMPT=0
exec uv sync "$@"
