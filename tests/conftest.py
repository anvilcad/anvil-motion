"""The engine-path test runs by default against the ownbox-installed engine when there is one: it was
skipped without ANVIL_ENGINE_BIN, and a stale seat id in it went unnoticed for a commit (c9e1b3e)."""
import os
from pathlib import Path

_installed = Path(os.environ.get("OWNBOX_TOOLS", Path.home() / ".local/share/ownbox/tools")) / "anvil/engine/.venv/bin/anvil-engine"
if not os.environ.get("ANVIL_ENGINE_BIN") and _installed.exists():
    os.environ["ANVIL_ENGINE_BIN"] = str(_installed)
