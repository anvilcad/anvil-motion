"""ownbox.yaml must parse to lists of shell commands (a colon-space once made one a mapping)."""
from pathlib import Path

import yaml


def test_manifest_lifecycle_is_lists_of_strings():
    d = yaml.safe_load((Path(__file__).resolve().parents[1] / "ownbox.yaml").read_text())
    for phase in ("setup", "update", "remove"):
        cmds = d["install"][phase]["linux"]
        assert isinstance(cmds, list) and cmds and all(isinstance(c, str) for c in cmds), (phase, cmds)
    assert d["commands"]["anvil-motion"]["linux"] == ".venv/bin/anvil-motion"
