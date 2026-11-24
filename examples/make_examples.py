"""Writes the engine-free example specs (examples/*.json) from the test fixtures.

  uv run python examples/make_examples.py
"""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "tests"))
from test_run import SERVO, arm_spec  # noqa: E402

spec = arm_spec(mu=0.3)
spec["name"] = "servo-arm"
spec["revision"] = 1
spec["studies"] = [SERVO]
(here / "servo-arm.json").write_text(json.dumps(spec, indent=1))
print("wrote", here / "servo-arm.json")
