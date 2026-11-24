"""Status, checks and final values of every example study: a before/after oracle for refactors.

  uv run python bench/snapshot.py OUT.json      (examples needing circuitsd are run if it answers)
"""
import asyncio
import json
import socket
import sys
from pathlib import Path

from anvil_motion.assembly import load
from anvil_motion.run import Run, RunOptions
from anvil_motion.study import compile_study

ex = Path(__file__).resolve().parents[1] / "examples"


def circuits_up():
    try:
        socket.create_connection(("127.0.0.1", 7880), 0.5).close()
        return True
    except OSError:
        return False


out = {}
for f in sorted(ex.glob("*.json")) + sorted(ex.glob("*/*.json")):
    spec = json.loads(f.read_text())
    if "instances" not in spec:
        continue
    asm = load(spec)
    for st in spec.get("studies", []):
        if st.get("couple") and not circuits_up():
            continue
        c = compile_study(st, asm.seat_map, asm.instance_ids)
        r = asyncio.run(Run("snap", load(spec).built, c, asm.seats, spec.get("surfaces", []),
                            RunOptions(realtime=False), faces=asm.faces).execute())
        out[f"{f.name}:{st['id']}"] = {
            "status": r["status"],
            "checks": {ch["name"]: ch["status"] for ch in r["checks"] if ch["name"] != "realtime"},
            "requirements": {q["name"]: [q["status"], q.get("value")] for q in r["requirements"]},
            "final": {k: (v["v"][-1] if v["v"] else None) for k, v in r["series"].items()},
        }
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True))
print(len(out), "studies")
