"""anvil-motion CLI: serve | run | bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import __version__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anvil-motion", description="Assembly multibody simulation for anvil.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="JSON-RPC server on ws://127.0.0.1:7881")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7881)
    s.add_argument("--spec", help="engine-free: an assembly spec JSON loaded by default")
    r = sub.add_parser("run", help="run a motion study on a spec, print checks and requirements")
    r.add_argument("spec")
    r.add_argument("--study", help="study id inside the spec, or a study JSON file")
    r.add_argument("--json", action="store_true", help="print the full result as JSON")
    sub.add_parser("seats", help="list the seats of a spec").add_argument("spec")
    st = sub.add_parser("status", help="is the running service busy? exit 0 idle, 3 busy, 1 not reachable")
    st.add_argument("--url", default="ws://127.0.0.1:7881")
    st.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import run as serve
        try:
            asyncio.run(serve(a.host, a.port, a.spec))
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd == "status":
        return _status(a.url, a.json)
    from .assembly import load
    spec = json.loads(Path(a.spec).read_text())
    asm = load(spec)
    if a.cmd == "seats":
        for st in asm.seats:
            print(f"{st['id']:24s} {st['kind']:12s} clearance {st['clearance'] * 1e3:.3f} mm  {'; '.join(st['notes'])}")
        for w in asm.warnings:
            print("warning:", w, file=sys.stderr)
        return 0
    from .run import Run, RunOptions
    from .study import compile_study
    study = None
    if a.study:
        p = Path(a.study)
        study = json.loads(p.read_text()) if p.exists() else next(s for s in spec.get("studies", []) if s["id"] == a.study)
    from anvil_lang.expr import StudyError
    try:
        c = compile_study(study, asm.seat_map, asm.instance_ids) if study else None
    except StudyError as e:
        print(f"study error ({e.kind}{', ' + e.where if e.where else ''}): {e}", file=sys.stderr)
        return 2
    last = [0.0]

    async def progress(method, params):  # a wait is never silent: percent, rate and ETA on stderr
        import time as _t
        if method == "motion.frame" and _t.monotonic() - last[0] > 1.0:
            last[0] = _t.monotonic()
            print(f"\r  {100 * params['progress']:5.1f} %  t = {params['t_sim']:.3f} s  ETA {params['eta_s']:.0f} s ",
                  end="", file=sys.stderr, flush=True)
    res = asyncio.run(Run("cli", asm.built, c, asm.seats, spec.get("surfaces", []),
                          RunOptions(realtime=False, frame_hz=2.0), progress, faces=asm.faces).execute())
    print("\r" + " " * 60 + "\r", end="", file=sys.stderr)
    if a.json:
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, default=float))
    else:
        print(f"status {res['status']}  {res['duration_s']:.3f} s simulated in {res['wall_s']:.2f} s")
        for ch in res["checks"] + res["requirements"]:
            print(f"  {ch['status']:5s} {ch['name']}: {ch['detail']}")
        for n in res["notes"]:
            print("  note:", n)
    failed_req = any(r["status"] != "pass" for r in res["requirements"])
    return 0 if res["status"] == "ok" and not failed_req else 1


def _status(url: str, as_json: bool) -> int:
    async def ask():
        from websockets.asyncio.client import connect
        async with connect(url) as ws:
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "motion.status", "params": {}}))
            return json.loads(await ws.recv())["result"]
    try:
        st = asyncio.run(ask())
    except OSError as e:
        print(f"anvil-motion is not reachable at {url}: {e}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(st))
    else:
        print(f"anvil-motion {st['version']}: {'BUSY' if st['busy'] else 'idle'}; {st['clients']} client(s)"
              + ("; draining" if st["draining"] else ""))
        for r in st["active_runs"]:
            print(f"  run {r['run_id']} ({r['study']}): {r['state']}, t {r['t_sim']:.3f}/{r['t_end'] or 0:.3f} s, "
                  f"{'interactive' if r['interactive'] else 'realtime' if r['realtime'] else 'batch'}, "
                  f"{'client attached' if r['client_connected'] else 'no client attached'}")
        for w in st["sweeps"]:
            print(f"  sweep {w['sweep_id']}: {w['done']}/{w['of']} points")
    return 3 if st["busy"] else 0


if __name__ == "__main__":
    sys.exit(main())
