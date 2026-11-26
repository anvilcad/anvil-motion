"""The production path, end to end: a real anvil engine (pinned commit), motiond in-process.

anvil-19's repro: the app loads the assembly with the pin beside the block, snaps it into the
bore and commits the pose to the ENGINE, then plays. Motion must run the committed assembly
(seated pin resting on its head), not the one it loaded.

Needs ANVIL_ENGINE_BIN (scripts/test-engine.sh prints it); skipped otherwise.
"""
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from anvil_motion.server import Service
from test_server import Client

ENGINE = os.environ.get("ANVIL_ENGINE_BIN")
FIX = Path(__file__).resolve().parent / "fixtures" / "pin-block.anvil.json"
pytestmark = pytest.mark.skipif(not ENGINE, reason="ANVIL_ENGINE_BIN not set (scripts/test-engine.sh)")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_committed_snap_is_what_runs(tmp_path):
    proj = tmp_path / "pin-block.anvil.json"
    shutil.copy(FIX, proj)
    eport = free_port()
    eng = subprocess.Popen([ENGINE, "serve", "--port", str(eport), "--project", str(proj)],
                           env={**os.environ, "ANVIL_DATA": str(tmp_path / "engine-data")},
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", eport), 0.2).close()
                break
            except OSError:
                time.sleep(0.2)
        eurl = f"ws://127.0.0.1:{eport}"

        async def main():
            svc = Service(None, tmp_path / "runs")
            mport = free_port()
            async with serve(svc.connection, "127.0.0.1", mport):
                async with connect(f"ws://127.0.0.1:{mport}") as ws, connect(eurl) as es:
                    c, e = Client(ws), Client(es)
                    await c.call("motion.hello", client="test")
                    r = (await c.call("assembly.load", engine=eurl))["result"]
                    assert r["seats"] == []  # as saved: the pin sits beside the block
                    # Ask's way: no pose guessed; motion suggests the seats from where the pin is now
                    sg = (await c.call("seat.suggest", instance="pin"))["result"]
                    assert sg["suggestions"], sg
                    best = sg["suggestions"][0]
                    print(f"\nseat.suggest: {best['description']} ({sg['ms']:.0f} ms)")
                    sp = best["pose"]
                    assert abs(sp["pos"][0]) < 1e-9 and abs(sp["pos"][2] + 0.010) < 1e-9, sp
                    # the app commits the snapped pose to the engine, then plays
                    assert "error" not in await e.call("assembly.instance_set_pose", id="pin", pose=sp)
                    # seats.list follows the engine right away (anvil-ba saw [] until a reload)
                    now = (await c.call("seats.list"))["result"]
                    assert [x["id"] for x in now] == ["block~pin"] and now[0]["old_id"] == "pin/block", now
                    # a pin in a bore is not an overlap (M15's screen must stay quiet on real tessellations)
                    import time as _t
                    t_ov = _t.perf_counter()
                    rl = (await c.call("assembly.load", engine=eurl))["result"]
                    print(f"\nreload with the overlap screen: {1e3 * (_t.perf_counter() - t_ov):.0f} ms; warnings {rl['warnings']}")
                    assert not any("overlap" in w for w in rl["warnings"]), rl["warnings"]
                    st = (await c.call("run.start", realtime=False, duration=0.5))["result"]
                    frames = []
                    while True:
                        m = await c.wait_any(("motion.frame", "motion.done"))
                        if m["method"] == "motion.done":
                            done = m["params"]
                            break
                        frames.append(m["params"])
                    checks = {x["name"]: x for x in done["checks"]}
                    assert checks["free_parts"]["status"] == "pass", checks["free_parts"]
                    assert checks["seat_kept"]["status"] == "pass", checks["seat_kept"]
                    zs = [f["poses"]["pin"]["pos"][2] for f in frames if "pin" in f["poses"]]
                    assert all(abs(z + 0.010) < 1e-4 for z in zs), (min(zs) if zs else None)
                    res = (await c.call("run.result", run_id=st["run_id"]))["result"]
                    print(f"\nengine path: seats {[s['id'] for s in (await c.call('seats.list'))['result']]}, "
                          f"pin z range over {len(zs)} streamed frames: {min(zs, default=-0.01):.6f}..{max(zs, default=-0.01):.6f} m; "
                          f"{checks['seat_kept']['detail']}")
        asyncio.run(main())
        # the same project as a spec file through the CLI (trial2: "where do I get a spec?")
        out = tmp_path / "pin.spec.json"
        ex = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "spec", "--engine", eurl, "--out", str(out)],
                            capture_output=True, text=True)
        assert ex.returncode == 0, ex
        sp = json.loads(out.read_text())
        assert sorted(i["id"] for i in sp["instances"]) == ["block", "pin"] and all(i.get("faces") for i in sp["instances"])
        seats = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "seats", str(out)], capture_output=True, text=True)
        assert "block~pin" in seats.stdout, seats
    finally:
        eng.terminate()
        eng.wait(10)


def test_cli_chain_spec_run_render(tmp_path):
    """trial2 (t2-mech): a motion study stored with `anvil study put` did not reach the spec ("0 motion
    studies"), and `anvil-motion run` recorded nothing, so `render` had nothing to render. The chain the
    help prints, exactly: spec -> run (recorded) -> render -> mp4."""
    import re
    proj = tmp_path / "pin-block.anvil.json"
    shutil.copy(FIX, proj)
    eport = free_port()
    eng = subprocess.Popen([ENGINE, "serve", "--port", str(eport), "--project", str(proj)],
                           env={**os.environ, "ANVIL_DATA": str(tmp_path / "engine-data")},
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", eport), 0.2).close()
                break
            except OSError:
                time.sleep(0.2)
        eurl = f"ws://127.0.0.1:{eport}"
        study = {"id": "drop", "kind": "motion", "question": "where does the pin land?", "time": {"end": "0.3 s"},
                 "free": ["pin"]}

        async def put():
            async with connect(eurl) as es:
                e = Client(es)
                r = await e.call("study.put", study=study)
                assert "error" not in r, r
        asyncio.run(put())
        cli = [sys.executable, "-m", "anvil_motion.cli"]
        spec_f = tmp_path / "pin.spec.json"
        ex = subprocess.run(cli + ["spec", "--engine", eurl, "--out", str(spec_f)], capture_output=True, text=True)
        assert ex.returncode == 0 and "1 motion studies" in ex.stderr, ex
        run = subprocess.run(cli + ["run", str(spec_f), "--study", "drop"], capture_output=True, text=True)
        m = re.search(r"^recorded: (.+)$", run.stdout, re.M)
        assert m, run
        run_dir = Path(m.group(1))
        assert run_dir.parent == tmp_path / ".anvil-motion" / "pin.spec" / "runs"
        assert (run_dir / "poses.bin").exists() and (run_dir / "shapes.bin").exists()
        if not shutil.which("ffmpeg"):
            return
        mp4 = tmp_path / "drop.mp4"
        rd = subprocess.run(cli + ["render", str(run_dir), "--mp4", str(mp4), "--speed", "0.25", "--size", "320x180"],
                            capture_output=True, text=True)
        assert rd.returncode == 0 and mp4.exists() and mp4.stat().st_size > 1000, rd
        print(f"\nchain: {ex.stderr.strip()} | {m.group(0)} | {rd.stdout.strip()}")
    finally:
        eng.terminate()
        eng.wait(10)


def test_a_placement_of_a_missing_part_is_named(tmp_path):
    """trial2: an assembly kept placing part 'yoke' after it left the project; motion said only
    "engine part.mass_properties: no part 'yoke'". It must name the placement, the part and the file."""
    proj = tmp_path / "dangling.anvil.json"
    doc = json.loads(Path(FIX).read_text())
    doc["assembly"]["instances"].append({"id": "ghost1", "part": "ghost", "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]}})
    proj.write_text(json.dumps(doc))
    eport = free_port()
    eng = subprocess.Popen([ENGINE, "serve", "--port", str(eport), "--project", str(proj)],
                           env={**os.environ, "ANVIL_DATA": str(tmp_path / "engine-data")},
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", eport), 0.2).close()
                break
            except OSError:
                time.sleep(0.2)
        ex = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "spec", "--engine", f"ws://127.0.0.1:{eport}"],
                            capture_output=True, text=True)
        print("\n" + ex.stderr.strip())
        assert ex.returncode == 1
        assert "places instance 'ghost1' of part 'ghost'" in ex.stderr and "dangling.anvil.json" in ex.stderr, ex.stderr
    finally:
        eng.terminate()
        eng.wait(10)
