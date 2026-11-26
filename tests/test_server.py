import asyncio
import json
import socket
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from anvil_motion.server import Service

SPEC = Path(__file__).resolve().parents[1] / "examples" / "servo-arm.json"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Client:
    def __init__(self, ws):
        self.ws, self.n, self.notes = ws, 0, []

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == self.n:
                return m
            self.notes.append(m)

    async def wait_any(self, methods, timeout=20):
        for m in self.notes:
            if m.get("method") in methods:
                self.notes.remove(m)
                return m
        while True:
            m = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
            if m.get("method") in methods:
                return m
            self.notes.append(m)

    async def wait(self, method, timeout=20):
        for m in self.notes:
            if m.get("method") == method:
                self.notes.remove(m)
                return m
        while True:
            m = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
            if m.get("method") == method:
                return m
            self.notes.append(m)


def test_server_round_trip(tmp_path):
    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                c = Client(ws)
                assert "mujoco" in (await c.call("motion.hello", client="test"))["result"]
                r = (await c.call("assembly.load", spec_file=str(SPEC), runs_dir=str(tmp_path / "rec")))["result"]
                assert [s["id"] for s in r["seats"]] == ["arm~block"] and r["seats"][0]["old_id"] == "arm/block"
                pv = (await c.call("place.preview", instance="arm",
                                   pose={"pos": [0.002, 0.003, 0], "quat": [1, 0, 0, 0]}, revision=0))["result"]
                assert pv["snapped_pose"] is not None and pv["stale"] is True and pv["ms"] < 30
                dr = (await c.call("drag", instance="arm", target_pose={"pos": [0, 0, 0.5]}))["result"]
                assert abs(dr["grab_pos"][2] - 0.2) < 1e-3, dr  # the centre of mass swings up onto the circle
                bad = await c.call("motion.study_validate", study={"kind": "motion", "quantities": [], "equations": [],
                                                                    "apply": [{"torque": "1 N*m", "on": "nope/x"}]})
                assert bad["result"]["issues"][0]["severity"] == "error"
                st = (await c.call("run.start", study="hold", realtime=False))["result"]
                assert {"name": "tau", "unit": "N*m"} in st["series"]
                f = await c.wait("motion.frame")
                assert f["params"]["run_id"] == st["run_id"]
                done = await c.wait("motion.done")
                assert done["params"]["frames"] == 2000 and done["params"]["status"] == "ok"
                res = (await c.call("run.result", run_id=st["run_id"]))["result"]
                assert res["requirements"][0]["status"] == "fail"
                assert (tmp_path / "rec" / st["run_id"] / "poses.bin").exists()
                sk = (await c.call("run.seek", run_id=st["run_id"], t=1.0))["result"]
                assert abs(sk["t"] - 1.0) < 2e-3
                lst = (await c.call("run.list"))["result"]
                assert any(x["run_id"] == st["run_id"] for x in lst)
                err = await c.call("nope.method")
                assert err["error"]["data"]["kind"] == "not_supported"
    asyncio.run(main())


def test_empty_assembly_is_not_an_error(tmp_path):
    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                c = Client(ws)
                r = await c.call("assembly.load", spec={"instances": [], "surfaces": []})
                assert "result" in r, r
                assert r["result"]["seats"] == [] and any("no instances yet" in w for w in r["result"]["warnings"])
                assert (await c.call("seats.list"))["result"] == []
    asyncio.run(main())


def test_cli_help_example_is_a_working_hinge(tmp_path):
    """trial2: `anvil-motion --help` gave no idea what a spec is; its example must stay a real one."""
    import subprocess
    import sys
    from anvil_motion.cli import SPEC_HELP
    txt = SPEC_HELP[SPEC_HELP.index('  {"instances"'):SPEC_HELP.index("\nSeat ids")]
    f = tmp_path / "ex.json"
    f.write_text(json.dumps(json.loads(txt)))
    cli = [sys.executable, "-m", "anvil_motion.cli"]
    seats = subprocess.run(cli + ["seats", str(f)], capture_output=True, text=True)
    assert seats.returncode == 0 and "arm~block" in seats.stdout and "hinge" in seats.stdout, seats
    run = subprocess.run(cli + ["run", str(f), "--study", "swing"], capture_output=True, text=True)
    assert run.returncode == 0 and "status ok" in run.stdout, run
    # the prescribed-motion example, exactly as the help prints it (saved as arm.json)
    import math
    import re
    arm = tmp_path / "arm.json"
    arm.write_text(f.read_text())
    lift = subprocess.run(cli + ["run", "arm.json", "--study", "lift"], capture_output=True, text=True, cwd=tmp_path)
    assert lift.returncode == 0 and "status ok" in lift.stdout, lift
    m = re.search(r"drive tau_lift: final ([-\d.eE]+) N\*m", lift.stdout)
    hand = 0.01 * 9.80665 * 0.05 * math.cos(math.radians(30))
    assert m and abs(float(m.group(1)) - hand) < 0.02 * hand, (lift.stdout, hand)
    pk = re.search(r"peak ([-\d.eE]+) N\*m at t = ([\d.]+) s", lift.stdout)
    assert pk and abs(abs(float(pk.group(1))) - 0.00774) < 0.02 * 0.00774 and abs(float(pk.group(2)) - 0.656) < 0.005, lift.stdout
    lm = re.search(r"^recorded: (.+)$", lift.stdout, re.M)
    import shutil as _sh0
    if _sh0.which("ffmpeg") and lm:
        rd0 = subprocess.run(cli + ["render", lm.group(1), "--mp4", "lift.mp4", "--speed", "0.5", "--title", "Arm lift",
                                    "--time", "--show", "th,tau_lift", "--size", "320x180"], capture_output=True, text=True, cwd=tmp_path)
        assert (rd0.returncode == 0 and (tmp_path / "lift.mp4").exists()) or "EGL" in rd0.stderr, rd0
    js = subprocess.run(cli + ["run", "arm.json", "--study", "lift", "--json", "--no-record"], capture_output=True,
                        text=True, cwd=tmp_path)
    th = json.loads(js.stdout)["series"]["th"]["v"]
    assert abs(th[-1] - math.radians(30)) < 0.02 * math.radians(30), th[-1]  # "th follows the table to 30 deg"
    # context bodies + render floor, exactly as printed
    scene = subprocess.run(cli + ["run", "arm.json", "--study", "scene"], capture_output=True, text=True, cwd=tmp_path)
    rm = re.search(r"^recorded: (.+)$", scene.stdout, re.M)
    assert scene.returncode == 0 and "status ok" in scene.stdout and rm, scene
    from anvil_motion.records import read_poses, read_shapes
    run_dir = Path(rm.group(1))
    insts, P, T = read_poses(run_dir)
    assert {"table", "hand"} <= set(insts) and {s_["id"] for s_ in read_shapes(run_dir) if s_.get("context")} == {"table", "hand"}
    k = insts.index("hand")
    assert abs(P[0, 7 * k + 2] - 0.06) < 1e-6 and abs(P[-1, 7 * k + 2] - 0.02) < 1e-3  # keyframes 60 mm -> 20 mm
    import shutil as _sh
    if _sh.which("ffmpeg"):
        rd = subprocess.run(cli + ["render", str(run_dir), "--mp4", "scene.mp4", "--floor", "none", "--speed", "0.5",
                                   "--size", "320x180", "--json"], capture_output=True, text=True, cwd=tmp_path)
        if rd.returncode == 0:
            out = json.loads(rd.stdout)
            assert out["floor_z"] is None and (tmp_path / "scene.mp4").exists()
        else:
            assert "EGL" in rd.stderr, rd  # rendering itself needs a GL; skip it only for that
    sug = subprocess.run(cli + ["suggest", str(f), "arm"], capture_output=True, text=True)
    assert sug.returncode == 0 and "arm turns in block's" in sug.stdout and "--apply N" in sug.stdout, sug


def test_hello_says_what_this_motiond_ships():
    """manager-18's rule: a client must tell "documented" from "shipped"; hello reports both."""
    from anvil_motion.server import CONTRACT_REV, FEATURES, Service

    async def main():
        svc = Service(None, None)
        return await svc.hello("test")
    h = asyncio.run(main())
    assert h["contract"] == CONTRACT_REV and h["features"] == sorted(FEATURES)
    assert {"prescribe", "run.render", "seat.clearance", "context", "tables.minjerk"} <= set(h["features"])
    assert h["commit"] is None or len(h["commit"]) >= 7


def test_a_run_never_goes_silent_during_its_convergence_check(tmp_path):
    """anvil's motion_run waits while frames or progress arrive for its run_id (eba9b8a) and gives up on a
    stall. The time_convergence rerun used to send nothing, for about twice the main run's time."""
    import time as _t
    sp = json.loads((Path(__file__).resolve().parents[1] / "examples" / "servo-arm.json").read_text())
    st = dict(sp["studies"][0])
    st["id"] = "conv"
    st["time"] = {"end": "60 s", "dt": "1 ms"}
    st["checks"] = ["units", "energy_balance", "time_convergence"]
    sp["studies"] = [st]
    f = tmp_path / "s.json"
    f.write_text(json.dumps(sp))
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port, max_size=2 ** 28):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28, max_queue=None) as ws:
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "assembly.load", "params": {"spec_file": str(f)}}))
                await ws.recv()
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "run.start", "params": {"study": "conv", "realtime": False}}))
                rid, seen = None, []
                while True:
                    m = json.loads(await asyncio.wait_for(ws.recv(), 120))
                    if m.get("id") == 2:
                        rid = m["result"]["run_id"]
                        continue
                    p = m.get("params") or {}
                    if p.get("run_id") and (rid is None or p["run_id"] == rid):
                        seen.append((_t.perf_counter(), m["method"], p.get("op"), p.get("phase")))
                    if m.get("method") == "motion.done":
                        return rid, seen
    rid, seen = asyncio.run(main())
    conv = [s for s in seen if s[2] == "time_convergence"]
    gaps = [b[0] - a[0] for a, b in zip(seen, seen[1:])]
    print(f"\n{len(seen)} notifications for {rid}; {len(conv)} from the convergence rerun; largest gap {max(gaps):.2f} s")
    assert [c[3] for c in conv][0] == "start" and conv[-1][3] == "done" and len(conv) >= 3
    assert max(gaps) < 3.0, max(gaps)
