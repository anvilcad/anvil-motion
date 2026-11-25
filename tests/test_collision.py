"""Concave parts: a hull at first, CoACD pieces once decomposed (in the background, cached)."""
import asyncio
import math

import numpy as np
import pytest

mf = pytest.importorskip("manifold3d")

from test_server import Client, free_port  # noqa: E402


def slotted_block():
    """A 60 x 40 x 30 mm block with a 20 mm wide, 20 mm deep slot along y, top at z = 0.03."""
    m = mf.Manifold.cube([0.06, 0.04, 0.03], True).translate([0, 0, 0.015]) - \
        mf.Manifold.cube([0.02, 0.06, 0.02], True).translate([0, 0, 0.03])
    me = m.to_mesh()
    return np.asarray(me.vert_properties)[:, :3].tolist(), np.asarray(me.tri_verts).tolist()


def spec():
    v, t = slotted_block()
    r = 0.006
    ball_pts = [[r * math.sin(a) * math.cos(b), r * math.sin(a) * math.sin(b), r * math.cos(a)]
                for a in np.linspace(0, math.pi, 9) for b in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    m_b = 7850 * 4 / 3 * math.pi * r ** 3
    I_b = 0.4 * m_b * r * r
    return {"instances": [
        {"id": "block", "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]}, "mass": 0.1, "com": [0, 0, 0.015],
         "inertia": [[3e-5, 0, 0], [0, 4e-5, 0], [0, 0, 4e-5]], "grounded": True,
         "collision": {"vertices": v, "triangles": t}},
        {"id": "ball", "pose": {"pos": [0, 0, 0.05], "quat": [1, 0, 0, 0]}, "mass": m_b, "com": [0, 0, 0],
         "inertia": [[I_b, 0, 0], [0, I_b, 0], [0, 0, I_b]], "collision": {"vertices": ball_pts}}],
        "surfaces": []}


def test_concave_part_decomposes_in_the_background(tmp_path, monkeypatch):
    monkeypatch.setenv("ANVIL_MOTION_HOME", str(tmp_path))
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    from anvil_motion.server import Service

    async def ball_rest_z(c):
        st = (await c.call("run.start", realtime=False, duration=0.6))["result"]
        z = None
        while True:
            m = await c.wait_any(("motion.frame", "motion.done"), timeout=60)
            if m["method"] == "motion.done":
                return z
            if "ball" in m["params"]["poses"]:
                z = m["params"]["poses"]["ball"]["pos"][2]

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                c = Client(ws)
                r = (await c.call("assembly.load", spec=spec()))["result"]
                assert any("block is concave" in w for w in r["warnings"]), r["warnings"]
                ready = await c.wait_any(("assembly.collision_ready",), timeout=120)
                assert ready["params"]["ok"], ready
                z_pieces = await ball_rest_z(c)
                print(f"\nball rests at z = {z_pieces * 1e3:.1f} mm with the pieces "
                      f"(block top 30 mm, slot floor 20 mm, ball radius 6 mm; on the hull it was 36 mm)")
                # (a run started before the pieces land now waits for them: test_a_run_waits_for_the_decomposition)
                assert z_pieces < 0.030  # inside the slot
    asyncio.run(main())


def test_a_run_waits_for_the_decomposition(tmp_path):
    """exo-trial M26: a run started before a concave part's decomposition finished collided with its
    hull (a hinge seated in the cut-out began 4 mm inside it). The run must wait, saying so."""
    import asyncio
    import json
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service
    from test_server import Client, free_port
    import os
    os.environ["ANVIL_MOTION_HOME"] = str(tmp_path / "home")
    s = spec()
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(s))

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port, max_size=2 ** 28):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec_file=str(sp))
                rid = (await c.call("run.start", realtime=False, duration=0.6))["result"]["run_id"]
                prog = []
                while True:
                    m = await c.wait_any(("motion.progress", "motion.done"), timeout=120)
                    if m["method"] == "motion.done":
                        break
                    prog.append(m["params"])
                r = (await c.call("run.result", run_id=rid))["result"]
                await c.call("run.seek", run_id=rid, t=0.59)
                while True:  # skip the run's own frames still buffered
                    f = await c.wait_any(("motion.frame",), timeout=10)
                    if abs(f["params"].get("t_sim", 0) - 0.59) < 0.01:
                        return prog, r, f["params"]["poses"]["ball"]["pos"][2]
    prog, r, z = asyncio.run(main())
    assert [p["phase"] for p in prog] == ["start", "done"] and prog[0]["instances"] == ["block"], prog
    assert any("waited" in n and "block" in n for n in r["notes"]), r["notes"]
    print(f"\ndecomposition wait: {prog[1]['elapsed_s']} s (typical {prog[0]['typical_s']} s); ball at z = {z * 1e3:.1f} mm; "
          f"notes {r['notes'][:1]}")
    assert abs(z - 0.026) < 1e-3, z  # in the slot (pieces), not on the hull's top (36 mm)


def test_exo_hinge_in_a_concave_plate(tmp_path):
    """exo-trial M16/M26, their geometry (exo-v1-knuckle: hip plate, shaft and link, strut_gap 0,
    hip_link not grounded), their study (0.05 N*m on the hinge for 0.3 s at 0.1 ms). On the installed
    64b3203 the first run collided with hip_plate's hull: 4.07 mm penetration, the link turned
    -0.022 rad against the torque and the constraints did +0.0011 J. It must turn with the torque,
    with constraints dissipating, nothing interpenetrating."""
    import asyncio
    import json
    import os
    import re
    from pathlib import Path
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service
    from test_server import Client, free_port
    os.environ["ANVIL_MOTION_HOME"] = str(tmp_path / "home")  # empty cache: the trial's first run
    sp = json.loads((Path(__file__).parent / "fixtures" / "exo-m26-hip.json").read_text())
    sp["studies"] = [{"id": "probe_m16", "kind": "motion",
                      "constants": [{"name": "T1", "value": "0.05 N*m", "source": "exo-trial M26"}],
                      "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
                      "equations": [{"id": "a", "kind": "algebraic", "expr": "th = angle(hip_link/hip_shaft)"}],
                      "apply": [{"torque": "T1", "on": "hip_link/hip_shaft"}], "time": {"end": "0.3 s", "dt": "0.1 ms"}}]
    f = tmp_path / "s.json"
    f.write_text(json.dumps(sp))

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port, max_size=2 ** 28):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec_file=str(f))
                rid = (await c.call("run.start", study="probe_m16", realtime=False))["result"]["run_id"]
                await c.wait_any(("motion.done",), timeout=300)
                return (await c.call("run.result", run_id=rid))["result"]
    r = asyncio.run(main())
    th = r["series"]["th"]["v"]
    ck = {x["name"]: x for x in r["checks"]}
    w_con = float(re.search(r"constraints and friction (\S+?)[,)]", ck["energy_balance"]["detail"]).group(1))
    print(f"\nexo hinge: th(0.3 s) = {th[-1]:.4f} rad, constraints {w_con:.3g} J; {ck['penetration']['detail']}; "
          f"{[n for n in r['notes'] if 'waited' in n]}")
    assert th[-1] > 0.05, th[-1]  # with the torque
    assert w_con <= 1e-6, ck["energy_balance"]["detail"]
    assert ck["penetration"]["status"] == "pass", ck["penetration"]["detail"]


def test_status_is_busy_while_a_start_waits_for_shapes(tmp_path):
    """`ownbox update anvil` restarts motiond only when `anvil-motion status` says idle; a run.start
    waiting for a decomposition is not a run yet, but restarting then would lose it."""
    import asyncio
    import json
    import os
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service
    from test_server import Client, free_port
    os.environ["ANVIL_MOTION_HOME"] = str(tmp_path / "home")
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(spec()))

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port, max_size=2 ** 28):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws, \
                    connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws2:
                c, c2 = Client(ws), Client(ws2)
                await c.call("assembly.load", spec_file=str(sp))
                start = asyncio.create_task(c.call("run.start", realtime=False, duration=0.2))
                during = None
                while not start.done():  # the start waits for the block's pieces
                    st = (await c2.call("motion.status"))["result"]
                    if st["starting"]:
                        during = st
                    await asyncio.sleep(0.05)
                await start
                await c.wait_any(("motion.done",), timeout=60)
                after = (await c2.call("motion.status"))["result"]
                return during, after
    during, after = asyncio.run(main())
    assert during["busy"] and during["starting"] == 1, during
    assert not after["busy"] and after["starting"] == 0, after
