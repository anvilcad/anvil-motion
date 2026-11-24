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
                z_hull = await ball_rest_z(c)
                ready = await c.wait_any(("assembly.collision_ready",), timeout=120)
                assert ready["params"]["ok"], ready
                z_pieces = await ball_rest_z(c)
                print(f"\nball rests at z = {z_hull * 1e3:.1f} mm on the hull, {z_pieces * 1e3:.1f} mm with the pieces "
                      f"(block top 30 mm, slot floor 20 mm, ball radius 6 mm)")
                assert abs(z_hull - 0.036) < 0.002  # on the hull's lid: top + radius
                assert z_pieces < 0.030  # inside the slot
    asyncio.run(main())
