"""trial2: context bodies (scenery that moves on keyframes, colliding only when asked) and the render floor."""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from shapes import ALU, box, bore_y, pin_y, stop_y  # noqa: E402

from anvil_motion.assembly import load  # noqa: E402
from anvil_motion.context import pose_at, with_context  # noqa: E402
from anvil_motion.run import Run, RunOptions  # noqa: E402
from anvil_motion.study import compile_study  # noqa: E402


def spec():
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU)
    arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    return {"instances": [block, arm], "surfaces": []}


STUDY = {"id": "fall", "kind": "motion", "time": {"end": "0.5 s"},
         "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
         "equations": [{"id": "a", "kind": "algebraic", "expr": "th = -angle(arm~block)"}]}
PAD = {"id": "pad", "box": ["40 mm", "100 mm", "20 mm"], "pose": {"pos": ["120 mm", 0, "-40 mm"]}}


def run(ctx):
    st = {**STUDY, "context": ctx}
    a = load(with_context(spec(), st))
    c = compile_study(st, a.seat_map, a.instance_ids)
    return asyncio.run(Run("t", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())


def test_scenery_collides_only_when_asked():
    free = run([])
    ghost = run([PAD])
    solid = run([{**PAD, "collide": True}])
    th = [r["series"]["th"]["v"][-1] for r in (free, ghost, solid)]
    stops = next(k for k in solid["checks"] if k["name"] == "seat_limits")["stops"]
    print(f"\nth(0.5 s): no context {th[0]:+.4f}, pad not colliding {th[1]:+.4f}, pad colliding {th[2]:+.4f} rad")
    assert th[0] == th[1] and abs(th[2]) < abs(th[0]) / 5
    assert any(s["by"] == "contact arm / pad" for s in stops)
    assert all(r["status"] == "ok" for r in (free, ghost, solid))  # incl. energy_balance with moving scenery


def test_keyframes_interpolate():
    keys = [[0.0, [0, 0, 0], [1, 0, 0, 0]], [1.0, [0, 0, 1], [0.70710678, 0, 0, 0.70710678]]]
    p, q = pose_at(keys, 0.5)
    assert np.allclose(p, [0, 0, 0.5]) and abs(np.degrees(2 * np.arccos(q[0])) - 45) < 1e-6  # slerp halfway: 45 deg
    p, q = pose_at(keys, 2.0)
    assert np.allclose(p, [0, 0, 1])  # held after the last


def test_floor_auto_is_the_lowest_point_over_every_frame(tmp_path):
    import shutil
    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    from anvil_motion.records import read_poses, read_shapes, write_run, write_shapes
    from anvil_motion.render import _lowest_z
    from anvil_motion.spatial import quat_to_mat
    r = run([])
    sp = spec()
    write_run(tmp_path / "r", r)
    write_shapes(tmp_path / "r", sp["instances"])
    insts, P, T = read_poses(tmp_path / "r")
    shapes = {s["id"]: s for s in read_shapes(tmp_path / "r")}
    drawn = [(j, i) for j, i in enumerate(insts) if i in shapes]  # the block has no mesh: not drawn
    brute = min(float((shapes[i]["vertices"] @ quat_to_mat(P[k, 7 * j + 3:7 * j + 7]).T + P[k, 7 * j:7 * j + 3])[:, 2].min())
                for j, i in drawn for k in range(len(T)))
    Pd = np.concatenate([P[:, 7 * j:7 * j + 7] for j, _ in drawn], axis=1)
    fast = _lowest_z([shapes[i] for _, i in drawn], Pd, T)
    assert abs(fast - brute) < 1e-6, (fast, brute)
    # in a fresh process, as the CLI and run.render do (MuJoCo picks its GL when first imported)
    import json
    import subprocess
    rd = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "render", str(tmp_path / "r"), "--mp4",
                         str(tmp_path / "x.mp4"), "--size", "160x90", "--json"], capture_output=True, text=True)
    if rd.returncode != 0 and "EGL" in rd.stderr:
        pytest.skip(f"no EGL: {rd.stderr[-200:]}")
    out = json.loads(rd.stdout)
    assert abs(out["floor_z"] - (brute - 1e-4)) < 1e-6 and out["not_drawn"] == ["block"], out
