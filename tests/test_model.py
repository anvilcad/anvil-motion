import math

import mujoco
import numpy as np
import pytest

from anvil_motion.model import AssemblyError, build
from helpers import box, hinge, rod_x


def period(m, d, t_end=10.0, dof=0):
    ts, prev = [], d.qvel[dof]
    while d.time < t_end:
        mujoco.mj_step(m, d)
        if prev > 0 and d.qvel[dof] <= 0:
            ts.append(d.time)
        prev = d.qvel[dof]
    return float(np.mean(np.diff(ts)))


def test_hinge_axis_is_world_y():
    asm = {"instances": [box("base", (0, 0, 0), (0.1, 0.1, 0.1), 1, grounded=True),
                         rod_x("arm", 0, 0.4, mass=0.2)],
           "joints": [hinge("j", "base", "arm", (0, 0, 0))]}
    b = build(asm)
    m = b.model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert np.allclose(d.xaxis[b.joints["j"].mj_joints[0]], [0, 1, 0], atol=1e-9)


def test_compound_pendulum_period():
    # Rod pivoted at one end: T = 2 pi sqrt(I_pivot / (m g L/2)), I_pivot = m L^2/3 (+ thin-width term).
    L, m_, w = 0.4, 0.2, 0.01
    asm = {"instances": [box("base", (0, 0, 0), (0.02, 0.02, 0.02), 1, grounded=True),
                         rod_x("arm", 0, L, mass=m_, w=w)],
           "joints": [hinge("j", "base", "arm", (0, 0, 0))]}
    b = build(asm)
    d = mujoco.MjData(b.model)
    d.qpos[0] = math.radians(90 - 5)  # about +y, +x turns towards -z: hang it, 5 deg off
    mujoco.mj_forward(b.model, d)
    I_piv = m_ * (L * L + w * w) / 12 + m_ * (L / 2) ** 2
    T = 2 * math.pi * math.sqrt(I_piv / (m_ * 9.81 * L / 2)) * (1 + math.radians(5) ** 2 / 16)
    assert abs(period(b.model, d) / T - 1) < 2e-3


def test_unjointed_part_is_free():
    asm = {"instances": [box("base", (0, 0, 0), (0.1, 0.1, 0.1), 1, grounded=True),
                         box("ball", (0, 0, 1), (0.05, 0.05, 0.05), 0.1)], "joints": []}
    b = build(asm)
    assert b.free == ["ball"] and b.model.nq == 7


def test_bad_inertia_is_named():
    bad = box("x", (0, 0, 0), (1, 1, 1), 1)
    bad["inertia"] = [[1, 0, 0], [0, 1, 0], [0, 0, 5]]
    with pytest.raises(AssemblyError, match="not physical"):
        build({"instances": [box("g", (0, 0, 0), (1, 1, 1), 1, grounded=True), bad], "joints": []})


def test_four_bar_builds_with_loop():
    from fourbar import fourbar_asm
    b = build(fourbar_asm())
    assert sum(j.loop for j in b.joints.values()) == 1
    d = mujoco.MjData(b.model)
    mujoco.mj_forward(b.model, d)
    # The assembled pose satisfies the loop exactly.
    assert np.max(np.abs(d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY])) < 1e-9


def _ang(d, bid):
    x = d.xmat[bid].reshape(3, 3)[:, 0]
    return math.atan2(x[2], x[0])


@pytest.mark.parametrize("integrator", ["implicitfast", "RK4"])
def test_four_bar_tracks_freudenstein(integrator):
    """M2 bar: rocker angle within 0.5 deg of the analytic closure while the crank spins freely."""
    from fourbar import fourbar_asm, rocker_angle
    b = build(fourbar_asm(), {"gravity": [0, 0, 0], "integrator": integrator})
    m = b.model
    d = mujoco.MjData(m)
    d.qvel[m.jnt_dofadr[b.joints["j2"].mj_joints[0]]] = -2 * math.pi  # about +y, negative = +x towards +z
    mujoco.mj_forward(m, d)
    worst = 0.0
    while d.time < 3.0:
        mujoco.mj_step(m, d)
        th2, th4 = _ang(d, b.body_of["crank"]), _ang(d, b.body_of["rocker"])
        err = (th4 - rocker_angle(th2) + math.pi) % (2 * math.pi) - math.pi
        worst = max(worst, abs(err))
    print(f"four-bar {integrator}: worst rocker error {math.degrees(worst):.4f} deg over 3 s")
    assert math.degrees(worst) < 0.5
