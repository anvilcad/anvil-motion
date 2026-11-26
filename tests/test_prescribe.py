"""trial2: prescribed motion (choreography) from study expressions and tables, with the drive it took."""
import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from shapes import ALU, box, bore_y, pin_y, stop_y  # noqa: E402

from anvil_motion.assembly import load  # noqa: E402
from anvil_motion.run import Run, RunOptions  # noqa: E402
from anvil_motion.study import compile_study  # noqa: E402

G = 9.80665


def arm_assembly():
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU, collide=False)
    arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    return load({"instances": [block, arm], "surfaces": []}), arm


def run(a, st):
    c = compile_study(st, a.seat_map, a.instance_ids)
    return asyncio.run(Run("t", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())


def test_a_prescribed_hinge_follows_a_table_and_reports_its_drive():
    a, arm = arm_assembly()
    # arm~block measures the block relative to the arm: the arm's own angle is -angle(arm~block)
    st = {"id": "chor", "kind": "motion", "time": {"end": "1.2 s", "dt": "1 ms"},
          "tables": [{"name": "lift", "unit": "deg", "t": [0, 0.5, 0.7, 1.2], "v": [0, 0, 30, 30]}],
          "quantities": [{"name": "th_arm", "kind": "scalar", "unit": "rad"}],
          "equations": [{"id": "a", "kind": "algebraic", "expr": "th_arm = -angle(arm~block)"}],
          "apply": [{"prescribe": "-table(\"lift\")", "on": "arm~block", "name": "tau_lift"}]}
    r = run(a, st)
    # every check passes: the drive constraint is not a loop closure (it once failed loop_gap at "10 mm")
    assert r["status"] == "ok", [(k["name"], k["status"], k["detail"]) for k in r["checks"] if k["status"] == "fail"]
    th = r["series"]["th_arm"]
    tau = r["series"]["tau_lift"]
    ts = th["t"]

    def at(series, t):
        k = min(range(len(ts)), key=lambda i: abs(ts[i] - t))
        return series["v"][k]
    # follows the table: 0 until 0.5 s, 30 deg from 0.7 s on (the arm's angle about +y lifts the tip: sign by geometry)
    assert abs(at(th, 0.4)) < math.radians(0.1)
    assert abs(abs(at(th, 1.1)) - math.radians(30)) < math.radians(0.3), at(th, 1.1)
    # the drive that holds it still is gravity's moment: m g x_com cos(angle), in the seat's sign
    m_arm, x_com = arm["mass"], arm["com"][0]
    hold0, hold30 = m_arm * G * x_com, m_arm * G * x_com * math.cos(math.radians(30))
    print(f"\nprescribed: th_arm(1.1 s) = {math.degrees(at(th, 1.1)):.2f} deg; drive {at(tau, 0.4):+.5f} N*m at 0 deg "
          f"(m g x = {hold0:.5f}), {at(tau, 1.1):+.5f} N*m at 30 deg (x cos = {hold30:.5f}); unit {tau['unit']}")
    assert abs(abs(at(tau, 0.4)) - hold0) < 0.01 * hold0
    assert abs(abs(at(tau, 1.1)) - hold30) < 0.01 * hold30
    assert tau["unit"] == "N*m"


def test_prescribe_refuses_the_wrong_quantity():
    import pytest
    from anvil_lang.expr import StudyError
    a, _ = arm_assembly()
    st = {"id": "x", "kind": "motion", "time": {"end": "0.1 s"},
          "constants": [{"name": "L", "value": "5 mm", "source": "t"}],
          "apply": [{"prescribe": "L", "on": "arm~block"}]}
    with pytest.raises(StudyError, match="hinge seat turns"):
        compile_study(st, a.seat_map, a.instance_ids)


def test_prescribed_motion_is_exact_inverse_dynamics():
    """A prescribed path must be followed exactly and its drive must be what the motion needs:
    m g x cos(th) - I th'' for an arm on a hinge. Before the fix the joint lagged a moving target (MuJoCo's
    equality damps absolute velocity) and the drive was that lag's spring force: 0.0027 vs 0.0074 N*m."""
    a, arm = arm_assembly()
    st = {"id": "mj", "kind": "motion", "time": {"end": "1.0 s", "dt": "1 ms"},
          "tables": [{"name": "p", "unit": "deg", "t": [0, 0.4, 0.6, 1.0], "v": [0, 0, 40, 40], "interp": "minjerk"}],
          "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
          "equations": [{"id": "a", "kind": "algebraic", "expr": "th = -angle(arm~block)"}],
          "apply": [{"prescribe": "-table(\"p\")", "on": "arm~block", "name": "tau"}]}
    r = run(a, st)
    assert r["status"] == "ok" and not [n for n in r["notes"] if "jump" in n]  # minjerk: no jumps
    import numpy as np
    t = np.array(r["series"]["th"]["t"])
    th = np.array(r["series"]["th"]["v"])
    tau = np.array(r["series"]["tau"]["v"])
    A, t0, T = math.radians(40), 0.4, 0.2
    s = np.clip((t - t0) / T, 0, 1)
    th_ref = A * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
    acc = A / T ** 2 * (60 * s - 180 * s ** 2 + 120 * s ** 3)
    m_arm, x = arm["mass"], arm["com"][0]
    I_pivot = arm["inertia"][1][1] + m_arm * x ** 2  # the arm's com is on the pivot line in z
    expect = np.abs(m_arm * G * x * np.cos(th_ref) - I_pivot * acc)
    err = np.max(np.abs(np.abs(tau) - expect)) / expect.max()
    print(f"\ninverse dynamics: max |th - path| {math.degrees(np.max(np.abs(np.abs(th) - th_ref))):.5f} deg; "
          f"max drive error {100 * err:.2f} % of peak; peak {np.abs(tau).max():.5f} vs {expect.max():.5f} N*m")
    assert np.max(np.abs(np.abs(th) - th_ref)) < math.radians(0.01)
    assert err < 0.01


def test_a_linear_table_names_its_velocity_jumps_and_the_true_peak():
    a, _ = arm_assembly()
    st = {"id": "lin", "kind": "motion", "time": {"end": "1.0 s", "dt": "1 ms"},
          "tables": [{"name": "p", "unit": "deg", "t": [0, 0.4, 0.6, 1.0], "v": [0, 0, 40, 40]}],
          "apply": [{"prescribe": "-table(\"p\")", "on": "arm~block", "name": "tau"}]}
    c = compile_study(st, a.seat_map, a.instance_ids)
    assert any("velocity jumps at t = 0.4, 0.6 s" in w and "minjerk" in w for w in c.warnings), c.warnings
    r = run(a, st)
    dr = r["drives"][0]
    print(f"\nlinear table: peak {dr['peak']:+.4f} N*m at {dr['peak_t']:.3f} s; away from jumps {dr['peak_away_from_jumps']:+.4f}")
    assert dr["jumps"] == [0.4, 0.6] and abs(dr["peak"]) > 3 * abs(dr["peak_away_from_jumps"])


def test_table_modes():
    import numpy as np
    from anvil_motion.run import _table_at
    tb = lambda mode: {"t": [0.0, 1.0, 2.0], "v": [0.0, 1.0, 1.0], "interp": mode}
    mj = tb("minjerk")
    h = 1e-6
    for knot in (0.0, 1.0, 2.0):  # rest at every keyframe
        assert abs((_table_at(mj, knot + h) - _table_at(mj, knot - h)) / (2 * h)) < 1e-4
    assert abs(_table_at(mj, 0.5) - 0.5) < 1e-12
    pc = tb("pchip")
    xs = np.linspace(0, 2, 201)
    assert max(_table_at(pc, x) for x in xs) <= 1.0 + 1e-12  # no overshoot past the plateau
    cu = tb("cubic")
    assert abs((_table_at(cu, h) - _table_at(cu, 0)) / h) < 1e-3  # clamped: starts at rest
    assert _table_at(tb("step"), 0.99) == 0.0 and _table_at(tb("step"), 1.0) == 1.0
