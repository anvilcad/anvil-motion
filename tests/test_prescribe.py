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
