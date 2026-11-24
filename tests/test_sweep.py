import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from anvil_motion.sweep import ConditionError, Sweep, apply_conditions, run_point


def hold_case():
    import ground_truth as g
    from test_run import arm_spec
    spec = arm_spec(L=0.1, mass=0.01)  # a bare 10 g arm; the load comes as a condition
    sg = json.loads((Path(__file__).resolve().parents[1] / "examples/datasheets/sg90.json").read_text())
    study = {
        "id": "hold", "kind": "motion",
        "parameters": {"Kp": {"value": "3 N*m/rad", "source": "t"}, "Kd": {"value": "0.05 N*m*s/rad", "source": "t: zeta ~0.5-0.9 for 50-170 g at 10 cm"}},
        "constants": [{"name": "tau_s", "value": sg["stall_torque"]["value"], "source": "sg90"},
                      {"name": "w_free", "value": "1.0472 rad / (0.1 s)", "source": "sg90"}],
        "quantities": [{"name": "tau", "kind": "scalar", "unit": "N*m"}],
        "equations": [{"id": "s", "kind": "algebraic",
                       "expr": "tau = clamp(Kp*(0 - angle(arm/block)) - Kd*omega(arm/block), -tau_s*(1 + omega(arm/block)/w_free), tau_s*(1 - omega(arm/block)/w_free))"}],
        "apply": [{"torque": "tau", "on": "arm/block"}],
        # 2 s: the PD stand-in is under-damped (zeta ~0.05) and still rings 2 % at 1 s (measured)
        "time": {"end": "2 s", "dt": "1 ms"},
        "metrics": ["abs(final(tau))"],
        "requirements": [{"name": "holds", "expr": "abs(final(tau)) < 0.95*tau_s"}],
    }
    return spec, study


def test_load_condition_moves_mass_properties():
    spec, study = hold_case()
    sp, _, _ = apply_conditions(spec, study, [{"kind": "load", "instance": "arm", "at": [0.1, 0, 0], "mass": "50 g"}])
    arm = next(i for i in sp["instances"] if i["id"] == "arm")
    assert abs(arm["mass"] - 0.06) < 1e-12 and abs(arm["com"][0] - (0.01 * 0.05 + 0.05 * 0.1) / 0.06) < 1e-12
    r = run_point(spec, study, [{"kind": "load", "instance": "arm", "at": [0.1, 0, 0], "mass": "50 g"}])
    assert r["trusted"] and r["requirements"][0]["status"] == "pass"
    assert abs(r["metrics"]["abs(final(tau))"] - 0.054) < 0.001  # m g L by hand: 0.0540 N*m


def test_bad_condition_is_named():
    spec, study = hold_case()
    with pytest.raises(ConditionError, match="not in kg"):
        apply_conditions(spec, study, [{"kind": "load", "instance": "arm", "mass": "5 m"}])


def test_boundary_sweep_finds_the_stall_load():
    """Holding torque reaches 0.95*tau_s at m = (0.95*0.1765/9.81 - 0.0005)/0.1 = 0.1659 kg."""
    spec, study = hold_case()
    events = []

    async def note(m, p):
        events.append(m)
    sw = Sweep("t", spec, study, [], [{"kind": "load", "instance": "arm", "at": [0.1, 0, 0],
                                       "range": {"from": "0 g", "to": "300 g", "steps": 4}}], "boundary", 3, note)
    res = asyncio.run(sw.execute())
    b = res["boundaries"][0]
    assert b["flips"] == 1, b
    v = float(b["crossings"][0]["value"].split()[0])
    print(f"\nboundary: {b['summary']}; analytic 0.1659 kg; {len(res['points'])} runs")
    assert abs(v - 0.1659) < 0.01 * 0.3 + 0.002
    assert "sweep.progress" in events and events[-1] == "sweep.done"
