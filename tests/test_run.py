import asyncio
import math

import numpy as np

from anvil_motion.assembly import load
from anvil_motion.run import Run, RunOptions
from anvil_motion.study import compile_study
from helpers import box, rod_x
from test_seats import bore_block, pin_arm


def arm_spec(mu=None, L=0.4, mass=0.2):
    """An arm (default 0.4 m, 0.2 kg) on a pin (with shoulder and collar: a hinge about y) in a grounded block."""
    block = box("block", (0, 0, 0), (0.04, 0.02, 0.04), 1.0, grounded=True)
    block["faces"] = bore_block()
    arm = rod_x("arm", 0, L, mass=mass)
    arm["pose"]["pos"] = [0, 0, 0]
    arm["com"] = [L / 2, 0, 0]
    I = np.array(arm["inertia"])
    arm["inertia"] = I.tolist()
    arm["faces"] = pin_arm(collar=True, shoulder=True)
    spec = {"instances": [block, arm], "surfaces": []}
    if mu is not None:
        spec["surfaces"] = [{"instance": "arm", "face": "pin", "condition": "dry", "mu_kinetic": mu, "source": "test"}]
    return spec


def run(asm, study=None, **opts):
    c = compile_study(study, asm.seat_map, asm.instance_ids) if study else None
    r = Run("t", asm.built, c, asm.seats, asm.spec.get("surfaces", []), RunOptions(realtime=False, **opts), faces=asm.faces)
    return asyncio.run(r.execute())


SERVO = {
    "id": "hold", "kind": "motion",
    "parameters": {"Kp": {"value": "5 N*m/rad"}, "Kd": {"value": "0.1 N*m*s/rad"}},
    "constants": [{"name": "tau_stall", "value": "0.18 N*m", "source": "test"},
                  {"name": "theta_t", "value": "0 rad", "source": "test"}],
    "quantities": [{"name": "tau", "kind": "scalar", "unit": "N*m"}],
    "equations": [{"id": "pd", "kind": "algebraic",
                   "expr": "tau = max(-tau_stall, min(tau_stall, Kp*(theta_t - angle(arm/block)) - Kd*omega(arm/block)))"}],
    "apply": [{"torque": "tau", "on": "arm/block"}],
    "time": {"end": "2 s", "dt": "1 ms"},
    "requirements": [{"name": "no stall", "expr": "max(abs(tau)) < 0.95*tau_stall"}],
}


def test_free_swing_conserves_energy():
    asm = load(arm_spec())
    assert [s["kind"] for s in asm.seats] == ["hinge"]
    res = run(asm, t_end=2.0)
    eb = next(c for c in res["checks"] if c["name"] == "energy_balance")
    assert eb["status"] == "pass", eb


def test_servo_stalls_holding_horizontal_arm():
    # Holding a 0.2 kg, 0.4 m arm level needs m g L/2 = 0.392 N*m; the stall torque is 0.18.
    asm = load(arm_spec())
    res = run(asm, SERVO)
    req = res["requirements"][0]
    assert req["status"] == "fail" and "0.18" in req["detail"], req
    tau = np.array(res["series"]["tau"]["v"])
    assert abs(tau).max() <= 0.18 + 1e-12


def test_strong_servo_holds_and_passes():
    asm = load(arm_spec())
    s = {**SERVO, "constants": [{"name": "tau_stall", "value": "1.5 N*m", "source": "test"},
                                {"name": "theta_t", "value": "0 rad", "source": "test"}]}
    res = run(asm, s)
    assert res["requirements"][0]["status"] == "pass", res["requirements"]
    ang = np.array(res["series"]["angle(arm/block)"]["v"])
    # PD with gravity load: steady-state droop = m g L/2 / Kp = 0.392/5 = 0.078 rad.
    assert abs(abs(ang[-1]) - 0.0785) < 0.003, ang[-1]
    eb = next(c for c in res["checks"] if c["name"] == "energy_balance")
    assert eb["status"] == "pass", eb


def test_default_friction_decays_like_journal_bearing():
    asm = load(arm_spec(mu=0.3))
    res = run(asm, t_end=0.5)
    assert any("Coulomb friction mu = 0.3" in n for n in res["notes"]), res["notes"]
    eb = next(c for c in res["checks"] if c["name"] == "energy_balance")
    assert eb["status"] == "pass", eb


def test_friction_from_a_static_only_record():
    """A face condition that names a record with only mu_static (greased brass on steel, 0.19)."""
    import pytest
    from anvil_motion.surfaces import surfaces_list
    if not any(r["id"] == "brass-on-steel-greased" for r in surfaces_list()):
        pytest.skip("materials DB without anvil-lang 959c969's friction records")
    spec = arm_spec()
    spec["surfaces"] = [{"instance": "arm", "face": "pin", "record": "brass-on-steel-greased"}]
    res = run(load(spec), t_end=0.2)
    note = next((n for n in res["notes"] if "Coulomb friction" in n), "")
    assert "mu = 0.19" in note and "static coefficient used as kinetic" in note, res["notes"]


def test_time_dt_is_honoured_and_unknown_time_keys_refused():
    import pytest
    from anvil_lang.expr import StudyError
    asm = load(arm_spec())
    for dt, steps in (("1 ms", 100), ("0.5 ms", 200), ("0.25 ms", 400)):
        st = {**SERVO, "time": {"end": "0.1 s", "dt": dt}, "requirements": []}
        c = compile_study(st, asm.seat_map, asm.instance_ids)
        res = asyncio.run(Run("t", load(arm_spec()).built, c, asm.seats, [], RunOptions(realtime=False)).execute())
        assert res["frames"] == steps and abs(res["dt"] - float(dt.split()[0]) * 1e-3) < 1e-15, (dt, res["frames"])
        assert abs(res["duration_s"] - 0.1) < 1e-9
    with pytest.raises(StudyError, match="unknown key steps.*give dt"):
        compile_study({**SERVO, "time": {"end": "0.1 s", "steps": 500}}, asm.seat_map, asm.instance_ids)
    with pytest.raises(StudyError, match="unknown key"):
        compile_study({**SERVO, "time": {"end": "0.1 s", "dt": "1 ms", "solver": "rk4"}}, asm.seat_map, asm.instance_ids)
