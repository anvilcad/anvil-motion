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


def _tilt_spec():
    import importlib
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("sg90_tilt").spec()


def test_two_flips_over_tilt():
    """holds fails while 0.250 N*m * |cos(tilt)| > 0.1677 N*m, i.e. |tilt| < 47.9 deg: two flips."""
    import math as _m
    spec = _tilt_spec()
    study = spec["studies"][0]
    sw = Sweep("t2", spec, study, [], [{"kind": "gravity", "tilt": {"axis": [0, 1, 0]},
                                        "range": {"from": "-90 deg", "to": "90 deg", "steps": 7}}], "boundary", 3, None)
    res = asyncio.run(sw.execute())
    b = res["boundaries"][0]
    assert b["flips"] == 2, b
    # At the limit the PD lets the arm sag by phi = 0.95*tau_s/Kp (3.2 deg), which shifts both
    # crossings the same way: the torque needed is m g L |cos(tilt + phi)|. (A first version of this
    # test left the sag out and expected a symmetric +-47.9.)
    want = _m.degrees(_m.acos(0.95 * 0.1765 / ((0.0005 + 0.025) * 9.81)))
    phi = _m.degrees(0.95 * 0.1765 / 3.0)
    got = sorted(_m.degrees(float(c["value"].split()[0])) for c in b["crossings"])
    print(f"\ntwo flips: {b['summary']}; analytic {-want + phi:.1f} and {want + phi:.1f} deg; got {got[0]:.1f}, {got[1]:.1f}")
    tol = 0.01 * 180 + 0.7  # the bisection stops at 1 % of the span (1.8 deg)
    assert abs(got[0] - (-want + phi)) < tol and abs(got[1] - (want + phi)) < tol
    assert [c["direction"] for c in sorted(b["crossings"], key=lambda c: float(c["value"].split()[0]))] == ["pass->fail", "fail->pass"]


def test_convergence_markers_on_a_grid():
    spec, study = hold_case()
    study = {**study, "checks": ["units", "energy_balance", "time_convergence"]}
    sw = Sweep("t3", spec, study, [], [{"kind": "load", "instance": "arm", "at": [0.1, 0, 0],
                                        "range": {"from": "0 g", "to": "300 g", "steps": 9}}], "grid", 3, None)
    res = asyncio.run(sw.execute())
    pts = res["points"]
    print("\nconvergence:", [(p["values"][0]["text"], p["convergence"], p.get("convergence_checks"), p.get("inherits_from")) for p in pts])
    assert pts[0]["convergence"] == "checked" and pts[-1]["convergence"] == "checked"  # the extremes
    # the flip pair (150 g pass, 187.5 g fail) is checked
    k = next(i for i, p in enumerate(pts) if p["requirements"][0]["status"] == "fail")
    assert pts[k - 1]["convergence"] == "checked" and pts[k]["convergence"] == "checked"
    # nothing inherits from a failed check; the light-load points (time_convergence fails there: the
    # bare arm's damping time constant I/Kd ~0.7 ms is under the 1 ms step) spread checks to neighbours
    for p in pts:
        if p["convergence"] == "inherited":
            assert all(not any(st == "fail" for st in pts[j]["convergence_checks"].values()) for j in p["inherits_from"])
    assert any(p["convergence"] == "inherited" for p in pts)
    assert res["axes"][0]["values"][1] == {"value": 0.0375, "unit": "kg", "text": "0.0375 kg"}


def test_rerun_point_and_condition_parameters(tmp_path):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service
    from test_server import Client, free_port
    spec = _tilt_spec()

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec=spec, runs_dir=str(tmp_path / "rec"))
                v = (await c.call("motion.study_validate", study="tilt"))["result"]
                cp = v["condition_parameters"][0]
                assert cp["name"] == "V_supply" and cp["range"] == ["4.8 V", "6 V"] and cp["label"] == "Supply voltage"
                sw = (await c.call("sweep.start", study="tilt", mode="grid", parallel=2,
                                   axes=[{"kind": "parameter", "name": "V_supply", "values": ["4.8 V", "6 V"]}]))["result"]
                await c.wait_any(("sweep.done",), timeout=60)
                res = (await c.call("sweep.result", sweep_id=sw["sweep_id"]))["result"]
                # 250 g level: fails at 4.8 V (0.250 > 0.1677) and at 6 V (0.250 > 0.2096)
                assert [p["requirements"][0]["status"] for p in res["points"]] == ["fail", "fail"]
                rr = (await c.call("sweep.rerun_point", sweep_id=sw["sweep_id"], index=1))["result"]
                assert rr["run_id"] and rr["condition_parameters"][0]["name"] == "V_supply"
                await c.wait_any(("motion.done",), timeout=30)
                r = (await c.call("run.result", run_id=rr["run_id"]))["result"]
                assert r["conditions"][0]["value"] == "6 V" and "_poses" not in r
    asyncio.run(main())
