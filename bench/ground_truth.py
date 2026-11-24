"""Ground truth for Ask's motion eval cases (docs/EVAL_CASES.md). Each case runs a motion study
on an example assembly and prints the number Ask must reproduce, with how it was obtained.

  uv run python bench/ground_truth.py [--json out.json]
"""
import argparse
import asyncio
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "examples"))
sys.path.insert(0, str(here.parent / "tests"))

from anvil_motion.assembly import load  # noqa: E402
from anvil_motion.run import Run, RunOptions  # noqa: E402
from anvil_motion.study import compile_study  # noqa: E402


def run(spec, study):
    asm = load(spec)
    c = compile_study(study, asm.seat_map, asm.instance_ids)
    return asyncio.run(Run("gt", asm.built, c, asm.seats, spec.get("surfaces", []), RunOptions(realtime=False),
                           faces=asm.faces).execute())


def sg90_hold():
    """Will an SG90 hold a 50 g load at 10 cm (on a 10 g, 10 cm arm), level?"""
    from test_run import arm_spec
    sg = json.loads((here.parent / "examples/datasheets/sg90.json").read_text())
    spec = arm_spec(L=0.1, mass=0.06)
    arm = next(i for i in spec["instances"] if i["id"] == "arm")
    m_rod, m_tip, L = 0.01, 0.05, 0.1
    arm["com"] = [(m_rod * L / 2 + m_tip * L) / (m_rod + m_tip), 0, 0]
    need = (m_rod * L / 2 + m_tip * L) * 9.81
    study = {
        "id": "hold", "kind": "motion",
        "parameters": {"Kp": {"value": "3 N*m/rad", "source": "servo loop stand-in"}, "Kd": {"value": "0.05 N*m*s/rad", "source": "servo loop stand-in, damped (zeta ~0.9 at 50 g on 10 cm; 0.004 rang for seconds)"}},
        "constants": [{"name": "tau_s", "value": sg["stall_torque"]["value"], "source": sg["stall_torque"]["source"]},
                      {"name": "w_free", "value": "1.0472 rad / (0.1 s)", "source": sg["speed"]["source"]}],
        "quantities": [{"name": "tau", "kind": "scalar", "unit": "N*m"}, {"name": "ang", "kind": "scalar", "unit": "rad"}],
        "equations": [{"id": "s", "kind": "algebraic",
                       "expr": "tau = clamp(Kp*(0 - angle(arm/block)) - Kd*omega(arm/block), -tau_s*(1 + omega(arm/block)/w_free), tau_s*(1 - omega(arm/block)/w_free))"},
                      {"id": "a", "kind": "algebraic", "expr": "ang = angle(arm/block)"}],
        "apply": [{"torque": "tau", "on": "arm/block"}],
        "time": {"end": "2 s", "dt": "1 ms"},
        "requirements": [{"name": "holds", "expr": "abs(final(tau)) < 0.95*tau_s"}],
    }
    out = {**spec, "name": "sg90-hold", "revision": 1, "studies": [study]}
    (here.parent / "examples" / "sg90-hold.json").write_text(json.dumps(out, indent=1))  # the eval case's assembly
    r = run(spec, study)
    tau_end = abs(r["series"]["tau"]["v"][-1])
    droop = math.degrees(abs(r["series"]["ang"]["v"][-1]))
    return {"question": "Will an SG90 servo hold a 50 g load at the end of a 10 cm, 10 g arm, level, at 4.8 V?",
            "answer": "yes", "numbers": {"torque_needed_Nm": round(need, 4), "holding_torque_sim_Nm": round(tau_end, 4),
                                         "rated_stall_Nm": 0.1765, "margin": round(0.1765 / need, 2), "droop_deg": round(droop, 2)},
            "tolerance": f"answer must be yes; needed torque within 5 %; margin stated; must mention the 1.2-1.8 kgf*cm spread "
                         f"(at 1.2 kgf*cm the margin is still {0.1177 / need:.1f}x)",
            "how": "m g L by hand (0.0540 N*m) and the motion study's final holding torque agree",
            "spec": "examples/sg90-hold.json (a 60 g arm: 10 g rod + 50 g at 10 cm, in its mass properties)", "checks": _checks(r)}


def band_height():
    """How high does the band catapult throw the ball above its starting point? (It throws nearly
    straight up: the arm meets its stop bar close to vertical, so 'how far' is ~6 mm and a poor question.)"""
    import band_catapult as bc
    spec = bc.spec()
    st = spec["studies"][0]
    st["quantities"] += [{"name": "bx", "kind": "scalar", "unit": "m"}]  # bz is in the demo study
    st["equations"] += [{"id": "bx", "kind": "algebraic", "expr": "bx = pos_x(ball)"}]
    r = run(spec, st)
    t = np.array(r["series"]["bz"]["t"])
    bz = np.array(r["series"]["bz"]["v"])
    bx = np.array(r["series"]["bx"]["v"])
    k = int(np.argmax(bz))
    v = np.hypot(np.array(r["series"]["bvx"]["v"]), np.array(r["series"]["bvz"]["v"]))
    return {"question": "In the band catapult (8 cm natural-rubber band, 6 x 3 mm, stretched to 21 cm; 30 cm aluminium arm; 33 g steel ball), "
                        "how high above its starting point does the ball fly?",
            "answer": f"{bz[k] - bz[0]:.3f} m",
            "numbers": {"apex_rise_m": round(float(bz[k] - bz[0]), 4), "t_apex_s": round(float(t[k]), 3),
                        "apex_x_m": round(float(bx[k]), 4)},
            "tolerance": "within 15 % (the rubber modulus is a 1-5 MPa range; this uses 1.5 MPa and the answer must say so)",
            "how": "motion study band (examples/band_catapult.py)", "spec": "examples/band-catapult.json", "checks": _checks(r)}


def piston_time(travel=0.010):
    """How long until the piston has moved 10 mm after the charge autoignites?"""
    import gas_piston as gp
    spec = gp.spec()
    st = spec["studies"][1]
    st["time"]["end"] = "12 ms"
    r = run(spec, st)
    t = np.array(r["series"]["xp"]["t"])
    x = np.array(r["series"]["xp"]["v"])
    T = np.array(r["series"]["Tg"]["v"])
    k = int(np.argmax(x >= travel))
    k_ign = int(np.argmax(np.gradient(T, t)))
    return {"question": "A stoichiometric methane-air charge at 1400 K and 1 atm, 10 mm deep in a 20 mm bore under a 50 g piston, "
                        "autoignites. How long after the start has the piston moved 10 mm?",
            "answer": f"{t[k] * 1e3:.2f} ms", "numbers": {"t_10mm_ms": round(float(t[k]) * 1e3, 3), "ignition_ms": round(float(t[k_ign]) * 1e3, 3),
                                                          "peak_T_K": round(float(T.max())), "peak_p_bar": round(float(np.max(r['series']['pg']['v'])) / 1e5, 3)},
            "tolerance": "within 10 %; dt must be about 0.05 ms (1 ms gives a wrong, faster answer) and the answer should cite time_convergence",
            "how": "motion study burn (examples/gas_piston.py), Cantera gri30, dt 0.05 ms", "spec": "examples/gas-piston.json", "checks": _checks(r)}


def _checks(r):
    return {c["name"]: c["status"] for c in r["checks"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {"sg90_hold": sg90_hold(), "band_height": band_height(), "piston_time": piston_time()}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
