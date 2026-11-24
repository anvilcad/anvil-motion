"""The four demo studies Bogdan named, checked against analytic answers where one exists."""
import asyncio
import importlib
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from anvil_motion.assembly import load
from anvil_motion.run import Run, RunOptions
from anvil_motion.study import compile_study


def run_spec(spec, study_id):
    asm = load(spec)
    st = next(s for s in spec["studies"] if s["id"] == study_id)
    c = compile_study(st, asm.seat_map, asm.instance_ids)
    return asm, asyncio.run(Run("t", asm.built, c, asm.seats, spec.get("surfaces", []), RunOptions(realtime=False), faces=asm.faces).execute())


def test_motor_launch_flight_matches_projectile():
    ml = importlib.import_module("motor_launch")
    asm, res = run_spec(ml.spec(), "launch")
    assert res["status"] == "ok", res["checks"]
    s = res["series"]
    t = np.array(s["bx"]["t"])
    bx, bz, vx, vz = (np.array(s[n]["v"]) for n in ("bx", "bz", "bvx", "bvz"))
    az = np.gradient(vz, t)
    ax = np.gradient(vx, t)
    free = (np.abs(az + 9.81) < 1e-3) & (np.abs(ax) < 1e-3)
    # first sample of a SUSTAINED free flight (50 ms); a single -g sample can happen on the paddle
    run_len = np.convolve(free.astype(int), np.ones(50, int), "valid")
    k0 = int(np.argmax(run_len == 50)) + 2
    r = 0.012
    z_land = ml.Z_FLOOR + r
    # analytic landing from the state at k0
    a, b_, c_ = -9.81 / 2, vz[k0], bz[k0] - z_land
    tf = (-b_ - math.sqrt(b_ * b_ - 4 * a * c_)) / (2 * a)
    x_pred = bx[k0] + vx[k0] * tf
    k1 = int(np.argmax((t > t[k0]) & (bz <= z_land + 1e-3)))
    print(f"\nrelease at t={t[k0]:.3f} s, v=({vx[k0]:.3f}, {vz[k0]:.3f}) m/s; landing x sim {bx[k1]:.4f} vs analytic {x_pred:.4f}")
    assert abs(bx[k1] - x_pred) < 0.005  # 5 mm over about a metre of flight


def test_band_work_matches_neo_hookean_integral():
    bc = importlib.import_module("band_catapult")
    asm, res = run_spec(bc.spec(), "band")
    assert res["status"] == "ok", res["checks"]
    lam = np.array(res["series"]["lam"]["v"])
    G, A0, L0 = 1.5e6 / 3, 6e-3 * 3e-3, 0.08

    def U(l):  # stored energy per the neo-Hookean nominal stress, zero at l = 1
        l = max(l, 1.0)
        return G * A0 * L0 * (l * l / 2 + 1 / l - 1.5)

    # Work the band did on the mechanism = drop in its stored energy (it pulls the points together).
    W_analytic = U(lam[0]) - U(lam[-1])
    F = np.array(res["series"]["F_band"]["v"])
    L = np.array(res["series"]["L"]["v"])
    W_run = -np.trapezoid(F, L)  # F pulls, L shrinks: positive work
    print(f"\nband: stretch {lam[0]:.3f} -> {lam[-1]:.3f}, work analytic {W_analytic:.5f} J vs run {W_run:.5f} J")
    assert abs(W_run / W_analytic - 1) < 0.002
    # It must THROW (up), not drop: a first version's band was weaker than gravity and a speed-only
    # assertion passed on a falling ball.
    bz = np.array(res["series"]["bz"]["v"])
    assert bz.max() - bz[0] > 0.3, bz.max() - bz[0]
    assert np.array(res["series"]["ang"]["v"]).min() < -1.0  # the arm swings up (negative about +y)


def test_gas_piston_inert_follows_reversible_adiabat():
    gp = importlib.import_module("gas_piston")
    spec = gp.spec()
    spec["studies"][0]["reactors"][0]["initial"]["p"] = "5 atm"
    asm, res = run_spec(spec, "inert")
    assert res["status"] == "ok", res["checks"]
    p = np.array(res["series"]["pg"]["v"])
    V = np.array(res["series"]["Vg"]["v"])
    import ruamel.yaml  # noqa: F401  before cantera (CPython 3.14)
    import cantera as ct
    # Reference: Cantera's exact isentrope (constant entropy) from the run's own first state.
    # p*V^gamma with a constant gamma is NOT exact here: N2 cools to ~130 K and gamma drifts
    # 1.4005 -> 1.4123, which alone made a 1.2 % difference (measured, then corrected).
    T = np.array(res["series"]["Tg"]["v"])
    g = ct.Solution("gri30.yaml")
    g.TPX = T[1], p[1], "N2:1"
    k = len(p) - 1
    g.SV = g.s, g.v * V[k] / V[1]
    p_ad = g.P
    print(f"\ninert N2: V {V[1] * 1e6:.3f} -> {V[k] * 1e6:.3f} cm^3, p {p[k] / 1e5:.4f} bar vs isentrope {p_ad / 1e5:.4f} bar")
    assert V[k] > 1.5 * V[1]  # it really expanded
    assert abs(p[k] / p_ad - 1) < 0.002


def test_gas_piston_burn_ignites_and_kicks():
    gp = importlib.import_module("gas_piston")
    spec = gp.spec()
    burn = spec["studies"][1]
    burn["quantities"].append({"name": "vel_p", "kind": "scalar", "unit": "m/s"})
    burn["equations"].append({"id": "v", "kind": "algebraic", "expr": "vel_p = vel(piston/cylinder)"})
    burn["time"]["end"] = "12 ms"
    asm, res = run_spec(spec, "burn")
    assert res["status"] == "ok", res["checks"]
    T = np.array(res["series"]["Tg"]["v"])
    v = np.array(res["series"]["vel_p"]["v"])
    assert T.max() > 2500 and v.max() > 2.0, (T.max(), v.max())
