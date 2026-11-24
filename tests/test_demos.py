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
    return asm, asyncio.run(Run("t", asm.built, c, asm.seats, spec.get("surfaces", []), RunOptions(realtime=False)).execute())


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
