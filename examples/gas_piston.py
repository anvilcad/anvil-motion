"""Demo 4: a chemical reaction makes gas that pushes a piston.

A Cantera reactor (gri30) holds a stoichiometric methane-air charge, hot enough to
autoignite, under a 50 g piston in a 20 mm bore. Its volume follows the piston (operator
split: adiabatic p dV work and wall heat loss, then kinetics at constant volume), and
(p - p_atm)*A pushes the piston: a reactor block plus a force law, no piston class.

Two studies: "inert" (nitrogen, no reaction) is checked against reversible adiabatic
expansion p*V^gamma; "burn" is the demo.

  uv run python examples/gas_piston.py && anvil-motion run examples/gas-piston.json --study burn
"""
import json
import math
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from shapes import ALU, box  # noqa: E402

R = 0.010  # bore
H0 = 0.010  # gas column under the piston at the start


def cyl(r, z0, z1, inner, ref):
    return {"ref": ref, "type": "cylinder", "origin": [0, 0, 0], "axis": [0, 0, 1], "radius": r,
            "axial_range": [z0, z1], "inner": inner}


def spec():
    cylinder = box("cylinder", (0.03, 0.03, 0.10), centre=(0, 0, 0.05), grounded=True, rho=ALU, collide=False)
    cylinder["faces"] = [cyl(R, 0.0, 0.10, True, "bore")]
    m_p, Lp = 0.05, 0.02
    piston = {"id": "piston", "pose": {"pos": [0, 0, H0 + Lp / 2], "quat": [1, 0, 0, 0]}, "mass": m_p, "com": [0, 0, 0],
              "inertia": [[m_p * (3 * R * R + Lp * Lp) / 12, 0, 0], [0, m_p * (3 * R * R + Lp * Lp) / 12, 0], [0, 0, m_p * R * R / 2]],
              "faces": [cyl(R - 5e-5, -Lp / 2, Lp / 2, False, "skirt")]}

    def study(sid, comp, T0, question, reqs, end="20 ms", dt="0.05 ms"):
        return {
            "id": sid, "kind": "motion", "question": question,
            "constants": [
                {"name": "A", "value": f"pi * ({R} m)^2", "source": "bore radius in the geometry (20 mm bore)"},
                {"name": "h0", "value": f"{H0} m", "source": "gas column under the piston at the start (geometry)"},
                {"name": "p_atm", "value": "101325 Pa", "source": "standard atmosphere (ISO 2533)"},
            ],
            "reactors": [{"id": "gas", "mechanism": "gri30.yaml",
                          "initial": {"composition": comp, "T": T0, "p": "1 atm"},
                          "volume": "A * (h0 + pos(cylinder~piston))"}],
            "quantities": [{"name": "F", "kind": "scalar", "unit": "N"}, {"name": "xp", "kind": "scalar", "unit": "m"},
                           {"name": "pg", "kind": "scalar", "unit": "Pa"}, {"name": "Tg", "kind": "scalar", "unit": "K"},
                           {"name": "Vg", "kind": "scalar", "unit": "m^3"}],
            "equations": [
                {"id": "push", "kind": "algebraic", "expr": "F = (gas.p - p_atm) * A"},
                {"id": "xp", "kind": "algebraic", "expr": "xp = pos(cylinder~piston)"},  # not "x": a reserved coordinate
                {"id": "pg", "kind": "algebraic", "expr": "pg = gas.p"},
                {"id": "Tg", "kind": "algebraic", "expr": "Tg = gas.T"},
                {"id": "Vg", "kind": "algebraic", "expr": "Vg = gas.V"},
            ],
            "apply": [{"force": "F", "on": "cylinder~piston"}],
            "time": {"end": end, "dt": dt},
            "checks": ["units", "energy_balance", "time_convergence"],
            "requirements": reqs,
        }

    return {"name": "gas-piston", "revision": 1, "instances": [cylinder, piston], "surfaces": [],
            "studies": [
                # inert: 0.025 ms (dt/2 within 0.45 %); at 0.05 ms the piston's strike on the bore end
                # put it at 0.90 %, too close to the 1 % limit. burn: 0.05 ms (dt/2 within 0.63 %;
                # 0.1 ms was 7 % off, 1 ms 3.6x: a coarse step burns the charge at frozen volume).
                study("inert", "N2:1", "300 K", "Reversible adiabatic check: nitrogen at 1 atm, no reaction",
                      [], end="20 ms", dt="0.025 ms"),
                study("burn", "CH4:1, O2:2, N2:7.52", "1400 K",
                      "How hard does an autoigniting stoichiometric methane-air charge kick a 50 g piston?",
                      []),
            ]}


if __name__ == "__main__":
    s = spec()
    burn = s["studies"][1]
    burn["quantities"].append({"name": "vel_p", "kind": "scalar", "unit": "m/s"})
    burn["equations"].append({"id": "v", "kind": "algebraic", "expr": "vel_p = vel(cylinder~piston)"})
    # The inert check starts compressed: a 50 g piston on 1 atm gas barely moves, so push it down first.
    s["studies"][0]["reactors"][0]["initial"]["p"] = "5 atm"
    (here / "gas-piston.json").write_text(json.dumps(s, indent=1))
    print("wrote", here / "gas-piston.json")
