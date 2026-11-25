"""Demo 2: a DC motor flings a ball off a paddle.

The motor is a study: tau = tau_s*(u - omega/w_free) from the REV Core Hex record (rev-vscode
constants.json, verified true: 3.2 N*m stall, 125 rpm free), with u = 1 until the paddle is 45
deg up, then u = 0, which is the motor's own short-circuit brake. The ball is a free part on the
paddle: it is launched by contact, and then flies.

  uv run python examples/motor_launch.py && anvil-motion run examples/motor-launch.json --study launch
"""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from shapes import ALU, STEEL, box, bore_y, pin_y, sphere, stop_y  # noqa: E402

R_PIN = 0.004
Z_FLOOR = -0.30


def spec():
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    block["faces"] += [bore_y(R_PIN + 1e-4, -0.01, 0.01)]
    paddle = box("paddle", (0.25, 0.02, 0.01), centre=(0.125, 0.021, 0), rho=ALU)
    paddle["faces"] = [pin_y(R_PIN, -0.012, 0.011), stop_y(0.011, -1, ref="shoulder"), stop_y(-0.011, 1, ref="collar")]
    block["faces"] += [stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    # shoulder at y=0.011 vs front at 0.01: 1 mm apart is not touching; put them flush
    paddle["faces"][1]["origin"][1] = 0.01
    paddle["faces"][2]["origin"][1] = -0.01
    ball = sphere("ball", 0.012, (0.20, 0.021, 0.005 + 0.012 + 1e-4), rho=STEEL)
    floor = box("floor", (3.0, 0.5, 0.02), pos=(-1.0, 0, Z_FLOOR - 0.01), grounded=True, rho=STEEL)  # it flies over the top, towards -x
    study = {
        "id": "launch", "kind": "motion",
        "question": "How far does a Core Hex fling a 70 g steel ball off a 25 cm paddle released at 45 deg?",
        "constants": [
            {"name": "tau_s", "value": "3.2 N*m", "source": "REV Core Hex stall torque, https://www.revrobotics.com/rev-41-1300/ (via rev-vscode constants.json, verified)"},
            {"name": "w_free", "value": "125 rpm", "source": "REV Core Hex free speed, https://www.revrobotics.com/rev-41-1300/ (via rev-vscode constants.json, verified)"},
            {"name": "th_rel", "value": "45 deg", "source": "the question"},
        ],
        "quantities": [{"name": "u", "kind": "scalar", "unit": "1"}, {"name": "tau", "kind": "scalar", "unit": "N*m"},
                       {"name": "bx", "kind": "scalar", "unit": "m"}, {"name": "bz", "kind": "scalar", "unit": "m"},
                       {"name": "bvx", "kind": "scalar", "unit": "m/s"}, {"name": "bvz", "kind": "scalar", "unit": "m/s"}],
        "equations": [
            # The seat axis is +y, so lifting the paddle tip is a NEGATIVE angle.
            {"id": "switch", "kind": "algebraic", "expr": "u = (1 + sign(angle(block~paddle) + th_rel)) / 2"},
            {"id": "motor", "kind": "algebraic", "expr": "tau = -tau_s * (u + omega(block~paddle) / w_free)"},
            {"id": "bx", "kind": "algebraic", "expr": "bx = pos_x(ball)"},
            {"id": "bz", "kind": "algebraic", "expr": "bz = pos_z(ball)"},
            {"id": "bvx", "kind": "algebraic", "expr": "bvx = vel_x(ball)"},
            {"id": "bvz", "kind": "algebraic", "expr": "bvz = vel_z(ball)"},
        ],
        "apply": [{"torque": "tau", "on": "block~paddle"}],
        "time": {"end": "1.2 s", "dt": "1 ms"},
        "free": ["ball"],  # meant to fly: free_parts does not warn about it
        "checks": ["units", "energy_balance"],
    }
    return {"name": "motor-launch", "revision": 1, "instances": [block, paddle, ball, floor], "surfaces": [],
            "studies": [study]}


if __name__ == "__main__":
    (here / "motor-launch.json").write_text(json.dumps(spec(), indent=1))
    print("wrote", here / "motor-launch.json")
