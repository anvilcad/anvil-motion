"""Sweep demo with a requirement that flips twice, and a condition parameter.

The SG90 arm of examples/sg90-hold.json (10 g, 10 cm) with 250 g at the tip, swept over the
tilt of gravity about the arm's pivot axis. Holding needs m g L |cos(tilt)| (with m g L =
(0.0005 + 0.025) kg*m * 9.81 = 0.250 N*m), against 0.95 * stall = 0.1677 N*m at 4.8 V, so
"holds" FAILS between about -47.9 and +47.9 deg and passes beyond: two flips.

V_supply is a condition parameter (a slider in the app): the stall torque scales with the
supply voltage over the rated 4.8 V, the DC-motor rule (stall current, so torque, is
proportional to voltage). That scaling is an assumption stated in the study, not a datasheet
value.

  uv run python examples/sg90_tilt.py
  then sweep.start {study: "tilt", mode: "boundary",
                    axes: [{kind: "gravity", tilt: {axis: [0,1,0]}, range: {from: "-90 deg", to: "90 deg", steps: 13}}]}
"""
import copy
import json
from pathlib import Path

here = Path(__file__).resolve().parent


def spec():
    s = json.loads((here / "sg90-hold.json").read_text())
    arm = next(i for i in s["instances"] if i["id"] == "arm")
    m_rod, m_tip, L = 0.01, 0.25, 0.1
    arm["mass"] = m_rod + m_tip
    arm["com"] = [(m_rod * L / 2 + m_tip * L) / (m_rod + m_tip), 0, 0]
    st = copy.deepcopy(s["studies"][0])
    st["id"] = "tilt"
    st["question"] = "Over which tilts does an SG90 hold 250 g at 10 cm, and how does the supply voltage move that?"
    st["parameters"]["V_supply"] = {"value": "4.8 V", "condition": True, "range": ["4.8 V", "6 V"],
                                    "label": "Supply voltage",
                                    "source": "SG90 rated at 4.8 V (Rapid Online 37-1330); stall torque scaled linearly with voltage (DC motor)"}
    st["constants"].append({"name": "V_rated", "value": "4.8 V", "source": "Rapid Online 37-1330: operating voltage 4.8 V"})
    for e in st["equations"]:
        e["expr"] = e["expr"].replace("tau_s", "(tau_s*V_supply/V_rated)")
    st["requirements"] = [{"name": "holds", "expr": "abs(final(tau)) < 0.95*tau_s*V_supply/V_rated"}]
    st["metrics"] = ["abs(final(tau))", "final(ang)"]
    s["name"] = "sg90-tilt"
    s["studies"] = [st]
    return s


if __name__ == "__main__":
    (here / "sg90-tilt.json").write_text(json.dumps(spec(), indent=1))
    print("wrote", here / "sg90-tilt.json")
