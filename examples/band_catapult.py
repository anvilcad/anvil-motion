"""Demo 3: an elastic-band catapult (the "elastic band trebuchet").

The band is a study, not a spring class: a neo-Hookean rubber band between two points,
F = G*A0*(lambda - 1/lambda^2) for lambda = L/L0 > 1 and slack below, with G = E/3 and E
for natural rubber cited (range 1-5 MPa; 1.5 MPa taken). It pulls the arm, the arm hits a
stop bar (contact), and the ball on the arm flies on.

  uv run python examples/band_catapult.py && anvil-motion run examples/band-catapult.json --study band
"""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from shapes import ALU, STEEL, bore_y, box, pin_y, sphere, stop_y  # noqa: E402

R_PIN = 0.004
Z_FLOOR = -0.30
ANCHOR = [-0.10, 0, 0.15]  # on the frame, up and behind the pivot


def spec():
    frame = box("frame", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    frame["faces"] += [bore_y(R_PIN + 1e-4, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"),
                       stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.30, 0.02, 0.01), centre=(0.10, 0.021, 0), rho=ALU)  # x from -0.05 to 0.25, pivot at 0
    arm["faces"] = [pin_y(R_PIN, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    stop = box("stopbar", (0.012, 0.06, 0.012), pos=(-0.035, 0.021, 0.095), grounded=True, rho=STEEL)
    ball = sphere("ball", 0.010, (0.22, 0.021, 0.005 + 0.010 + 1e-4), rho=STEEL)
    floor = box("floor", (3.0, 0.5, 0.02), pos=(-1.0, 0, Z_FLOOR - 0.01), grounded=True, rho=STEEL)
    study = {
        "id": "band", "kind": "motion",
        "question": "How high does an 8 cm natural-rubber band (6 x 3 mm) throw a 33 g steel ball off a 30 cm arm?",
        "constants": [
            {"name": "E_r", "value": "1.5 MPa",
             "source": "natural rubber, small-strain Young's modulus 1-5 MPa (NETZSCH NR, https://analyzing-testing.netzsch.com/en/polymers-netzsch-com/elastomers/nr-natural-rubber); pure-gum vulcanizates 1-2 MPa (L. A. Wood, NIST). verified: false (read via search summaries)"},
            {"name": "A0", "value": "6 mm * 3 mm", "source": "the band's section in the question"},
            {"name": "L0", "value": "8 cm", "source": "the band's free length in the question"},
            {"name": "bz0", "value": "0.0151 m", "source": "the ball's starting height in the geometry"},
        ],
        "quantities": [
            {"name": "L", "kind": "scalar", "unit": "m"},
            {"name": "lam", "kind": "scalar", "unit": "1"},
            {"name": "F_band", "kind": "scalar", "unit": "N"},
            {"name": "bvx", "kind": "scalar", "unit": "m/s"}, {"name": "bvz", "kind": "scalar", "unit": "m/s"},
            {"name": "bz", "kind": "scalar", "unit": "m"}, {"name": "ang", "kind": "scalar", "unit": "rad"},
        ],
        "equations": [
            {"id": "len", "kind": "algebraic", "expr": "L = length(arm@[0.05,0.021,0], frame@[%g,%g,%g])" % tuple(ANCHOR)},
            {"id": "stretch", "kind": "algebraic", "expr": "lam = L / L0"},
            # neo-Hookean uniaxial nominal stress G*(lam - 1/lam^2); a band goes slack, it never pushes
            {"id": "band", "kind": "algebraic", "expr": "F_band = E_r/3 * A0 * max(0, lam - 1/lam**2)"},
            {"id": "bvx", "kind": "algebraic", "expr": "bvx = vel_x(ball)"},
            {"id": "bvz", "kind": "algebraic", "expr": "bvz = vel_z(ball)"},
            {"id": "bz", "kind": "algebraic", "expr": "bz = pos_z(ball)"},
            # the arm relative to the frame: arm~frame measures the frame relative to the arm, hence the minus.
            # The pivot axis is +y: lifting the arm tip is a NEGATIVE angle.
            {"id": "ang", "kind": "algebraic", "expr": "ang = -angle(arm~frame)"},
        ],
        "apply": [{"force": "F_band", "between": ["arm@[0.05,0.021,0]", "frame@[%g,%g,%g]" % tuple(ANCHOR)]}],
        "time": {"end": "1.0 s", "dt": "1 ms"},
        "free": ["ball"],  # meant to fly: free_parts does not warn about it
        "checks": ["units", "energy_balance"],
        # The direction matters: a first version's band was weaker than gravity, the arm fell, and a
        # speed-only requirement passed on a FALLING ball. Ask for height gained.
        "requirements": [{"name": "the ball goes up", "expr": "max(bz) - bz0 > 0.05"}],
    }
    return {"name": "band-catapult", "revision": 1, "instances": [frame, arm, stop, ball, floor], "surfaces": [],
            "studies": [study]}


if __name__ == "__main__":
    (here / "band-catapult.json").write_text(json.dumps(spec(), indent=1))
    print("wrote", here / "band-catapult.json")
