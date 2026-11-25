"""Demo 1: a servo arm driven by real firmware in the anvil-circuits emulator.

Creates examples/servo-firmware/: a circuits project (an Uno, an SG90 on D9, a sketch
sweeping 0/90/180 deg) set up through circuitsd's own API, and servo-firmware.json,
the motion spec with the study. Then:  anvil-motion run examples/servo-firmware/servo-firmware.json --study servo

Needs circuitsd on ws://127.0.0.1:7880 with arduino-cli (ownbox install anvil-circuits).
"""
import asyncio
import json
import sys
from pathlib import Path

from websockets.asyncio.client import connect

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "tests"))
from test_run import arm_spec  # noqa: E402

out = here / "servo-firmware"
ele = out / "electronics"
SKETCH = """// SG90 on D9: 0, 90, 180 degrees, 600 ms each, then back to 90 and hold.
#include <Servo.h>
Servo s;
void setup() { s.attach(9); }
void loop() {
  int a[] = {0, 90, 180, 90};
  for (int i = 0; i < 4; i++) { s.write(a[i]); delay(600); }
  while (1) {}
}
"""
sg90 = json.loads((here / "datasheets" / "sg90.json").read_text())

STUDY = {
    "id": "servo", "kind": "motion",
    "question": "Does an SG90 on D9 follow the sketch with a 10 g arm and a 20 g tip load?",
    "parameters": {"Kp": {"value": "3 N*m/rad", "source": "stand-in for the servo's internal loop: stiff enough to settle in about 0.1 s"},
                   "Kd": {"value": "0.004 N*m*s/rad", "source": "stand-in: damps the PD without slowing it below the slew limit"}},
    "constants": [
        {"name": "tau_s", "value": sg90["stall_torque"]["value"], "source": "datasheet:sg90#stall_torque " + sg90["stall_torque"]["source"]},
        {"name": "w_free", "value": "1.0472 rad / (0.1 s)", "source": "datasheet:sg90#speed (0.1 s/60 deg)"},
        {"name": "p0", "value": "544 us", "source": "Arduino Servo library MIN_PULSE_WIDTH"},
        {"name": "p_span", "value": "1856 us", "source": "Arduino Servo library: 2400 - 544 us"},
    ],
    "quantities": [
        {"name": "theta_t", "kind": "scalar", "unit": "rad"},
        {"name": "th_arm", "kind": "scalar", "unit": "rad"},
        {"name": "w_arm", "kind": "scalar", "unit": "rad/s"},
        {"name": "tau_hi", "kind": "scalar", "unit": "N*m"},
        {"name": "tau_lo", "kind": "scalar", "unit": "N*m"},
        {"name": "tau", "kind": "scalar", "unit": "N*m"},
        {"name": "err_deg", "kind": "scalar", "unit": "1"},
    ],
    "equations": [
        {"id": "target", "kind": "algebraic", "expr": "theta_t = (pin(\"D9\").pulse - p0) / p_span * pi"},
        # The seat arm~block measures its SECOND part (the block) relative to the first (the arm):
        # the arm's own angle relative to the block is the negative.
        {"id": "arm_angle", "kind": "algebraic", "expr": "th_arm = -angle(arm~block)"},
        {"id": "arm_speed", "kind": "algebraic", "expr": "w_arm = -omega(arm~block)"},
        # DC motor behind an H-bridge at +-V: tau = tau_s*(u - omega/w_free), u in [-1, 1].
        # Driving with the motion it fades to 0 at free speed; braking against it, it has more.
        {"id": "drive_limit", "kind": "algebraic", "expr": "tau_hi = tau_s * (1 - w_arm / w_free)"},
        {"id": "brake_limit", "kind": "algebraic", "expr": "tau_lo = -tau_s * (1 + w_arm / w_free)"},
        # No pulse yet = no signal: a hobby servo is limp until the first pulse arrives.
        {"id": "servo", "kind": "algebraic",
         "expr": "tau = sign(pin(\"D9\").pulse) * clamp(Kp*(theta_t - th_arm) - Kd*w_arm, tau_lo, tau_hi)"},
        {"id": "err", "kind": "algebraic", "expr": "err_deg = (theta_t - th_arm) * 180 / pi"},
    ],
    "apply": [{"torque": "-tau", "on": "arm~block"}],  # tau turns the arm; on arm~block + turns the block
    "couple": {"service": "anvil-circuits", "project": str(ele), "firmware": "servo", "pins": ["9"]},
    "time": {"end": "2.6 s", "dt": "1 ms"},
    "checks": ["units", "energy_balance"],
    "requirements": [
        # Braking torque legitimately exceeds the stall rating while slewing; a stall is failing to HOLD.
        {"name": "holds without stalling", "expr": "abs(final(tau)) < 0.95*tau_s"},
        {"name": "settled on the final 90 deg", "expr": "abs(final(err_deg)) < 3"},
    ],
}


async def setup_circuits():
    ele.mkdir(parents=True, exist_ok=True)
    pro = ele / "servo.kicad_pro"
    if not pro.exists():
        pro.write_text("{}\n")
    async with connect("ws://127.0.0.1:7880", max_size=2 ** 26) as ws:
        n = 0

        async def call(m, **p):
            nonlocal n
            n += 1
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": n, "method": m, "params": p}))
            while True:
                r = json.loads(await asyncio.wait_for(ws.recv(), 300))
                if r.get("id") == n:
                    if "error" in r:
                        print(m, "->", r["error"]["message"])
                    return r.get("result")

        await call("circuits.hello", client="anvil-motion-example")
        await call("project.open", path=str(pro))
        cur = await call("wiring.get") or {}
        have = {p["id"] for p in (cur.get("parts") or [])}
        for part in ({"id": "uno", "type": "wokwi-arduino-uno"}, {"id": "sg90", "type": "wokwi-servo"}):
            if part["id"] not in have:
                await call("wiring.op", op="part.add", part=part)
        if not cur.get("wires"):
            await call("wiring.op", op="wire.add", **{"from": "uno:9", "to": "sg90:PWM"})
        await call("fw.write", name="servo", file="servo.ino", text=SKETCH)
        b = await call("fw.build", name="servo")
        print("firmware build:", "ok" if b and b.get("ok", True) else b)


def main():
    asyncio.run(setup_circuits())
    spec = arm_spec(mu=None, L=0.1, mass=0.01)
    # The 20 g tip load is part of the arm: a 10 g, 0.1 m rod plus 20 g at x = 0.1 m.
    arm = next(i for i in spec["instances"] if i["id"] == "arm")
    m_rod, m_tip, L = 0.01, 0.02, 0.1
    m = m_rod + m_tip
    cx = (m_rod * L / 2 + m_tip * L) / m
    Iyy = m_rod * L * L / 12 + m_rod * (L / 2 - cx) ** 2 + m_tip * (L - cx) ** 2
    I = arm["inertia"]
    arm["mass"], arm["com"] = m, [cx, 0, 0]
    arm["inertia"] = [[I[0][0], 0, 0], [0, Iyy + I[0][0], 0], [0, 0, Iyy + I[0][0]]]
    spec["name"] = "servo-firmware"
    spec["revision"] = 1
    spec["studies"] = [STUDY]
    (out / "servo-firmware.json").write_text(json.dumps(spec, indent=1))
    print("wrote", out / "servo-firmware.json")


if __name__ == "__main__":
    main()
