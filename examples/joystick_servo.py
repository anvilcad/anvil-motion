"""Live-control demo with both kinds of input: a JOYSTICK on the emulated board steers the
servo through the firmware, and a STUDY CONTROL slider ("push") leans on the arm with an
extra torque, so you can watch the servo fight back and stall.

Builds examples/joystick-servo/: a circuits project (Uno, SG90 on D9, analog joystick on
A0/A1 with its button on D2) whose sketch maps the joystick's x to 0..180 deg and prints the
target when it changes; and joystick-servo.json, demo 1's servo arm with an interactive study.
Needs circuitsd on 7880 with arduino-cli. Run with run.start {study: "steer", interactive: true}.
"""
import asyncio
import copy
import json
import sys
from pathlib import Path

from websockets.asyncio.client import connect

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))

out = here / "joystick-servo"
ele = out / "electronics"
SKETCH = """// Joystick x (A0) steers the servo on D9; pressing the stick (D2, active low) centres it.
#include <Servo.h>
Servo s;
int last = -1;
void setup() { s.attach(9); pinMode(2, INPUT_PULLUP); Serial.begin(115200); }
void loop() {
  int target = digitalRead(2) == LOW ? 90 : map(analogRead(A0), 0, 1023, 0, 180);
  if (abs(target - last) >= 3) { Serial.print("target "); Serial.println(target); last = target; }
  s.write(target);
  delay(5);
}
"""


async def setup():
    ele.mkdir(parents=True, exist_ok=True)
    pro = ele / "joystick.kicad_pro"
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

        await call("project.open", path=str(pro))
        cur = await call("wiring.get") or {}
        have = {p["id"] for p in (cur.get("parts") or [])}
        for part in ({"id": "uno", "type": "wokwi-arduino-uno"}, {"id": "sg90", "type": "wokwi-servo"},
                     {"id": "stick", "type": "wokwi-analog-joystick"}):
            if part["id"] not in have:
                await call("wiring.op", op="part.add", part=part)
        if not cur.get("wires"):
            for a, b in (("uno:9", "sg90:PWM"), ("stick:HORZ", "uno:A0"), ("stick:VERT", "uno:A1"),
                         ("stick:SEL", "uno:2"), ("stick:VCC", "uno:5V"), ("stick:GND", "uno:GND.1")):
                await call("wiring.op", op="wire.add", **{"from": a, "to": b})
        await call("fw.write", name="joystick", file="joystick.ino", text=SKETCH)
        print("firmware build:", "ok" if await call("fw.build", name="joystick") else "FAILED")
        print("board inputs:", [(i.get("label"), [c["control"] for c in i["controls"]]) for i in await call("sim.inputs")])


def main():
    asyncio.run(setup())
    spec = json.loads((here / "servo-firmware" / "servo-firmware.json").read_text())
    st = copy.deepcopy(spec["studies"][0])
    st["id"] = "steer"
    st["question"] = "Steer the arm with the joystick; push on it with the slider: when does the SG90 give way?"
    st["controls"] = [{"name": "push", "unit": "N*m", "range": [-0.25, 0.25], "default": 0,
                       "label": "Push on the arm"}]
    st["quantities"].append({"name": "tau_total", "kind": "scalar", "unit": "N*m"})
    st["equations"].append({"id": "push", "kind": "algebraic", "expr": "tau_total = tau + control(\"push\")"})
    st["apply"] = [{"torque": "-tau_total", "on": "arm~block"}]  # see servo_firmware.py: arm~block turns the block
    st["couple"] = {"service": "anvil-circuits", "project": str(ele / "joystick.kicad_pro"), "firmware": "joystick",
                    "pins": ["D9"], "exchange": "5 ms", "trace": {"every": 64}, "watch": ["last"]}
    st["time"] = {"end": "60 s", "dt": "1 ms"}
    st["requirements"] = []
    spec["name"] = "joystick-servo"
    spec["studies"] = [st]
    (out / "joystick-servo.json").write_text(json.dumps(spec, indent=1))
    print("wrote", out / "joystick-servo.json")


if __name__ == "__main__":
    main()
