"""Live control demo: a pushbutton on the emulated Uno moves the servo arm.

Builds examples/button-servo/: a circuits project (Uno, a pushbutton on D2 to GND with
INPUT_PULLUP, an SG90 on D9) whose sketch writes 90 deg and prints "pressed" while the
button is held, 0 deg otherwise; and button-servo.json, the servo arm with demo 1's servo
study made interactive. Needs circuitsd on 7880 with arduino-cli.
"""
import asyncio
import copy
import json
import sys
from pathlib import Path

from websockets.asyncio.client import connect

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import servo_firmware as demo1  # noqa: E402

out = here / "button-servo"
ele = out / "electronics"
SKETCH = """// Hold the button on D2 (to GND, internal pull-up): the servo goes to 90 deg.
#include <Servo.h>
Servo s;
bool was = false;
void setup() { s.attach(9); pinMode(2, INPUT_PULLUP); Serial.begin(115200); }
void loop() {
  bool down = digitalRead(2) == LOW;
  if (down != was) { Serial.println(down ? "pressed" : "released"); was = down; }
  s.write(down ? 90 : 0);
  delay(2);
}
"""


async def setup():
    ele.mkdir(parents=True, exist_ok=True)
    pro = ele / "button.kicad_pro"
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
                     {"id": "btn", "type": "wokwi-pushbutton"}):
            if part["id"] not in have:
                await call("wiring.op", op="part.add", part=part)
        if not cur.get("wires"):
            for a, b in (("uno:9", "sg90:PWM"), ("uno:2", "btn:1.l"), ("btn:2.l", "uno:GND.1")):
                await call("wiring.op", op="wire.add", **{"from": a, "to": b})
        await call("fw.write", name="button", file="button.ino", text=SKETCH)
        print("firmware build:", "ok" if await call("fw.build", name="button") else "FAILED")
        print("board inputs:", await call("sim.inputs"))


def main():
    asyncio.run(setup())
    spec = json.loads((here / "servo-firmware" / "servo-firmware.json").read_text())
    st = copy.deepcopy(spec["studies"][0])
    st["id"] = "button"
    st["question"] = "Hold the button: does the arm go to 90 deg?"
    st["couple"] = {"service": "anvil-circuits", "project": str(ele / "button.kicad_pro"), "firmware": "button",
                    "pins": ["9"], "exchange": "5 ms"}
    st["time"] = {"end": "3 s", "dt": "1 ms"}
    st["requirements"] = []
    spec["name"] = "button-servo"
    spec["studies"] = [st]
    (out / "button-servo.json").write_text(json.dumps(spec, indent=1))
    print("wrote", out / "button-servo.json")


if __name__ == "__main__":
    main()
