"""Speed bar: 20 parts (10 block + arm pairs) with firmware coupled, 1 ms lockstep.

One Uno drives 10 SG90s on D2..D11 (the Servo library handles 12 on Timer1). Each arm
runs the demo-1 servo study. Prints the real-time factor and where the time goes.

  uv run python bench/scene20_firmware.py [--seconds 3]
"""
import argparse
import asyncio
import copy
import json
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "examples"))
sys.path.insert(0, str(here.parent / "tests"))
import servo_firmware as demo  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402

from anvil_motion.assembly import load  # noqa: E402
from anvil_motion.run import Run, RunOptions  # noqa: E402
from anvil_motion.study import compile_study  # noqa: E402

N = 10
PINS = [str(2 + k) for k in range(N)]
out = here / "scene20-firmware"
ele = out / "electronics"
SKETCH = "#include <Servo.h>\nServo s[%d];\nint pins[] = {%s};\n" % (N, ", ".join(PINS)) + """
// Servo 0 runs a bang-bang hold around 90 deg on the pot at A0, which motion drives from arm 0's
// own angle: a closed loop through the firmware whose limit cycle depends on the delay, so the
// two-way exchange interval matters. The other nine sweep.
void setup() { for (int i = 0; i < %d; i++) s[i].attach(pins[i]); }
void loop() {
  for (int a = 0; a <= 180; a += 45) {
    for (int i = 1; i < %d; i++) s[i].write((a + 18 * i) %% 181);
    unsigned long t0 = millis();
    while (millis() - t0 < 300) { s[0].write(analogRead(A0) > 512 ? 60 : 120); delay(1); }
  }
}
""" % (N, N)


async def setup():
    ele.mkdir(parents=True, exist_ok=True)
    (ele / "scene20.kicad_pro").write_text("{}\n")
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

        await call("project.open", path=str(ele / "scene20.kicad_pro"))
        cur = await call("wiring.get") or {}
        have = {p["id"] for p in (cur.get("parts") or [])}
        if "uno" not in have:
            await call("wiring.op", op="part.add", part={"id": "uno", "type": "wokwi-arduino-uno"})
        if "pot" not in have:  # two-way variant: arm0's angle fed back on A0
            await call("wiring.op", op="part.add", part={"id": "pot", "type": "wokwi-potentiometer"})
            await call("wiring.op", op="wire.add", **{"from": "pot:SIG", "to": "uno:A0"})
        wires = {(w.get("from"), w.get("to")) for w in ((await call("wiring.get")) or {}).get("wires", [])}
        for a, b_ in (("pot:VCC", "uno:5V"), ("pot:GND", "uno:GND.1")):  # a wiper needs both ends powered
            if (a, b_) not in wires:
                await call("wiring.op", op="wire.add", **{"from": a, "to": b_})
        for k, pin in enumerate(PINS):
            if f"sv{k}" not in have:
                await call("wiring.op", op="part.add", part={"id": f"sv{k}", "type": "wokwi-servo"})
                await call("wiring.op", op="wire.add", **{"from": f"uno:{pin}", "to": f"sv{k}:PWM"})
        await call("fw.write", name="multi", file="multi.ino", text=SKETCH)
        b = await call("fw.build", name="multi")
        print("firmware build:", "ok" if b else b)


def scene():
    base = json.loads((here.parent / "examples" / "servo-firmware" / "servo-firmware.json").read_text())
    st0 = base["studies"][0]
    insts, study = [], {k: copy.deepcopy(v) for k, v in st0.items() if k not in ("equations", "apply", "quantities", "requirements")}
    study.update(id="multi", equations=[], apply=[], quantities=[], requirements=[])
    study["couple"] = {"service": "anvil-circuits", "project": str(ele / "scene20.kicad_pro"), "firmware": "multi", "pins": PINS}
    study["time"] = {"end": "3 s", "dt": "1 ms"}
    for k in range(N):
        for inst in base["instances"]:
            i = copy.deepcopy(inst)
            i["id"] = f"{inst['id']}{k}"
            i["pose"]["pos"][0] += 0.3 * k
            insts.append(i)
        s = f"arm{k}/block{k}"
        for q in st0["quantities"]:
            study["quantities"].append({**q, "name": f"{q['name']}{k}"})
        rn = {n["name"]: f"{n['name']}{k}" for n in st0["quantities"]}
        for e in st0["equations"]:
            ex = e["expr"].replace("arm/block", s).replace('pin("D9")', f'pin("D{PINS[k]}")')
            for a, b in sorted(rn.items(), key=lambda x: -len(x[0])):
                import re
                ex = re.sub(rf"\b{a}\b", b, ex)
            study["equations"].append({**e, "id": f"{e['id']}{k}", "expr": ex})
        study["apply"].append({"torque": f"tau{k}", "on": s})
    return {"name": "scene20", "instances": insts, "surfaces": [], "studies": [study]}


async def main(seconds):
    await setup()
    spec = scene()
    asm = load(spec)
    print("instances", len(asm.built.body_of), "seats", len(asm.seats))
    c = compile_study(spec["studies"][0], asm.seat_map, asm.instance_ids)
    import dataclasses
    from anvil_motion.study import ApplyEntry
    two_way = compile_study({**spec["studies"][0], "quantities": spec["studies"][0]["quantities"] + [{"name": "potv", "kind": "scalar", "unit": "1"}],
                             "equations": spec["studies"][0]["equations"] + [{"id": "pot", "kind": "algebraic", "expr": "potv = angle(arm0/block0) / pi"}],
                             "apply": spec["studies"][0]["apply"] + [{"input": "potv", "to": {"part": "pot", "control": "value"}}]},
                            asm.seat_map, asm.instance_ids)
    lock = dataclasses.replace(two_way, couple={**two_way.couple, "exchange": "1 ms"})
    for label, cc in (("physics + 10 servo studies, no firmware", dataclasses.replace(c, couple=None)),
                      ("with firmware, one-way (chunked, pipelined)", c),
                      ("with firmware, two-way, 1 ms lockstep", lock),
                      ("with firmware, two-way, 5 ms exchange (default) + exchange_convergence check", two_way)):
        c_run = cc
        t0 = time.perf_counter()
        res = await Run("bench", asm.built, c_run, asm.seats, [], RunOptions(realtime=False, t_end=seconds)).execute()
        if res["status"] == "error":
            print(label, "ERROR", res["error"])
            continue
        wall = time.perf_counter() - t0
        rt = next(x for x in res["checks"] if x["name"] == "realtime")
        ex = next((x for x in res["checks"] if x["name"] == "exchange_convergence"), None)
        if ex:
            print("   exchange_convergence:", ex["status"], ex["detail"])
        eb = next(x for x in res["checks"] if x["name"] == "energy_balance")
        main_wall = wall - (float(ex["detail"].rsplit("check cost ", 1)[1].split(" s")[0]) if ex and "check cost" in ex["detail"] else 0.0)
        print(f"{label}: {seconds / main_wall:.2f}x real time for the run itself; loop says {rt['detail']}; energy {eb['status']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3.0)
    asyncio.run(main(ap.parse_args().seconds))
