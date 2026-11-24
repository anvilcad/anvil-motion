# anvil-motion handoff (2026-11-24, anvil-motion-dd)

The state of the service at the end of the first build day. Read README.md first:
it has the measurements and the limitations. Contract: anvil CONTRACT.md
section 51 (51.10 = as built).

## Where things are

- Live: the user unit `anvil-motion.service` on ws://127.0.0.1:7881, installed
  through ownbox (`~/.local/share/ownbox/tools/anvil-motion`).
- Update it with `ownbox sync && ownbox update anvil-motion --yes`. Never
  `git pull` in the tool dir.
- Repo: BogdanStamenovic/anvil-motion (private). anvil-lang is pinned in uv.lock
  over SSH, at the same rev as the engine (dfd93f5).
- Tests: `uv run pytest -q`, 31 tests, about 3 s. They need no services.
- Firmware benches need circuitsd on 7880 with arduino-cli:
  - `bench/scene20_firmware.py`: the 20-part speed bar in four modes;
  - `examples/servo_firmware.py`: demo 1, which writes its circuits project
    into `examples/servo-firmware/`.
- `bench/ab.py` is the contact A/B measurement (docs/AB.md). It needs the dev
  dependencies.

## Milestones (ASSEMBLY.md)

| | State |
|---|---|
| M1: assembly data, joints from geometry, drag | Motion side done: seats from faces, snap (place.preview), drag. The engine side is live (anvil-f8 2facf67). **Not yet seen end to end in the app**; anvil-19 is wiring it against the live engine. |
| M2: play; pendulum within 1 %, four-bar within 0.5° | Done: +0.046 %, 0.017° (tests/test_model.py). |
| M3: servo driven by firmware; stall flagged with numbers | Done: demo 1 settles within 0.0008° of the firmware's target; a stall fails a requirement with its numbers (tests/test_run.py). |
| M4: conditions, sweeps, Ask builds assemblies | **Not started.** Sweeps need their own CR. Ask (anvil-ba) has not been told how to write motion studies yet; section 51.4 is what it needs. |

## Open, in priority order

1. **The app end to end** (anvil-19): load from the engine, snap, drag, Play with
   a study, a remedy offered on a failed check. Watch the first real use; the
   seat recognition tolerances (0.5 mm fit, 5 mm / 10° capture) were set from
   synthetic cases and from one real engine part.
2. **Bogdan's laptop is untested** for every speed number.
3. **anvil-lang step 2** (anvil-f8): when the compiled System lands, delete the
   interim compiler in study.py (`compile_study` keeps its signature).
4. **CoACD for concave unseated parts**: measured in AB.md, not wired in. It has
   to run in the background on part change and be cached, because decomposition
   takes 1.4-27 s.
5. **Surface records** (dry/greased/oiled with cited mu): anvil-f8 is
   researching them. Until then the picker shows `verified: false` placeholders
   and seats without data run frictionless, saying so.
6. **Vector symbols and point forces** (`pos(i)` as a vector,
   `{"force": vec, "at": ...}`).
7. **The SG90 record** is verified against Rapid Online's sheet (read). TowerPro's own PDF mirror did not answer; retry it.

## Things that bit, so they don't again

- MjSpec reads joint ranges in degrees unless `compiler.degree = False`.
- MuJoCo 4: joint damping is a 3-vector; equality data has 12 slots, with the
  body2 anchor filled from qpos0.
- `E0 or E1` treated an energy of 0.0 J as missing, so every balance passed
  vacuously.
- Gauss-Newton 2-cycles when a drag target is out of reach; the line search
  stays.
- A torque-speed cap that falls to zero above free speed lets gravity run a
  servo arm away. An H-bridge brakes.
- `ruamel.yaml` must be imported before Cantera on CPython 3.14, or Cantera
  segfaults.
- Cantera: re-initialising CVODES every step costs 5x; drive the volume through
  a Wall instead.
- In ownbox.yaml, a `: ` inside a plain scalar is a mapping, so quote commands.
  tests/test_manifest.py guards this.
- A stale ownbox catalog installs with no setup steps; run `ownbox sync` first.
- A potentiometer needs VCC and GND wired, or the firmware reads nothing. A
  suspicious 0.000 % came from exactly that.
