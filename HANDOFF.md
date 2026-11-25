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
| M1: assembly data, joints from geometry, drag | **Done end to end**: anvil-19 confirmed it through the UI (drag the pin in, snap, Play; the pin rests on its head). tests/test_engine_path.py runs the same path against a real engine (scripts/test-engine.sh prints the installed engine, or one pinned to a commit). |
| M2: play; pendulum within 1 %, four-bar within 0.5° | Done: +0.046 %, 0.017°. |
| M3: servo driven by firmware; stall flagged with numbers | Done: demo 1 settles within 0.0008°; a stall fails its requirement with numbers. |
| M4: conditions, sweeps, Ask builds assemblies | Conditions and sweeps are live (CONTRACT 54; the SG90 boundary is 166.4 g against 165.9 g by hand). Ask: anvil-ba has the guide (docs/AUTHORING.md), three graded cases (docs/EVAL_CASES.md, bench/ground_truth.py) and MCP tools. Its prompt and eval are anvil-ba's. |

## Live control (CONTRACT 55)

Built and live:
- study controls (`control("name")`);
- board inputs, batched or single, plus serial;
- `run.step`;
- firmware outputs, the line trace and watched globals, relayed from circuits;
- input timelines replayed by simulated time.

Measured: 14 ms (a study control) and 18/36 ms (a pushbutton's serial line and
the servo target) from the input to the screen. Demo: `examples/button_servo.py`;
tests: `tests/test_interactive.py`, plus `tests/test_board_live.py` (needs
circuitsd on 7880). The app's panel is anvil-19's, under way. Still open at
circuits: serial into the UART, and human labels for inputs.

## Open, in priority order

1. **Collision for unseated parts**: done (collision.py). Concave parts decompose
   in the background and are cached in $ANVIL_MOTION_HOME/coacd. Unmeasured: a
   part with many concave features (decomposition time and piece count on a real
   bracket).
2. **Bogdan's laptop** is untested for every speed number. The manager will ask
   him once M1 is accepted.
3. **Chemistry plays back, not live** (0.03x). Adaptive physics dt, with a
   rollback of the Cantera state around ignition, is the remaining idea. It is
   not built.
4. **Vector symbols and point forces** (`pos(i)` as a vector,
   `{"force": vec, "at": ...}`).
5. **The SG90 record** is verified against Rapid Online's sheet (read). TowerPro's
   own PDF mirror did not answer; retry it.
6. **anvil-lang 2b** is the engine's. Motion is already on 756b03a.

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
- **Test the path production uses.** "Fixed" was announced twice for the
  falling pin. The first fix was real but on another path: motion never
  re-read the engine after load. Only the real-engine test showed it.
- **Check direction, not just magnitude.** A "throws faster than 2 m/s"
  requirement passed on a falling ball (demo 3's first band was too weak).
- A Cantera Wall with a changing velocity restarts CVODES every step
  (~1 ms); a constant one costs 13 us.
- Chain the tests and the commit with `&&`, never `;`.
