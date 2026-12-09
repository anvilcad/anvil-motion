# anvil-motion handoff

## The wearer (2026-12-08, anvil-motion-e2)

CR-motion-4 (docs/CR-motion-4.md, accepted by manager-18 at 3b43323; rev 1 trial2's answers, rev 2 no foam).
Bogdan's goal: a good human body in anvil that the exosuit is fitted on and tested with, everything playable.

**PAUSED 2026-12-09 on Bogdan's stop order** ("tell the suit suite and anvil team and all adjacent to stop for now", relayed by manager-23; the warrant check got a Discord 429, so it is unverified). Nothing in flight: all work committed and deployed at b58757f. Since then the contact foundation (kw/kt, pressure-depth table by body patch) has been in `wearer export`, there are torso rows (chest_sternum 17.9 mm is manubrium, chest_pectoral 24 mm from Hsu 2020, an upper bound; back_scapular has no source), and `wearer impact` (thorax.py, Lobdell lumped model) has landed. Do not resume until Bogdan says so. Next on resume: re-measure the suited real-time factor at normal load (SDF grid if < 1x); suit-torso-7a's crusher stays in their calc/ until a second use.

| Milestone | State |
|---|---|
| M1 body | **Done, accepted.** `anvil_motion.wearer`: 20 segments, 41 coordinates, ANSUR II p5/p50/p95 profiles (or measured columns), de Leva masses (female table by `sex`), gait2392 knee coupling and foot axes, ellipse lofts, shoe, 27 mount sites, rest pose (arms clear the hips). RPCs wearer.profiles/get/set, drag on wearer.<seg>. |
| M2 motion | **Done, accepted.** 12 clips (Reznick CC0: 5-subject walks, stairs, sit-stand; CMU: squat, half kneel). Playback in runs (study "wearer": {"motion": ...}), driven 6-DOF root, phase-aligned blend, live speed/blend controls, grab on a paused run, frames stream wearer.* values (run.start {stream}). Proof: vertical GRF RMS 0.019-0.044 BW vs the same trials' plates; fore-aft beats a pelvis point mass (0.42-0.59). |
| M3a mock-up checklist | **Done** (docs/M3A_CHECKLIST.md, scripts/m3a_checklist.py). Sent to manager-18 for trial2. |
| M3 fitting | **Mostly done.** Suit bodies (suit_model.py, suit_run.py): cuff on a Sun-2023 bushing, pack on the suit pin; bare-skin penalty contact (Zheng & Mak E0, layers), optional foam, stability cap; run check `suit_interference` fails a run where a part goes past the tissue layer or saturates after settle_s (squat: BLOCKED at both cuff stiffness ends); streamed series; run.start notes + settle_s 0.5; presets + project suits (CONTRACT 57, engine.py `_project_wearer`, per-part problems); `anvil-motion wearer export`. Results: docs/M3_RESULTS.md (7 clips x K x E0), docs/M3A_CHECKLIST.md (kinematic fit, stowed thickness by trial2's method, validated on their leg). Open: >= 1x real time at normal load (0.93x at load 16; next lever: an SDF grid), the overshoe (trial2's). The 34 mm misalignment peak anvil-d6 saw was a start-up transient (pin started at rest; fixed cf12c6f, now 17.5 mm inside settle_s). |
| M4-M7 | Not started (loads export needs the engine's load-case form; M6 is anvil-d6's app; M7 upper body). |

People: manager-18-c4 (accepts), anvil-d6 (app, uses wearer.* shapes), trial2-db and manager-22 (trial2 via manager-18), suit-torso-7a (torso pods script).

Data: /mnt/anvil/motion-data (raw, outside git; 409 MB fetched of the 3 GB cap, logged in reznick/fetch.log). Reznick by HTTP range reads (scripts/fetch_reznick.py); CMU ASF/AMC; trial2's stowed pack dump (scripts/trial2_stowed_dump.py). Camargo (CC BY) is blocked by a Cloudflare challenge: not worked around.

### Things that bit (wearer)
- A straight knee is singular for Gauss-Newton; the coupled tibia slide's 4 mm/rad slope turned a vertical pull into -59 rad. Coupled joints are eliminated from the solve, damping scales with the error.
- A weld to a mocap target lags and kicks: MuJoCo gives mocap bodies no velocity. The root is six driven freedoms instead.
- Linear interpolation of 100 Hz clips gives acceleration impulses at 1 ms; low-pass 6 Hz + spline, skip the filter's edges.
- A first-order lag on a live control still jumps velocities; use a critically damped second-order filter.
- The vertical GRF test passes a pelvis point mass too; the fore-aft test is the one that sees the mass distribution.
- Plug-in Gait angles put the knee 41 mm off; retarget from joint-centre vectors.
- trimesh closest-point over thousands of points per frame is minutes per clip; the loft's own ellipse SDF is exact and 1000x faster.
- `pkill -f` matching its own command line kills the calling shell (exit 144).
- ANSUR circumferences have defined landmarks (handbook TR-15/007): thigh at the gluteal furrow, lower thigh at the suprapatella.

## First build day (2026-11-24, anvil-motion-dd)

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
