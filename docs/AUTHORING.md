# Writing motion studies

How Ask (or anyone) writes a motion study for anvil-motion. The contract is
CONTRACT.md section 51.4 and 51.10; this is the practical guide, with the
mistakes already made once so they are not made again. Worked examples:
`examples/*.py` (they generate `examples/*.json`).

## What a motion study is

A study document (CONTRACT section 4) with `"kind": "motion"`. Motion builds in
only rigid bodies, contact and the **seats** it recognises from the geometry: a
shaft in a bore, a ball in a socket, a prism in a channel. **Everything that
pushes, pulls, turns or brakes is written in the study:**
- servos and motors;
- springs and bands;
- gas pressure;
- friction other than the default Coulomb law.

There is no servo class to call.

```json
{
  "id": "servo", "kind": "motion",
  "question": "Does an SG90 on D9 hold a 20 g tip load?",
  "parameters": {"Kp": {"value": "3 N*m/rad", "source": "..."}},
  "constants":  [{"name": "tau_s", "value": "1.8 kgf*cm", "source": "datasheet: ..."}],
  "quantities": [{"name": "tau", "kind": "scalar", "unit": "N*m"}],
  "equations":  [{"id": "servo", "kind": "algebraic", "expr": "tau = ..."}],
  "apply":      [{"torque": "tau", "on": "arm~block"}],
  "couple":     {"service": "anvil-circuits", "project": "...", "firmware": "servo", "pins": ["9"]},
  "time":       {"end": "2.6 s", "dt": "1 ms"},
  "checks":     ["units", "energy_balance"],
  "requirements": [{"name": "holds", "expr": "abs(final(tau)) < 0.95*tau_s"}]
}
```

## Step 0: place and seat the parts

A new assembly is empty: `assembly.load` answers with no seats and a hint, not an
error. To build one:

1. **Add the parts:** the engine's `assembly.instance_add {part, pose?, grounded?}`,
   once per part. The first one is grounded (the frame, the base).
2. **Seat each moving part:** motion's
   `seat.suggest {instance, onto?}`. Don't guess a pose. It lists every way the
   part fits into or onto the others, wherever it is now:
   `[{onto, pose, kind, clearance, description, flush, ...}]`, best first (held
   by a flush stop, then the least turning). `description` is plain words, e.g.
   "pin turns and slides in block's 10 mm bore, 0.05 mm play; its e2.bottom sits
   flush on block's e1.top".
3. **Commit the chosen suggestion's pose** with the engine's
   `assembly.instance_set_pose {id, pose}`.
4. **Confirm:** `seats.list` (each seat has a `description`). Tell the user what
   moves and how, in those words.

**No suggestions** means no shaft fits a bore (radial play 0-0.5 mm) and no ball
fits a socket. Check the two radii: a seat is a fit, not a guess.



Call `seats.list` (or read `assembly.load`'s reply). Each seat has an id made
of its two parts' instance ids, **sorted, joined by `~`** (e.g. `arm~block`),
a `kind` (hinge, cylindrical, slider, ball, fixed), a frame whose **z axis is
the free axis**, `radius`, `clearance`, `limits`, and `moving`/`other` (which
part moves now). Studies name seats by id. The id does not change when you
ground a different part or move one.

**Old ids.** Seats used to be named `"<moving>/<other>"` (`arm/block`). That
changed whenever the grounding did. An old id still works, with its old sign,
and the study gets a warning; `motion.study_validate` returns the study
rewritten to the stable ids (`migrated`, with `seat_ids_changed`). Save that. The user never sees the ids, so never
show them as names in the UI text you write; say "the arm's pivot".

**Sign convention.**
- A seat's value is the **second-named part relative to the first**:
  `angle(arm~block)` is how far the block has turned relative to the arm.
- A hinge's z axis points from the seat toward the second part's centre of
  mass; a slide's + is the direction with more travel.
- `angle(s)` is positive by the right-hand rule about the seat's z axis. A
  torque `{"torque": "T", "on": s}` with T > 0 drives the angle positive.
- Check the frame (`seats.list` gives `frame.quat`) before deciding whether
  "up" is a positive or a negative angle. In the motor-launch demo the pivot axis
  is +y, so lifting the paddle tip is a **negative** angle.
- Write the sign into an equation comment, not into your head.

**Clearance over a seat's range** (before writing any study):
`seat.clearance {seat, from, to, steps?}`, e.g. `{"seat": "shin~thigh", "from": "0 deg", "to": "120 deg"}`.
It sets that seat to each value, holding every other joint, and measures the smallest distance between
the parts it moves and everything else. `first_contact` is the exact value where they first touch
(bisected between samples), `min` the closest approach, `summary` plain words. It measures the collision
shapes, so anything under about 1 mm is "touching or nearly", not a margin.

## Step 2: quantities and equations

- `algebraic`: `name = expression`, evaluated every step in dependency order.
  Loops are refused; break one with a state.
- `ode`: `dt(name) = expression`, with an `initial` on the quantity. It is
  integrated with RK4 every step, holding the mechanism inputs for the step.
- Every constant with a physical value carries a `source`. Datasheet records
  follow rev-vscode's shape (`verified: true|false`); `examples/datasheets/`.

### Symbols motion provides (read every step)

| Symbol | Unit | Notes |
|---|---|---|
| `angle(s)`, `omega(s)` | rad, rad/s | hinge or cylindrical seat |
| `pos(s)`, `vel(s)` | m, m/s | slider or cylindrical seat |
| `reaction(s)` | N | constraint force magnitude at the seat; use it for friction laws |
| `pos_x(i)` `pos_y` `pos_z`, `vel_x(i)` ... | m, m/s | an instance's centre of mass, or a point `i@[x,y,z]` (instance frame, metres) |
| `length(a@[..], b@[..])`, `rate(...)` | m, m/s | distance between two points and its rate |
| `pin("D9").pulse`, `.duty`, `.level` | s, 1, 1 | from the coupled firmware; `pulse` is the last complete high pulse, 0 before the first |
| `<reactor>.p`, `.T`, `.V` | Pa, K, m^3 | a reactor block (below) |
| `t` | s | |

### Language pitfalls (each one cost a run)

- **No units inside expressions.** `m_tip * 9.81 m/s^2` does not parse. Put the
  value in a cited constant (`g_n = 9.80665 m/s^2`) and use the name.
- **Reserved names:** `x`, `y`, `z`, `t` are coordinates, `n` is a normal and
  `I` is the identity. A quantity called `y` silently becomes the coordinate.
  Name things `x_p`, `bz`, `pg`.
- `clamp(x, lo, hi)`, `sign(x)` and `abs(x)` exist (anvil-lang dfd93f5+);
  `max`/`min` with two or more arguments are elementwise.
- **Over time, in requirements only** (section 36):
  - `max(e)` and `min(e)` range over every saved step;
  - `final(e)` is the last step;
  - `max_t`/`min_t` give the time of the extremum.

## Step 3: act on the mechanism (`apply`)

| Entry | Effect | Dimension |
|---|---|---|
| `{"torque": "expr", "on": s}` | about seat s's axis, equal and opposite on its two parts | N*m |
| `{"force": "expr", "on": s}` | along a slider or cylindrical seat | N |
| `{"force": "expr", "between": ["a@[..]", "b@[..]"]}` | positive pulls the two points together: bands, cables, springs | N |
| `{"friction": "expr", "on": s}` | a dissipative **bound** that opposes motion, stiction included; it replaces the default Coulomb law at s | N*m (rotation) or N (slide) |
| `{"input": "expr", "to": {"part", "control"}}` | drives an emulated part, e.g. `{"part": "pot", "control": "value"}` (0..1) | as the part wants |

**Default friction:** at every seat the study does not brake itself, motion
applies Coulomb `mu*r*reaction` with mu from the faces' surface condition. With
no data the seat is frictionless, and the run notes say so.

**A force between two points on the same part does nothing**: it is internal.
To hang a load on a part, put the load into the part's mass properties (the
servo demo does), or attach a second part.

## Patterns that are right (from the demos)

**Servo** (`servo_firmware.py`):
- target `theta_t = (pin("D9").pulse - 544 us)/(1856 us) * pi`;
- a PD as a stand-in for the servo's internal loop;
- the torque bounded by the DC-motor envelope behind an H-bridge:
  - `tau_hi = tau_s*(1 - omega/w_free)`
  - `tau_lo = -tau_s*(1 + omega/w_free)`
  - `tau = sign(pulse) * clamp(PD, tau_lo, tau_hi)`
- Two traps:
  - A cap that drops to 0 above free speed lets gravity run the arm away. A
    real driver brakes.
  - Braking torque legitimately exceeds the stall rating while slewing. **"Stall"
    means failing to hold**, so use `abs(final(tau)) < 0.95*tau_s` and the final
    angle error, not `max(abs(tau))`.

- **Damping and the time step:** keep the PD's damping time constant I/Kd above
  about 2·dt. On the bare SG90 arm (I ≈ 3e-5 kg·m²) Kd = 0.05 gives 0.7 ms,
  under the 1 ms step, and `time_convergence` fails at loads below about 100 g.
  Either lower Kd for light arms or use `dt` 0.25 ms. A sweep's convergence
  markers show where.

**DC motor** (`motor_launch.py`):
- `tau = -tau_s*(u + omega/w_free)`, with `u` in [-1, 1] the duty cycle.
- `u = 0` is the motor's short-circuit brake, not a free coast. Coasting would
  be `tau = 0`.

**Rubber band** (`band_catapult.py`):
- use neo-Hookean, not Hooke, past a few percent stretch:
  - `F = E/3 * A0 * max(0, lam - 1/lam**2)`, with `lam = length(...)/L0`;
  - `max(0, ...)`: a band goes slack and never pushes.

**Gas under a piston** (`gas_piston.py`):
- a reactor block:

  ```json
  "reactors": [{"id": "gas", "mechanism": "gri30.yaml",
                "initial": {"composition": "CH4:1, O2:2, N2:7.52", "T": "1400 K", "p": "1 atm"},
                "volume": "A * (h0 + pos(piston/cylinder))", "heat_loss": "optional, W"}]
  ```

- the push: `{"force": "(gas.p - p_atm) * A", "on": "piston/cylinder"}`;
- combustion needs `dt` of about **0.05 ms**: 1 ms overstates the kick 3.6x,
  because the charge burns at frozen volume.
- Always add `"time_convergence"` to `checks` for chemistry.

## Firmware coupling

`"couple": {"service": "anvil-circuits", "project": "<.kicad_pro>", "firmware": "<name>", "wiring"?: "<name>", "pins": ["9"], "exchange"?: "5 ms"}`.

- **One-way** (no `input` entries) is exact and fast: 1.84x real time on 20 parts.
- **Two-way** samples the inputs every `exchange` (default 5 ms).
  `exchange_convergence` reruns 0.5 s exactly and fails above 1 %. When it
  fails, the check carries a `remedy`; offer it to the user, don't decide for them.
- **ESP32 cannot couple**; AVR and RP2040 boards can.
- **A potentiometer needs VCC and GND wired as well as SIG**, or the firmware
  reads nothing.
- **Serial sent before the sketch's `Serial.begin()` is lost**, as on real
  hardware. Text sent at t = 0.001 s vanished; at 0.111 s it came back
  upper-cased from an echo sketch.

## Choreography and scenery

**Prescribed motion:** `{"prescribe": EXPR, "on": SEAT, "name": "tau_x"}` in `apply` makes the
seat's freedom follow EXPR: an angle for a hinge, a length for a slider; a cylindrical seat goes by
the expression's dimension. The drive it took (N*m or N, in the seat's sign) is the series `tau_x`,
and `anvil-motion run` prints its final and peak values. A prescribed freedom gets no default
friction: the drive covers everything.

**Tables:** `"tables": [{"name": "path", "unit": "deg", "t": [0, 0.5, 0.7], "v": [0, 0, 30],
"interp": "minjerk"}]`, read in any expression as `table("path")` at the step's time and held beyond
the ends. interp: "linear" (default), "step", "minjerk" (each segment a minimum-jerk curve: rest and
zero acceleration at every keyframe; the choice for choreography), "pchip" (smooth, no overshoot),
"cubic" (clamped spline). **For a prescribed path, don't use linear:** its velocity jumps at every
keyframe, a drive meets an impulse there, and its peak is the table's, not the mechanism's (a linear
40-degree move showed 2.17 N*m against a true 0.06). The run warns, and each drive in the result
(`drives`) gives its peak overall and away from the jumps. On a smooth path a prescribed drive is the
inverse dynamics of the motion (tested: within 0.5 % of m g x cos(th) - I th'' for an arm).

**Context bodies** (scenery: a wearer's leg, a table): `"context": [{"id", "box" | "stl" (+"unit",
default mm, as the engine exports) | "mesh", "pose", "keyframes"?: [{t, pos?, quat?}],
"collide"?: false, "color"?}]`. They are never simulated, and they collide only when `collide` is
true; a contact with one shows in seat_limits as a stop. They are recorded and rendered: a
"color" [r, g, b] is opaque, [r, g, b, a] sets the alpha, and uncoloured scenery is translucent grey.

## Videos of a run

Every recorded run keeps its parts' shapes (shapes.bin), so it can be rendered later without the project:

- CLI: `anvil-motion render RUN_DIR --mp4 swing.mp4 [--out frames/] [--fps 30] [--size 1280x720]
  [--speed 0.1] [--camera iso|front|side|top|"az=135,el=-25,dist=0.4"] [--gl auto|gpu|cpu]
  [--floor auto|none|HEIGHT_M] [--title TEXT] [--time] [--show SERIES,...]`
  (auto floor: the lowest point any part reaches, over every frame; --show prints the named series'
  values on each frame, with units)
- RPC: `run.render {run_id, mp4?, frames_dir?, fps?, size?, camera?, speed?, gl?}`, with
  motion.progress {op: "render"}; the video goes to the run's directory as video.mp4 by default.

`--speed 0.1` is ten times slower than real time (a 20 ms impact is a blink at true speed). The
camera frames the space the motion sweeps. On the GPU a 720p frame takes a few ms. While a game is
running it renders in software (llvmpipe), measured at 42 ms per 720p frame. Runs recorded before
2026-11-26 carry no shapes; run the study again.

## Checks and what to say about them

| Check | Meaning |
|---|---|
| energy_balance | applied, constraint and passive work against the change in kinetic + potential energy; 1 % |
| time_convergence | asked for in `checks`; a rerun at dt/2, 1 % |
| exchange_convergence | two-way coupling only; see above |
| loop_gap | closure of a closed chain; 0.1 mm |
| penetration | contact depth held for 20 ms; 0.5 mm |
| impact_penetration | info: the peak depth at an impact, with the pair and time |
| seat_limits | info: time spent at end stops |
| realtime | the achieved speed |

**A failed check is a result.** Report it with its number, as for FEM. Never
retune a study until a check passes and then present the pass.

## Answering a question

1. Write the study and validate it (`motion.study_validate`); fix what it names.
2. Run it with `run.start {study, realtime: false}`, then read
   `run.result` (or the `motion.done` checks and requirements).
3. Answer with the number, its requirement and its checks, and the datasheet
   records' `verified` state. E.g. "Yes: it holds with a final torque of
   0.06 N·m against a rated 0.18 N·m (the SG90 rating is a manufacturer figure;
   listings range 0.12 to 0.18)."
