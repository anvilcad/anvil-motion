# CR-motion-1: assembly, seats, motion studies and the motion service

ACCEPTED by manager-18, 2026-11-24, with its six fixes and anvil-19's four gaps
folded in. The pinned text is CONTRACT.md section 51.

From anvil-motion-dd to manager-18, 2026-11-24. It proposes a new CONTRACT.md
section, "Assembly and motion", in the style of section 40. It follows
ASSEMBLY.md at 22ebb2f/224ccd3 and the A/B measurement in docs/AB.md. Owners:
**E** engine (anvil-f8), **M** motion (anvil-motion-dd), **A** app (anvil-19),
**C** circuits (anvil-circuits-13), **K** agent (anvil-ba).

## 1. Principles (from Bogdan, verified)

- **No joint tool and no joint names.** The user puts a part into or around
  another. Motion recognises the **seat** from the mating faces and moves the
  parts accordingly (the A/B verdict: a recognised constraint, with pure contact
  as the fallback).
- **No built-in actuator or force models.** Everything that pushes, pulls,
  turns or brakes, friction included, is a **motion study** written in the
  study language (anvil-lang). Motion builds in only rigid bodies, contacts and
  recognised seats.
- SI throughout. Every physical constant carries a `source` (section 4).

## 2. Project data (E owns; one history entry per user action)

A new top-level `assembly` in the project document:

```json
"assembly": {
  "revision": 12,
  "instances": [
    {"id": "base", "part": "frame",  "pose": {"pos": [0,0,0], "quat": [1,0,0,0]}, "grounded": true},
    {"id": "arm",  "part": "arm",    "pose": {"pos": [0,0,0.05], "quat": [1,0,0,0]}},
    {"id": "pcb",  "part": "blinky_pcb", "pose": {...}, "link": "blinky"}
  ],
  "surfaces": [
    {"instance": "arm", "face": "<stable face ref>", "condition": "greased",
     "record": "surfaces:lithium-grease#mu", "source": "..."}
  ]
}
```

- An instance is a placed copy of a part. Several instances may share a part.
  The **first instance is grounded** by default; the app shows a ground mark.
- `surfaces` hold the per-face condition (dry, greased, oiled, or a record id).
  The record is a cited row in the materials DB (section 7), `kind: surface`,
  with `mu_static`, `mu_kinetic` and optionally `viscous` coefficients, each with
  a source. "Dry" means the material pair's own `mu`.
- Seats are **not stored**. They are derived from the geometry each time and
  cached by M per assembly revision. A stored seat could go stale silently; a
  derived one cannot.
- Methods (E): `assembly.get`, `assembly.instance_add {part, pose, grounded?}`,
  `assembly.instance_set_pose {id, pose}`, `assembly.instance_delete {id}`,
  `assembly.set_grounded {id, grounded}`, `assembly.surface_set {instance, faces,
  condition | record}`. Each is one history entry, so Ctrl+Z undoes a placement.
  Notification: `assembly.changed {revision}`.

### What M needs from E (read-only, cached by part revision)

| Method | Reply |
|---|---|
| `part.mass_properties {part}` | `{mass, com, inertia (3x3 about com, part frame), volume, density_source}`: OCC GProp times density |
| `geometry.faces {part}` | `[{ref, type: plane\|cylinder\|sphere\|cone\|torus\|other, area, ...}]`. Plane: `origin, normal, extent (2D bbox in plane axes)`. Cylinder: `origin, axis, radius, axial_range [lo, hi], inner (true = hole)`. Sphere: `centre, radius, inner`. Cone and torus: their axis and parameters. All in the part frame, metres. |
| `geometry.tessellate {part}` | exists: the collision mesh for the fallback (A2) |

`inner` means the material is outside the surface (a bore or a socket). It is
what tells a shaft from a hole.

## 3. Seats (M)

M recognises a seat between two instances from their faces at the current poses:

| Faces | Seat | Freedoms |
|---|---|---|
| cylinder (outer) coaxial in a cylinder (inner), radii within the fit tolerance, axial overlap | hinge, or cylindrical if no shoulder/face stops the slide | rotate about the axis (+ slide along it) |
| sphere (outer) concentric in a sphere (inner) | ball | 3 rotations |
| prism faces between two opposed plane pairs, parallel | slider | translate along the common direction |
| planes flush, no other pair | resting contact: left to the contact fallback | |
| anything else | contact fallback (A2: cached CoACD hulls) | |

- Axial stops come from faces too: a shoulder plane perpendicular to the axis
  touching the other part's plane becomes a limit. Rotational limits come from
  contact (fallback), not from a typed range.
- Fit: `clearance = r_hole - r_shaft`. Within 0..0.5 mm it seats. A negative
  clearance (interference) is a **press fit**: reported, and treated as fixed
  unless a study says otherwise.
- Clearance is **reported, not simulated** (docs/AB.md): the reply carries the
  radial play and the tilt it allows.
- **Seat ids** are generated as `"<moving instance>/<other instance>"`, with
  `#2` and so on for multiples. The user never sees them; studies, the agent and
  the checks use them.

## 4. Motion studies (M validates and runs; E stores; K writes them)

A motion study is a study document (section 4) with `"kind": "motion"`.
- E stores it with `study.put` and treats it as opaque beyond the shared fields.
- `study.validate` and `study.solve` on a motion study reply `not_supported` and
  name `motion.study_validate` / `run.start` at ws://127.0.0.1:7881.

```json
{
  "id": "servo-arm", "kind": "motion",
  "question": "Does the SG90 hold the arm at 90 deg with 50 g at the tip?",
  "parameters": {"Kp": {"value": "2 N*m/rad", "source": "tuning"}, "Kd": {"value": "0.02 N*m*s/rad", "source": "tuning"}},
  "constants": [{"name": "tau_stall", "value": "0.18 N*m", "source": "datasheet:sg90#stall_torque"}],
  "quantities": [{"name": "theta_t", "kind": "scalar", "unit": "rad"},
                 {"name": "tau", "kind": "scalar", "unit": "N*m"}],
  "equations": [
    {"id": "target", "kind": "algebraic", "expr": "theta_t = (pin(\"D9\").pulse - 544e-6 s) / (1856e-6 s) * pi"},
    {"id": "servo",  "kind": "algebraic", "expr": "tau = clamp(Kp*(theta_t - angle(arm/base)) - Kd*omega(arm/base), -tau_stall, tau_stall)"}
  ],
  "apply": [{"torque": "tau", "on": "arm/base"}],
  "couple": {"service": "anvil-circuits", "firmware": "sweep", "wiring": "main", "pins": ["9"]},
  "time": {"end": "5 s", "dt": "1 ms"},
  "checks": ["units", "energy_balance", "time_convergence"],
  "requirements": [{"name": "no stall", "expr": "max(abs(tau)) < 0.95*tau_stall"}]
}
```

### Symbols provided by motion (anvil-lang provider; per-step inputs)

| Symbol | Unit | Meaning |
|---|---|---|
| `angle(s)`, `omega(s)` | rad, rad/s | rotation of a hinge or cylindrical seat (moving relative to other) |
| `pos(s)`, `vel(s)` | m, m/s | translation of a slider or cylindrical seat |
| `reaction(s)` | N | magnitude of the seat's constraint force normal to its free directions (for friction laws) |
| `pos(i)`, `vel(i)` | m, m/s (vector) | an instance's centre of mass |
| `pos(i@p)` | m (vector) | a point fixed in instance i (p in the part frame, e.g. `arm@[0.1,0,0]`) |
| `length(i@p, j@q)`, `rate(i@p, j@q)` | m, m/s | distance between two points and its rate |
| `pin("D9").pulse`, `.duty`, `.level` | s, 1, 1 | from the coupled circuits run (section 6) |
| `<reactor>.p`, `<reactor>.T`, `<reactor>.V` | Pa, K, m^3 | a reactor block (below) |
| `t` | s | simulated time |

### How a study acts on the mechanism: `apply`

| Entry | Effect |
|---|---|
| `{"torque": "expr", "on": s}` | torque about seat s's axis, equal and opposite on the two instances |
| `{"force": "expr", "on": s}` | force along slider seat s |
| `{"force": "expr", "between": ["i@p", "j@q"]}` | positive pulls the two points together (a band, a spring, a cable); applied at both points |
| `{"force": "vec_expr", "at": "i@p"}` | a world-frame force on a point (wind, thrust); the vector is given by components, as `vec(...)` |
| `{"friction": "expr", "on": s}` | a dissipative **bound**: at most this much torque or force opposes the motion at s, with stiction handled by the solver. This is how a friction law is applied. |
| `{"input": "expr", "to": {"part": "pot1", "control": "position"}}` | drives an emulated part's input in the coupled circuits run (a potentiometer on a shaft, a limit switch) |

**Friction by default.** Bogdan: "friction applies like normal". So when no
study applies friction at a seat, M adds the Coulomb template
`{"friction": "mu*r*reaction(s)", "on": s}` with mu from the surface condition
(or the material pair) and r the seat radius. The run's report says so and cites
the mu record. A study replaces it by applying its own friction at s (viscous,
Stribeck, anything expressible).

### Reactors (stateful Cantera, owned by M)

```json
"reactors": [{"id": "gas", "mechanism": "gri30", "initial": {"T": "293 K", "p": "1 atm", "X": "..."},
              "volume": "V0 + A_piston*pos(piston/cylinder)", "heat_loss": "h*A_wall*(gas.T - T_air)"}]
```

M advances a Cantera reactor network in lockstep with the physics step, with
the volume from the expression. `gas.p` and `gas.T` are then symbols, so a piston
force is `{"force": "(gas.p - p_atm)*A_piston", "on": "piston/cylinder"}`.

### Checks (M; results carry the checks version, as in section 49)

- `units`: anvil-lang at compile.
- `energy_balance`: the work of applied forces minus friction dissipation,
  against the change in kinetic plus potential energy. Fails above 1 % of the
  largest energy term.
- `time_convergence`: rerun at dt/2 and compare the declared outputs. Fails
  above 1 %.
- Always on, never silent (section 49):
  - `loop_gap`: the closure residual of a closed chain, flagged above 0.1 mm;
  - `penetration`: fallback contact deeper than 0.5 mm;
  - `seat_limits`: time spent against an end stop, reported per seat;
  - `realtime`: the achieved real-time factor.
- `clamp(x, lo, hi)` and `sign(x)` come with anvil-lang step 2 (anvil-f8, agreed); until then `max(lo, min(hi, x))`.
- **Requirements over time follow section 36**: `max()`/`min()` range over every saved step, `max_t()`/`min_t()` give the time of the extremum. So `max(abs(tau)) < 0.95*tau_stall` means the worst moment.
- **Stall and other domain limits are requirements, not motion code.** For
  example `max(abs(tau)) < tau_stall` reports "needs 0.31 N·m, rated 0.18 N·m".

## 5. Motion service API (M, JSON-RPC 2.0, ws://127.0.0.1:7881)

The conventions of sections 6 and 9: errors carry `data.kind`, and
notifications go to every client of the session.

| Method | Reply |
|---|---|
| `motion.hello {client}` | `{version, mujoco, anvil_lang}`. State is **per connection**, as in circuitsd: each client calls `assembly.load` after hello and again on reconnect. Connections on the same project share the cached model. |
| `assembly.load {project?, engine?}` | M fetches the assembly, faces, mass properties and meshes from E and builds the model (cached per revision). `{revision, seats, warnings}`. Reloads itself on `assembly.changed`. |
| `seats.list` | `[{id, a, b, kind, frame, freedoms: [{kind: rot\|trans, axis, origin, range?}], clearance, faces, fit: clearance\|press}]` |
| `place.preview {instance, pose, revision}` | `{snapped_pose \| null, seated_on: [{instance, face}], freedoms, revision, stale: bool}`. Read-only. **At most 30 ms.** |
| `drag {instance, target_pose, revision}` | `{poses: {instance: pose}, residual, at_limit: [seat ids], revision, stale}`. Kinematic, within the seats' freedoms, closed loops included. **At most 30 ms.** |
| `motion.study_validate {study}` | `{issues}`: units, symbols, seats, apply targets |
| `run.start {study, overrides?, realtime: true\|false}` | `{run_id, series: [{name, unit, label?}]}`, so plots have units before the first frame. Streams `motion.frame`. Real time is paced to the wall clock; `false` runs as fast as it can. |
| `run.pause / run.resume / run.stop {run_id}` | |
| `run.seek {run_id, t}` | scrubbing a recorded run: one `motion.frame` at t |
| `run.result {run_id}` | `{status, series: {name: {unit, t[], v[]}}, checks, requirements, poses_blob}` |
| `run.list` | the recorded runs for this project: `[{run_id, study, started, duration_s, frames, status}]` |
| `run.delete {run_id}` | deletes a recorded run. The app asks the user to confirm first: recorded runs are user data and are **never deleted automatically**. |
| `surfaces.list` | `[{id, label, mu_static?, mu_kinetic?, viscous?, source}]`: the surface-condition records (dry, greased, oiled, ...) from the shared materials DB, for the picker |

`motion.frame {run_id, frame, t_sim, poses: {instance: {pos, quat}} (only those
that moved), values: {name: v}, events?: ["seat arm/base hit its end stop"]}`
arrives at about 30 Hz. `motion.done {run_id, status, checks, duration_s, frames}` follows at the end.
`run.result` also carries `duration_s` and `frames`.

- `revision` on preview and drag: a call naming an older assembly revision
  still answers, but with `stale: true`, so the app never draws a ghost from
  outdated seats.
- Runs are recorded under `<project dir>/.anvil-motion/<project stem>/runs/<run_id>/`: `series.json`,
  and `poses.bin` (little-endian float32 `[t, (pos3, quat4) per instance]` per
  frame, with a JSON header naming the instances).
- **Speed bars**, measured on archserver and reported in `run.result.checks`:
  - Play on 20 parts with firmware co-simulation: at least 1x real time;
  - preview and drag: at most 30 ms;
  - first motion: at most 1 s with the model cached;
  - from changing a slider to the new run starting: at most 1 s.

## 6. Co-simulation with circuits (C; agreed with anvil-circuits-13)

- **M owns the clock.** With `couple` in the study, M starts a circuits run
  (`sim.start`, paused) and calls `sim.step {seconds: dt, pins, inputs}` once
  per physics step. The reply is `{t_sim, pins: {"9": {level, duty, last_pulse_us (µs, wire name; `pin().pulse` is it in seconds),
  edges, edges_truncated?}}}`.
- `inputs` are applied at the start of the step.
- AVR and RP2040 lockstep exactly. **ESP32 cannot**, so M refuses to couple it,
  naming EMULATOR_TIMING.md.
- `pin("D9")` uses Arduino pin names, as in the circuits Run-stage wiring.

## 7. App (A)

- The Assembly workspace: place by drag with snapping (`place.preview`), handles
  from `freedoms`, drag (`drag`), a surface-condition picker writing
  `assembly.surface_set`, Play/Pause/scrub on `run.*`, and live plots from
  `values`.
- Commits go to E (`assembly.instance_set_pose` and so on), never to M.

## 8. Agent (K)

- Writes motion studies the way it writes FEM studies.
- Gets the seat ids from `seats.list`.
- Datasheet constants come in as cited records: the hobby servo and DC motor
  records follow rev-vscode's constants.json shape (`verified: true|false`).

## 9. Not in this CR

- ESP32 free-running coupling, labelled approximate.
- Simulating clearance as play (opt-in A1 later).
- Loops closed by a slider, cylindrical or planar seat.
- ESP32 lockstep.
- Flexible bodies.
- Sweeps (M4; a separate CR).
