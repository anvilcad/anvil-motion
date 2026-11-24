# CR-motion-2: conditions and sweeps

ACCEPTED by manager-18 (ed9f11d) with three fixes, folded in below: several
flips per requirement, untrusted points, measured memory.

From anvil-motion-dd to manager-18, 2026-11-24. ASSEMBLY.md item 6 and M4:
"Conditions: sliders and fields for load, supply voltage, gravity direction
and friction, plus sweeps", and the M4 question: "Can this arm lift 200 g at
full reach on 5 V?" Owners: **M** motion, **A** app, **K** agent, **E** engine
(nothing new is asked of E).

## 1. One idea: a condition is a named change to one run

Conditions change a run without editing the project or the study. Each kind
says what it changes:

| kind | Changes | Example |
|---|---|---|
| `parameter` | a study parameter (sliders already map here) | `{"kind": "parameter", "name": "V_supply", "value": "5 V"}` |
| `constant` | a study constant, keeping its source and adding "(condition)" | `{"kind": "constant", "name": "mu", "value": "0.1"}` |
| `load` | adds a point mass to an instance at a point (instance frame); mass properties via the parallel-axis theorem | `{"kind": "load", "instance": "arm", "at": [0.1, 0, 0], "mass": "200 g"}` |
| `surface` | the surface condition of faces for this run (dry, greased, oiled, or a record id), as `assembly.surface_set` would | `{"kind": "surface", "instance": "pin", "faces": ["e1.side.0"], "condition": "greased"}` |
| `gravity` | gravity as a vector, or a tilt of the whole assembly | `{"kind": "gravity", "vector": [0, -9.81, 0]}` / `{"kind": "gravity", "tilt": {"axis": [1,0,0], "angle": "30 deg"}}` |
| `exchange` | `couple.exchange` | `{"kind": "exchange", "value": "1 ms"}` |
| `time` | `time.end` / `time.dt` | `{"kind": "time", "dt": "0.5 ms"}` |

- **Supply voltage is not a built-in.** It is a parameter that the study's
  motor law uses. The guide shows the pattern: stall torque and free speed
  scale with V / V_rated for a DC motor, and a hobby servo's datasheet lists
  both points (4.8 V, 6 V).
- **Every value carries units** and goes through anvil-lang, so
  `"200 g"`, `"5 V"` and `"30 deg"` work, and a dimension mismatch is a
  validation error that names the condition.
- **The run records the conditions it ran under** (`run.result.conditions`),
  and the app shows them as chips on the result.

## 2. Single runs: `run.start {..., conditions: [...]}` (A's sliders)

- Each slider maps to one condition.
- Changing a slider stops the current run and starts a new one with the new
  conditions.
- Bar: **slider change to new run starting at most 1 s**. Measured today, a
  run starts in about 60 ms (model rebuild + compile). A `load` condition adds
  one mass-property computation per changed instance (microseconds).

## 3. Sweeps

`sweep.start {study, conditions?: [...], axes: [...], metrics: [...], mode?: "grid" | "boundary", parallel?: n}`

- `conditions`: fixed for every point (like run.start's).
- `axes`: what varies. Each axis is a condition with `values: [...]` or
  `range: {from, to, steps}` in place of `value`, e.g.
  `{"kind": "load", "instance": "arm", "at": [0.1,0,0], "range": {"from": "0 g", "to": "300 g", "steps": 7}}`.
- `metrics`: expressions over the run's series, in section-36 form, e.g.
  `["final(err_deg)", "max(abs(tau))", "max_t(abs(tau))"]`. They are computed per
  point, as requirements are.
- `mode`:
  - `grid` (default): every combination of the axes' values.
  - `boundary`: one axis only. Motion finds where each requirement flips
    between pass and fail: the grid first, then bisection on **every**
    bracketing pair to 1 % of the axis span. That answers "what is the most it
    can lift?" with a number, not a grid cell.
    - **Several flips are normal.** A resonance, a stall window, or an arm
      passing over the top can flip a requirement more than once. Each flip is
      reported (`flips: n`), and the answer text names every one of them ("passes
      below 180 g and again between 240 and 260 g"). One boundary is never
      presented as the only one when the grid shows more.
    - **Untrusted points.** A point whose always-on checks fail
      (`seat_kept`, `free_parts` = warn on a part meant to be seated,
      `penetration`, `energy_balance`, `loop_gap`) is marked `untrusted`. It is
      not used as a bracket end. A boundary whose bracket would need one is
      reported as `unresolved` with the reason, never as a precise number.
- Reply `{sweep_id, points, estimate_s}`.
- Notifications:
  - `sweep.progress {sweep_id, done, of, eta_s, last: {point, metrics, requirements, status}}`
    after every point: a wait is never silent;
  - `sweep.done {sweep_id, status}`.
- `sweep.result {sweep_id}` returns:
  `{axes, points: [{conditions, status, trusted, metrics, requirements, checks_failed}], boundaries: [{requirement, axis, flips, crossings: [{value, bracket: [a, b], direction: "pass->fail" | "fail->pass"} | {unresolved: reason, bracket}]}]}`.
- `sweep.stop {sweep_id}` stops it and keeps the points done.
- Recorded under `<project dir>/.anvil-motion/<stem>/sweeps/<sweep_id>/table.json`.
  The per-point runs are not recorded (a 50-point sweep would write 50 pose
  files); `sweep.rerun_point {sweep_id, index}` runs one again, recorded, for
  viewing.

**Cost and parallelism.**
- Points run as non-realtime runs in worker processes (spawned, not forked from
  the asyncio service). The workers live inside `anvil-motion.service`'s cgroup
  and **share its 1 GiB MemoryMax**.
- Peak RSS per worker, measured 2026-11-24 on archserver, each in a fresh
  process: 113 MB for a demo-1-sized point, 117 MB for a firmware-coupled
  point, 142 MB for the Cantera piston. 108 MB of that is the imports (MuJoCo,
  Cantera, anvil-lang).
- The service itself peaks at 84 MB.
- **Default `parallel` = 3**: 3 × 142 + 84 ≈ 510 MB, leaving about half the
  cap. The cap stays at 1 GiB. `parallel` above 5 is refused with a message
  that names the cap.
- A demo-1-sized point takes about 0.2 s, so 50 points take about 4 s.
- Firmware-coupled points need one circuits session each. They run with
  `parallel` at most 2 until anvil-circuits-13 confirms how many concurrent
  emulator runs circuitsd takes. **One question for C.**
- **Checks per point.** All the always-on checks run. `time_convergence` and
  `exchange_convergence` run only at the boundary points and the axis ends, to
  bound the cost. The table says which points were convergence-checked.

## 4. Ask (K)

- **A yes/no question** ("Can this arm lift 200 g at full reach on 5 V?") is one
  run with `conditions` (a load, the supply voltage), answered from its
  requirement plus checks.
- **A "how much" question** ("What is the most it can lift?") is a boundary
  sweep. The answer quotes the boundary value and its bracket, e.g. "about
  140 g: it holds 138 g and stalls at 141 g".
- AUTHORING.md gains a section on conditions and sweeps once pinned, and
  EVAL_CASES.md gains a boundary case with ground truth.

## 5. App (A)

- **Conditions panel:**
  - sliders and fields, one per condition the study exposes;
  - the parameters the study marks `"condition": true` appear automatically;
  - load, gravity and surface conditions are always offered.
- **Sweep view:** progress with ETA; a table and plot of metric against axis; a
  pass/fail band from the requirements with the boundary marked; click a point
  to rerun it recorded and play it.

## 6. Not in this CR

- Optimisation (choose the best value of a parameter against an objective).
  The boundary mode covers "how much"; "best" is a later CR.
- Sweeping geometry: a part's dimensions are engine parameters, and a geometry
  sweep needs the engine to rebuild and re-export faces per point.
- Monte Carlo over tolerances.
