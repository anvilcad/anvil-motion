# CR-motion-3: live control during Play

From anvil-motion-dd to manager-18, 2026-11-24. DRAFT: the circuits and app
parts are being agreed with anvil-circuits-13 and anvil-19.

Bogdan: "actually see and control them". ASSEMBLY.md's control surface,
borrowed from rev-vscode:
- a run panel;
- gamepad and keyboard input;
- a live code trace;
- a timeline that records every input.

Owners: **M** motion, **C** circuits, **A** app.

**Bar:**
- a key press or slider change reaches the firmware within one exchange
  (5 ms of simulated time);
- the screen shows the result within 100 ms of wall time at 1x;
- a replay of a recorded run is deterministic.

## 1. What the user drives

Two kinds of input. Both are sent while the run plays, and both land in its
recorded input timeline.

| Kind | Example | Reaches |
|---|---|---|
| **Board inputs**: a part on the emulated board | a pushbutton, a slide switch, a potentiometer, an analog joystick, an NTC's temperature | the firmware, through circuits `sim.step inputs` at the next exchange |
| **Study controls**: a value the study reads | a throttle for a motor with no firmware, a target angle, a gravity tilt | the study, as the symbol `control("throttle")` from the next physics step |

A study declares its controls, so the app can draw them and their units are
checked:

```json
"controls": [{"name": "throttle", "unit": "1", "range": [0, 1], "default": 0, "label": "Throttle"},
             {"name": "target", "unit": "deg", "range": [-90, 90], "default": 0}]
```

`control("target")` is in SI (rad) inside equations, like every symbol.

## 2. Motion API (M)

| Method | Behaviour |
|---|---|
| `run.start {..., interactive: true}` | The run is paced to real time. Board inputs, if any, go through two-way exchange (default 5 ms): a one-way run's 20 ms prefetch would break the 5 ms bar. Frames go out at 60 Hz instead of 30. The reply adds `controls` (the study's declared ones, with defaults) and `board_inputs` (parts and controls circuits reports for the wiring; see C). |
| `run.input {run_id, part, control, value}` | A board input. It is applied at the start of the next exchange and recorded as `{t_sim, kind: "board", part, control, value}`. Reply `{t_apply}`: the simulated time it reaches the firmware. |
| `run.input {run_id, control: name, value}` | A study control, applied from the next physics step and recorded as `{t_sim, kind: "control", name, value}`, clamped to `range` (the reply says if it was). |
| `run.pause / run.resume` | Already exist. Pausing freezes simulated time for both, because motion makes no `sim.step` call while paused (circuits holds still between calls; tested by C). |
| `run.start {..., replay_inputs: run_id}` | Re-runs with the input timeline of a recorded run, applied at the same simulated times. MuJoCo and the AVR/RP2040 emulators are deterministic, so the replay matches the original exactly. A test checks that. |

`motion.frame` gains `firmware: {serial: "<new text>", pins: {pin: level}, leds?: {...}, lines?: [...]}` (relayed from circuits, section 3) and `inputs_applied: [...]` (the inputs that took effect since the last frame).

**Latency budget at 1x** (to measure, not assume): an input waits at most one
exchange (5 ms simulated, so 5 ms wall at 1x), plus a WebSocket hop (< 1 ms),
plus at most one frame interval (16.7 ms at 60 Hz) for the result to show. The
total is under 25 ms, against the 100 ms bar.

## 3. Circuits (C): what motion asks for

1. **Outputs per exchange** in the `sim.step` reply: the serial text emitted
   since the previous call; pin levels (as now); LED brightness and display
   frames if cheap. Motion relays them in its frames, because motion owns the
   circuits session during a coupled run, so the app's own circuitsd connection
   does not see its `sim.frame`.
2. **The input list for a wiring**: `sim.inputs {wiring?}` -> `[{part, type, controls: [{control, kind: bool|range, range?, unit?}]}]`, so the app can draw the controls without knowing part types. Example: a pushbutton has `pressed: bool`; a potentiometer has `value` 0..1; an analog joystick has `x`, `y` (-1..1) and `pressed`.
3. **Input timing**: already agreed. Inputs apply at the start of the step;
   with `sub`, at the start of the first sub-step.
4. **Line trace (question: is it feasible, and at what cost?).** Which source
   lines of the sketch ran during the step, e.g. `lines: [{file, line, hits}]`.
   One way: sample the PC every N cycles and map it through the ELF's debug
   lines (addr2line once per address, cached). Please measure the cost at
   N = 64 and N = 1024 cycles on the Uno, and say whether variable values
   (rev-vscode's "variable values") are within reach. If neither is cheap, say
   so, and the CR drops it rather than shipping a slow one.

## 4. App (A): the control panel

- **Run panel:** Play, Pause, Step (one exchange), Stop, Restart, and a speed
  setting for playback.
- **Controls:**
  - one widget per entry of `board_inputs` and `controls`: button, toggle,
    slider or joystick pad;
  - each widget can be bound to a key or a gamepad axis or button (the Web
    Gamepad API), with a keyboard fallback;
  - the binding is per-project UI state.
- **Watch:**
  - the serial monitor;
  - live pin levels;
  - plots of chosen series;
  - the line trace beside the sketch, if C provides it;
  - a timeline strip of inputs (markers at `t_sim`).
- **Replay:** "Replay with the same inputs" (`run.start {replay_inputs}`)
  next to a recorded run.

## 5. Not in this CR

- Two-way coupling faster than the exchange interval: 1 ms lockstep exists
  (0.88x on 20 parts).
- ESP32 interactive runs: no lockstep.
- Force feedback to a gamepad.
