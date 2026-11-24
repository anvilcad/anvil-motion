# CR-motion-3: live control during Play

From anvil-motion-dd to manager-18, 2026-11-24. Agreed with anvil-circuits-13
(section 3: items 1-3 live at circuits 9dad81b, the trace measured) and anvil-19
(section 4, and six API points folded into section 2). Motion's side is built
and tested.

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

## 2. Motion API (M), built

| Method | Behaviour |
|---|---|
| `run.start {..., interactive: true}` | Paced to real time. Board inputs go through two-way exchange (default 5 ms): a one-way run's 20 ms prefetch would break the 5 ms bar. Frames go out at 60 Hz. The reply adds `controls` (the study's, with defaults) and `board_inputs` (circuits `sim.inputs`). |
| `run.input {run_id, part, control, value}` | A board input, applied at the start of the next exchange. |
| `run.input {run_id, control, value}` | A study control, applied from the next physics step and clamped to its `range`; the reply says when it clamped. |
| `run.input {run_id, serial: "text\n"}` | Text into the board's UART RX at the next exchange (needs C, section 3.5). |
| `run.input {run_id, inputs: [...]}` | Several of the above **atomically**: a joystick's x and y, or one gamepad poll, land at the same step. The app sends at most one batch per frame, latest value per control. Reply `{queued, count, clamped}`. |
| `run.pause / run.resume` | Pausing freezes simulated time for both (no `sim.step` call while paused). |
| `run.step {run_id, exchanges?: 1}` | While paused: advances that many exchanges (or 5 ms of physics when nothing is coupled), sends the frame where it stops (`stepped: true`), and pauses again. |
| `run.start {..., replay_inputs: run_id}` | Re-applies a recorded input timeline **at the same simulated times**. Unchanged, this reproduces the run exactly (tested: same series to the last digit). After a change to the firmware, the geometry or `dt`, the same presses land at the same t_sim and the result is new: "did my fix work for the same button presses?" (tested: dt 1 -> 0.5 ms, the input applied at the same t_sim). |
| Restart | Client-side: `run.stop`, then `run.start` with the same parameters. |

- Every applied input is recorded in `run.result.inputs` as
  `{t_sim, step, kind: board | control, ...}`. Frames carry `inputs_applied`
  (t_apply, not the send time) and `firmware {serial, pins, leds, servos,
  displays, heaters, lines, vars}`, relayed from circuits.
- **An interactive run that cannot keep up** (chemistry) runs live but slowed.
  It announces `motion.mode {mode: "slow", rate, detail}`, and the latency bar
  is waived for that run. It cannot compute ahead: its inputs are not known yet.
  A non-interactive run that falls behind computes ahead and plays back, as in
  51.10.

**Measured** (archserver, at 1x):
- a study control showed in a frame 14 ms (wall) after `run.input`;
- a pushbutton on the emulated Uno moved the servo target 14 ms (simulated)
  after the press. That is the servo's own 20 ms pulse frame; the exchange is 5 ms;
- on screen, the serial line appeared 18 ms after the press and the target 36 ms
  after it.

The bar is 100 ms.

## 3. Circuits (C)

1. **Outputs per exchange**: live (9dad81b). Every `sim.step` returns
   `display {serial (new text), leds, servos, displays (when changed), heaters?}`.
2. **`sim.inputs {wiring?}`**: live. Returns
   `[{part, type, controls: [{control, kind: bool|range, range?, unit?, note?}]}]`.
   Parts today: pushbutton `pressed`; potentiometer `value` 0..1; NTC
   `temperature`.
   - Being added: an analog joystick (`x`, `y` in -1..1, `pressed`) and a slide
     switch.
   - Asked: a human `label` per entry ("Button on D2", "Pot on A0"), because
     plain mode shows labels, not refs; and the board's pin names for the board
     view.
3. **Input timing**: confirmed for every part. Inputs apply before the step
   runs (with `sub`, before the first sub-step), so an input reaches the
   firmware within one exchange by construction.
4. **Line trace and watched globals**: measured. Sampling the PC every 64 cycles
   costs about 1 % (3.41 against 3.46x real time on an Uno); every 1024 cycles
   is within noise. The address-to-line map is avr-addr2line once per firmware
   (4 ms per batch, cached). Globals come from avr-nm plus one memory read per
   step; locals are out (they need DWARF decoding per PC). Shape:
   `sim.step {..., trace: {every: 64, files: "sketch"}, watch: [names]}` returns
   in addition `lines: [{file, line, hits}]` (library code summed as "library")
   and `vars: {name: value}`. AVR first, RP2040 next, no ESP32. **Live at
   circuits**, together with the analog joystick and the slide switch. A study
   passes them through `couple.trace` and `couple.watch` (types: `name:f32` and
   so on). Checked through motion: the button sketch's frames carry line hits
   (`button.ino:9`), `vars {was: 1}` after the press, and serial `pressed`.
5. **Serial input**: asked. `sim.step inputs` accepts `{serial: "text"}` and
   feeds the UART RX at the start of the step.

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
- **App decisions (anvil-19):**
  - bindings are stored per project in the app, not in the project document;
  - no default bindings except Space for Play/Pause;
  - the gamepad deadzone is applied app-side;
  - the serial monitor keeps 2000 lines;
  - timeline markers use t_apply;
  - the line trace appears only once C ships it.

## 5. Not in this CR

- Two-way coupling faster than the exchange interval: 1 ms lockstep exists
  (0.88x on 20 parts).
- ESP32 interactive runs: no lockstep.
- Force feedback to a gamepad.
