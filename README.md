# anvil-motion

The assembly simulator for anvil: it takes parts placed into one another, works
out how they can move from their shapes, and runs them with gravity, friction,
contact and whatever forces a motion study writes down. Firmware running in
anvil-circuits' emulator can drive the motion in lockstep. It is a JSON-RPC
WebSocket service on `ws://127.0.0.1:7881`, built on MuJoCo 4.

The interface is CONTRACT.md section 51 in the anvil repo. The design record is
`docs/CR-motion-1.md`. The measurement behind the seat design is `docs/AB.md`.

## How it works

1. **Seats from geometry.** There is no joint tool. Given each part's faces (from
   the engine: plane, cylinder or sphere, with an inner flag for bores and sockets)
   at the placed poses, `seats.py` finds:

   | Seat | Recognised from | Becomes |
   |---|---|---|
   | hinge | a shaft in a bore, with stops on both sides | a hinge |
   | cylindrical | a shaft in a bore without stops on both sides | slide + hinge |
   | ball | a ball in a socket | a ball |
   | slider | a prism between two opposed plane pairs | a slider with its travel |
   | fixed | a press fit | fixed |

   A drop near a fit snaps into it (`place.preview`).
2. **Model.** `model.py` turns the seats into a MuJoCo body tree, a spanning tree
   from the grounded part. A seat left over closes a loop and becomes an equality
   constraint (stiff: `solref = 2*dt`). A part with no seat is free.
3. **Forces are studies.** No servo, motor or spring is built in. A motion study
   in anvil's study language (anvil-lang) reads the mechanism and acts on it:
   - it reads `angle(arm/base)`, `reaction(arm/base)`, `length(a@[...], b@[...])`
     and `pin("D9").pulse`;
   - it acts through `apply` entries: a torque or force on a seat, a force between
     two points, a friction bound, or an input to an emulated part.

   Cantera reactors give gas pressure on a piston. Friction defaults to Coulomb
   `mu*r*reaction`, with mu from the face's surface condition.
4. **Run loop.** `run.py` runs one fused lambdified function per 1 ms step,
   `mj_applyFT` for the forces, and lockstep `sim.step` calls to circuitsd. The
   checks run on every run: energy balance, loop gap, penetration, end stops and
   real-time factor. Requirements follow section 36.

## Measured

All on archserver (Ryzen 5 5600). Bogdan's laptop is untested.

| What | Result | Bar |
|---|---|---|
| Pendulum period (MuJoCo, 5°, 1 ms) | +0.046 % against 2π√(L/g) | 1 % |
| Four-bar rocker against Freudenstein, 3 s free spin | 0.017° worst | 0.5° |
| Recognised pin-in-hole, period | +0.008 % | |
| Journal friction decay per cycle | -0.09 % against 4μr/d | |
| Drag, four-bar, per call | 1.2-21 ms | 30 ms |
| place.preview, live over WebSocket | 2.2 ms | 30 ms |
| run.start to first frame, live | 129 ms | 1 s |
| 20 parts, no firmware | 6.7x real time (with 10 servo studies) | 1x |
| 20 parts, firmware one-way (10 servos on one Uno) | 1.84x | 1x |
| 20 parts, firmware two-way at 1 ms lockstep | **0.88x (fails)** | 1x |
| 20 parts, firmware two-way at 5 ms exchange (default) | 1.32x | 1x |
| Energy balance, PD servo / Coulomb / free swing | 0.000 % / 0.24 % / 0.26 % | 1 % |

### The four demos (examples/)

| Demo | The force is a study of | Checked against |
|---|---|---|
| `servo_firmware.py`: SG90 arm driven by a real `Servo.write` sketch in the circuits emulator | a pulse→angle map, a PD and the DC-motor envelope τs(±1 − ω/ωf) | settles 0.0008° from target; energy 0.001 % |
| `motor_launch.py`: a Core Hex flings a ball off a paddle | a motor curve with its short-brake | landing point 1.1 mm from the analytic parabola after 0.7 m |
| `band_catapult.py`: an elastic-band catapult | a neo-Hookean band force between two points | band work 0.23592 J, equal to the closed-form integral |
| `gas_piston.py`: methane-air autoignites under a piston | a Cantera reactor whose volume follows the piston | inert N2 matches Cantera's isentrope to 4 digits; dt/2 within 0.63 % |

## Live control

During Play the user can drive study controls (a throttle, a target angle) and
the emulated board's parts (buttons, potentiometers, joysticks, switches,
serial). Each input reaches the firmware at the next 5 ms exchange, and the
result shows on screen in 14-36 ms (measured). The serial monitor, LEDs, a
line trace of the sketch and watched globals stream back. Every input is
recorded with its simulated time, so a run can be replayed exactly, or replayed
against changed firmware with the same presses. CONTRACT section 55.

## Install

```
ownbox install anvil-motion
```

Setup runs `uv sync` (anvil-lang is a private git dependency pinned in uv.lock)
and installs the user unit `anvil-motion.service`. Update re-syncs and restarts
it. Remove stops the unit and asks before deleting `$ANVIL_MOTION_HOME`.
Recorded runs of a project live next to the project and are never touched.
Sandbox installs set `ANVIL_MOTION_NO_UNIT=1`.

## Usage

```
anvil-motion serve [--spec examples/servo-arm.json]   # the service; the spec is the engine-free default assembly
anvil-motion seats examples/servo-arm.json            # what is seated in what
anvil-motion run examples/servo-arm.json --study hold # one run: checks and requirements; exit 1 on a failed requirement
```

`bench/ab.py` reruns the contact A/B measurement (it needs the dev dependencies:
`uv sync`).

## Limitations

- **Clearance is reported, not simulated.** A 0.1 mm pin in a hole turns like a
  perfect hinge: no backlash, wobble or rattle (docs/AB.md).
- **Contact between unseated parts uses convex hulls** of the meshes MuJoCo is
  given. A concave part (a bracket, a cup) collides as its hull. Cached CoACD
  decomposition, measured in AB.md, is not wired into the service yet.
- **Impacts penetrate during the step they happen in.** A part landing at
  6 m/s travels 6 mm per 1 ms step before its first contact exists; peak depth
  is 4.3 mm at 1 ms and 0.55 mm at 0.25 ms. The penetration check fails only on
  depth held for 20 ms, and reports the impact peak (pair and time) as info.
- **Two-way firmware coupling is sampled.** Inputs to the firmware (pots,
  switches) are held for `couple.exchange` (default 5 ms). 1 ms lockstep is
  exact but runs at 0.88x on 20 parts. `exchange_convergence` says in numbers
  when the hold matters: 2.3 % in a bang-bang loop.
- **Chemistry does not play live.** The gas piston needs 0.05 ms steps to
  converge (1 ms overstates the kick 3.6x, because the charge burns at frozen
  volume). A reacting step costs about 1 ms, because the piston's changing
  velocity restarts CVODES every step, so a burn computes at 0.03x. Gas at
  equilibrium (inert or burned out) takes the exact isentrope instead and costs
  microseconds. Play computes ahead (`motion.mode computing`, with progress)
  and plays back at true speed or in slow motion (`run.play`). First frame:
  886 ms, most of it loading the Cantera mechanism.
- **Loops closed by slider, cylindrical or planar seats are not supported.**
  Default friction is not applied at a seat that closes a loop; the run says so.
- **Study symbols are scalars.** `pos(instance)` as a vector, and a point force
  `{"force": vec, "at": ...}`, are not available yet; use `pos_x/pos_y/pos_z`.
- **The study compiler is interim.** It waits for anvil-lang's compiled System
  (step 2).
- **Surface conditions are placeholders** (`verified: false`) until cited
  `kind: surface` records exist in the materials DB (anvil-f8 is researching them).
- **The SG90 rating comes from a distributor's sheet** (Rapid Online, read and
  quoted: 1.8 kgf·cm, 0.1 s/60° at 4.8 V). Other listings say 1.2-1.6 kgf·cm, so
  a stall verdict near the limit is uncertain by about 30 %.
- **ESP32 boards cannot couple** (they cannot lockstep). AVR and RP2040 can.
