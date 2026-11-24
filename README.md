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

| What | Result | Bar |
|---|---|---|
| Pendulum period (MuJoCo, 5°, 1 ms) | +0.046 % against 2π√(L/g) | 1 % |
| Four-bar rocker against Freudenstein, 3 s free spin | 0.017° worst | 0.5° |
| Recognised pin-in-hole, period | +0.008 % | |
| Journal friction decay per cycle | -0.09 % against 4μr/d | |
| 20 parts, no firmware | 64-101x real time | 1x |
| Drag, four-bar, per call | 1.2-21 ms | 30 ms |
| place.preview, two parts | well under 30 ms (the test asserts it) | 30 ms |
| Energy balance, PD servo / Coulomb / free swing | 0.000 % / 0.24 % / 0.26 % | 1 % |
| Python cost of the run loop | 22-58 µs per 1 ms step | |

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
- **Loops closed by slider, cylindrical or planar seats are not supported.**
  Default friction is not applied at a seat that closes a loop; the run says so.
- **Study symbols are scalars.** `pos(instance)` as a vector is not available;
  use `pos_x/pos_y/pos_z`.
- **The study compiler is interim.** It waits for anvil-lang's System (step 2).
  `clamp()` and `sign()` arrive with it; until then write `max(lo, min(hi, x))`.
- **Surface conditions are placeholders** (`verified: false`) until cited
  `kind: surface` records exist in the materials DB.
- **ESP32 boards cannot couple** (they cannot lockstep). AVR and RP2040 can.
- **Firmware coupling costs about 0.86 ms of round trip per 1 ms step**
  (anvil-circuits' measurement), so coupled runs are at most about 1.1x real time.
- **The engine path** (`assembly.load {engine}`) needs the engine's 51.2 methods
  (assembly.get, part.mass_properties, geometry.faces). Until they ship it fails
  with a named not_supported error; the spec path works today.
