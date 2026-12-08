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

## The wearer (CR-motion-4, milestone 1)

A parametric human body that the suit is fitted on and tested with. It has 20 segments and 41 joint
coordinates, including the knee's coupled tibia slides, and it is built from a profile.
- **Profiles:** ANSUR II male p5/p50/p95 presets, or any measured columns over a preset.
- **Masses:** de Leva 1996.
- **Knee and foot:** OpenSim gait2392's coupled knee (Yamaguchi & Zajac) and its ankle, subtalar and MTP
  axes (CC-BY 3.0).
- **Surfaces:** ellipse lofts fitted to ANSUR circumferences, and a shoe.
- **Mount sites:** named after suit-studio's anchors.

RPCs:
- `wearer.profiles` lists the presets.
- `wearer.get {profile?}` returns segments with meshes, joints with ranges and sources, sites, and
  assumptions.
- `wearer.set {profile | null, root?}` puts the body into the session's assembly.
- `drag` on `wearer.<segment>` returns `joint_angles`.
- `run.heatmap {run_id, t?, part?, quantity: gap | pressure}` gives per-vertex values for one moment of a suited
  run, a finished one (the recorded frame at t) or a paused one (its state now). The values follow `wearer.get`'s
  vertex order. Gap is in m (negative inside), pressure in Pa from the contact's tissue law, static.
  `wearer.get` segment meshes have a ring every 10 mm for this (`loft.densify`, same surface).
  A call costs about 12 ms for every part, and the first call on a run about 45 ms. Skin and suit show the same
  depth for the same contact: each suit point in the skin is projected onto its foot point on the skin.
  Definitions are in `heatmap.py`.

The spec is `docs/CR-motion-4.md`. The tests are `tests/test_wearer.py`. The shipped data is regenerated
by `scripts/wearer_data.py`.

| Check (p50 unless noted) | Result | Bar |
|---|---|---|
| Total and segment masses against de Leva | exact | exact |
| Hip (trochanter), knee and ankle heights against ANSUR | 899 / 491 / 73 mm, exact | 1 mm |
| Thigh, lower thigh, calf and ankle circumferences | within 2 % | 2 % |
| Knee tibia translation against gait2392, 0-120° | within 1 mm (26 mm of travel) | 1 mm |
| Loft volume x 1.06 g/cm³ against mass (feet excluded) | p50 -6.9 %, p95 -0.4 %, **p5 -12.9 % (flagged)** | 10 % |
| Drag on the body with 20 parts loaded | under 30 ms | 30 ms |

### Motion (milestone 2)

The body plays recorded human motion inside a run. It is kinematic: every joint follows the clip exactly,
and the drive torques that takes are recorded as `wearer.moment:<joint>`. The root's drive forces are
recorded as `wearer.support_force`. While the feet have no contact, the support force is the whole ground
reaction.

| Clip | Source | Licence | Force plates |
|---|---|---|---|
| walk 0.8 / 1.0 / 1.2 m/s, 5 subjects | Reznick et al. 2021 | CC0 | yes (treadmill) |
| stairs 25° up and down; sit-to-stand | Reznick et al. 2021 | CC0 | sit-stand only |
| squat (heels-up, 150°), half kneel (125°) | CMU mocap 13_29, 23_03 | free for all uses, no resale | no |

- Study block: `"wearer": {"motion": {"clip", "speed", "loop", "travel", "blend_with", "blend"}}`. Speed and
  blend can be live study controls.
- Blending is phase-aligned on heel strikes.
- Conversion: `scripts/fetch_reznick.py` (HTTP range reads: 367 MB fetched in all, not the 2.2 GB file),
  `scripts/reznick_clip.py` and `scripts/cmu_clip.py`. Raw data lives in /mnt/anvil/motion-data, outside git.

| Proof (tests/test_wearer_motion.py, 5 subjects) | Result | Bar |
|---|---|---|
| Vertical GRF from the body's own masses against the same trial's plates | RMS 0.019-0.044 BW; peaks within 2.9 % | 0.10 BW, 10 % |
| Fore-aft GRF, body against a pelvis point mass | 0.42-0.59 of its error | < 0.7 |
| Retargeted knee / ankle centres against the markers | 8-15 / 13-45 mm RMS | 20 / 50 mm |
| CMU squat depth against Hemmerich 2006 (heels-up, 157 ± 6°) | 150° | within 2 SD |
| Playback speed, body + 20 parts (load 15) | 1.47x real time | 1x |
| run.start to first frame, live | 0.90-0.93 s before the fix below | 1 s |

Of that first-frame time, 0.8 s was the run process importing scipy cold for the clip's spline. The warm
spare process now imports it while it waits. What remains: assembly.load 40-58 ms (in the parent and again
in the run process), driver start 17-31 ms, and the first exchange.

The vertical force alone cannot tell a good mass distribution from a bad one: a pelvis point mass passes
it too. That is why the fore-aft row exists.

### Body as a support: contact foundation and chest impact

`anvil-motion wearer foundation` prints the skin as an elastic foundation per body patch: kw and kt (Pa/m),
the tissue depth to bone, a pressure-depth table, and what is under the tissue. `wearer export` writes the same
into joints.json. Leg patches sit on rigid bone; the chest's sit on the compliant chest wall, with a slow-load set
(Tsitlik 1983, CPR, F = 54.9 D + 10.8 D^2 N/cm) and an impact set.

`anvil-motion wearer impact --impactor-mass KG --speed M/S [--plate-mass KG --contact-k N/m]` runs Lobdell's
lumped thorax (1973, values from Thunnissen et al. IRCOBI 1994) and prints the plate FEA's two load cases (the
peak force, and the force at the deepest deflection), and VC. It reproduces the published model curves within
6 % (plateau 2.65 / 3.92 kN, max deflection 49.5 / 71 mm at 19.5 kg 4.92 m/s / 23.1 kg 7.15 m/s).

| Row | Depth to bone | Status |
|---|---|---|
| thigh_band, calf, shin_front | 38 / 54 / 9.8 mm | leg: Zheng & Mak 1999, thigh [est] |
| chest_sternum | 17.9 mm (CT, men) | provisional: measured on the manubrium; a student symposium abstract |
| chest_pectoral | 24 mm (CT, men, Hsu 2020) | upper bound: skin to pleura through the 4th-5th intercostal space |
| back_scapular | none | no source found; no law values |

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

- **The torso foundation borrows the leg's tissue modulus** (no in-vivo chest indentation source found), and
  Lobdell's thorax is a hub on the sternum tuned to two impactor conditions: a plate spread over the ribs is
  stiffer than it, and other masses and speeds are extrapolations (the command says so).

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
- **The wearer is kinematic** (CR-motion-4). It follows clips or the hand exactly and never balances;
  its effort will be reported as joint moments, not muscle activity.
- **The wearer's p5 and p95 presets are per-column percentiles**, so their shape and mass need not
  belong to one person. p5's surfaces hold 13 % less than its mass, and its body says so in its
  assumptions.
- **Wearer estimates** are listed in every body's `assumptions`. They cover hip centres at trochanter
  height, vertical legs, spine joints on the midline, upper-body ranges, and the shoe and foot offsets.
  The knee's coupling beyond 120° (where gait2392's data ends) holds the 120° translation, within 3 mm.
- **Wearer clips have no upper-body motion.** Reznick's marker set is lower-body only, so the trunk is
  held upright and the arms hang. The fore-aft force residual (about 70 % of its signal) and the
  sit-to-stand (dominated by trunk lean) show it.
- **The body has no foot contact yet.** The support force stands in for the ground reaction. Foot contact
  arrives with the suit's sole (M3).
- **Camargo et al. 2021 (CC BY) is not used.** Mendeley now serves a Cloudflare challenge to scripts, and
  it is not worked around.
- **de Leva's table follows the recorded sex.** Reznick's AB02, AB03 and AB05 are female (ParticipantDetails)
  and use the female table. The proof cannot tell the tables apart: switching moved every number by at
  most 0.001 BW.
- **Suit backlash is not simulated** (clearance is reported, not modelled; the trial2 criterion is
  ≤ 1 mm at mid-shin).
- **trial2's clearance numbers** (-4.5 / 4.7 mm) are reproduced only on trial2's own leg geometry.
  The wearer's shape differs, so on the wearer they are new results, not reproductions.
- **ESP32 boards cannot couple** (they cannot lockstep). AVR and RP2040 can.
