# A/B: pure contact against geometry-recognised constraints

ASSEMBLY.md ("Joints come from geometry") asks how a part placed into another
should move: by **A, pure contact** between the real shapes, or by **B, a
constraint recognised from the mating faces**, with friction at the real
surfaces and A as the fallback for anything unrecognised. This file holds the
measurement. Harness: `bench/ab.py`. Raw JSON from the runs is not committed;
rerun it to reproduce.

## Variants

| | What collides | Notes |
|---|---|---|
| A1 | MuJoCo 4.0.1 native mesh SDF (`needsdf`, octree) | exact shape, no preprocessing |
| A2 | CoACD convex decomposition (threshold 0.02), MuJoCo mesh hulls | decomposition cached by mesh hash |
| B | none between the mated pair; hinge, slider or ball constraint at the recognised frame | friction torque or force = mu * |constraint reaction| (times r for a journal), set as MuJoCo frictionloss each step |

All runs use 1 ms steps, implicitfast integration and the elliptic friction cone,
on steel parts. Mass properties come from the solid meshes (trimesh), as the
engine will compute them from the B-rep.

## Results (2026-11-24, archserver, MuJoCo 4.0.1)

Accuracy is measured against the analytic answer. RTF is the real-time factor
of one case alone. Jitter is the RMS off-axis motion of the moving part.
**Load:** another builder's test suite was running (load average 7 to 13), so
the absolute RTFs are low. An earlier run at lower load gave scene20 A1 0.84x,
A2 2.1x and B 64x.

| Case | Analytic | A1 SDF | A2 CoACD | B recognised |
|---|---|---|---|---|
| Pin in hole, 0.1 mm clearance: period | 0.6231 s | +0.77 %, 38 um jitter, 1.4x | -0.67 %, 4 um, 4.0x, 1.4 s decompose | **+0.008 %**, 0, 317x |
| Pin in hole, exact fit: period | 0.6231 s | +0.40 %, 25 um, 1.4x | **-50.5 %** (the hulls bind the pin), 3.0x | **+0.008 %**, 0, 311x |
| Pin in hole, mu 0.3: decay per cycle (4 mu r / d) | 5.631 deg | 8.40 deg (+49 %) | no clean decay (the pin rolls in the clearance) | **5.626 deg (-0.09 %)**, 96x |
| Ball in socket, 0.1 mm: period | 0.6355 s | -0.90 %, 48 um, 1.4x | **-30.7 %**, 135 hulls, 27 s decompose, 1.3x | **+0.005 %**, 0, 301x |
| Slider in channel, 20 deg, mu 0.2: a = g(sin - mu cos) | 1.512 m/s^2 | -2.2 %, 91 um, 1.6x | **jammed** (0.002 m/s^2) | **-5e-13 %**, 94x |
| Four-bar, pins in bores: rocker vs Freudenstein | 0 deg | **20.7 deg worst**, 0.33x | **56 deg worst**, 3.4x | **0.024 deg worst**, 166x |
| 20 parts (10 pin-in-hole pendulums): RTF | bar: at least 1x | **0.10x** (0.84x unloaded) | **0.35x** (2.1x unloaded) | **101x** (64x unloaded) |

## Verdict against the speed bars (224ccd3)

- **Play, 20 parts, at least 1x real time:** only B passes with margin. A1 fails
  even unloaded. A2 passes unloaded at 2.1x but fails under load, and that is
  before firmware co-simulation (about 0.34 ms of host time per 1 ms step, as
  measured by anvil-circuits) is added.
- **place.preview at most 30 ms:** B's model build is 1 to 10 ms per case. A has
  no notion of "seated" to preview; it can only simulate.
- **Play to first motion at most 1 s, model cached:** B builds in under 65 ms
  for 20 parts. A2's decomposition costs 1.4 to 27 s per concave part, so it has
  to run in the background when a part changes and be cached by geometry hash.
- **Slider change to new run at most 1 s:** B rebuilds in milliseconds.

**Promoted: B for every recognised pair** (pin or shaft in a bore, ball in a
socket, prism in a channel). It wins every case on accuracy (0.008 % against
0.4 to 50 %) and on speed (two orders of magnitude).

**A2 (cached CoACD) stays as the fallback** for contact between parts that are
not a recognised pair: a projectile hitting things, a part resting on another,
end stops. That is contact for which a hull error of tens of micrometres does not
matter. **A1 (SDF) is not used by default.** It is the only A variant that does
not distort the shape, so it remains an opt-in for a single concave contact
where the shape must be exact and speed does not matter.

## What B does not capture (limitations)

- **Clearance.** B treats a 0.1 mm pin in a hole as perfect. Backlash, wobble
  and rattle are lost. Plan: report the clearance as a fact on the seat (the
  tilt it allows and the axial play), and add an opt-in A1 for a fit the user
  wants simulated as play.
- **Exact-fit binding.** A press fit (zero or negative clearance) should not
  turn at all. B turns it freely unless the friction study adds the fit
  pressure. Recognition will flag interference fits.
- **The friction model is the textbook journal model** (torque = mu * r * N).
  A1 and A2 show that a loose pin can roll on the bore wall instead, which is
  real physics B cannot produce. The analytic column is the textbook model, not
  ground truth.
- **Loops of slider, cylindrical or planar joints are not supported yet**
  (hinge, ball and fixed loops are).
