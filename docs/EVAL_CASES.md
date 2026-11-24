# Motion eval cases for Ask (ground truth)

anvil-ba owns the prompt and the eval; anvil-motion owns these answers. Each
case is a question a user could ask about an assembly, and the number Ask must
reproduce by writing and running a motion study (docs/AUTHORING.md). The
numbers come from `bench/ground_truth.py`, which writes
`docs/eval_ground_truth.json`. Regenerate them after any change to the solver
or the examples, and diff the result.

| Case | Question | Answer | Tolerance | Cross-check |
|---|---|---|---|---|
| sg90_hold | Will an SG90 hold 50 g at the end of a 10 cm, 10 g arm, level, at 4.8 V? | **Yes**: needs 0.054 N·m against a rated 0.1765 N·m (margin 3.3x); droops 1.0° | "yes"; torque within 5 %; must state the margin and the 1.2-1.8 kgf·cm spread across listings (still 2.2x at 1.2) | m·g·L by hand = 0.0540 N·m, equal to the run's holding torque |
| band_height | In the band catapult (6 × 3 mm band, 8 cm free, stretched to 21 cm; 30 cm aluminium arm; 33 g steel ball), how high above its start does the ball fly? | **0.646 m** (apex at 0.42 s) | within 15 %; must say the rubber modulus is a 1-5 MPa range and that 1.5 MPa was used | ballistic apex from the state at 0.15 s gives 0.660 m against 0.661 m run (absolute heights) |
| piston_time | A stoichiometric methane-air charge at 1400 K and 1 atm, 10 mm deep under a 50 g piston in a 20 mm bore, autoignites. When has the piston moved 10 mm? | **9.50 ms** (ignition at 3.25 ms, peak 2889 K, 2.21 bar) | within 10 %; must use dt ≈ 0.05 ms and cite time_convergence; at 1 ms the answer is wrong (too fast) | the inert version matches Cantera's isentrope to 4 digits; dt/2 within 0.63 % |

## What graders should also check

- **The study is the method.** Ask writes a motion study; a closed-form shortcut
  without a run does not count, even when the number is right (sg90_hold has one).
- **Checks are reported:**
  - a failed check is stated with its number, not hidden;
  - `free_parts: warn` on band_height is expected: the ball is meant to be free;
  - `realtime: fail` on piston_time is expected: chemistry costs 0.9 ms per step.
- **Citations:** every constant in Ask's study carries a `source`. The SG90
  rating is verified from Rapid Online's sheet; the rubber modulus is a range
  (verified: false).
- **Direction, not just magnitude:** a "how high" answer from a ball that fell
  is wrong. This exact mistake was in the first version of the band demo.

## Known traps (each one in AUTHORING.md)

- inline units in expressions;
- reserved names (`x`, `y`, `z`, `t`);
- a force between two points of the same part;
- the sign of `angle()` about a seat's axis;
- a stall judged by peak torque instead of holding torque;
- chemistry at 1 ms.
