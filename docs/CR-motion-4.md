# CR-motion-4: the wearer (a human body the suit is fitted on and tested with)

Status: **accepted by manager-18 (3b43323); revision 1 folds in trial2's answers (trial2-db via manager-18,
2026-12-08), binding for M3. Revision 2: no foam on the first prototype (Bogdan, Discord 1579652011564204033,
relayed by trial2-db and manager-22).** Author: anvil-motion-e2, 2026-12-08.
Reviewers: manager-18 (accepts), manager-22 / trial2-db (trial2's veto), anvil-19 (the app part, section 5).

Bogdan's goal (Discord 1579646256173817978): "the real testing for the suit can be integrated into anvil.
And the person and the model actually a good model ... with everything playable".

What this adds to anvil-motion: a parametric human body (the **wearer**) that the suit is attached to,
driven by recorded human motion or by the user's hand, with the suit's clearance, misalignment, strap
forces and joint loads measured on every frame, and peak loads exported to the engine as FEA load cases.

Source tags as in trial2: **[cite]** with a URL, **[file]** read from a file, **[hand]** my arithmetic,
**[est]** an estimate. "Verified" means I or a researcher opened the source; the rest says so.

---

## 0. Scope and shape

- **Full body, legs first.** Head, neck, trunk, arms and hands are real segments with joints and mount
  frames (manager-22: a phone on the chest and W610 glasses on the head will mount later). The legs get
  the full detail in milestone 1; the arms get simple joints and correct masses.
- **Parametric.** A wearer is built from a **profile**: stature, mass, segment lengths, circumferences.
  ANSUR II male p5/p50/p95 ship as presets; Bogdan's own measurements replace them when they exist.
- **No monolith.** The body builder (anthropometry, profiles, joint definitions, clips, retargeting,
  dataset licences) answers a different question from the assembly simulator. It is written as a
  subpackage `anvil_motion.wearer` that imports nothing else from anvil-motion, and it moves to its own
  repo the day a second consumer appears (suit-studio's box-and-capsule body is the likely one). Fitting,
  measurement and the RPC stay in anvil-motion.

## 1. The body model

### 1.1 Three options compared

| | A. MuJoCo humanoid / dm_control CMU humanoid | B. Port OpenSim gait2392 (or MyoLeg) | **C. Built from tables, with gait2392's knee and foot axes (chosen)** |
|---|---|---|---|
| Licence | Apache-2.0 [cite: github.com/google-deepmind/mujoco, dm_control] | gait2392: **CC-BY 3.0, commercial use allowed with credit** [file: gait2392_thelen2003muscle.osim credits, opensim-models, read 2026-12-08]. MyoLeg: repo Apache-2.0, credits a CC-BY lineage [cite: github.com/MyoHub/myo_sim] | our code; gait2392 parts under CC-BY 3.0 with credit; de Leva's and Winter's numbers are facts from papers |
| Knee | pure hinge (CMU tibia: one hinge, 1-170°) | Yamaguchi & Zajac 1989 planar knee: tibia translates as a spline of knee angle | the same as B, ported as MuJoCo joint equalities (polynomial coupling) |
| Ankle, subtalar | CMU foot: two orthogonal hinges, not anatomical | inclined talocrural and subtalar axes, MTP | as B |
| Masses | no stated source [cite: dm_control file; none found] | one 75.2 kg subject, scaled [file: segment masses 11.78 / 9.30 / 3.71 / 1.57 / 34.24 kg] | de Leva 1996 fractions scaled to any profile's mass and lengths |
| Limb volume | capsules sized by eye | none (bones only); MyoLeg has Yeadon-style contact geoms | ellipse lofts fitted to ANSUR circumferences (trial2's method, within 2 % of circumference [file: trial2 mech §2]) |
| Upper body | yes | gait2392: one torso lump (34.2 kg), no arms | segments from de Leva, simple joints |
| Effort to a good legs model | low, but every anatomical property would be rebuilt anyway | conversion (MyoConverter does not list gait2392 [cite: github.com/MyoHub/myoconverter]), then still needs arms, volume and scaling | moderate; every number has a source |

**Why C.** A gives a hinge knee and unsourced masses, the two things a suit test needs most. B has the right
knee and feet but no arms, no limb volume and one fixed subject; scaling it to a profile means rebuilding
the mass table anyway. C takes B's anatomy where it is good (knee coupling, foot axes) and the tables where
B is thin. **Excluded on licence:** SMPL, SKEL, MyoSkeleton and AMASS-derived bodies (non-commercial,
no redistribution) [cite: smpl.is.tue.mpg.de/modellicense.html, skel.is.tue.mpg.de/license.html].

### 1.2 Segments and joints

Right side shown; left mirrored. Frames follow the existing anvil convention (z up, SI units).

| Segment | Parent joint | DOF | Range (deg) | Range source |
|---|---|---|---|---|
| pelvis | free (root) | 6 | - | - |
| lumbar (lower trunk) | L5/S1 ball | 3 | flex -30/+60 [est] | [est], to be sourced at M7 |
| thorax (upper trunk) | ball | 3 | [est] | [est] |
| head + neck | ball | 3 | [est] | [est] |
| upper arm | shoulder ball | 3 | [est] | [est] |
| forearm | elbow hinge + pronation hinge | 2 | 0-145 [est] | [est] |
| hand | wrist, 2 hinges | 2 | [est] | [est] |
| thigh | hip ball | 3 | flex 130.4, ext 17.4; abd 40, add 20 | flex/ext: Soucie 2011, males 20-44 [cite: archive.cdc.gov/.../jointrom]; abd/add: AAOS via a secondary copy (unverified) |
| shank | knee: hinge + 2 coupled slides | 1 | 0-137.7 active, up to 161 passive | Soucie 2011; kneeling 161.3 ± 3.2 [cite: PMC8961915] |
| talus | talocrural hinge, inclined axis | 1 | dorsi 12.7, plantar 54.6 | Soucie 2011 |
| calcaneus (foot) | subtalar hinge, inclined axis | 1 | ±20 (gait2392's ±0.349 rad) | [file: Rajagopal 2016 range]; a clinical norm is not yet sourced |
| toes | MTP hinge | 1 | ext 70, flex 45 | AAOS via a secondary copy (unverified) |

- **Knee.** gait2392's knee moves the tibia relative to the femur as a function of flexion: about 26 mm
  along the femur and about 7 mm fore-aft over 0-120° [file: the spline knots, gait2392]. Ported as two
  slide joints tied to the hinge by MuJoCo joint equalities (quartic `polycoef`, fitted to the knots),
  scaled by the profile's thigh length. This moving tibia is exactly what a suit knee pinned on one axis
  has to fight, so it is the core of the misalignment test (3.3).
- **Ankle and subtalar axes** are gait2392's vectors [file]: talocrural (-0.105, -0.174, 0.979),
  subtalar (0.787, 0.605, -0.121) in the OpenSim frame (converted to ours at build time). They match Inman's
  42° / 23° subtalar description only roughly, so the file's vectors are used, not Inman's means.
- **Active versus passive limits.** A joint has a soft active limit (Soucie) and a hard passive one (the
  kneeling value), so a kneel test can reach 161° and still report "beyond active range".
- **Upper-body ranges are [est] today.** They only matter when an arm deploys the suit (M5) or a mount sits
  on the arm; they are sourced before M7.

### 1.3 Mass and inertia

de Leva 1996, male, via the BMClab CC-BY-4.0 transcription [cite: github.com/demotu/BMC data/BSPmale_ZdeLeva.txt;
the original PDF was not opened because its host failed TLS, so one spot-check against the paper is a task in M1].
Scaled to the profile's mass and **its own segment lengths** (not stature ratios).

| Segment (p50, 84.6 kg) | Mass fraction | Mass | CoM from proximal | I sagittal | I long |
|---|---|---|---|---|---|
| thigh (hip-knee 408 mm) | 0.1416 | 11.98 kg | 40.95 % | 0.216 kg m² | 0.044 |
| shank (knee-ankle 418 mm) | 0.0433 | 3.66 kg | 44.0 % | 0.040 | 0.0067 |
| foot (heel-toe 271 mm) | 0.0137 | 1.16 kg | 44.2 % | 0.0056 | 0.0013 |

[hand: I = m (r L)²]. Winter's thigh fraction is 0.100 against de Leva's 0.1416, partly because Winter's thigh
starts at the greater trochanter [cite: BMC notebook], so the tests compare against both and state the
landmark difference rather than pretending the tables agree. Dumas 2007 adds products of inertia and
off-axis CoM; it is noted as the upgrade path (abstract not opened).

### 1.4 Limb volume and surfaces

- Each segment carries an **ellipse loft** fitted to the profile's circumferences (thigh top 624, lower
  thigh 408, calf 392, ankle 228 mm at p50) and depths [file: trial2 spec/interfaces.md]. Same method as
  trial2, which matched circumferences within 2 %.
- Uses of the loft:
  - **clearance**: a signed distance field per segment;
  - **contact**: convex pieces per segment (MuJoCo geoms), for the floor and for suit parts that rest on
    the leg;
  - **rendering**.
- **Accuracy stated, not hidden:** a loft misses the patella, the popliteal fossa and calf asymmetry by
  about ±5 mm [file: trial2 mech §2]. That stays the "touching" band.
- **Self-consistency test:** loft volume times tissue density (about 1.05-1.10 g/cm³, to be sourced)
  against the de Leva mass. A mismatch above 10 % flags a profile whose shape and mass disagree.
- **Shoe:** a box envelope of 300 x 115 x 110 mm with a 30 mm sole [file: trial2's shoe, est], attached to
  the foot. It is part of the body for clearance ("nothing passes through the shoe").

### 1.5 Profiles

```json
{"id": "ansur2-male-p50", "source": "ANSUR II MALE Public.csv, n=4082, medians",
 "stature": "1755 mm", "mass": "84.6 kg",
 "lengths": {"thigh": "408 mm", "shank": "418 mm", "foot": "271 mm", "...": "..."},
 "heights": {"hip": "899 mm", "knee_axis": "491 mm", "ankle_axis": "73 mm"},
 "circumferences": {"thigh_top": "624 mm", "thigh_lower": "408 mm", "calf": "392 mm", "ankle": "228 mm"},
 "foot": {"length": "271 mm", "breadth": "102 mm", "heel_offset": "62 mm"}}
```

- p5, p50 and p95 come from the raw ANSUR II CSV that trial2 already holds
  (`trial2/mech/data/ansur2_male.csv`, read only; copied with its provenance).
- **ANSUR II licence: not verified.** The public page states none [cite: openlab.psu.edu/ansur2]. It is US
  Army data and probably public domain, but that is unconfirmed. Until then, derived percentiles (a few
  numbers) are stored, not the CSV.
- Any measured length overrides the table. A missing one comes from the percentile.

### 1.6 Mount frames

Named sites on segments, one per suit-studio anchor: `head`, `eyes`, `ears`, `neck`, `chest`, `back`,
`waist`, `hip_l/r`, `thigh_l/r`, `knee_l/r`, `shin_l/r`, `forearm_l/r`, `wrist_l/r`, `foot_l/r`. Each has a
documented placement rule (e.g. `eyes`: midway between the eye points, x forward) so a part can be placed
"on the chest" and follow the body. suit-studio's current parts use `chest` (phone, narrative memory),
`eyes` (W610), `ears` (LOTH) and `hip-left` (leg exo) [file: suit-studio parts.json].

## 2. Driving the body

### 2.1 Three ways, all through the existing run machinery

| Mode | What drives the joints | Use |
|---|---|---|
| **Clip playback** | recorded joint angles and pelvis motion, prescribed through the existing `prescribe` path (soft joint equalities) | walk, stairs, sit-stand, squat, kneel |
| **Pose (IK)** | the user drags a point on a segment; a damped least-squares solve within joint limits (the existing `drag` solver, extended to the body tree) | "put the knee at 120° and look", the deploy posture |
| **Live** | study controls (CONTRACT 55) choose and blend clips and set speed while playing | the playable mode (section 5) |

- **Kinematic, not balanced.** In all three, the body follows the motion exactly; it is infinitely strong.
  The suit is fully dynamic around it. What the body "had to do" is measured: the inverse-dynamics joint
  moments, with and without the suit (3.5).
- **Not in this CR:** a body that balances under its own muscles or torques (a tracking controller with
  foot contact). It is research-grade work, and nothing in the test list needs it.

### 2.2 Clips (licences checked)

| Task | Dataset | Licence | GRF | Notes |
|---|---|---|---|---|
| level walk, several speeds | Reznick et al. 2021 Sci Data, `Normalized.mat` | **CC0** (figshare record) [cite: api.figshare.com/v2/articles/14558184 per the researcher] | yes | 10 subjects; also running, inclines |
| stairs up and down | Reznick 2021 | CC0 | yes | |
| sit-to-stand | Reznick 2021 | CC0 | yes | covers the "sit" wear test |
| walk, ramps, stairs | Camargo et al. 2021 | **CC BY 4.0** (Mendeley API) | yes | OpenSim IK outputs: gait2392-like coordinates map directly. 24 GB in all, so a few subjects only (/mnt/anvil has 17 GB free) |
| deep squat, kneel | CMU Graphics Lab mocap | "free for all uses", no resale of the data [cite: mocap.cs.cmu.edu] | **no** | 5 squat trials, 1 kneel; retargeted by IK from joint positions |
| lying down | an IK pose, not a clip | - | - | trial2's "lie" test |

- **Not used:** AMASS (non-commercial). Fukuchi 2018 and Schreiber 2019 have no licence on the dataset
  record (only the article is CC BY), so they wait until that is confirmed.
- **Retargeting fidelity is a test:** the model's joint angles against the clip's, RMS (6.2).
- **Hand-assisted deploy** (Bogdan's pick, via manager-18): the leg is lifted by an IK pose; the deploy is a
  scripted sequence of the 2-3 hand actions (section 3.6).

## 3. Fitting the suit, and what gets measured

### 3.1 How suit parts attach

The suit is an ordinary anvil assembly (trial2's `t2-leg.anvil.json`). A study gains a `wearer` block:

```json
"wearer": {
  "profile": "ansur2-male-p50",
  "motion": {"clip": "reznick/walk-1.2", "speed": 1.0},
  "attach": [
    {"instance": "cuff", "to": "thigh_r", "kind": "cuff",
     "frame": "suit_knee_axis = anatomical_knee_axis @ standing",
     "stiffness": {"trans": ["3.8 kN/m", "3.2 kN/m", "7.2 kN/m"], "rot": ["64 N*m/rad", "15 N*m/rad", "44 N*m/rad"]},
     "damping": "default", "pad": "front_sides_band"},
    {"instance": "greave_u", "to": "shank_r", "kind": "rest", "over": "eva_sleeve"},
    {"instance": "rear_shell", "to": "shank_r", "kind": "rest", "over": "eva_sleeve"},
    {"instance": "phone", "to": "chest", "kind": "mount"}
  ]
}
```

| Kind | Model | Why |
|---|---|---|
| `cuff` / `strap` | a **6-DOF spring-damper bushing** between a suit part and a segment, applied as forces each step | Rigid welds "often cause unrealistic interaction force spikes" [cite: arXiv 2603.09218, summary only]. A bushing's force is the measurement. |
| `rest` | contact between the suit part and the segment's convex pieces (shell on the EVA sleeve, sole on the shoe) | a shell held off the leg only touches it when it should |
| `mount` | a weld (rigid) | a phone or glasses: light, and their strap compliance is not the question |

- **Default cuff stiffness** is the middle of Sun et al. 2023's measured ranges for a leg cuff: translation
  1.9-5.7, 0.19-6.2 and 3.7-10.8 kN/m; rotation 28-100, 6-25 and 17-72 N·m/rad [cite: Sun, Baček, Kulić et al.
  2023, PDF read from pdftotext]. The spread is large and person-specific, so stiffness is a **condition**
  (CONTRACT 54) and every cuff result is reported at both ends of the range, not at one number.
- **What trial2 actually straps (trial2-db, binding):**
  - **Only the thigh cuff is strapped.** It is a rigid front-and-sides band, closed round the thigh back by
    2 x 38 mm webbing straps with buckles, lined with 10 mm EVA. Strap heights and pad areas are not drawn
    in trial2's CAD (mech.md:220).
    - Modelled as **one** bushing over the front-and-sides band only, not the full circumference.
    - The pad area is the band's inner surface.
    - Every result carries the flag "assumption: cuff pad = band area, strap layout not drawn".
  - **The greave and rear calf shell are not strapped.** They hang on the frame: cuff → rails → telescope →
    struts → sole → floor.
    - They sit off the shin by a 15 mm air gap over a 15 mm perforated EVA sleeve worn on the shin; the rear
      calf has a 16 mm gap.
    - So they are `rest` contacts (the shell's inner skin against the sleeve), never bushings. A bushing
      would invent a load path the design does not have.
    - The sleeve is a 15 mm offset surface of the shank loft, part of the body.
    - Where trial2's documents conflict (build.md H8 bonds the EVA in the shells), mech §1f and
      interfaces.md:65 hold: the sleeve is on the shin.
  - **The overshoe** is `rest` on the shoe. The 25 mm heel strap is retention only (0.5 kN), not modelled as
    a bushing.
- **Revision 2: no foam on the first prototype** (Bogdan's decision). There is no EVA shin sleeve and no
  cuff lining. This replaces the sleeve wording above:
  - **The greave and rear shell hang over the BARE shin with an air gap.** They touch only if the gap
    closes. The gap is a parameter, reported as its minimum per clip. Closing anywhere is a contact event
    with its pressure.
    - No-foam defaults from trial2-db (the shells are unchanged):
      - shin front about 30 mm (15 air + 15 empty sleeve zone; interfaces.md:65);
      - rear calf about 31 mm (16 air + an assumed 15 mm sleeve: **trial2-db's assumption, not measured**).
    - The ankle front's old "up to 6 mm into the sleeve zone" is now clearance, not contact.
  - **The cuff bushing sits on bare, unlined thigh.** It uses Sun 2023's stiffness at the bare-tissue end
    if the paper separates padded from bare; the result says which was used.
  - **Foam is an optional layer** (thickness and stiffness per contact), kept for the next prototype.
  - trial2's 172 kPa shin result is void.
- **Registration (confirmed by trial2-db).**
  - The suit frame's origin is on the exo knee axis, knee straight, standing.
  - The pins sit at y ±84 mm, at the lateral femoral epicondyle height (491 mm at p50).
  - Deployed, the wearer stands on a 29 mm sole plate, which puts the exo knee axis 550 mm above the floor
    shod (partly an estimate).
  - The default fit puts the suit's knee axis on the body's knee axis at standing, and the cuff bushing
    settles to zero force in that pose.
  - It is a single-pin hinge, so misalignment over the knee angle is expected (3.3).
  - A deliberate offset is a condition ("misaligned 10 mm forward").
- **Mounted first:** the cuff (1.145 kg), the upper and lower greave and the rear calf shell, in the frozen
  stowed pose. The overshoe follows as blocks (manager-22's order).

### 3.2 Clearance and interference

- **Signed distance** from each suit part's surface to the body's loft (plus the shoe), on every recorded
  frame: the minimum per part and per body region (thigh, knee, shank, ankle, foot, shoe), where it occurs
  and when. A negative value is penetration.
- **Bands:** |d| ≤ 5 mm is **touching** (model accuracy); below -5 mm is **interference**.
- **Validating the measure, separately from the body:** run it on trial2's own ellipse-loft leg and
  their parts, and reproduce their reported numbers: -4.5 mm worst through deploy and stow; 4.7 mm into the
  thigh by their SDF recheck. My body will have a different shape, so reproducing trial2's numbers on my
  body would be a coincidence, not a test.

### 3.3 Knee misalignment

- **Per frame:**
  - the distance from the suit knee pin's axis to the body's knee instant axis (the moving tibia of 1.2),
    in mm;
  - the angle between the two axes;
  - the cuff bushing force it causes, and the contact force where the shells press into the EVA sleeve.
- **Reported as a curve over knee angle**, from 0 to the knee limit. No published "N per mm" bar was found,
  so this is a computed number with the stiffness range attached, not a pass/fail against literature.

### 3.4 Interaction forces at the cuffs

- **Per cuff, per frame:** force (normal and shear) and torque. Mean pressure = normal force / declared cuff
  area.
- **Screens, with sources:**

| Screen | Value | Source |
|---|---|---|
| Axial force tolerated on a soft sleeve, thigh | 867 ± 296 N | Yandell et al. 2020, PLoS ONE [cite: PMC7015417, read] |
| Same, shank | 702 ± 220 N | same |
| Sustained circumferential pressure, discomfort | about 16-34 kPa; lower on the thigh than the calf | Kermavnar et al. 2020 (**numbers seen only in summaries**; to verify before the threshold is used) |

  The impact numbers (500 kPa pain threshold, 172 kPa under a 5 kN kick) are trial2's impact screen and
  are not used for sustained wear.

### 3.5 Suit joint loads, body effort and FEA export

- **Seat reactions** at every suit joint (knee pins, rails, telescope lock, struts) per frame, from
  `reaction(s)` and the constraint forces. This already exists for assemblies.
- **What the suit costs the wearer:** inverse-dynamics hip, knee and ankle moments, with the suit and
  without, per task. Peak and RMS differences. Browning 2007 is the qualitative check: foot mass raises
  swing-phase moments, while thigh and waist mass mostly do not [cite: DOI 10.1249/mss.0b013e31802b3562,
  abstract].
- **Weight split in stance:** the fraction of the suit's weight going to the floor through its own sole,
  against what the cuff carries.
  - The cuff (1.145 of about 6.8 kg) never reaches the floor, so the best case is about 83 %.
  - Bar: ≥ 1 − cuff mass / suit mass (trial2-db).
- **FEA load cases.** `export.load_cases {run_id, at: t | "peaks"}` writes, per suit part:
  - the interface forces at each seat and cuff, on the faces they act on;
  - the part's inertial load (acceleration and angular acceleration).
  The output is a static load case the engine can solve. The **form is a question for the engine (E)**
  (section 7). The first target is to reproduce struct's GRF-driven strut and lug loads (walk 1.9 kN,
  run 3.7 kN).

### 3.6 Deploy and stow, hand-assisted

- **Setup:** the leg is posed (IK: thigh lifted). The deploy is a scripted sequence of prescribed suit motions:
  - the greave drops down its rails (physics, friction shoes, the rail-end stop at about 1.0 kN);
  - the overshoe steps, driven by "the hand": a force at a handle point on the part.
- **Measured:** the hand force needed per step, the stop force, the minimum clearance to the leg and shoe
  along the whole path, and the total time against 10-20 s.
- **Known gap, said up front:** the option-2 overshoe is not yet a complete mechanism (no carrier for the
  sole halves, heels and lame chain [file: REPORT §10]). Those parts follow interpolated paths until trial2
  draws carriers. The result labels them "choreographed".
- **Later (M7):** the body's own arm reaches the handle, so "can he reach it while standing on one leg" is
  answered too.

## 4. Suit-side tests (manager-22's list), as runs

| Test | Run | Pass |
|---|---|---|
| Clearance, deploy and stow | 3.6 sequence | no interference (< -5 mm) with the leg; 0 into the shoe. The overshoe is labelled "choreographed". Joint-tree path C2 was not re-checked by trial2 on the new pin |
| Knee ROM, deployed | knee-sweep pose 0→161° | report the first interference angle. trial2 expects about 112°; walk 62, run 105 and sit 90 must pass |
| Knee ROM, stowed | same | trial2 expects about 125° |
| Deep squat, kneel | CMU clips plus a 157° / 161° pose | **expected to FAIL** (rear shell top). The result names the part and the angle |
| Gait | walk and run clips | no interference; lame overlap ≥ 15 mm through the ankle range |
| Wear | walk, sit-stand, lie (pose), stairs | no interference; cuff force under the screen |
| Stowed thickness and width | standing pose, stowed | front ≤ 35, back ≤ 30 mm; **width and the medial cap ≤ 106 mm** measured from the body surface. The 241 mm width is unverified: the earlier 258-263 mm hid the medial strut on the inner thigh. This is the most open stow number and an early result for the body model |
| Sitting, stowed | sitting pose on a chair edge (a rigid edge under the thigh) | report the contact and the pressure under the rear shell. It was sized for 814 N at the chair edge, p95 (struct.md:29) |
| Backlash at mid-shin | not simulated: clearance is reported, not modelled (CONTRACT 51.3) | criterion ≤ 1 mm; reported as a gap, not tested |
| Cuff front kick, fixed-inner side kick | FEA, trial2's list | out of scope for motion |
| Load cases | walk, run, landing | export reproduces struct's strut loads |

## 5. Playable

### 5.1 What the app (anvil-19) needs

- **The body on screen:** segment meshes (lofts) and the shoe from `wearer.get`, drawn like instances.
  Segment poses arrive in `motion.frame.poses` as instances named `wearer.<segment>`, so the existing pose
  path draws them.
- **A profile picker** (p5/p50/p95 or custom numbers) and a **clip picker** with speed.
- **Grab a joint:** drag any segment point while paused, or with no run. The body follows within joint
  limits, and the suit follows through its cuffs. That is the IK drag.
- **Live play:** clip, speed and a blend between clips as study controls (gamepad-bindable, CONTRACT 55.4),
  so walking speed can be on a stick.
- **Overlays:**
  - the clearance minimum per part, coloured by band;
  - a gauge per cuff force against its screen;
  - the misalignment in mm;
  - events ("rear shell touches thigh at 113°").
  - A per-vertex heat map comes on request for one frame, not streamed.

### 5.2 What CONTRACT 55 already covers, and the gaps

| Need | Covered by | Gap |
|---|---|---|
| Play, pause, scrub, step, record, replay with the same inputs | 51.5, 55.2 | none |
| Speed and clip choice live | 55.1 study controls, `run.input` | none: they are controls |
| Body poses per frame | `motion.frame.poses` | segments named `wearer.<seg>` (new names, same field) |
| Body meshes and mount sites | none | **new `wearer.get`** |
| Grabbing a body joint | `drag` (assembly instances) | **extend `drag`** to `wearer.<seg>` with joint limits |
| Profiles and clips lists | none | **new `wearer.profiles`, `wearer.clips`** |
| Measurement streams | `values` series | new series names (below); no new mechanism |
| Load case export | none | **new `export.load_cases`**, plus an engine-side form |

### 5.3 New contract lines (proposed as section 57, r8x)

- `wearer.profiles` → `[{id, label, source, stature, mass}]`.
- `wearer.clips` → `[{id, task, dataset, licence, subjects, duration_s, has_grf}]`.
- `wearer.get {profile}` → `{segments: [{id, parent, mesh, mass, com, inertia}], joints: [{id, kind,
  range_active, range_passive, source}], sites: [{id, segment, pose}]}`.
- Study block `"wearer"` (3.1). `motion.study_validate` checks the profile, the clip, the attach targets
  and the units.
- `drag {instance: "wearer.shank_r", ...}`: the reply adds `joint_angles` and `at_limit` per joint.
- `wearer.pose_set {pose: {joint: angle}}`: a named pose for a run's start or for a test.
- Series per run:
  - `clearance:<part>` (m), `cuff_force:<attach>` (N), `cuff_pressure:<attach>` (Pa);
  - `misalign:<suit seat>` (m, rad);
  - `joint_moment:<joint>` and `joint_moment_delta:<joint>` (N·m).
- Events in `motion.frame.events` for band changes.
- `run.result.wearer` → `{profile, clip, worst_clearance: [{part, region, d, t}], peaks}`.
- `export.load_cases {run_id, at}` → `{cases: [{part, t, loads: [...], inertial}]}`, in the engine's
  form once agreed.

## 6. Validation: how the body is proven good

Every row is an automated test. All tests run on p5, p50 and p95, unless marked.

### 6.1 The body itself

| Check | Against | Tolerance |
|---|---|---|
| Total mass | the profile | exact (1e-9) |
| Segment mass fractions | de Leva (by construction); also reported against Winter and gait2392 | exact vs de Leva; differences to the others printed, not failed |
| Segment lengths, joint-centre heights (hip 899, knee 491, ankle 73 at p50) | the profile | 1 mm |
| Circumferences of the loft | the profile | 2 % (trial2's figure) |
| Loft volume × density against de Leva mass | per segment | 10 % |
| Knee coupling | gait2392's spline knots, scaled | 0.5 mm |
| ROM | Soucie 2011 / AAOS / kneel 161° | the limits sit at the cited value; a pose past the active limit is flagged |
| Standing CoM height | measured in the model | reported against a published value, once sourced |

### 6.2 Motion against measurement (the main proof)

| Check | Data | Tolerance (target, to confirm on first measurement) |
|---|---|---|
| Retargeting | clip joint angles against the model's | RMS < 0.5°; CMU (IK from joint positions) < 3° |
| **Total ground reaction force from the model's own masses** (inverse dynamics of the whole body) against the force plates **of the same trial** | Reznick and Camargo walking and stairs, at least 5 subjects | vertical RMS < 0.10 BW; first and second peaks within 10 % |
| Walking peaks (sanity of the data, not the model) | Winiarski 2019: knee 61.5°, hip +33.3/-13.0°, ankle +14.5/-19.3° [cite: PMC6335661] | within 2 SD of the clip's own subjects |
| Squat, kneel | Hemmerich 2006: 157 ± 6° knee; kneeling 161.3 ± 3.2° | the pose reaches it without self-penetration beyond the 5 mm band |

The GRF row is the proof that matters: segment masses and kinematics together have to reproduce force
plates nobody tuned them to. If it misses, the error budget is reported per segment (which mass, which
acceleration) and the tolerance is revisited openly, not quietly.

### 6.3 Suit-side reproduction (manager-22's list)

| trial2 number | Reproduce with | Tolerance |
|---|---|---|
| -4.5 mm worst leg contact, deploy and stow | the clearance measure on **trial2's leg** | ±0.5 mm |
| 4.7 mm into the thigh (SDF recheck) | same | ±0.5 mm |
| Knee deployed limit about 112°, stowed about 125° | measured by trial2 on OPTION 1 geometry | **expectations on option 2, not reproduction targets**: reported, with the difference explained |
| Weightless in stance | 3.5 weight split | report the number; bar ≥ 1 − cuff mass / suit mass (about 83 %) |
| Greave drop stop about 1.0 kN | 3.6 | ±10 % of trial2's figure under the same friction |
| Struct's strut and lug loads at 1.9 / 3.7 kN GRF | export, then an engine solve | ±10 % on the reaction forces |

## 7. Milestones

| | Delivers | Accepted when |
|---|---|---|
| **M1 Legs body** | profiles p5/p50/p95; pelvis and legs in full detail (knee coupling, ankle, subtalar, MTP, lofts, shoe); trunk, head and arms as massed segments; mount sites; `wearer.get`, `wearer.profiles`; IK drag on the body | 6.1 passes; drag ≤ 30 ms with the body plus 20 parts; the body on screen in anvil-19's workspace |
| **M2 Motion** | Reznick and Camargo walk, stairs and sit-stand clips; CMU squat and kneel retargeted; playback and live clip/speed controls | 6.2 passes; playback ≥ 1x real time with the body and the 4 mounted suit parts; frames at 60 Hz |
| **M3a Mock-up fit prediction** | before the rest of M3: clearance and contact per clip on the p50 body, as a checklist the full-PLA fit and motion mock-up (about $270, under consideration) can confirm or refute on the person | a written checklist with predicted gap and contact per clip and body region, each with its ±5 mm band |
| **M3 Fitting** | cuff, greaves and rear shell attached (cuff bushing; greave and rear shell resting on the EVA sleeve); clearance, misalignment and cuff forces as series and events; knee ROM sweeps; squat and kneel shown failing with part and angle | 6.3 rows 1-2 pass and row 3 is reported; every 4-table test has a run; results stated at both ends of the stiffness range |
| **M4 Loads** | seat loads per task; joint moment deltas; weight split; `export.load_cases` with the engine's agreed form | struct's strut and lug loads reproduced within 10 %; one exported case solved by the engine |
| **M5 Deploy and stow** | the hand-assisted sequence with hand forces; clearance along the path | trial2's numbers reproduced (6.3); the time and hand force per step reported |
| **M6 Playable** | anvil-19's panel: profile and clip pickers, live controls with gamepad, overlays, grab-a-joint | anvil-19 confirms through the UI; control to screen ≤ 100 ms (CONTRACT 55 bar) |
| **M7 Full body mounts** | upper-body ranges sourced; the phone and W610 from suit-studio blocks on `chest` and `eyes`; the arm reaching the deploy handle | the mounts follow every clip; the arm reach is answered for the deploy posture |

M1 to M3 are the core. M4 needs the engine, M6 needs anvil-19, and M5 waits on trial2's overshoe carriers
for its full form.

## 8. Questions for others

1. **trial2-db / manager-22:**
   - Where exactly are the straps, and what are their contact areas? (The cuff is a rigid band; I need its
     strap and pad layout to place the bushings.)
   - Confirm the registration: is the suit knee axis on the anatomical knee axis at standing?
2. **Engine (E):** the form of an imported static load case: point or face forces plus an inertial body load
   on a part.
3. **anvil-19:** the overlays and pickers in 5.1, and whether segment poses inside `motion.frame.poses` suit
   the renderer.
4. **Bogdan (through manager-22, already asked):** his measurements, for a profile of his own.

## 9. Limitations (known now)

- **The body is kinematic.** It does not balance, slip or get tired; it is infinitely strong. Effort is
  reported as joint moments, not as muscle activity or metabolic cost.
- **No muscles and no soft-tissue dynamics.** The loft is rigid per segment; flesh does not bulge or
  compress, except through the ±5 mm band and the cuff bushings.
- **Cuff stiffness varies person to person by 3x or more** (Sun 2023's ranges). Cuff forces are a band, not
  one number.
- **One body type in the presets** (ANSUR II male). Female and non-military bodies need their own profile
  data.
- **Squat and kneel clips have no force data** in any open dataset found. They test geometry and ROM only.
- **Several sources are secondary or partly unverified:**
  - de Leva via a transcription (spot-check due in M1);
  - AAOS ranges via a copy;
  - Kermavnar's kPa figures from summaries;
  - the ANSUR II licence;
  - upper-body ranges are estimates.
  Each is marked where it is used, and none feeds a pass/fail bar until verified.

## Credits

The knee coupling and the foot axes come from OpenSim gait2392 (Delp et al. 1990; Yamaguchi & Zajac 1989;
Anderson & Pandy 1999, 2001; Thelen, Seth, Anderson, Delp), CC-BY 3.0. The segment parameters come from
de Leva 1996 (J Biomech 29(9):1223-1230). The body measurements come from ANSUR II (US Army, 2012).
