# Approach Angle and Wrist Roll Control in RoboArm: Design Proposal

## What happens in this project

Today the model chooses only `Action("move", x_cm, y_cm, z_cm)` inside the 60 x 60 x 30 cm workspace. Orientation is fixed in `TableSim.execute` (`src/backend/roboarm/sim.py`): every move passes `p.getQuaternionFromEuler((math.pi, 0, 0))` to `calculateInverseKinematics` for end-effector link 11 (`panda_grasptarget`). The gripper therefore always points straight down at the table, with a fixed wrist roll, in every action of every episode. A move is accepted when the stepped end-effector position lands within 2 cm of the target; orientation is never checked because it never varies.

Three consequences follow. First, there is no side approach: a tall object (the catalog has 10 cm cubes in `tall_and_short` and `height_variety`) can only be grasped from directly above, where the forearm passes over neighbouring objects in clutter. Second, there is no way to rotate the gripper's closing axis: the fingers always close along the same workspace line, so a target tight against a neighbour on that line cannot be approached with the closing axis turned away from the neighbour. Third, the forearm's pose relative to the fixed overhead camera is whatever the top-down IK solution gives; the model cannot lean the hand so the forearm clears its view of the target (the occlusion failure mode documented in `docs/VISION_OCCLUSION_ARCHITECTURE.md`).

This document proposes model-facing parameters for approach tilt and wrist roll, grounded in how other systems expose orientation and in probe measurements run in this simulator. It is a design only: no production code changes. Orientation conventions marked **RoboArm invention** below are choices made here, justified by the probes and by legibility — they are not claimed as industry standards.

## How manipulation systems handle it

These are established interfaces in the literature and in shipped code; none of them was designed for a prompt-only LLM reading two camera images, which is why most of them fail that test. For each: parameterisation, zero reference, sign convention, limits, and the legibility problem.

- **Delta axis-angle / rotation-vector actions (OpenVLA family).** OpenVLA predicts a 7D action per step, Δx, Δθ, Δgrip, where Δθ is a small rotation increment; each dimension is discretised into 256 bins and learned from 970k demonstrations. [Kim et al., “OpenVLA: An Open-Source Vision-Language-Action Model”](https://arxiv.org/html/2406.09246v2). Zero means “no change from the current pose”, and the sign/frame meaning of Δθ is whatever the training robot's controller used — it is embodied in the training data, not stated anywhere the model can read. This works for a *trained* policy and fails for a zero-shot prompt model: handed “Δθ = (0.1, −0.2, 0.05) rad”, an LLM that has never seen this robot cannot say which way the fingers turn, and RoboArm's observation summary does not even report the current end-effector orientation the delta would apply to.
- **Rot6D end-effector poses (π0 family).** Internal π0 training uses joint positions; the released openpi checkpoints additionally support end-effector control in a world frame or an end-effector (camera) frame, selected by a `<control_mode>` tag appended to the prompt, with poses encoded as XYZ + Rot6D (first two columns of the rotation matrix) + gripper. The camera-frame variant aligns +z forward, +x right, +y down with the wrist camera. A maintainer notes the added representations showed no obvious performance improvement, and that base checkpoints are not intended for zero-shot use. [openpi discussion #302](https://github.com/Physical-Intelligence/openpi/discussions/302). Lesson: even its authors treat the frame tag as load-bearing configuration, not something a model infers from images — and Rot6D components are not quantities an LLM can reason about in words.
- **OSC_POSE delta pose (robosuite / LIBERO).** The action is `(dx, dy, dz, ax, ay, az)` + gripper: position delta plus an axis-angle rotation delta in radians, scaled per step (defaults: ±0.05 m translation, ±0.5 rad rotation). With `control_delta=true` (the LIBERO setting) zero means no motion. Critically, robosuite documents that OSC takes rotation axes in the *global world frame* while its IK controller takes them in the *end-effector frame* — identical numbers, different physical meaning, distinguished only by controller configuration. [robosuite controllers documentation](http://robosuite.ai/docs/modules/controllers.html). For a prompt-reading model this frame invisibility is fatal: the prompt would have to encode the controller config, and any mistake silently rotates about the wrong axis.
- **Absolute Cartesian quaternion + joint limits (Franka FCI).** Real Franka Cartesian control takes a full pose target: position plus a unit quaternion `[x, y, z, w]` in the base frame. Feasibility is bounded by per-joint limits (FER: joint 1 ±2.897 rad, joint 4 −3.072…−0.070, joint 6 −0.018…3.753, joint 7 ±2.897) and Cartesian velocity/acceleration limits; violating a necessary condition aborts the motion. [Franka Control Interface, robot specifications](https://frankarobotics.github.io/docs/robot_specifications.html). Quaternion components relative to an unseen base frame are the least legible encoding available to an LLM, though the joint-limit table is a useful reminder that orientation ranges are asymmetric — a fact the probes confirm in this sim (Section “Empirical grounding”).
- **Degree primitives and a separate gripper-rotation dimension (CLIP-RT).** The closest precedent for prompt legibility. CLIP-RT adds one action dimension “to directly rotate gripper” on top of the standard 6D end-effector delta, because, the authors write, “it is often more intuitive to guide robots to rotate the gripper rather than rolling or yawing the arm”. Its primitive library uses named degree steps — “roll arm 45 degrees clockwise”, “tilt arm down 15 degrees”, “rotate gripper 90 degrees counterclockwise” at 5/15/45/90° granularity. Its language-teleoperation prompt states rules an LLM can apply without training: roll/pitch/yaw and the gripper joint range −90…90 degrees, positive values are clockwise, fingers start open and pointing down, and deltas are predicted from that initial orientation. [Kang et al., “CLIP-RT”, Appendix B/C](https://arxiv.org/html/2411.00508v3). The caveat is in the same paper: when GPT was asked to score expanded candidates including roll/pitch/yaw/rotate-gripper, it “struggled to reason consistently”, so the GPT collaboration was restricted to four translation directions (Appendix H). Degree language works; too many simultaneous spatial options does not.
- **Pointing as azimuth + elevation (teleoperation).** In explicit-input teleoperation, operators are given the gripper's pointing axis (the finger direction `r_z`) as the primary orientation control, because pointing is “the most understandable and controllable aspect of state” and the wrist-camera view is an innate visualisation of the pointing axis. The axis is characterised by just two spherical coordinates, azimuth and elevation; the remaining rotation about the pointing axis is specified by a projected reference vector (a minimal/geodesic rotation from the current hand orientation). [Walker et al., “Fast Explicit-Input Assistance for Teleoperation in Clutter”](https://arxiv.org/html/2402.02612v2). This is the decomposition adopted below: tilt-from-vertical + heading on the tabletop plane + roll about the pointing axis.

### Design principles distilled

1. **Absolute, not delta.** RoboArm position actions are already absolute workspace centimetres, and the observation gives no current orientation to apply a delta to. An absolute angle whose zero is today's pose is self-contained in every action.
2. **Zeros tied to visible landmarks.** Zero tilt = the pose in every current image (gripper pointing straight down). Zero heading and zero roll are defined against the fixed camera's image edges (Section “Recommended scheme”), not against a robot base frame the model cannot see (the base is off pad, south-west of the table).
3. **Signs stated as seen in the images the model actually gets.** Positive heading turns clockwise in the fixed camera; positive roll turns clockwise seen from above (fixed camera). The wrist camera rides with the hand, so the scene does *not* share that apparent sense there: positive roll makes the table background counter-rotate in the wrist image (the fingers stay fixed). Signs are therefore anchored to the fixed camera / from-above view, and the prompt states the wrist-background direction explicitly — unlike camera-frame axis signs, which flip silently with mount choices.
4. **Degrees, coarse steps.** Radians, quaternions and Rot6D are banned from the prompt. Guidance is in multiples of 15° (CLIP-RT's working granularity, minus its finest 5° step).
5. **Fewer numbers, stated degeneracies.** Three optional fields, all defaulting to today's behaviour. The degenerate case (heading does nothing at zero tilt) is stated in the prompt rather than left for the model to discover — and, per the probes, the composition is chosen so the degeneracy is real: at zero tilt, changing heading changes *nothing*, including finger orientation.
6. **Limits from this sim, not from the Franka datasheet.** The URDF limits in PyBullet differ from FER's, and reachability here is dominated by IK seeding and stepping dynamics. Section below.

## Empirical grounding in this sim (probes)

Throwaway probes (git-ignored, not production code) live in `artifacts/approach_probe/` in the main checkout: `probe_axes.py` (hand/finger/camera axes), `probe_ik.py` (first composition, superseded), `probe_ik2.py` (recommended composition; outputs `probe_ik2_output.txt`, `ik2_rows.csv`, `stepped2_rows.json`), `probe_cameras.py` (`camera_probe.json`, sample fixed/wrist PNGs per pose). Interpreter: repo `.venv`. All probe targets use the same workspace→world mapping and −0.02 m z offset as `TableSim.execute`.

### Axes today (zero pose), measured

After a move to workspace (30, 30, 12) with today's hard-coded orientation, the grasptarget frame maps to the world as: local +X → world +X, local +Y → world −Y, local +Z → world −Z (straight down; this local +Z is the approach/pointing axis, and the wrist camera looks along it). Finger joints slide along local ±Y (URDF prismatic axes (0,±1,0)); with the gripper open (0.04 m per finger) the finger link origins sit at local (0, ±0.04, −0.047). So today the **finger-separation (closing) axis lies along world Y** — the workspace y direction. URDF arm-joint limits in this PyBullet build: j1 ±2.967, j2 ±1.833, j3 ±2.967, j4 −3.142…0, j5 ±2.967, j6 −0.087…3.822, j7 ±2.967 rad (not identical to FER's table).

### Where the images point, measured

Projecting world ±1 cm steps through each camera's view/projection matrices at the centre pose:

- **Fixed camera** (eye (0.45, 0, 1.45), target table centre, up +Y): world +X → image right, world +Y → image up. Workspace (0,0) is the **bottom-left** of the fixed image; x=60 is the right edge, y=60 the top edge. Increasing z does not move the projection at table centre (camera looks straight down).
- **Wrist camera** (eye at local (0.05, 0, −0.105), target (0.05, 0, 0.095), up = local +X): world +X → image **up**, world +Y → image **left**, at zero angles. The wrist image is the fixed view rotated so its right edge is up. Finger origins project to fixed image positions separated **vertically** at roll 0 (e.g. (160, 133) and (160, 107) px at centre), and in the wrist image they sit at the **bottom corners, invariant under roll and tilt** (267, 254) / (53, 254) px in every probed pose — the camera is rigid with the hand, so roll rotates the *table background* in the wrist image, never the fingers. A model that tries to read roll from finger positions in the wrist feed will read nothing; roll is visible in the fixed image (finger line rotates) and as background rotation in the wrist image. The prompt draft says this explicitly.

### Reachability: two protocols disagree, and that is the finding

`calculateInverseKinematics` is seeded from the current joint positions. Probed both ways at workspace points (centre (30,30); edges (30,8), (30,52), (8,30), (52,30); near-corners (8,8), (52,8), (8,52); far corner (52,52)) with z_cm = 12 (end-effector 10 cm above the table) unless noted:

- **IK-from-home** (`probe_ik2`, FK-measured after resetting joints to the IK solution; “feasible” = position error ≤2 cm, orientation error ≤5°, all joints inside URDF limits): centre is feasible for tilt 0/15/45/60 at every heading, but tilt 30 heading 90 fails from home with 12.5 cm error. Across the 9 points, per tilt over distinct point/heading combinations, tilt 30 is feasible in 20/36 and tilt 45 in 22/36 (the probe's raw aggregates print 21/37 and 23/37 because the roll-0 sweep re-counts 3 centre rows); the far corner (52,52) is 0/8 at tilt 30/45 and unreachable even straight down from home (its horizontal distance from the robot base at world (0, −0.4) is ≈0.91 m, beyond what a single IK jump solves here). Passing joint limits/rest poses to the IK solver changed **nothing** — identical joints in all 227 paired trials; PyBullet's solver does not find alternate branches to satisfy limits. Feasibility must be checked by the caller.
- **Sequential stepped** (replicating `execute`: move straight-down overhead at z_cm 18, then one POSITION_CONTROL jump + 180 steps to the angled target): at the centre, **22/22** combinations with tilt ≤45° and z_cm 12 were position-accepted, including tilt 30 heading 90 (0.15 cm error) that IK-from-home missed. Scope of that count: it includes 3 redundant tilt-0 heading duplicates (19/19 distinct physical poses) and 2 roll-180 trials outside the proposed range (proposed-range subset: 20/20 combos); 5 of those proposed-range combos nevertheless had orientation error >10° despite position acceptance (next section). Conversely tilt 60 heading 90 failed sequentially (6.5 cm) although IK-from-home called it feasible. Across corners, sequential tilt 30 succeeded at (52,8) and (8,52) but failed at (8,8) — stepped rows store only the minimum joint margin (≈0 there; IK-from-home rows attribute the tightness to joint 4, margin 0.011 rad at tilt 30/heading 0) — and at (52,52), where the sequential trials are confounded because the stage-1 overhead itself failed by 25.6 cm from home before any tilt was applied (IK-from-home independently shows that corner unreachable straight down from home). Overall sequential: 38/51 position-accepted.

Conclusion: individual (point, tilt, heading, roll) combos cannot be certified in advance by a table; seeding and path matter as much as the values. The architecture already handles this for position (reject → feedback → replan, bounded turns). The design therefore keeps that loop and adds orientation verification to it (below), rather than hard-coding a reachability map the probes show to be protocol-dependent.

### The orientation-check gap (must-fix in implementation)

Today acceptance is position-only. Sequential probes at the centre show position can pass while orientation is far off: roll +90 at tilt 0 gave 20.8° orientation error, roll 180 gave 97.4°, tilt 30 heading 90 roll +90 gave 38.5° — all position-accepted. An angle feature shipped on today's check would silently lie to the model about the achieved pose. The implementation sketch therefore adds an orientation-error rejection (recommended ≤10°) whenever non-default angles are requested. Roll −45 at tilt 0 landed at 0.0° error in the same protocol, so the check discriminates real failures rather than rejecting everything.

### Roll range, measured

IK-from-home at centre, tilt 0: rolls −90, −45, 0, +45 feasible; +90 kinematically exact but joint 7 beyond its URDF limit by 0.40 rad (motor clamps, orientation error follows); ±180 beyond limits by ≈2 rad. At tilt 30/45, −90…+90 all kinematically feasible at centre. Since the closing axis is an undirected line, rolls in [−90, +90] already cover every distinct closing-line direction; +90 and −90 are the same line with the palm/camera flipped. **Recommended validation: roll_deg ∈ [−90, 90]** (owner decision below).

### Tilt range and finger clearance, measured

Tilt 75 is heading- and protocol-dependent, not uniformly unreachable: in centre IK-from-home trials (`ik2_rows.csv`) it was feasible at headings 0 and 90 (position errors 0.009/0.010 cm) and failed only at headings 180/270 (2.5/2.8 cm); the superseded first probe (old composition, position/orientation criterion only) likewise found tilt-75 feasible at headings 0/45/90. Sequential stepped tilt 75 was not probed in probe 2. The validation bound below therefore rests on other evidence — the sequential centre tilt-60/heading-90 failure (6.5 cm, above) and on fingertip drop (next sentences) — not on a blanket tilt-75 claim. **Recommended validation: tilt_deg ∈ [0, 60], with prompt guidance to prefer ≤45°.** Tilt also lowers one fingertip. Lowest finger AABB height above the table (centre, stepped): at z_cm 12 (end-effector 10 cm up), tilt 0 → both fingers 8.9 cm; tilt 30 heading 0 → 5.5 / 10.8 cm; tilt 45 heading 0 → 4.2 / 11.7 cm; tilt 60 heading 0 → 3.3 / 12.5 cm. At z_cm 5 (end-effector 3 cm up), tilt 30 heading 0 puts the low finger at −1.5 cm — *through* the table top, with a recorded table contact, while the move still counts as accepted. The low-finger drop below the end-effector point is ≈1.1 cm at tilt 0 and grows to ≈4.5 cm at tilt 30 and ≈5.8 cm at tilt 45 in the worst heading (closing axis lying in the tilt plane; it is ≈1.6 cm when the closing axis is perpendicular to the tilt plane). The z semantics do not change (Section “Sim implementation sketch”), so the prompt must tell the model to tilt at height and budget extra centimetres. Empirical rule used in the draft prompt: worst-case low finger ≈ (z_cm − 2) − (1 + 7·sin tilt) cm above the table; keep it positive with margin.

## Recommended scheme

**RoboArm invention** (justified above), one primary scheme. Three optional fields on `move`, absolute semantics, all defaulting to today's pose:

| Field | Meaning | Zero | Range (validation) | Positive direction |
| --- | --- | --- | --- | --- |
| `tilt_deg` | Angle between gripper pointing direction and straight down | 0 = pointing straight down at the table (today's pose) | 0…60 | Larger = leaning further from vertical. Cannot be negative; direction is `heading_deg`'s job |
| `heading_deg` | Compass bearing on the tabletop plane toward which the gripper leans | 0 = toward +y, the **top edge of the fixed image** (y=60 side) | 0…359 (normalised mod 360) | Clockwise seen from above (fixed image): 90 = toward +x, right edge; 180 = toward −y, bottom edge; 270 = toward −x, left edge. Ignored when tilt is 0 |
| `roll_deg` | Rotation about the gripper's own pointing axis | 0 = finger-separation (closing) line along workspace **y** — vertical in the fixed image (fingers one above the other), horizontal in the wrist image (exact at tilt 0; at combined tilt+roll the line is the roll-0 line rotated about the tilted pointing axis) | −90…+90 | Clockwise seen from above (fixed image), i.e. a right-hand rotation about the pointing direction; negative is counter-clockwise. +90 puts the closing line along workspace x (same line as −90, palm/camera flipped). Positive roll counter-rotates the table background in the wrist image |

Composition order, in the prompt's words: **first tilt, then roll about the pointing direction.** Step 1: from straight down, lean the pointing direction toward the heading bearing by `tilt_deg` (the smallest rotation that does this — heading never spins the hand at zero tilt). Step 2: rotate about the new pointing axis by `roll_deg`. Units are degrees; the prompt asks for multiples of 15. Omitting any field means its zero — angles are absolute per action, and a later move that omits them returns the hand to straight down with closing line along y. This “omission resets” rule is stated in the prompt because it is the single easiest thing for a model to get wrong.

Worked examples (commanded geometry computed from the composition in the next section; pointing = where the fingers point, sep = closing-line direction):

| tilt | heading | roll | Pointing direction | Closing line (sep) | Plain reading |
| --- | --- | --- | --- | --- | --- |
| 0 | any | 0 | (0, 0, −1) straight down | along y | Today's pose |
| 0 | any | +90 | straight down | along x | Fingers side-by-side horizontally in fixed image; table background rotates counter-clockwise in the wrist image |
| 30 | 0 | 0 | (0, +0.50, −0.87): leaning toward top edge (+y) | (−y tilted down): (0, −0.87, −0.50) | Leaning toward the far edge; low finger on the −y (bottom) side, high finger on the +y side |
| 30 | 90 | 0 | (+0.50, 0, −0.87): leaning toward right edge (+x) | along y, horizontal | Side lean toward +x; closing line unchanged, both fingers level |
| 30 | 90 | −45 | (+0.50, 0, −0.87) | (0.61, −0.71, +0.35): diagonal in fixed image | Leaning to +x, closing line turned 45° counter-clockwise from vertical (one finger higher) |
| 45 | 180 | +45 | (0, −0.71, −0.71): halfway to pointing at bottom edge | (−0.71, −0.50, +0.50) | Strong lean toward the robot side with rolled gripper |
| 60 | 90 | 0 | (+0.87, 0, −0.50) | along y | Near-side approach from the left; the one sequential probe of this combo failed (6.5 cm), so treat large tilts cautiously |

### Runner-up and why rejected

**Delta axis-angle or RPY increments on top of the current pose** (OSC_POSE/OpenVLA style) was the main alternative. Rejected: (1) the observation summary carries no current orientation, so a delta is uninterpretable from the prompt+images alone; (2) deltas accumulate across batched actions, so one misjudged turn corrupts every later absolute reference; (3) world-frame vs end-effector-frame axis ambiguity is invisible in the numbers (robosuite documents exactly this trap). A yaw-first absolute variant (`q_yaw · q_tilt · q_roll`, the first composition probed in `probe_ik.py`) was also rejected empirically: at tilt 0 it makes heading spin the hand about the vertical, duplicating roll's job at the most-used pose and pushing joint 7 past its limit in centre trials; the minimal-tilt composition makes heading a no-op at tilt 0, which the prompt can state in one sentence. “Tilt toward the target automatically” (sim computes heading from current xy to target xy, exposing only tilt+roll) remains a credible simplification; it is listed as an owner decision and a possible ablation, but rejected as primary because the model could no longer tilt *away* from a target to clear the camera or a neighbour — precisely the occlusion use case.

## Draft system-prompt text (verbatim)

Paste-ready block for `src/backend/roboarm/intent.py`'s system prompt in `choose_actions` (append to the existing prompt string; break into the existing `""`-joined pieces). It assumes the schema sentence is updated to include the optional fields (next section). Note the ≤45°-step rule inside the draft is prompt guidance, not a probe-validated guarantee; the orientation check in the implementation sketch is the safeguard (see “Known residual risks”).

```
Angle fields on move actions (all optional; omit them for a normal straight-down move):
"tilt_deg", "heading_deg" and "roll_deg" orient the gripper. Omitting a field means 0 for that field.
Define them from the fixed workspace camera image: image right is +x (toward x=60), image up is +y
(toward y=60); workspace (0,0) is the bottom-left of that image. "tilt_deg" is how far the gripper
leans away from pointing straight down at the table: 0 is straight down, the usual pose. "heading_deg"
is the tabletop direction of that lean, clockwise seen from above in the fixed image: 0 leans toward
the top edge (+y), 90 toward the right edge (+x), 180 toward the bottom edge (-y), 270 toward the left
edge (-x). Heading has no effect when tilt_deg is 0. "roll_deg" rotates the gripper about its own
pointing direction. At tilt_deg 0, roll_deg 0 means the line joining the two fingers runs along y (one
finger above the other in the fixed image); positive values turn that line clockwise seen from above and
negative values turn it counter-clockwise, so at tilt 0 roll_deg 90 makes the line run along x (roll_deg
-90 gives the same line with the gripper flipped over). Compose them in this order: first lean from
straight-down toward the heading by tilt_deg (the smallest rotation that does this - leaning does not
twist the gripper around), then rotate about the leaning pointing direction by roll_deg. In the wrist
camera the fingers always appear at the bottom corners whatever the angles; roll shows there only as the
table background rotating (counter-clockwise for positive roll_deg), and tilt shows as the view centre
shifting toward the heading side. Use multiples of 15
degrees. Keep tilt_deg between 0 and 60 (45 or less is safer; large tilts are often rejected), heading_deg
between 0 and 359, roll_deg between -90 and 90. Stay at all-zero angles unless you see a reason:
a top-down move is the default. Use roll to turn the finger line away from a neighbouring object or
across a target's short side. Use tilt to approach a tall object's side or to lean the hand so the
forearm stops hiding the target in the fixed camera. Change angles only while high above the table
(z_cm at least 15), in steps of at most 45 degrees, then check the new images before descending. Do not
change angles inside a multi-action batch: make the angle change a single-action move, look at the
images, then continue.
Repeat the same tilt_deg, heading_deg and roll_deg on every move of an angled approach; omitting them
on a later move returns the gripper to straight down. A tilted finger reaches lower than the target
point: at tilt 30 keep roughly 5 cm of extra height above the table, at tilt 45 roughly 7 cm, and never
descend a tilted gripper to a z_cm whose straight-down equivalent would graze the table. If an angled
move is rejected, do not repeat it unchanged: in recovery mode return exactly one action - either the
same position higher (z_cm at least 15) with tilt_deg reduced by 15 (not below 0), roll_deg moved 15
toward 0 keeping its sign, and heading_deg unchanged, or a straight-down move with angles omitted -
then look again before trying angles again.
```

## Proposed Action schema addition

Backward-compatible by construction: absent fields reproduce today's behaviour exactly, including every existing test and benchmark adapter that calls `run_episode`/`choose_actions`.

- `src/backend/roboarm/types.py`: append three defaulted fields to the frozen `Action` dataclass (at the end, after `goal_xy_cm`, so no positional construction changes meaning):
  `tilt_deg: float = 0.0`, `heading_deg: float = 0.0`, `roll_deg: float = 0.0`.
- `src/backend/roboarm/intent.py` `_parse_action` (move branch, existing style): read with defaults and validate ranges, raising `ValueError` outside them so the existing invalid-action → recovery path handles it:
  `tilt = float(result.get("tilt_deg", 0.0))`, similarly heading/roll; require `math.isfinite(...)` on all three (note `float("nan")` succeeds, so finiteness must be checked explicitly, not left to conversion failure), `0 <= tilt <= 60`, `-90 <= roll <= 90`; heading normalised with `% 360` (prompt restricts to 0–359). Add the bounds to the sensor summary's `action_limits` dict so the model sees them as data as well as prose, and add the optional fields to the `action_schema` string in both its single-action and batch forms (`action_schema` in `src/backend/roboarm/intent.py`).
- `choose_action` wrapper and `harness.run_episode`: no changes needed. History strings already embed the full `Action` repr, so chosen angles appear in later turns' history automatically.
- Request-trace logging: `request_trace["parsed_actions"]` is built with `dataclasses.asdict`, so the three new fields are logged with no extra code (verify in tests). Bump `PROMPT_VERSION` (e.g. `bounded-rgbd-next-action-v3`) so traces from angled and unangled prompts are distinguishable in artifacts.
- Granularity: validator accepts any in-range number; the *prompt* asks for multiples of 15. Enforcing multiples in the validator would turn “20 degrees” into a rejected invalid action and burn a recovery turn for no physical benefit (owner decision, below).

## Sim implementation sketch (not implemented here)

In `TableSim.execute`, move branch only. Branch on the effective angles, not on field presence: if `tilt_deg == 0 and roll_deg == 0` (any heading — heading is a no-op at zero tilt), keep today's exact `getQuaternionFromEuler((math.pi, 0, 0))` path; otherwise use the composed orientation below. Special-casing the no-op combination is what guarantees today's default path is unchanged — the composed formula is orientation-equal at zero tilt/roll, but quaternion multiplication is not claimed bit-identical, and no epsilon/magnitude threshold should be invented for near-zero values:

```python
def _angled_orientation(p, tilt_deg, heading_deg, roll_deg):
    # q = q_tilt(axis=k, tilt) * qx(180) * qz_local(roll), xyzw, Hamilton product
    # k = h x Z with h = (sin H, cos H, 0)  ->  k = (cos H, -sin H, 0)
    import math
    def q_axis(axis, deg):
        a = math.radians(deg) / 2
        s = math.sin(a)
        n = math.sqrt(sum(c * c for c in axis))
        return (axis[0]/n*s, axis[1]/n*s, axis[2]/n*s, math.cos(a))
    def q_mul(a, b):  # apply b first, then a
        ax, ay, az, aw = a; bx, by, bz, bw = b
        return (aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx,
                aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz)
    h = math.radians(heading_deg)
    k = (math.cos(h), -math.sin(h), 0.0)
    return q_mul(q_mul(q_axis(k, tilt_deg), q_axis((1, 0, 0), 180.0)),
                 q_axis((0, 0, 1), roll_deg))
```

Sanity identities the implementer should unit-test: tilt=roll=0 → Euler(π,0,0) for any heading; pointing column of the rotation matrix equals `(sinT·sinH, sinT·cosH, −cosT)`; roll rotates the pointing column not at all.

Verification additions in the same branch (triggered when the effective commanded orientation is non-default — tilt or roll ≠ 0 — leaving the special-cased no-op path above exactly as today):

1. Keep the existing position check (≤2 cm); **add** an orientation check: after stepping, read `getLinkState(...)[5]`, compute the angle between achieved and commanded quaternions (2·acos|dot|), reject if >10° with a detail naming both numbers (e.g. “orientation error 24.0 deg exceeds 10.0 deg for requested tilt/heading/roll; retry smaller angles at higher z”). This closes the probed silent-orientation gap and plugs into the existing reject→feedback→replan loop with no harness change.
2. Optional joint-limit pre-check on the IK solution (limits via `getJointInfo` for `arm_joints`): if any joint is outside its URDF range by more than a small tolerance, reject before stepping with the joint named. Probes show the motors clamp at limits and corrupt orientation while position still passes; passing limits into `calculateInverseKinematics` did not change solutions in 227 paired trials, so the check must live in `execute`, not in solver arguments. Keep IK seeded from the current joints (PyBullet's default) — sequential seeding was materially more reliable than from-home jumps in probes — and say so in a comment.
3. Optional fingertip/table guard: evaluate `getAABB` minima for finger links 9/10 at the commanded FK pose **before** stepping (intent: preventive — e.g. temporarily reset joints to the IK solution, read AABBs, restore; exact mechanism left unspecified/TBD for the implementation follow-up) and reject without moving if the lowest finger is below `table_z` by more than ~2 mm, with a detail telling the model to raise z_cm or reduce tilt. A post-step-only check would merely diagnose a penetration the sim has already acted out, so it does not satisfy this guard's intent. Probes recorded a tilted finger 1.5 cm *below* the table top on a position-accepted move; without the guard the same silent-failure class recurs on the z axis. Owner decision whether this ships in v1 or follows after evaluation.

z semantics are unchanged: the commanded end-effector target is still `(0.15 + x/100, −0.3 + y/100, table_z + z/100 − 0.02)`, i.e. z_cm remains object-bottom clearance with the grasp point 2 cm below an object's top. What changes with tilt is where the fingers are relative to that point (Section “Tilt range and finger clearance”): the grasp point stays centred between the fingers, but the finger plane tilts, so a tilted grasp of a cube's side contacts higher on one finger and lower on the other, and the low finger needs the clearance budget above. The existing contact-based grasp (close → require contact → fixed constraint) needs no change; it stabilises whatever pose contact actually occurs in.

Known residual risks: IK has no collision checking (a tilted path can sweep the forearm through tall neighbours; the stepwise prompt rule mitigates but does not eliminate this); orientation error grows for single-step ≥90° roll changes from straight down (probe: ~15–21°). The prompt's ≤45°-steps-at-height rule is guidance, not a probed guarantee — it was not itself validated as a protocol in the probes (single-jump trials of ≤45° changes at the centre usually landed within a few degrees, with exceptions noted above); the orientation check in item 1 is the real safeguard, and the step rule's value should be judged from rejection counts in evaluation. Exempting no-op moves from the orientation check also leaves one case unverified: a reset-to-straight-down move (angles omitted) issued from a tilted pose commands the default orientation but is accepted on position alone, so a failed return to vertical would go unreported unless the check also triggers when the *previous* commanded orientation was non-default (implementation detail for the follow-up). Far-corner targets are reach-limited before orientation enters the picture.

## Evaluation plan

Paired-seed A/B, following the existing deterministic evaluation (`benchmarks.evaluation`, `src/backend/roboarm/scenarios.py`): same scenario, seed, variation, model (image-capable per `AGENTS.md`; record model ID and modality in every report), turns and recovery rules. The intended differences between arms are prompt/schema version (angles available vs stripped) **and** the sim-side checks that ship with the feature (orientation/joint-limit/fingertip rejections in the angle-enabled arm vs today's position-only acceptance in the baseline) — the A/B therefore evaluates the feature as a package, and rejection-detail logging is what separates prompt effects from check effects. Before any campaign with a paid model such as Muse Ember 1.1, check the current catalog and allowance per `AGENTS.md` and report model ID/modality before running. Minimum 5 repeats per cell as in the current repeated-evaluation command.

Scenarios: the full existing catalog (`two_object_sort`, `four_object_clutter`, `tall_and_short`, `occluded_pair`, `edge_to_edge`, `dense_cluster`, `height_variety`) to check angles do no harm when unneeded (expect: models mostly stay at zero; success and rejection counts unchanged). Plus one new scenario sketch for the angled benefit, e.g. `tall_side_grasp`: a 10 cm target cube flanked at 6–7 cm centre distance by 8 cm neighbours on the +x/−x sides, goal in the clear half — a straight-down forearm must pass over a neighbour, a heading-90/270 tilt at height can side-approach. Note the honest limitation: sim objects are all 5×5 cm footprints (`_make_box` fixes the side), so roll's closing-axis benefit is measurable only as neighbour-clearance/occlusion, not as grasping a rectangle across its short side, until rectangular objects exist.

Metrics per episode: verified placement success (existing verifier); turns to completion; counts of position rejections, orientation rejections, joint-limit rejections, invalid-action turns; requested-vs-achieved angle error (from step 1's check, logged in the rejection detail); target-object segmentation pixel count in the fixed frame per turn (occlusion trace — does a tilt actually restore visibility?); wrist-frame target visibility at descent.

Failure attribution, decided before running: a rejected angled move at a workspace point the probes found feasible (centre-region, tilt ≤45, sequential approach) counts as *model-chosen bad angle for the location*; a rejection whose detail names joint-limit or orientation error at any point counts as *unreachable combination* and should drive prompt/bounds iteration, not model blame; a successful-but-wrong-orientation outcome under today's position-only check is exactly what the new orientation rejection converts into the second category (count how often it fires — that number is the justification for the check). If the model achieves the angled tasks but fails the plain catalog more often than baseline, the prompt's “stay at zero unless you see a reason” guidance is the first knob, before any bound changes.

Testing for the implementation follow-up (not this doc): unit tests for `_parse_action` defaults/bounds/heading normalisation, quaternion identities above, stepped centre-pose acceptance for (tilt 30, heading 90, roll −45) and rejection for a probed-bad combo, default-path equivalence (omitted angles ≡ today's orientation), and trace logging of the new fields. Doc-only change here: full existing suite must still pass.

## Open decisions for the owner

| Decision | Recommendation | Trade-off |
| --- | --- | --- |
| Max tilt validation | Allow 60, prompt prefers ≤45 | 60 sometimes works (centre headings 0/180/270 sequential) but heading 90 failed stepped and finger drop reaches ≈7 cm; 45-only is safer but forecloses side approaches that need more |
| Roll range | −90…+90 validation | Covers every closing-line direction; ±180 (same line, flipped palm/camera) was joint-limit-violating and 97° off in probes — but a future task wanting the flipped palm would need it |
| Granularity | Prompt asks multiples of 15; validator accepts any in-range number | Enforcing multiples in the validator turns harmless “20°” into a burned recovery turn; prompt-only risks models emitting odd values, which cost nothing physically |
| Heading parameter | Keep explicit heading (primary scheme) | “Tilt toward target” auto-heading is simpler (2 fields) but hidden behaviour, and cannot tilt away from the target to clear the camera — test as an ablation if plain heading confuses models |
| Heading zero anchor | 0 = +y (top of fixed image), clockwise positive | Compass-from-north matches clock-face reading of the fixed image, and both heading and roll positives then read clockwise in that image. The fair alternative, 0 = +x (right edge, “x first”), is equally definable and matches the axis naming, but its positive direction runs counter-clockwise in the fixed image — one of the two angle signs would then read backwards relative to the other in image terms, which the prompt would have to carry explicitly |
| Orientation rejection threshold | 10° when angles used | Tighter is more honest but may reject usable grasps (cube grasp tolerance is forgiving); 15° is the fallback if rejection counts dominate evaluation failures |
| Fingertip/table guard | Ship AABB reject with ≈2 mm tolerance in v1 | Prevents the probed through-table silent acceptance; adds a new rejection class the model must recover from — evaluation will show whether it fires spuriously at legitimate low grasps |
| Field names | `tilt_deg`, `heading_deg`, `roll_deg` | `approach_deg`/`wrist_roll_deg` are more literal but longer in every JSON the model writes; short names are already used for xyz_cm |
| Angles inside batched actions | Allow in schema; draft prompt explicitly forbids changing angles inside a multi-action batch (angle change = single-action move, then observe) | Validator-side restriction is possible (reject batch if angles change) but adds a rejection class; prompt rule + recovery is consistent with existing batch guidance. If evaluation shows models batch angle changes anyway, revisit enforcing it in `_parse_action` |
| Rectangular objects | Follow-up: extend `_make_box`/Scenario with footprint dims | Without them roll can only be evaluated via clearance/occlusion proxies; with them, a true short-side grasp test exists |

## Sources

- [OpenVLA (arXiv html)](https://arxiv.org/html/2406.09246v2) — 7D Δx/Δθ/Δgrip tokenised actions.
- [openpi discussion #302](https://github.com/Physical-Intelligence/openpi/discussions/302) — π0-family joint vs end-effector (world/camera frame, Rot6D) representations and prompt control-mode tags.
- [robosuite controllers](http://robosuite.ai/docs/modules/controllers.html) — OSC_POSE axis-angle deltas, world vs end-effector frame axes, per-step output scaling.
- [Franka Control Interface specifications](https://frankarobotics.github.io/docs/robot_specifications.html) — Cartesian quaternion control and FER joint/Cartesian limits.
- [CLIP-RT (arXiv html, Appendices B/C/H)](https://arxiv.org/html/2411.00508v3) — separate gripper-rotation dimension, degree primitives, teleoperation prompt rules, GPT candidate restriction.
- [Walker et al., explicit-input teleoperation (arXiv html)](https://arxiv.org/html/2402.02612v2) — pointing axis as azimuth/elevation, minimal-rotation reference about the axis.
- Local probes (this sim, git-ignored artifacts): `artifacts/approach_probe/probe_axes.py`, `probe_ik.py`, `probe_ik2.py` (+ `probe_ik2_output.txt`, `ik2_rows.csv`, `stepped2_rows.json`), `probe_cameras.py` (+ `camera_probe.json`, pose PNGs).
