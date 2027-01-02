# Perception v2 Design: a research-backed replacement for the oracle-sensor pipeline

- **Status:** Implemented in part (P0 + P1 receipt slice, PR #252); P2/P3 deferred (§8.2).
- **Implementation note (2027-01-02):** P0 and the P1 receipt slice are implemented in the
  `agent/perception-v2` PR (session/providers/resolver/tracker/scoring association, intent
  receipt + annotated S# images, `perception_mode` settings/CLI/manifest threading, oracle
  default retained). The detector spike outcome is recorded in that PR; P2 (default flip +
  v1 removal) and P3 (intra-turn query tools) remain deferred per §8.2.
- **Base:** `origin/master` `00692b2`. Audit input:
  `artifacts/perception-audit-2027-01-02/REPORT.md` (gitignored; read in full for this design).
- **One-line proposal:** Replace renderer-segmentation + 4-colour palette classification with a
  task-conditioned, tracker-owned perception session — open-vocab detection/segmentation from RGB
  (SAM 3 primary; Grounding DINO + SAM 2 fallback), depth used only for robust 3D lifting, and a
  K1-style receipt (annotated RGB with persistent region ids + structured metric/uncertainty
  summary) handed to the existing VLM harness loop; the sim segmentation oracle is demoted to an
  explicitly-flagged scoring/test provider behind the same interface.

> Citation rule for this document: every external claim cites a URL actually fetched during the
> research pass (listed in §12). Statements derived by analogy to RoboArm are marked
> *(inference)*. Anything not fetched is marked *unverified* and nothing depends on it.

---

## 1. Why replace, not patch (audit findings, restated as design drivers)

The 2027-01-02 audit verdict, verified against master code in this pass:

1. **The detector is the renderer.** `BulletCamera.capture()` asks TinyRenderer for
   `ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX` (`src/backend/roboarm/camera.py:44-50`); `perceive()` iterates
   `np.unique` segmentation ids — there is no proposal/detection stage at all
   (`src/backend/roboarm/perception.py:96-118`). Perfect boundaries, zero split/merge errors, and cross-view
   identity are free because they are ground truth, not perception.
2. **Identity is a closed palette.** An instance survives only if its median RGB is within
   `COLOR_MATCH_MAX_SQDIST = 12000` of one of four hand-calibrated tuples
   (`src/backend/roboarm/constants.py:18-24`, `src/backend/roboarm/perception.py:127-132`). Audit probes (§3 of the audit):
   purple/grey/pink/magenta/brown cubes are *dropped entirely*; orange→"red" and teal→"green" are
   *silently mislabelled*; a balanced two-tone object vanishes. `Color = Literal[4]`
   (`src/backend/roboarm/types.py:8`) makes a fifth class unrepresentable in the type system.
3. **Sim bookkeeping leaks into the model API.** The model summary exposes `body-N`,
   `segmentation_id`, and literally tells the model `"segmentation_ids": "PyBullet body IDs"`
   (`src/backend/roboarm/intent.py:265-275`); done-claims must name a `body-N`
   (`src/backend/roboarm/intent.py:332-334`); harness verification expects `f"body-{target.body_id}"`
   (`src/backend/roboarm/harness.py:890`); the scripted baseline selects its target by
   `item.segmentation_id == target.body_id` (`src/backend/roboarm/evaluation.py:95`). None of this exists for a
   real camera or a second backend's handles.
4. **Height is an extreme-value statistic.** `height_cm` is max-z of visible points
   (`src/backend/roboarm/perception.py:155`); the audit's depth-noise probe (σ=1 cm) inflates a 5 cm cube to
   8.39 cm at confidence still 1.0, and `grasp_z_cm` in the summary inherits the corruption.
   `src/backend/roboarm/types.py:94-98` already flags this.
5. **Stateless, single-frame, no identity over time.** `perceive()` is per-capture
   (`src/backend/roboarm/perception.py:3-5`); `<5` segmented px ⇒ absent; no occluded/last-seen state — the
   open step 1 of `docs/VISION_OCCLUSION_ARCHITECTURE.md:44`. Cross-view fusion keys on the shared
   renderer id (`src/backend/roboarm/perception.py:188-208`), which a real detector does not provide.
6. **The actionable channel cannot express the tasks.** No class label beyond colour, no
   orientation, parts, relations, containment/support, affordances, unknowns, or uncertainty
   vocabulary (`src/backend/roboarm/types.py:82-132`). "The mug behind the book" is unrepresentable even with
   perfect detection.

Conclusion (audit §4, agreed): these are architectural gaps, not tuning. The replacement below
keeps the plumbing that is genuinely good (§8.1) and replaces the sensing core.

## 2. Requirements for genuine intelligence tasks

Derived from the owner intent and the audit blockers. `MUST` = v2 acceptance, `SHOULD` = v2 or
fast-follow.

| # | Requirement | Level |
|---|---|---|
| R1 | **Open-vocab discovery:** objects named only in the task ("mug", "tape measure") are found without a scene-specific class list; objects named nowhere are still retained as *unknown* regions, never silently dropped from tracking/logging for being unclassifiable (model-visible display cap N=8 with overflow ids/count in §6.4 — the one scoped downgrade). | MUST |
| R2 | **Referring expressions:** "the mug behind the book", "the leftmost cube", "the tall one" resolve to a specific object id via the deterministic session resolver (§6.3, P0), with rule fired + candidates inspectable in diagnostics/logs. Expressions outside the resolver grammar resolve to `unresolved` (logged) and fall back to the model picking an S# visually from the receipt — never silently to a guess. | MUST for the §6.3 grammar (superlatives + single-relation forms); beyond-grammar SHOULD (model-resolved) |
| R3 | **Relations:** pairwise spatial relations (left/right/near/far/behind-in-camera-frame), support (`on_top_of`), and containment (`inside`, inferred and flagged) between tracked objects. | MUST for spatial/support; containment SHOULD |
| R4 | **Pose/shape/parts:** per-object size (AABB extents), top height (robust), yaw/p principal axis where estimable, dominant-colour *attribute* (not identity). Parts (handle, rim) SHOULD via part-prompted segmentation. | MUST size/height/yaw-estimate; parts SHOULD |
| R5 | **Change detection:** per-turn diff — appeared / moved (Δcm) / disappeared / now-occluded — so the model need not diff raw numbers across history. | MUST |
| R6 | **Uncertainty communication:** detection score, geometry quality, pose uncertainty (±cm), and visibility state are separate, visible to the model, and gated in code for grasp/done (not prompt-only). | MUST |
| R7 | **Task-relevant abstraction:** the summary is a *receipt* sized to the task and scene (top-N relevant + all unknowns capped), not a dump of raw masks/points. Annotated images let the VLM verify visually. | MUST |
| R8 | **Persistent identity:** tracker-owned ids survive occlusion, camera motion, and close approach within an episode; a stale (occluded) pose is labelled stale, never presented as a fresh measurement. | MUST |
| R9 | **Backend neutrality:** identical perception behaviour from PyBullet `CameraFrame` and Coppelia `CameraFrame` (same RGB+depth+calibration contract); simulator segmentation/handles are never a perception input outside the flagged oracle mode. | MUST |
| R10 | **CI honesty:** the full test suite runs headless, offline, with no model weights and no downloads; real detectors are opt-in and never imported on the CI path. | MUST |
| R11 | **Real-robot path:** every v2 component is chosen from models that consume ordinary RGB (+ optional depth) so the same code path works on a physical camera later; sim-only shortcuts are confined to the oracle provider. | MUST (design), real-robot validation out of scope |

## 3. Primary prior research: identification

### 3.1 The match: Robo-Harness K1 (Li et al., 2026)

**Zexi Li et al., "Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation",
arXiv:2609.29389 (Sep–Nov 2026).** Fetched: <https://arxiv.org/abs/2609.29389>,
<https://arxiv.org/html/2609.29389v2>.

Why this is *the* paper the owner means by "an LLM/VLM controls a robot through a harness/tool-calling
loop" — the identification argument, in decreasing strength:

1. **It is literally a harness for a VLM robot-use agent.** The agent is a frozen general VLM
   (Gemini 3.7 Flash / "GPT-6 Astra" in the paper) that "stays intact and controls the robot through
   an agentic loop of tool calls and observed effects" — the same hosted-chat-VLM shape as
   RoboArm's `choose_actions` (`src/backend/roboarm/intent.py:232`), not a trained VLA policy and not a coding
   agent writing its own controllers.
2. **Perception is exposed as callable tools, queried mid-task, with images in the loop.** Four
   tool families (region grounding, depth/geometry, anchor tracking, grasp candidates); queries
   return "receipts" (measurements) *and* overlays on the RGB views the VLM already consumes; the
   agent chains queries to resolve uncertainty *before* committing to a motion, then "measures again
   after it acts." RoboArm's current loop already does the outer shape of this (fresh capture →
   summary+images → action → fresh capture, `src/backend/roboarm/harness.py:829-857`), but its perception is
   pushed wholesale into the prompt each turn with no query step — exactly the gap K1 fills.
3. **Spatial failure diagnosis matches RoboArm's observed failure mode.** K1's RGB-only Gemini
   baseline names the right objects semantically yet sweeps the gripper across 14 cm in six consecutive
   calls trying to centre over a bowl, reaching 5% on Spatial tasks and falsely declaring completion
   in a third of failures. The paper's thesis — "the model understands the scene in 2D but cannot
   recover the 3D relations that motion requires" — is precisely what RoboArm's body-N/colour
   summary cannot fix by prompt edits.
4. **Completion is a claim the harness checks and lets the agent correct within budget** — RoboArm
   already implements this pattern (`verify_placement` after a `done` claim,
   `src/backend/roboarm/harness.py:881-918`); K1's ablation shows perception tools + completion feedback are
   synergistic (K1 Table S17, 30 matched episodes each: LIBERO-PRO perception-only 10% → 30%,
   both-on 70%; RoboTwin perception-only 0% → 6.7%, both-on 30%), which validates
   keeping RoboArm's verifier authoritative while replacing the perception feeding it.

#### K1 extraction (what v2 borrows, specifically)

| Aspect | K1 as fetched | Transfer to RoboArm v2 |
|---|---|---|
| Perception inputs actually used | RGB views to the VLM; harness-side RGB-D + camera calibration + TCP pose + gripper opening. Depth is consumed by tools, not shown as an image modality to the model. | Same split: `CameraFrame` RGB-D stays harness-side; the model receives RGB + text receipts. No new input modality for the hosted model (which also preserves RoboArm's REQUIRE_IMAGE_INPUT policy). |
| Scene-state representation to the LLM | Tool *receipts*: grounded region ids (S-labels) with masks overlaid on RGB, point measurements (P-labels) tied to the image, principal axes, TCP-to-surface lines, grasp schematics; plus a short decision note per call. | Persistent `S#` region ids drawn on annotated copies of the same RGB frames + a structured JSON receipt per object (§6.4). Ids in image and JSON are the same ids — the model can *see* the id it is about to name in `done`. |
| Grounding mechanism | `find_regions(text query)` → SAM 3 concept masks with persistent identifiers; model picks among candidates visually. `measure_depth(pixel)` → calibrated world point via intrinsics+extrinsics. `inspect_region(box)` refines; `check_region_view` cross-checks a region in a second camera by depth consistency. | `perceive(frame, query)` returns candidate regions the same way (text-prompted masks + ids); cross-view association replaces K1's single-session tracking check with RoboArm's two-camera geometry (§6.2). Pixel→world uses RoboArm's existing unprojection (kept, §8.1). |
| Loop/tool structure | Query tools and action tools are distinct; queries don't move the robot and can be chained. Motion granularity is adaptive: ≤3 cm/axis local corrections vs bounded absolute transits; every action reports achieved motion + residual error. Context: instruction + current evidence + last 8 text exchanges + previous decision's images; full history retrievable on demand. | RoboArm today has no intra-turn query step: one model call per turn, last-6 history text (`src/backend/roboarm/intent.py:265-290`). v2 phases this: P1 (the "v2a" receipt slice in what follows) keeps one call/turn but pre-computes the receipt proactively; P3 (owner decision D6) adds intra-turn query tools. The adaptive-granularity idea maps to a prompt/harness rule (local correction moves near grasp), not a new action kind in v2a. |
| Tracking/identity | TAPNext++ point anchors tracked across frames, lifted with current depth+pose; each anchor keeps its id and a live validity flag; uncertain correspondence invalidates the *current* measurement while the historical reference stays retrievable. Ablation: removing tracking is the largest LIBERO-PRO drop, and the useful component is the *automatic* anchor refresh between calls, not explicit track calls. | Tracker-owned ids with visible/occluded/stale states (R8); refresh happens automatically every turn inside `perceive`, not as a model tool call. Point-anchor tracking (TAP-class) is a P3 candidate; v2a tracks at object level (§6.3). |
| Failure/retry handling | Completion claims are checked; a failed check returns feedback and execution continues within the step budget (1,200 steps in LIBERO-PRO). Residual bottleneck documented honestly: the agent sometimes sees a 6.7 cm residual error yet repeats local corrections instead of regrasping — measurement without recovery planning. | RoboArm already rejects invalid `done`, feeds the reason back, forces single-action recovery (`src/backend/roboarm/harness.py:881-918`). v2 adds: `done`/grasp gated in code on fresh-visibility + uncertainty (R6), and change-detection receipts (R5) so "still adjusting" loops are visible as *no-change* turns. |
| Latency/cost | LIBERO-PRO: Gemini+K1 mean 5.16 min/episode (3.42 success-only), 34.9 calls/episode, 7.07 s mean request; model requests = 77% of episode time (Astra+K1: 83%, 7.31 min, 45.9 calls). Perception queries are 25.5% of decisions; motion 67.5%. | RoboArm's binding constraint is the hosted-model turn (60 s × 3 attempts policy in `src/backend/roboarm/settings.py`), not local perception. v2 budget: local perception ≪ one model turn (target §6.6), and *fewer, richer* turns preferred over K1-style query chatter in v2a. |
| Evaluation | LIBERO-PRO primary: Gemini 16.7%→71.7%, Astra 63.3%→93.3% (60 matched configs; spatial gains largest, +45 pts for Astra). Transfer without fine-tuning: RoboSuite (3 arms), RoboTwin dual-arm, RoboCasa mobile. Real Piper arm: 8 of 9 concluded trials, 3 tasks. Student distillation (Qwen3.5-9B agent SFT) is beyond RoboArm's scope. | Evaluation *pattern* transfers (paired same-seed RGB-only vs perception-tools, per-suite breakdown, failure taxonomy); numbers do not transfer to RoboArm's sim/tasks and are not claimed to. |

#### Transferable mechanisms (the 3–5 the owner asked for)

1. **Perception as tools with receipts, not a fixed summary dump.** Evidence is queryable,
   bounded, and returned in the model's native modalities (image overlay + text numbers).
2. **Persistent ids drawn on the image.** The identifier the model must output is visually attached
   to the object it denotes (K1's S-labels; MOKA's marks, §3.2) — this removes the body-N
   translation step entirely.
3. **Automatic per-turn refresh of tracked anchors/objects with validity flags** — identity is a
   harness responsibility, not a model memory burden.
4. **Depth/geometry stays harness-side; the model never converts pixels to metres.** Measurements
   arrive as world-frame numbers tied to labelled image points.
5. **Completion/feedback symmetry:** every action (including `done`) returns achieved-vs-requested
   evidence the next turn can act on.

### 3.2 Adjacent systems (contrasts that sharpen the identification)

| System | Fetched | Perception really used | Why it is not the primary match (but what v2 still borrows) |
|---|---|---|---|
| **RoboHarness (Qu et al.)** — "RoboHarness: Minimal Coding Harness, General Robot Agents", arXiv:2610.14018 (<https://arxiv.org/abs/2610.14018>, <https://arxiv.org/html/2610.14018v3>) | A *coding* agent (Claude Code/Codex-class) given a workspace of editable tools, sensor streams on disk, and freedom to write its own perceptors/controllers/IK. | RoboArm's agent is a hosted chat VLM returning bounded JSON actions per turn; it cannot write or edit tools. Qu et al. is the right contrast for a future coding-agent track, and its "sensor stream lives on disk / offload context" idea informs v2 logging (§8). This contrast stands on Qu et al. alone — K1 does not discuss it (see disambiguation note below). |
| **RoboHarness (Jinbang Huang et al.)** — "RoboHarness: Memory-Driven Orchestration of Heterogeneous Robot Policies for Long-Horizon Planning", arXiv:2607.18060 (<https://arxiv.org/abs/2607.18060>) | A framework encapsulating heterogeneous policies (VLAs, world-action models, RL policies, TAMP) as agentic skills, with memory-driven capability-aware decomposition/routing and a "Memory Bridge" for policy handoffs (abstract as fetched). | This is the *RoboHarness* K1 actually cites. K1's related work says only: "RoboHarness and Harness-VLA work at a different level, orchestrating heterogeneous policies through memory and planning" (K1 §2, fetched). That is an orchestration-level contrast, not a coding-agent contrast — the two same-named papers must not be conflated (review #219). Nothing in v2 depends on Huang et al. beyond this disambiguation. |
| **Code as Policies** — Liang et al., arXiv:2209.07753 (<https://arxiv.org/abs/2209.07753>) | LLM writes Python policy code calling perception APIs (detectors) and control primitives; loops live *inside generated code*; LLM does not see images iteratively. Real robots, multiple platforms. | The historical origin of "perception functions as tools," and the design ancestor of K1's tools. Not the match because the loop owner is generated code, not the model's per-step decisions — RoboArm has no code-execution surface for the model. Borrowed: the API shapes (`find`, `measure`) as pure functions behind v2's provider interface. |
| **MOKA** — Liu et al., arXiv:2403.03174 (<https://arxiv.org/abs/2403.03174>) | GPT-4V sees mark-annotated RGB (candidate points/grids/labels from segmentation) and predicts point affordances + gripper orientation; motion primitives execute; tabletop tool-use/deformable/rearrangement tasks. | Closest sibling on *representation*: marks-on-image beat free-form pixel coordinates for grounding. Not the match because there is no persistent tracked scene state or query/receipt loop — each step is a fresh VQA. Borrowed: numbered marks + id-on-image convention (§6.5 coordinate decision). |
| **VoxPoser** — Huang et al., arXiv:2307.05973 (<https://arxiv.org/abs/2307.05973>); **Inner Monologue** — Huang et al., arXiv:2207.05608 (<https://arxiv.org/abs/2207.05608>) | VoxPoser: LLM code composes 3D voxel affordance/avoidance value maps from VLM+detector+depth, planner synthesizes trajectories, replans on perturbation. Inner Monologue: text-only LLM planner with natural-language scene/success feedback injected each step. | Both are ancestors of the closed-loop idea, neither has images+tools in the loop the way RoboArm/K1 do. Borrowed: Inner Monologue's lesson that *feedback text quality* bounds replanning (→ R5/R6 receipts); VoxPoser's maps are explicitly **not** adopted — a voxel dump violates R7 for a hosted chat model. |
| **VLA contrast (RT-2/OpenVLA class)** | Trained action-token policies; no harness, no tools, no receipts. `docs/PRIOR_ART_LEARNINGS.md` already records the naming lesson. | RoboArm is and remains an agentic harness, not a VLA. K1's student-distillation results are noted but out of scope: v2 changes perception, not the model class. |

Systems named in the tasking but **not fetched** in this pass (SayCan, ProgPrompt, ManipLLM,
VIMA, PaLM-E, Molmo/MolmoAct, LiP-LLM, GPT-4V-agent papers; RoboPoint *is* fetched, §4):
nothing in this design depends on them; they are not cited. *(Honesty note: presence in this list
is not evidence.)*

## 4. Modern perception components: assessment for this repo

All rows fetched; model sizes/licences were **not** in the fetched abstracts and are marked
*verify at spike* — no size is asserted anywhere in this document.

| Component | Fetched source | What it gives v2 | Fit / risk on this machine |
|---|---|---|---|
| **SAM 3** (Carion et al. 2025/26) | <https://arxiv.org/abs/2511.16719> — concept-prompted detection+segmentation+tracking in images/video; noun-phrase prompts ("yellow school bus"); presence head; SA-Co benchmark. This is the exact model behind K1's `find_regions`. | Primary candidate: text-prompted masks + ids from RGB only, matching K1's proven interface. | Newest/biggest risk: checkpoint size, licence, VRAM, and TinyRenderer-RGB quality all *unverified* — P1 spike must measure them before defaulting (§11 D1). GPU here is ample (§5) if the model fits a laptop 16 GB card. |
| **Grounding DINO + SAM 2** | GDINO <https://arxiv.org/abs/2303.05499> (open-set detection from category names/referring expressions; boxes+scores); SAM 2 <https://arxiv.org/abs/2408.00714> (promptable image/video segmentation, streaming memory, real-time video processing). | Fallback tier: boxes from GDINO, masks from SAM 2 box/point prompts; SAM 2 video memory is a natural tracker substrate. Slightly more moving parts than SAM 3, more mature pieces. | Same spike obligations. Two-model latency adds up per turn (§6.6 budget covers both tiers). |
| **OWLv2** | <https://arxiv.org/abs/2306.09683> (scaling open-vocab detection; L/14 variant reported). | Box-only fast tier for CPU-ish demo fallback; no masks — masks would come from box-as-mask or SAM 2. | Weaker grounding for referring expressions than GDINO/SAM 3 *(inference from abstracts)*. Only a fallback. |
| **YOLO-World** | <https://arxiv.org/abs/2401.17270> (real-time open-vocab detection; 52 FPS on V100 reported for its LVIS config). | Fastest box tier; good when latency dominates and SAM-class masks are unaffordable. | Speed is its selling point; grounding precision on small/cluttered tabletop objects *unverified* for our renders — measure in spike. |
| **RoboPoint** (pointing VLM) | <https://arxiv.org/abs/2406.10721> (instruction-tuned to predict image keypoint affordances; beats GPT-4o/PIVOT by 21.8% affordance accuracy, 30.5% downstream success, per abstract). | P3 option for grasp-point/part-point queries ("where to grasp the mug") as a *tool*, à la K1's grasp candidates without GraspGen. | Requires hosting a second VLM locally — cost/latency spike needed; not in v2a critical path. Molmo pointing is in the same class but was **not fetched**; not relied on. |
| **ByteTrack-class association** | <https://arxiv.org/abs/2110.06864> (two-stage association: high-score then low-score detections; identities via tracklets). | Association *discipline* for v2's tracker (don't throw away low-score detections at association time), adapted from 2D boxes to fused 3D estimates (§6.3). | The algorithm is cheap; the adaptation (3D gating) is ours to write and test with fakes. |
| **Depth Anything V2** (monocular depth) | <https://arxiv.org/abs/2406.09414> (25M–1.3B variants; metric fine-tunes; >10× faster than Stable-Diffusion-based models per abstract). | Only if depth is absent/invalid (real-camera path with RGB-only sensor, R11): relative depth for lifting *shape*, never trusted for metric grasp_z without calibration. | Not needed for either sim backend (both supply metric depth). Listed so the RGB-only decision (D2) has a concrete fallback. |

**Cross-cutting honesty caveat (inference, must be spiked):** published detectors are trained on
photographs; PyBullet TinyRenderer renders flat-shaded, textureless frames. Detector recall on
*our renders* — not benchmark AP — is the gating measurement for P1. Coppelia's renderer may
differ; perception v2 is backend-neutral by contract, but per-backend detector scores must be
reported separately. Mitigations if sim renders underperform: textured/material-rich scene assets,
render-time noise/Lighting variation in test scenes, and keeping the oracle tier (§6.1) legal for
demos — never silent.

## 5. Environment facts (verified this pass, read-only)

- **GPU:** `nvidia-smi` → NVIDIA GeForce RTX 5080 Laptop GPU, 16303 MiB. Present and usable in
  principle; no detector has been run on it in this design pass.
- **Python deps:** `.venv/bin/python` is 3.12.15; `pip list` shows `numpy==2.6.0`, `pybullet==3.2.7`
  and system ROS packages — **no torch, ultralytics, transformers, or any perception stack
  installed** (grep over pip list: empty). `requirements.txt` is exactly numpy+pybullet.
- **Machine:** 24 threads (`nproc`), 30 GiB RAM total with only ~3 GiB available at check time
  (other agents/workloads resident) — memory headroom for a local detector must be budgeted
  against a busy machine, not an idle one.
- **Baseline behaviour:** `tests.test_perception` — 46 tests, OK in 1.6 s (headless DIRECT).
  CI (`.github/workflows/ci.yml`) installs only `requirements.txt` + coverage on a CPU runner:
  any weights/network dependency would break it. This drives R10 and the provider design (§6.1).
- **Hosted model path:** image input is mandatory (`REQUIRE_IMAGE_INPUT`, `src/backend/roboarm/settings.py`);
  per-turn timeout policy is 60 s × 3 attempts. Local perception latency is therefore *not* the
  episode bottleneck unless it exceeds single-digit seconds per turn (K1's model requests consumed
  77–83% of episode time — the same shape here, *(inference)*).

## 6. Proposed architecture

### 6.0 Diagram-in-words

```
sim.capture()  ──► CameraFrame {rgb, depth_m, camera, auxiliary_frames=(wrist,)}
   (PyBullet or Coppelia; segmentation_ids carried but IGNORED by detector providers)
        │
        ▼
PerceptionSession.perceive(frame, query)          # stateful: owns tracker
   ├─ 1. Proposal provider  ── DetectorProvider.detect(rgb, prompts) -> regions[]
   │     tiers:  sam3 | groundingdino_sam2 | owl/yoloworld(boxes) | recorded | fake | oracle
   ├─ 2. Per-view lifting   ── robust unprojection of mask pixels (depth+calibration)
   │                           -> centre, AABB extents, top95, yaw-axis, uncertainties
   ├─ 3. Cross-view fusion  ── associate primary/wrist estimates by 3D proximity (Hungarian/greedy)
   ├─ 4. Tracking           ── associate fused estimates to tracks (ByteTrack-style 2-stage);
   │                           mint/retire S# ids; occluded tracks retained with age
   ├─ 5. Scene graph        ── pairwise relations (camera-frame left/right/behind, support,
   │                           containment-inferred), change diff since last turn
   └─ 6. Receipt            ── ObservationV2 {objects[ObjectEstimateV2], relations, changes,
                              annotated_frames, diagnostics{perception_mode, latency, scores}}
        │
        ▼
intent.choose_actions(task, ObservationV2, history)   # existing harness loop, new summary (§6.4)
        │
        ▼
harness executes; done verified against track→body association (scoring-side only, §7.3)
```

Frame sources are unchanged: the sim RGB-D renderer *is* the camera model
(`src/backend/roboarm/camera.py:42-55`; Coppelia twin at `src/backend/roboarm/coppelia_sim.py:1196-1211`). What changes is
who produces instance masks: a detector provider in v2, the renderer only in oracle mode.

### 6.1 Providers (the interface that keeps CI honest)

One protocol, six implementations (table below), selected in `settings.py` (call-time resolved, like the
existing model/sim policies), recorded in every run manifest as `perception_mode`:

| Provider | Masks from | Used by | CI? |
|---|---|---|---|
| `sam3` (primary) | SAM 3 concept segmentation on RGB | Live local runs with GPU | No — opt-in extra |
| `groundingdino_sam2` (fallback) | GDINO boxes → SAM 2 masks | Live local runs | No — opt-in extra |
| `owl_yolo` (fast tier) | OWLv2/YOLO-World boxes (+box masks or SAM 2) | Latency-critical demos | No — opt-in extra |
| `recorded` | Recorded detection fixtures (JSON: boxes/masks/scores/prompts per frame) replayed deterministically | Characterisation tests, regression pins | **Yes** |
| `fake` | Scripted detections constructed in-test | Unit tests of lifting/tracking/summary | **Yes** |
| `oracle` | Renderer `segmentation_ids` (PyBullet body ids / Coppelia coded handles) | Scoring-side GT, parity repro, explicit demo flag only | Yes (labelled) |

Rules: (a) no provider imports torch/transformers/ultralytics at module import — real providers
lazy-import inside construction, mirroring the Coppelia lazy-import pattern
(`src/backend/roboarm/backends.py:22-25`); (b) real-detector dependencies live in a separate
`requirements-perception.txt`, **never** added to `requirements.txt`; (c) the oracle provider is
the *only* consumer of `segmentation_ids` in the perception package after migration, and its use
is stamped into logs/reports (`perception_mode="oracle"`) so oracle-assisted numbers can never be
mistaken for detector numbers; (d) `fake`/`recorded`/`oracle` all emit the same `Region` type, so
everything downstream (lifting → tracking → receipt → prompt) is tested without weights.

### 6.2 Detection and per-view lifting

- **Prompts (`query`):** `perceive(frame, query)` takes `task_text` + optional focus phrases.
  P1 prompt construction *(design decision)*: nouns/phrases extracted from the task string by
  a deterministic parser (no extra model call) **plus** a configurable generic prompt set
  (`"object"`, scene nouns from settings) so unnamed objects are still proposed. There is **no**
  claimed class-agnostic "everything mode" (SAM 3 PCS is concept-prompted; its presence head scores
  prompted concepts, it does not propose unprompted regions) — unknown retention is per-tier:
  - *SAM 3 tier:* generic-concept prompts (`"object"`, settings scene nouns) run every turn;
    regions whose best label score falls below the settings threshold are retained as
    `label="unknown"` with their score, not discarded.
  - *Grounding DINO + SAM 2 tier:* GDINO runs the same prompt sets; sub-threshold generic-prompt
    boxes are retained as unknowns and still get SAM 2 masks.
  - *OWL/YOLO box tier:* generic-prompt boxes retained as unknowns; mask = box interior trimmed
    by depth discontinuity where available, else the box — flagged `mask_quality="box"` in
    diagnostics (lower geometry confidence downstream).
  - *fake/recorded/oracle tiers:* whatever the fixture/oracle emits, unchanged.
  Every tier therefore always has a defined unknown path; none silently drops a proposed region
  for being unlabelled (R1, as reconciled with the display cap in §6.4).
- **Arm/table false positives (dominant sim FP class, §6.7):** the robot arm/gripper and tabletop
  are the most likely generic-prompt regions and must not mint moving S# tracks. Layered
  mitigation, in order: (1) prompt-set design — robot/table nouns are never in the generic set;
  (2) **known-robot suppression:** the harness passes the session the EE/TCP pose it already knows
  (harness-side state, as in K1 — kinematics, never renderer seg); regions whose mask overlaps the
  projected gripper/EE neighbourhood beyond a settings fraction are labelled
  `label="robot_suspect"` and excluded from the receipt (counted in diagnostics). A fuller
  FK-projected link-mask exclusion is P1 work if layer (2) proves insufficient at the spike;
  renderer seg is never used for this in detector mode (that would reintroduce GT, §7.3 barrier);
  (3) **table-plane filter:** regions with fused `bottom_cm ≈ 0` (§7.1 estimator), height < 1 cm, and span > settings
  threshold (default 30 cm) are `table_suspect`, excluded likewise. Suspect regions are logged
  with counts so suppression failures are visible in Stage A precision, not hidden.
- **Depth is for lifting only.** Masks come from RGB; depth (simulator metric, or Depth Anything
  metric fallback on a real RGB-only camera, D2) unprojects mask pixels to workspace cm with the
  existing inverse-projection math (kept, §8.1), hardened:
  - valid = finite, strictly inside (near, far) — existing rule kept;
  - outlier trim (decision rule, #225; scope narrowed by #232 probe): per axis, `scale = 1.4826 * MAD`; threshold =
    `max(3 * scale, 0.5 cm)`; drop points outside median ± threshold, one pass — **xy-centre
    statistics only**; z-percentile estimators (top95, bottom band) use raw range-valid points
    (§7.1). **MAD = 0 case:**
    the 0.5 cm floor keeps the trim defined (constant-depth masks lose nothing — pinned by a
    fake-provider test); **< 20 valid points:** trim is skipped entirely (spread unestimable on
    slivers — the ≥5 px emission floor still applies, geometry flagged by `geometry_quality`);
  - centre choice (decision rule, #225): `full_view` iff `bbox_aspect ≥ 0.5` AND
    `depth_valid_fraction ≥ 0.9` AND `valid_px ≥ 100` (the existing healthy-view constants,
    `src/backend/roboarm/perception.py:180-208`, reused); `workspace_cm` = AABB centre (5–95th percentile
    bounds) when `full_view`, else median xy of inliers. The choice is recorded per object as
    `centre_source: "aabb" | "median"` in the schema (§7.1) so it is inspectable/testable
    *(inference retained from v1 draft: AABB centre reduces visible-surface bias for oblique
    wrist views; P0 tests pin both branches)*;
  - top = **95th-percentile z** above table (replaces max-z as the *estimator*; audit §3.5
    motivation). `height_cm` keeps its v1 **semantics** — top above table — so
    `grasp_z_for_height(height_cm)` (`src/backend/roboarm/types.py:70-79`) and the scripted placement descent
    (`src/backend/roboarm/evaluation.py:110`, which consumes `height_cm` as top-above-table) keep their
    contract unchanged (§7.1, #220). The object's own thickness on a support is reported
    separately as `thickness_cm = height_cm - bottom_cm` (`None` when `bottom_cm` is `None`),
    never substituted into the grasp recipe;
  - bottom (support) = **min over contributing views of the per-view both-row-ends band
    p1(z)** on raw range-valid points: per view, p1(z) in each of the first and last
    `ceil(25% × bbox-height)` image-row bands of the valid-point bbox, per-view value = the
    smaller band p1, fused value = the smaller per-view value over views (§7.1/#233 exact
    definition, empty-band rule, and probe distributions). The MAD trim above applies to
    xy-centre statistics only; applying it to z collapses top-down views to their top face
    (MAD≈0) and destroys the support signal (probe, §7.1);
  - yaw = principal axis of top-view inlier xy (PCA), reported with a `yaw_confident` flag false
    for near-square footprints (sign/axis ambiguity stated, not hidden);
  - uncertainties: `pose_uncertainty_cm` from inlier spread + view sliver factor;
    `height_uncertainty_cm` from z-spread around top95. These are honest spreads, not calibrated
    probabilities — labelled as such in the schema (§7).
- **Dominant colour as attribute:** median RGB of mask → nearest of an *extended* colour-name list
  for display only (`color_attr`), never a gate. Novel colours become e.g. `color_attr="purple"`
  or `"unknown"` — the audit's mislabel-or-vanish behaviour is designed out.

### 6.3 Tracking, identity, and cross-view fusion

- A **`PerceptionSession`** (one per episode) replaces stateless `perceive()` (§7.2). It owns the
  tracker; `harness.run_episode` constructs one session per episode and calls it per turn
  (`src/backend/roboarm/harness.py:829` seam).
- **Track ids:** `S1, S2, …` minted by the tracker, persistent for the episode, drawn on the
  annotated image (§6.5). No sim id (body/handle) is ever exposed to the model.
- **Association (decision rules, #225):** per-view estimates → fused estimate → tracks, using
  ByteTrack-style two-stage matching (confident detections first, then low-score detections
  against remaining tracks) with 3D-distance + label-agreement costs. Gates and motion model:
  - *Static gate:* a detection may associate to a track iff centre distance ≤
    `max(4.0 cm, 0.6 * track footprint diagonal)`, capped at 7.5 cm — deliberately below the
    5 cm centre spacing's identity-swap danger zone in `dense_cluster` when labels also agree,
    and label disagreement adds a settings penalty rather than a hard veto (detector labels are
    noisy; distance dominates).
  - *Held-object motion (the large-motion case):* the harness passes the session the EE delta
    since last turn (`session.update_ego_motion(ee_delta_cm, gripper_closed)` — harness-side
    kinematics, like K1's TCP input). A track last seen within the gripper neighbourhood while
    `gripper_closed` is *predicted* at `last_centre + ee_delta` before gating, so a carried cube
    moving ≫1 cm/turn keeps its S# instead of minting a new one per move; its change kind is
    `carried`, not `moved`. Fallback if no EE delta is supplied: gate expands to 15 cm for such
    tracks only. A gripping track is also exempt from `robot_suspect` suppression (§6.2).
  - *Cross-view fusion:* primary/wrist lifts of the same region associate by the same 3D gate;
    the fused estimate prefers primary iff primary is *healthy* under the defined metric below
    (generalising `src/backend/roboarm/perception.py:180-208`), else the higher-`geometry_quality` view.
  - *`geometry_quality` (defined):* `inlier_fraction * depth_valid_fraction *
    min(1, bbox_aspect/0.5) * (1 - min(0.5, pose_uncertainty_cm/10))`, each factor in [0,1] —
    unlike v1's pixel-count confidence it does not saturate at 100 px and it discounts spread.
    Primary-healthy := `geometry_valid AND geometry_quality ≥ 0.7 AND pose_uncertainty_cm ≤ 2.0`
    (settings values). All thresholds above are settings and are pinned by fake-provider tests in
    P0 (held-cube 10 cm/turn keeps id; `dense_cluster` static shows no switch; MAD=0 mask intact).
  Unmatched tracks become `occluded` (retained with last pose, age in turns,
  growing uncertainty); unmatched detections mint new tracks.
- **Visibility states:** `visible` (fresh this turn) / `occluded` (track alive, not seen this
  turn) / `stale` (age > configured turns, pose frozen and flagged). Only `visible` tracks may be
  grasp targets or `done` ids — enforced in harness validation, mirroring K1's invalidated-measurement
  semantics and reviving `docs/VISION_OCCLUSION_ARCHITECTURE.md` step 1.
- **Change detection:** session diffs consecutive fused sets: `appeared`, `moved {id, delta_cm}`,
  `disappeared`, `occluded_now` — emitted in the receipt (R5). Thresholds in settings (default
  move > 1 cm).
- **Referring-expression resolver (R2 owner, P0):** `PerceptionSession.resolve(expr)` is a
  deterministic function over the current scene graph — the perception layer owns resolution, the
  model does not. Grammar v1 (pinned by fake-provider tests in P0): label/colour-attribute match
  (`mug`, `blue cube`) optionally narrowed by one relation (`behind|in front of|left of|right of|
  next to|on top of <label>`) or one superlative (`leftmost|rightmost|tallest|nearest|farthest`).
  Returns `{id | None, rule_fired, candidates[], unresolved_reason?}`; the result is emitted into
  observation diagnostics and run logs (inspectable), and when the harness extracts a target noun
  phrase from the task it may include the resolved id in the receipt as advisory context. Outside
  the grammar (nested relations, comparatives) ⇒ `unresolved`, logged, model picks visually.
  Stage A3 (§9) scores this resolver directly with no LLM — which is what makes A3 runnable.

### 6.4 What the model receives (the receipt)

Per turn, in place of today's summary (`src/backend/roboarm/intent.py:265-290`):

1. **Annotated RGB** (primary always; wrist when it contributed any fused estimate): clean image
   with `S#` label chips at region centroids + bbox outlines + a small north/`+y` arrow so
   image-left vs workspace direction is legible. Clean (unannotated) primary is also sent —
   overlays can occlude small objects (K1 overlays on the same views; MOKA marks). Default image
   budget: clean-primary + annotated-primary + clean-wrist (3 images); annotated wrist on demand
   in P3. *(Token/latency cost is D5.)*
2. **Structured receipt (JSON):** per object — `id` (S#), `label` (open string or `"unknown"`),
   `label_score`, `color_attr`, `workspace_cm [x,y]`, `height_cm` (v1 semantics: top above
   table, top95 estimator, §7.1), `bottom_cm`, `thickness_cm`,
   `size_cm [dx,dy]`, `yaw_deg|null`, `grasp_z_cm` (v2a/P1 only, geometry-eligibility-gated
   per §7.1 — `None` when ineligible), `pose_uncertainty_cm`, `visibility`, `last_seen_turns_ago`, `source_frame`,
   `geometry_valid`, plus image point `image_xy_1000 [u,v]` in the primary frame (see §6.5).
   Scene-level: `relations[]`, `changes[]`, counts by visibility, `perception_mode`, detector
   latency. **Display cap (reconciles R1, #224):** the receipt's object list is capped at
   N=8 *unknowns* (settings) for prompt size, but tracks are never dropped — overflow unknowns
   remain tracker-owned, are listed by id in diagnostics/logs, and are counted in the receipt
   (`unknown_overflow_count` + first overflow ids). Ordering is task-relevance first (label matches
   a task noun or resolver target, then `label_score`), and query-matching unknowns bypass the
   cap, so the cap cannot hide the object the task is about. R1's "never silently dropped" is
   thus scoped: never dropped from tracking/logging; above the cap, model-visible identity
   collapses to count+ids *(explicit downgrade for >N, as #224 asks)*.
3. **Prompt rules rewritten** around uncertainty (R6): do not grasp/done on `occluded`,
   low `label_score`, or `pose_uncertainty_cm` above threshold — re-observe instead; ids must be
   `S#` from *this* receipt; the "use metric estimates, do not invent coordinates" rule stays
   (it is correct), but the trap the audit flagged — lock-in to an incomplete summary — is removed
   by `unknown` regions and change/occlusion vocabulary.

Actions are unchanged in shape for v2a (`move{x,y,z}`, `gripper`, `done{object_id:S#, goal_xy_cm}`),
so intent parsing, batching, recovery, and verification code paths survive; only the id namespace
and the `done`-visibility check change (§7.3).

### 6.5 Coordinate conventions the model uses — decision with evidence

| Convention | Evidence | Verdict |
|---|---|---|
| Free pixel coordinates from the VLM | MOKA's premise and RoboPoint's motivation: VLMs are imprecise at raw coordinates; RoboPoint needs instruction-tuning to point well. | **Rejected** as an action input in v2a. |
| Mark/region ids on the image (model answers with an id) | MOKA (marks → affordance points); K1 (S-labels picked visually). Both keep grounding in the image the model actually sees. | **Adopted primary.** Model references `S#`; harness owns all geometry. |
| Normalized image points (0–1000) | RoboPoint-style pointing; useful as a *checkable* reference tied to a region. | **Adopted secondary:** receipt includes each region's `image_xy_1000`; P3 point queries answer in this space and the harness lifts. |
| Workspace cm (metric receipts) | K1 (`measure_depth` → world point; TCP-relative displacements); RoboArm actions are already workspace cm. | **Adopted for actions.** Model never converts; receipts carry cm + uncertainty. |

### 6.6 Latency/cost budget (targets, to be spiked — not measurements)

| Stage | Budget per turn | Basis |
|---|---|---|
| Detection (primary tier, 320×240 sim frames, RTX 5080) | ≤ 2 s both views | Must stay ≪ hosted-model turn (60 s policy) and ≪ K1's 7 s mean model request. If the spike exceeds budget, tier down (GDINO+SAM2-small / OWLv2) or run detection on primary only + wrist crops. |
| Lifting/fusion/tracking/annotation | ≤ 0.5 s | Pure numpy over ≤ ~10 regions/view; today's whole `perceive` is milliseconds. |
| Added model cost | +1 annotated image/turn | Vision-token cost confirmed at spike; D5 decides 3 vs 4 images. |
| CI cost | 0 s, 0 downloads | fake/recorded/oracle providers only (R10). |

### 6.7 Failure modes (designed-for, with receipts making them visible)

Hallucinated region → low `label_score` + model instructed not to grasp unknowns blindly; harness
`done` gate requires fresh visibility. **Arm/gripper/table false positives** (expected dominant FP
class on sim renders): prompt-set exclusion + EE-neighbourhood `robot_suspect` suppression +
table-plane `table_suspect` filter (§6.2); suspects are counted in diagnostics and hit Stage-A
precision if suppression fails — and a held object near the gripper is the known false-suppression
risk, guarded by the §6.3 held-track EE-delta rule (a gripping track is never suspect-suppressed).
Missed object → generic-prompt pass + `unknown` retention (§6.2 per-tier paths);
annotated-vs-clean image pair lets the model spot a missed object and (P3) query it. Split/
merged masks → AABB/uncertainty spreads widen; relations flagged inferred. Depth noise → top95 +
MAD trim (§6.2). Detector failure on TinyRenderer frames → spike gate (§4 caveat); oracle tier is
the labelled fallback, never silent. Tracker swap in clutter → label+distance costs, identity-switch
metric in evaluation (§9).

## 7. Interface contract

### 7.1 New schema (additive, v2 object alongside v1 during migration)

```text
ObjectEstimateV2
  id: str                      # tracker-owned "S#", episode-persistent; NEVER a sim id
  label: str                   # open-vocab label, or "unknown"
  label_score: float           # detector/VLM score in [0,1]; 0 for oracle/fake unless supplied
  detector: str                # provider+masks source tag (diagnostics)
  color_attr: str | None       # display attribute only; never identity, never a gate
  workspace_cm: [x, y]         # fused centre (§6.2 rule), workspace cm
  centre_source: "aabb"|"median"  # which centre estimator won (§6.2 full_view test, #225)
  geometry_quality: float      # defined metric (§6.3); replaces v1 pixel-count confidence
  height_cm: float             # V1 SEMANTICS KEPT: visible top ABOVE TABLE (top95 estimator, #220)
  bottom_cm: float | None      # SUPPORT estimate (#232/#233): min over contributing views of
                               # per-view both-row-ends band p1(z) on RAW range-valid points
                               # (no MAD trim; exact band definition §7.1); ~0 for table-resting
                               # objects (probe distributions §7.1); None iff no view contributes
  thickness_cm: float | None   # height_cm - bottom_cm, or None when bottom_cm is None
                               # (informational; NEVER the grasp_z input)
  size_cm: [dx, dy]            # percentile AABB extents
  yaw_deg: float | None        # principal axis; None when footprint ~square / unreliable
  grasp_z_cm: float | None     # grasp_z_for_height(height_cm) — unchanged formula (types.py:70-79) —
                               # emitted ONLY when the geometry-derived eligibility rule in §7.1
                               # passes; else None (prompt must not invent it, §6.4)
  pose_uncertainty_cm: float   # spread-derived, documented as uncalibrated
  height_uncertainty_cm: float
  geometry_valid: bool         # successor of depth_valid (≥5 inliers, ≥50% valid depth, §6.2)
  visibility: "visible"|"occluded"|"stale"
  last_seen_turns_ago: int
  source_frame: "primary"|"wrist"|"fused"
  image_xy_1000: [u, v] | None # primary-frame normalized point (receipt reference, §6.5)
  bbox_px: [x0,y0,x1,y1] | None        # per contributing view (diagnostics, as today)
  visible_px: int; depth_valid_fraction: float; median_surface_cm: float | None  # kept diagnostics

RelationV2  {subject_id, predicate, object_id, frame, delta_cm?, confidence, inferred: bool}
            # predicates: left_of/right_of (camera u), behind/front_of (camera depth order),
            # near/far_of, on_top_of (support), inside (inferred containment)
ChangeV2    {kind: appeared|moved|carried|disappeared|occluded_now, id, delta_cm?}
            # carried = held track following EE delta (§6.3); exempt from plain moved>1cm rule

ObservationV2 { frame: CameraFrame,               # contract KEPT (§8.1)
                objects: tuple[ObjectEstimateV2],
                relations, changes,
                annotated_frames: tuple[AnnotatedFrame],  # rgb + overlays per view sent
                diagnostics: {perception_mode, detector_latency_s, prompt_set, region_count} }

# Scoring-side split (#221) — NOT part of the model-visible ObservationV2 above:
ScoringView { internal_masks: {track_id: {view_name: bool[RLE] mask}},   # per-track, per-view,
              # retained by PerceptionSession for the CURRENT turn only; never serialised
              # into intent payloads or model-visible logs (barrier, §7.3)
              oracle_seg: {view_name: segmentation_ids array},           # scoring input only
              sim_objects: tuple[body_id, centre_cm, ...] }              # scoring input only
AssociationResult { track_id -> body_id | None, method: mask_iou|centre|unresolved,
                    score: float, margin: float }   # accept/reject + reason ONLY crosses
                                                    # into episode control (§7.3 barrier)
```

**`height_cm` semantics are preserved, not redefined (#220).** v1 contract
(`src/backend/roboarm/types.py:90-98`): `height_cm` = estimated object top above the table, and
`grasp_z_for_height(height_cm) = max(height_cm, height_cm/2 + 3.1)` is a descend-to z *above the
table*. v2 keeps exactly that meaning (estimator changes max-z → 95th-percentile z, §6.2) and adds
`bottom_cm`/`thickness_cm` as separate fields. The earlier draft's `height = top - bottom`
redefinition is withdrawn: for a supported/stacked object it would feed the object's thickness
into `grasp_z_for_height` and drive the tips into the support. Worked check: cube stacked with
its base 5 cm above the table and top at 12 cm ⇒ `height_cm=12`, `grasp_z=max(12, 9.1)=12`
(tips ≈8.9 cm, inside the object's 5–12 cm span); the withdrawn formula would have given
`height=7 ⇒ grasp_z=7` (tips ≈3.9 cm, below the base, into the support).

**`bottom_cm` estimator and `grasp_z_cm` eligibility (#232, probe-verified).** The round-1
estimator (p5 of visible-surface z, threshold ≤1.0 cm) is withdrawn — it does not measure
support. Root cause, measured on sim frames (author probe, all 7 catalog scenarios × seeds
0/1/2 at var 2, initial captures, 72 objects, oracle masks measuring the *proposed estimator*;
reviewer probe numbers reproduced exactly for `four_object_clutter` s0): from the healthy
primary top-down view, a table-resting cube's visible points are overwhelmingly its top face
plus an upper side-face strip — the bottom edge is occluded by the cube itself and sampled by
almost no pixels — so raw p5(z) sits at 2.03–3.48 cm for that scene (catalog primary raw p5:
median 1.49, max 9.97; 0% ≤1.0 once the §6.2 MAD trim is applied, because MAD≈0 on the dominant
top face collapses the trim to "top face only", trim-p5 median 6.0). The wrist view, seeing side
faces down to the table, reads raw p5 median 0.64 cm. **Replacement estimator (#232, band
direction pinned by #233):** `bottom_cm` = **min over contributing views of the per-view
both-row-ends band p1(z)**, computed on raw
range-valid points (MAD trim applies to xy-centre statistics only, never to z/bottom/top95
percentiles). Exact per-view definition: take the view's raw range-valid points for the object
(mask pixels with finite depth strictly inside (near, far)); let their image-row bbox be
rows `y0..y1` inclusive (row index increases with image `v`, top row 0) with height
`H = y1 − y0 + 1`, and band height `k = max(1, ceil(H/4))`. The two bands are the first `k`
rows (`row < y0 + k`) and the last `k` rows (`row > y1 − k`); when `H < 2k` the bands overlap
and are still computed independently. Each band with at least one valid point contributes
p1(z) (1st percentile of `z_cm = (world_z − table_z)·100`, linear interpolation), an empty
band contributes nothing, and the per-view value is the min over its contributing bands
(equal band values need no tie-break: the min is that value). A view with no valid points
contributes nothing; `bottom_cm` is the min over contributing views, i.e. whichever view/band
saw lowest, and is `None` iff no view contributes a band point (§6.2/§7.1 schema: then
`thickness_cm` is also `None`).

**Why both row ends (#233):** which bbox row end holds the table-contact edge is not a fixed
per-view property. In the primary top-down view it is the camera-facing side face, at the
largest rows for objects on one side of the optical axis and the smallest rows for objects on
the other; in the wrist view it additionally flips with EE pose. Re-measured on the same
72-object catalog probe (7 scenarios × seeds 0/1/2 var2, initial captures, oracle masks): fixed
largest-row band — median 0.31, p95 2.43, **max 3.52, 71/72 ≤3.5** (sole failure
`height_variety` s2 green, by 0.02); fixed smallest-row band — max 5.73, 69/72; fixed per-view
(primary largest / wrist smallest) — max 5.72, 68/72; p1 over all points per view — median
0.15, p95 1.17, max 2.98, 72/72. Both-row-ends-min is chosen over p1-all because the
camera-facing side strip occupies a row-end band regardless of which end it is, whereas p1-all
only reaches the base when that strip is ≥1% of *all* mask points (object-size/view dependent).
Soundness: every valid point of the object sits at or above its true base, so either band's p1
is ≳ base and taking the min of the two cannot manufacture a value below the base (detector-mask
leakage is P1-spike territory, §4; p1 within a band tolerates <1% leaked points). Probe
distributions for the both-row-ends estimator, fused (min primary/wrist): all 72 catalog resting
cubes — median 0.13, p95 1.17, **max 2.68 cm (`dense_cluster` s2 yellow), 72/72 ≤3.5** on the
bottom gate; the 66 wrist-visible subset — median 0.12, p95 0.62, max 2.68; the 6 objects
invisible to the wrist at initial pose pass on primary alone (both-ends band-p1 0.21–1.43).
Discriminating case, pinned in §9: `height_variety` s2 green reads 3.52 under largest-row-only
(wrist largest band) but **0.03** under both-row-ends (wrist smallest band 0.03) — eligible.
A synthetic stacked cube (h5 blue teleported onto h8 green in `four_object_clutter` s0, settled)
reads both-ends fused **9.69 cm** (primary bands 9.69 largest / 13.00 smallest; true base 8.0) —
a 7.0 cm gap above the worst resting case (9.69 − 2.68), so the 3.5 cm threshold below sits
0.82 cm above the worst resting object and 6.19 cm below the stacked cube. (This supersedes the
round-3 draft's unattributed "median 0.17 / p95 0.75 / max 2.89, n=66", which matched no fixed
reading.) Primary-preferred fusion therefore still supplies fused centre/height as before, but
`bottom_cm` is explicitly the min-over-views support estimate, whichever view/band saw lowest.

**Eligibility (geometry-derived, not a label classifier):** `grasp_z_cm` emitted iff
`geometry_valid` AND `visibility="visible"` AND **`bottom_cm` is not `None` and ≤ 3.5** (fused
both-row-ends support estimate: all 72 probed table-resting objects pass from either view —
probe max 2.68 — stacked/supported fail at ≈9.7)
AND `thickness_cm ≥ 2.0` AND `pose_uncertainty_cm ≤ 2.0`; thresholds are settings values.
All other objects (supported/stacked, unknown-thin, uncertain, or support unobserved from every
view) get `None` — the prompt already forbids substituting `height_cm` for `grasp_z_cm`, and P3
grasp candidates are the eventual replacement for the `None` cases. The `None` is never silent:
the receipt shows the falsifying `bottom_cm` value (or `thickness_cm`/`bottom_cm = None` when no
view contributed a band point), so the reason is model-visible and the recovery is a re-observe
from a pose/frame that sees the support — an accepted, recoverable withholding, never a wrong
`grasp_z_cm`. On the probed catalog no resting object is withheld by the bottom gate under this
convention (the threshold-edge case under the rejected largest-row reading, `height_variety` s2
green at 3.52, reads 0.03 here); a future resting object crossing 3.5, or with `bottom_cm=None`,
would be withheld exactly as above. No label list is consulted,
so a novel label never changes whether the recipe is offered. Note the worked example above:
the stacked cube's recipe *arithmetic* (grasp_z=12) is sound, but eligibility correctly withholds
it (`bottom_cm≈9.7 > 3.5`) — arithmetic and eligibility are separate gates (§220 semantics vs
#232 support estimation). Fake-provider tests alone cannot pin this (they set `bottom_cm`
synthetically); the real-frame oracle-provider fixture in §9 Stage A item 5 is the pin.

Numeric values vs max-z v1 on identical clean scenes differ slightly (top95 ≤ max-z); that is an
estimator change, not a semantic one. Consumers that keep working *because semantics are kept*:
intent summary `grasp_z_cm` (same derivation), scripted baseline grasp + placement descents
(`src/backend/roboarm/evaluation.py:102,110`). Fixtures that pin exact heights are re-pinned deliberately in
P2 with the delta quoted (§8.2).

### 7.2 API change

```text
# today:  perceive(frame) -> Observation                       (stateless function)
# v2:     session = PerceptionSession(provider=..., settings)  # one per episode
#         obs = session.perceive(frame, PerceptionQuery(task_text=..., focus=...))
```
`repo` note: the harness already constructs per-episode state around `sim.capture()`; adding a
session object there is a small, contained change. Tests that call `perceive()` directly
(`tests/backend/test_perception.py`, 46 tests) migrate to a session with the `fake`/`oracle` provider —
most existing assertions (geometry semantics, fusion preference, emission floors) carry over
because lifting math is kept (§8.1) with percentile/MAD changes explicitly re-pinned.

### 7.3 Consumers and compatibility

| Consumer | Today | v2 |
|---|---|---|
| Model summary (`intent.py`) | `id=body-N`, `color`, `segmentation_id`, pixel-count confidence | `id=S#`, `label`, `label_score`, uncertainty/visibility (§6.4). `segmentation_id` and palette colour **removed** from the model API. |
| `done` verification (`harness.py:890`) | expects `body-{body_id}` | Model claims `S#`; scoring-side association (§7.3 mechanism below) resolves S#→sim body and verifies placement as today. Unresolvable/ambiguous S# ⇒ rejected claim, episode continues. The association result never enters any model-visible payload. |
| Scripted baseline (`evaluation.py:95`) | matches `segmentation_id == body_id` | Three labelled variants (#226): `scripted-oracle-identity` (current GT-id matching; parity repro only — identity is oracle-assisted, geometry-only delta), `scripted-receipt-identity` (**honest end-to-end**: target S# selected from the receipt alone by task label/colour-attr via the §6.3 resolver; GT association (§7.3) used afterwards *only to score* whether the selected S# is the target body — wrong identity ⇒ episode scored identity-failed, never silently corrected), and `scripted-detector-geometry` (detector geometry with GT identity — labelled geometry-only, kept for isolating lifting error). Reports must state which ran; only receipt-identity may be called detector end-to-end. |
| Run logging | observation payloads with v1 fields | Categories kept (§8.1); payload gains `perception_mode`, per-object V2 fields, detector latency. Old logs remain readable (additive). |
| Evaluation reports / manifest | sim backend+version recorded | Add `perception_mode` (+ detector id when real) alongside simulator metadata (`src/backend/roboarm/backends.py` keys pattern). |
| Direct `perceive()` callers: `src/backend/benchmarks/smoke.py:24`, `src/backend/benchmarks/coppelia_smoke.py:49-56` | Stateless `perceive(sim.capture())`; coppelia_smoke matches estimates by `segmentation_id` | Both migrate to a session with an explicitly pinned provider (P0: `oracle`, preserving today's smoke semantics under CI coverage; coppelia_smoke's body matching moves to the §7.3 scoring association). Neither smoke may silently inherit the P2 detector default. |
| Harness observation payload + console print (`harness.py:481-510`, `:841`) | `_observation_payload` embeds per-view `segmentation_ids`; turn print shows `color id=<seg_id>@…` | Model-visible payload drops `segmentation_ids` (internal/scoring log stream only, §7.3 barrier test); print becomes `S# label@…`. Payload schema otherwise additive. |
| Intent annotated-image plumbing (`intent.py:336-345`, `_png_bytes(frame.rgb)`) | Encodes `frame.rgb` for every sent view | `choose_actions` consumes `ObservationV2.annotated_frames`: clean slots encode `frame.rgb` as today, annotated slots encode the annotated array; `image_refs` hashes must hash the bytes actually sent per slot (existing hash-linking invariant preserved). Clean/annotated slot order declared in `image_order` as today. |
| Tests beyond `test_perception` (`test_simulation`, `test_coppelia_sim`, `test_evaluation_suite` call `perceive()`) | Stateless function | Migrate to a shared session-construction test helper pinned to `fake`/`oracle` per test intent; listed per-phase in §8.2 so no caller is missed at P2's `perceive()` removal. |
| Parity record/replay (`parity.py:396-417` records via `evaluate_scenario`, which today has **no** perception-mode parameter) | Default perception (v1) | Explicit pin threaded as below (§8.3); replay/record both pass `perception_mode="oracle"` regardless of the settings default, preserving `harness.TableSim`/`evaluation.TableSim` patch globals (session construction goes through the existing sim factories, never around them). |

**Scoring-side association mechanism (#221) — owner, thresholds, barrier.** The tracker owns S#
ids; association to sim bodies is owned by a scoring-side function in the harness/verification
layer (new `associate_tracks_to_bodies(scoring_view) -> AssociationResult`, called by
`run_episode` only when scoring a `done` claim, and by evaluation Stage A — never by
`PerceptionSession`, never by `intent`). It consumes the current turn's `ScoringView`
(retained internal masks per track per view + oracle seg + sim object centres) and applies, in
order:

1. **Mask IoU (primary):** per view where both the track mask and a body's oracle-seg mask exist,
   IoU(track, body); a track's score for a body is the area-weighted mean over views. Accept the
   best body iff IoU ≥ 0.30 **and** margin over the second-best body ≥ 0.10.
2. **Centre fallback (box-tier / mask-missing):** accept iff workspace-centre distance to a sim
   body ≤ 3.0 cm **and** strictly nearest by ≥ 2.0 cm. Recorded as `method="centre"` (weaker
   evidence, surfaced in diagnostics counts).
3. **One-to-one:** greedy assignment by descending IoU (then ascending centre distance); a body
   is assigned to at most one track.
4. **Occluded/stale tracks** have no fresh mask ⇒ `unresolved` by construction (the visibility
   gate already forbids `done` for them; association is the second lock).
5. **Ambiguous/unmatched ⇒ `unresolved`:** a `done` claim naming it is rejected with the existing
   feedback channel ("completion claim could not be resolved; re-observe/re-identify"), the
   episode continues within budget — the same failure shape as today's wrong-id rejection
   (`harness.py:891-905`), with no GT detail leaked into the reason.

**GT barrier (the AGENTS.md seam):** `AssociationResult` crosses into episode control as
accept/reject + generic reason only. Internal masks, oracle seg, and body ids must not appear in
`choose_actions` payloads, the model summary, or model-visible log payloads — enforced by a P0/P1
test asserting their absence from the serialised intent payload and `_observation_payload`'s
model-visible portion (the logging payload at `src/backend/roboarm/harness.py:481-510` currently embeds
`segmentation_ids` per view; in v2 that field moves to the internal/scoring log stream only,
§7.3 consumer row updates below). Stage A1 (§9) uses this same function and the same retained
masks — which is what makes IoU matching well-defined. Thresholds (0.30 / 0.10 / 3.0 cm / 2.0 cm)
are settings values, pinned by fake-provider association tests in P0 including the ambiguous,
unmatched, occluded, and two-tracks-one-body cases.

## 8. Migration plan

### 8.1 Keep / delete

**Keep:** `CameraFrame` array contract (`src/backend/roboarm/types.py:59-67`) incl. carrying
`segmentation_ids` for the oracle/scoring side; multi-view estimate-then-fuse structure; unprojection
math; per-frame diagnostic fields (visible_px, bbox, depth fraction, median surface); harness loop,
rejection/recovery, physics verifier; run-logging categories; `grasp_z_for_height` unchanged,
fed by `height_cm` with v1 semantics and gated by the geometry-derived eligibility rule (§7.1;
removal/replacement is a later decision once grasp candidates exist in P3).

**Delete (staged, §8.2):** `COLORS` palette gate and `COLOR_MATCH_MAX_SQDIST` from perception
(`constants.py` keeps the tuples for *sim spawning* — perception must stop importing scene
materials, audit §5); `Color = Literal[4]` as object identity; seg-id grouping as identity;
`body-N`/`segmentation_id` in the model API; coded-handle label mapping as a perception input
(Coppelia `instance_colors` becomes scoring-side only; the `types.py:53-55` palette validation is
relaxed/deprecated); max-z height; pixel-count confidence; scripted-baseline GT-id matching in
any track labelled end-to-end (it survives only in the explicitly-labelled
`scripted-oracle-identity`/`scripted-detector-geometry` variants, §7.3/#226).

### 8.2 Phases (each lands as its own PR through the AGENTS.md review loop)

| Phase | Content | Default changes | Tests/fixtures that pin it | Effort/risk *(estimate)* |
|---|---|---|---|---|
| **P0 — Schema & providers** | `ObjectEstimateV2`/`ObservationV2`, `DetectorProvider` protocol, `fake`+`oracle` providers, `PerceptionSession` skeleton with oracle masks feeding existing lifting (percentile top; MAD trim xy-only + both-row-ends-band fused `bottom_cm` per §7.1/#232/#233); §6.3 resolver v1; §7.3 scoring association function; settings `perception_mode()` resolution + `evaluate_scenario(perception_mode=…)` threading with parity oracle pin (§8.3). v1 path untouched. | None (additive) | New unit tests (fake provider) pinning every §6.2/§6.3 decision rule (#225: MAD=0, <20px trim skip, `centre_source` both branches, held-cube EE-delta id retention, dense-cluster no-switch, `geometry_quality` ordering), resolver grammar, association thresholds incl. ambiguous/unmatched/occluded, the GT-barrier absence test (§7.3), **and the §9 Stage-A item-5 real-frame oracle-provider eligibility fixture (#232/#233: named catalog scenes primary+wrist expected `bottom_cm` ranges/outcomes + stacked-cube ineligible)**; existing 46 perception tests still green on v1. | 3–5 days. Low risk: no behaviour change. |
| **P1 — Detector receipt (opt-in)** | `recorded` provider + real tier (SAM 3 first choice, GDINO+SAM2 fallback) behind settings flag; annotated-frame renderer; intent summary v2 + prompt rewrite; harness done-resolution via scoring-side association; run-logging/manifest fields. Spike gate: detector must pass the §9 numeric threshold table on TinyRenderer/Coppelia frames (or carry recorded owner sign-off for named misses) before P1 merges as *available* (merge behind flag-off is still fine if the spike fails — decision D1; spike report records checkpoint ids/versions + peak VRAM). | `perception_mode` default stays `oracle` until P2 | Recorded-fixture tests (deterministic detector replay); novel-colour/texture/shape probe scenes from the audit (§9) as tests; intent summary snapshot tests. | 1–2 weeks. **Highest risk phase** (sim-render detector quality, checkpoint size/licence, latency). |
| **P2 — Flip default** | Settings default `perception_mode=sam3` (or winning tier); oracle demoted to explicit flag; palette gate deleted; `perceive()` v1 removed **only after** every §7.3 consumer is migrated (smokes, harness payload/print, intent plumbing, `test_simulation`/`test_coppelia_sim`/`test_evaluation_suite` session helper); Coppelia path verified detector-only (its `capture()` already returns pixel-aligned RGB/depth, `coppelia_sim.py:1196-1211` — seg becomes scoring-only; `instance_colors` no longer feeds perception). Parity fixtures: **no regeneration expected** because record/replay pass the explicit oracle pin (§8.3) — regenerated only if the flip PR deliberately changes scripted-baseline inputs, with the diff quoted per AGENTS.md. | Detector default | Full suite + parity gate in oracle-pinned mode; new detector-mode characterisation (recorded, not CI-live). | 2–4 days. Medium risk: prompt behaviour shift for live model. |
| **P3 — Query tools & parts (K1-faithful)** | Intra-turn tools: `find_regions`, `inspect_region`, `measure_depth(point)`, optional grasp-point/part queries (RoboPoint-class or SAM part prompts); model may query before acting. Requires harness/intent loop change (multi-step per turn) — separate design review. | Opt-in per episode config | Fake-provider tool-loop tests; recorded tool traces. | 1–2 weeks. Medium-high risk: turn-budget/latency model changes. |
| **P4 — Evaluation campaign** | §9 metrics at scale + paired live A/B (oracle vs detector, same seeds/models), cost/success reporting. | — | Campaign artifacts, not CI. | 3–5 days + live-model cost. |

### 8.3 Parity & Coppelia impact (checked in this pass)

- **Parity fixtures** (`tests/backend/fixtures/parity/*.json`, PR #75 Coppelia merge lineage): traces record
  *actions and sim object states* keyed by sim `object_id` (`src/backend/roboarm/parity.py:33-34,641-673`), not
  perception estimates. The coupling is indirect, through the scripted baseline's `perceive()` call
  (`src/backend/roboarm/evaluation.py:94-95`). **Pin mechanics (#227)** — selection is settings-resolved with an
  explicit override, mirroring `sim_backend`: `settings.perception_mode()` resolves
  `ROBOARM_PERCEPTION_MODE` at call time (default `oracle` until P2, detector tier after);
  `evaluate_scenario(..., perception_mode=None)` gains the parameter (None ⇒ settings resolution)
  and threads it to its session construction; `parity.record_trace` (via
  `parity.py:396-417`'s `evaluate_scenario` call) and `test_parity` record/replay both pass
  `perception_mode="oracle"` **explicitly**, so fixtures are invariant under the P2 default flip.
  The pin must thread through the existing `sim_factory` seam so `harness.TableSim` /
  `evaluation.TableSim` patch globals keep working (AGENTS.md). Detector-mode parity is a separate,
  recorded characterisation, never the CI gate. If a flip PR ever needs regeneration, AGENTS.md
  rules apply (`--variation-cm 2`, quote the diff).
- **Coppelia (PR #75):** `CoppeliaTableSim.capture()` returns the same `CameraFrame` contract
  (RGB + metric depth + coded-handle seg, wrist as auxiliary). Perception v2 consumes only
  rgb/depth/`CameraInfo` from it — backend-neutral by construction (R9), with per-backend detector
  scores reported separately (§4 caveat). The coded-handle pass keeps serving scoring/parity.

## 9. Evaluation plan for perception itself

**Stage A — no live LLM (CI-shaped, deterministic):**
1. *Detection/grounding vs oracle (scoring-side):* on the seven catalog scenarios + audit probe
   scenes (novel colours, two-tone, sphere, touching pairs), match detector regions to oracle
   bodies by mask IoU (scoring uses GT; perception never does). Report recall/precision per slice,
   centre error (cm), top-height error, identity switches/episode.
2. *Noise robustness:* injected depth noise σ ∈ {0, 0.5, 1, 2} cm on recorded frames — top95 must
   degrade gracefully where max-z failed (audit §3.5 numbers are the acceptance bar).
3. *Referring expressions:* synthetic scenes ("mug behind the book" analogues with cubes/meshes)
   scored by calling `PerceptionSession.resolve` (§6.3) directly — no LLM — against the S# ground
   truth from scoring-side association; mis-resolution (wrong id) and unresolved are reported
   separately (gate in the §9 threshold table).
4. *Recorded replay:* `recorded` provider fixtures pin end-to-end receipt JSON.
5. *Support/eligibility real-frame fixture (#232/#233, oracle provider, P0):* initial captures
   pinned per object under the §7.1 both-row-ends band definition (a largest-row-only
   implementation must fail this fixture) — `four_object_clutter` s0/var2 (all 4 eligible; fused
   `bottom_cm` ≤0.5 expected, probe: blue 0.01 / red 0.06 / green 0.23 / yellow 0.23, primary
   both-ends band-p1 2.50/0.41/3.47/2.11 — primary alone would fail the old ≤1.0 gate for
   blue/green/yellow, which is the regression this pins against); `tall_and_short` s0/var2 (3/3
   eligible; fused probe green 0.13 / yellow 0.04 / blue 0.14); `dense_cluster` s2/var2 yellow
   (worst resting case under both-row-ends: fused 2.68, still ≤3.5 eligible);
   `height_variety` s2/var2 green (band-direction discriminator: fused both-ends 0.03 eligible,
   while its wrist largest-row band alone is 3.52 — would fail ≤3.5 by 0.02);
   `edge_to_edge` s0/var2 red+green (primary-only, wrist-invisible: band-p1 1.43/0.37 eligible
   from primary alone); and the stacked synthetic (`four_object_clutter` s0 with blue teleported
   onto green + settled: blue `bottom_cm` ≈9.7 ⇒ **not** eligible, green/red/yellow eligible).
   Expected ranges are asserted with ±1.0 cm tolerance in the fixture; eligibility outcomes
   asserted exactly. Detector-tier fixtures mirror the same scenes at the P1 spike.

**P1 spike gate — numeric thresholds (#223).** The spike (real detector tier on captured sim
frames, local GPU, no model calls) passes iff **all** rows pass; any miss may still proceed only
with explicit owner sign-off recorded in the spike report naming the missed row — the gate is the
table, sign-off is the recorded exception, never an implicit pass. The spike report must record
candidate checkpoint ids/versions (and available integrity hashes), peak VRAM, and per-backend
(PyBullet/Coppelia) splits.

| Metric (Stage-A slices) | Pass threshold |
|---|---|
| Recall, catalog scenes (objects ≥5 cm, ≥100 oracle-visible px) | ≥ 0.90 |
| Recall, audit probe slices (novel colour / two-tone / sphere / touching) | ≥ 0.80 per slice |
| Precision (after §6.2 arm/table suppression), catalog + probes | ≥ 0.85 |
| Centre error | median ≤ 1.0 cm, p90 ≤ 2.5 cm |
| Top-height error, clean depth | median ≤ 0.7 cm, p90 ≤ 1.5 cm |
| Top-height error, injected σ=1 cm depth noise | p90 ≤ 2.5 cm (v1 max-z probe failed at 8.39 cm on a 5 cm cube) |
| Identity switches | 0 in ≥ 80% of episodes; no episode > 2 |
| Referring-expression resolver (Stage A3 grammar set) | ≥ 0.90 resolved-correct; 0 silently-wrong (unresolved is allowed, mis-resolution is not) |
| Detector latency, frame pair on RTX 5080 | p95 ≤ 2.0 s (§6.6) |
| Peak VRAM (checkpoint + runtime) | ≤ 12 GiB target on the 16 GiB card (busy-machine headroom, §5); spike reports the number either way |

**Stage B — scripted agent (deterministic, no LLM cost):** receipt-identity scripted baseline
(§7.3/#226: target selected from the receipt by label, GT association used only to score identity
correctness) on catalog seeds; success + identity-error rate vs the oracle-identity baseline.

**Stage C — live agent (paired, costly, last):** same seeds/models, `perception_mode ∈ {oracle,
detector}` arms; report success with denominators, turns, wall time, detector latency share, and
`perception_mode` in every artifact. No ranking claims from single episodes (AGENTS.md/PRIOR_ART).

Novel-object/texture/shape slices need scene content the current sims lack (only `COLORS` boxes,
`src/backend/roboarm/sim.py` `_make_box`; Coppelia cuboids). Stage A probes can recolour/reshape spawned
bodies in tests (audit-probe style); richer assets (meshes/textures) are a separate sim-content
decision (D8), not a perception prerequisite.

## 10. Risks

| Risk | Impact | Mitigation in design |
|---|---|---|
| Detectors fail on flat TinyRenderer RGB (photo-trained models) | P1 spike fails; v2a undemonstratable on PyBullet | Spike gate before flip; recorded/oracle tiers keep suite green; textured assets + Coppelia scores as alternate evidence; never silently fall back to oracle inside a "detector" run (§6.1 rule c). |
| Checkpoint size/licence/VRAM unknown (SAM 3 / GDINO) | Cannot default, or licence forbids use | *Verify at spike* — nothing asserted here; tiered fallback (OWLv2/YOLO-World) if primary is unusable. |
| Hallucinated detection → bad `grasp_z`/done | False grasps, false completions | `geometry_valid`+visibility gates in harness code (not prompt-only); `grasp_z_cm=None` whenever the §7.1 geometry eligibility rule fails (incl. supported/thin/uncertain objects); done requires fresh visible S# resolved scoring-side (§7.3). |
| GPU nondeterminism breaks replay | Flaky characterisation | CI never runs real detectors; recorded fixtures pin behaviour; live runs log detector id + latency. |
| 27 GiB-resident machine: local detector OOM/slowdown | Demo stalls | Latency budget §6.6 with tier-down path; detector runs once per turn, not per retry. |
| Coverage floor (85%, CI) pressured by untestable real-provider code | Red CI | Real providers lazy/thin; all shared logic covered via fake/recorded/oracle (§6.1). If needed, `# pragma: no cover` on the thin adapter with justification in that PR — owner-visible decision, not silent. |
| Prompt regression on live model at flip | Success drop worse than perception gain | P2 flip gated on Stage-B/C evidence; prompt diff reviewed as its own change. |

## 11. Open decisions for the owner

Recommendations are the design's; each is yours to override.

- **D1 — Detector tier.** *Recommend:* spike SAM 3 first (K1-proven interface); fallback
  Grounding DINO + SAM 2; OWLv2/YOLO-World only as fast tier. Decision needed after spike reports
  size/licence/VRAM/recall-on-renders (all currently unverified).
- **D2 — RGB-only detection + depth lifting** *(recommended)* vs depth-estimation reliance when
  depth is invalid/absent. Sim backends both give metric depth; Depth Anything V2 is the named
  fallback for a future RGB-only real camera, never trusted metrically without calibration.
- **D3 — Oracle mode retention.** *Recommend:* retain as explicitly-flagged `perception_mode=
  "oracle"` for parity repro/scoring/demo, stamped in every artifact; never the silent default
  after P2. (If you want it deleted outright, P2 grows: parity repro loses its pin.)
- **D4 — Identity persistence across occlusion.** *Recommend:* retain occluded tracks for the
  episode (age + uncertainty grow; >3 unseen turns ⇒ `stale`, still listed, never graspable).
  Alternative: expire after N turns (configurable either way).
- **D5 — Annotated-image budget.** *Recommend:* 3 images/turn default (clean primary, annotated
  primary, clean wrist). 4 (both annotated) costs vision tokens every turn; P3 query tools
  can request annotated wrist on demand.
- **D6 — Intra-turn query tools now or in P3?** *Recommend:* P3. v2a's proactive
  receipt fits the existing harness loop with no loop redesign; K1-faithful querying is the
  follow-up once receipts prove out.
- **D7 — Parts & grasp candidates scope.** *Recommend:* defer (no GraspGen-class proposer, no
  part segmentation in v2a); `yaw`/size/`unknown` cover the intelligence tasks in §2. Part-prompted
  masks are the cheapest P3 addition.
- **D8 — Scene content for genuine tasks.** Perception v2 can detect novel objects, but current
  sims only spawn palette boxes. *Recommend:* test-probe scenes (recolour/shape) for Stage A now;
  mesh/texture asset work as its own proposal tied to scenario design.
- **D9 — Track id style.** `S1…` (K1 convention, recommended) vs `obj-1`. Cosmetic; affects
  prompt text and log greppability only.

## 12. References (only sources fetched in this pass)

**Primary / adjacent systems**
- Li et al., *Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation* (2026), arXiv:2609.29389 — <https://arxiv.org/abs/2609.29389>, <https://arxiv.org/html/2609.29389v2>
- Qu et al., *RoboHarness: Minimal Coding Harness, General Robot Agents* (2026), arXiv:2610.14018 — <https://arxiv.org/abs/2610.14018>, <https://arxiv.org/html/2610.14018v3> (same-named, distinct from the Huang et al. paper K1 cites; see §3.2)
- Jinbang Huang et al., *RoboHarness: Memory-Driven Orchestration of Heterogeneous Robot Policies for Long-Horizon Planning* (2026), arXiv:2607.18060 — <https://arxiv.org/abs/2607.18060> (the RoboHarness cited by K1 §2)
- Liang et al., *Code as Policies: Language Model Programs for Embodied Control* (2023), arXiv:2209.07753 — <https://arxiv.org/abs/2209.07753>
- Liu et al., *MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting* (2024), arXiv:2403.03174 — <https://arxiv.org/abs/2403.03174>
- Huang et al., *VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models* (2023), arXiv:2307.05973 — <https://arxiv.org/abs/2307.05973>
- Huang et al., *Inner Monologue: Embodied Reasoning through Planning with Language Models* (2022/23), arXiv:2207.05608 — <https://arxiv.org/abs/2207.05608>

**Perception components**
- Carion et al., *SAM 3: Segment Anything with Concepts* (2025/26), arXiv:2511.16719 — <https://arxiv.org/abs/2511.16719>
- Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection* (2023/24), arXiv:2303.05499 — <https://arxiv.org/abs/2303.05499>
- Ravi et al., *SAM 2: Segment Anything in Images and Videos* (2024), arXiv:2408.00714 — <https://arxiv.org/abs/2408.00714>
- Minderer et al., *Scaling Open-Vocabulary Object Detection* (OWLv2) (2023/24), arXiv:2306.09683 — <https://arxiv.org/abs/2306.09683>
- Cheng et al., *YOLO-World: Real-Time Open-Vocabulary Object Detection* (2024), arXiv:2401.17270 — <https://arxiv.org/abs/2401.17270>
- Yuan et al., *RoboPoint: A Vision-Language Model for Spatial Affordance Prediction for Robotics* (2024), arXiv:2406.10721 — <https://arxiv.org/abs/2406.10721>
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box* (2022), arXiv:2110.06864 — <https://arxiv.org/abs/2110.06864>
- Yang et al., *Depth Anything V2* (2024), arXiv:2406.09414 — <https://arxiv.org/abs/2406.09414>

**Local (in-repo)**
- Perception audit, 2027-01-02: `artifacts/perception-audit-2027-01-02/REPORT.md` (gitignored)
- `docs/VISION_OCCLUSION_ARCHITECTURE.md`, `docs/PRIOR_ART_LEARNINGS.md`
- Code at `00692b2`: `roboarm/{perception,types,camera,intent,harness,evaluation,constants,settings,backends,coppelia_sim}.py`, `.github/workflows/ci.yml`
