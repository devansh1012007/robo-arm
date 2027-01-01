# Harness maturity assessment

Assessment of the baseline at commit `661049b`, before adding the expanded scenario suite and benchmark adapters. The follow-up immediately below summarises the current code; the sections after it reproduce the baseline assessment under a superseded banner.

## Follow-up after the harness and evaluation upgrades

The baseline ratings below (from `## Summary judgment` onward) describe commit `661049b`. The current code addresses several listed gaps:

- Each request includes up to six recent action/result summaries. This is bounded continuity, not semantic compaction or durable session history; the Go session header remains separate from the local transcript.
- Transient network failures, HTTP 429, and selected 5xx responses receive up to two retries (three attempts) with jittered exponential backoff; each attempt times out after 60 seconds (per socket operation). The loop reports phase timings, and benchmark runners persist structured traces.
- The prompt can return a completion claim naming an object and goal. `roboarm/verification.py` checks release, placement distance, table support, and motion against physics state. The model supplies the goal coordinate, so arbitrary natural-language task compliance is not independently established.
- Move results include measured end-effector position error and reject misses above 2 cm. Empty gripper closes are reported as failures.
- The native scripted catalog now has seven deterministic scenes and per-stage outcomes. On seed 4 with 2 cm variation, the scripted baseline succeeds on 6/7; `height_variety` currently reveals a placed-stage failure (grasped and released, but placed=False). (Re-verified 2027-01-01 at master `e223c0c`, `benchmarks.evaluation --repeats 1 --seed-start 4 --variation-cm 2`: 6/7, sole failure `height_variety`. At `38b0e16` the same run was 5/7, with `tall_and_short` and `edge_to_edge` IK reach errors.) This is a useful diagnostic, not evidence of model performance.

Repeated native seeded evaluation now reports per-task and overall success rates with explicit denominators. Scripted episodes retain replayable action events, and the benchmark report CLI can persist them to JSON. These changes improve observability and reject several false successes, but they do not establish robust VLA capability: a live-model evaluation has run (3/21) but under the superseded 2026-12-31 timeout policy (see `docs/MODEL_EVALUATION.md`) and not yet under the current 60 s × 3 policy, and there is still no collision/path scoring, semantic history compaction, or independently verified interpretation of free-form task goals. The upstream checkouts have now been inspected. Their full runtimes and task oracles use distinct environments and controllers, so the existing image/action bridges remain schema helpers rather than official benchmark integrations.

---
## Baseline assessment at `661049b` — superseded (historical)

> Everything from `## Summary judgment` to the end of this file is the
> assessment as written at commit `661049b`, retained unchanged as dated
> evidence of why the harness was upgraded. Its ratings, “45-second / no
> retry” line, and improvement list describe that commit — present-tense
> “current” below means *at `661049b`* — and are superseded by the follow-up
> above. Do not cite the baseline ratings as current capability.

## Summary judgment (baseline at `661049b` — superseded)

This is a useful simulator/perception/action plumbing demo. The virtual camera produces RGB, metric depth, and segmentation from a 3D scene, and the model sees a fresh image and sensor summary before choosing a bounded move or gripper action. The evidence does not yet support dependable autonomous manipulation: the only end-to-end task evidence is scripted, and a live model's decision quality has not been measured.

| Area | Rating | Evidence |
|---|---:|---|
| Observation and sensor plumbing | 3/5 | `roboarm/camera.py` renders RGB, depth, and IDs. `roboarm/perception.py` unprojects those buffers. The model request includes an image and derived measurements. |
| Task/action interface | 2/5 | `roboarm/intent.py` accepts one bounded Cartesian move, gripper state, or `done`. There are no explicit recovery, wait, inspect, or task-phase tools. |
| Prompt quality | 2/5 | The prompt is short and clear about one action, sensor-derived coordinates, bounds, and JSON. It does not define sequencing, uncertainty handling, or an enforceable success criterion. |
| Conversation continuity | 1/5 | Each call sends only a system message and the current task/image/summary. There is no local transcript or compaction. A stable Go session header does not itself add previous messages to the request. |
| Execution validation | 2/5 | JSON shape and workspace bounds are checked. The simulator does not reject an unreachable IK result based on measured end-effector error, and the harness does not verify a model-declared completion. |
| Evaluation evidence | 2/5 | Tests exercise real simulated rendering, localization, joint movement, and a scripted contact-conditioned transfer. Model request shape is mocked; live-model task success and generalization are unmeasured. |

## What capability to expect (baseline at `661049b` — superseded)

Expect a good demonstration of the data path and occasional success on a simple task with known objects, fixed camera geometry, and a clear destination. Do not yet expect reliable behavior on arbitrary language, clutter, occlusion, failed grasps, recovery, or long-horizon tasks. A 24-turn cap with a 45-second synchronous model timeout also leaves a large worst-case runtime and no retry policy.

The strongest current evidence is that a scripted action sequence can use the rendered sensor outputs and simulated contact to move an object. It is not evidence that the model will independently choose a successful sequence consistently.

## Highest-value improvements (baseline at `661049b` — superseded)

1. Verify completion in code using object location and gripper/held state. Treat `done` as a claim to check, not proof of success.
2. Validate IK by checking the resulting end-effector pose and report unreachable targets. Add collision/path checks and make empty grasps explicit failures.
3. Keep a compact action/observation transcript in each request, or document and test a persistent conversation protocol. The session header alone is not conversation memory.
4. Add bounded retry/recovery rules for transient API failures, malformed actions, missed grasps, and post-action mismatches.
5. Record structured turn traces and timings for perception, inference, and simulation, then measure success across randomized task suites.
6. Tighten the prompt around safe staging and uncertainty while keeping all actual guards in executable code.

## Evidence locations (baseline at `661049b` — superseded)

- Request construction and output parsing: `roboarm/intent.py`
- Camera buffers and camera metadata: `roboarm/camera.py`
- Perception estimates: `roboarm/perception.py`
- Physics, IK, gripper, and contact: `roboarm/sim.py`
- Turn cap and observation/action loop: `roboarm/cli.py` (loop owner at baseline; since moved to `roboarm/harness.run_episode`, which `cli.py` now delegates to)
- Baseline integration tests: `tests/test_simulation.py`
