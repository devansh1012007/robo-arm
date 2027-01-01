# Benchmark harness comparison

> **Status: superseded as a current-status source — originally written 2026-12-30 (`e2642c2`), updated 2027-01-01 against master `e223c0c`.** The canonical, current record of inspected upstream checkouts and of what RoboArm adopted from them is [`benchmarks/README.md`](../benchmarks/README.md). This review is retained as the historical pre-checkout comparison and priority rationale; its baseline sentences have been corrected inline (two cameras, persisted traces, inspected checkouts, grasp/placement predicates), but readers should not cite it for current benchmark status without checking `benchmarks/README.md`.

This review compares RoboArm with public harness documentation/source for LIBERO, CALVIN, and ManiSkill. When it was first written, no upstream checkout could be obtained in the sandbox (network and escalated clone attempts both failed), so its initial upstream findings relied on the linked public pages. The three upstream repositories have since been inspected locally at LIBERO `8f1084e`, CALVIN `fa03f01`, and ManiSkill `62ff3a5` (kept under `benchmarks/upstream/`, git-ignored; not installed or executed, and no datasets, checkpoints, or task assets were downloaded) — see `benchmarks/README.md` for the inspected-checkout record. Findings below about upstream internals should be read with that later inspection in mind.

## RoboArm baseline

RoboArm has a compact native contract: two rendered RGB-D/segmentation cameras — a fixed eye-to-hand camera and a gripper-mounted wrist camera, captured together with the wrist frame returned as an auxiliary frame (`TableSim.capture()`) — estimates derived by perception, and bounded absolute Cartesian moves or discrete gripper commands. Its offline catalog evaluator runs a scripted pick/place sequence, scores final placement with the catalog level of the shared placement oracle (5 cm XY tolerance plus released, on-table, and stationary after a settle), and reports grasp state separately. Scripted episodes now retain a replayable per-action trace (`TaskOutcome.trace` of `ActionEvent`s from `evaluate_scenario()`), which the repeated-evaluation CLI can persist with `--json-output` (`benchmarks/evaluation.py`); model episodes additionally persist run artifacts via `roboarm/run_logging/` and live-benchmark episodes via `benchmarks/live_evaluation.py`'s `EpisodeArtifacts` (`result.json`/`events.jsonl`). On predicates: `evaluate_placement()` in `roboarm/scenarios.py` was formerly distance-only at `38b0e16`; it is now the catalog placement oracle (released, on-table, and stationary after a settle, with final position within 5 cm) and does not itself require the grasped/terminated episode flags, but catalog `TaskOutcome.success` in `roboarm/evaluation.py` additionally requires the target to have been grasped, released, and placed within tolerance and the episode to have terminated — placement success and episode success are not the same predicate.

The benchmark bridges currently expose familiar-looking image wrappers and map a few Cartesian/gripper commands. They are schema shims, not benchmark compatibility: they omit benchmark-native robot state, controllers, reset/task initialization, action semantics, and task success predicates. Their smoke test checks shape and mapping consistency only; it cannot establish benchmark policy compatibility or reproduce an official score.

## Findings

| Benchmark | Patterns worth learning from | Current RoboArm gap | Assessment |
|---|---|---|---|
| LIBERO | Task definitions, initialized task states, offscreen image observations, bounded evaluation rollouts, and success-rate scoring. | The matching `agentview_image` key is only a naming bridge. RoboArm lacks LIBERO robot state, task setup, controller semantics, 7D action handling, and LIBERO's task success predicate; a native wrist camera now exists, but it does not supply LIBERO robot state or task setup. | Useful language/task evaluation reference. Not an executable adapter yet. |
| CALVIN | `reset()` per sequence and `step(obs, goal)` task interface for long-horizon language-conditioned sequences. Static/gripper RGB and depth, proprioception, scene state, and orientation plus gripper actions are part of its protocol. | RoboArm has two cameras (fixed + wrist auxiliary view), but no proprioception or task oracle, no orientation action, no sequence runner, and only a caller-calibrated XYZ map. The bridge must reject unsupported dimensions rather than silently discard them. | Best first integration candidate because RoboArm also uses PyBullet. This is a development-priority judgment, not compatibility evidence. |
| ManiSkill | Dictionary observations, selectable per-sensor camera data, controller-specific action spaces, task metadata, and explicit success/failure state. | The local `sensor_data.base_camera` wrapper is illustrative, not a guaranteed environment schema. RoboArm lacks controller/action-space compatibility, robot state, and ManiSkill task evaluation. | Strong reference for sensor and controller contracts; integrating its SAPIEN runtime is a larger step. |

## Lessons to apply

1. Label observation channels with their camera frame, units, image convention, timestamp, and source. Keep segmentation IDs distinct from semantic object labels.
2. Include robot/proprioception and controller state when exposing a benchmark-like observation. Mark any omitted benchmark fields explicitly.
3. Make action mappings explicit and reject unsupported orientation or controller fields. Avoid silently dropping dimensions.
4. Keep rollout initialization, seeds, step limits, traces, and scoring predicates explicit. Report placement, grasp, release, and termination as separate outcomes.
5. Call local adapters “schema bridges” until they run an upstream task and match its task protocol. Never present their output as an official benchmark score.

## Suggested order

Start with one CALVIN-style task contract as a design exercise, because its high-level task loop is close to RoboArm's PyBullet setup. An actual CALVIN integration still needs task assets beyond the inspected source checkout (`fa03f01`, see `benchmarks/README.md`), explicit coordinate/action conversion, reset semantics, relevant observation fields, and a RoboArm-specific score. A result from the local simulator would not count as a CALVIN score unless its official environment and evaluation protocol were executed.

## Public references

- [LIBERO task renderer](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/benchmark_scripts/render_single_task.py) and [evaluator](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/lifelong/evaluate.py)
- [CALVIN protocol](https://github.com/mees/calvin/blob/main/README.md) and [dataset observation/action schema](https://github.com/mees/calvin/blob/main/dataset/README.md)
- [ManiSkill observation modes](https://github.com/mani-skill/ManiSkill/blob/main/docs/source/user_guide/concepts/observation.md) and [controllers](https://github.com/mani-skill/ManiSkill/blob/main/docs/source/user_guide/concepts/controllers.md)
