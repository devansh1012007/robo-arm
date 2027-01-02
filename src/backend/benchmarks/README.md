# Benchmark harness references and RoboArm bridges

This area records local schema bridges and findings from inspecting three
upstream manipulation benchmark checkouts. Their source may be kept locally
under `src/backend/benchmarks/upstream/` for development and review; that directory is
git-ignored (`.gitignore:46`) and absent on a fresh clone — no RoboArm code,
test, or smoke check depends on it. We did not install or execute their simulator stacks, and did not
download benchmark datasets, checkpoints, or additional task assets.

| Suite | Inspected checkout | Harness interface and useful lesson | Limit here |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e`; repository code MIT | MuJoCo/robosuite task suites, RGB observations, 7D actions. Its evaluator repeats fixed initial states and computes an explicit task success rate; see `libero/lifelong/metric.py` and `evaluate.py`. This informed repeated seeded trials and per-task denominators in our native evaluation. | Task success is defined by each task's `_check_success`; it cannot be represented by our generic placement-goal claim. Assets and action conventions differ. |
| [CALVIN](https://github.com/mees/calvin) | `fa03f01`; MIT | PyBullet scenes, camera streams, language-conditioned task chains with a per-subtask rollout budget and task oracle; see `calvin_models/calvin_agent/evaluation/evaluate_policy.py` and `evaluation/utils.py`. This informed reporting per-task and chain metrics separately. | Uses different environments, task oracles, state, and 7D pose/gripper actions. Our bridge does not implement its controller or task oracle. |
| [ManiSkill](https://github.com/mani-skill/ManiSkill) | `62ff3a5`; Apache-2.0 | SAPIEN task environments use selected observation/control modes, explicit success/failure state, distinct termination/truncation, and structured episode statistics; see `mani_skill/envs/template.py` and `mani_skill/utils/wrappers/gymnasium.py`. This informed explicit stage outcomes and termination fields. | Full SAPIEN runtime, robot controllers, assets, and task definitions remain separate. Our helper is not a Gymnasium or ManiSkill environment. |

The checkout license files apply to their respective repositories; asset and
dataset terms may differ. These links and API notes are not bundled copies.
The `adapters.py` module provides schema-shaped camera handoff and bounded
Cartesian/gripper helpers only. `WorkspaceTransform` supports origin and scale,
not axis rotation. Pose orientation is discarded by the absolute-xyz helper,
and gripper polarity requires calibration. RoboArm lacks benchmark-specific
proprioception, controllers, tasks, and oracles, so these helpers do not claim
benchmark-native equivalence or official scores.

## What we adopted in the native harness

- Repeated seeded trials now report success rate with an explicit episode
  denominator per task and overall, while retaining each failed episode.
- Scripted trials preserve each executed action and simulator acceptance/detail
  in a replayable event trace. The report can persist episode outcomes and
  traces as JSON with `--json-output`.
- Native task results keep grasp, release, placement, termination, and failure
  detail separate. CALVIN-style chain metrics are not reported because RoboArm
  currently resets between native scenario episodes and has no task oracle.
- Model completion is checked against simulator state. Like the benchmark
  oracles, this is independent of the model's `done` token, though our model
  still supplies the target coordinate and free-form goal interpretation is
  not independently verified.
- Action adapters remain small schema examples. Full benchmark execution needs
  each benchmark's own task environment, action controller, and success logic.

## Native scripted evaluation

Run repeated native scripted evaluations without model inference:

```sh
python -m benchmarks.evaluation --repeats 5 --seed-start 20 --variation-cm 2 \
  --json-output native-eval.json
```

This evaluates each selected scenario once per seed, keeps failed episodes in
the denominator, and saves the exact action events for later replay or review.
It does not produce a LIBERO, CALVIN, or ManiSkill benchmark score.

## Adapter smoke check

From the repository root, run:

```sh
python -m benchmarks.smoke
```

With RoboArm's declared dependencies installed, this captures the actual
PyBullet camera and checks that all three adapters preserve the RGB-D image
and segmentation array shapes. It also checks the pure action mapping helpers.
The smoke check does not load or execute any upstream benchmark package.

Upstream checkouts under `src/backend/benchmarks/upstream/` are git-ignored and are not
present on a fresh clone or worktree (present only where a developer has
cloned them locally). Follow each upstream repository's installation
instructions only in a separate environment if you need to run its official
suite. RoboArm's tests and smoke check do not import those packages or
initialize their simulator stacks.
