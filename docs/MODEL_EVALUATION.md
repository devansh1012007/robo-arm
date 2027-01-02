# RoboArm model evaluation

## What the fast evaluation does

`python -m benchmarks.evaluation` runs the scripted six-action baseline. It
does not call an LLM. Its short runtime is expected; those results measure the
camera/perception/simulation path and the scripted controller, not model
reasoning, multimodal perception, or inference latency. Its JSON output is
useful for baseline diagnostics only.

## Live model protocol

Live comparisons use the same scenario, seed, task, variation, action budget,
and simulator success oracle for each model. Each episode resets to the same
seeded scene. The oracle uses the scenario's fixed target object and goal
coordinate, then checks actual Bullet position, release, table support, and
stationarity. A model's `done` response or claimed goal cannot set the oracle.

The full live suite runs all seven native scenarios over three paired seeds
(21 episodes per image-capable model) with at most 12 policy turns per episode.
Use repeated `--scenario` arguments and `--repeats` for a smaller diagnostic
pilot. A call limit is reported as truncation/failure; transport retries are
recorded separately and do not increase the policy's action budget. Connection,
read-timeout, rate-limit, and selected server failures get three bounded
attempts (percentile-based escalating per-attempt timeouts by default,
overridable via the `ROBOARM_MODEL_*` environment variables in
`src/backend/roboarm/settings.py`) with
jittered exponential backoff; every attempt and retry count is preserved.

VLA evaluation requires RGB image input. On 2026-12-31 the public free catalog
listed `beam-contributor` and `iceman-contributor-free`; both are text-only and
are excluded from capability runs. Minimal requests confirmed they can return
actions from structured sensor summaries, but those requests are not VLA
evidence. No free image-capable candidate was listed. `muse-ember-1.1` accepts
images and was used for the image-only pilot; it is not part of the free model
set and may use paid allowance. All VLA result rows must include RGB input.

Do not use `beam-contributor-free`: it was not in the catalog and returned
HTTP 400 (“model is not included in OpenCode Go”). Older `beam-free` references
are not a current catalog entry; use a model ID returned by live discovery.

The public model catalog is metadata, not proof that a particular account can
use a model. The runner discovers public metadata without credentials and
records inference failures. A successful probe establishes that the tested
credential could obtain an action response at that time, not that the model
will complete a task. Check the catalog and account access before a large
campaign. The catalog endpoint is
[`GET /inference/go/v1/models`](https://opencode.ai/inference/go/v1/models); its
metadata includes model IDs, modality, cost, and Go availability.

### Measures to report

- Primary: terminal task success rate with episode count and task-wise rates.
- Stage progress: target object grasped, released, at the scenario goal, and
  stable on the table.
- Failures: invalid response, unreachable motion, empty grasp, wrong target,
  wrong goal, timeout/action budget, provider error, and other termination.
- Inference: calls per episode, retries, HTTP status, provider usage when
  supplied, per-request latency, episode wall time, and latency percentiles.
- Secondary task-quality measure: fraction of action budget used and final
  object-to-goal distance. Never rank by speed alone.
- Uncertainty: report per-task counts and confidence intervals when the seed
  bank is large enough. Use paired seed/task comparisons between models.

Keep environment, prompt, model ID, image input, action limit, timeout, retry
policy, seeds, and simulator version fixed and recorded.

Run the full seven-scenario, three-seed image-conditioned suite:

```sh
.venv/bin/python -m benchmarks.live_evaluation --include-muse \
  --seed-start 20 --variation-cm 2 --max-turns 12 \
  --artifact-root artifacts/live-evaluation
```

For a shorter diagnostic pilot, pass two scenarios and two seeds explicitly.
Default (catalog-discovered) enrollment is capped by `--max-models`
(default 3): a larger default enrollment fails before any episode or
artifact is created unless `--yes` acknowledges the estimate or
`--max-models` is raised; explicit `--model` selections are unaffected and
enrollment is never silently truncated. After catalog/model validation
passes, the runner prints a pre-run estimate (episodes, policy calls,
transport attempts, and the nominal worst-case time from the resolved
model-request policy, excluding sim overhead) and each candidate's stored
input/output prices verbatim — no fabricated dollar total, and the paid
Muse allowance token cost is flagged as unknown. Infrastructure-unavailable,
empty-catalog, and explicit-model validation failures exit before any
estimate prints, while a cap-gate failure prints the estimate before
exiting.
The runner prints the episode count and policy-call upper bound before running,
then per-scenario successes/denominators, Wilson 95% intervals, request count,
retry count, accepted actions, and mean episode time. Each episode has a JSONL
detail row with its error class and raw error text; `summary.json` and
`result.json` preserve the structured measurements. Three seeds per task are
still a screening run, not enough to claim a close model winner.

### Saved episode artifacts

Each live run should have a timestamped directory and one manifest plus one
episode record per model/task/seed. Store:

- run configuration, UTC start, Git commit, Python/dependency versions,
  endpoint hostname, model ID, task, seed, scenario, variation, prompt version,
  call/action budget, and input modality;
- each observation as a compressed `.npz` bundle (`turn-NNN-<stage>.npz`:
  `rgb` uint8, `depth_m` float32, `segmentation_ids` int32, plus
  `auxiliary_<i>_*` equivalents for wrist views) with a sibling
  `<stem>.json` sensor summary (open the array with
  `numpy.load(path)["rgb"]`);
- sensor summary and exact system/user text sent, excluding credentials,
  authorization/session headers, and image base64 (the RGB/depth/segmentation
  arrays are stored in the `.npz` bundle, not as base64 or PNG);
- raw model text, parsed action, request status, attempts, latency, and provider
  usage if returned;
- simulator action result and IK error, plus final independent oracle checks;
- error/termination reason and episode wall time.

This is the live-benchmark layout written by `EpisodeArtifacts`
(`src/backend/benchmarks/live_evaluation.py`). It is distinct from single CLI `--model`
runs, whose run logger (`src/backend/roboarm/run_logging/`) additionally writes per-view
PNGs under `images/` alongside `sensors/*.npz` (see `README.md` §Run logs and
artifacts); the live matrix's default runner passes no `artifact_dir` to
`run_episode`, so campaigns get the `.npz`+JSON layout above only.

Input/output artifacts can contain prompts and provider responses. Keep them
local and do not commit them. These trials use synthetic scenes and should not
include personal data.

### Simulator / engine version dimension

Every result row and manifest must carry the simulator, its version, the
physics engine, and the remote API client version (none for PyBullet), next to
the oracle and schema versions; these fields arrived with the backend wiring
(PR #5, PR #7): every manifest and report records `sim_backend`,
`simulator_version`, `physics_engine` and `remote_api_version` next to the
Python, numpy and pybullet versions under `versions`; `simulator_version` is
the installed pybullet version on the default path and the application version
(for example `4.10.0 rev0`) on CoppeliaSim, and `null` only in the static
metadata that contacts no application. The 2026-12-31 baseline below is
PyBullet 3.2.7 with Bullet. CoppeliaSim runs (4.10.0 rev0 with MuJoCo 3.2.6 or
Bullet) are a separate baseline and must not be ranked against it without the
parity caveat. The methodology is in
[`SIM_BACKEND_COMPARISON.md`](SIM_BACKEND_COMPARISON.md); setup is in
[`COPPELIASIM_SETUP.md`](COPPELIASIM_SETUP.md).

## 2026-12-31 image-conditioned full-suite results (20 s/attempt policy)

This section is historical, not a current-policy score: no full-suite
results under the current percentile-based per-attempt policy exist yet, and a
live re-run is required to produce them. See
[failure analysis](BENCHMARK_FAILURE_ANALYSIS.md).

Run completed on 2026-12-31 with run ID `20261231T070005Z-ae6f4c5c`. It used `muse-ember-1.1`, RGB plus the metric sensor summary, seeds 0–2, 2 cm variation, and a 12-turn cap. All seven RoboArm scenarios were run once per seed (21 episodes), with a 20-second per-attempt timeout, three attempts, and exponential backoff. The fixed physics oracle determined success.

| Overall | Verified success | 95% Wilson interval | Model requests | Transport retries | Accepted actions | Mean episode time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1, RGB + sensor summary | 3/21 (14.3%) | 5.0–34.6% | 106 | 47 | 85 | 95.3 s |

| Scenario | Verified success | 95% Wilson interval | Requests | Retries | Accepted actions | Mean episode time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `two_object_sort` | 1/3 (33.3%) | 6.1–79.2% | 16 | 5 | 13 | 79.9 s |
| `four_object_clutter` | 0/3 (0%) | 0–56.2% | 20 | 9 | 17 | 120.6 s |
| `tall_and_short` | 1/3 (33.3%) | 6.1–79.2% | 14 | 11 | 11 | 133.5 s |
| `occluded_pair` | 0/3 (0%) | 0–56.2% | 13 | 6 | 10 | 88.3 s |
| `edge_to_edge` | 0/3 (0%) | 0–56.2% | 6 | 1 | 3 | 21.8 s |
| `dense_cluster` | 0/3 (0%) | 0–56.2% | 21 | 10 | 18 | 134.2 s |
| `height_variety` | 1/3 (33.3%) | 6.1–79.2% | 16 | 5 | 13 | 89.0 s |

This is a screening result, not a model ranking: each task has only three seeds, and the model is the sole eligible image-capable candidate found in the current OpenCode Go catalog. The failure causes are material to interpretation: 12 episodes ended on model read timeout, two on DNS lookup failure, three on IK error above the simulator's 2 cm acceptance bound, and one on a missed grasp. Three episodes passed the placement oracle. The retry layer did recover from transient request failures in some episodes; 47 extra transport attempts were recorded across 106 model requests. See [failure analysis](BENCHMARK_FAILURE_ANALYSIS.md) for the action items derived from the event traces.

**Oracle-change note (#23):** the 3/21 above was scored with the pre-#23 harness oracle (upright-centre-z on-table check, instant velocity snapshot). RoboArm now uses one shared placement oracle with `strict` (3 cm, harness) and `catalog` (5 cm, scripted baseline) levels differing only in tolerance; both measure released / AABB on-table / stationary after a 120-step settle. Pre-change catalog scores used a 5 cm XY-only rule. Success rates are not directly comparable across oracle versions or across levels — re-run the campaign (and `benchmarks.evaluation --repeats 5` for the catalog) to refresh baselines under the current oracle before drawing comparisons. Old raw distances in recorded traces remain re-thresholdable for XY, but old traces lack on-table/stationary components and cannot be retroactively rescored.

Artifacts are local at `artifacts/live-evaluation/full-suite/20261231T070005Z-ae6f4c5c/` and remain git-ignored. `summary.json` contains the aggregate counts; each episode's `events.jsonl` preserves model attempts, action results, and its terminal error. These are RoboArm task scores, not official LIBERO, CALVIN, or SIMPLER results.

The earlier two-episode Muse pilot and text-only probes are superseded for reporting by this full RGB-in run. Text-only models remain excluded from VLA capability scores.

## Benchmark lessons and sources

- [LIBERO](https://arxiv.org/abs/2306.03310) uses task-specific success checks
  and repeated initial states. RoboArm adopts paired seeded trials and explicit
  success denominators, but does not claim LIBERO compatibility.
- [CALVIN](https://arxiv.org/abs/2112.03227) measures language-conditioned
  multi-task chains and reports chain-length success with a task oracle. RoboArm
  has no chain oracle yet; each scenario starts a new episode.
- [ManiSkill evaluation guidance](https://maniskill.readthedocs.io/en/latest/user_guide/learning_from_demos/setup.html)
  separates task success, episode termination, and rollout statistics. RoboArm
  similarly keeps stage results and termination cause separate.
- [OpenCode Go model catalog](https://opencode.ai/inference/go/v1/models) is the
  runtime source for model ID, modality, cost, and plan metadata.
- [OpenCode Go model and data-use information](https://opencode.ai/docs/console/go)
  lists Beam Contributor as free and documents the Contributor model training
  terms and Go allowance behavior.
