# Converted Agentic Probes

These small probes route benchmark-shaped task instructions through RoboArm's
LLM action loop and physics oracle. The upstream VLA policy code under
`src/backend/benchmarks/upstream/` is preserved unchanged and is not imported. The task
prompts, robot, scene assets, and success predicates are translated to RoboArm;
these runs are not official LIBERO, CALVIN, or SIMPLER scores.

All VLA evaluations require RGB image input; text-only models and sensor-only
ablation runs are excluded from capability rankings. Each episode records observations, model requests, simulator actions, and a
`golden.json` with the expected RoboArm outcome. The golden is a task-level
oracle contract, not an expected exact model action sequence. Unsupported
articulated, multi-object, or long-horizon source tasks are rejected explicitly.

Run one live episode from the repository root (model calls need an OpenCode Go
credential in `.env`):

```sh
.venv/bin/python -m benchmarks.converted.libero_agentic --case object_alphabet_soup_basket --max-turns 12
.venv/bin/python -m benchmarks.converted.calvin_agentic --case lift_blue_block_table --max-turns 12
.venv/bin/python -m benchmarks.converted.simpler_agentic --case google_robot_pick_coke_can --max-turns 12
```

Run offline adapter checks without credentials:

```sh
.venv/bin/python -m unittest tests.backend.test_converted_libero tests.backend.test_converted_calvin tests.backend.test_converted_simpler -v
```

## Initial Live Smoke Results

| Probe | Model | Outcome | Request detail |
| --- | --- | --- | --- |
| LIBERO-shaped basket task (pre image-only rule) | `beam-contributor` | Excluded | Historical text-only smoke; 7 valid actions, then request timeout |
| CALVIN blue-block lift adapted to place (pre image-only rule) | `beam-contributor` | Excluded | Historical text-only smoke; 6 accepted actions, then request timeout |
| SIMPLER can-pick task adapted to cube place (pre image-only rule) | `beam-contributor` | Excluded | Historical text-only smoke; 7 accepted actions, then request timeout |

No image-capable free model was returned by the latest OpenCode Go catalog
check. The current eligible run uses Muse Ember 1.1, which is not free.

These episodes confirm the request, parsing, action, and artifact path. They do
not show task completion. The longer live results and artifacts are documented
in `libero_agentic_smoke_report.md`, with raw episode files under ignored
`artifacts/`.
