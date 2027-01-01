# Live Benchmark Failure Analysis

## Run and outcome

Run `20261231T070005Z-ae6f4c5c` evaluated `muse-ember-1.1` with RGB plus the sensor summary, on all seven RoboArm scenarios with three seeds each (21 episodes, 12-turn limit). The harness verified 3/21 placements. That rate is a screening result, not a useful model ranking: most episodes terminated on provider transport failure before the agent could finish.

| Terminal outcome | Episodes | What happened |
| --- | ---: | --- |
| Verified placement | 3 | `two_object_sort`, `tall_and_short`, and `height_variety`: one seed succeeded in each. |
| Read timeout after retries | 12 | Final model request failed after three attempts. These episodes had 48 accepted simulator actions combined before termination. |
| DNS resolution failure after retries | 2 | Provider hostname resolution failed; 8 accepted actions combined across these episodes. |
| IK position error | 3 | All three `edge_to_edge` seeds produced an end-effector error above the 2 cm acceptance threshold (2.3, 4.4, and 4.7 cm). |
| Empty grasp | 1 | `height_variety`, seed 1: the gripper closed without contacting an object. |

There were 106 model-request events and 153 HTTP attempts: 47 retries. Thirty requests were retried; 16 eventually returned a usable response and 14 exhausted all attempts. Attempt telemetry recorded 56 read timeouts and 5 DNS failures. Across all episodes the harness accepted 85 simulator actions. Median request latency was 8.9 s, p95 was 61.9 s; mean episode wall time was 95.3 s. Raw event traces and seeded observations are in the ignored artifact directory `artifacts/live-evaluation/full-suite/20261231T070005Z-ae6f4c5c/`.

The distinction matters: 3/21 is the end-to-end system success rate under this provider and timeout policy. It does not isolate model capability. Timeout-terminated episodes are censored by infrastructure, while `edge_to_edge` and the empty grasp are simulator/action failures. The artifacts show no malformed-action termination in this run.

## Changes supported by the evidence

1. **Measure transport separately.** Keep task success as the primary end-to-end metric, but publish request completion, exhausted-request count, attempt errors, and simulator progress beside it. Preserve transport failures in the episode denominator; do not silently retry an entire failed episode into a success.
2. **Run a timeout-policy comparison before interpreting the model score.** Sixteen requests returned successfully only after a 20-second attempt timed out and a retry succeeded. Test a longer per-attempt deadline (for example, 40 seconds) on the same fixed seeds and report the first run separately from the retry-policy run. This is supported by recovery traces; it is not proof that every exhausted timeout would recover.
3. **Preflight DNS and endpoint reachability.** Two whole episodes ended in repeated name-resolution errors. Resolve and probe the provider before paying for simulator rollouts; if preflight fails, stop the campaign and report infrastructure unavailable rather than producing a mostly censored score.
4. **Keep the edge-reach failures visible and address the controller.** The repeated 2 cm IK-threshold misses on all `edge_to_edge` seeds point to a consistent reachability/controller issue. Add a workspace feasibility check or improve the IK/waypoint controller, then rerun the same seeds. Do not weaken the success oracle to make the score rise.
5. **Add a recovery path for empty grasps.** In the run analysed above, the single no-contact close was recorded as an empty-grasp terminal outcome (see table). **Implemented since:** the simulator rejects a no-contact close with an explicit grasp-failed result, and the harness feeds that rejection back, forces a single-action next turn, and replans within the turn budget — the episode now ends on turn-budget exhaustion, not on the first empty grasp. The original miss and the final verifier result are both preserved, as recommended.

## Reproduction

```sh
.venv/bin/python -m benchmarks.live_evaluation --include-muse \
  --seed-start 0 --variation-cm 2 --max-turns 12 \
  --artifact-root artifacts/live-evaluation
```

The saved run above used the same full seven-scenario, three-seed matrix with seed start 0. Compare future protocol changes on this fixed matrix and keep the old artifacts for auditability.

## Follow-up

The timeout policy has since been recalibrated in `roboarm/settings.py`: 60-second per-attempt timeout, three attempts retained, jittered exponential backoff (1 s base doubling to an 8 s cap), nominal worst case about 183 s per turn, overridable via `ROBOARM_MODEL_*` environment variables. The 60-second value is a judgment above the 40-second comparison suggested in recommendation 2, motivated by the 16 requests that recovered only after a timed-out attempt and the 56 recorded read timeouts. It is not derived from the p95 above: that 61.9 s figure is per-request latency spanning retries and backoff (the old ceiling was 3×20 + 0.5 + 1.0 = 61.5 s, and 14 of 106 requests exhausted all attempts), and no per-attempt timings were recorded in that run. This implements the longer-deadline arm of recommendation 2; a live re-run on the same fixed seeds is still required to measure its effect, and the policy change alone is not evidence of improvement.
