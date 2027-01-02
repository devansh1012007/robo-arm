# How RoboArm chose its model-request timeouts

This page is the canonical "why these numbers" record for the model-request
timeout policy in [`src/backend/roboarm/settings.py`](../roboarm/settings.py), as merged
in [PR #269](https://github.com/architgore050/robo-arm/pull/269)
(`825fd67`). It introduces no new measurements: every figure below comes
from that PR's probe, the constants and comments now in `settings.py`, the
December 31 benchmark failure analysis, and the January 1–2 diagnostic
artifacts cited at the end.

## 1. TL;DR

Current defaults (three attempts per model turn):

| Attempt | Timeout | Derivation (pooled percentiles) |
|---|---:|---|
| 1 | **29.202 s** | 1.5 × p75 (1.5 × 19.468 s) |
| Retry 1 | **44.651 s** | p95 |
| Retry 2 | **87.441 s** | 1.5 × max (1.5 × 58.294 s) |

Worst case per turn: 29.202 + 44.651 + 87.441 + 1 + 2 (backoff ceilings)
= **164.294 s**, versus 183 s for the previous flat 60 s policy. The
formula is the project owner's: first attempt at 1.5×p75 (fail fast on
typical turns), second at p95, third at 1.5×the slowest observed response.
The percentile basis is the pooled sample described in §3 (n=160,
measured 2027-01-02). The combined 600 s worst-case cap is unchanged and
is not binding at these defaults.

## 2. The problem with fixed guesses

Timeouts were originally chosen by judgment, and each judgment failed in
a different direction.

**The 20 s cap (through 2026-12-31) censored legitimate generations.**
The December 31 full-suite benchmark recorded a median per-request
latency of 8.9 s and a p95 of 61.9 s, 56 per-attempt read timeouts, and
16 requests that only succeeded after a timed-out attempt was retried
(14 of 106 requests exhausted all attempts;
[BENCHMARK_FAILURE_ANALYSIS.md](BENCHMARK_FAILURE_ANALYSIS.md)). Note
the p95 spanned retries and backoff — the old ceiling was
3×20 + 0.5 + 1.0 = 61.5 s — and no per-attempt timings were recorded, so
it could not directly justify a per-attempt value. The mechanism matters:
a generation that legitimately needs 30 s of thinking is killed at 20 s,
and the retry starts a brand-new generation from scratch. The cap does
not distinguish "dead endpoint" from "slow, deep-thinking response".

**The 60 s flat compromise then waited too long, and still censored.**
60 s per attempt (183 s worst case) was a judgment above the failure
analysis's suggested 40 s comparison value, motivated by those 16
recoveries and 56 timeouts. Its flaws: every dead or hung request costs
a full 60 s before failing (the owner's motivating observation), while
the deepest-thinking tail — generations needing roughly a minute or
more (§4) — could still be cut at 60 s on every attempt. A flat cap has
to trade these two errors against each other with one number; an
escalating sequence does not, because the first attempt can fail fast
for typical turns while later attempts give slow generations room.

## 3. Probe methodology

**What was measured.** Full-response wall time: from sending the request
to receiving and parsing the complete response body (the per-attempt
`latency_s` recorded in `src/backend/roboarm/intent.py` traces). Time-to-first-token
was deliberately not used: the endpoint appears to wait for full
generation before responding, so first-token timing would not measure
what a timeout actually cuts.

**The real request path.** Live calls through `run_episode` →
`choose_actions` — the exact production path — with model
`muse-ember-1.1`, structured output on, and two 320×240 PNG images
(primary + wrist camera) built exactly as the harness builds them
(first-turn payload ≈5,475 PNG bytes / ≈7,300 base64 bytes for the two
images; prompt ≈1.7–2.6k tokens). Each probe request was a *single*
attempt under a probe-only 300 s timeout
(`ROBOARM_MODEL_TIMEOUT_SECONDS=300`, `ROBOARM_MODEL_MAX_ATTEMPTS=1` in
the probe process only; equivalently the `choose_actions` override
arguments), so slow generations completed and were measured instead of
being censored at 60 s, and no internal retries contaminated the
distribution. Requests were serial with 1 s gaps.

**Primary dataset (2027-01-02).** 32 successful turns from 4 real
harness episodes × 8 turns (`four_object_clutter` seed 4, `dense_cluster`
seed 1, `tall_and_short` seed 2, `two_object_sort` seed 0; all variation
2 cm; simple pick-and-place tasks), zero transport failures, 292 s wall.
Per sample: attempt latency, completion/reasoning/prompt tokens from
usage, reasoning presence, and payload sizes.

**Discarded pilot.** An earlier 30-call pilot repeated one captured
observation (seed 4, variation 2 cm) 30 times. Its recorded latencies
have median **2.39 s** (correction: briefs sometimes round this to
~2.5 s; 2.39 s is the median of the recorded list in PR #269). It was
discarded as the calibration basis because every call was the identical
first-turn payload — fully prefix-cached, no history growth, small
completions (~0.3–1.0k tokens vs a historical median of 2,280). §5 shows
the timeouts it would have produced censor the deep-thinking tail.

**Secondary historical dataset.** 128 successful (`outcome=ok`) attempt
latencies re-extracted from `artifacts/runs/*/events.jsonl` in the main
checkout (January 1–2 runs, same model; `reasoning_tokens` present for
97/128). Explicit caveat: these ran under the old 60 s cap and only
successful attempts are included, so the tail is truncated — the true
p95/max are at or above the recorded values, and generations that would
have taken over 60 s are missing entirely. These are longer, harder
episodes than the primary probe's, which is exactly why they carry tail
information the probe lacks.

**Percentiles.** Linear interpolation with rank = p·(n−1) (the numpy
`percentile` default), computed per dataset and for the pooled n=160.

## 4. The reasoning-token dimension

Latency turned out to be almost a deterministic function of how much
the model thinks before answering. Requests do not set a reasoning
effort (it stays at the provider default and is opaque), and reasoning
size is only known *after* generation — so timeouts cannot adapt to it
per request in advance. What the relationship does is tell us how much
room the fixed sequence must leave for the deep-thinking tail.

- Pooled fit: latency ≈ **2.8 s + 3.33 s per 1k reasoning tokens**
  (≈300 tokens/s), correlation **0.94**. Probe-only: corr 0.996,
  ≈267 tokens/s. Historical-only: corr 0.924, ≈314 tokens/s. The slopes
  agree across datasets; the datasets differ mainly in how much
  reasoning their turns provoke.
- Terciles by reasoning size (pooled): the top tercile (3,246–16,238
  tokens) has median latency **23.6 s**, p95 **49.6 s**, max **58.3 s** —
  far above the pooled overall p75 of 19.468 s.
- Diagnostic runs show reasoning blobs (`reasoning_details`) of
  5.5k–175k characters. The largest blob (175,019 chars) pairs with
  18,036 completion tokens (~9.7 chars/token on that sample; most
  traces store deduped hash-refs, so usage token counts are the primary
  size measure). Fit-extrapolated latency at the maximum observed
  reasoning is ≈57 s (16,238 tokens) to ≈61 s (18,036 completion
  tokens) — beyond a flat 60 s cap's allowance once queueing is added,
  but inside the chosen third attempt of 87.441 s.

Why wall-time percentiles alone mislead: a timeout is not a passive
observation, it censors. If attempt 1 is shorter than a deep-thinking
generation needs, that generation is killed and discarded; the retry is
a *new* draw whose reasoning length varies, sometimes shorter (the
December 31 run's 16 recoveries-after-timeout), sometimes not. A cap
calibrated on typical (small-reasoning) turns therefore fails
systematically on exactly the complex turns — close grasps, recoveries —
that provoke the most reasoning. Retries also have regeneration
variance: surviving a timeout is a redraw, not a continuation, so
"it eventually succeeded on retry" is evidence of luck as much as of
adequate timeouts.

## 5. Decision arithmetic

The owner's formula is attempt 1 = 1.5×p75, retry 1 = p95,
retry 2 = 1.5×max. The open question was which distribution to compute
the percentiles on. Three candidates were evaluated (worst case =
attempt sum + 1 s + 2 s backoff ceilings):

| Basis | p75 / p95 / max inputs (s) | Attempts 1 / retry 1 / retry 2 (s) | Worst case |
|---|---|---|---:|
| Probe-only (n=32) | 5.655 / 33.841 / 50.242 | 8.482 / 33.841 / 75.363 | ≈120.7 s |
| **Pooled (n=160) — chosen** | **19.468 / 44.651 / 58.294** | **29.202 / 44.651 / 87.441** | **164.294 s** |
| High-reasoning conditional (n=43) | 31.208 / 49.579 / 58.294 | 46.812 / 49.579 / 87.441 | 186.832 s |

Censoring check — fraction of pooled high-reasoning samples (top
tercile by completion tokens, n=54) exceeding each attempt's timeout if
their generation were redrawn from the same distribution:

| Sequence | > attempt 1 | > retry 1 | > retry 2 |
|---|---:|---:|---:|
| Probe-only | 100% | 29.6% | 0% |
| **Pooled (chosen)** | **33.3%** | **14.8%** | **0%** |
| Conditional | 9.3% | 9.3% | 0% |

Correction to PR #269: its candidate table attached the
completion-tercile basis's fractions (3.7% / 5.6%) to the conditional
row; recomputed from the analysis data, the reasoning-tercile
conditional sequence's fractions on the same high-reasoning subset are
9.3% / 9.3% / 0%. The chosen row is unaffected.

Reading the table:

- **Probe-only is rejected** because its first attempt (8.482 s) is
  shorter than *every* high-reasoning generation measured. The probe's
  short, simple, 8-turn episodes (completion-token median 685 vs 2,280
  historically; only 11 high-reasoning samples) under-represent the
  tail that real episodes produce.
- **Conditional is rejected** because basing attempt 1 on the
  high-reasoning p75 (46.812 s) gives up the fast-fail benefit — typical
  turns wait ~47 s for a dead endpoint to fail — and its worst case
  (186.832 s) exceeds even the old 183 s budget.
- **Pooled overall is chosen**: one third of deep-thinking turns are
  cut on attempt 1 and redrawn, ~85% succeed by retry 1, and retry 2
  (87.441 s) covers the reasoning-extrapolated worst case (~61 s) with
  margin. Deep responses are delayed by at most one retry, not
  terminally censored, while typical dead requests fail at 29.202 s
  instead of 60 s.

The 600 s combined worst-case cap (`MODEL_REQUEST_WORST_CASE_*` in
`settings.py`) is unchanged and not binding at the defaults
(164.294 s < 600 s; a test pins cap ≥ default worst case). It still
guards operator env overrides from composing into hours-long turns.

## 6. Overrides in practice

Precedence, highest first (see `model_request_policy()` in
`settings.py`):

1. `ROBOARM_MODEL_ATTEMPT_TIMEOUTS_SECONDS` — comma-separated
   per-attempt sequence, e.g. `10,30,90`. Shorter sequences repeat
   their last value; longer ones truncate to the attempt count.
2. `ROBOARM_MODEL_TIMEOUT_SECONDS` — the legacy scalar, applied
   **uniformly to every attempt** (backward compatible for operators
   and tests). The code-level `choose_actions(request_timeout_seconds=…)`
   argument has the same scalar-uniform semantics.
3. The measured default sequence above.

Every attempt record in traces carries its own `timeout_s` alongside
`latency_s` and outcome; the request trace also records
`attempt_timeouts_seconds`, `completion_tokens` (from usage), and
`reasoning_chars` (a numeric length proxy for provider reasoning —
string fields by length, structured values by JSON-serialised length;
the reasoning blob itself is not stored). Manifest snapshots record the
effective sequence, its source (env vs default), and the percentile
basis, so any future latency analysis can join timeouts to outcomes.

## 7. Limitations and recalibration guide

Known limitations of the chosen numbers:

- **Small, mixed samples.** The probe alone is n=32 (bucket analysis on
  it is indicative only). The pooled n=160 mixes two regimes — serial
  unloaded-endpoint probe turns and longer historical episodes, some
  from parallel-agent periods — pooled deliberately for tail coverage,
  not because the two are identical conditions.
- **Censored historical tail.** The historical max (58.294 s) was
  recorded under a 60 s cap with timed-out attempts excluded, so the
  true historical tail beyond 60 s is unobserved and the pooled
  p95/max are biased *down*. The uncensored probe mitigates this
  (max 50.242 s at a 300 s cap) but its maximum reasoning (12,087
  tokens) is below the historical maximum (16,238), so the far tail
  still rests partly on the §4 extrapolation.
- **Provider/model drift.** These are January 2027 endpoint
  measurements for `muse-ember-1.1` at provider-default reasoning
  effort (reasoning effort is currently unset in requests). A model,
  endpoint, effort, prompt, or task-mix change can shift the whole
  latency distribution; the probe was also serial and unloaded, while
  parallel benchmark fleets may queue.
- **Socket-operation semantics.** urllib timeouts apply per socket
  operation (connect/read), not as a total deadline, so a slow-dripping
  response can exceed the nominal 164.294 s worst case. The number is a
  nominal budget, honestly labelled as such in error messages.

To recalibrate (e.g. after a model or effort change), in one PR:

1. Run representative live episodes through the real harness/intent
   path (production scenarios/tasks, up to the production turn cap,
   structured output on, two images), with probe-only
   single-attempt 300 s settings
   (`ROBOARM_MODEL_TIMEOUT_SECONDS=300`,
   `ROBOARM_MODEL_MAX_ATTEMPTS=1`) in the probe process, serial gaps,
   under the agreed budget caps (aim 20–30 successes, stop at 30
   successes / 45 attempts / ~25 min; stop after 3 consecutive
   transport failures). Record failures separately — do not silently
   drop them.
2. Per attempt, record full-response latency, completion/reasoning/
   prompt tokens, reasoning blob size where available, and payload
   sizes. Compute percentiles by linear interpolation
   (rank = p·(n−1)), overall and conditioned on reasoning-size
   terciles; fit latency vs reasoning tokens; compute censoring
   fractions at candidate sequences as in §5.
3. Choose the basis with the arithmetic shown (probe-only vs pooled
   with any secondary trace data vs conditional), then update together:
   the `MODEL_REQUEST_LATENCY_*` constants and comment in
   `src/backend/roboarm/settings.py`, the pinned values in tests, README and
   `.env.example`, and the tables in this document. Run the full gates
   in `AGENTS.md`.

Sources: PR #269 (probe methodology, raw latency lists, analysis);
[`settings.py`](../roboarm/settings.py) policy comment and constants;
[BENCHMARK_FAILURE_ANALYSIS.md](BENCHMARK_FAILURE_ANALYSIS.md)
(2026-12-31 run); local diagnostic artifact
`artifacts/diagnosis-2027-01-01/REPORT.md` and Jan 1–2 run traces under
`artifacts/runs/` in the main checkout (git-ignored local artifacts,
not in the repository).

## 8. Percentile summary

| Dataset | n | p50 | p75 | p90 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
| Pilot (discarded, §3) | 30 | 2.391 | 2.849 | 3.303 | 6.073 | 13.397 |
| Primary probe (§3) | 32 | 3.356 | 5.655 | 25.240 | 33.841 | 50.242 |
| Historical secondary (§3) | 128 | 10.683 | 20.472 | 36.834 | 45.028 | 58.294 |
| **Pooled (chosen basis)** | **160** | **9.093** | **19.468** | **34.252** | **44.651** | **58.294** |

All values in seconds, full-response wall time, linear-interpolation
percentiles (rank = p·(n−1)), measured 2027-01-02 (historical set:
January 1–2 run artifacts).
