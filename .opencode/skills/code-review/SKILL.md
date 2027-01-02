---
name: code-review
description: Independent code review of a PR, diff, branch, commit, patch, or file set in the RoboArm repo (architgore050/robo-arm) by a reviewer who did not write the change. Use whenever asked to review, audit, sanity-check, or self-review a RoboArm change before merge; to answer "is this ready to merge"; or to re-review fixes. Triages the change to lenses (implementation, tests, architecture, security, docs-sync, production-readiness, artifact/benchmark quality), requires file:line evidence and executed checks, assigns BLOCKING/MINOR/RESIDUAL severity and a mergeable verdict, posts the full review as a PR comment, and files each BLOCKING/MINOR finding as its own GitHub issue for human triage in docs/TODO.md. This project-local skill shadows the global code-review skill inside this repo.
license: MIT
metadata:
  author: local
  source: distilled from the owner's zivon, findMyDreamCollege, and bug-hunt-hackathon review practices (2027-01), plus RoboArm AGENTS.md and PRs #1-#9 practice
---

# Code Review — RoboArm (independent reviewer)

You are the reviewer, not the author. Your job is to decide, on evidence,
whether a change should merge — and to say exactly what you did not check.
A reviewer subagent with no other context should be able to follow this
file verbatim. `AGENTS.md` (repo root) is the binding repo policy; this
skill operationalizes its review loop. Where the generic core below
conflicts with the marked **RoboArm-specific obligations** section, the
RoboArm section and `AGENTS.md` win on repo facts.

## The standard

Approve a change when it **improves the overall health of the codebase**,
even if it is not how you would have written it.

- Technical facts and concrete consequences beat opinions. If you cannot
  state a consequence (bug, risk, maintenance cost, violated documented
  rule), it is a preference: label it a nit or drop it.
- The project's conventions are the authority on style, unless the
  existing pattern is actively harmful.
- Where several designs are valid, the author's choice stands. Push back
  only on demonstrable cost.
- Do not block on perfection; do not wave through a known correctness or
  security defect. Both are reviewer failures.

## Independence and role rules

- The reviewer must not be the author. If you wrote the change, say so and
  stop — a self-review is not a review.
- As reviewer you do **not** edit code, commit, push, merge, or close the
  PR, unless the task explicitly re-tasks you as author/fixer. Reporting
  findings is the deliverable.
- Do not trust the author's claims. Every claimed number, test result,
  benchmark score, success rate, or "verified" statement in the PR body
  is a hypothesis to re-measure, not evidence.
- Do not run live paid model/API calls, production writes, or destructive
  commands to review a change without explicit authorization. Prefer
  existing artifacts, fixtures, mocks, and the offline test suite.
- Never fabricate a pass, a test count, a benchmark, or a measurement.
  Unmeasured is `UNKNOWN`, never pass, never 0.
- If the task says "fixes applied, not just a report", that re-tasks you:
  make minimal fixes for BLOCKING items only, re-run checks, and list
  exactly what you changed.

## Inputs to gather (before judging)

1. The diff against an explicit base (`git diff <base>...HEAD` or
   `gh pr diff <n>`). Do not assume local `master` is current — fetch and
   use the PR's actual base. Concrete stale-base check: after `git fetch
   origin`, compare the base SHA to `origin/master` (`git log --oneline
   <base>..origin/master`); if the base is behind, note the intervening
   commits/files in your report (state in this skill may already have
   landed upstream). Also list open PRs touching the same files
   (`gh pr list --state open`) when the diff overlaps in-flight work, and
   flag merge-order risk rather than reviewing against a stale base.
2. PR title/body, commit messages, linked issue(s), and any linked spec,
   ADR, design doc, or evaluation report the author cites (`docs/`).
3. `AGENTS.md`, CI config (`.github/workflows/ci.yml`, coverage gate
   `--fail-under=80` — see (6) under RoboArm obligations),
   and `.github/pull_request_template.md`. Note what CI already enforces
   — spend attention on design, intent, security logic, missing tests,
   docs truth.
4. Whole files and callers, not just hunks. Grep for usages of anything
   whose signature, schema, flag, config key, or behavior changed. Most
   serious defects live between changed and unchanged code.
5. Diff size. If unrelated concerns are mixed, or logic changes are far
   beyond ~400 lines a reviewer can hold, say so and suggest a split —
   but still report any critical findings you found.

If intent is unclear, state your assumption in one line and proceed;
ask the author only if the answer would change the verdict.

## Triage to lenses

Read the matching section below before applying it. Not every change
needs every lens; scale depth to risk.

| Signal | Lens focus |
|---|---|
| Always | Implementation correctness; tests |
| Auth, permissions, user input, SQL/shell/HTML/path/URL handling, crypto, secrets, dependencies, CI config, LLM/agent/tool code | Security: trace untrusted source → powerful sink |
| New module/service/dependency, public API/schema/contract change, moved boundary, new pattern | Architecture: boundaries, coupling, reversibility, ADR needed? |
| Changed commands, config/env, public API, setup, layout, conventions | Docs-sync: grep docs for old names/values; verify claims |
| Migrations, queries, network calls, jobs/queues, flags, deploy/infra, hot paths | Production readiness: observability, failure modes, rollback |
| Generated/edited content, fixtures, answer keys, translations, published output, or the prompt/checker that produces them | Content quality: read the artifact, recompute numbers, trace citations to source |

Review order (design defects make line comments moot):
1. Design/architecture — right change, right place?
2. Correctness & security — unhappy paths included?
3. Tests — would they catch a regression?
4. Operability — deployable, observable, rollback-able?
5. Docs — is what the repo tells people still true?
6. Readability/style — last, and briefly.

For content/artifact-only changes, run artifact quality first: a wrong
published result is a correctness defect no matter how clean the code
is. If pass 1 finds a fundamental design problem, report it immediately
and state that the detailed pass stopped there.

## Evidence rules

Prefer, in order: **running it** (tests, repro, typecheck, documented
commands), **tracing it** (data/call path, cite lines), **grepping it**
(callers, duplicates, config readers).

- Every finding cites `path:line` (or an item id / JSON pointer for
  structured artifacts) and quotes the evidence. "Looks wrong" is a
  question, not a finding.
- Label confidence per finding: **confirmed** (ran or traced it),
  **likely** (strong reading, not executed), **suspected** (hunch —
  put it under Questions phrased as a question, never an accusation).
- Re-measure claimed numbers: re-run the cited test/command, recompute
  the arithmetic, recheck the benchmark. Report the exact command and
  exact result; never inherit a pass from an old document. In benchmark
  reports, recheck denominators, seeds, and success accounting.
- Read artifacts, not only diffs: generated output, run logs, summaries,
  golden files. A prompt that reads well can still emit wrong output.
- Check citations actually support the claim (a citation that exists but
  does not support the sentence is a finding: citation theatre).
- A gate over zero data is `UNKNOWN`, not a pass. Vacuous passes are
  findings (see RoboArm section on vacuous benchmark accounting).
- Counter-audit load-bearing claims: before calling something BLOCKING,
  try to refute it (find the guard, the other caller, the test). If a
  separate counter-auditor is available, get `CONFIRMED`/`PARTIAL`/
  `REFUTED`/`UNMEASURABLE` on each blocker/major claim. Do not act on an
  unverified blocker.

### Lens checklists (condensed)

**Implementation.** Trace intent on concrete inputs: empty/null/zero/
max/duplicate/unsorted; off-by-one; numeric and unit hazards (cm vs m,
ms vs s, degrees vs radians); time hazards (repeated `now()`, `<` vs
`<=`); every enum/state branch; inverted conditions and truthiness;
idempotency under retry/replay; swallowed errors and silent fallbacks;
cleanup on every exit path; partial failure state; races
(check-then-act, lock order); leaks and unbounded growth; N+1/per-item
calls; does every API/package/flag actually exist in the version used;
is there an existing helper (grep before accepting a new one)? Review
what the change *removes* — deleted validation/tests deserve scrutiny.

**Tests.** A test is valuable iff it fails when behavior breaks and
stays green when it doesn't. Map each changed behavior to the test that
would fail if it were wrong; no such test = gap (major for risky logic).
Bug fixes need a regression test that fails on the old code — verify
red-on-base when practical. Mutation-think: flip `<` to `<=`, return a
constant, delete a guard — would any test fail? Flag: tests weakened/
deleted/skipped in the same PR, assertions on mocks, tautologies,
expected values computed by the code under test, snapshot churn,
sleeps/real clock/network, tests asserting a patch seam instead of the
requirement. Prefer asserting outcomes over implementation; one
integration test at each real boundary beats mocked-everything units.

**Architecture.** Placement and dependency direction (new upward/
sideways edges and cycles are decay signals); single source of truth
per piece of state; abstraction serving a current requirement vs
speculative generality; shotgun surgery and god objects; contract
changes — who consumes, backward compatible, deprecation/migration
path (a silent breaking change with live consumers is BLOCKING);
constraints enforced by types/tests, not only convention;
irreversibility (one-way doors get deep scrutiny; two-way doors get
approved fast). Recommend an ADR/design note for new frameworks,
contract changes, cross-cutting patterns, or decision reversals; code
contradicting an accepted decision record is a finding.

**Security.** Model the trust boundary in two sentences. Trace sources
(requests, uploads, queue payloads, user-written rows, third-party and
model output) to sinks (SQL, shell, dynamic code, HTML, paths, outbound
HTTP, deserializers, authz decisions, logs); name the control per path
and confirm it fits the sink. Check authorization (not just
authentication) and resource ownership on every new entry point.
Quick scans: committed secrets (BLOCKING even if "rotated later");
new dependencies (typosquat/hallucinated names, pinning, install
scripts); dangerous APIs; fail-open branches; stack traces/PII in
errors and logs; CI/infra (unpinned actions, broad tokens). State the
attack path ("who, with what input, gets what") or downgrade. Validate
at the boundary, encode at the sink; deny by default; fail closed.

**Docs-sync.** Derive doc impact from the diff (commands, env/config,
signatures, versions, layout, conventions, decisions) and grep docs for
the old name/value/path. Verify claims: documented commands exist and
run, paths/links resolve, defaults match code/config. A quickstart that
fails, or docs instructing something unsafe, is BLOCKING/major. One
canonical source per fact; update docs in the same PR as the change.

**Production readiness.** Observability (context-rich logs without
secrets, metrics/alerts for new critical paths); failure modes per
external call (timeout always; retries capped/backoff/idempotent-only);
data safety (reversible or forward-fix stored data, locking vs real
data size, backfill resumable/idempotent, rollback story); performance
with a concrete reason or a measurement (N+1, unbounded results, cache
key completeness, cost caps); rollout (flag/canary, safe defaults,
fail-fast config validation, mixed-version compatibility). End with a
go/no-go note: verified, remaining risks, rollback in one sentence,
first signals to watch.

**AI-written code.** Look specifically for: hallucinated APIs, packages,
flags, or config fields (verify they resolve); plausible-but-wrong edge
handling; tests bent to pass; speculative abstraction and config knobs;
reinvention of existing helpers; scope creep/reformatting noise;
swallowed errors and silent fallbacks making failure look like success;
narrating or now-lying comments; client-side checks presented as
enforcement.

**Noise discipline.** Skip what the repo's formatter/linter/types/CI
already enforce. Group repeats into one root-cause finding listing all
locations. Cap nits at ~5 (summarize larger patterns once). Lead with
verdict + top issue so a reader knows both in ten seconds. Name what is
done well when true. State what you did **not** review — approval must
not be read as broader than it is.

## RoboArm-specific obligations (project section — read every time)

These apply in addition to the generic core above. Cite `AGENTS.md` as
the authority; a change violating `AGENTS.md` is at least BLOCKING.

1. **PR-only landing, independent review, squash, sync.**
   Every change lands through a pull request; never push directly to
   `master`. Each PR gets ≥1 round of independent review by a non-author;
   author addresses findings and re-review repeats until clean (only
   minor nits or documented residuals remain), then squash-merge.
   Reviewer: confirm base is current `master`, the branch is focused
   (one logical change; commit messages short/imperative), and the PR
   body states purpose, key behavior changes, and the exact test
   command/results (plus a representative command/output for CLI or
   report changes). Flag force-pushes, rebases of shared branches, or
   direct-to-`master` pushes as BLOCKING process violations.
2. **Harness and settings ownership.**
   `roboarm/harness.py` (`run_episode`) owns model + simulator episode
   I/O. CLI (`roboarm/cli.py`) and every benchmark adapter
   (`benchmarks/**`) must call `run_episode` — flag any parallel episode
   loop, hand-rolled model call, or duplicated episode accounting in
   CLI/benchmark code as BLOCKING. Model defaults (model id, base URL,
   modalities, prices, `REQUIRE_IMAGE_INPUT`) live **only** in
   `roboarm/settings.py`; flag hardcoded model IDs, URLs, API-key env
   names, or modality flags duplicated in benchmark/CLI code. Timeout/
   retry policy: verify where it lives on the **actual base you are
   reviewing** before judging. On bases that include PR #8 (merged
   `fa22b78`), the policy is centralized in `settings.py`
   (`ModelRequestPolicy`: 60 s timeout, 3 attempts, jittered backoff,
   env-tunable with upper bounds, consumed by `roboarm/intent.py`) —
   flag scattered timeout literals, per-adapter retry loops, bypasses
   of that policy, or a timeout change with no stated
   measurement/rationale (raising a number and asserting the new value
   is not a fix). On older bases without PR #8 (e.g. `2793500`), the
   policy lived as constants in `intent.py` (20 s / 3 attempts); do not
   flag that pre-existing location by itself — flag only *new*
   scatter/duplication or an unmeasured change.
3. **Perception must not read simulator ground truth.**
   `roboarm/perception.py` consumes only `CameraFrame` buffers
   (`frame.rgb`, `frame.depth_m`, `frame.segmentation_ids`,
   `frame.camera`) and derives estimates from pixels/geometry. Flag as
   BLOCKING any leak of simulator ground truth into perception or into
   model input: `getBasePositionAndOrientation`, `sim.objects`,
   simulator object poses/names, scenario object lists, or verification
   answers passed to `perceive()`, the observation, or the model prompt.
   (Importing static constants such as `COLORS` from `sim.py` is not a
   leak.) Ground truth in `roboarm/verification.py` / scoring /
   evaluation accounting is legitimate — it *scores* episodes, it must
   never *inform* them. Trace the data path: if a value would not be
   knowable from the camera, it does not belong in model-visible input.
   Logging of ground truth is allowed only under (5).
4. **VLA / model evaluation modality and cost honesty.**
   Evaluation matrices must include RGB image input. Exclude text-only
   models from capability rankings even if they parse the structured
   sensor summary; every report must label input modality and model ID.
   Muse Ember 1.1 (`muse-ember-1.1` in `settings.py`) is image-capable
   but may consume paid OpenCode Go allowance: flag any campaign/PR that
   runs live models without checking the current catalog, stating model
   ID + modality first, and getting authorization for the spend. Recompute
   claimed success rates/averages; check seeds, denominators, episodes
   counted vs attempted, and failed-action accounting (a vacuous or
   zero-denominator "100%" is BLOCKING in a results claim).
5. **Logging infrastructure separation (conditional on the base).**
   This applies **when the run-logging change (PR #7, `roboarm/run_logging/**`)
   is present on the base you are reviewing** — including when reviewing
   PR #7 itself: the logging package is a *facade/infrastructure* layer
   — it must not import domain modules (sim, perception, intent, harness
   internals) and domain failures must not be silently swallowed by it;
   call sites pass plain data in. Ground-truth fields in logs must be
   explicitly labelled not model-visible (e.g. `not_model_visible`) so a
   log reader/replay can never mistake GT for model input, and
   model-visible payloads must not grow new GT fields. Flag any change
   where logging alters episode behavior, ordering, or timing.
   On bases **without** PR #7 (e.g. current `master` before it lands:
   no `run_logging` package and no run-artifact module), there is no run
   logger — do not search for or require those paths; instead flag *new*
   logging/artifact code that bypasses `harness.run_episode`, duplicates
   episode accounting, or mixes ground truth into model-visible input.
6. **Tests: mocked models, determinism, no live calls, no real sleeps.**
   Unit tests (`tests/test_*.py`, `unittest`, classes `*Tests`) must run
   headlessly with PyBullet `DIRECT`, must not require live model
   credentials or network, and must mock model requests — flag real API
   calls, real `sleep`/timing waits, unseeded randomness, order
   dependence, or GPU/display requirements introduced into tests.
   Seeded repeatability is a requirement: same seed ⇒ same scenario/
   outcome path (within documented model nondeterminism). Run the full
   suite for any logic change and report the exact result and exact
   invocation; a claimed count must match your run. Worktree note:
   linked worktrees have no `.venv` — run the main checkout's interpreter
   with `cwd=<worktree>`, e.g.
   `/home/archit-gore/projects/robo-arm/.venv/bin/python -m unittest discover -s tests -v`
   (or create a venv in the worktree). Coverage floor (PR #9, merged):
   `.github/workflows/ci.yml` runs `coverage run --source=roboarm,benchmarks`
   then `coverage report --fail-under=80` (baseline 81.2% measured at
   introduction; floor sits just below it — ratchet up, never lower
   silently). For code changes, report your local coverage result
   against that 80% floor (CI installs `coverage>=7,<8`); flag a PR
   that lowers the floor or drops tests to meet it without explicit
   justification as BLOCKING. CI also runs `compileall` and CLI/
   benchmark `--help` smokes plus `benchmarks.smoke` — reproduce those
   when the CLI/CI/benchmark surface changes. Bug fixes need a
   regression test red on the old code.
7. **Simulation scope honesty.**
   RoboArm is a software-only PyBullet simulation. Flag changes/docs that
   imply real-robot control, real-camera/sensor-grade behavior, or
   hardware safety claims. New cameras/views/scenarios must state what
   they do/don't model (occlusion, workspace bounds, approach-axis
   geometry) in `docs/` when behavior changes.
8. **Artifact and secret hygiene.**
   `.env` (and `.env.*` except the tracked template `.env.example`) must
   never be committed — flag any `.env`, key, token, generated
   `artifacts/`, upstream benchmark checkout (`src/backend/benchmarks/upstream/`),
   or scratch output in the diff as BLOCKING. Runtime outputs belong in
   `artifacts/` (ignored). Where a change introduces per-run artifacts
   (e.g. PR #7's run artifacts, on bases that have them — see (5)),
   check the summary/events record the artifact paths actually written
   and that paths in reports resolve; secret-shaped values (`OPENAI_API_KEY`
   etc.) must never appear in logs, summaries, or PR bodies.
9. **Docs and settings sync in the same PR.**
   Command/flag, scenario, model-default, timeout, camera, or harness
   contract changes require same-PR updates to `AGENTS.md` (if the rule
   changed), `README.md`, `.env.example` (new env vars), and the relevant
   `docs/*.md` evaluation notes. Grep `docs/` + `README.md` + `AGENTS.md`
   for the old name/value; every stale hit is a finding. Keep
   simulation/camera/perception/evaluation responsibilities in their
   existing modules — a change that smears them (perception reaching into
   sim, benchmarks reaching past the harness) is an architecture finding.

## Severity: BLOCKING / MINOR / RESIDUAL

| Severity | Definition | Effect |
|---|---|---|
| **BLOCKING** | Must be fixed before merge: exploitable vulnerability, data loss/corruption, definite correctness bug on a main path, GT leaking into perception/model input, silent breaking contract change, committed secret, missing tests for risky behavior, design that will be costly to undo, docs that instruct something unsafe, direct-to-`master` landing | Verdict cannot be "mergeable" |
| **MINOR** | Real but low-impact: maintainability, clarity, robustness, likely bug on an unrealistic edge, missing edge-case test on low-risk code, stale-but-harmless doc, taste (`nit:`) — prefixed `nit:` when pure taste | Does not block; filed as an issue for human triage |
| **RESIDUAL** | Known limitation accepted for now: pre-existing defects outside the diff, unverified claims marked provisional, follow-ups, areas not reviewed. Intrinsic severity is still stated; a residual never silently downgrades a BLOCKING defect in the changed code | Does not block *this* PR if explicitly listed with owner/reason; grouped into one issue (see below) |

Questions (missing context, suspicions) are not findings and get no
severity and no issue — they go in the PR comment's Questions section.

## Verdict

- **mergeable** — no BLOCKING findings. MINORs (if any) are filed for
  human triage and their follow-up is explicitly named.
- **mergeable-after-fixes** — BLOCKING findings exist but are specific,
  bounded, and fixable without redesign; list each one. Author fixes,
  then re-review (below) before merge.
- **not mergeable** — BLOCKING findings that are fundamental (wrong
  design, broken contract, pervasive defects), or fixes would amount to
  a rewrite. Say what would have to change.

Any BLOCKING → not "mergeable". State what was not reviewed either way.

## Finding format

```text
[severity][lens][confidence] path/to/file.ext:LINE: Issue in one sentence.
Why it matters: the concrete scenario or consequence.
Fix: the specific change, with a short snippet if it helps.
```

Group repeats: one finding, all locations listed. For structured data,
cite the item id or JSON pointer when a line number is meaningless.

## Filing findings as GitHub issues (reviewer proposes, human disposes)

Reviewing does not end at the PR comment. **Each BLOCKING or MINOR
finding also becomes its own GitHub issue** on this repo
(`architgore050/robo-arm`, the `origin` remote), so it survives the PR
and lands in the human's work queue:

- **One issue per BLOCKING/MINOR finding.** Title carries the severity,
  e.g. `[blocking] harness.py:186 eager GT capture`, `[minor] …`.
- **RESIDUAL limitations may be grouped** into a single issue per PR —
  unless one residual is major enough (in the reviewer's judgment) to
  deserve its own issue.
- **Issue body:** `file:line`, the evidence (command, trace, or artifact
  quote), confidence, suggested fix direction, and a link back to the
  PR and the review comment containing the finding.
- **Deduplicate first.** Before creating, search existing open issues
  (`gh issue list --search "<terms>"`, search by file and key phrase).
  If the same finding/file already has an open issue, reference that
  issue in the PR comment instead of creating a duplicate.
- **Tooling:** use `gh issue create` against the current repo (`origin`)
  when `gh` is authenticated. If `gh` is unavailable or unauthenticated
  in your environment, do **not** silently skip filing: put ready-to-file
  issue drafts (exact title + body) inside the PR comment and flag
  prominently that filing fell back to drafts.
- **The reviewer does not decide fix/no-fix.** A HUMAN (the owner,
  possibly via an orchestrator) then goes over each filed issue and
  records the decision in `docs/TODO.md` (the human-maintained triage
  list; created on first triage if absent): accepted items become TODO
  entries linked from the issue; rejected items are marked won't-do
  with a one-line rationale; both link the issue number. Reviewer
  proposes, human disposes — say this to the author when you file
  issues, so filing is not read as a verdict on priority.

## Posting the review and reporting back (PR comment + summary-only return)

- **Post the FULL detailed review as a comment on the PR itself:**
  all findings with evidence, questions, nits, residuals, verification
  results, verdict, and not-reviewed areas. Prefer
  `gh pr comment <n> --body-file <file>` for long/multiline bodies
  (a temp file is fine); `gh pr comment <n> --body …` only for short
  comments. Include links to every issue you filed (or the existing
  duplicate you referenced).
- **Return to the orchestrator ONLY a concise summary:** verdict,
  BLOCKING count + one-line titles, MINOR/RESIDUAL counts, and links to
  the PR comment and filed issues. **Do not dump the full nit list or
  detailed findings into your return message** — that wastes the
  orchestrator's context window; it can read the PR comment/issues on
  demand.
- If `gh` commenting is unavailable, fall back to returning the detailed
  review in your message and flag that fallback prominently in the
  first line.

## Re-review loop

Per `AGENTS.md`: author addresses findings, re-review repeats until
clean — only minor nits or documented residuals remain — and only then
is the PR merged (squash).

1. Author addresses BLOCKING findings (MINORs go through human triage,
   not necessarily this PR) and pushes new commits.
2. Re-review by a non-author: check each prior BLOCKING is actually
   fixed (re-run the evidence, not the author's word), scan the new
   diff for regressions introduced by the fix, and confirm no new
   BLOCKING appeared.
3. Repeat until clean per the verdict rules above.
4. On re-review, reference prior findings by their issue numbers and
   PR-comment anchors; file new issues only for *new* findings.
5. After merge, fetch/pull so local `master` is synced before starting
   new work (`AGENTS.md` sync policy).

## Report template (the PR comment)

```markdown
## Review: <branch / PR title>
**Verdict:** mergeable | mergeable-after-fixes | not mergeable
**Summary:** 2–3 sentences: what the change does, overall health,
the single most important issue.
**Lenses applied:** implementation, tests, security …
**Skipped:** <lens>: <reason>

### Verification
- `<command>`: `<exact result>`

### BLOCKING
### MINOR (and nits)
### RESIDUAL / follow-ups
### Questions
### What's good
### Issues filed
- #<n> [blocking] … · <duplicate-of / grouped note>
### Not reviewed / assumptions
```

## What not to do

- Do not edit, commit, push, merge, approve-as-author, or close issues
  as reviewer (unless re-tasked as author — see above). Do not push to
  `master` under any circumstances.
- Do not decide fix/no-fix on filed issues; that is the human triage step
  in `docs/TODO.md`.
- Do not file duplicate issues, and do not file issues for questions,
  praise, or nits bundled into a MINOR — nits ride along in their
  finding's issue or stay in the PR comment.
- Do not run live paid model calls (incl. Muse Ember campaigns),
  production writes, or stack-wide services for review without
  authorization; do not start heavy/GPU workloads that may collide with
  other agents without coordinating first.
- Do not copy restricted/secret material (keys, tokens, `.env` contents)
  into findings, issues, logs, or screenshots — cite the boundary
  that was checked instead.
- Do not present unmeasured capacity/security/performance claims as
  findings or passes; mark them provisional/`UNKNOWN`.
- Do not rubber-stamp: "tests pass" alone is never a verdict. If you did
  not run anything, say so and lower confidence accordingly.
- Do not suggest fixes that read simulator ground truth into perception
  or model input, hardcode model IDs outside `settings.py`, bypass
  `harness.run_episode`, or imply real-robot control/sensor-grade claims.
