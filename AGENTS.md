# AGENTS.md

Main2Main flow that automates vllm-ascend's main2main upgrade against upstream vLLM. Drives an external `opencode run` subprocess as the AI adapter; everything else is deterministic Python.

## Run

Install once: `pip install -e .`

Real entrypoint is `Main2MainFlow` in `main2main_flow/flow.py`. Install and run:

```bash
pip install -e .
kickoff --vllm-path <path|url> --vllm-ascend-path <path|url> [--target-commit SHA]
```

Both repos must be real git checkouts (or HTTPS URLs that will be cloned into `workspace/repos/`). vllm HEAD is the implicit target unless `--target-commit` is given.

## Layout

- `main2main_flow/flow.py` — the Flow; node order: `initialize → _warmup_mega_moe → analyze_commit_and_plan_step → process_steps (per-step _ai_analysis + _run_e2e_test, then _final_quality_gate with the wide gate e2e + release smoke) → generate_final_post → persist_lessons → push_to_github`. Routing uses string signals defined in `scripts/utils/utils.py` (`HasCommit`, `HasNoCommit`, `UpgradeCompleted`, `UpgradeFailed`). Two early exits: `HasNoCommit` (nothing to adapt) and `current_step == 0` after process_steps (no PR — nothing passed e2e).
- `main2main_flow/cli.py` — CLI entry point (`kickoff`).
- `main2main_flow/agents/` — agent SKILL.md files and per-role reference docs consumed by opencode. Each role is a self-contained directory:
  - `adapter/SKILL.md` + `adapter/reference/` — adapt and fix modes (MCP is PRIMARY, grep is FALLBACK)
  - `adapter-qa/SKILL.md` + `adapter-qa/reference/` — independent reviewer
  - `description-fill/SKILL.md` — read-only analysis for PR-description file attribution
- `main2main_flow/scripts/agent/opencode_adapter.py` — spawns `opencode run --format json --dangerously-skip-permissions`, streams JSONL, 30 min total / 5 min stale timeouts, supports `--session` for persistent sessions. Two API-rejection rules (run 47376794639: the run-long session hit 1,048,568 tokens, 24 identical HTTP 400s across the gate's 5 fix rounds, zero edits, no PR): a `context_limit` 400 drops the session and retries **once** with the base prompt (`_MAX_SESSION_RESETS = 1`), any other non-retryable 4xx stops immediately, and both set `AdaptResult.fatal_reason` ("the adapter never ran") which callers must never read as a no-op. Inlined `error_logs` are head/tail capped at `_ERROR_INLINE_TOTAL_LIMIT` (60k chars) while the files on disk stay complete for `submit_gate_lesson`.
- `main2main_flow/scripts/utils/` — deterministic helpers and shared utilities:
  - `utils.py` — filename constants, git helpers (`run_git` decodes leniently — a non-UTF-8 `git diff` must never raise; `run_git_bytes` is the byte-exact variant used for patches and tree shas), artifact quarantine (`quarantine_untracked`), `ts_print`
  - `ci_config_guard.py` — CI-config write guard (run 35513059821: the adapter "fixed" failing UT by editing a nightly workflow yaml; GitHub rejected the push 6/6 on PAT workflow scope). Whitelist policy (2026-09-21): under `.github/` only `vllm-main-verified.commit` and `vllm-release-tag.commit` may change — everything else (workflows, composite actions, CODEOWNERS, templates) is guarded, deliberately broader than GitHub's own workflow-scope check. Three mechanical layers: brackets every opencode adapter session with a snapshot/restore so a CI-config cheat can't be verified green, strips the dir at both squash chokepoints, and the push preflight aborts loudly on a committed one
  - `detect_commits.py`, `plan_steps.py` — commit detection and planning (impact routing via vllm-report MCP `get_commit_impact_batch`)
  - `commit_ref.py` — replace the pinned verified-commit SHA across tracked vllm-ascend files
  - `baseline_rebase.py` — flow-owned rebase of the accumulated `main2main_baseline` onto upstream main (run #323: the workflow aborted a conflicting rebase silently and planned an 11-day range). Deterministic fast path, then `adapter-rebase` rounds with the conflict + both side diffs; guards: only conflicted files edited, no deletions, no markers, `.py` must parse, `.github/` limited to the two pin files, both pins must keep the baseline's values. Failure aborts the rebase and (strict, CI default) stops the run; non-strict continues fresh
  - `pre_ci_check.py` — per-step: version strings, temp files, format, broken imports (whole-tree module existence under `vllm_ascend/` + symbol checks against BOTH vllm trees: main + pinned release worktree; `MAIN2MAIN_BROKEN_IMPORTS_FULL=0` reverts to diff-only), maintainability; mypy (main 3.10/3.11/3.12 + release 3.10) and CPU-UT are recorded as `skipped`/`deferred` unless `MAIN2MAIN_PRE_CI_STATICS=1`; a missing release worktree emits a skipped `release_lane` entry instead of failing. mypy ignores `[import-untyped]`/`[import-not-found]` for the runtime-only extensions listed in `mypy_env_baseline.json` (`acl`, `hixl`, `vllm_ascend.vllm_ascend_C`) and says so in the detail — a missing `vllm.*` module always blocks (`MAIN2MAIN_MYPY_ENV_BASELINE=0` shows all)
  - `final_quality_gate.py` — push-time gate and, by default, the ONLY mypy/CPU-UT executor: format + mypy (both vllm trees) + `mypy-tests-imports` + `vllm-imports` (whole-tree `from vllm.X` module existence; always runs, even in a reduced round, because an upstream deletion lands on an UNCHANGED ascend file — run 47376794639) + CPU-UT (`ut_check.py`, main batch + release batch with `VLLM_VERSION=<tag>`, known-failure baseline allowlist; fake npu-smi). Accepts a reduced `scope` (failed checks only, UT narrowed to `failed_nodes`) followed by a mandatory full confirmation round; `harness_error`-only failures stop the fix loop. Fix rounds use a FRESH opencode session (`session_id=""`) and never inherit the run-long session; a `fatal_reason` adapter with an unchanged tree writes `adapter_unavailable` into `quality_gate.json` and stops instead of burning the remaining rounds on the same rejection
  - `release_ut_baseline.json` — CPU-UT node IDs known to fail on the release lane independent of the current adaptation (never block; `MAIN2MAIN_RELEASE_UT_BASELINE=0` shows all). The per-run main-lane snapshot (`base_ut_failures.json`) does not cover the release batch, so release-only shapes (e.g. the engram `MagicMock` dtype cases from run 47376794639) belong here
  - `mypy_env_baseline.json` — environment-shaped mypy noise allowlist (module names + the two import codes); consumed by `pre_ci_check._load_mypy_env_baseline` on every lane
  - `run_tests.py` — e2e test runner with two schedulers: `rolling` (default) dispatches a suite the moment enough cards are free and re-dispatches on every completion — no round barrier for idle cards to wait behind; dispatch priority is LPT (more cards, then longer estimate, first), or the caller's order under `preserve_order=True`. `rounds` is the legacy batch scheduler (`MAIN2MAIN_TEST_SCHEDULER=rounds` restores it). Device-overriding tests get an exclusive reserved window (their hardcoded physical 0..N-1); pair alignment still applies
  - `extended_e2e.py` — gate main-e2e case selection: the fixed curated `extended_e2e` policy key (runtime guards against allowlist drift/upstream skip_tests/`_310p` suites/missing files), the `MODE=full` tree-scan resolver (`tests/e2e/pull_request/**/test_*.py` minus `skip_tests`/fixed-set/`_310p`/blocklist), and import-closure tiering + estimated-time ordering
  - `push_to_github.py` — push branch + create PR + add labels; closes the previous main2main PRs but ONLY while they are still drafts — a PR promoted to ready-for-review (`isDraft == false`) is a merge candidate and is kept, along with its fork branch (branch cleanup skips it and aborts its round when the protection query fails)
  - `ci_log_summary.py` — test log parsing
  - `lessons.py` — submit/persist adaptation lessons to vllm-report
  - `track_pr_ci.py` — PR CI result tracking (vllm-report `daily_refresh.sh` step 10; kept in sync with the vllm-report copy)
  - `pr_ci_monitor.py` — post-push closed loop: polls the PR's check-runs (paginated), classifies failures, and repairs the PR (rebase conflicts deterministically, infra via rerun, content via own-diff triage + adapter-fix).  `classify_log` returns `unknown` for an unreadable/empty log — never `infra` — every read goes through `normalize_log`: it strips ANSI (CI runs `pytest --color=yes`, which hid the `FAILED` marker entirely) **and** the runner's per-line `<job>\t<step>\t<timestamp>` prefix that `gh run view --job <id> --log` adds (cli/cli#13687), which made every line-anchored parser see a job name where `FAILED` should have been, and `collapse_superseded` keeps only the newest attempt per check name (a cancelled newest attempt falls back to the newest settled one) so a superseded run cannot trigger a rerun or hide the failure it replaced
- `main2main_flow/pr_maintenance/` — standalone maintenance commands for the open `main2main` PRs (driven by vllm-ascend's `/main2main` slash command and its externally dispatched patrol — a `main2main-patrol` `repository_dispatch` event the project's scheduler fires every two hours; installed there tracking this repository's main branch). `python3 -m main2main_flow.pr_maintenance {parse,discover,guard,rebase,resolve-review,fix-scan,fix-apply,fix-writeback}`:
  - `policy.py` — eligibility (`submitter-dev` + `main2main` label + `submitter-dev/vllm-ascend` head), dirty-only conflict rule, recent-push skip, `/main2main` argument grammar, AI-review state-comment parser. Pure, no I/O
  - `github.py` — `gh api` wrapper, discovery, labels/`ci-run` re-arm, comments, review-thread GraphQL, AI-review findings, allowlist. `comment`/`reply_to_comment` append the Actions run link to every `/main2main` reply that does not already name this run (`GITHUB_RUN_ID` is a default Actions env variable, so no workflow plumbing is needed; the exact-run-id check keeps write-back's existing "Verification run" line from doubling, and a body referencing a different run still gets this run's link)
  - `remotes.py` — the fork's network URL construction. The self-hosted runners rewrite plain `https://github.com/` git URLs onto an in-cluster mirror (`warning: redirecting to http://git-cdn-service.git-cdn.svc.cluster.local:8000/...`), where git's `gh auth git-credential` helper (it only answers for host `github.com`) yields nothing: a plain-URL read of the **private** fork arrives anonymous and stalls silently until the runner watchdog kills the step (PR 24841 run 47868813518: 18m11s of silence, zero git output), and a plain-URL push dies with `could not read Username` (run 31563761175). `route_urls` is the repo's own proven remedy (`push_to_github._push_via_proxy`, `lessons._resolve_push_targets`): put the PAT **in the URL** — `https://x-access-token:<PAT>@host/...` does not match the `url.<mirror>.insteadOf` prefix, so it reaches the host it names — and return candidates in order: the runner's discovered `insteadOf` mirror base with the token spliced in (it is the one route the runner has already been proven to reach — the same job's public clones take 0.9–2.4 s there), direct github.com, the CI push proxy, then the plain URL. `display_url` masks the token for logging
  - `workspace.py` — fork checkout, branch refs, lease push, commit helpers (git uses the submitter token; `gh` keeps the bot PAT). Every **network** git call goes through `git_net`, which rotates the `remotes.route_urls` candidates, bounds each attempt (`CLONE_TIMEOUT` 600s / `FETCH_TIMEOUT` 300s / `PUSH_TIMEOUT` 900s plus `http.lowSpeedLimit=1024 http.lowSpeedTime=120` so a stalled transfer aborts in ~2 min instead of hanging until the runner watchdog), clears the ambient `actions/checkout` extraheader, and writes `[main2main-pr] <what>: attempt i/N via <masked url>` / `ok ... in Xs` boundary lines to stderr — the previous failure left nothing to diagnose. The clone is `--single-branch --branch <head_ref> --progress` (the fork advertises 600+ branches), and `ls_remote` reads a ref tip with one round trip instead of a full fetch.  A failure the remote itself produced (`non-fast-forward`, `stale info`, `fetch first`, `[remote rejected]`, `failed to push some refs`) is raised on the spot instead of being retried on the next route — no other host changes that verdict, and retrying buries the lease/protection reason under "every route failed"
  - `rebase.py` — calls `scripts/utils/baseline_rebase.rebase_baseline(strict=True, allow_ai=True)`; a `use_fresh` outcome is rolled back and reported instead of ever replacing the PR branch. The ruff gate runs before the push: auto-fixed style rides in as a `style:` commit, real errors stop the push
  - `review.py` — agent round over open AI-review findings + unresolved human threads; CI config is snapshotted with `ci_config_guard` and reverted after the run (code edits kept), nothing is pushed without a change, and a new head re-arms `ci-run` + re-review. The ruff gate runs before the push: auto-fixes ride in the agent commit, real errors stop the push. Since PR 25072 (the agent's summary claimed "Applied three targeted fixes" over an unchanged tree and the round exited 0 as a benign no-op) the resolve-review round carries the same hardening as the fix chain: the prompt names the absolute workspace and forbids agent commits, the entry HEAD is `reset --soft` back over a self-made commit, the transcript is persisted as `agent-trace.jsonl` next to `resolution.json`, and a clean tree writes `no-changes.md` — when `resolution.json` marks items `fixed` that are not in the tree the round fails non-zero instead of commenting "no code changes" over the agent's claim to the contrary
  - `fix.py` — the `/main2main --fix` chain stages (scan/apply/write-back, wired into vllm-ascend's `_main2main_pr_job.yaml` as mode `fix`): scan collects the failing check-runs of the PR head (round 1) or the previous round's verification run (round 2, identified via check-run `details_url` run ids) plus their job logs and `selected-test-logs-*` artifacts, classifies them with the `pr_ci_monitor` signatures (rebase/csrc → report + `--rebase` pointer, infra → report only) and writes the digest to `/tmp/main2main-fix`; apply runs one agent round over the evidence (CI config snapshotted/restored, ruff + the repo's pre-commit hooks verified locally, no push of the PR head), publishes the tree to the fork's `main2main/fix/{pr}/r{round}` branch and routes the failed targets through the repo's own `select_tests.py`; write-back pushes the verified branch onto the PR head (`--force-with-lease` against the scan-time head, `skipped` verification counts as green for pre-commit-only fixes), republishes the fork baseline and re-arms `ci-run`, or dispatches exactly one retry round (round 2 continues from round 1's branch, context flows through git history; the dispatch payload uses the `source-run-id` input name exactly).  Scan rules learned from PR 24841 (job log unreadable → "every failing check looks environmental", nothing fetched, no evidence left): only the newest attempt per check name is examined (superseded runs are `cancelled`, their logs are gone) and a cancelled-only name is reported as "not a green verdict"; the `selected-test-logs-*` bundle is downloaded for EVERY failing run **before** any verdict, into `artifacts/run-<id>/<name>/` (the artifact name repeats across runs), its text is attached to the record unconditionally (it is the clean pytest log, so target parsing must see it even when the job log was classified `content`) and it re-classifies `infra`/`unknown` records (`log_source=artifact`); an unreadable log is `unknown` and makes `fix-scan` exit non-zero instead of reporting a no-op; `scan.json` + `summary.md` (per-job `name/run_id/job_id/conclusion/classification/source/bytes/targets/artifact_logs/fetch_error`, plus `superseded`/`cancelled`) are written on every outcome, including `has_fixables=false`; a content test job that yields zero targets prints the FAILED-bearing lines to stderr (a refusal never uploads the evidence, so the job log is the only diagnostic channel); and a content failure of a test job with no parsable pytest target is refused (it would set `has_targets=false`, skip verification and let write-back treat `skipped` as green — an unverified push), with a comment that names the evidence actually read and does not promise an artifact.  Apply-side diagnosability (PR 24841: the agent's summary described the correct fix and the worktree was still clean, so the round reported "no code changes" with nothing to inspect — `run_agent` captures the transcript and the workflow captures the stage's stdout): the apply stage remembers the entry HEAD and `reset --soft`s it back over a commit the agent made itself (models ignore the "do not commit" rule, and a clean tree reads as a no-op), persists the JSONL transcript as `agent-trace-r{round}.jsonl` (headers included, 2 MB head/tail cap; a pre-commit-gate retry gets its own `-retry` file), and on a genuinely unchanged tree writes `no-changes.md` next to the evidence (`git status --porcelain -uall`, `log --oneline -5`, `reflog -10`, `stash list`, the commit count since entry, the status of the workflow's own `/__w/vllm-ascend/vllm-ascend` checkout, and the transcript tail) before commenting — an agent commit, a failed tool call and an edit in the wrong checkout each look different there. `build_fix_prompt` now names the absolute workspace path and tells the agent to self-check with `git -C <workspace> status --porcelain`.  Routing (`_route_targets`) calls vllm-ascend's own `select_tests.py`, whose output contract is "write `test_groups=...` to `$GITHUB_OUTPUT` when that variable is set, print to stdout otherwise" — inside an Actions step it is always set, so the child gets a copy of the environment with `GITHUB_OUTPUT` removed (round 1 of PR 24841 died as "select_tests.py printed no test_groups output" after the agent had already fixed the tree); the no-output error carries the script's stdout/stderr tail.  The returned groups are then collapsed to ONE group per card-type family, onto the family's largest runner (`_collapse_groups`, `MAIN2MAIN_FIX_COLLAPSE_GROUPS=0` restores the fan-out): `select_tests.py`'s `partition: count` buckets are full-PR-CI parallelism (`a2-1: count 7`, `a3-2: count 5`), which turned PR 24841's 15 failed targets into 24 verify jobs (7 a2-1 + 5 a3-2 buckets × the two vLLM versions the failures were seen on) — the fix round runs the identical node-id set serially on one runner per card family instead.  The family key is the partition name minus its trailing card count (`a3-2` → `a3`), so future labels (`a3-8`, `a5-2/4/8`, …) fold with no registration while distinct machine classes (`a3-800i` vs `a3-800t`) never cross-merge; a family arriving as a single group keeps its own runner (a lone `a3-2` set does not occupy a scarcer 4-card machine).  Folding across card counts is safe because `run_selected_tests.sh` reads `num_npus` only for log/cache naming (each target drives its own world size) and one family's labels share image tag and csrc cache target.  The routing is also **per vLLM version**: the scan attributes every failed target to the version it failed on (`version_targets`; a record whose version could not be resolved conservatively joins every version), and `_route_for_verification` routes each version's list separately — each with its own `failed-targets-<version>.txt` evidence file — and emits a `verify_matrix` of `{vllm_version, test_groups}` legs the workflow fans out on, so a skewed failure split (a2-1 + a3-2 red on main, one a2-1 red on the release lane) verifies three (target, version) legs instead of the cross product's four (`MAIN2MAIN_FIX_SCOPED_VERSIONS=0` restores the cross product; a partial or absent map falls back to it).  The legacy `test_groups` output stays the collapsed union over all versions, so the pre-matrix workflow yaml behaves exactly as before the matrix PR.  Every comment-and-stop branch in apply/write-back goes through `_fail` (`rebase.py`/`review.py` print their own), which also prints `[main2main-pr] <reason>` to stderr — the workflow captures the stage's stdout (`RESULT=$(python3 -m ...)`), so a failure reported only through the PR comment leaves the job log silent (that is what made this round need inference)
  - `lint_guard.py` — the shared ruff gate: pins the repo's `ruff-pre-commit` rev, installs that exact version, runs `ruff check --fix` + `ruff format` then re-checks; fail-open on tooling errors (no config / ruff uninstallable), fail-closed when real errors survive the auto-fix
  - `baseline_sync.py` — after a successful rebase/review/fix push, republishes the branch to the fork's `main2main_baseline` (`--force-with-lease` against the SHA just fetched) so the next daily run inherits the fix; the write only happens when the branch's vLLM level (parsed from the `main2main: sync vllm upstream (old...new)` marker) is at or ahead of the baseline's — equal levels write directly, otherwise the vLLM compare API decides — so an in-flight job from an older PR cannot roll the baseline back; failures are logged, never fatal
  - env contract: `GH_TOKEN`, `MAIN2MAIN_PUSH_TOKEN`, `MAIN2MAIN_MODEL`, `MAIN2MAIN_GIT_NAME`, `MAIN2MAIN_GIT_EMAIL`; tests in `main2main_flow/tests/test_pr_maintenance_*.py`

## workspace/ is volatile

`initialize` **deletes and recreates** `workspace/` on every run. Never put anything there you want to keep. All step artifacts (`workspace/steps/<step-id>/upstream.patch`, `step_summary.md`, `step_target.patch`, `opencode.log`, `opencode_raw.jsonl`, `tests/round-*-result.json`, `pre_ci_check.json`, `pre_ci-round-<n>.json`, `tree-events.md`, `format-autofix.md`) live under it. Filenames are centralised as constants in `scripts/utils/utils.py` — reuse them, don't hardcode strings.

## State & path constants

- `WORKSPACE_DIR = <repo>/workspace` (computed from `__file__`, respects `MAIN2MAIN_WORKSPACE` env var).
- Path resolution priority in `initialize`: CLI arg → env var (`VLLM_PATH`, `VLLM_ASCEND_PATH`, `VLLM_TARGET_COMMIT`) → default. URLs starting with `http(s)://` or `git@` are auto-cloned; existing target dirs get **removed first**.
- `initialize` records `original_vllm_ref` / `original_ascend_ref` and `generate_final_post` checks them back out (`-f` for ascend). If you add new checkouts/branch switches mid-flow, make sure restoration still works. `original_ascend_ref` is computed **after** the baseline rebase (`baseline_rebase.py`) — see "Baseline rebase (flow-owned)".

## Retry & test loop semantics

`process_steps`: per step, run `_ai_analysis` then `_run_e2e_test`. Pass → next step, reset `retry_count`. Fail → `retry_count++` and re-enter `_ai_analysis` in fix mode. At `retry_count >= _MAX_E2E_ROUNDS` (5) the step is reverted and the run ships as `UpgradePartial` (0 completed steps ⇒ no PR at all). Two skips:
- adapter-declared **no-op** steps (`is_noop`, first attempt only) skip the per-step e2e and just commit the verified.commit bump
- a **0-step run** (`current_step == 0` after process_steps) skips PR creation entirely

Fix rounds are **reduced**: `retry_count > 0` re-runs only the cases the
previous round failed (node IDs from the per-suite summaries; whole suites
when the failure has no case granularity — collection crash, timeout kill).
The first round is always the full allowlist.  A green reduced round is
confirmed against the full allowlist on the same tree before the step may
commit (`MAIN2MAIN_E2E_CONFIRM_FULL=0` opts out) — that is what makes the
5-round budget affordable: a reduced round is ~3 min for one suite vs ~25
min for the full set on a 16-card pool (run 41014231793 spent 24 min per
round on a single failing suite).

The e2e **stop-loss** compares the failing set at case granularity (suites
+ failed node IDs) and abandons the step after
`MAIN2MAIN_E2E_STOPLOSS_ROUNDS` consecutive identical rounds (default 3, so
the adapter gets two fix rounds on an unchanged picture; `2` restores the
pre-2026-10-30 rule).  Case-level matters: the old suite-level rule could
not tell "same file, same assertion" (no progress) from "same file,
different cases" (progress) — run 41014231793's step-1 died after one real
fix attempt on a single-suite blocker.

Inside `_ai_analysis`, the attempt loop (up to 3×):
1. **adapter** (role=adapter) — generates adaptations, consults vllm-report via MCP
2. `run_check` — per-step pre-CI: version_strings, temp_files, broken_imports, format, maintainability. mypy + CPU-UT are **deferred to the final quality gate** (`MAIN2MAIN_PRE_CI_STATICS=0`, default since 2026-12-03) and recorded as `skipped` with `deferred: true`; `=1` restores the per-attempt statics
3. **adapter-qa** — independent AI review (separate opencode session, no generator context)
4. All pass → break. Any fail → retry with **adapter-fix** (role=adapter-fix, with error_logs inlined).

A per-step adapter `fatal_reason` with an UNCHANGED tree sha fails the
step immediately (`self.state.test_errors = ["adapter unavailable ..."]`)
instead of flowing into the `is_noop` path.  The guard compares the tree
sha before/after the call rather than `modified_files`, because that list
is the CUMULATIVE diff vs HEAD — after an earlier step it is non-empty
even when this attempt wrote nothing.  Without the guard, a dead session
launders into an 18-no-op-step run whose real break (the deleted
`minimax_linear_attn` import) is never seen (run 47376794639).

**Why the statics moved** (run 47029546736: 0/4 steps, no PR): every
attempt paid a full 27k-test CPU batch plus three mypy versions
(~10-12 min), and the run's 19 attempts spent ~3.5 h of CPU for 21.7 min
of real e2e — the gate would have proven the same thing once.  Deferring
does NOT weaken certification: the gate still runs format + mypy (both
trees) + CPU-UT (both lanes) on the cumulative diff, and a red gate still
blocks the push.  Two knobs keep it honest: `MAIN2MAIN_PRE_CI_STATICS=1`
restores per-step statics when bisecting which step broke a type
contract, and the gate warns when it is the only executor while
`MAIN2MAIN_UT_GATE=0` disables UT there too (then UT runs nowhere).

**Tree durability** (run 46925603949: 0/4 steps, no PR): `format.sh ci`
runs pre-commit `--fix` hooks BEFORE mypy, so a GREEN `format` check can
still have rewritten the adapter's own hunks — mypy/UT then verify a tree
the adapter never produced.  The tell was ruff `B010` rewriting
`setattr(mod, "OpaqueBase", X)` back to `mod.OpaqueBase = X` on all 5
attempts (same two `[attr-defined]` errors each round).  `_ai_analysis`
now diffs the tree sha before/after `run_check` and records
`check-rewrite` events plus A→B→A `tree-rollback` events (a repeated sha
that is NOT the previous attempt's), writes `tree-events.md` +
`format-before.patch`/`format-after.patch`/`format-autofix.md` into the
step dir, attaches them to the failing attempt's `error_logs`, and the
exhausted lesson names a rewrite as "not a contract gap" instead of
telling the next run to "reuse the shrinking trajectory".  The durable
shapes (`obj.__dict__["CONST"] = value`, `ModuleType` + `__dict__`, a
`vllm_version_is` branch) are documented in `common-pitfalls.md` and
`adapter/SKILL.md`.

Every e2e run (per-step, gate, release smoke) uses the same ROLLING
scheduler by default (2026-09-16): a suite launches the moment enough
cards are free and the next fitting suite starts as soon as devices are
released — idle cards never wait behind the slowest suite of a batch
(run 34994732545's gate e2e: five barrier rounds turned ~20 min of
device-time into 42 min of wall).  `MAIN2MAIN_TEST_SCHEDULER=rounds`
restores the batch scheduler.

The same checks run ONCE at push time in the final quality gate
(`final_quality_gate.py`) on the CUMULATIVE diff, fixing failures via
adapter-fix (max 5 rounds) and re-running e2e to confirm no regression.
Because the per-step statics are deferred, this gate is the only place
mypy/UT execute — so a failed round hands the adapter the failing check's
full log (`ut_gate.log`) alongside `quality_gate.json`, and the next round
is REDUCED: only the checks that failed re-run, UT only the node IDs it
failed (`failed_scope_from`).  A green reduced round is never the final
word: it is confirmed by one full certification pass on the same tree
(`MAIN2MAIN_GATE_CONFIRM_FULL=0` opts out).  A failure whose checks all
report `harness_error` (unreadable mypy target, broken environment) stops
the loop instead of buying 5 adapter rounds.
The gate's UT runs TWO batches: main tree, plus the pinned release worktree
with `VLLM_VERSION=<tag>` (release-lane failures matching
`release_ut_baseline.json` never block); a reduced round only re-runs the
release batch when the release lane produced the failure.
`MAIN2MAIN_UT_GATE=0` disables UT in the gate.

The gate also runs `vllm-imports` on EVERY round (reduced included): a
whole-tree existence scan of every `from vllm.X` import under
`vllm_ascend/`.  It exists because the diff-only per-step check cannot see
an upstream module deletion that lands on an UNCHANGED ascend file — run
47376794639's target vllm commit removed
`vllm.model_executor.layers.mamba.linear.minimax_linear_attn` while
`vllm_ascend/ops/bailing_moe_linear_attn.py` still imported it; 18 no-op
steps each verified "no diff to check" and the break only surfaced as a
CPU-UT collection crash inside this gate.  Scan-only entries never inject
a diff into an unchanged file (no auto-fix, no release-symbol audit), and
the kickoff `base_broken_imports.json` snapshot exempts pre-existing ones.

Gate fix rounds always open a FRESH opencode session (`session_id=""`):
the run-long session is what 400'd 24 times in run 47376794639, and a
gate round costs ~15-19 min of reduced statics, so reusing history is
never worth it.  When the adapter reports `fatal_reason` (context limit /
non-retryable API rejection) AND the tree sha did not move, the gate
writes `adapter_unavailable` into `quality_gate.json` and stops
immediately — the remaining rounds would buy the same rejection, not a
fix.  An adapter that edited files BEFORE the rejection still counts as a
real round and is re-verified normally.

After the main-lane e2e is green, the gate also runs a release-tag e2e
SMOKE (8 nodes from `test_policy.json` `release_smoke`, ~12min): run_tests
with `skip_setup=True` and PYTHONPATH pointing at the release worktree +
`VLLM_VERSION=<tag>` — the only check that executes the release lane's
engine lifecycle (the PR-CI release e2e leg is main2main-label-gated, so
flow PRs are the only per-PR executors).  A lane probe (tree identity +
version resolution) runs first; a mis-resolved lane skips loudly instead
of burning NPU time on a meaningless run.  The dflash and dspark-w4a8
spec-decode nodes were added 2026-09-15 after PR 16575's dflash/dspark
release-lane break (main-only `_build_uniform_attn_metadata` called
unconditionally) was invisible to the previous 4-node smoke.  A failed
smoke retries once on
the same tree (flake), then is triaged: traceback files inside the
adaptation diff → own-diff → adapter-fix round (shared 5-round budget);
files entirely outside the diff → upstream-inherited (the PR #16382
shape) → recorded in `quality_gate/release_smoke_inherited.json`, not
blocking.  Remote e2e mode self-skips (the container can't see the local
release worktree).  `MAIN2MAIN_RELEASE_TEST_CASES` overrides the case
list; empty list disables the smoke.

After the statics are green, the gate also runs the WIDE main-lane e2e
(`_run_gate_e2e`) — since 2026-09-15 the gate's regression e2e IS the
extended coverage set (the separate post-gate phase is gone; user
decision).  Trigger unchanged: the last step skipped/failed its per-step
e2e, or gate fixes edited the tree.  The per-step set only proves the
cases it contains (PR 16575 shipped green on pre_ci while upstream CI
failed legs it never touched).

Case source (`extended_e2e.py`): by default the FIXED curated
`test_policy.json` `extended_e2e` key — 32 cases (19 one-card, 9 two-card,
4 four-card) weighted toward the surfaces that recently failed CI
(extract_hidden_states, gumbel, mamba, Kimi-K3 DSpark, DSparkSpeculator,
PCP; 2026-10-18 PR-CI feedback swap adds dspark/dflash/guided-decoding
anchors and drops the six phantom files plus the flaky SP precision nodes;
2026-09-16 trimmed 55 → 32), and excluding every `_310p` suite (the a3-16
pool absolutely cannot run 310P hardware paths — the exclusion is
structural, applied at runtime in BOTH modes, overrides included).
Curation is offline; runtime guards drop entries the per-step allowlist
already covers (drift), upstream `skip_tests` has since claimed, `_310p`
suites, or files missing from the tree.
`MAIN2MAIN_EXTENDED_MODE=full` opts into the whole-label resolver instead
(tree scan of `tests/e2e/pull_request/**/test_*.py` − `skip_tests` −
fixed-set coverage − `_310p` − blocklist, hours).  In both modes, cases
whose test file imports a module touched by the adaptation diff run first
(import-closure tier); the rest follow, both by estimated time ascending.
The gate does NOT pass `preserve_order` — the rolling scheduler re-sorts
the queue by LPT (more cards, then longer estimate) so the four-card
giants claim devices before small suites fill the pool behind them.
Estimates come from `estimated_times.yaml` (the dedicated table upstream
split out of `test_config.yaml`; both are read, dedicated wins).

Failure handling is the release-smoke triage applied to the wide set: one
delta re-run of the failed suites absorbs flakes; traceback files
entirely outside the adaptation diff → upstream-inherited (the PR 16382
shape) → recorded in `quality_gate/gate_e2e_inherited.json`, not
blocking; own-diff failures enter adapter-fix rounds
(`MAIN2MAIN_EXTENDED_FIX_ROUNDS`, default 3, re-running ONLY the failed
suites) with a wall-clock backstop (`MAIN2MAIN_EXTENDED_MAX_MIN`, default
360) and a stop-loss on an identical failing set; pytest exit 4
(collection error) suites are excluded from fix rounds permanently (when
only they remain, the triage verdict decides).  Each fix round re-checks
the gate statics when the tree changed.  Unlike the old post-gate phase
this runs INSIDE the gate: exhausting the budgets on an own-diff failing
set FAILS the gate — upstream CI verifies the inherited risk, not a
proven own regression.  One opt-in exception: `MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES=N`
(default `0` = the strict rule above) accepts up to N still-red suites —
the verdict becomes `tolerated`, the suites land in `gate_e2e_result.json`
and the PR body's "Gate e2e" line, and the PR ships with upstream CI as
the verifier.  Statics failures, own-diff collection errors (broken
imports) and harness crashes are never tolerated, at any N.  Fixes stay
uncommitted (uniform with every other
gate fix); the gate's success path regenerates `gate_final_patch` from
the working tree.  Evidence: `quality_gate/gate_e2e_result.json` + a
"Gate e2e" section in `final_summary.md`/the PR body.
Every e2e round is bracketed by a `git status -uall` snapshot: untracked
files that appeared WHILE the tests ran (engine crash dumps, compile
output) are unstaged and appended to `.git/info/exclude` — never deleted,
never named in `GENERATED_ARTIFACT_DIRS` — with the list in
`artifact-quarantine.md`.  This is what keeps a ~1.9 MB non-UTF-8 dump out
of `git diff HEAD` (run 47524837508: the gate died one second after the
adapter's fix returned, discarding 4/4 adapted steps).  A flow-side crash
inside `_run_gate_e2e` now also writes `gate_e2e_crash.md` (traceback +
`git status -uall` + `git diff --numstat`) instead of only `str(exc)` in
the result json.
`MAIN2MAIN_EXTENDED_E2E=0` escapes to the LEGACY 23-case regression e2e
(`_run_e2e_test_for_final_gate`: same-tree flake retry + revert on
determinism).  The wide e2e is memoized by tree sha (a green or
inherited-suppressed tree is not re-run until the tree changes), as are
the statics and the smoke.

## Baseline rebase (flow-owned)

`schedule_main2main.yaml` no longer rebases `main2main_baseline` itself.
`resolve-source` only probes the ref and hands `source_ref=<baseline>`,
`base_ref=main` and `base_sha=<upstream>` to kickoff (the probed
`baseline_pin` only lands in the run summary), which exports
`MAIN2MAIN_BASELINE_REBASE_SHA`.  `initialize` runs
`scripts/utils/baseline_rebase.py::rebase_baseline` **before**
`original_ascend_ref` is computed — doing it later would count the baseline's
own sync commit (100+ files) as this run's adaptation.

Run #323 (2026-12-04) is why this moved: the workflow rebased the baseline,
hit a conflict, silently `git rebase --abort`ed and continued from
vllm-ascend main's older pin (`65ada0c4`, vLLM merged 11-24 instead of the
baseline's `5f898254`, 12-03).  The run planned 686 commits over 11 days,
spent 5h28m on 21 steps and shipped one commit.  A conflict is now a first
class outcome:

- clean replay → `mode=clean` (no adapter call; the common case);
- conflict → `adapter-rebase` role (`agents/rebase/SKILL.md`), up to
  `MAIN2MAIN_BASELINE_REBASE_ROUNDS` rounds, each with the conflict patch,
  both side diffs (`merge-base..baseline`, `merge-base..upstream`) and the
  upstream commit list.  Fresh session per round; a `fatal_reason` stops
  immediately.
- deterministic guards after every round and on the final tree: only
  conflicted files may be edited, no deletions, no new files, no conflict
  markers, Python files must parse, `.github/` may differ from upstream only
  in the two pin files, and both pins must equal the **baseline's** values (a
  rebase that takes main's pin re-opens the 11-day range) — a conflicted pin
  is resolved from the baseline commit before the adapter runs, never
  delegated;
- failure → `git rebase --abort`; `MAIN2MAIN_BASELINE_STRICT=1` (CI default)
  fails the run with the evidence path, `=0` resets to upstream and continues
  in fresh mode (loud warning).  `baseline_ahead` (baseline pin newer than
  main's) and `fully_upstreamed` (every baseline commit dropped) also continue
  fresh without being treated as errors.

Evidence lives in `workspace/baseline_rebase/result.json` plus per-round
patches/notes, and a "Baseline rebase" section is added to the PR body and
`final_summary.md`.

## PR CI closed loop

After `push_to_github` creates the PR, `_monitor_pr_ci` (`MAIN2MAIN_PR_WATCH`,
default on) runs the watcher (`pr_ci_monitor.watch_and_fix`): it polls the
PR's check-runs until terminal, then repairs the PR within budgets.  The
upstream CI stays the only test executor — the watcher runs no tests itself.

- **rebase conflict / CSRC drift** (cpu-ut/select-tests logs) — deterministic
  `git rebase` onto upstream main; conflicts go through one adapter-fix round
  (conflict files as error_logs), then lease-push + `main2main_baseline`
  write-back (the daily bot force-pushes the branch, so without the baseline
  write-back a fix would be ephemeral).
- **infra-shaped failures** (no test-failure signature in the job log) —
  `gh run rerun --failed`, budgeted.
- **content failures** — own-diff triage: root-cause files inside the
  adaptation diff → adapter-fix rounds (same payload contract as the gate,
  error_logs = fetched job logs); entirely outside it → upstream-inherited
  (#16382 shape), evidence + PR comment only.  An adapter-declared
  `env-flake` triggers a rerun instead of a push.
- `ci-gate` is an aggregator and never actionable by itself; exhausted/
  timeout/inherited endings post a deterministic PR comment.  Evidence:
  `workspace/pr_ci_watch/round-N/` + `pr_ci_watch_result.json`.
- Every watcher failure is recorded, never propagated — the run itself has
  already succeeded by the time it executes.

## Env flags worth knowing

| Var | Effect |
|---|---|
| `SKIP_AI_ANALYSIS=true` | Bypass opencode entirely; only deterministic ops run. Useful for debugging the Flow plumbing. |
| `SKIP_E2E_TEST=true` | `_run_e2e_test` returns True without touching NPU. |
| `PUSH_TO_GITHUB=true` + `GITHUB_REPO=owner/name` | Enables `push_to_github`; requires `gh` logged in. |
| `HEAD_FORK=org/name` | Fork repo to push to (default: `vllm-ascend-ci/vllm-ascend`). |
| `MAIN2MAIN_MODEL=provider/model` | opencode model (default: `deepseek/deepseek-flash`). Per-role overrides: `MAIN2MAIN_MODEL_ADAPT`, `MAIN2MAIN_MODEL_FIX`, `MAIN2MAIN_MODEL_REBASE`, `MAIN2MAIN_MODEL_REVIEW`. |
| `MAIN2MAIN_TIMEOUT_MIN` | opencode total timeout minutes (default: 30). |
| `MAIN2MAIN_STALE_SEC` | opencode stale timeout seconds (default: 300). |
| `MAIN2MAIN_WORKSPACE` | Workspace root directory (default: `<repo>/workspace`). |
| `MAIN2MAIN_TEST_CASES` | Space-separated test paths to run. |
| `MAIN2MAIN_RELEASE_TEST_CASES` | Space/newline-separated e2e nodes for the gate's release-tag smoke (default: `test_policy.json` `release_smoke` key; empty disables the smoke). |
| `MAIN2MAIN_KEEP_BRANCH` | Skip `git reset --hard origin/main` in vllm-ascend setup. |
| `PR_LABELS` | Comma-separated labels for created PR (default: `main2main`). |
| `PR_DRAFT` | Create draft PR (default: `true`). |
| `MAIN2MAIN_PRE_CI_STATICS` | `1` restores per-step mypy + CPU-UT (default: `0` — deferred to the final quality gate, recorded as `skipped`/`deferred`). |
| `MAIN2MAIN_UT_GATE` | `0` disables UT in the final quality gate (default: `1`). With `PRE_CI_STATICS=0` this means UT runs nowhere — the gate prints a warning. |
| `MAIN2MAIN_GATE_CONFIRM_FULL` | `0` skips the full certification pass after a green REDUCED gate fix round (default: `1`; skipping it accepts that the un-rerun checks are unverified). |
| `MAIN2MAIN_RELEASE_GATE` | `0` skips all release-lane validation: no release worktree use in pre_ci/gate (default: `1`; the worktree is still built). |
| `MAIN2MAIN_BASELINE_REBASE_SHA` | Upstream main SHA the baseline must be rebased onto; set by `schedule_main2main.yaml` (fresh mode leaves it empty). Empty = no rebase (local CLI). |
| `MAIN2MAIN_BASELINE_REBASE_AI` | `0` disables the adapter and fails (or falls back) on the first conflict instead of resolving it (default: `1`). |
| `MAIN2MAIN_BASELINE_REBASE_ROUNDS` | Conflict-resolution rounds for the baseline rebase (default: `3`, fresh session each). |
| `MAIN2MAIN_BASELINE_STRICT` | `1` fails the run when the baseline rebase cannot be resolved (default in CI); `0` resets the branch to upstream and continues in fresh mode with a warning. |
| `MAIN2MAIN_BASELINE_REBASE_MAX_MIN` | Wall-clock budget for the baseline rebase adapter rounds in minutes (default: `45`). |
| `MAIN2MAIN_RELEASE_UT_BASELINE` | `0` disables the `release_ut_baseline.json` allowlist — release-lane UT failures then block (default: `1`). |
| `MAIN2MAIN_BROKEN_IMPORTS_FULL` | `0` reverts the broken-import check to diff-only (default: `1` — every `from vllm.X` under `vllm_ascend/` is existence-checked, so an upstream deletion on an unchanged file is caught). |
| `MAIN2MAIN_MYPY_ENV_BASELINE` | `0` disables the `mypy_env_baseline.json` allowlist (default: `1` — `[import-untyped]`/`[import-not-found]` for `acl`, `hixl`, `vllm_ascend.vllm_ascend_C` are reported but never block). |
| `MAIN2MAIN_RUN_TESTS_REMOTE` | Run tests on a remote host via SSH (`user@host` or `env`). |
| `MAIN2MAIN_REMOTE_HOST`, `MAIN2MAIN_REMOTE_CONTAINER` | SSH host and container for remote e2e tests. |
| `MAIN2MAIN_PR_WATCH` | `0` disables the post-push PR CI closed loop (default: `1`). |
| `MAIN2MAIN_PR_WATCH_TIMEOUT_MIN` | Overall watcher budget in minutes (default: `360`). |
| `MAIN2MAIN_PR_WATCH_ROUND_TIMEOUT_MIN` | Per CI round (one head sha) poll timeout (default: `200`). |
| `MAIN2MAIN_PR_WATCH_FIX_ROUNDS` | Adapter-fix/rebase fix rounds (default: `2`). |
| `MAIN2MAIN_PR_WATCH_RERUNS` | Infra rerun budget (default: `2`). |
| `MAIN2MAIN_PR_WATCH_POLL_SEC` | Check-run poll interval seconds (default: `300`). |
| `MAIN2MAIN_PR_WATCH_BASELINE` | `0` skips the `main2main_baseline` write-back after an accepted fix (default: `1`). |
| `MAIN2MAIN_PR_WATCH_COMMENT` | `0` skips the PR comment on exhausted/timeout/inherited (default: `1`). |
| `MAIN2MAIN_FIX_MAX_ARTIFACT_MB` | Download budget for the `selected-test-logs-*` bundles the `/main2main --fix` scan pulls before classifying (default: `512`; `0` = unrestricted). Over-budget bundles are skipped with a note in `scan.json`, and the job log stays the only channel. |
| `MAIN2MAIN_FIX_COLLAPSE_GROUPS` | `0` keeps `select_tests.py`'s load-balanced bucket fan-out in the `/main2main --fix` verification (default: `1` collapses to one runner job per card-type family, onto the family's largest runner — the bucket `count`s are full-PR-CI parallelism and wasted up to 24 verify jobs on 15 failed targets, PR 24841 run 48033319467; the family key is the partition name minus its card count, so `a3-8`/`a5-*` fold with no registration and a single-group family keeps its own runner). |
| `MAIN2MAIN_FIX_SCOPED_VERSIONS` | `0` restores the cross-version verification of the `/main2main --fix` targets (default: `1` routes and verifies each failed target only on the vLLM version(s) it actually failed on, via the scan's `version_targets` map and the apply stage's `verify_matrix` output; a partial or absent map falls back to the cross product). |
| `MAIN2MAIN_EXTENDED_E2E` | `0` reverts the gate's main e2e to the legacy 23-case regression set (default: `1` runs the wide 32-case set with triage). |
| `MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES` | Up to N still-red gate-e2e suites are accepted (`tolerated`, recorded in the PR body) instead of blocking the PR (default: `0` — the 2026-10-15 "red e2e does not ship" rule). Never tolerates statics failures, own-diff collection errors or harness crashes. |
| `MAIN2MAIN_EXTENDED_MODE` | `fixed` (default) runs the curated `test_policy.json` `extended_e2e` set (~19min); `full` resolves the whole label minus subtraction (hours). |
| `MAIN2MAIN_EXTENDED_FIX_ROUNDS` | Adapter-fix rounds for extended e2e failures after the first round (default: `3`). |
| `MAIN2MAIN_EXTENDED_MAX_MIN` | Extended e2e wall-clock backstop in minutes, `0` = off (default: `360`). |
| `MAIN2MAIN_EXTENDED_TEST_CASES` | Space/newline-separated extended e2e cases replacing both sources entirely (drift guards still apply). |
| `MAIN2MAIN_EXTENDED_INCLUDE_SKIPPED` | `1` keeps upstream `skip_tests` files in the `full`-mode set (default: `0`; no effect in `fixed` mode). |
| `MAIN2MAIN_TEST_SCHEDULER` | `rounds` restores the legacy round-barrier e2e scheduler (default: `rolling` — suites dispatch as devices free up). |
| `MAIN2MAIN_E2E_STOPLOSS_ROUNDS` | Consecutive e2e rounds allowed to report the same failing set before the step is abandoned (default `3`; `2` restores the old rule). |
| `MAIN2MAIN_E2E_CONFIRM_FULL` | `0` skips the full-allowlist confirmation round after a green reduced fix round (default `1`; the final gate then is the only sweep). |
| `MAIN2MAIN_MYPY_VENV` | Persistent mypy lint venv directory (default: `<workspace>/mypy_venv`; built once, rebuilt when triton-ascend's numpy constraint moves). |

## Conventions

- Python 3.10–3.13. Uses `uv`. The `.venv/` at repo root is the uv venv — don't recreate.
- No lint/typecheck/test commands are wired up. Verify changes by `SKIP_E2E_TEST=true SKIP_AI_ANALYSIS=true kickoff ...` against a small synthetic commit range.
- All adapter outputs that need persistence go through `scripts/utils/utils.py` filename constants; introducing a new artifact means adding a constant there first.
- vllm-ascend version guards must use `vllm_version_is("{release_tag}")` exactly — `pre_ci_check` will reject any new `vllm_version_is(...)` call whose tag doesn't match `state.release_tag`.
- Three adaptation-shape rules are enforced in THREE layers (generation `agents/adapter/SKILL.md` + `adaptation-patterns.md` §0/§15.6-15.7, review `agents/adapter-qa/SKILL.md` Q1/Q6/Q7 + `gate-maintainability.md` + `review-lessons.md` §10.7-10.9, mechanism `pre_ci_check.py::_check_maintainability` advisories `new_def`/`new_env_var`/`new_patch_file`/`new_patch_entry`):
  1. a contract difference is a `vllm_version_is` branch at the call/return site — any newly added `def` (helper, `_compat`/`_impl` variant, probe) is a finding;
  2. no new `VLLM_ASCEND_*` env var (especially a key in `vllm_ascend/envs.py`) — that file is configuration surface, and a missing wheel in this container is an environment problem;
  3. no new file under `vllm_ascend/patch/**` and no new patch registration — extend the existing module with a guarded branch.
  Rules 2/3 are BLOCKING in adapter-qa and the gate; the only exception channel is a `# main2main-justification: <concrete reason>` marker on the offending line, the line above it, or the top of a new file. `_check_maintainability` suppresses its own advisory for a marked shape but never blocks (`violations` stays empty by design).

## Don'ts

- Forget to `pip install -e .` after restructuring the code.
- Don't keep `workspace/` paths between runs; they vanish on `initialize`.
- Don't add `{var}` placeholders to SKILL.md that aren't passed into `_build_prompt`'s ctx dict, or `format_map` will KeyError.
- Don't commit anything under `workspace/`, `output/`, `.venv/`, or `.env` (already gitignored).
