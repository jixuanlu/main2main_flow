
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from main2main_flow.interface_report.runtime import scan_for_flow
from main2main_flow.interface_report.handoff import (load_report, load_assessment, qa_context,
                                                     validate_review, warn_handoff,
                                                     record_gate_candidate,
                                                     POTENTIAL_GATE_BLOCKS_FILE)
from main2main_flow.scripts.agent.opencode_adapter import AdaptResult, run_opencode_adapter, run_opencode_review
from main2main_flow.scripts.utils import ci_config_guard
from main2main_flow.scripts.utils.baseline_rebase import rebase_baseline
from main2main_flow.scripts.utils.detect_commits import detect
from main2main_flow.scripts.utils.plan_steps import emit_plan_summary, run_plan
from main2main_flow.scripts.utils.pre_ci_check import (compute_base_broken_imports,
                                                       compute_base_mypy_issues,
                                                       reset_base_snapshots,
                                                       run_check)
from main2main_flow.scripts.utils.lessons import (
    persist_lessons, submit_step_lesson, submit_gate_lesson,
    submit_pre_ci_exhausted_lesson, submit_pre_ci_lesson)
from main2main_flow.scripts.utils.push_to_github import push_and_create_pr, resolve_squash_baseline
from main2main_flow.scripts.utils.pr_ci_monitor import watch_and_fix
from main2main_flow.scripts.utils.run_summary import (
    emit_run_summary, record_pre_ci_attempt)
from main2main_flow.scripts.utils.run_tests import (
    PASS_RESULTS,
    _DEFAULT_ESTIMATED_SECONDS,
    _load_estimated_times,
    build_test_errors_detail,
    pin_free_npu_chips,
    run_tests,
)
from main2main_flow.scripts.utils.extended_e2e import (
    GATE_E2E_STEP_ID,
    changed_module_names,
    order_cases,
    partition_by_import_closure,
    prune_fixed_set,
    resolve_extended_cases,
)
from main2main_flow.scripts.utils.commit_ref import run_update
from main2main_flow.scripts.utils.final_quality_gate import (
    failed_scope_from, run_final_quality_gate)
from main2main_flow.scripts.utils.ut_check import compute_base_ut_baseline
from main2main_flow.scripts.utils.utils import (
    UpgradeCompleted, UpgradeFailed, UpgradePartial,
    HasCommit, HasNoCommit, resolve_path, WORKSPACE_DIR, DETECT_FILE, STEPS_FILE, FINAL_SUMMARY_FILE, FINAL_TARGET_PATCH_FILE,
    STEPS_DIR, VLLM_GIT_PATCH_FILE, VLLM_GIT_CHANGED_FILES, PRE_CI_CHECK_FILE,
    PRE_CI_TREE_EVENTS_FILE,
    EACH_STEP_SUMMARY_FILE, EACH_STEP_TARGET_PATCH_FILE, EACH_STEP_CODE_STRUCTURE_GUIDE_FILE, ADAPTER_QA_FILE,
    FINAL_CODE_STRUCTURE_GUIDE_FILE, GENERATED_ARTIFACT_DIRS, run_git,
    run_git_bytes, quarantine_untracked, untracked_paths,
    exclude_generated_artifacts, ts_print,
    GATE_E2E_RESULT_FILE, GATE_E2E_INHERITED_FILE, FINAL_STATUS_FILE, INTERFACE_RUN_DIR,
    TEST_ARTIFACT_QUARANTINE_FILE, GATE_E2E_CRASH_FILE,
    INTERFACE_QA_REPORT_FILE, INTERFACE_STATUS_FILE,
    UPSTREAM_COMMITS_FILE,
)

# Files that are tracking/metadata, not real adaptation changes — excluded
# from the PR description's file list.
_TRACKING_FILES_FOR_DESC: frozenset[str] = frozenset({
    ".github/vllm-main-verified.commit",
})


def _extract_diff_files(patch_text: str,
                        exclude: frozenset[str] = _TRACKING_FILES_FOR_DESC
                        ) -> list[str]:
    """Return de-duplicated file paths from a unified diff, in first-seen order.

    Parses ``diff --git a/<path> b/<path>`` headers.  Skips paths in *exclude*
    (default: tracking/metadata files).  Used by ``generate_final_post`` to
    read the cumulative patch's file list as the source of truth — per-step
    patches are incremental (last-retry-wins) and lose earlier retries' files.
    """
    files: list[str] = []
    seen: set[str] = set()
    for line in patch_text.splitlines():
        if not line.startswith("diff --git a/"):
            continue
        # Format: "diff --git a/<path> b/<path>"
        parts = line.split()
        if len(parts) < 4:
            continue
        fname = parts[-1][2:]  # strip leading "b/"
        if fname in exclude or fname in seen:
            continue
        seen.add(fname)
        files.append(fname)
    return files


def _parse_summary_files(summary_text: str, step_id: str) -> set[str]:
    """Extract backtick-quoted file paths from a step_summary.md header.

    The SKILL.md format specifies ``- {step_id}: Adapted — <files>`` where
    ``<files>`` is a comma-separated list of backtick-quoted paths.  This
    header line was previously ignored by ``generate_final_post``'s parser.
    Returns the set of paths mentioned on the header line; empty set if the
    header is missing or contains no backticks.
    """
    pattern = re.compile(rf"^- {re.escape(step_id)}:\s*Adapted\s*—\s*(.*)$")
    for line in summary_text.splitlines():
        m = pattern.match(line.strip())
        if m:
            return set(re.findall(r"`([^`]+)`", m.group(1)))
    return set()


def _filter_upstream_links(links: list[str], chunk_shas: set[str]) -> list[str]:
    """Drop sha-labeled upstream citations that are outside the step's chunk.

    The adapter writes ``Upstream commit: <sha>`` lines from memory of the
    whole range's git log, so a step can end up citing a no-op/doc commit
    it never worked on (PR #16424 shipped rows pairing ROCm/doc-only
    commits with an unrelated adaptation text).  A citation is only
    trustworthy when its commit is a member of the step's own commit
    chunk.  Non-sha labels (e.g. PR-title links) carry no verifiable sha —
    they are kept as-is.
    """
    kept: list[str] = []
    for ln in links:
        m = re.fullmatch(r"\[([0-9a-fA-F]{7,40})\]\([^)]+\)", ln)
        if m and not any(sha.startswith(m.group(1)[:8]) for sha in chunk_shas):
            continue
        kept.append(ln)
    return kept


def _pre_ci_statics_enabled() -> bool:
    """Whether per-step pre_ci runs mypy + CPU-UT.

    Default is OFF (2026-12-03): statics move to the final quality gate,
    which runs them ONCE on the cumulative diff and fixes them with
    reduced re-runs.  Every attempt used to pay a full 27k-test CPU batch
    plus three mypy versions (~10-12 min); run 47029546736 spent ~3.5 h
    of CPU time across 19 attempts that proved nothing the gate would not
    have proven once.  MAIN2MAIN_PRE_CI_STATICS=1 restores the per-step
    behaviour (useful when bisecting which step broke a type contract).
    """
    return os.getenv("MAIN2MAIN_PRE_CI_STATICS", "0").lower() not in (
        "0", "false", "no", "off")


def _resolve_test_cases() -> list[str] | None:
    """Merge test cases from env, allowlist, and blocklist.

    Returns the final deduplicated list, or None to fall back to
    file-based auto-selection.
    """
    tests: list[str] = []
    # Env-provided test cases (MAIN2MAIN_TEST_CASES in CI workflow)
    env_val = os.getenv("MAIN2MAIN_TEST_CASES", "").strip()
    if env_val:
        tests.extend(t.strip() for t in env_val.replace("\n", " ").split() if t.strip())

    # Test policy: allowlist (always include) and blocklist (always exclude)
    policy_path = Path(__file__).parent / "test_policy.json"
    blocked: set[str] = set()
    if policy_path.exists():
        try:
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            for t in policy.get("allowlist", []):
                if isinstance(t, str) and t.strip():
                    tests.append(t.strip())
            for t in policy.get("blocklist", []):
                if isinstance(t, str) and t.strip():
                    blocked.add(t.strip())
        except (json.JSONDecodeError, KeyError):
            ts_print("[test_policy] failed to parse test_policy.json, ignoring")

    # Deduplicate and apply blocklist
    seen: set[str] = set()
    result: list[str] = []
    for t in tests:
        if t in seen or t in blocked:
            continue
        seen.add(t)
        result.append(t)

    return result or None


# Smoke-failure triage: pull python files out of pytest tracebacks
# (`File "..."` lines) and bare `<pkg-path>.py:<line>:` mentions so the
# failure's code locations can be intersected with the adaptation diff.
_SMOKE_TRACEBACK_FILE_RE = re.compile(r'File "([^"]+\.py)"')
_SMOKE_BARE_FILE_RE = re.compile(
    r"\b((?:vllm_ascend|tests|examples)/[\w./-]+\.py):\d+")


def _resolve_release_smoke_cases() -> list[str]:
    """Release-tag smoke selection for the final quality gate.

    MAIN2MAIN_RELEASE_TEST_CASES (whitespace/newline separated) overrides
    the test_policy.json "release_smoke" key.  Empty means the smoke is
    skipped — same fallback philosophy as _resolve_test_cases.
    """
    env_val = os.getenv("MAIN2MAIN_RELEASE_TEST_CASES", "").strip()
    if env_val:
        return [t.strip() for t in env_val.replace("\n", " ").split()
                if t.strip()]
    policy_path = Path(__file__).parent / "test_policy.json"
    if policy_path.exists():
        try:
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            cases = policy.get("release_smoke", [])
            return [t.strip() for t in cases
                    if isinstance(t, str) and t.strip()]
        except (json.JSONDecodeError, KeyError, OSError):
            ts_print("[test_policy] failed to parse release_smoke, ignoring")
    return []


def _resolve_gate_e2e_policy_cases() -> list[str]:
    """Fixed case selection for the gate's main e2e.

    The curated ``test_policy.json`` ``extended_e2e`` key — 32 cases
    (2026-10-18 PR-CI feedback swap: dspark/dflash/guided-decoding anchors
    added, the six phantom files and the flaky SP precision nodes removed;
    earlier: 2026-09-16 trim of the 55-case second revision, 2026-09-20
    removal of the deterministic-failing test_dspark.py and test_kimi_k3.py)
    weighted toward recently-failing CI surfaces, two/four-card coverage
    (13 entries: 9 two-card + 4 four-card), free of ``_310p`` suites,
    sized to one bounded ~19min batch.  Formerly
    the post-gate "extended e2e" phase; it IS the gate's main e2e now
    (2026-09-15 merge).  MAIN2MAIN_EXTENDED_TEST_CASES overrides entirely (handled by
    the caller); an empty key disables the wide set — same fallback
    philosophy as _resolve_release_smoke_cases.
    """
    policy_path = Path(__file__).parent / "test_policy.json"
    if policy_path.exists():
        try:
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            cases = policy.get("extended_e2e", [])
            return [t.strip() for t in cases
                    if isinstance(t, str) and t.strip()]
        except (json.JSONDecodeError, KeyError, OSError):
            ts_print("[test_policy] failed to parse extended_e2e, ignoring")
    return []


def _gate_e2e_summary() -> str:
    """One-line gate-e2e status for the PR body / final summary.

    Empty when the wide gate e2e didn't produce evidence (legacy fallback
    mode, disabled, skipped, no cases) — the description must not promise
    coverage that never executed.
    """
    try:
        data = json.loads(
            (WORKSPACE_DIR / "quality_gate" / GATE_E2E_RESULT_FILE)
            .read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if data.get("status") in ("disabled", "skipped", None, ""):
        return ""
    cases = data.get("cases_total") or 0
    if not cases:
        return ""
    line = (f"Gate e2e: {cases} case(s) covering the extended main2main "
            f"label set, {len(data.get('rounds') or [])} round(s), "
            f"status **{data.get('status')}**")
    final = data.get("final") or {}
    n_fail = len(final.get("failing") or [])
    n_coll = len(data.get("collection_errors") or [])
    if data.get("status") == "tolerated":
        tolerated = data.get("tolerated_failing") or final.get("failing") or []
        shown = ", ".join(tolerated[:3]) + (" …" if len(tolerated) > 3 else "")
        line += (f" — {len(tolerated)} own-diff suite(s) accepted as known red "
                 f"by MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES={data.get('tolerance')}"
                 f" (upstream CI verifies): {shown}")
    elif data.get("status") == "inherited":
        line += (" — failures are upstream-inherited (outside this PR's "
                 f"diff: {', '.join((data.get('inherited_files') or [])[:2])}"
                 ")")
    elif n_fail:
        line += f", {n_fail} own-diff suite(s) failing"
        if data.get("status") in ("exhausted", "stop_loss_no_progress",
                                  "time_budget", "collection_error_own"):
            line += " — fix budget spent"
    if n_coll:
        line += f", {n_coll} collection-error suite(s)"
    return line


# Statuses that are TEST failures (not broken statics / broken imports / a
# crashed flow), so MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES may absorb them.
_GATE_E2E_TOLERABLE_STATUSES = frozenset({
    "inherited",
    "exhausted",
    "stop_loss_no_progress",
    "time_budget",
    "adapter_unavailable",
})


def _gate_e2e_tolerance_limit() -> int:
    """MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES; 0 (default) keeps the strict rule.

    A malformed value must never change the verdict, so it degrades to 0.
    """
    raw = os.getenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "0").strip()
    try:
        return max(0, int(raw or "0"))
    except ValueError:
        ts_print(f"[gate_e2e] WARNING: MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES="
                 f"{raw!r} is not an integer — falling back to 0 (strict)")
        return 0


def _apply_gate_e2e_tolerance(status: str, failing: list[str],
                              collection_errors: set[str],
                              result_out: dict) -> str:
    """Turn a residual test-failure verdict into "tolerated" within budget.

    Why: run 47524837508 adapted 4/4 steps, had its gate fix applied, and then
    lost the entire run to a harness crash.  Throwing away days of adaptation
    over one red suite is the same shape — with N>0 the gate records the red
    suites and ships, leaving verification to upstream PR CI.  Default 0 keeps
    the 2026-10-15 "red e2e does not ship" ruling untouched.
    """
    limit = _gate_e2e_tolerance_limit()
    if limit <= 0 or status not in _GATE_E2E_TOLERABLE_STATUSES:
        return status
    red = [t for t in failing if t not in collection_errors]
    if not red or len(red) > limit:
        return status
    shown = ", ".join(red[:3]) + (" …" if len(red) > 3 else "")
    ts_print(f"[gate_e2e] TOLERATED: {len(red)}/{limit} suite(s) still red "
             f"({shown}) — shipping with the failure recorded; upstream CI "
             f"is the verifier (MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES)")
    result_out["tolerated"] = True
    result_out["tolerance"] = limit
    result_out["tolerated_failing"] = list(red)
    return "tolerated"


def _baseline_rebase_summary(data: dict) -> str:
    """One-line baseline-rebase status for the PR body / final summary.

    Empty when the run never attempted a rebase (local CLI, fresh mode).
    """
    if not data or data.get("mode") in ("skipped", "noop", None, ""):
        return ""
    mode = data.get("mode")
    pin = (data.get("resolved_pin") or "")[:12]
    conflicts = len(data.get("conflict_files") or [])
    rounds = data.get("adapter_calls") or 0
    line = (f"Baseline rebase: **{mode}**, baseline "
            f"`{(data.get('baseline_sha') or '')[:12]}` → upstream "
            f"`{(data.get('upstream_sha') or '')[:12]}`")
    if pin:
        line += f", pin `{pin}`"
    if conflicts:
        line += f", {conflicts} conflicted file(s)"
    if rounds:
        line += f", {rounds} adapter round(s)"
    if data.get("use_fresh"):
        line += " — continued in fresh mode"
    if not data.get("ok", True):
        line += f" — **failed**: {data.get('detail') or 'no detail'}"
    return line


def _resolve_test_timeouts() -> dict[str, int] | None:
    """Per-test timeout overrides from test_policy.json's "timeouts" map.

    Tests that hang (env-bound failures, broken collection) would otherwise
    burn the full MAIN2MAIN_TEST_TIMEOUT (30 min) per e2e round.
    """
    policy_path = Path(__file__).parent / "test_policy.json"
    if not policy_path.exists():
        return None
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, KeyError):
        return None
    timeouts = policy.get("timeouts", {})
    if not isinstance(timeouts, dict):
        return None
    out: dict[str, int] = {}
    for k, v in timeouts.items():
        if isinstance(k, str) and isinstance(v, int) and v > 0:
            out[k] = v
    return out or None


def _has_source_changes(changed_files: list[str]) -> bool:
    """True if any changed file is real adaptation code.

    Steps whose diff is only the .github/vllm-main-verified.commit bump
    (or docs/configs) defer their e2e to the final gate instead of paying
    a full suite round for a no-source-delta tree.
    """
    for f in changed_files:
        if not f:
            continue
        if f.startswith(".github/"):
            continue
        if f.endswith((".md", ".json", ".txt", ".yaml", ".yml", ".toml", ".cfg")):
            continue
        return True
    return False


_UPSTREAM_DIFF_KEEP = (
    "vllm/model_executor/",
    "vllm/lora/",
    "vllm/v1/",
    "vllm/distributed/",
    "vllm/_custom_ops.py",
    "vllm/envs.py",
    "vllm/config/",
    "vllm/platforms/",
    "vllm/attention/",
)


def _build_upstream_fix_diff(vllm_path: str, start_commit: str, end_commit: str,
                             max_chars: int = 25000) -> str:
    """Upstream diff (start..end) restricted to runtime code paths.

    The full upstream patch exists on disk ({patch_path}) but the adapter
    routinely skips it when it is large.  A targeted diff of the paths that
    can actually affect e2e behavior makes the change surface visible —
    run 32101793062: the adapter dismissed 47ececb58e's shared-expert
    stream-sync refactor (moe_runner/shared_experts) as "no-op because
    forward is overridden", while the ms-ON path failed 9 rounds on
    stale-buffer races.  The wrapped modules' async/stream/event logic still
    executes on the Ascend wrapper's behalf.
    """
    pathspec = []
    for p in _UPSTREAM_DIFF_KEEP:
        pathspec.append(p)
    r = subprocess.run(
        ["git", "diff", f"{start_commit}..{end_commit}", "--", *pathspec],
        cwd=vllm_path, capture_output=True,
    )
    # Lenient decode: this diff is a prompt snippet, and upstream can carry
    # non-UTF-8 fixtures — a strict decode would abort the adapter call.
    diff = r.stdout.decode("utf-8", "replace")
    if len(diff) <= max_chars:
        return diff
    return diff[:max_chars] + "\n... [truncated]"


def _revert_e2e_test_edits(ascend_path: str) -> list[str]:
    """Revert any adapter edits under tests/e2e/ — E2E test cases are frozen.

    Returns the reverted paths.  Tracked-file changes are checked out;
    newly created files/dirs are removed.  Run 32101793062: the adapter
    rewrote test_basic.py's dspark golden values to the measured failure
    (relaxing the assertion); without this guard the "fix" would have
    shipped in the adaptation PR.
    """
    e2e_dir = Path(ascend_path) / "tests" / "e2e"
    if not e2e_dir.exists():
        return []
    r = subprocess.run(
        ["git", "status", "--short", "--", "tests/e2e/"],
        cwd=ascend_path, capture_output=True,
    )
    reverted: list[str] = []
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        st, path = line[:2], line[3:].strip()
        if not path or path.startswith('"'):
            continue
        full = Path(ascend_path) / path
        if st == "??":
            if full.is_dir():
                shutil.rmtree(full)
            elif full.is_file() or full.is_symlink():
                full.unlink()
        elif "A" in st:
            # New file already staged (git add / intent-to-add `A ` or
            # ` A`, incl. `AM`): `git checkout --` returns 0 but LEAVES
            # the file on disk.  Drop the index entry, then remove it.
            subprocess.run(["git", "rm", "-f", "--cached", "--", path],
                           cwd=ascend_path, capture_output=True, text=True)
            if full.is_dir():
                shutil.rmtree(full)
            elif full.is_file() or full.is_symlink():
                full.unlink()
        else:
            subprocess.run(["git", "checkout", "--", path],
                           cwd=ascend_path, capture_output=True, text=True)
        reverted.append(path)
    return reverted


# Prepended to the fix-mode error logs when a fix attempt reproduced the
# exact diff the previous e2e round already failed (run 33406387872 round 3:
# the adapter burned a 45-min e2e round on a byte-identical diff).  The
# adapter reads error_logs entries as files, so this lands as its first
# input file.
ZERO_PROGRESS_FIX_WARNING = """\
[fatal-warning] Fix round {round}: the working-tree diff is byte-identical to
the diff the previous e2e round already tested and failed (sha {sha}).

Re-running identical code can only reproduce the identical result. If you
believe the failures are environment flakes, you MUST provide per-failure
evidence quoted from the round logs showing each failure is environmental.
Otherwise you must change the adapter code so at least one failing test is
actually fixed.

A second fix attempt with an unchanged diff will fail the step immediately.

--- e2e failure details follow ---
"""

ZERO_PROGRESS_PRE_CI_WARNING = """\
[fatal-warning] pre_ci fix round {round}: the working-tree diff is byte-identical to
the tree the previous pre_ci round already tested and failed (sha {sha}).

Your previous attempt changed nothing, so the identical format/mypy/UT result
came back. Re-running identical code can only reproduce it.

The diff that produced this result is attached in the next error block. Before
editing anything:

1. Walk that diff hunk by hunk and write, for EACH hunk, which reported
   violation it was meant to fix and why it did not fix it (or why you believe
   that violation is not this step's to fix). A hunk you cannot justify this
   way is dead weight — delete it and fix the violation it claimed to address.
2. If a violation is caused by the upstream contract change in this step, fix
   it — including updating a `tests/ut/` assertion (or mock) whose contract
   went stale. "matched the known baseline (not blocking)" only means the run
   will not fail on it; it is NOT evidence that the failure is unrelated.
3. Change the code so at least one reported violation is actually fixed.

This is identical round {same}/{limit}. At {limit} consecutive identical
rounds the step fails immediately.

--- pre_ci failure details follow ---
"""

# Consecutive byte-identical pre_ci retries tolerated before the step is
# abandoned.  3 (was 2): the first two identical rounds push the previous
# diff back with a per-hunk justification demand — a real chance to break the
# loop — and only the third proves the adapter cannot.  Two rounds treated a
# single transient no-op as terminal (run 46793333353 step-2).
_MAX_PRE_CI_SAME_TREE_ROUNDS = 3

# Cap on the previous-diff file handed back to the adapter.  The prompt's
# per-file inline budget is 24KB, so a larger file would be truncated anyway;
# keeping the head (the hunks) is what the justification pass needs.
_PREV_DIFF_INLINE_LIMIT = 20000

# e2e retry budget per step: attempt 0 is the first adaptation, every retry
# is one fix round.  Raised 3 -> 5 on 2026-10-30 only because fix rounds no
# longer re-run the whole allowlist: they re-run the cases the previous round
# failed (~3 min for one suite) and the passing reduced round is followed by
# ONE full-allowlist confirmation before the step may commit (~25 min on a
# 16-card pool).  A step's worst case is therefore 25 + 4*3 + 25 min instead
# of 4*25 min, while the adapter gets two more genuine shots at the fix.
_MAX_E2E_ROUNDS = 5

# How many consecutive e2e rounds may report the SAME failing set (suites +
# failed cases) before the step is abandoned as non-converging.  3 means the
# adapter gets two fix rounds on an unchanged picture — run 41014231793's
# step-1 died after a single real fix attempt while the retry budget still
# had room (one round produced a byte-identical diff, one guessed and missed).
# `MAIN2MAIN_E2E_STOPLOSS_ROUNDS` overrides it; 2 restores the old rule.
_DEFAULT_E2E_STOPLOSS_ROUNDS = 3


def _e2e_stop_loss_rounds() -> int:
    """Consecutive identical failing rounds tolerated before the stop-loss."""
    try:
        return max(2, int(os.getenv("MAIN2MAIN_E2E_STOPLOSS_ROUNDS",
                                    str(_DEFAULT_E2E_STOPLOSS_ROUNDS))))
    except ValueError:
        return _DEFAULT_E2E_STOPLOSS_ROUNDS


class Main2MainState(BaseModel):
    vllm_path: str = ""
    vllm_ascend_path: str = ""
    target_commit: str = ""
    # One pre-adaptation report for the full range, reused by every QA retry.
    interface_report: str = ""
    interface_report_sha256: str = ""
    # An unavailable automatic scan must not fall back to an unrelated report.
    interface_scan_failed: bool = False

    steps: list = []
    release_tag: str = ""

    # Git worktree of the pinned release tag (from vllm-ascend's
    # .github/vllm-release-tag.commit), created in initialize.  Enables the
    # dual-lane checks: mypy against the release tree, symbol-level import
    # checks, and the gate's release UT batch.  Empty when setup failed or
    # MAIN2MAIN_RELEASE_GATE=0 — every release-lane check then self-skips.
    vllm_release_path: str = ""

    total_steps: int = 0
    current_step: int = 0

    cur_vllm_commit: str = ""
    cur_ascend_commit: str = ""
    cur_patch_path: str = ""

    original_vllm_ref: str = ""
    original_ascend_ref: str = ""

    # Baseline rebase outcome (scripts/utils/baseline_rebase.py), set in
    # initialize when schedule_main2main.yaml hands over the upstream SHA.
    # Empty dict = the run did not need (or was not given) a rebase.
    baseline_rebase: dict = {}

    test_errors: list = []
    retry_count: int = 0

    final_status: str = ""

    # Maintainability (mainline-continuity) findings that survived the
    # per-step rework budget.  They never fail a step — they are surfaced
    # in the PR body so a reviewer sees the known shape risks instead of
    # discovering them in review.
    style_risks: list[str] = []

    # Tracked from detect step for PR title / push
    base_commit: str = ""

    # Changed files from current adaptation step (for precise test selection)
    changed_files: list[str] = []

    # Whether the LAST step's e2e ran and passed.  The last step's e2e runs
    # on the cumulative state (all prior steps' commits + this step's patch),
    # so it subsumes earlier steps.  When it skipped (no-op steps defer to
    # the gate) or failed, the cumulative state is unvalidated and the final
    # quality gate must run the regression e2e — once, regardless of how
    # many no-op steps stacked up.
    last_step_e2e_passed: bool = False

    # Set by _ai_analysis: True if the adapter's analysis found the step
    # needs no vllm-ascend code change.  process_steps skips the per-step
    # e2e for such steps and leaves last_step_e2e_passed False, so the
    # final quality gate covers them with one regression e2e at the end.
    last_step_is_noop: bool = False

    # Persistent opencode session ID for full conversational context
    session_id: str = ""

    # Persistent QA session — reused across retries so the reviewer doesn't
    # re-read the entire codebase from scratch on every attempt.
    qa_session_id: str = ""

    # Last vllm commit that actually passed e2e tests (not just was adapted)
    last_verified_commit: str = ""

    # Local path to vllm-report checkout (cloned in initialize). Empty if
    # clone failed - adapter degrades to grep-based code exploration.
    vllm_report_path: str = ""


class Main2MainFlow:
    # Capability checked by the workflow before passing an optional report.
    INTERFACE_REPORT_VERSION = 1

    def __init__(self, **kwargs):
        self.state = Main2MainState(**kwargs)

    def _load_interface_report(self):
        """Disable unusable evidence instead of interrupting the existing flow."""
        path = "" if self.state.interface_scan_failed else (
            self.state.interface_report or os.environ.get("MAIN2MAIN_INTERFACE_REPORT", ""))
        try:
            report = load_report(path)
            if report and self.state.interface_report and self.state.interface_report_sha256 and (
                report.sha256 != self.state.interface_report_sha256
            ):
                raise ValueError("flow-bound interface report changed after scanning")
            return report
        except ValueError as exc:
            warn_handoff(f"Report disabled; continuing original source/diff analysis. {exc}")
            self.state.interface_report = ""
            self.state.interface_report_sha256 = ""
            self.state.interface_scan_failed = True
            return None

    def _interface_adapter_inputs(self, step: dict) -> dict:
        """Same report/scope for initial adaptation, fixes and independent QA."""
        report = self._load_interface_report()
        return {
            "interface_report": str(report.path) if report else "",
            "start_commit": step.get("start_commit", self.state.base_commit),
            "end_commit": step.get("end_commit", self.state.target_commit),
        }

    def _scan_interface_report(self, vllm_path: Path, ascend_path: Path) -> None:
        """Best-effort pre-adaptation evidence; failure preserves the original flow."""
        output = WORKSPACE_DIR / INTERFACE_RUN_DIR
        try:
            path = scan_for_flow(
                vllm_path, ascend_path, self.state.base_commit, self.state.target_commit, output,
            )
            report = load_report(str(path))
            self.state.interface_report = str(report.path)
            self.state.interface_report_sha256 = report.sha256
        except Exception as exc:
            self.state.interface_report = ""
            self.state.interface_report_sha256 = ""
            self.state.interface_scan_failed = True
            error = f"{type(exc).__name__}: {exc}"
            ts_print(f"[interface-scan] traceback:\n{traceback.format_exc()}")
            warning = "Interface scan unavailable; continuing original adaptation and QA without a report. " + error
            ts_print("[interface-scan] WARNING: " + warning)
            annotation = warning.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print("::warning::" + annotation, flush=True)
            # A partially written or preceding report must never become input.
            # Diagnostics are best effort too: a full/read-only disk cannot
            # turn an advisory scan into a new blocker for adaptation.
            try:
                (output / INTERFACE_QA_REPORT_FILE).unlink(missing_ok=True)
            except OSError as cleanup_error:
                ts_print(f"[interface-scan] WARNING: cannot remove invalid report: {cleanup_error}")
            try:
                output.mkdir(parents=True, exist_ok=True)
                (output / INTERFACE_STATUS_FILE).write_text(json.dumps({
                    "scan": "failed", "qa": "disabled", "error": error,
                    "adaptation": "continued_without_interface_report",
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError as status_error:
                ts_print(f"[interface-scan] WARNING: cannot save failure status: {status_error}")
            summary = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary:
                try:
                    with open(summary, "a", encoding="utf-8") as stream:
                        stream.write("\n## Interface scan unavailable\n\n"
                                     "Scan failed; adaptation and QA continue using the original source/diff analysis. "
                                     "This is not a clean interface scan. See the interface-scan warning for details.\n")
                except OSError as summary_error:
                    ts_print(f"[interface-scan] WARNING: cannot append job summary: {summary_error}")

    def _interface_assessment(
        self, step_id: str, step_dir: str, *, read_only: bool = False, warnings: list[str] | None = None,
    ):
        step = next((s for s in self.state.steps if s["id"] == step_id), {})
        report = self._load_interface_report()
        try:
            assessment = load_assessment(
                report, step_dir, step_id, step.get("start_commit", self.state.base_commit),
                step.get("end_commit", self.state.target_commit),
                read_only=read_only,
            )
        except ValueError as exc:
            detail = f"Adapter summary: {exc}. QA must review the report, summary prose and actual source."
            warn_handoff(detail)
            record_gate_candidate(step_dir, f"adapter decisions invalid: {exc}")
            if warnings is not None:
                warnings.append(detail)
            assessment = None
        if assessment is None and report is not None and report.roots:
            record_gate_candidate(
                step_dir, "adapter recorded no per-root decisions for the report")
        return report, assessment

    def _append_potential_gate_blocks(self, step_dir: Path) -> None:
        """Append shadow interface-gate findings to step_summary.md.

        Shadow mode computes the same verdict an enforcing gate would use but
        never blocks.  Surfacing it in the summary keeps the signal visible in
        the PR body instead of burying it in the step log.
        """
        blocks = step_dir / POTENTIAL_GATE_BLOCKS_FILE
        if not blocks.exists() or not blocks.read_text(encoding="utf-8").strip():
            return
        summary_path = step_dir / EACH_STEP_SUMMARY_FILE
        text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
        if "## Potential gate blocks" in text:
            return
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("\n## Potential gate blocks\n\n")
            stream.write("Shadow only — an enforcing interface gate would fail on:\n\n")
            stream.write(blocks.read_text(encoding="utf-8"))
        ts_print(f"[shadow] recorded potential interface gate blocks in {summary_path}")

    def _run_adapter_qa(
        self, ascend_path: str, vllm_path: str, step_id: str,
        step_dir: str, release_tag: str,
        upstream_patch_path: str = "",
        qa_session_id: str = "",
        *, read_only_interface_review: bool = False,
        vllm_release_path: str = "",
    ) -> tuple[list[str], list[str], str]:
        """adapter-qa: independent review of the current diff.

        Returns ``(runtime_issues, style_issues, session_id)``.  Runtime
        issues block the step as before; ``style_issues`` are the
        maintainability (mainline-continuity) findings — the caller gives
        them exactly one rework round, then records them as a PR-visible
        risk instead of failing the step (a functionally correct PR must
        not be blocked by shape, but the shape must not pass silently).
        """
        # Lenient decode: `git diff` is arbitrary bytes (a non-UTF-8 fixture
        # in the tree would otherwise kill the whole QA round with
        # UnicodeDecodeError).  This is the "is anything committed" probe
        # plus a prompt snippet, never a patch on disk.
        diff = subprocess.run(
            ["git", "diff", "HEAD"], cwd=ascend_path,
            capture_output=True,
        ).stdout.decode("utf-8", "replace").strip()
        if read_only_interface_review and diff:
            return ["interface-handoff: read-only gray review requires a committed, unchanged fixture"], [], qa_session_id
        handoff_warnings: list[str] = []
        report, assessment = self._interface_assessment(
            step_id, step_dir, read_only=read_only_interface_review, warnings=handoff_warnings,
        )
        if not diff and not (report and report.roots):
            return [], [], qa_session_id

        lessons_path = Path(__file__).parent / "agents" / "adapter-qa" / "reference" / "review-lessons.md"
        if not lessons_path.exists():
            return [], [], qa_session_id
        qa_template_path = Path(__file__).parent / "agents" / "adapter-qa" / "SKILL.md"
        qa_template = ""
        if qa_template_path.exists():
            qa_template = qa_template_path.read_text(encoding="utf-8")

        lessons = lessons_path.read_text(encoding="utf-8")
        # Inject only the checklist skeleton (section/subsection headings) —
        # the full review-lessons.md (with the classic examples) stays at
        # {lessons_path} for on-demand reading.  Inlining all of it (~6KB)
        # made every QA tool-call generation re-process the examples, and QA
        # sessions ran 128 tool calls against a 53K-char prompt.
        checklist = "\n".join(
            line for line in lessons.splitlines()
            if line.startswith("## ") or line.startswith("### ")
        ) + f"\n\nFull details with examples: {lessons_path}"

        diff_limit = 8000
        diff_snippet = diff if len(diff) <= diff_limit else diff[:diff_limit] + "\n... [truncated]"
        # The excerpt above is head-only; a cumulative multi-file diff (the
        # normal shape after a handful of steps) exceeds it, which silently
        # turned the second half of the diff into "blind review".  Persist
        # the whole diff and point QA at it (it reads on demand, so the
        # prompt itself stays small).
        diff_full_path = Path(step_dir) / "review_diff.patch"
        try:
            diff_full_path.write_text(diff + "\n", encoding="utf-8")
        except OSError:
            diff_full_path = Path("")

        review_path = str(Path(step_dir) / "review.json")
        if qa_template:
            upstream_patch = ""
            if upstream_patch_path:
                pp = Path(upstream_patch_path)
                if pp.exists():
                    # upstream.patch is `git diff` of vllm: it can carry
                    # non-UTF-8 bytes (binary/encoded fixtures) — never let a
                    # strict decode kill the QA round.
                    upstream_patch = pp.read_text(
                        encoding="utf-8", errors="replace")[:4000]

            prompt = qa_template.format(
                step_id=step_id,
                release_tag=release_tag,
                vllm_path=vllm_path,
                ascend_path=ascend_path,
                release_vllm_path=(vllm_release_path
                                   or "(release worktree unavailable)"),
                patch_path=upstream_patch,
                review_path=review_path,
                diff_content=diff_snippet,
                review_checklist=checklist,
            )
            if str(diff_full_path):
                prompt += (f"\nFull cumulative diff (the excerpt above is "
                           f"capped at {diff_limit} chars): {diff_full_path}\n"
                           f"Read it before judging files past the cap.\n")
        else:
            prompt = f"""You are a code reviewer. Review the following adaptation diff for policy violations.
Return ONLY a JSON object: {{"verdict": "pass"|"fail", "issues": [...]}}.
DIFF:\n{diff_snippet}\nVERDICT (JSON only):"""

        if report is not None and report.roots:
            prompt += qa_context(
                report, assessment, step_dir, read_only=read_only_interface_review,
                step_id=step_id, warnings=handoff_warnings,
            )
        elif report is not None:
            prompt += (f"\nInterface report: {report.path}; no expanded candidate roots. "
                       "This does not prove complete compatibility.\n")

        model = os.environ.get("MAIN2MAIN_MODEL_REVIEW") or os.environ.get("MAIN2MAIN_MODEL", "deepseek/deepseek-flash")

        ts_print(f"[adapter-qa] {step_id}: running review (model={model}, diff={len(diff)} bytes) ...")
        qa_log = Path(step_dir) / "opencode_qa.log"
        qa_raw = Path(step_dir) / "opencode_qa_raw.jsonl"
        qa_stderr = Path(step_dir) / "opencode_qa_stderr.log"
        # A failed/no-output call must never reuse the preceding review verdict.
        Path(review_path).unlink(missing_ok=True)
        output_text, new_session_id = run_opencode_review(
            prompt, log_path=qa_log, raw_path=qa_raw, stderr_path=qa_stderr,
            session_id=qa_session_id, model=model,
        )
        if not output_text.strip():
            ts_print(f"[adapter-qa] {step_id}: opencode produced no output")
            return ["critic: opencode produced no output"], [], new_session_id

        review_json = Path(review_path)
        if review_json.exists():
            try:
                review = json.loads(review_json.read_text(encoding="utf-8"))
                if report is not None and report.roots:
                    try:
                        validate_review(review, report, step_id, assessment=assessment)
                    except (ValueError, TypeError, AttributeError) as exc:
                        warn_handoff(f"QA extra interface fields: {exc}. Using the original verdict/issues policy.")
                        record_gate_candidate(step_dir, f"QA interface review invalid: {exc}")
                verdict = review.get("verdict", "")
                issues = review.get("issues", [])
                runtime_issues: list[str] = []
                style_issues: list[str] = []
                for issue in issues:
                    if not isinstance(issue, dict):
                        continue
                    line = (f"{issue.get('file', '?')}:{issue.get('line', '?')}: "
                            f"{issue.get('issue', '?')}")
                    if str(issue.get("category", "runtime")) == "maintainability":
                        style_issues.append(f"[style] {line}")
                    else:
                        runtime_issues.append(line)
                if verdict == "pass" and not runtime_issues and not style_issues:
                    ts_print(f"[adapter-qa] {step_id}: pass")
                    return [], [], new_session_id
                ts_print(f"[adapter-qa] {step_id}: fail — {len(runtime_issues)} "
                         f"runtime, {len(style_issues)} maintainability issue(s)")
                return runtime_issues, style_issues, new_session_id
            except (ValueError, TypeError, AttributeError):
                ts_print(f"[adapter-qa] {step_id}: fail (review.json unparseable)")
                return ["critic: review.json could not be parsed"], [], new_session_id

        ts_print(f"[adapter-qa] {step_id}: fail (no review.json found)")
        return (["critic: no review.json found — opencode did not produce expected output"],
                [], new_session_id)

    def _gate_maintainability_review(self, gate_dir: Path) -> tuple[list[str], str]:
        """Push-time shape review of the CUMULATIVE diff (gate layer).

        Per-step adapter-qa only sees the step it runs for. A shape problem
        that shipped in an earlier run — or that survived the one per-step
        rework round — would otherwise ride into every later PR untouched
        (PR #20156's new-method/refcount shape was inherited by the next
        run's cumulative diff). This pass reviews the whole diff once per
        gate run and hands its findings to the adapter-fix round; whatever
        survives lands in the PR body as a known risk.

        Fail-soft by design: the review is advisory, so a missing opencode
        binary, an unavailable model or an unparseable verdict must never
        break a gate that is otherwise green (SKIP_AI_ANALYSIS runs take
        exactly this path).

        Returns ``(issues, report_path)``; empty values mean "nothing to
        report" (disabled, template missing, review failed, or pass).
        """
        if os.environ.get("SKIP_AI_ANALYSIS", "false").lower() == "true":
            ts_print("[gate-shape] SKIP_AI_ANALYSIS=true — shape review skipped")
            return [], ""
        if os.environ.get("MAIN2MAIN_STYLE_GATE", "1").lower() in (
                "0", "false", "no", "off"):
            return [], ""
        try:
            return self._gate_maintainability_review_impl(gate_dir)
        except Exception as exc:  # noqa: BLE001 - advisory layer must not block
            ts_print(f"[gate-shape] review failed ({type(exc).__name__}: {exc}) "
                     f"— no shape risk recorded, gate continues")
            return [], ""

    def _gate_maintainability_review_impl(
            self, gate_dir: Path) -> tuple[list[str], str]:
        ascend_path = self.state.vllm_ascend_path
        template_path = (Path(__file__).parent / "agents" / "adapter-qa"
                         / "gate-maintainability.md")
        try:
            template = template_path.read_text(encoding="utf-8")
        except OSError:
            ts_print("[gate-shape] template missing — shape review skipped")
            return [], ""

        review_path = gate_dir / "maintainability_review.json"
        report_path = gate_dir / "maintainability_review.md"
        # New modules the adapter created are invisible to `git diff` until
        # intent-to-added (the gate does the same before regenerating its
        # patch), so a brand-new helper file would escape the review.
        subprocess.run(["git", "add", "-N", "."], cwd=ascend_path,
                       capture_output=True)
        diff = run_git(ascend_path, "diff", self.state.original_ascend_ref)
        diff_path = gate_dir / "maintainability_diff.patch"
        diff_path.write_text(diff + "\n", encoding="utf-8")
        stat_path = gate_dir / "maintainability_diff.stat.txt"
        stat_path.write_text(
            run_git(ascend_path, "diff", "--stat",
                    self.state.original_ascend_ref) + "\n",
            encoding="utf-8")

        review_path.unlink(missing_ok=True)
        prompt = template.format(
            release_tag=self.state.release_tag or "(unknown)",
            vllm_path=self.state.vllm_path,
            release_vllm_path=(self.state.vllm_release_path
                               or "(release worktree unavailable)"),
            ascend_path=ascend_path,
            diff_path=diff_path,
            stat_path=stat_path,
            review_path=review_path,
        )
        model = (os.environ.get("MAIN2MAIN_MODEL_REVIEW")
                 or os.environ.get("MAIN2MAIN_MODEL", "deepseek/deepseek-flash"))
        ts_print(f"[gate-shape] reviewing cumulative diff ({len(diff)} bytes) "
                 f"model={model} ...")
        run_opencode_review(
            prompt,
            log_path=gate_dir / "opencode_shape.log",
            raw_path=gate_dir / "opencode_shape_raw.jsonl",
            stderr_path=gate_dir / "opencode_shape_stderr.log",
            model=model,
        )
        if not review_path.exists():
            ts_print("[gate-shape] no verdict produced — no shape risk recorded")
            return [], ""
        try:
            review = json.loads(review_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError):
            ts_print("[gate-shape] verdict unparseable — no shape risk recorded")
            return [], ""
        issues: list[str] = []
        for issue in review.get("issues") or []:
            if not isinstance(issue, dict):
                continue
            if str(issue.get("category", "maintainability")) != "maintainability":
                continue
            issues.append(f"{issue.get('file', '?')}:{issue.get('line', '?')}: "
                          f"{issue.get('issue', '?')}")
        if str(review.get("verdict", "")) == "fail" and not issues:
            issues = ["maintainability review reported fail without an "
                      "issue list — see maintainability_review.json"]
        report_path.write_text(
            json.dumps({"verdict": review.get("verdict", ""),
                        "issues": issues}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        if issues:
            ts_print(f"[gate-shape] {len(issues)} maintainability finding(s) "
                     f"-> {report_path}")
            return issues, str(report_path)
        ts_print("[gate-shape] cumulative diff shape OK")
        return [], ""

    def run(self, inputs: dict | None = None):
        # The run summary is emitted from `finally` so that every exit — the
        # two early returns below, the push path, and an exception mid-run —
        # leaves a job page saying how far the run actually got.  pr_url is
        # filled only on the push path; the early returns set pr_note instead,
        # because "no PR" is the single most-asked question about a failed run.
        pr_url = ""
        pr_note = ""
        try:
            if inputs:
                for k, v in inputs.items():
                    setattr(self.state, k, v)
            self.initialize()
            signal = self.analyze_commit_and_plan_step()
            if signal == HasNoCommit:
                pr_note = "nothing to adapt — already at the target"
                self.has_no_commit()
                return
            self.process_steps()
            # Final quality gate runs whenever at least one step succeeded
            # (current_step > 0), including partial runs: format + mypy + UT
            # must always execute so lint issues never leak into the PR (run
            # 174 pushed an E501 line because the gate only ran on the
            # all-steps-passed path).  Failures enter adapter-fix mode.
            gate_passed = True
            if self.state.current_step > 0:
                # Re-verify against the LAST VERIFIED vllm commit, not the
                # target.  A step that exhausted its retries was reverted, but
                # the vllm checkout was left on that step's commit — running
                # the gate there pairs the committed (older-shape) adaptation
                # with vllm changes it never adapted to, failing spuriously
                # (2026-09-03 run 33638863120: step-21 exhausted, gate then
                # died on a mamba get_mamba_groups shape the 20 committed
                # steps never saw).  On the all-steps-completed path
                # last_verified_commit == the target, so this is a no-op.
                if self.state.last_verified_commit:
                    run_git(self.state.vllm_path, "checkout",
                            self.state.last_verified_commit)
                    ts_print(f"[run] gate against last verified vllm "
                             f"{self.state.last_verified_commit[:12]}")
                gate_passed = self._final_quality_gate()
                if not gate_passed:
                    self.state.final_status = UpgradeFailed
            self.generate_final_post()
            # Persist adaptation lessons (E2E fix rounds) back to vllm-report
            # before push — the clone is recreated every run, so unsaved
            # lessons would be lost.
            persist_lessons(self.state.vllm_report_path)
            # The release worktree is workspace-scoped (initialize rmtree's
            # workspace), but a leftover worktree registration in the vllm repo
            # would break the next run's `worktree add` — remove it cleanly.
            self._cleanup_release_worktree()
            if self.state.current_step == 0:
                # No step ever passed e2e: there is no successful adaptation to
                # submit, so creating a PR would only ship a "failed" description
                # and the last-attempted (broken) diff (PR #14376).  Skip the
                # push entirely.
                pr_note = "no step passed e2e"
                ts_print("[push] no steps completed, skipping PR creation")
                return
            if not gate_passed:
                # Format/mypy/UT could not be satisfied after the gate's fix
                # rounds — pushing would ship known-broken code (run 174's E501).
                # The manual review issue is created by the workflow's
                # final-status step; do not create a PR.
                pr_note = "final quality gate failed"
                ts_print("[push] final quality gate failed after fix rounds, "
                         "skipping PR creation")
                return
            pr_url = self.push_to_github()
            self._monitor_pr_ci(pr_url)
        finally:
            emit_run_summary(self.state, pr_url=pr_url, pr_note=pr_note)

    def _monitor_pr_ci(self, pr_url: str) -> None:
        """Closed-loop watch of the submitted PR's upstream CI.

        The E2E workflow on the PR is the only executor of the dual-version
        matrix, so its failures are repaired here (rebase conflicts
        deterministically, content failures via adapter-fix rounds) until
        green, budgets run out, or the failures prove upstream-inherited.
        Best-effort: any watcher failure is recorded, never propagated —
        the run itself has already succeeded by this point.  Disabled with
        MAIN2MAIN_PR_WATCH=0.
        """
        if not pr_url or pr_url == "SKIP_PUSH":
            return
        if os.getenv("MAIN2MAIN_PR_WATCH", "1") == "0":
            ts_print("[pr-ci-watch] MAIN2MAIN_PR_WATCH=0, skipping")
            return
        try:
            result = watch_and_fix(
                pr_url,
                self.state.vllm_ascend_path,
                str(WORKSPACE_DIR),
                session_id=self.state.session_id,
            )
            if result.get("session_id"):
                self.state.session_id = result["session_id"]
        except Exception as exc:
            ts_print(f"[pr-ci-watch] monitoring failed (non-fatal): {exc}")

    def initialize(self):
        """Initialize state; all paths default to workspace/ under the project root."""
        if WORKSPACE_DIR.exists():
            shutil.rmtree(WORKSPACE_DIR)
        WORKSPACE_DIR.mkdir(parents=True)

        raw_vllm = (self.state.vllm_path
                    or os.getenv("VLLM_PATH")
                    or str(WORKSPACE_DIR / "repos" / "vllm"))
        raw_ascend = (self.state.vllm_ascend_path
                      or os.getenv("VLLM_ASCEND_PATH")
                      or str(WORKSPACE_DIR / "repos" / "vllm-ascend"))

        self.state.vllm_path = resolve_path(raw_vllm, "vllm")
        self.state.vllm_ascend_path = resolve_path(raw_ascend, "vllm-ascend")
        self.state.target_commit = (
            self.state.target_commit or os.getenv("VLLM_TARGET_COMMIT", "")
        )

        vllm_branch = run_git(self.state.vllm_path, "branch", "--show-current").strip()
        self.state.original_vllm_ref = vllm_branch or run_git(self.state.vllm_path, "rev-parse", "HEAD").strip()

        # Fix pre-commit hook permissions: git doesn't track +x, so gitleaks.sh
        # is not executable after checkout, causing spurious format.sh failures.
        gitleaks_script = Path(self.state.vllm_ascend_path) / ".github/workflows/scripts/gitleaks.sh"
        if gitleaks_script.exists():
            gitleaks_script.chmod(0o755)

        # NPU pool detection: pin ASCEND_RT_VISIBLE_DEVICES to the HBM-free
        # chips before anything schedules onto them (moved out of the workflow).
        pin_free_npu_chips()

        # Clone vllm-report knowledge base (shallow) for adapter context.
        # Non-fatal: if clone fails, adapter degrades to grep-based exploration.
        try:
            report_url = "https://github.com/vllm-ascend/vllm-report.git"
            report_target = WORKSPACE_DIR / "repos" / "vllm-report"
            if report_target.exists():
                shutil.rmtree(report_target)
            report_target.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", report_url, str(report_target)],
                check=True, capture_output=True, text=True,
            )
            self.state.vllm_report_path = str(report_target)
            ts_print(f"\n[init] vllm-report cloned to {report_target}")

            # Install mcp dependency for vllm-report's MCP server.
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q",
                 "mcp>=2.0.0", "anyio>=4.0.0"],
                capture_output=True, text=True,
            )

            # Write opencode.jsonc to vllm-ascend repo root (flow's cwd),
            # registering vllm-report MCP server.  opencode auto-reads this
            # config file from cwd, so the adapter can call vllm-report's
            # MCP tools (get_adaptation_guide, get_cross_project_mapping,
            # search_analysis, etc.) on-demand during adaptation.  The
            # provider block extends opencode's model catalog with
            # deepseek-flash — models.dev does not list it yet, so without
            # this entry `--model deepseek/deepseek-flash` fails to resolve.
            # OPENCODE_CONFIG points at this file, so it takes precedence
            # over the global opencode config; the provider baseURL belongs
            # here too when AI_REVIEW_API names a gateway.
            deepseek_provider: dict = {
                "models": {
                    # The flow default and the workflow's MAIN2MAIN_MODEL
                    # default both need a catalog entry.
                    "deepseek-flash": {},
                    "deepseek-v4.1-flash": {},
                }
            }
            api_base = os.getenv("AI_REVIEW_API", "").strip()
            if api_base:
                deepseek_provider["options"] = {"baseURL": api_base}
            opencode_config = {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "deepseek": deepseek_provider
                },
                "mcp": {
                    "vllm-report": {
                        "type": "local",
                        "command": [
                            sys.executable,
                            "-m",
                            "src.mcp_server_app",
                            "--data-dir",
                            str(report_target / "data"),
                            "--ascend-repo-path",
                            str(self.state.vllm_ascend_path),
                        ],
                        # cwd must be the vllm-report repo root so Python
                        # finds the `src` package (python -m src.mcp_server_app
                        # requires the package to be importable from cwd).
                        # Per vllm-report/docs/mcp-usage-guide.md.
                        "cwd": str(report_target),
                        "enabled": True,
                    }
                }
            }
            # Write opencode config to BOTH the global config dir and the
            # vllm-ascend repo root:
            #  1. ~/.config/opencode/opencode.jsonc — opencode's global config
            #     (user-verified locally: .jsonc works in this location).
            #  2. <repo root>/opencode.json + OPENCODE_CONFIG env var —
            #     belt-and-suspenders; OPENCODE_CONFIG is opencode's explicit
            #     custom-config path, guaranteeing the file is read.
            # The MCP command embeds absolute /tmp paths, so the repo-root
            # file MUST NOT be committed into the adaptation PR.  The first
            # step commit runs `git add -A`, which would stage it — append to
            # .git/info/exclude so git never tracks it.
            # Global config: merge (don't clobber) any existing user config.
            global_cfg_dir = Path.home() / ".config" / "opencode"
            global_cfg_path = global_cfg_dir / "opencode.jsonc"
            global_cfg_dir.mkdir(parents=True, exist_ok=True)
            if global_cfg_path.exists():
                try:
                    global_cfg = json.loads(global_cfg_path.read_text(encoding="utf-8"))
                    if not isinstance(global_cfg, dict):
                        global_cfg = {}
                except (json.JSONDecodeError, OSError):
                    global_cfg = {}
            else:
                global_cfg = {}
            global_cfg.setdefault("mcp", {})
            global_cfg["mcp"]["vllm-report"] = opencode_config["mcp"]["vllm-report"]
            global_cfg_path.write_text(
                json.dumps(global_cfg, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            # Project root config (belt-and-suspenders + OPENCODE_CONFIG).
            opencode_config_path = Path(self.state.vllm_ascend_path) / "opencode.json"
            opencode_config_path.write_text(
                json.dumps(opencode_config, indent=2) + "\n", encoding="utf-8"
            )
            # Set OPENCODE_CONFIG so opencode definitely reads this file
            # (opencode's custom-config path, highest precedence).
            os.environ["OPENCODE_CONFIG"] = str(opencode_config_path)
            # .git/info/exclude (not .gitignore) - local-only, doesn't pollute
            # the repo or the PR diff.  Also excludes generated tool artifacts
            # (torch_compile_debug/ etc.) so they can never enter a step
            # commit, the gate checks, or the PR diff.
            exclude_file = Path(self.state.vllm_ascend_path) / ".git" / "info" / "exclude"
            exclude_patterns = ["opencode.json", *GENERATED_ARTIFACT_DIRS]
            try:
                exclude_content = exclude_file.read_text(encoding="utf-8")
                missing = [p for p in exclude_patterns if p not in exclude_content]
                if missing:
                    exclude_file.write_text(
                        exclude_content.rstrip() + "\n" + "\n".join(missing) + "\n",
                        encoding="utf-8",
                    )
            except OSError:
                # .git/info/exclude not writable - append to .gitignore instead
                # so opencode.json still doesn't get committed into the PR.
                gitignore_path = Path(self.state.vllm_ascend_path) / ".gitignore"
                try:
                    gi_content = gitignore_path.read_text(encoding="utf-8")
                    missing = [p for p in exclude_patterns if p not in gi_content]
                    if missing:
                        gitignore_path.write_text(
                            gi_content.rstrip() + "\n" + "\n".join(missing) + "\n",
                            encoding="utf-8",
                        )
                        ts_print("[init] added patterns to .gitignore (exclude not writable)")
                except OSError:
                    ts_print("[init] WARNING could not ignore opencode.json - "
                             "it may be committed into the PR!")
            ts_print(f"\n[init] vllm-report MCP server registered in "
                     f"{global_cfg_path} (global) + {opencode_config_path} "
                     f"(OPENCODE_CONFIG={os.environ['OPENCODE_CONFIG']})")
            # Verify the MCP server actually starts with the same command
            # opencode will use (python -m src.mcp_server_app from the
            # vllm-report root).  A stdio server stays alive waiting on stdin.
            # IMPORTANT: pipe stdin (stdin=PIPE) — if the child inherits the
            # parent's stdin (closed /dev/null in CI), the stdio server reads
            # EOF and exits 0 immediately, falsely reporting "FAILED".  With
            # stdin held open, an alive process after a few seconds = OK.
            # NOTE: do NOT use communicate() here — it CLOSES the stdin
            # pipe, the stdio server reads EOF and exits 0 (the false
            # "FAILED" we saw in the first PR #13657 run).  wait() keeps
            # stdin open; a TimeoutExpired means the server is alive.
            try:
                vproc = subprocess.Popen(
                    [sys.executable, "-m", "src.mcp_server_app",
                     "--data-dir", str(report_target / "data"),
                     "--ascend-repo-path", str(self.state.vllm_ascend_path)],
                    cwd=str(report_target), stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    rc = vproc.wait(timeout=5)
                    # Process exited within 5s = startup FAILED.
                    vstderr = ""
                    if vproc.stderr:
                        vstderr = vproc.stderr.read().strip()
                    ts_print(f"[init] WARNING vllm-report MCP server FAILED "
                             f"to start (exit={rc}): {vstderr[:300]}")
                except subprocess.TimeoutExpired:
                    # Still alive after 5s waiting on stdin = startup OK.
                    ts_print("[init] vllm-report MCP server startup verified "
                             "OK (alive 5s waiting on stdio)")
                    vproc.kill()
                    vproc.wait()
                    if vproc.stderr:
                        vproc.stderr.close()
            except OSError as e:
                ts_print(f"[init] WARNING vllm-report MCP server FAILED to "
                         f"start: {e}")
        except (subprocess.CalledProcessError, OSError) as e:
            self.state.vllm_report_path = ""
            ts_print(f"\n[init] vllm-report clone failed (adapter will use grep): {e}")

        # Rebase the accumulated baseline onto main BEFORE computing the
        # squash baseline.  The workflow used to do this in shell and abort
        # silently on conflict (run #323: 11-day range, 21 steps, 5h28m);
        # conflicts now go to the adapter-rebase role and the result is
        # verified deterministically.  Runs without the env var (local CLI)
        # are untouched.
        self._run_baseline_rebase()

        # PR-level squash baseline.  schedule_main2main.yaml pins
        # refs/remotes/upstream/main to the upstream SHA this run's branch was
        # rebased onto — exactly the PR base.  Using the checkout HEAD instead
        # leaves previous runs' sync commits (accumulated one per run on the
        # reused main2main_baseline) BELOW the baseline, so the PR grows one
        # commit per run (PR #13767 had 4).  Fall back to HEAD when
        # upstream/main is unavailable (local runs) or not an ancestor.
        ascend_head = run_git(self.state.vllm_ascend_path, "rev-parse", "HEAD").strip()
        self.state.original_ascend_ref = resolve_squash_baseline(
            self.state.vllm_ascend_path, ascend_head)
        ts_print(f"[init] squash baseline: {self.state.original_ascend_ref[:12]} "
                 f"(HEAD={ascend_head[:12]})")

        # Prepare a git worktree of vllm at the PINNED RELEASE tag (read
        # from vllm-ascend's .github/vllm-release-tag.commit, e.g.
        # "v0.28.0") so pre_ci/gate can validate BOTH vllm lanes.  CI runs
        # mypy + cpu-ut on the main pin only, so release-lane breakage
        # (signature drift, unguarded main-only imports) otherwise surfaces
        # only in the e2e matrix (PR #16296: 7 failed jobs).  Non-fatal:
        # failure degrades to main-only validation.
        self._prepare_release_worktree()

    def _run_baseline_rebase(self) -> None:
        """Rebase the baseline checkout onto upstream main inside the flow.

        ``schedule_main2main.yaml`` no longer rebases in shell: it checks the
        baseline out and passes the upstream SHA via
        ``MAIN2MAIN_BASELINE_REBASE_SHA``.  Conflicts are handed to the
        ``adapter-rebase`` role and the result is verified deterministically
        (pins unchanged, ``.github/`` surface unchanged, no markers, valid
        syntax).  On failure the rebase is aborted and the run either stops
        (default, ``MAIN2MAIN_BASELINE_STRICT=1``) or continues in fresh mode
        (``=0``).  The outcome this replaces is the silent one: run #323
        aborted a conflicting rebase, fell back to main's 2026-11-24 pin and
        spent 5h28m planning 21 steps over 11 days.
        """
        upstream_sha = os.getenv("MAIN2MAIN_BASELINE_REBASE_SHA", "").strip()
        if not upstream_sha:
            return
        ts_print(f"\n[init] baseline rebase onto {upstream_sha[:12]}")
        result = rebase_baseline(self.state.vllm_ascend_path,
                                 upstream_sha=upstream_sha)
        self.state.baseline_rebase = result.to_dict()
        if not result.ok:
            raise RuntimeError(
                f"baseline rebase failed ({result.mode}): "
                f"{result.detail or 'no detail'}; evidence: "
                f"{result.artifacts_dir}")
        if result.use_fresh:
            ts_print(f"[init] baseline rebase: continuing in FRESH mode "
                     f"({result.mode}) — {result.detail}")
        else:
            ts_print(f"[init] baseline rebase: {result.mode} "
                     f"(pin {result.resolved_pin[:12] or '-'})")

    def _prepare_release_worktree(self) -> None:
        """Worktree of the pinned release tag for dual-lane validation.

        Reads the raw tag from vllm-ascend's tag file directly — NOT
        state.release_tag, which is set later, in
        analyze_commit_and_plan_step.  Two tag forms are needed: the raw
        "v0.28.0" for git, and lstrip("v") for the VLLM_VERSION env
        (ut_check sets it; detect_commits strips the same way).
        """
        self.state.vllm_release_path = ""
        try:
            ascend_repo = Path(self.state.vllm_ascend_path)
            tag_file = ascend_repo / ".github" / "vllm-release-tag.commit"
            if not tag_file.exists():
                ts_print("[init] no vllm-release-tag.commit — release-lane "
                         "checks skipped")
                return
            raw_tag = tag_file.read_text(encoding="utf-8").strip()
            if not raw_tag:
                ts_print("[init] empty vllm-release-tag.commit — "
                         "release-lane checks skipped")
                return
            vllm_repo = Path(self.state.vllm_path)
            release_worktree = WORKSPACE_DIR / "repos" / "vllm-release"
            if release_worktree.exists():
                shutil.rmtree(release_worktree)
            # Fetch the tag if not present (depth 1 keeps it fast).  The
            # clone typically has neither the release tag nor the commit
            # it points to.
            subprocess.run(
                ["git", "fetch", "--depth", "1", "origin",
                 f"refs/tags/{raw_tag}:refs/tags/{raw_tag}"],
                cwd=str(vllm_repo), capture_output=True, text=True,
                timeout=300,
            )
            subprocess.run(
                ["git", "worktree", "add", "-f", "--detach",
                 str(release_worktree), raw_tag],
                cwd=str(vllm_repo), capture_output=True, text=True,
                timeout=120, check=True,
            )
            self.state.vllm_release_path = str(release_worktree)
            ts_print(f"\n[init] vllm release worktree at {release_worktree} "
                     f"({raw_tag}) for dual-lane validation")
        except (subprocess.CalledProcessError, OSError) as e:
            self.state.vllm_release_path = ""
            ts_print(f"[init] WARNING vllm release worktree failed ({e}) — "
                     "release-lane checks will self-skip")

    def _cleanup_release_worktree(self) -> None:
        """Remove the vllm release worktree created in initialize."""
        if not self.state.vllm_release_path:
            return
        try:
            subprocess.run(
                ["git", "worktree", "remove", "-f",
                 self.state.vllm_release_path],
                cwd=self.state.vllm_path, capture_output=True, text=True,
                timeout=60,
            )
            ts_print("[init] removed vllm release worktree")
        except (subprocess.CalledProcessError, OSError) as e:
            ts_print(f"[init] WARNING failed to remove release worktree: {e}")
        self.state.vllm_release_path = ""

    def _release_gate_path(self) -> str | None:
        """Release worktree path for the dual-lane checks, or None.

        MAIN2MAIN_RELEASE_GATE=0 keeps the worktree (cheap) but the checks
        receive None so every release-lane pass self-skips.
        """
        if os.environ.get("MAIN2MAIN_RELEASE_GATE", "1").lower() in (
                "0", "false", "no", "off"):
            return None
        return self.state.vllm_release_path or None

    def analyze_commit_and_plan_step(self) -> Literal["HasCommit", "HasNoCommit"]:
        vllm_path = Path(self.state.vllm_path)
        vllm_ascend_path = Path(self.state.vllm_ascend_path)

        # The workspace outlives a single job (the workflow only cleans
        # /tmp/main2main), so drop any snapshot a previous run recorded
        # before the checks below can read it.  The kickoff re-records one.
        reset_base_snapshots()

        # generate detect.json in workspace
        result, has_commit = detect(vllm_path, vllm_ascend_path,
                                    self.state.target_commit or None)
        self.state.release_tag = result.get("compat_tag") or ""
        self.state.base_commit = result.get("base_commit", "")
        self.state.target_commit = result["target_commit"]
        self.state.interface_report = ""
        self.state.interface_report_sha256 = ""
        self.state.interface_scan_failed = False

        (WORKSPACE_DIR / DETECT_FILE).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        ts_print(f"[analyze] base={result['base_commit'][:8]}  "
              f"target={result['target_commit'][:8]}")

        if not has_commit:
            return HasNoCommit

        # The existing kickoff job owns detection too. This is deliberately
        # outside adaptation/QA retry loops and uses the exact detected range.
        self._scan_interface_report(vllm_path, vllm_ascend_path)

        # generate steps.json in workspace
        plan = run_plan(vllm_path, result["base_commit"], result["target_commit"],
                        vllm_report_path=Path(self.state.vllm_report_path) if self.state.vllm_report_path else None,
                        ascend_path=Path(self.state.vllm_ascend_path))
        self.state.steps = plan["steps"]
        self.state.total_steps = len(plan["steps"])

        (WORKSPACE_DIR / STEPS_FILE).write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        if self.state.total_steps == 0:
            return HasNoCommit

        ts_print(f"[analyze] planned {self.state.total_steps} step(s) covering "
              f"{plan['total_commits']} commit(s).")
        # Print step plan without upstream_patch (it's verbose and already on disk)
        steps_preview = []
        for s in plan["steps"]:
            sp = dict(s)
            sp.pop("upstream_patch", None)
            steps_preview.append(sp)
        ts_print(json.dumps(steps_preview, indent=2, ensure_ascii=False))
        emit_plan_summary(plan)

        # generate every step folder in workspace
        for index in range(self.state.total_steps):
            step = self.state.steps[index]
            step_dir = WORKSPACE_DIR / STEPS_DIR / step["id"]
            step_dir.mkdir(parents=True, exist_ok=True)
            (step_dir / VLLM_GIT_PATCH_FILE).write_text(step["upstream_patch"], encoding="utf-8")
            (step_dir / VLLM_GIT_CHANGED_FILES).write_text(step["changed_files"], encoding="utf-8")
            (step_dir / UPSTREAM_COMMITS_FILE).write_text(
                step.get("commits_md", ""), encoding="utf-8")

        # Snapshot the base tree's known-failing UT node IDs ONCE per run.
        # Runs consume a moving vllm main; a fresh-mode step can start from
        # a base whose CPU-UT batch already fails (run 38383045302: step-1
        # burned all 5 attempts on failures the adapter proved pre-existing
        # on the pristine base pairing, with no exemption channel).  Only
        # at the true kickoff (no step completed, first attempt) is the
        # pairing vllm@base + ascend@kickoff — later, the tree belongs to
        # the steps in flight and must not be repositioned.
        if self.state.current_step == 0 and self.state.retry_count == 0:
            try:
                run_git(vllm_path, "checkout", self.state.base_commit)
                compute_base_ut_baseline(vllm_ascend_path, vllm_path)
                compute_base_broken_imports(
                    vllm_ascend_path, vllm_path,
                    self.state.vllm_release_path or None)
                compute_base_mypy_issues(
                    vllm_ascend_path, vllm_path,
                    self.state.vllm_release_path or None)
            except Exception as exc:  # noqa: BLE001 — never kill the run here
                ts_print(f"[analyze] base-tree UT baseline snapshot failed: {exc}")

        return HasCommit

    def has_no_commit(self):
        ts_print("[done] 仓库已同步，无需适配，流程结束。")

    def process_steps(self):
        ascend_path = self.state.vllm_ascend_path
        # No-op fix-loop detection: the diff sha the last e2e round actually
        # tested, and whether we already warned about an unchanged fix.
        last_tested_diff_sha = ""
        noop_fix_retried = False
        # e2e stop-loss: the failing set (blocking suites + the exact failed
        # cases) of the previous e2e round, and how many consecutive rounds
        # have reported it unchanged.  An unchanged set means the adapter's
        # change did not move the outcome — but a single repeat is no longer
        # fatal: with reduced fix rounds an extra attempt costs ~3 min, and
        # run 41014231793 lost a whole run to a one-shot verdict (run
        # 34018086282's three full rounds on the same whisper OOM, ~7h, are
        # what the ORIGINAL rule was calibrated against).
        last_e2e_blocking: list[str] | None = None
        last_e2e_cases: list[str] | None = None
        identical_e2e_rounds = 0
        stoploss_rounds = _e2e_stop_loss_rounds()
        self._last_e2e_blocking: list[str] | None = None
        self._last_e2e_cases: list[str] | None = None
        # Cases the NEXT fix round must re-run (set by _run_e2e_test).
        self._e2e_retry_cases: list[str] = []
        while self.state.current_step < self.state.total_steps:
            step = self.state.steps[self.state.current_step]
            step_id = step["id"]

            if not self._ai_analysis():
                # Adaptation could not pass pre_ci + critic after 5 attempts.
                # Discard the broken working-tree changes and fall through to
                # generate_final_post / push with whatever passed in prior steps.
                ts_print(f"[process_steps] {step_id}: ai_analysis exhausted retries, "
                         f"reverting to last committed state")
                self._revert_working_tree(f"step {step_id} ai_analysis exhausted")
                # Partial success: steps before this one passed pre_ci +
                # e2e and stay committed — the final gate (against the last
                # verified vllm) decides whether that partial adaptation is
                # shippable as a PR instead of discarding it wholesale.
                self.state.final_status = UpgradePartial
                return

            # A fix round (retry_count > 0) whose diff is byte-identical to
            # the one the previous e2e round already failed can only
            # reproduce the same result.  First occurrence: warn the adapter
            # (env-flake claims now need per-failure evidence) and re-analyze
            # WITHOUT burning another e2e round.  Second occurrence: no
            # progress is possible — fail the step.
            if self.state.retry_count > 0:
                diff_sha = self._working_tree_diff_sha(ascend_path)
                if diff_sha and diff_sha == last_tested_diff_sha:
                    if noop_fix_retried:
                        ts_print(f"[process_steps] {step_id}: fix attempt made "
                                 f"no diff change again ({diff_sha[:12]}) — "
                                 f"same code cannot fix the same e2e failures, "
                                 f"giving up")
                        self._revert_working_tree(
                            f"step {step_id} no-op fix loop")
                        self.state.final_status = UpgradePartial
                        return
                    step_dir = WORKSPACE_DIR / STEPS_DIR / step["id"]
                    warn_path = step_dir / "zero-progress-fix-warning.txt"
                    warn_path.parent.mkdir(parents=True, exist_ok=True)
                    warn_path.write_text(
                        ZERO_PROGRESS_FIX_WARNING.format(
                            round=self.state.retry_count, sha=diff_sha[:12]),
                        encoding="utf-8")
                    self.state.test_errors = [str(warn_path)] + list(
                        self.state.test_errors)
                    noop_fix_retried = True
                    ts_print(f"[process_steps] {step_id}: fix attempt changed "
                             f"nothing (diff {diff_sha[:12]} already tested "
                             f"and failed) — re-analyzing with a warning, "
                             f"no e2e")
                    continue
                noop_fix_retried = False

            # No-op step (adapter found no vllm-ascend code change): skip
            # the per-step e2e and move straight to the next step's
            # adaptation.  The commit still lands (the verified.commit
            # bump), but last_step_e2e_passed stays False, so the final
            # quality gate runs the regression e2e ONCE for the whole
            # streak of no-op steps — the only validation their untested
            # "no change needed" judgment ever gets.  N no-op steps cost
            # one gate e2e round, not N (user ruling 2026-10-15).
            if self.state.last_step_is_noop and self.state.retry_count == 0:
                ts_print(f"[process_steps] {step_id}: adapter marked step as "
                         f"no-op (no vllm-ascend code change), skipping e2e")
                # Commit the verified.commit bump + any adapter artifacts
                # (e.g. step_summary.md is untracked, no commit needed for it).
                run_git(ascend_path, "add", "-A")
                subprocess.run(["git", "commit", "-s", "-m",
                                 f"main2main: step {step_id} ({step['end_commit'][:8]})"],
                                cwd=ascend_path, capture_output=True)
                self.state.current_step += 1
                self.state.retry_count = 0
                self.state.last_verified_commit = self.state.cur_vllm_commit
                self.state.last_step_e2e_passed = False  # gate owes this run one e2e
                last_e2e_blocking = None
                last_e2e_cases = None
                identical_e2e_rounds = 0
                self._e2e_retry_cases = []
                continue

            last_tested_diff_sha = self._working_tree_diff_sha(ascend_path)
            test_pass = self._run_e2e_test()
            if not test_pass:
                cur_blocking = list(self._last_e2e_blocking or [])
                cur_cases = list(self._last_e2e_cases or [])
                if not (cur_blocking or cur_cases):
                    # No usable failing set (an aggregate error with no suite
                    # record): the stop-loss has nothing to compare against,
                    # so let the round budget decide instead of pretending
                    # the picture is unchanged.
                    identical_e2e_rounds = 0
                    last_e2e_blocking = None
                    last_e2e_cases = None
                elif (last_e2e_blocking is not None
                        and cur_blocking == last_e2e_blocking
                        and cur_cases == last_e2e_cases):
                    identical_e2e_rounds += 1
                else:
                    identical_e2e_rounds = 1
                if cur_blocking or cur_cases:
                    last_e2e_blocking = cur_blocking
                    last_e2e_cases = cur_cases
                if identical_e2e_rounds >= stoploss_rounds:
                    ts_print(f"[process_steps] {step_id}: e2e failing set "
                             f"unchanged for {identical_e2e_rounds} round(s) "
                             f"({len(cur_blocking)} suite(s), "
                             f"{len(cur_cases)} case(s): "
                             f"{', '.join(cur_blocking[:3])}) — fix not "
                             f"converging, stop-loss before burning another "
                             f"e2e round")
                    self._revert_working_tree(
                        f"step {step_id} e2e stop-loss (unchanged failing set)")
                    self.state.final_status = UpgradePartial
                    return
            else:
                identical_e2e_rounds = 0
                last_e2e_blocking = None
                last_e2e_cases = None
            if test_pass:
                # The step needed >=1 E2E fix round (retry_count >= 1): the
                # first adaptation wasn't right — record it as a lesson so
                # future runs fix it in one pass (persisted + pushed at the
                # end of the run by persist_lessons).
                if self.state.retry_count >= 1:
                    submit_step_lesson(self.state.vllm_report_path, step_id)
                # Commit the successful adaptations so they survive a future
                # step failure and become part of the baseline for the next run.
                run_git(ascend_path, "add", "-A")
                subprocess.run(["git", "commit", "-s", "-m",
                                f"main2main: step {step_id} ({step['end_commit'][:8]})"],
                               cwd=ascend_path, capture_output=True)
                self.state.current_step += 1
                self.state.retry_count = 0
                self.state.last_verified_commit = self.state.cur_vllm_commit
                last_e2e_blocking = None
                last_e2e_cases = None
                self._e2e_retry_cases = []
                continue
            else:
                self.state.retry_count += 1
                if self.state.retry_count >= _MAX_E2E_ROUNDS:
                    # Revert the broken adaptation (passed pre_ci/critic but
                    # failed e2e) so it doesn't leak into generate_final_post's
                    # squash via `git add -A`. Same revert as Path A above.
                    ts_print(f"[process_steps] {step_id}: e2e exhausted retries, "
                             f"reverting to last committed state")
                    self._revert_working_tree(f"step {step_id} e2e exhausted")
                    self.state.final_status = UpgradePartial
                    return
                continue
        self.state.final_status = UpgradeCompleted

    def _working_tree_diff_sha(self, ascend_path: str) -> str:
        """Stable sha256 of the working-tree diff vs HEAD ("" when git fails).

        Same basis as _capture_step_patch (git add -N + git diff HEAD) and as
        the reviewer's "Diff is unchanged since my last review" check, so an
        unchanged sha means the adapter truly reproduced the same diff.

        The sha is taken over RAW bytes: decoding first would both raise on a
        non-UTF-8 blob (run 47524837508's gate death) and collapse two
        different dirty trees into one sha under ``errors="replace"``.
        """
        try:
            subprocess.run(["git", "add", "-N", "."], cwd=ascend_path,
                           capture_output=True, check=True)
            diff = run_git_bytes(ascend_path, "diff", "HEAD")
        except Exception:  # noqa: BLE001 — a sha failure must never kill a gate
            return ""
        return hashlib.sha256(diff).hexdigest()

    def _snapshot_untracked(self, ascend_path: str) -> set[str]:
        """Untracked paths present BEFORE an e2e run (quarantine baseline)."""
        if not ascend_path:
            return set()
        try:
            return untracked_paths(Path(ascend_path))
        except OSError:
            return set()

    def _quarantine_test_artifacts(self, ascend_path: str, before: set[str],
                                   evidence_dir: Path | None,
                                   label: str) -> None:
        """Keep files the just-finished e2e run dropped out of the diff.

        The e2e pytest process runs with ``cwd`` = the vllm-ascend root, so
        engine crash dumps / compile output land in the tree; ``git add -N .``
        then pulls their CONTENT into ``git diff HEAD``.  A ~1.9 MB non-UTF-8
        artifact is what killed run 47524837508's gate one second after the
        adapter's fix returned (4/4 steps adapted, no PR).  Bracketing the run
        catches the artifact without naming it in GENERATED_ARTIFACT_DIRS.
        """
        if not ascend_path:
            return
        try:
            new = quarantine_untracked(Path(ascend_path), before)
        except OSError as exc:
            ts_print(f"[quarantine] WARNING {label}: {exc}")
            return
        if not new:
            return
        shown = ", ".join(new[:5]) + (" …" if len(new) > 5 else "")
        ts_print(f"[quarantine] {label}: {len(new)} untracked artifact(s) "
                 f"kept out of the adaptation diff: {shown}")
        if evidence_dir is None:
            return
        try:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            path = evidence_dir / TEST_ARTIFACT_QUARANTINE_FILE
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"## {label}\n\n")
                fh.write("\n".join(f"- `{p}`" for p in new) + "\n\n")
        except OSError:
            pass

    def _write_pre_ci_tree_events(self, step_dir: Path,
                                  events: list[dict]) -> Path | None:
        """Persist the accumulated tree-mutation evidence for this step.

        Returns the artifact path, or None when nothing was detected.  The file
        is rewritten on every attempt so it always carries the full history,
        and it is attached to the adapter's error content on a failing round —
        without it the adapter re-emits a fix that a `--fix` hook already
        reverted (run 46925603949: ruff B010 rewrote
        `setattr(mod, "OpaqueBase", X)` back to `mod.OpaqueBase = X` on every
        round and mypy re-reported the same two `[attr-defined]` errors until
        the pre_ci budget ran out with 0 steps done → no PR).
        """
        if not events:
            return None
        lines = [
            "# pre_ci tree events — the adapter's tree did not survive the checks",
            "",
            "`format.sh ci` runs pre-commit with `--fix` hooks, so a GREEN",
            "`format` check can still have rewritten the working tree. mypy/UT",
            "then verify the rewritten tree, not the adapter's one — when the",
            "rewrite lands on the adapter's own hunks the fix is silently gone",
            "and the next round looks like a no-progress retry.",
            "",
            "Shape BOTH checks accept: never `setattr(obj, \"CONST\", value)`",
            "to dodge mypy — ruff `B010` (enabled by vllm-ascend's",
            "`[tool.ruff.lint] select = [\"B\", ...]`) rewrites it back to",
            "`obj.CONST = value` with `--fix`. Use `obj.__dict__[\"CONST\"] =",
            "value`, `ModuleType(...)` with `__dict__.update({...})`, or a",
            "`vllm_version_is` guarded branch at the call site.",
            "",
        ]
        for ev in events:
            lines.append(f"## attempt {ev.get('attempt')} — {ev.get('kind')}")
            lines.append("")
            lines.append(str(ev.get("detail", "")))
            if ev.get("files"):
                lines.append("")
                lines.append("rewritten file(s): "
                             + ", ".join(f"`{p}`" for p in ev["files"]))
            if ev.get("hooks"):
                lines.append("")
                lines.append("hook(s): " + ", ".join(ev["hooks"]))
            if ev.get("report"):
                lines.append("")
                lines.append(f"hook evidence: `{ev['report']}`")
            lines.append("")
        path = step_dir / PRE_CI_TREE_EVENTS_FILE
        try:
            path.write_text("\n".join(lines), encoding="utf-8")
        except OSError as exc:
            ts_print(f"[ai_analysis] WARNING could not write tree events: {exc}")
            return None
        return path

    def _capture_step_patch(self, ascend_path: str, step_dir: Path,
                            step_id: str) -> None:
        """Capture the working-tree diff as step_target.patch and set state.

        Used by the no-adaptation branches (SKIP_AI_ANALYSIS / empty upstream
        patch) where cur_patch_path must point at an existing file - run_tests'
        setup_env exits if the patch is missing.
        """
        subprocess.run(["git", "add", "-N", "."], cwd=ascend_path,
                       capture_output=True)
        # Byte-exact: run_tests applies this patch later, so a lossy decode
        # would corrupt any non-UTF-8 hunk.
        (step_dir / EACH_STEP_TARGET_PATCH_FILE).write_bytes(
            run_git_bytes(ascend_path, "diff", "HEAD"))
        ascend_head = run_git(ascend_path, "rev-parse", "HEAD").strip()
        step = self.state.steps[self.state.current_step]
        self.state.cur_vllm_commit = step["end_commit"]
        self.state.cur_ascend_commit = ascend_head
        self.state.cur_patch_path = str(step_dir / EACH_STEP_TARGET_PATCH_FILE)
        # No adaptation changes - clear stale changed_files from a prior step
        # so e2e test selection doesn't filter by the wrong files.
        self.state.changed_files = []

    def _revert_working_tree(self, reason: str) -> None:
        """Discard uncommitted working-tree changes (broken adaptations or
        failed gate fixes) so they don't leak into generate_final_post's
        squash via `git add -A`."""
        ts_print(f"[flow] reverting working tree: {reason}")
        # reset -q clears the index (staged content + `git add -N` intent-to-add
        # entries) that checkout/clean don't remove.
        run_git(self.state.vllm_ascend_path, "reset", "-q")
        run_git(self.state.vllm_ascend_path, "checkout", "--", ".")
        subprocess.run(["git", "clean", "-fd"],
                       cwd=self.state.vllm_ascend_path, capture_output=True)

    def _final_quality_gate(self) -> bool:
        """Run format + mypy on final diff; fix + re-run e2e on failure.

        Returns True if quality gate passes (possibly after fixes), False if
        the budgets are exhausted without passing.

        Two budgets, consumed independently:
        - 5 adapter-fix rounds for static (format/mypy/UT) and
          release-smoke (own-diff) failures; the
          static re-run after the last fix VERIFIES it (a fix that never
          gets re-checked is indistinguishable from failure — run
          31691299310's attempt-3 fix was correct and PR CI passed, but the
          gate had already exhausted).
        - 4 gate-e2e entries.  The gate's main e2e IS the extended
          coverage set now (2026-09-15 merge, _run_gate_e2e): 32 cases
          whose failures are triaged — one delta re-run absorbs flakes;
          tracebacks entirely outside the adaptation diff are
          upstream-inherited; own-diff failures enter adapter-fix rounds
          that re-run ONLY the failed suites.  Since the 2026-10-15
          ruling every red verdict BLOCKS the gate — inherited, exhausted
          fix budget, stop-loss, time budget, own-diff collection errors,
          static_failed, error are all recorded for diagnosis and none of
          them ships a PR (this reverses the 2026-09-20 record-and-push
          tolerance; a red gate no longer defers to upstream PR CI).
          MAIN2MAIN_EXTENDED_E2E=0 falls back to the legacy 23-case
          regression e2e (same-tree flake retry + revert on determinism).
          Static checks are memoized by working-tree diff sha (HEAD never
          changes during the gate, so the diff sha identifies the tree);
          the gate e2e is memoized the same way — a green tree is not
          re-run until the tree changes; a red tree breaks the gate.
        """
        ascend_path = self.state.vllm_ascend_path
        vllm_path = self.state.vllm_path
        # Use a dedicated dir under workspace for quality_gate artifacts.
        gate_dir = WORKSPACE_DIR / "quality_gate"
        gate_dir.mkdir(parents=True, exist_ok=True)

        # Since the per-step statics were deferred (default), this gate is
        # the only mypy/CPU-UT executor in the run.  Both switches off means
        # neither ever runs — say so, loudly, instead of shipping a PR whose
        # only static evidence is a format pass.
        if (not _pre_ci_statics_enabled()
                and os.getenv("MAIN2MAIN_UT_GATE", "1").lower() in (
                    "0", "false", "no", "off")):
            ts_print("[final_quality_gate] WARNING: MAIN2MAIN_PRE_CI_STATICS=0 "
                     "and MAIN2MAIN_UT_GATE=0 — CPU-UT does not run anywhere "
                     "in this run")

        error_logs: list[str] = []
        static_passed_sha: str | None = None
        fixes_applied = False
        fix_rounds_left = 5
        # Reduced static re-runs: after a failed gate round, the next round
        # only re-runs the checks that failed (and, for UT, only the failed
        # node IDs).  A green reduced round is NOT certification — it is
        # confirmed with one full pass on the same tree (cost: 1 reduced +
        # 1 full, instead of 5 full rounds).  MAIN2MAIN_GATE_CONFIRM_FULL=0
        # skips the confirmation and accepts the blind spot.
        gate_scope: dict | None = None
        # The regression e2e is the last guarantee before push when the
        # cumulative state is unvalidated: the LAST step skipped its
        # per-step e2e (no-op judgment may be wrong) or failed.
        need_regression_e2e = not self.state.last_step_e2e_passed
        e2e_attempts_left = 4
        # MAIN2MAIN_EXTENDED_E2E=0 escapes to the legacy 23-case regression
        # e2e (same-tree flake retry + revert semantics, _run_e2e_test_for_
        # final_gate); the default routes through _run_gate_e2e.
        extended_e2e_enabled = os.getenv("MAIN2MAIN_EXTENDED_E2E", "1") == "1"
        # Gate-e2e memoization (same tree-sha pattern as the smoke below):
        # a passed tree is not re-run until the tree changes.  A red tree
        # never memoizes — it breaks the gate (2026-10-15 ruling).
        gate_e2e_passed_sha: str | None = None
        # Release-smoke memoization (same tree-sha pattern as the static
        # checks): a passed tree is not re-smoked until the tree changes;
        # a skipped round (no worktree, remote mode) also marks the tree
        # so it isn't retried every iteration.  A red tree breaks the gate.
        smoke_passed_sha: str | None = None
        smoke_suppressed_sha: str | None = None
        # Maintainability (shape) pass: at most TWO reviews per gate run —
        # the first verdict, then one confirmation after the rework round.
        # Findings are behaviour-neutral, so they never block: statics and
        # e2e own correctness.  Whatever survives is recorded in
        # state.style_risks and surfaced in the PR body.
        shape_reviews_left = 2
        shape_reviewed_sha: str | None = None

        while True:
            tree_sha = self._working_tree_diff_sha(ascend_path)
            if shape_reviews_left > 0 and tree_sha != shape_reviewed_sha:
                shape_reviews_left -= 1
                shape_issues, shape_report = self._gate_maintainability_review(
                    gate_dir)
                # Re-sha: the review itself never edits, but the sha also
                # guards against an identical tree being reviewed twice.
                shape_reviewed_sha = self._working_tree_diff_sha(ascend_path)
                if shape_issues and shape_reviews_left > 0 and shape_report:
                    ts_print("\n[final_quality_gate] maintainability rework "
                             "round: shape findings -> adapter-fix")
                    adapt = self._gate_adapter_fix("adapter-fix",
                                                   [shape_report], gate_dir)
                    # The shape fix edited an unrelated slice of the tree;
                    # a reduced static scope derived from the previous
                    # failure set no longer describes what needs re-checking.
                    gate_scope = None
                    if getattr(adapt, "fatal_reason", ""):
                        # The rework never ran — record it and let the
                        # statics below decide; looping would just repeat
                        # the same rejected request.
                        self._record_gate_adapter_unavailable(
                            gate_dir, adapt.fatal_reason)
                        shape_reviews_left = 0
                    else:
                        fixes_applied = True
                        continue
                if shape_issues:
                    self.state.style_risks.extend(
                        f"gate: {issue}" for issue in shape_issues)
                    ts_print(f"[final_quality_gate] {len(shape_issues)} "
                             f"maintainability finding(s) survived the rework "
                             f"round — recorded for the PR body")
            if tree_sha != static_passed_sha:
                passed, new_error_logs = run_final_quality_gate(
                    ascend_path=ascend_path,
                    vllm_path=vllm_path,
                    log_dir=gate_dir,
                    release_tag=self.state.release_tag,
                    vllm_release_path=self._release_gate_path(),
                    scope=gate_scope,
                )
                if not passed:
                    error_logs = new_error_logs
                    if fix_rounds_left == 0:
                        # Verification run for the last fix — no further
                        # fix round.
                        break
                    next_scope = failed_scope_from(
                        gate_dir / "quality_gate.json")
                    if not next_scope:
                        # Nothing an adapter can act on: either every failed
                        # check reported a harness/environment error, or the
                        # JSON could not be read.  Burning 5 fix rounds on
                        # the environment is exactly run 47029546736's 18
                        # rounds of sitecustomize shims.
                        ts_print("[final_quality_gate] no actionable failure "
                                 "scope (harness/environment error or "
                                 "unreadable gate report) — not entering "
                                 "adapter-fix rounds")
                        break
                    attempt_no = 6 - fix_rounds_left
                    ts_print(f"\n[final_quality_gate] fix attempt "
                             f"{attempt_no}/5: FAILED -> adapter-fix "
                             f"(next round re-runs: "
                             f"{', '.join(next_scope.get('checks', []))}"
                             + (f", {len(next_scope.get('ut_nodes') or [])} "
                                f"UT node(s)" if next_scope.get("ut_nodes")
                                else "") + ")")
                    role = "adapter-fix"
                    ts_print(f"[final_quality_gate] opencode attempt "
                             f"{attempt_no}, role={role}")
                    pre_fix_sha = self._working_tree_diff_sha(ascend_path)
                    adapt = self._gate_adapter_fix(role, error_logs, gate_dir)
                    # Only a fatal whose tree did not move is "never ran"; an
                    # adapter that edited files before the API rejection did
                    # work, and that work must be re-verified normally.
                    if (getattr(adapt, "fatal_reason", "")
                            and self._working_tree_diff_sha(ascend_path)
                            == pre_fix_sha):
                        self._record_gate_adapter_unavailable(
                            gate_dir, adapt.fatal_reason)
                        break
                    fix_rounds_left -= 1
                    gate_scope = next_scope
                    fixes_applied = True
                    continue
                if gate_scope is not None:
                    # Reduced round went green: the checks it skipped (and
                    # the UT cases it did not re-run) are unproven on this
                    # tree, so certify with a full pass before trusting it.
                    if os.getenv("MAIN2MAIN_GATE_CONFIRM_FULL", "1") != "0":
                        ts_print("[final_quality_gate] reduced round passed — "
                                 "confirming with a full certification pass on "
                                 "the same tree")
                        gate_scope = None
                        continue
                    ts_print("[final_quality_gate] WARNING reduced round "
                             "passed and MAIN2MAIN_GATE_CONFIRM_FULL=0: the "
                             "skipped checks are NOT verified")
                    gate_scope = None
            # Re-sha after the run: format.sh auto-fix may have edited
            # files during the check.  (On a memo hit the recompute is a
            # no-op — the tree is unchanged by definition.)
            static_passed_sha = self._working_tree_diff_sha(ascend_path)
            if fixes_applied:
                # Gate fixes edited the tree — confirm they didn't break
                # functionality.
                need_regression_e2e = True

            if need_regression_e2e:
                if not extended_e2e_enabled:
                    # Legacy fallback (MAIN2MAIN_EXTENDED_E2E=0): the old
                    # 23-case regression e2e with same-tree flake retry and
                    # revert-on-determinism.
                    if e2e_attempts_left <= 0:
                        break
                    e2e_attempts_left -= 1
                    if not self._run_e2e_test_for_final_gate():
                        if e2e_attempts_left > 0:
                            # Same-tree retry first: a flaky regression must not
                            # discard the gate's fix work (a revert here would
                            # throw away exactly the edits that made static pass).
                            ts_print("[final_quality_gate] e2e regression - "
                                     "retrying once on the same tree (flake check)")
                            e2e_attempts_left -= 1
                            if self._run_e2e_test_for_final_gate():
                                ts_print("[final_quality_gate] same-tree retry "
                                         "PASSED — flake absorbed, no revert")
                                need_regression_e2e = False
                            else:
                                ts_print(f"[final_quality_gate] e2e regression is "
                                         f"deterministic - reverting gate fix "
                                         f"edits, {e2e_attempts_left} e2e "
                                         f"attempt(s) left")
                                self._revert_working_tree("gate e2e regression")
                                error_logs = [str(Path(gate_dir) / "quality_gate.json")]
                                continue
                        else:
                            ts_print("[final_quality_gate] e2e regression with "
                                     "no attempts left - reverting")
                            self._revert_working_tree("gate e2e regression")
                            error_logs = [str(Path(gate_dir) / "quality_gate.json")]
                            continue
                    need_regression_e2e = False
                else:
                    cur_sha = self._working_tree_diff_sha(ascend_path)
                    if cur_sha == gate_e2e_passed_sha:
                        # Same tree already green — don't re-run the wide
                        # set on a memo hit (a smoke fix round re-arms the
                        # regression e2e; only a tree change justifies
                        # another full entry).
                        need_regression_e2e = False
                    elif e2e_attempts_left <= 0:
                        break
                    else:
                        e2e_attempts_left -= 1
                        e2e = self._run_gate_e2e(gate_dir)
                        verdict = e2e.get("status")
                        if verdict in ("passed", "empty", "skipped",
                                       "tolerated"):
                            need_regression_e2e = False
                            if e2e.get("fixes_applied"):
                                fixes_applied = True
                                error_logs = (e2e.get("last_error_logs")
                                              or error_logs)
                                # The fix rounds were already
                                # statics-verified inside _run_gate_e2e —
                                # key the outer statics memo on that sha so
                                # they don't re-run.
                                verified = e2e.get("statics_verified_sha")
                                if verified:
                                    static_passed_sha = verified
                            gate_e2e_passed_sha = (
                                self._working_tree_diff_sha(ascend_path))
                        else:
                            # 2026-10-15 ruling: red e2e blocks the PR.
                            # inherited (root cause outside the diff),
                            # exhausted fix budgets, stop-loss, time
                            # budget, and own-diff collection errors are
                            # all recorded for diagnosis (gate_e2e_
                            # inherited.json, the PR body's Gate e2e line)
                            # — and none of them ships.  Reverses the
                            # 2026-09-20 record-and-push tolerance:
                            # upstream PR CI is no longer the verifier for
                            # a gate the flow already knows is red.
                            # ("tolerated" never reaches this branch: that
                            # verdict is already narrowed by
                            # MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES.)
                            ts_print(
                                f"[final_quality_gate] gate e2e {verdict} "
                                f"— recorded, BLOCKING: red e2e does not "
                                f"ship a PR (2026-10-15 ruling)")
                            error_logs = (e2e.get("last_error_logs") or [
                                str(Path(gate_dir) / GATE_E2E_RESULT_FILE)])
                            break

            # Release-tag smoke: once per tree, after the main-lane e2e is
            # green.  Memoized by tree sha; a skipped round (no worktree,
            # remote mode) also marks the tree so it isn't retried every
            # iteration.  Key on static_passed_sha (re-sha'd after the
            # static run, so it reflects format.sh's auto-fix edits) rather
            # than the pre-static tree_sha.
            if (static_passed_sha != smoke_passed_sha
                    and static_passed_sha != smoke_suppressed_sha):
                smoke = self._run_release_smoke(gate_dir)
                if smoke.get("skipped"):
                    smoke_suppressed_sha = static_passed_sha
                elif not smoke["passed"]:
                    # Same-tree retry once: a flaky engine-init failure must
                    # not trigger an adapter fix round.
                    ts_print("[final_quality_gate] release smoke failed - "
                             "retrying once on the same tree (flake check)")
                    smoke = self._run_release_smoke(gate_dir)
                if not smoke.get("skipped"):
                    if smoke["passed"]:
                        smoke_passed_sha = static_passed_sha
                    else:
                        verdict, root_files = self._classify_smoke_failure(smoke)
                        if verdict == "inherited":
                            # Recorded for diagnosis, and — 2026-10-15
                            # ruling — blocking: red e2e does not ship.
                            ts_print(f"[final_quality_gate] release smoke failure is "
                                     f"UPSTREAM-INHERITED (root cause in "
                                     f"{', '.join(root_files[:3])} — none of them "
                                     f"is in this adaptation's diff); recorded, "
                                     f"BLOCKING")
                            self._record_inherited_smoke(smoke, gate_dir,
                                                         root_files)
                            error_logs = smoke["detail_files"] or [
                                str(Path(gate_dir)
                                    / "final-quality-gate-release-smoke"
                                    / "tests" / "round-0-result.json")]
                            break
                        elif fix_rounds_left == 0:
                            break
                        else:
                            attempt_no = 6 - fix_rounds_left
                            ts_print(f"\n[final_quality_gate] release smoke fix "
                                     f"attempt {attempt_no}/5: FAILED "
                                     f"(own diff) -> adapter-fix")
                            role = "adapter-fix"
                            ts_print(f"[final_quality_gate] opencode attempt "
                                     f"{attempt_no}, role={role}")
                            error_logs = smoke["detail_files"] or [
                                str(Path(gate_dir)
                                    / "final-quality-gate-release-smoke"
                                    / "tests" / "round-0-result.json")]
                            adapt = self._gate_adapter_fix(role, error_logs,
                                                           gate_dir)
                            if (getattr(adapt, "fatal_reason", "")
                                    and self._working_tree_diff_sha(
                                        ascend_path) == static_passed_sha):
                                self._record_gate_adapter_unavailable(
                                    gate_dir, adapt.fatal_reason)
                                break
                            fixes_applied = True
                            fix_rounds_left -= 1
                            continue

            if fixes_applied:
                # A fix round succeeded — record the failure knowledge
                # (version guards, test isolation, etc.) so future runs
                # fix the same gate failure in one pass.
                submit_gate_lesson(self.state.vllm_report_path, error_logs,
                                   release_tag=self.state.release_tag)
            ts_print("\n[final_quality_gate] PASSED")
            # Regenerate the cumulative patch from the CURRENT working
            # tree so it includes format/mypy fixes made by the gate.
            # Use `git diff <original_ascend_ref>` (baseline -> working
            # tree): `git diff HEAD` would only contain uncommitted fixes
            # (steps are already committed).  Write to a dedicated file;
            # generate_final_post prefers it over the pre-gate step patch.
            subprocess.run(["git", "add", "-N", "."], cwd=ascend_path,
                           capture_output=True)
            gate_patch = run_git_bytes(
                ascend_path, "diff", self.state.original_ascend_ref)
            (WORKSPACE_DIR / "gate_final_patch").write_bytes(gate_patch)
            n_lines = gate_patch.count(b"\n")
            ts_print(f"[final_quality_gate] regenerated gate_final_patch "
                     f"({n_lines} lines) with gate fixes")
            return True

        ts_print("\n[final_quality_gate] budgets exhausted, still failing")
        # KEEP the adapter's last fixes in the working tree.  Reverting used
        # to discard ALL of them — but the fix loop can resolve most issues
        # (e.g. the PIN_MEMORY / maybe_calc_kv_scales test adaptations that
        # a fresh run keeps missing: attempt 3 passed main/batch 2068/2068)
        # and leave only a few env-bound failures.  Throwing the good fixes
        # away made the pushed PR carry the UNFIXED tests and its CI went red
        # on the same errors the adapter had already fixed.  With the tree
        # kept, remaining failures stay visible in the PR CI.
        return False

    def _run_gate_e2e(self, gate_dir: Path) -> dict:
        """Gate main-lane e2e: the extended coverage set, triaged on failure.

        The gate's regression e2e IS the extended set now (2026-09-15
        merge, replacing the old post-gate best-effort phase): the
        per-step 23-case allowlist only proves the cases it contains —
        PR 16575 shipped green on pre_ci while upstream CI failed legs
        (dflash/dspark release lane, PCP spec decode) it never touched.
        The default source is the FIXED curated set (test_policy.json
        "extended_e2e", 32 cases weighted toward recently-failing CI
        surfaces); MAIN2MAIN_EXTENDED_MODE=full opts into the whole-label
        resolver; MAIN2MAIN_EXTENDED_TEST_CASES overrides both.

        Failure handling is the release-smoke triage applied to the wide
        set: one delta re-run of the failed suites absorbs flakes; a
        failure whose traceback files all sit OUTSIDE the cumulative
        adaptation diff is upstream-inherited (the PR 16382 shape) —
        recorded in gate_e2e_inherited.json.  Own-diff
        failures enter adapter-fix rounds (MAIN2MAIN_EXTENDED_FIX_ROUNDS,
        default 3) that re-run ONLY the failed suites, with a wall-clock
        backstop (MAIN2MAIN_EXTENDED_MAX_MIN), a stop-loss on an identical
        failing set, and a statics re-check when a fix edited the tree.
        Since the 2026-10-15 ruling every red verdict blocks the gate
        (run 38512795089 shipped PR 18766 on a red, inherited-suppressed
        gate) — the evidence is recorded, the PR is not created.  One
        opt-in exception, off by default: MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES
        =N accepts up to N still-red suites so a hard-won adaptation is not
        thrown away over one known red (the status then reads "tolerated").
        Statics failures, own-diff collection errors and flow crashes are
        never tolerated, at any setting.

        Returns a dict whose "status" the gate loop routes on:
        passed / empty / skipped / tolerated are non-blocking; inherited /
        exhausted / stop_loss_no_progress / time_budget /
        adapter_unavailable / collection_error_own / static_failed / error
        block the gate (unless the tolerance above absorbs the first five).
        """
        if not self.state.steps:
            return {"status": "skipped", "reason": "no steps"}
        if os.getenv("SKIP_E2E_TEST", "false").lower() == "true":
            ts_print("[gate_e2e] SKIP_E2E_TEST=true, skipping")
            return {"status": "skipped", "reason": "SKIP_E2E_TEST"}

        result_out: dict = {"rounds": [], "fix_actions": [], "statics": [],
                            "collection_errors": []}
        try:
            ascend_path = self.state.vllm_ascend_path
            vllm_path = self.state.vllm_path
            gate_dir.mkdir(parents=True, exist_ok=True)
            # Known generated artifacts (torch.compile output, runtime/ config)
            # must never enter the diff this gate checks; unknown ones that
            # appear WHILE a test runs are quarantined per round below.
            exclude_generated_artifacts(Path(ascend_path))

            # ---- case resolution (same sources as the old post-gate phase) ----
            # Default: the FIXED extended set (test_policy.json
            # "extended_e2e", 32 cases ≈ ~19min wall).  MODE=full opts
            # into the whole-label resolver (hours).
            # MAIN2MAIN_EXTENDED_TEST_CASES overrides both.
            override_env = os.getenv("MAIN2MAIN_EXTENDED_TEST_CASES",
                                     "").strip()
            override = ([t.strip() for t in
                         override_env.replace("\n", " ").split()
                         if t.strip()] if override_env else None)
            policy_path = Path(__file__).parent / "test_policy.json"
            fixed: list[str] = []
            blocked: list[str] = []
            try:
                policy = json.loads(policy_path.read_text(encoding="utf-8"))
                fixed = [t for t in policy.get("allowlist", [])
                         if isinstance(t, str) and t.strip()]
                blocked = [t for t in policy.get("blocklist", [])
                           if isinstance(t, str) and t.strip()]
            except (json.JSONDecodeError, KeyError, OSError):
                ts_print("[gate_e2e] failed to parse test_policy.json "
                         "for subtraction lists")
            mode = os.getenv("MAIN2MAIN_EXTENDED_MODE",
                             "fixed").strip().lower()
            if override is not None:
                pruned = prune_fixed_set(ascend_path, override, fixed)
                source = "override"
            elif mode == "full":
                include_skipped = (os.getenv(
                    "MAIN2MAIN_EXTENDED_INCLUDE_SKIPPED", "0") == "1")
                resolution = resolve_extended_cases(
                    ascend_path, fixed, blocked,
                    include_skipped=include_skipped)
                pruned = {"cases": resolution["cases"],
                          "dropped_fixed": [],
                          "dropped_skip": resolution["dropped_skip"],
                          "dropped_310p": resolution["dropped_310p"],
                          "dropped_missing": resolution["dropped_missing"]}
                source = resolution["source"]
            else:
                pruned = prune_fixed_set(
                    ascend_path, _resolve_gate_e2e_policy_cases(), fixed)
                source = "test_policy.json extended_e2e"
            cases = pruned["cases"]
            result_out.update({
                "mode": mode if override is None else "override",
                "cases_total": len(cases),
                "dropped_fixed": pruned["dropped_fixed"],
                "dropped_missing": pruned["dropped_missing"],
                "dropped_skip": pruned["dropped_skip"],
                "dropped_310p": pruned["dropped_310p"],
                "source": source,
            })
            if not cases:
                ts_print("[gate_e2e] no cases after subtraction, skipping")
                result_out["status"] = "empty"
                self._write_gate_e2e_result(gate_dir, result_out)
                return result_out

            # Relevance tiering: test files importing modules touched by
            # the cumulative adaptation diff go first, then upstream
            # estimated-time ascending.
            subprocess.run(["git", "add", "-N", "."], cwd=ascend_path,
                           capture_output=True)
            changed_files = run_git(ascend_path, "diff", "--name-only",
                                    self.state.original_ascend_ref
                                    ).split()
            changed_modules = changed_module_names(changed_files)
            tier1, _tier2 = partition_by_import_closure(
                cases, changed_modules, ascend_path)
            estimated_times = _load_estimated_times(Path(ascend_path))
            if not estimated_times:
                ts_print("[gate_e2e] WARNING: no estimated_times loaded "
                         "(test_config.yaml / estimated_times.yaml missing "
                         "or unreadable) — every suite falls back to the "
                         f"{_DEFAULT_ESTIMATED_SECONDS}s default and the "
                         "scheduler is duration-blind")
            ordered = order_cases(cases, tier1, estimated_times)
            result_out["tier1"] = tier1
            ts_print(f"[gate_e2e] {len(cases)} case(s) "
                     f"({len(tier1)} in the diff's import closure), "
                     f"running ordered")

            static_passed_sha = self._working_tree_diff_sha(ascend_path)
            try:
                # 2026-09-20: raised 2 → 3 (best-effort fix budget before
                # the tolerated-exhausted verdict).
                fix_rounds_left = max(
                    0, int(os.getenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "3")))
            except ValueError:
                fix_rounds_left = 3
            try:
                max_min = max(0.0,
                              float(os.getenv("MAIN2MAIN_EXTENDED_MAX_MIN",
                                              "360")))
            except ValueError:
                max_min = 360.0
            deadline = (time.monotonic() + max_min * 60
                        if max_min > 0 else None)

            # Same env shape as the legacy regression e2e: vllm didn't
            # change, skip the reinstall; keep the ascend tree (setup_env
            # would otherwise reset it and discard the gate's fixes).
            saved_skip_pip = os.environ.get("SKIP_PIP_INSTALL", "")
            saved_keep_branch = os.environ.get("MAIN2MAIN_KEEP_BRANCH", "")
            os.environ["SKIP_PIP_INSTALL"] = "true"
            os.environ["MAIN2MAIN_KEEP_BRANCH"] = "true"
            pending = ordered
            round_no = 0
            prev_failing: set[str] | None = None
            flake_retried = False
            diff_files: set[str] | None = None
            collection_suites: dict[str, dict] = {}
            status = "unknown"
            # The sha whose statics the fix rounds VERIFIED green — None
            # until a post-fix statics recheck actually passed (the outer
            # gate loop keys its statics memo on it).
            statics_verified_sha: str | None = None
            try:
                while True:
                    if deadline and time.monotonic() > deadline:
                        status = "time_budget"
                        ts_print("[gate_e2e] wall-clock budget reached, "
                                 "stopping")
                        break
                    round_no += 1
                    patch_path = gate_dir / "final_gate.patch"
                    # Byte-exact: run_tests applies this patch, and the tree
                    # may hold non-UTF-8 blobs (run 47524837508).
                    patch_path.write_bytes(
                        run_git_bytes(ascend_path, "diff", "HEAD"))
                    ts_print(f"\n[gate_e2e] round {round_no}: "
                             f"{len(pending)} suite(s)")
                    before_untracked = self._snapshot_untracked(ascend_path)
                    try:
                        result = run_tests(
                            vllm_path=vllm_path,
                            vllm_commit=(self.state.last_verified_commit
                                         or self.state.cur_vllm_commit),
                            ascend_path=ascend_path,
                            ascend_commit=self.state.cur_ascend_commit,
                            patch_path=str(patch_path),
                            step_id=GATE_E2E_STEP_ID,
                            test_cases=pending,
                            test_timeouts=_resolve_test_timeouts(),
                            remote=(os.getenv("MAIN2MAIN_RUN_TESTS_REMOTE")
                                    or None),
                            round_number=round_no,
                            log_dir=str(gate_dir),
                            # No preserve_order: the rolling scheduler
                            # dispatches LPT (biggest/longest first) — the
                            # tier ordering would queue the four-card giants
                            # behind every one-card suite and stretch the
                            # makespan (triage runs after all suites
                            # complete anyway).
                        )
                    finally:
                        self._quarantine_test_artifacts(
                            ascend_path, before_untracked, gate_dir,
                            f"gate e2e round {round_no}")
                    result_path = (gate_dir / GATE_E2E_STEP_ID / "tests"
                                   / f"round-{round_no}-result.json")
                    suites = result.get("suite_results", {})
                    failing = sorted(
                        t for t, r in suites.items()
                        if r.get("ci_result") not in PASS_RESULTS)
                    new_collection = [
                        t for t in failing
                        if suites[t].get("run_suite_exit_code") == 4]
                    collection_errors = sorted(
                        set(result_out["collection_errors"])
                        | set(new_collection))
                    result_out["collection_errors"] = collection_errors
                    for t in new_collection:
                        collection_suites[t] = suites[t]
                        ts_print(f"[gate_e2e] {t}: collection error "
                                 f"(pytest exit 4) — excluded from fix "
                                 f"rounds (adapter cannot fix imports)")
                    result_out["rounds"].append({
                        "round": round_no,
                        "cases": list(pending),
                        "failing": failing,
                        "collection_errors": new_collection,
                        "ci_result": result.get("ci_result"),
                        "elapsed_s": result.get("elapsed_s"),
                        "result_path": str(result_path),
                    })
                    real_failing = [t for t in failing
                                    if t not in set(collection_errors)]
                    if failing and real_failing and not flake_retried:
                        # Delta re-run of just the failed suites: a flaky
                        # regression must not burn an adapter round (the
                        # gate's same-tree flake rule, delta-sized).
                        flake_retried = True
                        pending = real_failing
                        ts_print("[gate_e2e] retrying the failed suite(s) "
                                 "once on the same tree (flake check)")
                        continue
                    if not failing and not collection_suites:
                        status = "passed"
                        break

                    # ---- own-diff triage (release-smoke philosophy) ----
                    if diff_files is None:
                        diff_files = set(filter(None, run_git(
                            ascend_path, "diff", "--name-only",
                            self.state.original_ascend_ref
                        ).strip().splitlines()))
                    triage_suites = {**collection_suites}
                    for t in failing:
                        triage_suites[t] = suites[t]
                    failure_files = self._smoke_failure_files(
                        {"result": {"suite_results": triage_suites}})
                    if failure_files and not (set(failure_files)
                                              & diff_files):
                        status = "inherited"
                        result_out["inherited_files"] = failure_files
                        ts_print(f"[gate_e2e] failures are UPSTREAM-INHERITED "
                                 f"(root cause in "
                                 f"{', '.join(failure_files[:3])} — none of "
                                 f"them is in this adaptation's diff); "
                                 f"recorded — blocking unless "
                                 f"MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES "
                                 f"allows a residual red")
                        self._record_inherited_smoke(
                            {"detail_files": [str(result_path)],
                             "result": {"suite_results": triage_suites}},
                            gate_dir, failure_files,
                            filename=GATE_E2E_INHERITED_FILE)
                        break
                    if not real_failing:
                        # Only collection-error suites remain and they touch
                        # this diff (or left no parseable traceback) — the
                        # adapter cannot fix imports, so there is no fix
                        # round: block.
                        status = "collection_error_own"
                        ts_print("[gate_e2e] only collection-error suite(s) "
                                 "remain on the own diff — no fix round "
                                 "exists for import failures, blocking")
                        break
                    if fix_rounds_left <= 0:
                        status = "exhausted"
                        break
                    cur_failing = set(real_failing)
                    if cur_failing == prev_failing:
                        status = "stop_loss_no_progress"
                        ts_print("[gate_e2e] identical failing set as "
                                 "the previous round — fix not converging, "
                                 "stop-loss before burning another round")
                        break
                    prev_failing = cur_failing

                    # ---- adapter fix round ----
                    detail = build_test_errors_detail(
                        {t: suites[t] for t in real_failing},
                        round_no, gate_dir / GATE_E2E_STEP_ID / "tests",
                        result_path)
                    error_logs = ([str(detail), str(result_path)]
                                  if detail else [str(result_path)])
                    adapt = self._gate_adapter_fix("adapter-fix", error_logs,
                                                   gate_dir)
                    if getattr(adapt, "fatal_reason", ""):
                        if (self._working_tree_diff_sha(ascend_path)
                                == static_passed_sha):
                            # The adapter never ran and the tree is exactly
                            # the one the last statics pass verified: another
                            # round would buy the same 400 again.
                            self._record_gate_adapter_unavailable(
                                gate_dir, adapt.fatal_reason)
                            status = "adapter_unavailable"
                            break
                        # It edited files before the API rejection: those
                        # edits are real work — charge the round and verify.
                    fix_rounds_left -= 1
                    result_out["fix_actions"].append({
                        "round": round_no, "error_logs": error_logs})

                    # ---- statics re-check (the fix edited the tree) ----
                    tree_sha = self._working_tree_diff_sha(ascend_path)
                    if tree_sha == static_passed_sha:
                        pending = real_failing
                        continue
                    static_ok, static_logs = run_final_quality_gate(
                        ascend_path=ascend_path, vllm_path=vllm_path,
                        log_dir=gate_dir / "gate-e2e-statics",
                        release_tag=self.state.release_tag,
                        vllm_release_path=self._release_gate_path())
                    result_out["statics"].append(
                        {"tree_sha": tree_sha, "passed": static_ok})
                    if not static_ok and fix_rounds_left > 0:
                        # One adapter round on the static failures, then a
                        # verification re-check (the gate's rule: a fix
                        # that never gets re-checked is indistinguishable
                        # from failure).
                        pre_fix_sha = self._working_tree_diff_sha(ascend_path)
                        adapt = self._gate_adapter_fix("adapter-fix",
                                                       static_logs, gate_dir)
                        if getattr(adapt, "fatal_reason", ""):
                            if (self._working_tree_diff_sha(ascend_path)
                                    == pre_fix_sha):
                                self._record_gate_adapter_unavailable(
                                    gate_dir, adapt.fatal_reason)
                                status = "adapter_unavailable"
                                break
                        fix_rounds_left -= 1
                        result_out["fix_actions"].append({
                            "round": round_no, "static_fix": True,
                            "error_logs": static_logs})
                        static_ok, _ = run_final_quality_gate(
                            ascend_path=ascend_path, vllm_path=vllm_path,
                            log_dir=gate_dir / "gate-e2e-statics",
                            release_tag=self.state.release_tag,
                            vllm_release_path=self._release_gate_path())
                        result_out["statics"].append({
                            "tree_sha": self._working_tree_diff_sha(
                                ascend_path), "passed": static_ok})
                    if not static_ok:
                        status = "static_failed"
                        ts_print("[gate_e2e] statics failing after the "
                                 "fix round — keeping the fixes in the "
                                 "tree, gate blocks")
                        break
                    static_passed_sha = self._working_tree_diff_sha(
                        ascend_path)
                    statics_verified_sha = static_passed_sha
                    pending = real_failing
            finally:
                if saved_skip_pip:
                    os.environ["SKIP_PIP_INSTALL"] = saved_skip_pip
                else:
                    os.environ.pop("SKIP_PIP_INSTALL", None)
                if saved_keep_branch:
                    os.environ["MAIN2MAIN_KEEP_BRANCH"] = saved_keep_branch
                else:
                    os.environ.pop("MAIN2MAIN_KEEP_BRANCH", None)

            result_out["final"] = {
                "failing": (result_out["rounds"][-1]["failing"]
                            if result_out["rounds"] else []),
                "fixes_applied": bool(result_out["fix_actions"]),
                "budgets": {"fix_rounds": fix_rounds_left,
                            "max_min": max_min},
            }
            status = _apply_gate_e2e_tolerance(
                status, result_out["final"]["failing"],
                set(result_out["collection_errors"]), result_out)
            result_out["status"] = status
            result_out["fixes_applied"] = bool(result_out["fix_actions"])
            result_out["statics_verified_sha"] = statics_verified_sha
            if result_out["fix_actions"]:
                result_out["last_error_logs"] = (
                    result_out["fix_actions"][-1]["error_logs"])
            self._write_gate_e2e_result(gate_dir, result_out)
            ts_print(f"\n[gate_e2e] {status}: {len(cases)} case(s), "
                     f"{round_no} round(s), "
                     f"{len(result_out['final']['failing'])} suite(s) "
                     f"failing")
            return result_out
        except Exception as exc:  # noqa: BLE001 — surfaces as a gate failure
            ts_print(f"[gate_e2e] error: {exc}")
            ts_print("[gate_e2e] traceback:\n"
                     + traceback.format_exc().rstrip())
            result_out["status"] = "error"
            result_out["error"] = str(exc)
            try:
                self._write_gate_e2e_crash(gate_dir, exc)
            except Exception:  # noqa: BLE001 — evidence must not mask the error
                pass
            try:
                self._write_gate_e2e_result(gate_dir, result_out)
            except Exception:
                pass
            return result_out

    def _write_gate_e2e_crash(self, gate_dir: Path,
                              exc: BaseException) -> None:
        """Persist traceback + git state when the gate e2e itself crashes.

        The run json only carried ``str(exc)``, so run 47524837508's
        ``UnicodeDecodeError`` (``...byte 0x8b in position 1898450``) had to be
        located by comparing file timestamps.  ``git status -uall`` and
        ``git diff --numstat`` are what name the artifact that produced the bad
        bytes — the reason that diagnosis stalled.
        """
        lines = ["# Gate e2e harness crash", "",
                 f"`{type(exc).__name__}: {exc}`", "",
                 "```",
                 traceback.format_exc().rstrip(), "```", ""]
        ascend = getattr(self.state, "vllm_ascend_path", "") or ""
        if ascend:
            for label, args in (("status", ("status", "--porcelain=v1",
                                            "-uall")),
                                ("diff --numstat", ("diff", "--numstat",
                                                    "HEAD"))):
                try:
                    out = run_git(ascend, *args)
                except Exception as git_exc:  # noqa: BLE001
                    out = f"(git {' '.join(args)} failed: {git_exc})"
                lines += [f"## git {label}", "", "```",
                          out.strip()[:20000], "```", ""]
        gate_dir.mkdir(parents=True, exist_ok=True)
        (gate_dir / GATE_E2E_CRASH_FILE).write_text(
            "\n".join(lines), encoding="utf-8")

    @staticmethod
    def _write_gate_e2e_result(gate_dir: Path, result_out: dict) -> None:
        try:
            gate_dir.mkdir(parents=True, exist_ok=True)
            (gate_dir / GATE_E2E_RESULT_FILE).write_text(
                json.dumps(result_out, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8")
        except OSError as exc:
            ts_print(f"[gate_e2e] failed to write result json: {exc}")

    def _run_e2e_test_for_final_gate(self) -> bool:
        """Re-run e2e after final-quality-gate fixes to confirm no regression.

        Key differences from per-step _run_e2e_test:
        - SKIP_PIP_INSTALL=true: vllm package didn't change (only vllm-ascend
          code was edited by format/mypy fixes), skip the 2-3min reinstall.
        - Regenerate patch from current working tree (format/mypy fixes are
          in the working tree, not in the old step_target.patch).
        - Force MAIN2MAIN_KEEP_BRANCH=true so setup_env doesn't reset
          vllm-ascend (which would discard the format/mypy fixes).
        """
        if not self.state.steps:
            return True
        if os.getenv("SKIP_E2E_TEST", "false").lower() == "true":
            ts_print("[final_quality_gate] SKIP_E2E_TEST=true, skipping regression e2e")
            return True

        ascend_path = self.state.vllm_ascend_path
        vllm_path = self.state.vllm_path
        step = self.state.steps[-1]
        step_id = step["id"]

        # Regenerate patch from current working tree (post format/mypy fix).
        subprocess.run(["git", "add", "-N", "."], cwd=ascend_path, capture_output=True)
        new_patch = run_git_bytes(ascend_path, "diff", "HEAD")
        gate_dir = WORKSPACE_DIR / "quality_gate"
        patch_path = gate_dir / "final_gate.patch"
        patch_path.write_bytes(new_patch)
        ts_print(f"[final_quality_gate] regenerated patch ({len(new_patch)} bytes) "
                 f"for regression e2e")

        # Save and override env vars to skip vllm reinstall + preserve ascend tree.
        saved_skip_pip = os.environ.get("SKIP_PIP_INSTALL", "")
        saved_keep_branch = os.environ.get("MAIN2MAIN_KEEP_BRANCH", "")
        os.environ["SKIP_PIP_INSTALL"] = "true"
        os.environ["MAIN2MAIN_KEEP_BRANCH"] = "true"
        before_untracked = self._snapshot_untracked(ascend_path)
        try:
            result = run_tests(
                vllm_path=vllm_path,
                # Match the protective checkout run() just did: the gate
                # tests the COMMITTED adaptation against the last VERIFIED
                # vllm commit.  setup_env checks vllm_commit out
                # unconditionally, so passing cur_vllm_commit here would
                # silently undo that protection on partial runs (run
                # 33638863120's failure mode).
                vllm_commit=self.state.last_verified_commit
                or self.state.cur_vllm_commit,
                ascend_path=ascend_path,
                ascend_commit=self.state.cur_ascend_commit,
                patch_path=str(patch_path),
                step_id=step_id,
                test_cases=_resolve_test_cases(),
                test_timeouts=_resolve_test_timeouts(),
                remote=os.getenv("MAIN2MAIN_RUN_TESTS_REMOTE") or None,
                round_number=0,
                log_dir=str(WORKSPACE_DIR / STEPS_DIR),
            )
        finally:
            # Also on a crashed run: the artifact that killed it is the very
            # thing that must not enter the diff.
            self._quarantine_test_artifacts(
                ascend_path, before_untracked, gate_dir,
                "legacy regression e2e")
            if saved_skip_pip:
                os.environ["SKIP_PIP_INSTALL"] = saved_skip_pip
            else:
                os.environ.pop("SKIP_PIP_INSTALL", None)
            if saved_keep_branch:
                os.environ["MAIN2MAIN_KEEP_BRANCH"] = saved_keep_branch
            else:
                os.environ.pop("MAIN2MAIN_KEEP_BRANCH", None)

        test_passed = result.get("can_commit", False)
        ts_print(f"\n[final_quality_gate] regression e2e: {'PASSED' if test_passed else 'FAILED'}")
        return test_passed

    def _gate_adapter_fix(self, role: str, error_logs: list[str],
                          gate_dir: Path) -> AdaptResult:
        """Run one opencode adapter fix round for a gate failure.

        Shared by the static (format/mypy/UT) path and the release-smoke
        own-diff path — same payload contract.

        Always a FRESH session (``session_id=""``): the per-step adapter
        sessions are long-lived (one per run, ~20 steps of prompts + tool
        output) and by gate time they routinely exceed the provider's
        context limit.  Run 47376794639's five gate fix rounds all died on
        HTTP 400 "Input exceeds the context limit (1048568 tokens)" against
        the shared session and burned the entire budget without a single
        edit.  The gate prompt carries the failing logs, so it needs no
        inherited conversation.
        """
        return run_opencode_adapter({
            "step_id": "final-quality-gate",
            "previous_step_id": "",
            "previous_step_summary_path": "",
            "is_last_step": "true",
            "step_dir": str(gate_dir),
            "patch_path": "",
            "changed_files_path": "",
            # Gate fix rounds have no per-step commit list — skip dispositions.
            "commits_path": "",
            "ascend_path": self.state.vllm_ascend_path,
            "release_tag": self.state.release_tag,
            "vllm_path": self.state.vllm_path,
            "release_vllm_path": self.state.vllm_release_path or "",
            "role": role,
            "error_logs": json.dumps(error_logs, ensure_ascii=False),
            "code_structure_guide_file": EACH_STEP_CODE_STRUCTURE_GUIDE_FILE,
            "mode": role,
            "start_commit": "",
            "end_commit": self.state.cur_vllm_commit or "",
            # The gate's fix rounds fix UT/test failures (e.g. PIN_MEMORY,
            # maybe_calc_kv_scales, deepseek_v4_thinking) — the adapter
            # must query vllm-report's lessons (get_adaptation_lessons) to
            # fix them in one pass instead of blind retries.
            "vllm_report_context": (
                "vllm-report MCP server is registered in opencode.jsonc. "
                "Call its tools dynamically (see \"vllm-report MCP Tools\" "
                "section below).  Call tool_get_adaptation_lessons to find "
                "prior lessons matching these failures before fixing."
            ),
        }, session_id="")

    def _record_gate_adapter_unavailable(self, gate_dir: Path,
                                        reason: str) -> None:
        """Mark the gate report when the adapter never got to run.

        A context-limit / non-retryable API rejection is an ENVIRONMENT
        failure: the gate must say "not verified", not pretend the adapter
        tried to repair the code.  Recording it in ``quality_gate.json``
        keeps the run summary and the PR-less final status honest.
        """
        gate_path = Path(gate_dir) / "quality_gate.json"
        data: dict = {}
        try:
            data = json.loads(gate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        data["adapter_unavailable"] = reason
        try:
            gate_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8")
        except OSError:
            pass
        ts_print(f"::error::[final_quality_gate] adapter unavailable "
                 f"({reason}) — the gate is NOT verified and the fix rounds "
                 f"are stopped; this is an environment failure, not a code "
                 f"failure")

    def _release_raw_tag(self) -> str:
        """Raw tag (e.g. v0.28.0) the release worktree was created from.

        state.release_tag is detect()'s compat tag and may be empty; the
        worktree was built from vllm-ascend's tag file directly.
        """
        try:
            tag_file = (Path(self.state.vllm_ascend_path) / ".github"
                        / "vllm-release-tag.commit")
            return tag_file.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _release_lane_probe(self, tag: str, release_path: str) -> tuple[bool, str]:
        """Assert the env the smoke just exported resolves the release lane.

        Runs the same interpreter run_tests will spawn for pytest with the
        same env, and checks two things: ``import vllm`` resolves into the
        release worktree (PYTHONPATH shadowing is what puts the tree on
        sys.path — if it regresses, the engine silently runs main vllm) and
        ``vllm_version_is`` reports the release tag (it reads VLLM_VERSION
        first; if that export is lost it falls back to the worktree's
        source-tree version, which reports "dev", and every lane guard
        takes the main branch).  Either failure means the smoke would
        exercise the wrong lane and prove nothing — return False so the
        caller skips loudly instead of burning ~10min of NPU time.
        """
        version = tag.lstrip("v")
        code = (
            "import vllm\n"
            "from vllm_ascend.utils import vllm_version_is\n"
            "print(vllm.__file__)\n"
            f"print(vllm_version_is('{version}'))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True, timeout=120,
                env={**os.environ, "VLLM_VERSION": version},
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"probe did not run: {exc}"
        lines = (proc.stdout or "").strip().splitlines()
        vllm_file = lines[0].strip() if lines else ""
        predicate = lines[1].strip() if len(lines) > 1 else ""
        in_tree = os.path.realpath(vllm_file).startswith(
            os.path.realpath(release_path) + os.sep)
        ok = proc.returncode == 0 and in_tree and predicate == "True"
        detail = (f"vllm={vllm_file or '<import failed>'} "
                  f"version_is={predicate or (proc.stderr or '').strip()[-120:]}")
        return ok, detail

    def _run_release_smoke(self, gate_dir: Path) -> dict:
        """Run the release-tag e2e smoke against the pinned release tree.

        The smoke answers one question — does this tree's engine still
        START on the release tag — not regression coverage (that is the
        main-lane e2e's job).  vllm is shadowed via PYTHONPATH pointing at
        the release worktree (pure-python; the same mechanism as the
        release UT batch), so no checkout or reinstall happens
        (skip_setup=True) and the main-lane env stays untouched.

        Remote e2e mode cannot work: the remote container clones its own
        vllm trees (the local worktree path does not exist there) and
        forwards only VLLM_* env — a bare VLLM_VERSION would make
        vllm_version_is report the release tag while the engine actually
        runs main vllm.  The smoke self-skips instead.

        Returns {"skipped": bool, "reason": str, "passed": bool,
                 "detail_files": list[str], "result": dict}.
        """
        release_path = self._release_gate_path()
        if not release_path:
            return {"skipped": True, "reason": "no release worktree"}
        smoke_cases = _resolve_release_smoke_cases()
        if not smoke_cases:
            return {"skipped": True, "reason": "no release smoke cases"}
        if os.getenv("SKIP_E2E_TEST", "false").lower() == "true":
            return {"skipped": True, "reason": "SKIP_E2E_TEST"}
        if os.getenv("MAIN2MAIN_RUN_TESTS_REMOTE", ""):
            ts_print("[final_quality_gate] release smoke skipped: remote "
                     "e2e mode cannot see the release worktree")
            return {"skipped": True, "reason": "remote e2e mode"}

        tag = self._release_raw_tag() or "release"
        ts_print(f"[final_quality_gate] release smoke: {len(smoke_cases)} "
                 f"case(s) against {release_path} ({tag})")

        saved_pythonpath = os.environ.get("PYTHONPATH", "")
        saved_vllm_version = os.environ.get("VLLM_VERSION", "")
        os.environ["PYTHONPATH"] = (
            f"{release_path}:{saved_pythonpath}" if saved_pythonpath
            else release_path)
        # vllm_version_is reads VLLM_VERSION first (vllm_ascend/utils.py);
        # without it the engine would import the release tree but still
        # report the installed main version, so every version guard would
        # take the main-vllm branch.
        os.environ["VLLM_VERSION"] = tag.lstrip("v")
        try:
            # A smoke on the wrong lane proves nothing (same philosophy as
            # the remote-mode skip above): probe before spending NPU time.
            probe_ok, probe_detail = self._release_lane_probe(tag, release_path)
            if not probe_ok:
                ts_print(f"[final_quality_gate] release smoke SKIPPED: "
                         f"lane probe failed (want {tag.lstrip('v')}): "
                         f"{probe_detail}")
                return {"skipped": True,
                        "reason": f"release-lane probe: {probe_detail}",
                        "passed": False, "detail_files": [], "result": {}}
            ts_print(f"[final_quality_gate] release smoke lane probe ok: "
                     f"{probe_detail}")
            smoke_ascend = self.state.vllm_ascend_path
            before_untracked = self._snapshot_untracked(smoke_ascend)
            try:
                result = run_tests(
                    vllm_path=self.state.vllm_path,
                    # Unused under skip_setup (no checkout happens); recorded
                    # for the result json only.
                    vllm_commit=self.state.last_verified_commit
                    or self.state.cur_vllm_commit,
                    ascend_path=smoke_ascend,
                    ascend_commit=self.state.cur_ascend_commit,
                    patch_path=None,
                    step_id="final-quality-gate-release-smoke",
                    test_cases=smoke_cases,
                    test_timeouts=None,
                    remote=None,
                    round_number=0,
                    log_dir=str(gate_dir),
                    skip_setup=True,
                )
            finally:
                self._quarantine_test_artifacts(
                    smoke_ascend, before_untracked, gate_dir,
                    "release smoke")
        finally:
            if saved_pythonpath:
                os.environ["PYTHONPATH"] = saved_pythonpath
            else:
                os.environ.pop("PYTHONPATH", None)
            if saved_vllm_version:
                os.environ["VLLM_VERSION"] = saved_vllm_version
            else:
                os.environ.pop("VLLM_VERSION", None)

        test_passed = result.get("can_commit", False)
        ts_print(f"[final_quality_gate] release smoke: "
                 f"{'PASSED' if test_passed else 'FAILED'}")
        detail_files: list[str] = []
        if not test_passed:
            tests_dir = (Path(gate_dir) / "final-quality-gate-release-smoke"
                         / "tests")
            detail_file = build_test_errors_detail(
                result.get("suite_results", {}), 0, tests_dir,
                tests_dir / "round-0-result.json")
            if detail_file:
                detail_files.append(str(detail_file))
            detail_files.append(str(tests_dir / "round-0-result.json"))
        return {"skipped": False, "reason": "", "passed": test_passed,
                "detail_files": detail_files, "result": result}

    def _smoke_failure_files(self, smoke: dict) -> list[str]:
        """Ascend-relative .py files appearing in the failed suites' logs.

        Only files inside the vllm-ascend checkout count: absolute paths
        outside it (installed vllm, harness) carry no own/inherited signal
        — the adaptation diff can only ever contain ascend-repo files.
        """
        ascend_root = Path(self.state.vllm_ascend_path).resolve()
        files: set[str] = set()
        for tr in (smoke.get("result", {}).get("suite_results")
                   or {}).values():
            if not isinstance(tr, dict) or tr.get("ci_result") not in (
                    "failed", "summary_error"):
                continue
            try:
                text = Path(tr.get("log_path", "")).read_text(
                    encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in _SMOKE_TRACEBACK_FILE_RE.finditer(text):
                raw = m.group(1)
                p = Path(raw)
                if p.is_absolute():
                    try:
                        files.add(str(p.resolve().relative_to(ascend_root)))
                    except ValueError:
                        pass
                elif re.match(r"^(?:vllm_ascend|tests|examples)/", raw):
                    files.add(raw)
            for m in _SMOKE_BARE_FILE_RE.finditer(text):
                files.add(m.group(1))
        return sorted(files)

    def _classify_smoke_failure(self, smoke: dict) -> tuple[str, list[str]]:
        """Split a smoke failure into own-diff vs upstream-inherited.

        Intersects the failure tracebacks' files with the cumulative
        adaptation diff (baseline -> working tree).  Files OUTSIDE the
        diff mean the defect predates this adaptation (the PR 16382
        shape: base-branch code breaking the release tag) — the adapter
        must not burn fix rounds on it.  No extractable files -> "own"
        (conservative: an unparseable failure goes to the adapter, whose
        budget caps the damage).

        Returns (verdict, root_cause_files).
        """
        diff_files = set(filter(None, run_git(
            self.state.vllm_ascend_path, "diff", "--name-only",
            self.state.original_ascend_ref).strip().splitlines()))
        failure_files = self._smoke_failure_files(smoke)
        if not failure_files:
            return "own", []
        if set(failure_files) & diff_files:
            return "own", failure_files
        return "inherited", failure_files

    def _record_inherited_smoke(self, smoke: dict, gate_dir: Path,
                                root_files: list[str],
                                filename: str = "release_smoke_inherited.json"
                                ) -> None:
        """Persist the upstream-inherited verdict with its evidence.

        Shared by the release smoke and the gate e2e (same triage shape,
        different evidence files).
        """
        (Path(gate_dir) / filename).write_text(
            json.dumps({
                "root_cause_files": root_files,
                "detail_files": smoke.get("detail_files", []),
                "suite_results": smoke.get("result", {}).get(
                    "suite_results", {}),
            }, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")

    def _ai_analysis(self) -> bool:
        step = self.state.steps[self.state.current_step]
        step_id = step["id"]
        step_dir = WORKSPACE_DIR / STEPS_DIR / step_id

        # Skip opencode adaptation when upstream_patch is empty (no vllm/ code
        # changes in this step) — but ONLY on the first attempt (retry_count==0).
        # If e2e tests fail on retry, the failure may come from a baseline bug
        # exposed by a newly-added test case.  In that case, fall through to the
        # normal adapter fix-mode loop so the adapter CAN fix the baseline code.
        upstream_patch = step.get("upstream_patch", "")
        if os.getenv("SKIP_AI_ANALYSIS", "false").lower() == "true":
            ts_print(f"[ai_analysis] {step_id}: SKIP_AI_ANALYSIS=true, skipping")
            vllm_path = self.state.vllm_path
            ascend_path = self.state.vllm_ascend_path
            if self.state.retry_count == 0:
                run_git(vllm_path, "checkout", step["end_commit"])
                try:
                    run_update(ascend_path=Path(ascend_path), old_commit=step["start_commit"],
                               new_commit=step["end_commit"])
                except ValueError:
                    ts_print(f"[ai_analysis] {step_id}: commit ref already updated, skipping")
            self._capture_step_patch(ascend_path, step_dir, step_id)
            return True

        # When upstream_patch is empty and this is the first attempt, skip the
        # adapter loop and just advance verified.commit.  If e2e then fails,
        # the retry (retry_count > 0) will fall through to the normal adapter
        # fix-mode loop so the adapter can fix the baseline bug.
        report = self._load_interface_report()
        if not upstream_patch.strip() and self.state.retry_count == 0 and not (report and report.roots):
            ts_print(f"[ai_analysis] {step_id}: no vllm/ code changes, skipping adaptation")
            vllm_path = self.state.vllm_path
            ascend_path = self.state.vllm_ascend_path
            run_git(vllm_path, "checkout", step["end_commit"])
            ts_print(f"[ai_analysis] {step_id}: vllm checked out to {step['end_commit'][:8]}")
            try:
                ref_result = run_update(
                    ascend_path=Path(ascend_path),
                    old_commit=step["start_commit"],
                    new_commit=step["end_commit"],
                )
                ts_print(f"[ai_analysis] {step_id}: updated commit ref in "
                      f"{len(ref_result['files_updated'])} file(s): "
                      f"{ref_result['files_updated']}")
            except ValueError:
                ts_print(f"[ai_analysis] {step_id}: commit ref already updated, skipping")
            summary_path = step_dir / EACH_STEP_SUMMARY_FILE
            if not summary_path.exists():
                summary_path.write_text(
                    f"- {step_id}: No vllm/ code changes, advanced verified.commit to "
                    f"{step['end_commit'][:8]}\n", encoding="utf-8")
            archive_dir = Path(ascend_path) / ".archive"
            if archive_dir.exists():
                shutil.rmtree(archive_dir)
            reset_r = subprocess.run(
                ["git", "checkout", "--", "."], cwd=vllm_path, capture_output=True, text=True)
            if reset_r.returncode != 0:
                ts_print(f"[ai_analysis] {step_id}: failed to reset vllm: {reset_r.stderr.strip()}")
            self._capture_step_patch(ascend_path, step_dir, step_id)
            return True

        previous_step = self.state.steps[self.state.current_step - 1] if self.state.current_step > 0 else None
        previous_step_id = previous_step["id"] if previous_step else ""
        previous_step_summary_path = (
            WORKSPACE_DIR / STEPS_DIR / previous_step_id / EACH_STEP_SUMMARY_FILE
            if previous_step_id else ""
        )
        is_last_step = self.state.current_step == self.state.total_steps - 1

        vllm_path = self.state.vllm_path
        ascend_path = self.state.vllm_ascend_path

        if self.state.retry_count == 0:
            run_git(vllm_path, "checkout", step["end_commit"])
            ts_print(f"[ai_analysis] {step_id}: vllm checked out to {step['end_commit'][:8]}")

            try:
                ref_result = run_update(
                    ascend_path=Path(ascend_path),
                    old_commit=step["start_commit"],
                    new_commit=step["end_commit"],
                )
                ts_print(f"[ai_analysis] {step_id}: updated commit ref in "
                      f"{len(ref_result['files_updated'])} file(s): "
                      f"{ref_result['files_updated']}")
            except ValueError:
                ts_print(f"[ai_analysis] {step_id}: commit ref already updated, skipping")
        else:
            ts_print(f"[ai_analysis] {step_id}: retry count {self.state.retry_count}, \
 skipping to fix mode")

        error_logs: list[str] = list(self.state.test_errors)
        patch_path = step_dir / VLLM_GIT_PATCH_FILE
        changed_files_path = step_dir / VLLM_GIT_CHANGED_FILES
        commits_path = step_dir / UPSTREAM_COMMITS_FILE
        adapt_result: AdaptResult | None = None

        pre_ci_passed = False
        review_passed = False
        # Zero-progress guard state for the pre_ci fix loop (mirror of the
        # e2e loop's guard in process_steps): sha of the tree the last
        # pre_ci round failed on, and how many consecutive identical retries
        # have been seen since the tree last changed.
        pre_ci_failed_sha = ""
        pre_ci_same_tree_rounds = 0
        # Last failing pre_ci result — feeds the pre_ci-recovery lesson.
        last_failed_check: dict | None = None
        # UT failure count per attempt — the exhaustion lesson's convergence
        # evidence (run 34078835752: 34→30→5 then revert).
        ut_failures_per_attempt: list[int] = []
        # Tree-durability evidence across pre_ci attempts.  A `--fix` hook can
        # rewrite the adapter's own hunks between the adapter's return and the
        # statics that follow (run 46925603949: ruff B010 turned a
        # setattr-based mypy workaround back into attribute assignment on every
        # round, so mypy re-reported the same two [attr-defined] errors until
        # the budget ran out).  ``pre_ci_seen_shas`` maps a diff sha to the
        # attempt that produced it, ``pre_ci_tree_events`` collects the
        # anomalies for tree-events.md, the exhaustion lesson and the summary.
        pre_ci_seen_shas: dict[str, int] = {}
        pre_ci_tree_events: list[dict] = []
        # Attempt whose tree actually reached the checks.  A→B→A is only a real
        # rollback when A was verified and B was too; an attempt that never ran
        # the checks (rejected e2e-test edit) leaves this pointing at the last
        # verified attempt, so re-deriving its tree is not flagged.
        pre_ci_last_checked_attempt = 0
        # Maintainability (mainline-continuity) rework budget: QA's style
        # findings get exactly ONE rework round — a functionally correct
        # adaptation must not be blocked by shape, but the shape must not
        # pass silently either (what is left lands in the PR body).
        style_rework_used = False

        # vllm-report MCP tools are called dynamically by the adapter during
        # analysis (not pre-loaded as static context here).  The MCP server
        # is registered in opencode.jsonc (see initialize), so the adapter
        # can call tool_get_adaptation_guide / tool_get_cross_project_mapping
        # / tool_get_patch_catalog on-demand.  This avoids the 151-line static
        # context dump that previously inflated prompt size and led the adapter
        # to re-grep everything (it ignored the static context and verified via
        # grep anyway — 0 MCP calls, 31 greps in step-1 of PR #13515's run).
        # Pass only a short pointer so the adapter knows the MCP server is
        # available and which commit to query.
        vllm_report_context = ""
        if self.state.vllm_report_path:
            vllm_report_context = (
                f"vllm-report MCP server is registered in opencode.jsonc. "
                f"Call its tools dynamically (see \"vllm-report MCP Tools\" "
                f"section below). This step's upstream vLLM commit is "
                f"{step['end_commit'][:8]} — call "
                f"tool_get_adaptation_guide(sha=\"{step['end_commit']}\") "
                f"FIRST to get the impact map.")
            ts_print(f"\n[ai_analysis] {step_id}: vllm-report MCP available "
                     f"(dynamic mode, no static context) for {step['end_commit'][:8]}")

        # Budget applies to the pre_ci (format/mypy/UT) fix loop only — the
        # per-step E2E retry budget (3) in process_steps is unchanged.
        # 5 attempts: run 34078835752 (deepseek-v4-flash) converged 34→30→5
        # UT failures in 3 attempts but reverted with 5 left — one round
        # short; the family needs headroom for a format/mypy regression
        # round (attempt-2) plus the closing rounds.
        for attempt in range(1, 6):
            role = "adapter-fix" if error_logs else "adapter"
            if role == "adapter-fix":
                # Targeted upstream diff (runtime paths only) — the full
                # upstream patch is skipped when large; a focused diff makes
                # the change surface visible so no-op claims need evidence
                # (multistream misdiagnosis, run 32101793062).
                upstream_diff = _build_upstream_fix_diff(
                    vllm_path, step["start_commit"], step["end_commit"])
                if upstream_diff:
                    fix_ctx = step_dir / "upstream-fix-context.diff"
                    fix_ctx.write_text(
                        "# Upstream diff (step start..end, runtime paths only) — "
                        "check this BEFORE deciding the step is a no-op.\n\n"
                        + upstream_diff,
                        encoding="utf-8")
                    error_logs = list(error_logs) + [str(fix_ctx)]
            ts_print(f"[ai_analysis] {step_id}: opencode attempt {attempt}, role={role}")
            # Tree sha before the call: ``modified_files`` is the CUMULATIVE
            # diff vs HEAD, so on a retry after an earlier step it is
            # non-empty even when this attempt edited nothing.  Only a
            # before/after sha tells "the adapter never ran" from "it ran
            # and changed nothing".
            tree_sha_before = self._working_tree_diff_sha(ascend_path)
            adapt_result = run_opencode_adapter({
                "step_id": step_id,
                "previous_step_id": previous_step_id,
                "previous_step_summary_path": str(previous_step_summary_path),
                "is_last_step": is_last_step,
                "step_dir": str(step_dir),
                "patch_path": str(patch_path),
                "changed_files_path": str(changed_files_path),
                "commits_path": str(commits_path),
                "ascend_path": ascend_path,
                "release_tag": self.state.release_tag,
                "vllm_path": vllm_path,
                "release_vllm_path": self.state.vllm_release_path or "",
                "role": role,
                "start_commit": step["start_commit"],
                "end_commit": step["end_commit"],
                "error_logs": json.dumps(error_logs, ensure_ascii=False),
                "code_structure_guide_file": EACH_STEP_CODE_STRUCTURE_GUIDE_FILE,
                "mode": role,
                "vllm_report_context": vllm_report_context,
                **self._interface_adapter_inputs(step),
            }, session_id=self.state.session_id)
            if adapt_result.session_id:
                self.state.session_id = adapt_result.session_id

            fatal = getattr(adapt_result, "fatal_reason", "")
            if fatal and (not adapt_result.modified_files
                          or self._working_tree_diff_sha(ascend_path)
                          == tree_sha_before):
                # The adapter never ran (context limit / non-retryable API
                # rejection).  Never launder that into a no-op step: an
                # unchanged tree here means "nothing was attempted", not
                # "nothing to adapt" — run 47376794639 shipped 18 no-op
                # steps on top of dead sessions.  Fail the step so the retry
                # (fresh session: run_opencode_adapter already dropped it)
                # either works or the run stops honestly.
                ts_print(f"[ai_analysis] {step_id}: adapter unavailable "
                         f"({fatal}) — failing the step instead of treating "
                         f"it as a no-op")
                self.state.test_errors = [
                    f"adapter unavailable (environment failure, not a code "
                    f"failure): {fatal}"]
                return False

            # E2E test cases are frozen: any adapter edit under tests/e2e/
            # is reverted immediately and voids the attempt.  The warning is
            # passed back via error_logs so the next attempt knows the rule
            # (run 32101793062: adapter rewrote dspark golden values to the
            # measured failure — a test relaxation, not an adaptation).
            reverted_tests = _revert_e2e_test_edits(ascend_path)
            if reverted_tests:
                warning = (
                    "E2E test cases (tests/e2e/) must NEVER be modified — "
                    "assertions, golden values and parametrizations are frozen. "
                    f"The following edit(s) were reverted: {', '.join(reverted_tests)}. "
                    "Adapt the vllm_ascend/ source code instead; tests/e2e/ files "
                    "cannot be part of the adaptation."
                )
                ts_print(f"[ai_analysis] {step_id}: REVERTED forbidden e2e test "
                         f"edit(s): {reverted_tests}")
                warn_path = step_dir / f"e2e-test-edit-warning-{attempt}.txt"
                warn_path.write_text(warning + "\n", encoding="utf-8")
                error_logs = [str(warn_path)]
                continue

            # Sha of the tree the adapter just produced — the baseline both the
            # drift check below and the zero-progress guard compare against.
            adapter_sha = self._working_tree_diff_sha(ascend_path)
            earlier_attempt = (pre_ci_seen_shas.get(adapter_sha)
                               if adapter_sha else None)
            if (earlier_attempt is not None
                    and earlier_attempt != pre_ci_last_checked_attempt):
                # A→B→A: this attempt reproduced a tree an EARLIER round had
                # already produced, so an intervening round's edits are gone.
                # That is not "no progress" (the previous-tree guard cannot see
                # it) — record it as a rollback and keep the adapter in the
                # loop with the failing check list.
                pre_ci_tree_events.append({
                    "attempt": attempt,
                    "kind": "tree-rollback",
                    "detail": (f"the adapter's tree ({adapter_sha[:12]}) is "
                               f"identical to attempt {earlier_attempt}'s — an "
                               f"intervening round's edits were undone before "
                               f"the adapter saw them"),
                })
                ts_print(f"[ai_analysis] {step_id}: TREE ROLLBACK — attempt "
                         f"{attempt}'s diff equals attempt {earlier_attempt}'s "
                         f"({adapter_sha[:12]}); an intervening edit was undone")

            # Zero-progress guard (mirror of the e2e guard in process_steps):
            # a retry that reproduces the exact tree the previous pre_ci
            # round already failed can only reproduce the same failure.
            # Identical rounds push the previous diff back and demand a
            # per-hunk justification (a real chance to break the loop);
            # only after _MAX_PRE_CI_SAME_TREE_ROUNDS consecutive identical
            # trees is the step abandoned (run 46793333353 step-2: the 5th
            # retry reproduced the 4th tree exactly).
            if attempt > 1 and pre_ci_failed_sha:
                tree_sha = adapter_sha
                if tree_sha and tree_sha == pre_ci_failed_sha:
                    pre_ci_same_tree_rounds += 1
                    warn_path = step_dir / "zero-progress-pre-ci-warning.txt"
                    warn_path.parent.mkdir(parents=True, exist_ok=True)
                    if pre_ci_same_tree_rounds >= _MAX_PRE_CI_SAME_TREE_ROUNDS:
                        ts_print(f"[ai_analysis] {step_id}: pre_ci fix attempt "
                                 f"made no diff change for "
                                 f"{pre_ci_same_tree_rounds} consecutive "
                                 f"round(s) ({tree_sha[:12]}) — same tree "
                                 f"cannot pass the same checks, giving up")
                        error_logs = [str(warn_path)] + list(error_logs)
                        pre_ci_passed = False
                        break
                    # Hand the previous attempt's own diff back so the adapter
                    # can justify (or delete) each hunk instead of re-emitting
                    # it.  No extra LLM call — the file rides along in the
                    # next adapter prompt's error content.
                    prev_diff_path = (step_dir
                                      / "zero-progress-previous-diff.patch")
                    prev_diff = run_git(ascend_path, "diff", "HEAD")
                    if len(prev_diff) > _PREV_DIFF_INLINE_LIMIT:
                        prev_diff = (
                            prev_diff[:_PREV_DIFF_INLINE_LIMIT]
                            + "\n...[truncated — read the rest with "
                              f"`git -C {ascend_path} diff HEAD`]...\n")
                    prev_diff_path.write_text(
                        "# The working-tree diff that produced the SAME "
                        "failing pre_ci result (vs HEAD).\n"
                        "# Justify every hunk before editing; see the "
                        "fatal-warning above.\n\n" + prev_diff,
                        encoding="utf-8")
                    warn_path.write_text(
                        ZERO_PROGRESS_PRE_CI_WARNING.format(
                            round=attempt, sha=tree_sha[:12],
                            same=pre_ci_same_tree_rounds,
                            limit=_MAX_PRE_CI_SAME_TREE_ROUNDS),
                        encoding="utf-8")
                    error_logs = ([str(warn_path), str(prev_diff_path)]
                                  + list(error_logs))
                    ts_print(f"[ai_analysis] {step_id}: pre_ci fix attempt "
                             f"changed nothing (tree {tree_sha[:12]} already "
                             f"tested and failed, round "
                             f"{pre_ci_same_tree_rounds}/"
                             f"{_MAX_PRE_CI_SAME_TREE_ROUNDS}) — re-analyzing "
                             f"with the previous diff, no pre_ci")
                    continue
                pre_ci_same_tree_rounds = 0

            # pre_ci: mechanical checks (version, format, imports, temp files)
            # vllm_release_path adds the release-lane passes: mypy against
            # the release tree + symbol-level import checks.  mypy/CPU-UT are
            # deferred to the final quality gate by default
            # (MAIN2MAIN_PRE_CI_STATICS=0) — they are the only checks that
            # take ~10 min each, and every attempt paid them again.
            check_result = run_check(
                ascend_path, self.state.release_tag, vllm_path=vllm_path,
                vllm_release_path=self._release_gate_path(),
                artifact_dir=step_dir,
                statics=_pre_ci_statics_enabled())
            pre_ci_passed = check_result["all_passed"]
            # Durability check: every check is supposed to be read-only apart
            # from format's --fix hooks.  When the tree they verified is not
            # the tree the adapter produced, name the files the hooks rewrote
            # and hand the evidence to the adapter — otherwise the next round
            # re-emits a fix that is already gone (run 46925603949).
            post_sha = self._working_tree_diff_sha(ascend_path)
            fmt_check = next((c for c in check_result.get("checks", [])
                              if c.get("name") == "format"), None) or {}
            fmt_autofix = fmt_check.get("autofix") or {}
            attempt_event = ""
            if adapter_sha and post_sha and post_sha != adapter_sha:
                rewritten = fmt_autofix.get("files") or []
                hooks = fmt_autofix.get("hooks") or []
                attempt_event = "check-rewrite"
                detail = (
                    f"a pre_ci check rewrote the tree "
                    f"({adapter_sha[:12]} → {post_sha[:12]})"
                    + (f" — format auto-fix hook(s) {', '.join(hooks)} rewrote "
                       f"{', '.join(rewritten)}" if rewritten
                       else " — format reported no rewrite, so a different "
                            "check or an external process changed it"))
                pre_ci_tree_events.append({
                    "attempt": attempt,
                    "kind": "check-rewrite",
                    "detail": detail,
                    "files": rewritten,
                    "hooks": hooks,
                    "report": fmt_autofix.get("report", ""),
                })
                ts_print(f"[ai_analysis] {step_id}: TREE DRIFT after pre_ci "
                         f"attempt {attempt}: {detail}")
                if fmt_autofix.get("report"):
                    ts_print(f"[ai_analysis] {step_id}: auto-fix evidence → "
                             f"{fmt_autofix['report']}")
            if adapter_sha:
                pre_ci_seen_shas.setdefault(adapter_sha, attempt)
            if post_sha:
                pre_ci_seen_shas.setdefault(post_sha, attempt)
            pre_ci_last_checked_attempt = attempt
            tree_events_path = self._write_pre_ci_tree_events(
                step_dir, pre_ci_tree_events)
            # Durable per-attempt trace for the run summary.  Only FAILING
            # attempts leave a file otherwise (pre_ci_check.json, overwritten
            # each time), so a job page could say "the step passed" but never
            # "it took 3 format/mypy/UT rounds to get there".  retry_count is
            # the e2e round this pre_ci precedes — the same number that names
            # tests/round-<n>-result.json.
            record_pre_ci_attempt(step_dir, step_id, self.state.retry_count,
                                  check_result, tree_sha=adapter_sha,
                                  post_check_sha=post_sha,
                                  tree_event=attempt_event)
            ut_check = next((c for c in check_result.get("checks", [])
                             if c.get("name") == "ut"), None)
            if ut_check and not ut_check.get("skipped", False):
                ut_failures_per_attempt.append(
                    len(ut_check.get("violations") or []))
            if not pre_ci_passed:
                log_path = step_dir / PRE_CI_CHECK_FILE
                log_path.write_text(json.dumps(check_result, indent=2, ensure_ascii=False))
                error_logs = [str(log_path)]
                # The full pytest stdout (complete tracebacks) — the inlined
                # violations carry only ~900-char excerpts.
                ut_log = next((c.get("log_path")
                               for c in check_result.get("checks", [])
                               if c.get("name") == "ut" and c.get("log_path")),
                              "")
                if ut_log and Path(ut_log).exists():
                    error_logs.append(ut_log)
                # Tree-mutation evidence: name the hook that rewrote the
                # adapter's hunks and show the before/after diff. Without it
                # the adapter cannot tell "my fix was wrong" from "my fix was
                # reverted by the formatter before mypy ever saw it".
                if tree_events_path:
                    error_logs.append(str(tree_events_path))
                if fmt_autofix.get("report"):
                    error_logs.append(fmt_autofix["report"])
                last_failed_check = check_result
                # Record the failing tree for the zero-progress guard; a new
                # failing tree restarts the warn cycle.
                pre_ci_failed_sha = self._working_tree_diff_sha(ascend_path)
                pre_ci_same_tree_rounds = 0
                failures = []
                for check in check_result.get("checks", []):
                    if not check["passed"]:
                        st = "SKIPPED" if check.get("skipped", False) else "FAILED"
                        failures.append(f"{check['name']}: {st} — {check.get('detail', '')}")
                ts_print(f"[ai_analysis] {step_id}: pre_ci FAILED ({len(failures)} check(s)):")
                for f in failures:
                    ts_print(f"  {f}")
                # Harness/env errors (e.g. an unrecoverable mypy fatal whose
                # target does not exist in this baseline tree) are not
                # fixable by the adapter: retrying it would burn the next
                # 4 full pre_ci rounds for nothing.
                failed_checks = [c for c in check_result.get("checks", [])
                                 if not c["passed"]]
                if failed_checks and all(
                        c.get("harness_error", False) for c in failed_checks):
                    ts_print(f"[ai_analysis] {step_id}: pre_ci failed on "
                             f"harness/env error; retrying the adapter cannot "
                             f"fix it — stopping the pre_ci retry loop")
                    pre_ci_passed = False
                    break
            else:
                error_logs = []
                ts_print(f"[ai_analysis] {step_id}: pre_ci passed on attempt {attempt}")

            # adapter-qa: logic review — only when pre_ci passed.
            # If pre_ci found mechanical issues the attempt will retry anyway,
            # so reviewing broken code is wasted time.
            if pre_ci_passed:
                review_issues, style_issues, new_qa_sid = self._run_adapter_qa(
                    ascend_path=ascend_path,
                    vllm_path=vllm_path,
                    step_id=step_id,
                    step_dir=str(step_dir),
                    release_tag=self.state.release_tag,
                    upstream_patch_path=str(step_dir / VLLM_GIT_PATCH_FILE),
                    qa_session_id=self.state.qa_session_id,
                    vllm_release_path=self.state.vllm_release_path or "",
                )
                if new_qa_sid:
                    self.state.qa_session_id = new_qa_sid
                review_passed = not review_issues
            else:
                review_issues = []
                style_issues = []
                review_passed = False
                ts_print(f"[ai_analysis] {step_id}: critic skipped (pre_ci failed)")
            if review_issues or style_issues:
                review_path = step_dir / ADAPTER_QA_FILE
                findings = list(review_issues) + list(style_issues)
                if style_issues:
                    findings.append(
                        "\n[style] The maintainability findings above are NOT "
                        "mechanical: rewrite the shape (one guarded branch), "
                        "do not wrap the added helper in a guard.")
                review_path.write_text("\n".join(findings), encoding="utf-8")
                ts_print(f"[ai_analysis] {step_id}: critic found "
                         f"{len(review_issues)} runtime + {len(style_issues)} "
                         f"maintainability issue(s) → {review_path}")
                if error_logs:
                    error_logs.append(str(review_path))
                else:
                    error_logs = [str(review_path)]
            else:
                ts_print(f"[ai_analysis] {step_id}: critic passed")

            # QA (adapter-qa) gets exactly one fix round: attempt 1 issues are
            # fixed by attempt 2, then e2e is the arbiter regardless of review
            # outcome. Static review cannot settle semantic disputes (e.g.
            # packed-vs-summed KV pools), so iterating it further burns time
            # without converging; e2e verdict is the only signal that matters.
            # pre_ci stays a hard gate across all attempts.
            # Maintainability findings share the same one-round budget: the
            # functional verdict still decides, and whatever shape issue
            # survives is recorded for the PR body instead of failing a
            # functionally correct step.
            style_pending = bool(style_issues) and not style_rework_used
            if style_pending:
                style_rework_used = True
                ts_print(f"[ai_analysis] {step_id}: maintainability rework "
                         f"round (1 of 1) — shape issues fed back to adapter-fix")
            if pre_ci_passed and (review_passed or attempt >= 2) and not style_pending:
                if not review_passed:
                    ts_print(f"[ai_analysis] {step_id}: critic still has issues after "
                             f"1 fix round — proceeding to e2e anyway")
                if style_issues:
                    self.state.style_risks.extend(
                        f"{step_id}: {issue}" for issue in style_issues)
                    ts_print(f"[ai_analysis] {step_id}: {len(style_issues)} "
                             f"maintainability issue(s) remain after the rework "
                             f"round — recorded for the PR body")
                break

        if pre_ci_passed and attempt >= 2 and last_failed_check is not None:
            # pre_ci recovered after >=1 failed attempt — the fix knowledge
            # (which contract drifted, which checks) belongs in the lesson KB,
            # same as e2e/gate recoveries (run 33976675052 step-1 and
            # run 33944487577 step-7 died on the same family twice).
            submit_pre_ci_lesson(self.state.vllm_report_path, step_id,
                                 last_failed_check,
                                 release_tag=self.state.release_tag)

        if not pre_ci_passed:
            ts_print(f"[ai_analysis] {step_id}: FAILED after {attempt} "
                     f"attempts (pre_ci never passed) — skipping e2e")
            # Even a failed run converged partway — record the trajectory
            # and remaining failures so the next run reuses that evidence
            # (runs died on the same family twice with no carry-over).
            submit_pre_ci_exhausted_lesson(
                self.state.vllm_report_path, step_id, last_failed_check,
                ut_failures_per_attempt, release_tag=self.state.release_tag,
                tree_events=pre_ci_tree_events)
            self.state.test_errors = error_logs if error_logs else []
            # Reset accidental vllm edits on this exit too — run() checks
            # out last_verified_commit next and a dirty vllm tree makes
            # that checkout fail (crashing before final_status.json).
            reset_r = subprocess.run(
                ["git", "checkout", "--", "."],
                cwd=vllm_path, capture_output=True, text=True,
            )
            if reset_r.returncode != 0:
                ts_print(f"[ai_analysis] {step_id}: failed to reset vllm: "
                         f"{reset_r.stderr.strip()}")
            return False

        self.state.test_errors = []

        # Track whether the adapter made any vllm-ascend code change.
        # process_steps skips the per-step e2e for no-op steps and defers
        # their validation to the final gate's single regression round.
        self.state.last_step_is_noop = bool(adapt_result and adapt_result.is_noop)

        summary_path = step_dir / EACH_STEP_SUMMARY_FILE
        if adapt_result and adapt_result.step_summary and not summary_path.exists():
            summary_path.write_text(adapt_result.step_summary, encoding="utf-8")

        # Clean up review artifacts (e.g. .archive/review.json) that opencode
        # may have left behind during adapter-qa — these should not be committed.
        archive_dir = Path(ascend_path) / ".archive"
        if archive_dir.exists():
            shutil.rmtree(archive_dir)
            ts_print(f"[ai_analysis] {step_id}: removed .archive/ (review artifact)")

        adaptation_patch_path = step_dir / EACH_STEP_TARGET_PATCH_FILE
        # git diff HEAD excludes untracked files — run git add -N first
        # so new files created by the adaptation appear in the patch.
        subprocess.run(["git", "add", "-N", "."], cwd=ascend_path,
                       capture_output=True)
        # Verify the working tree includes format fixes (if any).  Display
        # only -> lenient decode (file names in the stat can be non-UTF-8).
        diff_stat = subprocess.run(
            ["git", "diff", "--stat", "HEAD"], cwd=ascend_path,
            capture_output=True,
        ).stdout.decode("utf-8", "replace").strip()
        if diff_stat:
            ts_print(f"[ai_analysis] {step_id}: working tree diff before patch capture:\n{diff_stat[:500]}")
        # Byte-exact: run_tests applies this patch, so a lossy decode would
        # corrupt any non-UTF-8 hunk (run 47524837508's crash shape).
        adaptation_patch_path.write_bytes(
            run_git_bytes(ascend_path, "diff", "HEAD"))

        changed_files = run_git(ascend_path, "diff", "--name-only", "HEAD").strip().splitlines()
        changed_files = [f for f in changed_files if f]  # filter empty lines

        ascend_head = run_git(ascend_path, "rev-parse", "HEAD").strip()

        self.state.cur_vllm_commit = step["end_commit"]
        self.state.cur_ascend_commit = ascend_head
        self.state.cur_patch_path = str(adaptation_patch_path)
        self.state.changed_files = changed_files

        ts_print(f"[ai_analysis] {step_id}: done, "
              f"is_noop={getattr(adapt_result, 'is_noop', False)}, "
              f"modified={getattr(adapt_result, 'modified_files', [])}, "
              f"vllm={step['end_commit'][:8]}, ascend={ascend_head[:8]}")

        # Reset any accidental changes to vllm (opencode should only touch
        # vllm-ascend, but may sometimes modify vllm).  Dirty vllm breaks the
        # next step's git checkout.
        reset_r = subprocess.run(
            ["git", "checkout", "--", "."],
            cwd=vllm_path, capture_output=True, text=True,
        )
        if reset_r.returncode != 0:
            ts_print(f"[ai_analysis] {step_id}: failed to reset vllm: {reset_r.stderr.strip()}")

        # Shadow interface gate: record what an enforcing gate would block.
        # Runs after the adapter and QA wrote their summaries, so the evidence
        # is complete; never changes the return value here.
        self._append_potential_gate_blocks(step_dir)

        return True

    def _run_e2e_test(self):
        step = self.state.steps[self.state.current_step]
        step_id = step["id"]
        ts_print(f"run_e2e_test: {step_id} round={self.state.retry_count}")
        self._last_e2e_blocking: list[str] | None = None
        self._last_e2e_cases: list[str] | None = None

        if os.getenv("SKIP_E2E_TEST", "false").lower() == "true":
            ts_print("[run_e2e_test] SKIP_E2E_TEST=true, treating as passed")
            return True

        # Zero-source-delta first attempt (marker bump / docs / configs
        # only): defer validation to the final gate's regression e2e, same
        # as an adapter-judged no-op.  On fix rounds (retry_count > 0) a
        # red e2e is outstanding — it must actually re-run, never skip its
        # way into a commit.
        changed = [f for f in (self.state.changed_files or []) if f]
        if self.state.retry_count == 0 and not _has_source_changes(changed):
            self.state.last_step_e2e_passed = False
            ts_print(f"[run_e2e_test] {step_id}: only non-source changes "
                     f"({changed or '(none)'}), skipping e2e")
            return True

        # Fix rounds re-run ONLY the cases the previous round failed.  A
        # full allowlist round costs ~25 min of a 16-card pool no matter how
        # small the failure is (the wall clock follows the slowest suite),
        # while the failing suite alone is a couple of minutes — that is what
        # makes the 5-round budget affordable.  The reduced round is not the
        # verdict on its own: a green one is confirmed against the whole
        # allowlist below, on the same tree.
        reuse = list(getattr(self, "_e2e_retry_cases", None) or [])
        reduced = bool(reuse) and self.state.retry_count > 0
        if reduced:
            ts_print(f"[run_e2e_test] {step_id}: fix round re-runs only the "
                     f"{len(reuse)} case(s) the previous round failed")
        test_cases = reuse if reduced else _resolve_test_cases()

        ts_print(f"The adaptation patch is at: {self.state.cur_patch_path}")
        result = self._run_e2e_cases(step_id, test_cases)
        test_passed = self._finish_e2e_round(step_id, result)

        if (test_passed and reduced
                and os.getenv("MAIN2MAIN_E2E_CONFIRM_FULL", "1") != "0"):
            # A reduced round only proves the previously failing cases now
            # pass; the fix could have broken a suite the reduced set
            # skipped.  One full-allowlist round on the same tree is the
            # price of the cheaper retries (MAIN2MAIN_E2E_CONFIRM_FULL=0
            # opts out and leaves the final gate as the only sweep).
            ts_print(f"[run_e2e_test] {step_id}: reduced fix round is green "
                     f"— confirming the full allowlist before commit")
            result = self._run_e2e_cases(step_id, _resolve_test_cases())
            test_passed = self._finish_e2e_round(step_id, result)

        return test_passed

    def _run_e2e_cases(self, step_id: str, test_cases: list[str] | None) -> dict:
        """One run_tests execution for this step's current tree."""
        ascend_path = self.state.vllm_ascend_path
        before_untracked = self._snapshot_untracked(ascend_path)
        try:
            result = run_tests(
                vllm_path=self.state.vllm_path,
                vllm_commit=self.state.cur_vllm_commit,
                ascend_path=ascend_path,
                ascend_commit=self.state.cur_ascend_commit,
                patch_path=self.state.cur_patch_path or None,
                step_id=step_id,
                test_cases=test_cases,
                test_timeouts=_resolve_test_timeouts(),
                remote=os.getenv("MAIN2MAIN_RUN_TESTS_REMOTE") or None,
                round_number=self.state.retry_count,
                log_dir=str(WORKSPACE_DIR / STEPS_DIR),
            )
        finally:
            self._quarantine_test_artifacts(
                ascend_path, before_untracked,
                WORKSPACE_DIR / STEPS_DIR / str(step_id),
                f"{step_id} e2e round {self.state.retry_count}")
        return result

    def _finish_e2e_round(self, step_id: str, result: dict) -> bool:
        """Record one e2e round's verdict and remember what to re-run next."""
        test_passed = result.get("can_commit", False)
        # Write the e2e result dict to a known path so fix-mode error_logs
        # can reference it.  run_tests also writes this file, but the dict
        # is already returned — write it here so the path is predictable.
        tests_dir = WORKSPACE_DIR / STEPS_DIR / str(step_id) / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        summary_log = str(tests_dir / f"round-{self.state.retry_count}-result.json")
        summary_log_path = Path(summary_log)
        if not summary_log_path.exists():
            summary_log_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        ts_print(f"test_passed={test_passed}, ci_result={result.get('ci_result')}")
        self.state.last_step_e2e_passed = test_passed

        if not test_passed:
            # Fix-mode contract: test_errors = [detail file, result json] so
            # the adapter's fix round reads the per-test error details
            # directly (extraction logic lives with the classifiers in
            # run_tests so both execution paths stay byte-identical).
            detail_file = build_test_errors_detail(
                result.get("suite_results", {}), self.state.retry_count,
                tests_dir, Path(summary_log))
            self.state.test_errors = (
                [str(detail_file), summary_log] if detail_file
                else [summary_log])
            suites = result.get("suite_results") or []
            if isinstance(suites, dict):
                suites = list(suites.values())
            self._last_e2e_blocking = sorted(
                r.get("test", "") for r in suites
                if isinstance(r, dict) and r.get("ci_result") not in PASS_RESULTS
                and r.get("test"))
            self._last_e2e_cases = self._failed_case_ids(suites)
            # Next fix round: the exact cases, or the whole suite when the
            # failure has no case granularity (collection/import crash,
            # timeout kill, empty pytest summary).
            self._e2e_retry_cases = (
                list(self._last_e2e_cases) or list(self._last_e2e_blocking))
        else:
            self._last_e2e_blocking = None
            self._last_e2e_cases = []
            self._e2e_retry_cases = []

        return test_passed

    @staticmethod
    def _failed_case_ids(suites: list[dict]) -> list[str]:
        """The failing test NODE IDs of one round, from the per-suite summaries.

        run_tests already writes ``<suite>-summary.json`` next to each log
        (that is what the fix-mode error digest reads); the node ids there are
        the only case-level record of the round, so the stop-loss can tell
        "same suite, different cases" (progress) from "byte-for-byte the same
        failures" (the run 41014231793 shape: one suite, one assertion, two
        rounds, zero steps).
        """
        cases: list[str] = []
        for r in suites:
            if not isinstance(r, dict) or r.get("ci_result") in PASS_RESULTS:
                continue
            summary_path = Path(str(r.get("summary_path") or ""))
            data: dict = {}
            if summary_path.is_file():
                try:
                    data = json.loads(summary_path.read_text(
                        encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    data = {}
            found = [c for c in (data.get("failed_test_cases") or []) if c]
            if found:
                cases.extend(found)
            elif r.get("test"):
                cases.append(str(r["test"]))
        return sorted(set(cases))

    def _fill_unattributed_analysis(self, unattributed: list[str],
                                     cumulative_patch_path: Path) -> list[dict]:
        """Invoke description-fill agent to analyze unattributed files.

        Returns a list of dicts (same shape as ``step_items`` entries) with
        ``files``, ``cause``, ``change``, ``upstream_links`` populated by the
        agent.  Returns an empty list if the agent fails or produces no
        parseable output — caller falls back to a catch-all row.
        """
        if not unattributed:
            return []
        import tempfile
        # Write unattributed file list + concatenate existing step summaries
        # for context.  Use a dedicated step_dir so the agent's step_summary.md
        # output doesn't clobber real step summaries.
        fill_dir = Path(tempfile.mkdtemp(prefix="description_fill_"))
        try:
            unattributed_set = set(unattributed)
            unattributed_files_path = fill_dir / "unattributed_files.txt"
            unattributed_files_path.write_text(
                "\n".join(unattributed) + "\n", encoding="utf-8")
            # Build a FILTERED patch containing only the unattributed files'
            # diffs.  Passing the full cumulative patch wastes tokens on files
            # the agent doesn't need to analyze (those already attributed to
            # steps).  If filtering fails, fall back to the full patch.
            filtered_patch_path = fill_dir / "unattributed.patch"
            try:
                full_patch = cumulative_patch_path.read_text(
                    encoding="utf-8", errors="replace")
                filtered_lines: list[str] = []
                in_hunk = False
                current_file: str = ""
                for line in full_patch.splitlines():
                    if line.startswith("diff --git a/"):
                        # Start of a new file's diff.  Extract path and decide
                        # whether to include this section.
                        parts = line.split()
                        current_file = parts[-1][2:] if len(parts) >= 4 else ""
                        in_hunk = current_file in unattributed_set
                    if in_hunk:
                        filtered_lines.append(line)
                filtered_patch_path.write_text(
                    "\n".join(filtered_lines) + "\n", encoding="utf-8")
                patch_for_agent = filtered_patch_path
                ts_print(f"[generate_final_post] filtered patch: "
                         f"{len(filtered_lines)} lines for {len(unattributed)} "
                         f"unattributed files (full patch was "
                         f"{len(full_patch.splitlines())} lines)")
            except Exception as e:
                ts_print(f"[generate_final_post] patch filtering failed ({e}), "
                         f"using full cumulative patch")
                patch_for_agent = cumulative_patch_path
            # Concatenate all existing step summaries as previous context.
            prev_summaries: list[str] = []
            for i in range(self.state.current_step):
                s = self.state.steps[i]
                ssp = WORKSPACE_DIR / STEPS_DIR / s["id"] / EACH_STEP_SUMMARY_FILE
                if ssp.exists():
                    prev_summaries.append(
                        f"--- {s['id']} ---\n"
                        + ssp.read_text(encoding="utf-8"))
            prev_summary_path = fill_dir / "previous_summaries.md"
            prev_summary_path.write_text(
                "\n\n".join(prev_summaries) or "(no prior summaries)",
                encoding="utf-8")
            release_tag = self.state.release_tag or "0.0.0"
            ts_print(f"\n[generate_final_post] invoking description-fill agent "
                     f"({len(unattributed)} files, release_tag={release_tag})")
            run_opencode_adapter({
                "role": "description-fill",
                "step_id": "unattributed",
                "step_dir": str(fill_dir),
                "ascend_path": str(self.state.vllm_ascend_path),
                "vllm_path": str(self.state.vllm_path),
                "patch_path": str(patch_for_agent),
                "changed_files_path": str(unattributed_files_path),
                "previous_step_summary_path": str(prev_summary_path),
                "release_tag": release_tag,
                "is_last_step": "true",
                "mode": "description-fill",
            })
            out_summary = fill_dir / EACH_STEP_SUMMARY_FILE
            if not out_summary.exists():
                ts_print("[generate_final_post] description-fill produced no "
                         f"step_summary.md at {out_summary}")
                return []
            out_text = out_summary.read_text(encoding="utf-8")
            ts_print(f"[generate_final_post] description-fill output: "
                     f"{len(out_text.splitlines())} lines")
            # Parse each `- unattributed-N: Adapted — <files>` entry.
            items = self._parse_unattributed_entries(out_text)
            if items:
                ts_print(f"\n[generate_final_post] description-fill produced "
                         f"{len(items)} analysis entries for "
                         f"{sum(len(it['files']) for it in items)} files")
            else:
                ts_print("[generate_final_post] description-fill produced no "
                         "parseable entries")
            return items
        except Exception as e:
            ts_print(f"[generate_final_post] description-fill agent failed: {e}")
            return []
        finally:
            shutil.rmtree(fill_dir, ignore_errors=True)

    def _parse_unattributed_entries(self, summary_text: str) -> list[dict]:
        """Parse `- unattributed-N: Adapted — <files>` entries from the
        description-fill agent's output.

        Returns list of dicts: ``{files, cause, change, upstream_links}``.
        Mirrors the per-step parser in ``generate_final_post`` but keyed on
        ``unattributed-N`` headers instead of ``step-N``.
        """
        commit_url = "https://github.com/vllm-project/vllm/commit"
        items: list[dict] = []
        # Match `- unattributed-N: Adapted — ...` headers (N is any digit).
        header_re = re.compile(r"^- unattributed-\d+:\s*Adapted\s*—\s*(.*)$")
        # Split on header lines — each section starts with a header.
        sections: list[tuple[str, list[str]]] = []
        current_header: str = ""
        current_lines: list[str] = []
        for line in summary_text.splitlines():
            m = header_re.match(line.strip())
            if m:
                if current_header:
                    sections.append((current_header, current_lines))
                current_header = m.group(1)
                current_lines = []
            elif current_header:
                current_lines.append(line)
        if current_header:
            sections.append((current_header, current_lines))
        for header_tail, body_lines in sections:
            files = list(re.findall(r"`([^`]+)`", header_tail))
            if not files:
                continue
            cause = ""
            change = ""
            upstream_links: list[str] = []
            collecting = ""
            parts: list[str] = []
            for dline in body_lines:
                dl = dline.strip()
                if dl.startswith("Cause:"):
                    if collecting == "change":
                        change = " ".join(parts)
                    collecting = "cause"
                    parts = [dl.removeprefix("Cause:").strip()]
                    continue
                if dl.startswith("Change:"):
                    if collecting == "cause":
                        cause = " ".join(parts)
                    collecting = "change"
                    parts = [dl.removeprefix("Change:").strip()]
                    continue
                if dl.startswith("Upstream source:") or dl.startswith("Upstream commit:"):
                    m = re.search(r"\[([^\]]+)\]\(([^\)]+)\)", dl)
                    if m:
                        upstream_links.append(f"[{m.group(1)[:8]}]({m.group(2)})")
                    else:
                        sha = dl.split(":", 1)[1].strip()
                        # Same guard as the plain-SHA parser below: only a
                        # real sha becomes a link ("(unknown ...)" must not).
                        if re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
                            upstream_links.append(f"[{sha[:8]}]({commit_url}/{sha})")
                    continue
                if collecting and parts and dline.startswith(("  ", "\t")):
                    parts.append(dl)
            if collecting == "cause":
                cause = " ".join(parts)
            elif collecting == "change":
                change = " ".join(parts)
            items.append({
                "files": files,
                "cause": cause,
                "change": change,
                "upstream_links": upstream_links,
            })
        return items

    def generate_final_post(self):
        # The last successful step's patch is cumulative: git diff HEAD after all
        # successful adaptations. Prefer its cumulative summary, and fall back to
        # concatenating available step summaries if the last one is missing.
        # Squash per-step checkpoint commits into one so the PR always has a
        # single commit.  Must run BEFORE the current_step==0 check because
        # old runs may have left step commits on a reused branch — even if
        # this run adapted zero steps, the branch may still have stale commits.
        ascend_path = Path(self.state.vllm_ascend_path)
        step_count = subprocess.run(
            ["git", "rev-list", "--count",
             f"{self.state.original_ascend_ref}..HEAD"],
            cwd=str(ascend_path), capture_output=True, text=True,
        )
        if (step_count.returncode == 0
                and int(step_count.stdout.strip() or "0") > 1):
            run_git(ascend_path, "reset", "--soft",
                    self.state.original_ascend_ref)
            # Backstop: a .github/workflows edit must never reach the pushed
            # commit (run 35513059821's PAT-scope rejection).  The adapter
            # sessions are already bracketed; this catches anything else.
            ci_config_guard.strip(ascend_path, "final squash")
            run_git(ascend_path, "add", "-A")
            target = self.state.target_commit or self.state.cur_vllm_commit
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            commit_msg = (
                f"main2main: sync vllm upstream "
                f"({self.state.base_commit[:8]}...{target[:8]}) [{ts}]"
            )
            run_git(ascend_path, "commit", "-s", "-m", commit_msg)
            ts_print(f"\n[generate_final_post] Squashed step commits into: "
                     f"{commit_msg}")
        else:
            ts_print("[generate_final_post] No step commits to squash (branch at baseline)")

        if self.state.current_step == 0:
            ts_print("[generate_final_post] fail to upgrade, no step success")
            (WORKSPACE_DIR / FINAL_SUMMARY_FILE).write_text(
                "main2main adaptation failed — no steps completed.\n", encoding="utf-8"
            )
            (WORKSPACE_DIR / FINAL_STATUS_FILE).write_text(
                json.dumps({"status": "failed", "steps_completed": 0, "steps_total": self.state.total_steps,
                            "reached_commit": "", "old_commit": self.state.base_commit,
                            "new_commit": self.state.target_commit or ""}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8"
            )
            # No PR is created for a zero-success run (flow.run skips the
            # push) — a PR would carry only a "failed" description and the
            # last-attempted (broken) diff.  Do NOT copy that patch into
            # final_target.patch.
            return

        last_step = self.state.steps[self.state.current_step - 1]
        step_dir = WORKSPACE_DIR / STEPS_DIR / last_step["id"]
        final_summary_path = WORKSPACE_DIR / FINAL_SUMMARY_FILE
        step_patch = step_dir / EACH_STEP_TARGET_PATCH_FILE
        # Prefer the gate-regenerated cumulative patch (includes format/mypy
        # fixes made by the final quality gate).  The step patch was captured
        # BEFORE the gate, so it lacks those fixes.
        gate_patch = WORKSPACE_DIR / "gate_final_patch"
        if gate_patch.exists() and gate_patch.stat().st_size > 0:
            shutil.copy2(gate_patch, WORKSPACE_DIR / FINAL_TARGET_PATCH_FILE)
            ts_print("\n[generate_final_post] Using gate-regenerated patch (with gate fixes) as final_target.patch")
        elif step_patch.exists():
            # Fall back to the last step's patch — but verify it has real
            # files beyond .github/vllm-main-verified.commit.  When the final
            # quality gate FAILED (e.g. 131 UT env failures in PR #13657),
            # gate_final_patch is never written; and if the last step was a
            # noop, its step_target.patch only contains the tracking file
            # (`git diff HEAD` after commits = uncommitted delta only).
            # Copying that produces an EMPTY file list in the PR description.
            # Detect this and regenerate the true cumulative diff from git.
            step_patch_text = step_patch.read_text(
                encoding="utf-8", errors="replace")
            if _extract_diff_files(step_patch_text):
                shutil.copy2(step_patch, WORKSPACE_DIR / FINAL_TARGET_PATCH_FILE)
            else:
                ts_print("[generate_final_post] last step patch has no real "
                         "files — regenerating cumulative diff from git "
                         "(gate_final_patch missing)")
                subprocess.run(["git", "add", "-N", "."], cwd=str(ascend_path),
                               capture_output=True)
                cumulative_patch = run_git_bytes(
                    ascend_path, "diff", self.state.original_ascend_ref)
                (WORKSPACE_DIR / FINAL_TARGET_PATCH_FILE).write_bytes(
                    cumulative_patch)
                n_lines = cumulative_patch.count(b"\n")
                ts_print(f"[generate_final_post] regenerated cumulative diff "
                         f"({n_lines} lines) as "
                         f"final_target.patch")

        # Build PR body: concise numbered list matching PR #5595 style.
        # Each item: "Adapt <files> due to [commit](link) — <cause>"
        commit_url = "https://github.com/vllm-project/vllm/commit"

        # Source of truth for the file list: the cumulative patch
        # (gate_final_patch or fall-back step patch) copied to
        # FINAL_TARGET_PATCH_FILE above.  Per-step EACH_STEP_TARGET_PATCH_FILE
        # is incremental (captured via `git diff HEAD` at adapt time), so when
        # step-1 is retried multiple times only the last retry's files survive
        # — earlier retries' files would be lost from the description.  The
        # cumulative patch captures all changes since original_ascend_ref.
        cumulative_patch_path = WORKSPACE_DIR / FINAL_TARGET_PATCH_FILE
        cumulative_files: list[str] = []
        if cumulative_patch_path.exists():
            cumulative_files = _extract_diff_files(
                cumulative_patch_path.read_text(encoding="utf-8",
                                                errors="replace"))
            ts_print(f"\n[generate_final_post] cumulative patch has "
                     f"{len(cumulative_files)} file(s) for PR description")
        else:
            ts_print("[generate_final_post] WARNING: cumulative patch file "
                     "missing — PR description will have no file list")

        # Collect per-step: adapted files, cause, and triggering commit.
        # Files per step are attributed via the step_summary.md header
        # ("- {step_id}: Adapted — <files>") plus backtick-quoted paths in the
        # Change: field.  Files in the cumulative patch not mentioned in any
        # step summary are surfaced in a separate "Unattributed" row.
        step_items: list[dict] = []
        seen_files: set[str] = set()
        for i in range(self.state.current_step):
            s = self.state.steps[i]
            cause = ""
            change = ""
            upstream_links: list[str] = []
            is_noop = False
            ssp = WORKSPACE_DIR / STEPS_DIR / s["id"] / EACH_STEP_SUMMARY_FILE
            ssp_text = ""
            if ssp.exists():
                ssp_text = ssp.read_text(encoding="utf-8")
                # No-op step: "- step-N: No-op — <reason>" (no adaptation).
                # Such steps only confirm the upstream range has no
                # vllm-ascend impact — collapse them into one summary row
                # instead of an empty table line.
                if re.search(rf"^- {re.escape(s['id'])}:\s*No-op", ssp_text, re.M):
                    is_noop = True
                in_our_step = False
                parts: list[str] = []
                collecting: str = ""  # "cause" or "change"
                for dline in ssp_text.strip().splitlines():
                    dl = dline.strip()
                    # Per-step section: e.g. "- step-2: Adapted — ..."
                    if dl.startswith(f"- {s['id']}:"):
                        in_our_step = True
                        continue
                    # Next step entry starts → stop collecting
                    if in_our_step and dl.startswith("- step-") and ":" in dl:
                        break
                    if not in_our_step:
                        continue
                    if dl.startswith("Cause:"):
                        collecting = "cause"
                        parts = [dl.removeprefix("Cause:").strip()]
                        continue
                    if dl.startswith("Change:"):
                        if collecting == "cause":
                            cause = " ".join(parts)
                        collecting = "change"
                        parts = [dl.removeprefix("Change:").strip()]
                        continue
                    if dl.startswith("Upstream source:") or dl.startswith("Upstream commit:"):
                        # Parse: "Upstream source: [sha](url)" or "Upstream commit: <sha>"
                        m = re.search(r'\[([^\]]+)\]\(([^\)]+)\)', dl)
                        if m:
                            upstream_links.append(f"[{m.group(1)[:8]}]({m.group(2)})")
                        else:
                            # Plain SHA format: "Upstream commit: <sha>".
                            # Only build a link for a real sha — the agent
                            # sometimes writes "(unknown ...)" here, which
                            # must not become a malformed markdown link.
                            sha = dl.split(":", 1)[1].strip()
                            if re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
                                upstream_links.append(
                                    f"[{sha[:8]}]({commit_url}/{sha})")
                        continue
                    # Continuation lines (indented with 2+ spaces or tab).
                    # Only match indented lines — the old fallback (dl and not
                    # dl.startswith("-")) was too broad and caught unrelated
                    # lines like "Upstream commit:" into the cause/change text.
                    if collecting and parts and dline.startswith(("  ", "\t")):
                        parts.append(dl)
                if collecting == "cause":
                    cause = " ".join(parts)
                elif collecting == "change":
                    change = " ".join(parts)
            # The adapter sometimes cites an upstream commit it merely saw
            # in the range's git log rather than the commit that drove this
            # step's change — PR #16424 shipped rows pairing ROCm/doc-only
            # commits with an unrelated adaptation text.  Keep sha-labeled
            # citations only when the cited commit is a member of this
            # step's own chunk; everything else falls back to the routed
            # (ascend-affected) commits at render time.
            upstream_links = _filter_upstream_links(
                upstream_links, {c["sha"][:8] for c in s.get("commits", [])})
            # Attribute cumulative files to this step via the summary header
            # and the Change: field's backtick-quoted paths.  Falls back to
            # mentioning all cumulative files for the step if the adapter
            # didn't follow the SKILL.md header format but the step is the
            # only one (single-step flow).
            header_files = _parse_summary_files(ssp_text, s["id"])
            change_files = set(re.findall(r"`([^`]+)`", change))
            # The adapter often names the touched files inline in the
            # Change/Cause text without backticks — extract vllm_ascend/
            # and tests/ paths so the Files column isn't "—" and the
            # completeness guard doesn't re-surface them as unattributed.
            text_files = set(re.findall(
                r"(?:[\w./-]+/)?(?:vllm_ascend|tests)/[\w./-]+\.py",
                f"{cause} {change}"))
            mentioned = header_files | change_files | text_files
            if mentioned:
                step_files = [f for f in cumulative_files if f in mentioned]
            else:
                # Fallback: the adapter didn't name files in the summary
                # (no backtick paths, no vllm_ascend/...py mentions).
                # Extract from the step's own patch (EACH_STEP_TARGET_PATCH_FILE,
                # captured via `git diff HEAD` at adapt time) so the Files
                # column isn't "—" when vllm-ascend code was actually modified
                # (PR #14778: step summary said "guarded both methods" without
                # naming the files → Files column was empty).
                step_patch_path = (WORKSPACE_DIR / STEPS_DIR / s["id"]
                                   / EACH_STEP_TARGET_PATCH_FILE)
                if step_patch_path.exists():
                    step_patch_files = _extract_diff_files(
                        step_patch_path.read_text(encoding="utf-8",
                                                  errors="replace"))
                    step_files = [f for f in step_patch_files
                                  if f in cumulative_files]
                else:
                    step_files = []
            seen_files.update(step_files)
            if is_noop and not step_files and not cause and not change:
                # No-op step: no vllm-ascend impact — exclude from the PR
                # description entirely (only real adaptations appear).
                continue
            step_items.append({
                "files": step_files,
                "commit": s["end_commit"][:8],
                "affected_commits": s.get("affected_commits", []),
                "cause": cause,
                "change": change,
                "upstream_links": upstream_links,
            })

        # Files changed in the cumulative patch but not mentioned in any
        # step summary.  These are real adaptations (or sync-commit changes)
        # that the adapter didn't attribute to a step.  Invoke the
        # description-fill agent to analyze each one and produce proper
        # Cause/Change entries, so the PR description has full analysis
        # (not just a catch-all file list).
        unattributed = [f for f in cumulative_files if f not in seen_files]
        unattributed_items: list[dict] = []
        if unattributed:
            ts_print(f"[generate_final_post] {len(unattributed)} file(s) in "
                     "cumulative patch but not mentioned in any step summary — "
                     "invoking description-fill agent to analyze them")
            unattributed_items = self._fill_unattributed_analysis(
                unattributed, cumulative_patch_path)

        # The description must describe what was VERIFIED, not what was
        # attempted: in partial mode the target was never reached (run
        # 33944487577 shipped a PR titled with the target 7797b602 while the
        # gate only verified 9ff7041b).  Date the intro by the last verified
        # commit, falling back to current then target for completed runs
        # (where all three are the same commit).
        reached = (self.state.last_verified_commit
                   or self.state.cur_vllm_commit
                   or self.state.target_commit)
        commit_date = datetime.now()
        if reached:
            r = subprocess.run(
                ["git", "log", "-1", "--format=%ct", reached],
                cwd=self.state.vllm_path, capture_output=True, text=True,
            )
            if r.returncode == 0 and r.stdout.strip():
                commit_date = datetime.fromtimestamp(int(r.stdout.strip()))

        parts = [
            "### What this PR does / why we need it?",
            "",
            f"Adapt vllm-ascend to vLLM main commits up to {commit_date.strftime('%B %d')}.",
            "",
            "### Changes",
            "",
            "| Files | Upstream vLLM change | vllm-ascend adaptation |",
            "|-------|---------------------|------------------------|",
        ]
        # Table rows must never contain empty cells — every row carries
        # all three columns (Files / Upstream vLLM change / vllm-ascend
        # adaptation).  Missing values get a "—" placeholder.
        for item in step_items:
            files_str = "<br>".join(f"`{f}`" for f in item["files"]) or "—"
            # Upstream column: PR/commit links + cause.  With no (in-chunk)
            # citation, prefer the routed ascend-affected commits — a
            # chunk's end_commit is often a trailing no-op/doc commit the
            # adapter never worked on.
            links = item.get("upstream_links") or []
            if not links:
                affected = item.get("affected_commits") or []
                if affected:
                    links = [f"[{sha[:8]}]({commit_url}/{sha})"
                             for sha in affected[:3]]
                else:
                    links = [f"[{item['commit'][:8]}]({commit_url}/{item['commit']})"]
            upstream = " · ".join(links)
            if item.get("cause"):
                upstream = f"{upstream} — {item['cause']}"
            if not item.get("cause"):
                upstream = upstream or "—"
            # Adaptation column: never fall back to cause text — the two
            # columns serve different purposes.  If the adapter didn't write a
            # Change, show the files touched instead.
            adapt = item.get("change") or "—"
            parts.append(f"| {files_str} | {upstream} | {adapt} |")
        # Unattributed rows: each has full Cause/Change from the
        # description-fill agent.  Falls back to a catch-all row only if the
        # agent failed to produce analysis (e.g., opencode unavailable).
        for item in unattributed_items:
            files_str = "<br>".join(f"`{f}`" for f in item["files"]) or "—"
            links = item.get("upstream_links") or []
            if links:
                upstream = " · ".join(links)
                if item.get("cause"):
                    upstream = f"{upstream} — {item['cause']}"
            else:
                upstream = item.get("cause") or "(unattributed)"
            adapt = item.get("change") or "—"
            parts.append(f"| {files_str} | {upstream} | {adapt} |")
        # Completeness guard: EVERY file in the cumulative patch must appear
        # in the description.  Files covered by neither step attribution nor
        # the description-fill agent (e.g. agent partially failed) would
        # otherwise vanish silently — surface them in a catch-all row so
        # reviewers still see the full scope.
        covered: set[str] = set()
        for item in step_items:
            covered.update(item["files"])
        for item in unattributed_items:
            covered.update(item["files"])
        missing = [f for f in cumulative_files if f not in covered]
        if missing:
            files_str = "<br>".join(f"`{f}`" for f in missing) or "—"
            parts.append(
                f"| {files_str} | (unattributed) "
                f"| see cumulative patch — description-fill agent produced no analysis |"
            )
        if not step_items and not cumulative_files:
            # All steps were no-op (upstream range had no vllm-ascend impact)
            # and the cumulative patch has no real files — the table would be
            # header-only, which renders as a broken empty PR description.
            parts.append("| (no vllm-ascend adaptation in this range) | — | — |")
        parts.append("")

        # Gate e2e evidence: one short section for the PR body and the
        # final summary (they share `parts`) — what upstream PR CI would
        # run was executed locally first, with the residual risk stated.
        gate_e2e_line = _gate_e2e_summary()
        if gate_e2e_line:
            parts.extend(["### Gate e2e", "", gate_e2e_line, ""])

        rebase_line = _baseline_rebase_summary(self.state.baseline_rebase)
        if rebase_line:
            parts.extend(["### Baseline rebase", "", rebase_line, ""])

        # Maintainability (mainline-continuity) notes: shape findings that
        # survived the per-step rework round and the gate's shape pass.
        # They never block a functionally correct PR, but a maintainer must
        # not have to discover them in review — PR #20156's rejected shapes
        # shipped silently for exactly that reason.
        if self.state.style_risks:
            seen_risks: set[str] = set()
            risk_lines: list[str] = []
            for risk in self.state.style_risks:
                if risk in seen_risks:
                    continue
                seen_risks.add(risk)
                risk_lines.append(f"- {risk}")
            parts.extend([
                "### Maintainability notes",
                "",
                "The adaptation was reviewed for mainline continuity "
                "(guard-first shapes, no compatibility-only helpers or "
                "probes). These findings survived the automatic rework round "
                "and are recorded here instead of blocking the PR:",
                "",
                *risk_lines,
                "",
            ])

        final_summary_path.write_text("\n".join(parts), encoding="utf-8")

        if self.state.final_status == UpgradeCompleted:
            status = "completed"
        elif self.state.final_status == UpgradePartial:
            # Steps before the failing one passed pre_ci + e2e and are
            # shippable — the workflow treats partial like completed (the
            # PR exists) but the steps numbers tell the real coverage.
            status = "partial"
        else:
            status = "failed"
        status_json = {
            "status": status,
            "steps_completed": self.state.current_step,
            "steps_total": self.state.total_steps,
            "reached_commit": self.state.last_verified_commit or self.state.cur_vllm_commit,
            "old_commit": self.state.base_commit,
            "new_commit": self.state.target_commit or self.state.cur_vllm_commit,
        }
        (WORKSPACE_DIR / FINAL_STATUS_FILE).write_text(
            json.dumps(status_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # Roll back .github/vllm-main-verified.commit to last_verified_commit
        # so the baseline ref (pushed by push_to_github.py) carries the
        # "verified up to here" marker, not the target commit.  Without this,
        # a failed run would leave the baseline pointing at an unverified
        # commit, and the next day's incremental run would skip adapting it.
        ascend_path = Path(self.state.vllm_ascend_path)
        verified_path = ascend_path / ".github" / "vllm-main-verified.commit"
        target = self.state.target_commit or self.state.cur_vllm_commit
        if (self.state.last_verified_commit
                and self.state.last_verified_commit != target
                and verified_path.exists()):
            verified_path.write_text(
                self.state.last_verified_commit + "\n", encoding="utf-8"
            )
            ts_print(f"[generate_final_post] Rolled back verified.commit to "
                     f"last_verified_commit={self.state.last_verified_commit[:8]}")

        # Ensure final_summary.md is non-empty (stub for dry runs)
        final = WORKSPACE_DIR / FINAL_SUMMARY_FILE
        if not final.exists() or final.stat().st_size == 0:
            final.write_text(
                f"main2main completed: {self.state.final_status}\n"
                f"Steps: {self.state.current_step}/{self.state.total_steps}\n",
                encoding="utf-8"
            )

        last_guide_path = step_dir / EACH_STEP_CODE_STRUCTURE_GUIDE_FILE
        if last_guide_path.exists():
            shutil.copy2(last_guide_path, WORKSPACE_DIR / FINAL_CODE_STRUCTURE_GUIDE_FILE)
            ts_print("[generate_final_post] Copied code-structure-guide to workspace.")

        if os.getenv("MAIN2MAIN_KEEP_BRANCH", "false").lower() != "true":
            vllm_path = self.state.vllm_path
            ascend_path = self.state.vllm_ascend_path
            run_git(vllm_path, "checkout", self.state.original_vllm_ref)
            ts_print(f"[generate_final_post] Restored vllm to '{self.state.original_vllm_ref}'.")
            run_git(ascend_path, "checkout", "-f", self.state.original_ascend_ref)
            ts_print(f"[generate_final_post] Restored vllm-ascend to '{self.state.original_ascend_ref}'.")

    def push_to_github(self):
        if os.getenv("PUSH_TO_GITHUB", "false").lower() != "true":
            ts_print("[push] PUSH_TO_GITHUB is not true, skipping.")
            return "SKIP_PUSH"

        github_repo = os.getenv("GITHUB_REPO", "")
        if not github_repo:
            ts_print("[push] GITHUB_REPO is empty, cannot create PR.")
            return "SKIP_PUSH"
        # PR target, overridable separately from GITHUB_REPO (which also
        # drives the manual-review issue and the chained next run).  The
        # PR must target a repo sharing history with the head fork —
        # vllm-project/vllm-ascend in production — while the validation
        # fork points GITHUB_REPO elsewhere.
        github_repo = os.getenv("PR_REPO", "") or github_repo

        head_fork = os.getenv("HEAD_FORK", "")
        draft = os.getenv("PR_DRAFT", "true").lower() == "true"
        labels_str = os.getenv("PR_LABELS", "main2main")
        labels = [lbl.strip() for lbl in labels_str.split(",") if lbl.strip()]
        branch_name = os.getenv("PR_BRANCH_NAME", "")

        return push_and_create_pr(
            ascend_path=Path(self.state.vllm_ascend_path),
            github_repo=github_repo,
            patch_path=WORKSPACE_DIR / FINAL_TARGET_PATCH_FILE,
            summary_path=WORKSPACE_DIR / FINAL_SUMMARY_FILE,
            old_commit=self.state.base_commit,
            # Title the PR by the verified range end, not the target: in
            # partial mode the target was attempted but never verified
            # (run 33944487577).  Same expression as reached_commit in
            # final_status.json.
            new_commit=(self.state.last_verified_commit
                        or self.state.cur_vllm_commit
                        or self.state.target_commit),
            head_fork=head_fork,
            draft=draft,
            labels=labels,
            branch_name=branch_name,
            base_ref=self.state.original_ascend_ref,
        )
