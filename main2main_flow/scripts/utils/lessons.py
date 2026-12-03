#!/usr/bin/env python3
"""Record adaptation lessons to vllm-report and persist them to the remote.

When a step's adaptation needed >=1 E2E fix round (the first attempt
missed a case the E2E test covers), we record the failure as a lesson in
vllm-report's knowledge base — a long-term asset.  Future runs query it
via the MCP ``get_adaptation_lessons`` tool and fix the same failure in
one pass instead of repeating the fix rounds.

Data model (mirrors vllm-report's MCP submit_lesson tool):
  data/vllm-ascend/lessons/<date>.json
  {
    "date": "2026-08-06",
    "lessons": [
      {
        "id": "L20260806-001",
        "title": "...",
        "keywords": [...],
        "symptom": "...",
        "root_cause": "...",
        "fix_guidance": [...],
        "tags": [...],
        "example": "...",
        "created_at": "...",
        "hits": 0
      }
    ]
  }

Only SUCCESSFUL fixes are recorded (E2E passed after >=1 fix round).
The vllm-report clone is re-created every run (flow.initialize does
rmtree + clone), so persist_lessons() must commit + push before the
run ends — otherwise the lessons are lost.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

from main2main_flow.scripts.utils.utils import (
    WORKSPACE_DIR,
    STEPS_DIR,
    ts_print,
)

# Mirrors vllm-report's MCP submit_lesson keyword-extraction heuristic:
# take the first non-empty line of the error (usually
# "AssertionError: Failed to apply..." -> "Failed to apply...").
_KEYWORD_MIN_LEN = 8
_KEYWORD_MAX_LEN = 120


def _collect_failures(tests_dir: Path) -> list[tuple[str, str]]:
    """Collect (test_name, error_text) from the step's e2e rounds.

    The lesson is recorded when the step PASSES after a fix round — but the
    failure details that prompted the fix live in the EARLIER rounds
    (round-0 is the first attempt, which the old code skipped).  Read every
    round and keep the FIRST failure per test: round-0's traceback is the
    original bug, later failed rounds are the adapter's attempts at it.
    """
    failures: list[tuple[str, str]] = []
    seen: set[str] = set()
    if not tests_dir.is_dir():
        return failures
    for rfile in sorted(tests_dir.glob("round-*-result.json")):
        try:
            data = json.loads(rfile.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for test_name, tr in (data.get("suite_results") or {}).items():
            if tr.get("ci_result") in ("passed", "env_flake_pass"):
                continue
            if test_name in seen:
                continue  # keep the earliest round's failure
            seen.add(test_name)
            error_text = ""
            for bug in (tr.get("code_bugs") or []):
                error_text += (bug.get("traceback") or bug.get("error")
                               or "")[:400]
            if not error_text:
                error_text = (tr.get("error") or tr.get("summary")
                              or "")[:400]
            failures.append((test_name, error_text))
    return failures


def _extract_keywords(error_text: str, fallback: str) -> list[str]:
    """Extract search keywords from an error message (first lines)."""
    keywords: list[str] = []
    for ln in error_text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        # "AssertionError: Failed to apply..." -> "Failed to apply..."
        key = ln.split(":", 1)[-1].strip() if ":" in ln else ln
        if _KEYWORD_MIN_LEN <= len(key) <= _KEYWORD_MAX_LEN:
            keywords.append(key)
        if len(keywords) >= 3:
            break
    if not keywords:
        keywords = [fallback[:80]]
    return keywords


def _submit_via_mcp(report_dir: Path, *, title: str, symptom: str,
                    root_cause: str, fix_guidance: list[str], tags: list[str],
                    keywords: list[str] | None = None,
                    example: str | None = None) -> None:
    """Submit a lesson through vllm-report's OWN MCP ``submit_lesson``
    implementation (same function the adapter's MCP call dispatches to).
    ``submit_lesson`` commits + pushes, so the lesson is persisted
    immediately — the clone is re-created every run."""
    import sys as _sys
    import asyncio
    _sys.path.insert(0, str(report_dir))
    try:
        import src.mcp_server_app as mcp_app
        mcp_app.data_dir = str(report_dir / "data")
    except Exception as e:
        ts_print(f"[lesson] cannot import vllm-report MCP module "
                 f"({e}), skipping lesson")
        return
    try:
        result = asyncio.run(mcp_app.tool_submit_lesson(
            title=title,
            symptom=symptom,
            root_cause=root_cause,
            fix_guidance=fix_guidance,
            tags=tags,
            keywords=keywords,
            example=example,
        ))
        ts_print(f"[lesson] submit_lesson → {result}")
    except Exception as e:
        ts_print(f"[lesson] failed to submit lesson: {e}")


def submit_step_lesson(vllm_report_path: str, step_id: str) -> None:
    """Record a lesson when the step needed >=1 E2E fix round.

    Called by flow.process_steps when the step passes E2E after
    retry_count >= 1.  Reads the failed test details from the step's
    tests/ dir, extracts keywords + fixed files, then submits the lesson
    through vllm-report's OWN MCP ``submit_lesson`` implementation (the
    same function the adapter's MCP call dispatches to).  Since
    ``submit_lesson`` now commits + pushes to the remote, the lesson is
    persisted immediately — the clone is re-created every run.
    """
    if not vllm_report_path:
        return
    report_dir = Path(vllm_report_path)
    tests_dir = WORKSPACE_DIR / STEPS_DIR / step_id / "tests"

    failures = _collect_failures(tests_dir)
    if not failures:
        ts_print(f"[lesson] {step_id}: no E2E failure details found, "
                 "skipping lesson")
        return

    error_text = failures[0][1]
    keywords = _extract_keywords(error_text, failures[0][0].split("::")[-1])

    title = f"{step_id}: E2E fix needed {failures[0][0].split('::')[-1][:60]}"
    symptom = (f"E2E failed on {len(failures)} test(s) in {step_id}: "
               f"{', '.join(t.split('::')[-1] for t, _ in failures[:3])}")
    root_cause = ("E2E failure required adapter-fix round(s) — the "
                  "initial adaptation missed a case the E2E test covers. "
                  "See the failed test log for the exact path.")
    fix_guidance = [
        "Read the E2E traceback to identify the exact failing path",
        "Check all code paths reaching the asserted invariant (normal "
        "vs cache, with-data vs no-data) — a fix covering only one "
        "path leaves E2E failing",
        "Verify the fix against the failing test specifically",
    ]
    example = f"Failed tests: {failures[0][0]} — {error_text[:200]}"
    _submit_via_mcp(report_dir, title=title, symptom=symptom,
                    root_cause=root_cause, fix_guidance=fix_guidance,
                    tags=["e2e-fix", "auto-submitted"],
                    keywords=keywords, example=example)


def _read_log_entry(entry: str, limit: int = 200_000) -> str:
    """Resolve one error_logs entry to error text.

    Entries are either inline error text or paths to log files (the gate
    callers pass [str(quality_gate.json)] etc.).  A path string contains no
    "FAILED"/"ERROR" markers and poisons keyword extraction — existing files
    are read (capped) so filters see the real errors.
    """
    p = Path(entry)
    try:
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        pass
    return entry


def _release_lane_hit(checks: list[dict], release_tag: str) -> bool:
    """True when any failing check's evidence is attributed to the release
    lane.  Attribution lives in two shapes: mypy check details name the
    release tree (``release(...)`` in failed_units) while UT violations
    carry the ``[<tag>]`` batch prefix — the violation lines themselves
    carry no tree label.  Used to tell the KB which vllm tree broke so fix
    rounds guard the release branch instead of reverting the main path."""
    if not release_tag:
        return False
    raw = release_tag.lstrip("v")
    prefixes = (f"[{raw}] ", f"[{release_tag}] ")
    for c in checks:
        if c.get("passed"):
            continue
        if "release(" in (c.get("detail") or ""):
            return True
        for v in c.get("violations") or []:
            first = v.splitlines()[0].lstrip() if v else ""
            if first.startswith(prefixes):
                return True
    return False


def submit_gate_lesson(vllm_report_path: str, error_logs: list[str],
                       release_tag: str = "") -> None:
    """Record a lesson when the final quality gate needed a fix round.

    The gate's adapter-fix loop resolves UT/format/mypy failures found only
    at the end of the run (e.g. version-dependent UT failures, test
    isolation issues) — knowledge as valuable as per-step E2E lessons, and
    previously lost.  ``release_tag`` threads the pinned vllm release tag
    through so the guidance names the real branch instead of a stale
    hardcode.  Called by flow._final_quality_gate when a fix round
    succeeded.
    """
    if not vllm_report_path or not error_logs:
        return
    report_dir = Path(vllm_report_path)
    logs = [_read_log_entry(entry) for entry in error_logs]
    failed = [t for t in logs if "FAILED" in t or "ERROR" in t]
    error_text = "\n".join(logs)
    keywords = _extract_keywords(error_text, "final quality gate failure")
    tag = release_tag.lstrip("v") if release_tag else ""
    version_hint = (f"Check if the failing UT needs a vllm_version_is('{tag}') "
                    "branch or a version guard" if tag else
                    "Check if the failing UT needs a vllm_version_is branch "
                    "or a version guard")
    title = (f"final-gate: fix needed "
             f"({len(failed) or len(error_logs)} failure(s))")
    symptom = ("Final quality gate (format+mypy+UT) failed: "
               + "; ".join((failed or error_logs)[:3]))
    root_cause = ("The gate found failures that per-step e2e did not — "
                  "version-dependent UT expectations (vllm_version_is), "
                  "test isolation/mock requirements, or format/mypy issues "
                  "surfacing only on the cumulative state.")
    fix_guidance = [
        version_hint,
        "Check if the failing UT constructs objects requiring ascend config "
        "or NPU env — add a mock/fixture instead of relying on isolation",
        "Verify the fix against the failing test specifically",
    ]
    if tag:
        fix_guidance.append(
            f"If the failure reproduces with VLLM_VERSION={tag} against the "
            "pinned release vllm worktree, it is release-lane-only — guard "
            "it for the release branch, do not revert the main path")
    example = error_text[:200]
    _submit_via_mcp(report_dir, title=title, symptom=symptom,
                    root_cause=root_cause, fix_guidance=fix_guidance,
                    tags=["final-gate", "auto-submitted"],
                    keywords=keywords, example=example)


def submit_pre_ci_lesson(vllm_report_path: str, step_id: str,
                         check_result: dict, release_tag: str = "") -> None:
    """Record a lesson when pre_ci recovered after >=1 failed attempt.

    pre_ci failures (format/mypy/UT) killed run 33944487577 step-7 and
    run 33976675052 step-1 on the SAME upstream-contract family — none of
    that knowledge was recorded because only e2e/gate recoveries had a
    lesson path.  ``release_tag`` marks release-lane-attributed failures
    in the symptom so the KB distinguishes which vllm tree broke.  Called
    by flow._ai_analysis when pre_ci passes on attempt >= 2, with the LAST
    failing check result.
    """
    if not vllm_report_path or not check_result:
        return
    report_dir = Path(vllm_report_path)
    checks = [c for c in check_result.get("checks", []) if not c.get("passed")]
    if not checks:
        return
    failed_names = [c["name"] for c in checks]
    violations: list[str] = []
    for c in checks:
        violations.extend(c.get("violations") or [])
    error_text = "\n".join(violations)[:2000]
    keywords = _extract_keywords(error_text, "pre_ci failure")
    # file:line tokens and mypy error codes are the highest-signal keywords
    # for a pre_ci failure — add them verbatim.
    for v in violations[:10]:
        first = v.splitlines()[0].strip() if v else ""
        if first and first not in keywords:
            keywords.append(first[:120])
        if len(keywords) >= 6:
            break
    title = f"{step_id}: pre_ci fix needed ({', '.join(failed_names)})"
    symptom = (f"pre_ci failed on {', '.join(failed_names)} with "
               f"{len(violations)} violation(s); recovered on a later "
               f"attempt. First violations: "
               + " | ".join(v.splitlines()[0][:120] for v in violations[:3]))
    if _release_lane_hit(checks, release_tag):
        symptom += (f"; release lane affected (vllm@{release_tag}) — fix "
                    "the release branch, do not revert the main path")
    root_cause = (
        "The initial adaptation passed analysis but failed mechanical "
        "checks (format/mypy/UT) — usually an upstream contract drift "
        "whose call sites/tests were not all updated, or a format/mypy "
        "rule violated while editing. See the violation lines.")
    fix_guidance = [
        "Classify first: <=3 violations = fix the exact file:line; a "
        "family (>3 violations in one subsystem) = an upstream contract "
        "change — read reference/upstream-contract-drift.md and fix the "
        "whole family (grep ALL call sites, vllm_ascend AND tests/ut)",
        "Close the loop from evidence: read the FULL tracebacks in the "
        "pre_ci UT log (log_path in pre_ci_check.json) and grep every "
        "old symbol to zero references in vllm_ascend AND tests/ut — "
        "never edit blind",
        "mypy last: contract-aligned code makes most mypy errors vanish "
        "on their own",
    ]
    example = error_text[:400]
    _submit_via_mcp(report_dir, title=title, symptom=symptom,
                    root_cause=root_cause, fix_guidance=fix_guidance,
                    tags=["pre-ci-fix", "auto-submitted"],
                    keywords=keywords, example=example)


def _tree_event_kind(tree_events: list[dict] | None) -> str:
    """Strongest tree anomaly seen across the pre_ci attempts ("" if none).

    ``check-rewrite`` wins over ``regression``: a check rewriting the tree is
    the cause, a regression to an earlier sha is usually its symptom.
    """
    kinds = {ev.get("kind") for ev in (tree_events or []) if ev.get("kind")}
    for kind in ("check-rewrite", "tree-rollback"):
        if kind in kinds:
            return kind
    return ""


def submit_pre_ci_exhausted_lesson(vllm_report_path: str, step_id: str,
                                   check_result: dict | None,
                                   ut_failures_per_attempt: list[int],
                                   release_tag: str = "",
                                   tree_events: list[dict] | None = None) -> None:
    """Record a lesson when the pre_ci budget ran out WITHOUT recovery.

    Every round re-analyzes the same upstream commit from zero, even when
    the previous run was one round from passing (run 34078835752: UT
    failures 34→30→5 in 3 attempts, then revert — the trajectory proves
    the mapping is RIGHT and the remaining failures are the tail of one
    family).  Recording the trajectory + remaining failures lets the next
    run start from that evidence instead of re-deriving it.  Called by
    flow._ai_analysis right before the exhausted-exit revert.

    ``tree_events`` is the per-attempt durability evidence the flow collects
    (``check-rewrite`` when a pre_ci check rewrote the adapter's hunks,
    ``tree-rollback`` when an attempt reproduced an earlier attempt's tree).  It
    decides the title/root cause: a rewrite is NOT "budget exhausted
    mid-convergence" — the fix was correct and got undone, and telling the
    next run to "reuse the shrinking trajectory" sends it down the same dead
    end (run 46925603949 recorded exactly that wrong lesson: ruff B010
    reverted a `setattr`-based mypy fix on all 5 rounds).
    """
    if not vllm_report_path or not check_result:
        return
    report_dir = Path(vllm_report_path)
    checks = [c for c in check_result.get("checks", []) if not c.get("passed")]
    if not checks:
        return
    failed_names = [c["name"] for c in checks]
    violations: list[str] = []
    for c in checks:
        violations.extend(c.get("violations") or [])
    error_text = "\n".join(violations)[:2000]
    keywords = _extract_keywords(error_text, "pre_ci failure")
    for v in violations[:10]:
        first = v.splitlines()[0].strip() if v else ""
        if first and first not in keywords:
            keywords.append(first[:120])
        if len(keywords) >= 6:
            break
    traj = ("→".join(str(n) for n in ut_failures_per_attempt)
            if ut_failures_per_attempt else "n/a")
    # Files still carrying failures are the highest-value reuse pointer.
    remaining_files = sorted({
        v.split(":")[0] for v in violations if v and ":" in v
    })[:5]
    event_kind = _tree_event_kind(tree_events)
    symptom = (f"pre_ci never passed ({', '.join(failed_names)}); "
               f"UT failures per attempt: {traj}; "
               f"remaining: {len(violations)} violation(s)"
               + (f" in {', '.join(remaining_files)}" if remaining_files
                  else "")
               + (f"; tree events: {event_kind} — the adapter's tree did not "
                  f"survive the checks (see tree-events.md)" if event_kind
                  else ""))
    if _release_lane_hit(checks, release_tag):
        symptom += (f"; release lane affected (vllm@{release_tag}) — fix "
                    "the release branch, do not revert the main path")
    # Did the failing set actually shrink, or was it flat/oscillating?  The
    # "reuse the shrinking trajectory" advice is only true when it did shrink.
    monotone = (len(ut_failures_per_attempt) >= 2
                and all(b <= a for a, b in zip(ut_failures_per_attempt,
                                               ut_failures_per_attempt[1:])))
    if event_kind == "check-rewrite":
        title = (f"{step_id}: pre_ci exhausted — a check rewrote the fix "
                 f"(not a contract gap)")
        root_cause = (
            "The fix was not wrong, it was not DURABLE: a pre_ci check "
            "rewrote the working tree between the adapter's return and the "
            "statics that follow. format.sh runs pre-commit with --fix hooks, "
            "and ruff B010 rewrites `setattr(obj, \"CONST\", value)` back into "
            "`obj.CONST = value` — re-introducing the mypy [attr-defined] the "
            "adapter had just silenced. mypy/UT then verify the rewritten "
            "tree, so every round reports the same errors until the budget "
            "runs out.")
        fix_guidance = [
            "Choose a shape BOTH checks accept: `obj.__dict__[\"CONST\"] = "
            "value`, `ModuleType(...)` with `__dict__.update({\"CONST\": "
            "value})`, or a `vllm_version_is` guarded branch at the call "
            "site — never `setattr(obj, \"CONST\", value)` to dodge mypy",
            "Read tree-events.md + format-autofix.md in the step dir: they "
            "hold the before/after hunks the fix hooks rewrote and name the "
            "hook. Do NOT re-analyze the upstream commit — the mapping was "
            "already right",
            "A green `format` check does NOT mean the tree is unchanged: "
            "\"auto-fixed on first run\" means a hook rewrote it",
        ]
    elif event_kind == "tree-rollback":
        title = (f"{step_id}: pre_ci exhausted — the tree regressed to an "
                 f"earlier round's diff")
        root_cause = (
            "An attempt reproduced an EARLIER attempt's tree byte-for-byte "
            "(tree-events.md): an intervening round's edits were undone before "
            "the next attempt ran. That is a working-tree rewrite/rollback, "
            "not an adapter that stopped converging.")
        fix_guidance = [
            "Read tree-events.md: it names the attempts that produced "
            "identical trees, and format-autofix.md names the hook that "
            "rewrote the adapter's hunks",
            "Do not re-emit the same shape: use the durable form "
            "(`obj.__dict__[...]`, `__dict__.update(...)`, or a "
            "version-guarded branch) and confirm with `git diff` that it "
            "survived `format.sh`",
        ]
    elif not ut_failures_per_attempt and not event_kind:
        # Since the statics moved to the gate (MAIN2MAIN_PRE_CI_STATICS=0)
        # an empty trajectory is the NORMAL case: per-step pre_ci only runs
        # the cheap local checks, so the exhaustion lesson must not claim a
        # convergence story it has no evidence for.
        title = (f"{step_id}: pre_ci exhausted — local checks only "
                 f"(mypy/CPU-UT deferred to the gate)")
        root_cause = (
            "Only the cheap per-step checks ran (version strings, temp files, "
            "broken imports, format). mypy and CPU-UT are deferred to the "
            "final quality gate, so there is no UT trajectory to converge on "
            "and no type/test contract was verified at this step — the "
            "budget went to a LOCAL contract (an import path/symbol, a "
            "vllm_version_is tag, a temp file, or format).")
        fix_guidance = [
            "Re-read the failing check detail in pre_ci_check.json: it names "
            "a local contract — fix exactly that, do not type-guess",
            "Do NOT add mypy/UT-driven edits at this stage: statics run once "
            "at the gate (with reduced re-runs), and their verdicts only "
            "exist there",
        ]
    elif ut_failures_per_attempt and not monotone:
        title = f"{step_id}: pre_ci exhausted — the failing set never shrank"
        root_cause = (
            "Budget exhausted WITHOUT convergence: the per-attempt failure "
            "counts (" + traj + ") did not shrink, so this is not \"the tail "
            "of one family\" — the same shapes kept failing, or a check "
            "rewrote the fix between rounds.")
        fix_guidance = [
            "Do not resume from the previous diff as if it were converging: "
            "re-read the failing check output and change the SHAPE, not the "
            "details",
            "Check lint durability before re-writing: `setattr(obj, "
            "\"CONST\", value)` is rewritten back by ruff B010, and a "
            "`# type: ignore` only hides the real [attr-defined] contract gap",
        ]
    else:
        title = f"{step_id}: pre_ci exhausted — converging, reuse prior progress"
        root_cause = (
            "Budget exhausted mid-convergence: the shrinking failure "
            "trajectory means the contract mapping is correct and only the "
            "tail of one family is left — usually test-side constructions "
            "still using the old signature.")
        fix_guidance = [
            "This family was CLOSE — the trajectory shrank every attempt. "
            "Start from the remaining failure list, do NOT re-analyze the "
            "upstream commit from scratch",
            "Read the FULL tracebacks in the pre_ci UT log (log_path in "
            "pre_ci_check.json) and grep the OLD symbol to zero references "
            "in vllm_ascend AND tests/ut — leftover test-side constructions "
            "are the usual last failures",
            "Keep every edited line <=120 chars and mypy-clean WHILE fixing "
            "UT: a format/mypy regression burns a whole attempt (run "
            "34078835752 attempt-2: 24 format lines + 4 mypy issues after a "
            "clean attempt-1)",
        ]
    example = error_text[:400]
    _submit_via_mcp(report_dir, title=title, symptom=symptom,
                    root_cause=root_cause, fix_guidance=fix_guidance,
                    tags=["pre-ci-exhausted", "auto-submitted"],
                    keywords=keywords, example=example)


def _resolve_push_targets(report_dir: Path) -> list[str]:
    """Push targets for the vllm-report clone, honoring the runner's own
    github rewrite (``url.*.insteadOf``): embed the token in the REWRITTEN
    base so the push goes through the same proxy the runner uses for fetch
    (git-cdn in CI, none locally) — the pattern that made
    ``_push_via_proxy`` (push_to_github.py) work.  Falls back to the CI
    push proxy and direct github.com (local runs / credential helper).
    """
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    repo_url = "https://github.com/vllm-ascend/vllm-report.git"
    targets: list[str] = []
    if token:
        # 1. The runner's own github proxy (git config url.*.insteadOf),
        #    e.g. http://git-cdn-service...:8000 — reachable wherever the
        #    clone's fetch worked, and the only proxy that survives on
        #    runners without gh-proxy access.  Without this the push fell
        #    through to `origin`, got rewritten to the proxy, and failed
        #    with "could not read Username" (run 31563761175).
        r = subprocess.run(
            ["git", "config", "--get-regexp", r"^url\..*\.insteadof$"],
            cwd=str(report_dir), capture_output=True, text=True)
        for line in r.stdout.splitlines():
            key, _, value = line.partition(" ")
            # Build the push URL exactly as git would rewrite it (base +
            # original minus the matched prefix), then embed the token after
            # the scheme.  Splicing base and repo_url together
            # double-prefixes when the rewrite base itself ends with the
            # value (a3-16 git-cdn: ".../https://github.com/").
            if not value or not repo_url.startswith(value):
                continue
            base = key[len("url."):-len(".insteadof")]
            rewritten = base + repo_url[len(value):]
            scheme, _, remainder = rewritten.partition("://")
            if scheme and remainder:
                targets.append(
                    f"{scheme}://x-access-token:{token}@{remainder}")
                break
        # 2. The CI push proxy used by push_to_github._push_via_proxy.
        targets.append(
            f"https://x-access-token:{token}@gh-proxy.test.osinfra.cn/"
            f"{repo_url}")
        # 3. Direct github.com (local runs, non-proxy runners).
        targets.append(f"https://x-access-token:{token}@{repo_url[8:]}")
    targets.append("origin")
    return targets


def persist_lessons(vllm_report_path: str) -> None:
    """Commit + push vllm-report lessons back to the remote (best-effort).

    Safety net for any data written to the clone this run (lessons already
    push via submit_lesson; this also covers e.g. adaptation-status writes
    and anything that failed to push at submit time).  The clone is
    re-created every run, so un-pushed changes are lost.
    """
    if not vllm_report_path:
        return
    report_dir = Path(vllm_report_path)
    lessons_dir = report_dir / "data" / "vllm-ascend" / "lessons"
    if not lessons_dir.is_dir():
        return

    r = subprocess.run(
        ["git", "status", "--short"], cwd=str(report_dir),
        capture_output=True, text=True)
    # Also count unpushed commits: vllm-report's tool_submit_lesson commits
    # locally BEFORE pushing, so a failed submit push leaves a clean working
    # tree with an unpushed commit that `git status` cannot see (run
    # 31563761175: "no vllm-report changes to persist" while the lesson
    # commit was stranded).
    ahead = subprocess.run(
        ["git", "rev-list", "--count", "origin/main..HEAD"],
        cwd=str(report_dir), capture_output=True, text=True)
    ahead_count = int(ahead.stdout.strip()) if ahead.stdout.strip().isdigit() else 0
    if r.returncode != 0 or (not r.stdout.strip() and ahead_count == 0):
        ts_print("[lesson] no vllm-report changes to persist")
        return
    # The fresh clone has no git identity — a bare `git commit` fails with
    # "Author identity unknown" (exit 128).  Set it per-command.
    identity = ["-c", "user.name=main2main-bot",
                "-c", "user.email=main2main-bot@users.noreply.github.com"]
    try:
        if r.stdout.strip():
            subprocess.run(["git", *identity, "add", "-A"],
                           cwd=str(report_dir), check=True, capture_output=True,
                           text=True)
            commit_msg = (f"lessons: {datetime.now().strftime('%Y-%m-%d %H:%M')} "
                          "auto-recorded from main2main E2E fixes")
            subprocess.run(["git", *identity, "commit", "-m", commit_msg],
                           cwd=str(report_dir), check=True, capture_output=True,
                           text=True)
        # Fetch + rebase before push: the daily data-update bot commits to
        # main between our clone and this push, so a bare push would be
        # rejected as non-fast-forward (mirrors vllm-report's
        # _persist_lesson_to_remote).  Fetch through the first target so it
        # goes through the runner's own proxy.
        targets = _resolve_push_targets(report_dir)
        fr = subprocess.run(["git", "fetch", targets[0], "main"],
                            cwd=str(report_dir), capture_output=True,
                            text=True)
        if fr.returncode == 0:
            # Identity must cover the rebase too, not just the commit: once
            # a push fails, the stranded commits make the next submit's
            # rebase fail with "Committer identity unknown" (runs
            # 34500061924/34706495765), poisoning every later submit.
            rb = subprocess.run(
                ["git", "rebase", "FETCH_HEAD"], cwd=str(report_dir),
                capture_output=True, text=True,
                env=dict(os.environ,
                         GIT_AUTHOR_NAME="main2main-bot",
                         GIT_AUTHOR_EMAIL="main2main-bot@users.noreply.github.com",
                         GIT_COMMITTER_NAME="main2main-bot",
                         GIT_COMMITTER_EMAIL="main2main-bot@users.noreply.github.com"))
            if rb.returncode != 0:
                subprocess.run(["git", "rebase", "--abort"],
                               cwd=str(report_dir), capture_output=True,
                               text=True)
        # Log EVERY route's error, not just the last one: the routes fail
        # for different reasons (WAF rejection, firewall, anonymous-rewrite
        # auth) and the last one alone misdirected the 09-12~09-15 diagnosis.
        errors = []
        for target in targets:
            pr = subprocess.run(["git", "push", target, "main"],
                                cwd=str(report_dir), capture_output=True,
                                text=True)
            if pr.returncode == 0:
                ts_print("[lesson] pushed vllm-report lessons to remote")
                return
            label = "origin" if target == "origin" else target.split("@")[-1]
            errors.append(f"{label}: {pr.stderr.strip()[:200]}")
        ts_print(f"[lesson] WARNING failed to push vllm-report lessons "
                 f"(all routes) — {' | '.join(errors)}")
    except subprocess.CalledProcessError as e:
        ts_print(f"[lesson] WARNING failed to persist lessons: {e}")
