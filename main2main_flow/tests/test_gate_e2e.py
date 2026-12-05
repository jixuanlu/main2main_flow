"""Regression pins for the gate's main e2e (_run_gate_e2e):

the former post-gate "extended e2e" phase IS the gate's regression e2e
now (2026-09-15 merge) — the wide coverage set with gate semantics:

- guards self-skip without touching run_tests; an empty resolved set is
  non-blocking ("empty")
- the first round runs the resolved (ordered) set; every later round
  re-runs ONLY the pending suites (delta)
- a first failure re-runs the failed suites once on the same tree (flake
  absorption) BEFORE triage or any adapter round
- triage (release-smoke philosophy): traceback files entirely outside the
  cumulative adaptation diff are upstream-inherited — recorded in
  gate_e2e_inherited.json; own-diff failures enter
  adapter-fix rounds (MAIN2MAIN_EXTENDED_FIX_ROUNDS, default 3).  Since
  the 2026-10-15 ruling EVERY red verdict blocks the gate (inherited,
  exhausted, stop-loss, time budget, collection_error_own, static_failed,
  error) — the evidence is recorded, the PR is not created.  This
  reverses the 2026-09-20 record-and-push tolerance.  The one opt-in
  exception is MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES=N (default 0 = the
  strict rule): up to N still-red suites turn the verdict into
  "tolerated" (recorded, non-blocking); statics failures, own-diff
  collection errors and flow crashes are never tolerated
- each round is bracketed by an untracked-file snapshot: anything the
  test run itself drops (engine crash dumps, compile output) is
  quarantined into .git/info/exclude so it can never enter the diff the
  gate verifies (run 47524837508 lost 4/4 adapted steps this way)
- pytest exit 4 (collection error) suites are excluded from fix rounds
  permanently; when only they remain, the triage verdict decides blocking
- budgets: fix rounds, wall-clock backstop (MAIN2MAIN_EXTENDED_MAX_MIN),
  and a stop-loss on an identical failing set
- statics re-run after a fix round edits the tree (sha change), with one
  adapter retry; a final static failure blocks but KEEPS the fixes
- fixes stay UNCOMMITTED (uniform with every other gate fix); the gate's
  success path regenerates gate_final_patch from the working tree
"""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from main2main_flow import flow as flow_mod
from main2main_flow.scripts.utils.utils import (
    GATE_E2E_INHERITED_FILE, GATE_E2E_RESULT_FILE,
    TEST_ARTIFACT_QUARANTINE_FILE, untracked_paths)

CASE_A = "tests/e2e/pull_request/one_card/test_a.py"
CASE_B = "tests/e2e/pull_request/one_card/test_b.py"
CASE_C = "tests/e2e/pull_request/two_card/test_c.py"
OWN_FILE = "vllm_ascend/worker/x.py"


def _gate_e2e_flow(monkeypatch, tmp_path, cases=(CASE_A, CASE_B, CASE_C),
                   diff_files: str = ""):
    """Flow with the case resolution and heavy collaborators scripted.

    Both sources resolve to the same trio: the fixed policy key (default
    mode) via _resolve_gate_e2e_policy_cases + prune_fixed_set, and the
    whole-label resolver (MODE=full) via resolve_extended_cases.
    *diff_files* is what `git diff --name-only <baseline>` returns — the
    triage's cumulative adaptation diff (empty -> every failure file is
    inherited).
    """
    monkeypatch.setattr(flow_mod, "WORKSPACE_DIR", tmp_path)
    f = flow_mod.Main2MainFlow()
    f.state.steps = [{"id": "step-1", "start_commit": "aaa",
                      "end_commit": "bbb"}]
    f.state.total_steps = 1
    f.state.current_step = 1
    f.state.vllm_ascend_path = str(tmp_path)
    f.state.vllm_path = str(tmp_path)
    f.state.release_tag = ""
    f.state.session_id = None
    f.state.cur_vllm_commit = "bbb"
    f.state.cur_ascend_commit = "ccc"
    f.state.last_verified_commit = "bbb"
    f.state.original_ascend_ref = "base"

    monkeypatch.setattr(flow_mod, "_resolve_gate_e2e_policy_cases",
                        lambda: list(cases))
    monkeypatch.setattr(flow_mod, "prune_fixed_set",
                        lambda ascend, cs, fixed: {
                            "cases": list(cs), "dropped_fixed": [],
                            "dropped_skip": [], "dropped_310p": [],
                            "dropped_missing": []})
    monkeypatch.setattr(flow_mod, "resolve_extended_cases", lambda *a, **k: {
        "cases": list(cases), "tier1": [],
        "dropped_missing": [], "dropped_skip": [], "dropped_310p": [],
        "source": "override"})
    monkeypatch.setattr(flow_mod, "partition_by_import_closure",
                        lambda cases, mods, path: ([], list(cases)))
    monkeypatch.setattr(flow_mod, "order_cases",
                        lambda cases, tier1, times: list(cases))
    monkeypatch.setattr(flow_mod, "_load_estimated_times", lambda p: {})

    def fake_git(*args, **kw):
        return diff_files

    monkeypatch.setattr(flow_mod, "run_git", fake_git)
    monkeypatch.setattr(flow_mod, "run_git_bytes",
                        lambda *a, **kw: diff_files.encode("utf-8"))
    monkeypatch.setattr(f, "_release_gate_path", lambda: "")
    # Not a git repo -> the real implementation returns ""; give a stable
    # sentinel so memoization comparisons are deterministic.
    monkeypatch.setattr(f, "_working_tree_diff_sha",
                        lambda path="": "sha-stable")
    return f


def _suite(test, result="failed", exit_code=1):
    return (test, {"ci_result": result, "run_suite_exit_code": exit_code,
                   "log_path": "", "summary_path": ""})


def _rt_result(suites, elapsed=1.0):
    return {"ci_result": ("passed" if all(
        s["ci_result"] in flow_mod.PASS_RESULTS for s in suites.values())
        else "failed"),
        "can_commit": False, "suite_results": suites, "elapsed_s": elapsed}


def _script_run_tests(monkeypatch, f, outcomes):
    """run_tests returns outcomes[i] on the i-th call; records case lists."""
    calls: list[dict] = []

    def fake(**kw):
        calls.append({"test_cases": list(kw.get("test_cases") or []),
                      "log_dir": kw.get("log_dir"),
                      "round_number": kw.get("round_number"),
                      "preserve_order": kw.get("preserve_order")})
        return outcomes[min(len(outcomes) - 1, len(calls) - 1)]

    monkeypatch.setattr(flow_mod, "run_tests", fake)
    return calls


def _capture_adapter(monkeypatch, f):
    payloads: list[dict] = []

    def fake(role, error_logs, gate_dir):
        payloads.append({"role": role, "error_logs": list(error_logs)})
        return SimpleNamespace(session_id=None)

    monkeypatch.setattr(f, "_gate_adapter_fix", fake)
    return payloads


def _triage(monkeypatch, f, files):
    """Script the traceback-file extraction the triage consumes."""
    monkeypatch.setattr(f, "_smoke_failure_files",
                        lambda smoke: list(files))


def _read_result(tmp_path) -> dict:
    return json.loads(
        (tmp_path / "quality_gate" / GATE_E2E_RESULT_FILE)
        .read_text(encoding="utf-8"))


def test_no_steps_skips(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    f.state.steps = []
    calls = _script_run_tests(monkeypatch, f, [])
    assert f._run_gate_e2e(tmp_path / "quality_gate")["status"] == "skipped"
    assert calls == []


def test_skip_e2e_test_env_skips(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    monkeypatch.setenv("SKIP_E2E_TEST", "true")
    calls = _script_run_tests(monkeypatch, f, [])
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "skipped"
    assert calls == []


def test_empty_case_set(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path, cases=[])
    calls = _script_run_tests(monkeypatch, f, [])
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "empty"
    assert calls == []
    assert _read_result(tmp_path)["status"] == "empty"


def test_fixed_mode_reads_policy_key(monkeypatch, tmp_path):
    # Default mode: the curated fixed set from test_policy.json, with the
    # allowlist-drift/skip/missing guards applied (prune_fixed_set).
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed"), _suite(CASE_B, "passed"),
                         _suite(CASE_C, "passed")]))])
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert out["mode"] == "fixed"
    assert out["source"] == "test_policy.json extended_e2e"
    assert calls[0]["test_cases"] == [CASE_A, CASE_B, CASE_C]
    # No preserve_order (2026-09-16): the rolling scheduler dispatches LPT —
    # the tier ordering would queue the four-card giants behind every
    # one-card suite and stretch the makespan.
    assert calls[0]["preserve_order"] is None


def test_full_mode_uses_resolver(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed")]))])
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_MODE", "full")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert out["mode"] == "full"
    assert out["source"] == "override"  # scripted resolver's source


def test_override_env_skips_policy_and_resolver(monkeypatch, tmp_path):
    # MAIN2MAIN_EXTENDED_TEST_CASES replaces both sources entirely; the
    # drift guards still apply to it (stale overrides must not waste NPU).
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed")]))])
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_TEST_CASES", f"{CASE_B} {CASE_C}")
    seen: dict = {}

    def fake_prune(ascend, cs, fixed):
        seen["cases"] = list(cs)
        return {"cases": list(cs), "dropped_fixed": [],
                "dropped_skip": [], "dropped_310p": [],
                "dropped_missing": []}

    monkeypatch.setattr(flow_mod, "prune_fixed_set", fake_prune)
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert seen["cases"] == [CASE_B, CASE_C]
    assert out["mode"] == "override"


def test_drift_guard_drops_allowlist_covered(monkeypatch, tmp_path):
    # A policy entry the per-step allowlist already covers is dropped at
    # runtime (curation is offline; the two lists drift over time).
    f = _gate_e2e_flow(monkeypatch, tmp_path,
                       cases=[CASE_A, CASE_B, CASE_C])
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed")]))])
    monkeypatch.setattr(flow_mod, "prune_fixed_set",
                        lambda ascend, cs, fixed: {
                            "cases": [CASE_A], "dropped_fixed": [CASE_B],
                            "dropped_skip": [CASE_C], "dropped_310p": [],
                            "dropped_missing": []})
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert calls[0]["test_cases"] == [CASE_A]
    assert out["dropped_fixed"] == [CASE_B]
    assert out["dropped_skip"] == [CASE_C]


def test_first_pass_green_no_adapter(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed"), _suite(CASE_B, "passed"),
                         _suite(CASE_C, "passed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert len(calls) == 1
    assert calls[0]["test_cases"] == [CASE_A, CASE_B, CASE_C]
    assert payloads == []
    data = _read_result(tmp_path)
    assert data["status"] == "passed"
    assert data["cases_total"] == 3
    assert data["fixes_applied"] is False


def test_flake_absorbed_by_delta_rerun(monkeypatch, tmp_path):
    # First failure -> delta re-run of just the failed suites on the same
    # tree passes: flake absorbed, no triage, no adapter round.
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed"), _suite(CASE_B, "failed"),
                         _suite(CASE_C, "failed")])),
        _rt_result(dict([_suite(CASE_B, "passed"),
                         _suite(CASE_C, "passed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])  # must never be reached
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert len(calls) == 2
    assert calls[1]["test_cases"] == [CASE_B, CASE_C]
    assert payloads == []


def test_own_diff_failure_fixes_then_converges(monkeypatch, tmp_path):
    # Flake re-run still fails, the traceback files intersect the
    # adaptation diff -> OWN -> adapter-fix round -> delta re-run passes.
    # Fixes stay UNCOMMITTED (uniform with every other gate fix).
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed"), _suite(CASE_B, "failed"),
                         _suite(CASE_C, "failed")])),
        _rt_result(dict([_suite(CASE_B, "failed"),
                         _suite(CASE_C, "failed")])),
        _rt_result(dict([_suite(CASE_B, "passed"),
                         _suite(CASE_C, "passed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    monkeypatch.setattr(flow_mod, "build_test_errors_detail",
                        lambda *a, **k: None)
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "2")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert len(calls) == 3
    assert calls[1]["test_cases"] == [CASE_B, CASE_C]  # delta flake re-run
    assert calls[2]["test_cases"] == [CASE_B, CASE_C]  # delta post-fix re-run
    assert len(payloads) == 1
    assert payloads[0]["role"] == "adapter-fix"
    data = _read_result(tmp_path)
    assert data["fixes_applied"] is True
    assert data["final"]["fixes_applied"] is True
    assert data["final"]["failing"] == []


def test_inherited_failure_records_and_does_not_block(monkeypatch, tmp_path):
    # Both rounds fail but every traceback file sits OUTSIDE the
    # adaptation diff (empty diff) -> upstream-inherited: recorded as
    # evidence, no adapter round, non-blocking verdict.
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_B, "failed")])),
        _rt_result(dict([_suite(CASE_B, "failed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, ["vllm_ascend/worker/block_table.py"])
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "inherited"
    assert out["inherited_files"] == ["vllm_ascend/worker/block_table.py"]
    assert len(calls) == 2
    assert payloads == []
    evidence = json.loads(
        (tmp_path / "quality_gate" / GATE_E2E_INHERITED_FILE)
        .read_text(encoding="utf-8"))
    assert evidence["root_cause_files"] == [
        "vllm_ascend/worker/block_table.py"]


def test_own_diff_exhausted_blocks(monkeypatch, tmp_path):
    # Zero fix budget: flake re-run still failing, own diff -> exhausted
    # (the status itself; the gate loop tolerates it since 2026-09-20).
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "0")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "exhausted"
    assert len(calls) == 2  # initial round + delta flake re-run
    assert payloads == []  # zero budget -> no adapter round at all
    assert _read_result(tmp_path)["final"]["failing"] == [CASE_A]


def test_tolerance_accepts_single_red_suite(monkeypatch, tmp_path):
    # MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES=N lets up to N own-diff suites
    # stay red: the verdict becomes the non-blocking "tolerated" and the PR
    # ships with the failure recorded (run 47524837508 lost 4/4 adapted
    # steps to one red suite plus a harness crash).  Default 0 keeps the
    # 2026-10-15 "red e2e does not ship" rule.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "0")
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "1")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "tolerated"
    assert out["tolerated"] is True
    assert out["tolerance"] == 1
    assert out["tolerated_failing"] == [CASE_A]
    assert payloads == []
    assert len(calls) == 2  # initial round + delta flake re-run
    assert _read_result(tmp_path)["status"] == "tolerated"


def test_tolerance_limit_counts_suites(monkeypatch, tmp_path):
    # The limit is a COUNT, and it counts suites: two red suites need N>=2.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed"),
                         _suite(CASE_B, "failed")]))])
    _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "0")
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "1")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "exhausted"  # 2 red > 1 tolerated
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "2")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "tolerated"
    assert sorted(out["tolerated_failing"]) == [CASE_A, CASE_B]


def test_tolerance_never_accepts_collection_error(monkeypatch, tmp_path):
    # A suite that cannot even import is a broken adaptation, not a known
    # red: no tolerance setting may ship it.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed", exit_code=4),
                         _suite(CASE_B, "passed")]))])
    _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "5")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "collection_error_own"
    assert "tolerated" not in out


def test_tolerance_flag_parsing(monkeypatch):
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "abc")
    assert flow_mod._gate_e2e_tolerance_limit() == 0
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "-3")
    assert flow_mod._gate_e2e_tolerance_limit() == 0
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "2")
    assert flow_mod._gate_e2e_tolerance_limit() == 2


def test_round_quarantines_artifact_created_during_the_run(monkeypatch,
                                                           tmp_path):
    """A file the test run drops must not enter the diff it is checked with.

    Run 47524837508: while gate-e2e round 2 ran, the engine dumped a ~1.9 MB
    non-UTF-8 file into the repo root; ``git add -N .`` pulled it into
    ``git diff HEAD``, the strict UTF-8 decode raised, and 4/4 adapted steps
    were thrown away one second after the adapter's fix landed.  Bracketing
    each round quarantines such a file without naming it beforehand.
    """
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    # The adapter's new source file predates the run -> never quarantined.
    (tmp_path / "adapter_new.py").write_text("y = 2\n", encoding="utf-8")

    f = _gate_e2e_flow(monkeypatch, tmp_path)

    def fake_run_tests(**kw):
        (tmp_path / "crash-dump.bin").write_bytes(b"\x8b\x8b" * 1000)
        return _rt_result(dict([_suite(CASE_A, "passed"),
                               _suite(CASE_B, "passed"),
                               _suite(CASE_C, "passed")]))

    monkeypatch.setattr(flow_mod, "run_tests", fake_run_tests)
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    # The artifact is gone from the tree's untracked set and the adaptation
    # diff; the adapter's own new file stays in the diff (intent-to-add).
    assert "crash-dump.bin" not in untracked_paths(tmp_path)
    exclude = (tmp_path / ".git" / "info" / "exclude").read_text(
        encoding="utf-8")
    assert "/crash-dump.bin" in exclude
    assert "/adapter_new.py" not in exclude
    diffed = subprocess.run(["git", "diff", "--name-only", "HEAD"],
                            cwd=tmp_path, capture_output=True, check=True,
                            text=True).stdout.split()
    assert "adapter_new.py" in diffed
    assert "crash-dump.bin" not in diffed
    evidence = (tmp_path / "quality_gate" / TEST_ARTIFACT_QUARANTINE_FILE)
    assert "crash-dump.bin" in evidence.read_text(encoding="utf-8")


def test_identical_failing_set_stop_loss(monkeypatch, tmp_path):
    # Own-diff failure that survives a fix round unchanged: one adapter
    # round is spent, then the stop-loss fires before a second.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    failing = dict([_suite(CASE_A, "failed"), _suite(CASE_B, "passed")])
    calls = _script_run_tests(monkeypatch, f, [_rt_result(failing)])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setattr(flow_mod, "build_test_errors_detail",
                        lambda *a, **k: None)
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "2")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "stop_loss_no_progress"
    assert len(calls) == 3  # initial + flake re-run + one fix round
    assert len(payloads) == 1


def test_collection_error_only_own_blocks(monkeypatch, tmp_path):
    # The ONLY failure is a collection error (pytest exit 4) and its
    # traceback touches the diff — the adapter cannot fix imports, so no
    # fix round exists: the collection_error_own status (tolerated by the
    # gate loop since 2026-09-20).
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed", exit_code=4),
                         _suite(CASE_B, "passed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "collection_error_own"
    assert len(calls) == 1
    assert payloads == []
    assert _read_result(tmp_path)["collection_errors"] == [CASE_A]


def test_collection_error_only_inherited_records(monkeypatch, tmp_path):
    # Same shape, but the collection error is upstream-inherited:
    # recorded, non-blocking.
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed", exit_code=4),
                         _suite(CASE_B, "passed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, ["tests/e2e/upstream_broken.py"])
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "inherited"
    assert payloads == []
    assert (tmp_path / "quality_gate" / GATE_E2E_INHERITED_FILE).exists()


def test_collection_error_plus_real_failure_fixes_real_only(
        monkeypatch, tmp_path):
    # Exit-4 suite is never re-run; the flake re-run covers the real
    # failure only.  The exit-4 suite still participates in triage.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed", exit_code=4),
                         _suite(CASE_B, "failed"),
                         _suite(CASE_C, "passed")])),
        _rt_result(dict([_suite(CASE_B, "passed")]))])
    payloads = _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setattr(flow_mod, "build_test_errors_detail",
                        lambda *a, **k: Path("/tmp/detail.txt"))
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "2")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    # The real failure passed its delta re-run, but the exit-4 suite on
    # the own diff remains -> collection_error_own with no fix round
    # spent on it.
    assert out["status"] == "collection_error_own"
    assert calls[1]["test_cases"] == [CASE_B]  # exit-4 suite NOT re-run
    assert payloads == []
    data = _read_result(tmp_path)
    assert data["collection_errors"] == [CASE_A]


def test_static_failure_after_fix_blocks_but_keeps_fixes(
        monkeypatch, tmp_path):
    # The tree sha changes after the adapter fix -> statics re-run and
    # stay failing -> one static adapter round -> verification still
    # failing -> static_failed (blocking) with fixes kept, never reverted.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    sha = {"v": "sha-0"}
    monkeypatch.setattr(f, "_working_tree_diff_sha",
                        lambda path="": sha["v"])

    def fix_and_edit(role, error_logs, gate_dir):
        fix_and_edit.calls.append(role)
        sha["v"] = f"sha-{len(fix_and_edit.calls)}"

    fix_and_edit.calls = []
    monkeypatch.setattr(f, "_gate_adapter_fix", fix_and_edit)
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed")]))])
    _triage(monkeypatch, f, [OWN_FILE])
    static_calls: list[bool] = []

    def fake_static(**kw):
        static_calls.append(False)
        return (False, ["static-error.log"])

    monkeypatch.setattr(flow_mod, "run_final_quality_gate", fake_static)
    monkeypatch.setattr(flow_mod, "build_test_errors_detail",
                        lambda *a, **k: None)
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "2")
    # Even a generous tolerance must not ship broken statics.
    monkeypatch.setenv("MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES", "5")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "static_failed"
    assert len(static_calls) == 2  # initial static check + verification
    assert len(fix_and_edit.calls) == 2  # e2e fix round + static fix round
    data = _read_result(tmp_path)
    assert data["fixes_applied"] is True  # fixes kept, never reverted
    assert data["statics_verified_sha"] is None


def test_static_recheck_green_continues(monkeypatch, tmp_path):
    # Fix edits the tree, statics re-run GREEN, and the rounds continue
    # to a passing delta re-run; the verified sha is reported so the gate
    # loop's statics memo can skip a redundant re-run.
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    sha = {"v": "sha-0"}
    monkeypatch.setattr(f, "_working_tree_diff_sha", lambda path="": sha["v"])

    def fix_then_edit(role, error_logs, gate_dir):
        sha["v"] = "sha-1"

    monkeypatch.setattr(f, "_gate_adapter_fix", fix_then_edit)
    calls = _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed")])),
        _rt_result(dict([_suite(CASE_A, "failed")])),
        _rt_result(dict([_suite(CASE_A, "passed")]))])
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setattr(flow_mod, "run_final_quality_gate",
                        lambda **kw: (True, []))
    monkeypatch.setattr(flow_mod, "build_test_errors_detail",
                        lambda *a, **k: None)
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_FIX_ROUNDS", "2")
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "passed"
    assert len(calls) == 3  # initial + flake re-run + post-fix delta
    data = _read_result(tmp_path)
    assert [s["passed"] for s in data["statics"]] == [True]
    assert data["statics_verified_sha"] == "sha-1"


def test_env_restored_after_run(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path)
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "passed")]))])
    _capture_adapter(monkeypatch, f)
    monkeypatch.setenv("SKIP_PIP_INSTALL", "sentinel-pip")
    monkeypatch.setenv("MAIN2MAIN_KEEP_BRANCH", "sentinel-branch")
    f._run_gate_e2e(tmp_path / "quality_gate")
    assert os.environ["SKIP_PIP_INSTALL"] == "sentinel-pip"
    assert os.environ["MAIN2MAIN_KEEP_BRANCH"] == "sentinel-branch"


def test_time_budget_reached(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path, diff_files=f"{OWN_FILE}\n")
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_MAX_MIN", "360")
    _script_run_tests(monkeypatch, f, [
        _rt_result(dict([_suite(CASE_A, "failed")]))])
    _capture_adapter(monkeypatch, f)
    _triage(monkeypatch, f, [OWN_FILE])
    monkeypatch.setattr(flow_mod, "build_test_errors_detail",
                        lambda *a, **k: None)
    # The deadline is computed from monotonic() at entry; a huge "now" on
    # the next read fires the backstop before the fix round.
    reads = {"n": 0}
    real_monotonic = flow_mod.time.monotonic

    def fake_monotonic():
        reads["n"] += 1
        return 0.0 if reads["n"] <= 1 else real_monotonic() + 10**9

    monkeypatch.setattr(flow_mod.time, "monotonic", fake_monotonic)
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "time_budget"


def test_exception_surfaces_as_error(monkeypatch, tmp_path):
    f = _gate_e2e_flow(monkeypatch, tmp_path)

    def boom(**kw):
        raise RuntimeError("npu exploded")

    monkeypatch.setattr(flow_mod, "run_tests", boom)
    out = f._run_gate_e2e(tmp_path / "quality_gate")
    assert out["status"] == "error"
    assert "npu exploded" in out["error"]


def test_gate_e2e_summary_line(tmp_path, monkeypatch):
    monkeypatch.setattr(flow_mod, "WORKSPACE_DIR", tmp_path)
    gate_dir = tmp_path / "quality_gate"
    gate_dir.mkdir(parents=True)
    (gate_dir / GATE_E2E_RESULT_FILE).write_text(json.dumps({
        "status": "exhausted", "cases_total": 55, "rounds": [{}, {}],
        "collection_errors": ["x.py"],
        "final": {"failing": ["a.py", "b.py"]}}), encoding="utf-8")
    line = flow_mod._gate_e2e_summary()
    assert "55 case(s)" in line
    assert "exhausted" in line
    assert "2 own-diff suite(s) failing" in line
    assert "1 collection-error suite(s)" in line
    # Inherited verdict names the residual risk explicitly.
    (gate_dir / GATE_E2E_RESULT_FILE).write_text(json.dumps({
        "status": "inherited", "cases_total": 55, "rounds": [{}],
        "inherited_files": ["vllm_ascend/a.py", "vllm_ascend/b.py"],
        "final": {}}), encoding="utf-8")
    line = flow_mod._gate_e2e_summary()
    assert "status **inherited**" in line
    assert "upstream-inherited" in line
    assert "vllm_ascend/a.py" in line
    # Tolerated verdict names the accepted red suites — the reviewer must see
    # that the PR ships with a known failure.
    (gate_dir / GATE_E2E_RESULT_FILE).write_text(json.dumps({
        "status": "tolerated", "cases_total": 55, "rounds": [{}],
        "tolerance": 1, "tolerated_failing": ["tests/e2e/a.py"],
        "final": {"failing": ["tests/e2e/a.py"]}}), encoding="utf-8")
    line = flow_mod._gate_e2e_summary()
    assert "status **tolerated**" in line
    assert "MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES=1" in line
    assert "tests/e2e/a.py" in line
    # No evidence file -> empty (never promise unexecuted coverage).
    (gate_dir / GATE_E2E_RESULT_FILE).unlink()
    assert flow_mod._gate_e2e_summary() == ""
    (gate_dir / GATE_E2E_RESULT_FILE).write_text(
        json.dumps({"status": "skipped"}), encoding="utf-8")
    assert flow_mod._gate_e2e_summary() == ""


# ---- gate-loop routing: verdicts become blocking / non-blocking ----

def _loop_flow(monkeypatch, tmp_path):
    """Gate loop with statics green, e2e unscripted, smoke scripted pass."""
    monkeypatch.setattr(flow_mod, "WORKSPACE_DIR", tmp_path)
    f = flow_mod.Main2MainFlow()
    f.state.steps = [{"id": "step-1", "start_commit": "aaa",
                      "end_commit": "bbb"}]
    f.state.total_steps = 1
    f.state.current_step = 1
    f.state.vllm_ascend_path = str(tmp_path)
    f.state.last_step_e2e_passed = False
    monkeypatch.setattr(flow_mod, "run_final_quality_gate",
                        lambda **kw: (True, []))
    monkeypatch.setattr(flow_mod, "run_git", lambda *a, **k: "")
    monkeypatch.setattr(flow_mod, "run_git_bytes", lambda *a, **k: b"")
    monkeypatch.setattr(flow_mod, "submit_gate_lesson", lambda *a, **k: None)
    smoke_calls: list[int] = []
    monkeypatch.setattr(f, "_run_release_smoke", lambda gate_dir:
                        smoke_calls.append(1) or
                        {"skipped": False, "reason": "", "passed": True,
                         "detail_files": [], "result": {}})
    return f, smoke_calls


def test_gate_loop_inherited_verdict_blocks(monkeypatch, tmp_path):
    # 2026-10-15 ruling: an upstream-inherited failure is recorded (the
    # evidence JSON) and BLOCKS — run 38512795089 shipped PR 18766 on a
    # red, inherited-suppressed gate; that tolerance is gone.
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    e2e_calls: list = []
    monkeypatch.setattr(f, "_run_gate_e2e",
                        lambda gate_dir: e2e_calls.append(gate_dir) or
                        {"status": "inherited"})
    assert f._final_quality_gate() is False
    assert len(e2e_calls) == 1
    assert smoke_calls == []  # the gate broke before the smoke


def test_gate_loop_exhausted_verdict_blocks(monkeypatch, tmp_path):
    # 2026-10-15 ruling: exhausting the gate-e2e fix budget on own-diff
    # failures blocks the gate (reverses 2026-09-20 record-and-push).
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    e2e_calls: list[int] = []
    monkeypatch.setattr(f, "_run_gate_e2e",
                        lambda gate_dir: e2e_calls.append(gate_dir) or
                        {"status": "exhausted"})
    assert f._final_quality_gate() is False
    assert len(e2e_calls) == 1
    assert smoke_calls == []


def test_gate_loop_tolerated_verdict_ships(monkeypatch, tmp_path):
    # A "tolerated" verdict is non-blocking: the gate continues to the
    # release smoke and the run can ship (MAIN2MAIN_GATE_E2E_TOLERATE_FAILURES
    # decided that inside _run_gate_e2e; the loop must not re-block it).
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    e2e_calls: list[int] = []
    monkeypatch.setattr(f, "_run_gate_e2e",
                        lambda gate_dir: e2e_calls.append(gate_dir) or
                        {"status": "tolerated"})
    assert f._final_quality_gate() is True
    assert len(e2e_calls) == 1
    assert len(smoke_calls) == 1


def test_gate_loop_static_failed_verdict_blocks(monkeypatch, tmp_path):
    # static_failed / error remain the blocking verdicts: a gate e2e that
    # broke the statics must not ship.
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    monkeypatch.setattr(f, "_run_gate_e2e",
                        lambda gate_dir: {"status": "static_failed"})
    assert f._final_quality_gate() is False
    assert smoke_calls == []


def test_gate_loop_memoizes_passed_tree(monkeypatch, tmp_path):
    # After the gate e2e passes, a later re-armed regression e2e (a smoke
    # fix round re-arms it) is skipped while the tree is unchanged.
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    e2e_calls: list[int] = []
    monkeypatch.setattr(f, "_run_gate_e2e",
                        lambda gate_dir: e2e_calls.append(1) or
                        {"status": "passed"})
    # Smoke fails twice (initial + flake retry, triaged own), then passes
    # on the same tree after one adapter round.
    smoke = [{"skipped": False, "reason": "", "passed": False,
              "detail_files": ["d.json"], "result": {}}] * 2 + \
        [{"skipped": False, "reason": "", "passed": True,
          "detail_files": [], "result": {}}]

    def fake_smoke(gate_dir):
        smoke_calls.append(1)
        return smoke[min(len(smoke), len(smoke_calls)) - 1].copy()

    monkeypatch.setattr(f, "_run_release_smoke", fake_smoke)
    monkeypatch.setattr(f, "_classify_smoke_failure",
                        lambda smoke: ("own", [OWN_FILE]))
    payloads: list[int] = []
    monkeypatch.setattr(f, "_gate_adapter_fix",
                        lambda role, error_logs, gate_dir:
                        payloads.append(1) or SimpleNamespace(session_id=None))
    assert f._final_quality_gate() is True
    # One e2e entry despite the smoke fix re-arming the regression e2e:
    # the tree never changed (statics memo + e2e memo hits).
    assert len(e2e_calls) == 1
    assert len(smoke_calls) == 3  # fail + flake retry + pass on same tree
    assert len(payloads) == 1


def _gate_scope_rig(monkeypatch, tmp_path, rounds: list[dict]):
    """Drive the static gate loop with scripted quality-gate results.

    Each scripted round writes the ``quality_gate.json`` the real gate
    would have produced, so ``failed_scope_from`` derives a real scope.
    """
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    gate_dir = tmp_path / "quality_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    calls: list[dict | None] = []

    def fake_gate(**kw):
        calls.append(kw.get("scope"))
        idx = min(len(calls), len(rounds)) - 1
        spec = rounds[idx]
        if not spec["passed"]:
            (gate_dir / "quality_gate.json").write_text(json.dumps({
                "all_passed": False,
                "reduced": kw.get("scope") is not None,
                "harness_only": spec.get("harness_only", False),
                "failed_checks": [c["name"] for c in spec.get("checks", [])],
                "failed_ut_nodes": spec.get("nodes", []),
                "checks": spec.get("checks", []),
            }), encoding="utf-8")
        return spec["passed"], ([] if spec["passed"]
                                else [str(gate_dir / "quality_gate.json")])

    monkeypatch.setattr(flow_mod, "run_final_quality_gate", fake_gate)
    monkeypatch.setattr(f, "_run_gate_e2e", lambda gate_dir: {"status": "passed"})
    fixes: list = []
    monkeypatch.setattr(f, "_gate_adapter_fix",
                        lambda role, logs, gd: fixes.append(role) or
                        SimpleNamespace(session_id=None))
    return f, calls, fixes


_UT_FAIL = [{"name": "ut", "passed": False, "detail": "1 new UT failure",
             "violations": ["[main] FAILED tests/ut/x.py::t1 - boom"]}]


def test_gate_loop_reduced_round_then_full_confirmation(monkeypatch, tmp_path):
    # A failed round narrows the next one to the failed checks/nodes, and a
    # GREEN reduced round is never the final word: it forces one full pass.
    f, calls, fixes = _gate_scope_rig(monkeypatch, tmp_path, [
        {"passed": False, "checks": _UT_FAIL, "nodes": ["tests/ut/x.py::t1"]},
        {"passed": True},
        {"passed": True},
    ])
    assert f._final_quality_gate() is True
    assert calls[0] is None                    # first round: full gate
    assert calls[1]["checks"] == ["ut"]
    assert calls[1]["ut_nodes"] == ["tests/ut/x.py::t1"]
    assert calls[1]["ut_release"] is False     # main-lane failure only
    assert calls[2] is None                    # confirmation: full gate
    assert len(fixes) == 1


def test_gate_loop_confirm_full_can_be_disabled(monkeypatch, tmp_path):
    # MAIN2MAIN_GATE_CONFIRM_FULL=0 accepts the green reduced round: cheaper,
    # but the skipped checks stay unverified (explicit opt-in).
    monkeypatch.setenv("MAIN2MAIN_GATE_CONFIRM_FULL", "0")
    f, calls, fixes = _gate_scope_rig(monkeypatch, tmp_path, [
        {"passed": False, "checks": _UT_FAIL, "nodes": ["tests/ut/x.py::t1"]},
        {"passed": True},
    ])
    assert f._final_quality_gate() is True
    assert len(calls) == 2 and calls[1] is not None
    assert len(fixes) == 1


def test_gate_loop_harness_only_failure_buys_no_fix_round(monkeypatch,
                                                          tmp_path):
    # An environment failure cannot be fixed by an adapter: stop, don't
    # spend the 5 rounds (run 47029546736 spent 18 on sitecustomize shims).
    f, calls, fixes = _gate_scope_rig(monkeypatch, tmp_path, [
        {"passed": False, "harness_only": True,
         "checks": [{"name": "mypy", "passed": False,
                     "detail": "unrecoverable mypy fatal",
                     "harness_error": True, "violations": []}]},
    ])
    assert f._final_quality_gate() is False
    assert len(calls) == 1
    assert fixes == []


def test_gate_loop_legacy_fallback_when_disabled(monkeypatch, tmp_path):
    # MAIN2MAIN_EXTENDED_E2E=0 escapes to the legacy 23-case regression
    # e2e (same-tree retry + revert semantics); the wide gate e2e is
    # never entered.
    f, smoke_calls = _loop_flow(monkeypatch, tmp_path)
    monkeypatch.setenv("MAIN2MAIN_EXTENDED_E2E", "0")
    legacy_calls: list[int] = []

    def fake_legacy():
        legacy_calls.append(1)
        return True

    monkeypatch.setattr(f, "_run_e2e_test_for_final_gate", fake_legacy)
    wide_calls: list[int] = []
    monkeypatch.setattr(f, "_run_gate_e2e",
                        lambda gate_dir: wide_calls.append(1) or
                        {"status": "passed"})
    assert f._final_quality_gate() is True
    assert len(legacy_calls) == 1
    assert wide_calls == []
