"""Session-budget pins: a runaway session kill is FINAL (no retry loop).

run 34018086282: attempt-1 burned 80min — a 60min total-timeout kill whose
rc=-9 was then retried as a "hard failure" with a continue prompt, giving a
second full session.  User requirement 2026-09-06: adapt/fix sessions must
stay within ~20min — met by SKILL/lessons arrangement, NOT by a 20min kill.
The wall cap stays at its 60min
runaway-backstop value; what this file pins is that a kill never triggers
a retry (the mechanism that actually made the system unusable).
"""
import json
import subprocess

from main2main_flow.scripts.agent import opencode_adapter as oa


def _init_repo(tmp_path):
    repo = tmp_path / "ascend"
    repo.mkdir()
    for args in (["git", "init", "-q"],
                 ["git", "config", "user.email", "t@t"],
                 ["git", "config", "user.name", "t"]):
        subprocess.run(args, cwd=repo, check=True)
    (repo / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


def _inputs(tmp_path, repo):
    return {
        "role": "adapter", "mode": "adapt", "step_id": "step-1",
        "is_last_step": "false", "start_commit": "a", "end_commit": "b",
        "error_logs": "", "vllm_report_context": "x", "flow_repo": "/f",
        "ascend_path": str(repo), "vllm_path": "/v", "release_tag": "v1",
        "patch_path": "/p.diff", "step_summary_path": "/s.md",
        "step_dir": str(tmp_path), "code_structure_guide_file": "g.md",
        "changed_files_path": "/c.txt", "previous_step_summary_path": "/ps.md",
        "commits_path": "/upstream_commits.md",
    }


def test_session_budget_default_is_runaway_backstop(monkeypatch):
    # 60min backstop — the ~20min target is met by work arrangement, not a kill
    monkeypatch.delenv("MAIN2MAIN_ADAPTER_TIMEOUT_MINUTES", raising=False)
    assert oa._TIMEOUT_MINUTES == 60


def test_total_timeout_is_final_no_retry(monkeypatch, tmp_path):
    repo = _init_repo(tmp_path)
    calls = []

    def fake_run_once(prompt, log_path, raw_path, stderr_path,
                      session_id=None, model=None):
        calls.append(1)
        return (["json-event"], "total_timeout", "sess-1", -9)

    monkeypatch.setattr(oa, "_run_once", fake_run_once)
    result = oa.run_opencode_adapter(_inputs(tmp_path, repo))
    assert len(calls) == 1  # no continue-prompt retry after a budget kill
    assert result.session_id == "sess-1"
    assert result.is_noop is True  # clean repo → partial-work detection intact


def test_stale_timeout_still_continues(monkeypatch, tmp_path):
    # a stalled session (not a budget kill) keeps its continue-retries
    repo = _init_repo(tmp_path)
    calls = []

    def fake_run_once(prompt, log_path, raw_path, stderr_path,
                      session_id=None, model=None):
        calls.append(1)
        if len(calls) == 1:
            return (["json-event"], "stale_timeout", "sess-1", -9)
        return (["json-event"], None, "sess-1", 0)

    monkeypatch.setattr(oa, "_run_once", fake_run_once)
    oa.run_opencode_adapter(_inputs(tmp_path, repo))
    assert len(calls) == 2


# --- provider rejections (run 47376794639) ---------------------------------
#
# The gate's five fix rounds all died with HTTP 400 "Input exceeds the
# context limit (1048568 tokens)" on the run-long shared session.  Each
# rejection was then retried three times with a continue prompt, so every
# round burned ~19min of reduced statics for zero edits and the run shipped
# no PR.  These pins: a context-limit rejection drops the session and
# retries ONCE fresh; any non-retryable error is final; the caller is told
# via ``fatal_reason`` so it never reads this as a no-op.

def test_context_limit_resets_session_once_then_succeeds(monkeypatch, tmp_path):
    repo = _init_repo(tmp_path)
    sessions: list[str | None] = []

    def fake_run_once(prompt, log_path, raw_path, stderr_path,
                      session_id=None, model=None):
        sessions.append(session_id)
        if len(sessions) == 1:
            return (["error-event"], "context_limit", "sess-old", 1,
                    {"message": "Input exceeds the context limit "
                                "(1048568 tokens).", "retryable": False,
                     "status_code": 400})
        return (["json-event"], None, "sess-new", 0, None)

    monkeypatch.setattr(oa, "_run_once", fake_run_once)
    result = oa.run_opencode_adapter(_inputs(tmp_path, repo),
                                     session_id="sess-old")

    assert sessions == ["sess-old", ""]  # the second call opens a FRESH session
    assert len(sessions) == 2              # exactly one reset, no stale retries
    assert result.session_id == "sess-new"
    assert result.fatal_reason == ""


def test_non_retryable_api_error_is_final(monkeypatch, tmp_path):
    repo = _init_repo(tmp_path)
    calls: list[int] = []

    def fake_run_once(prompt, log_path, raw_path, stderr_path,
                      session_id=None, model=None):
        calls.append(1)
        return (["error-event"], "fatal_api", "sess-1", 1,
                {"message": "Unauthorized", "retryable": False,
                 "status_code": 401})

    monkeypatch.setattr(oa, "_run_once", fake_run_once)
    result = oa.run_opencode_adapter(_inputs(tmp_path, repo))

    assert len(calls) == 1  # no continue-prompt retries on a dead request
    assert result.fatal_reason.startswith("fatal_api:")
    assert "Unauthorized" in result.fatal_reason
    assert result.is_noop is True


def test_context_limit_after_reset_reports_fatal_and_drops_session(
        monkeypatch, tmp_path):
    repo = _init_repo(tmp_path)
    calls: list[int] = []

    def fake_run_once(prompt, log_path, raw_path, stderr_path,
                      session_id=None, model=None):
        calls.append(1)
        return (["error-event"], "context_limit", f"sess-{len(calls)}", 1,
                {"message": "Input exceeds the context limit (900000 tokens).",
                 "retryable": False, "status_code": 400})

    monkeypatch.setattr(oa, "_run_once", fake_run_once)
    result = oa.run_opencode_adapter(_inputs(tmp_path, repo),
                                     session_id="sess-old")

    assert len(calls) == 2                       # one reset, then give up
    assert result.fatal_reason.startswith("context_limit:")
    assert result.session_id == ""               # poisoned session not reused


def test_error_logs_inline_is_capped(tmp_path):
    repo = _init_repo(tmp_path)
    logs = []
    for i in range(4):
        path = tmp_path / f"err-{i}.log"
        path.write_text("y" * 30000, encoding="utf-8")
        logs.append(str(path))
    inputs = _inputs(tmp_path, repo)
    inputs["error_logs"] = json.dumps(logs)

    prompt, _refs = oa._build_prompt(inputs)

    assert "chars of error logs" in prompt
    # SKILL.md + capped logs; unbounded inlining would be ~120k chars here.
    assert len(prompt) < oa._ERROR_INLINE_TOTAL_LIMIT + 60000


# --- prompt-build robustness ---------------------------------------------
#
# SKILL.md is shared across call sites; a placeholder any caller omits must
# never KeyError the run, and an empty commits_path must render a skip.

def test_build_prompt_tolerates_missing_commits_path(tmp_path):
    repo = _init_repo(tmp_path)
    inputs = _inputs(tmp_path, repo)
    inputs.pop("commits_path")

    prompt, _refs = oa._build_prompt(inputs)

    # setdefault fallback → empty path; no placeholder survives.
    assert "{commits_path}" not in prompt


def test_build_prompt_unknown_missing_key_renders_marker(tmp_path):
    repo = _init_repo(tmp_path)
    inputs = _inputs(tmp_path, repo)
    inputs.pop("patch_path")  # not covered by a setdefault fallback

    prompt, _refs = oa._build_prompt(inputs)

    assert "(missing context value: patch_path)" in prompt


def test_build_prompt_empty_commits_path_skips_dispositions(tmp_path):
    repo = _init_repo(tmp_path)
    inputs = _inputs(tmp_path, repo)
    inputs["commits_path"] = ""

    prompt, _refs = oa._build_prompt(inputs)

    assert "required when a per-step commit list exists" in prompt
    assert "An empty commit list" in prompt
    assert "{commits_path}" not in prompt  # every placeholder was substituted
