# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Review-resolution tests for the main2main PR maintenance commands."""

import subprocess
from pathlib import Path

import pytest
from main2main_flow.pr_maintenance import agent
from main2main_flow.pr_maintenance import policy
from main2main_flow.pr_maintenance import review


def pull(**changes):
    payload = {
        "state": "open",
        "labels": [{"name": "main2main"}],
        "user": {"login": "submitter-dev"},
        "head": {"repo": {"full_name": "submitter-dev/vllm-ascend"}, "ref": "main2main_auto", "sha": "abc"},
        "draft": True,
        "mergeable": False,
        "mergeable_state": "dirty",
    }
    return payload | changes


def finding(i, status="open"):
    return {"id": i, "status": status, "path": "feature.py", "line": 1, "body": "problem"}


@pytest.fixture()
def repo(tmp_path):
    """A git repository with one committed file."""
    path = tmp_path / "repo"
    path.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Local Test")
    git("config", "user.email", "test@example.invalid")
    (path / "feature.py").write_text("value = 1\n")
    git("add", "feature.py")
    git("commit", "-qm", "initial")
    return path


# --- Prompt ---


def test_build_prompt_mentions_every_item():
    prompt = agent.build_prompt([finding("F001")], [{"thread_id": "PRRT_1", "comments": []}])
    assert "F001" in prompt
    assert "PRRT_1" in prompt
    assert "resolution.json" in prompt


def test_build_prompt_names_the_workspace_and_forbids_commits(tmp_path):
    prompt = agent.build_prompt([finding("F001")], [], workspace=tmp_path)
    assert str(tmp_path) in prompt
    assert "Do not run git commit or git push" in prompt
    assert f"git -C {tmp_path} status --porcelain" in prompt


def test_build_prompt_stays_usable_without_a_workspace():
    prompt = agent.build_prompt([finding("F001")], [])
    assert "F001" in prompt
    assert "Do not run git commit or git push" in prompt


# --- Agent invocation ---


class _Completed:
    returncode = 0
    stdout = ""
    stderr = ""


def test_run_agent_passes_a_small_prompt_on_the_command_line(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return _Completed()

    monkeypatch.setattr(agent.subprocess, "run", fake_run)
    monkeypatch.setattr(agent, "detect_auto_flag", lambda: "--auto")

    agent.run_agent("fix it", Path("/tmp/ws"))

    assert captured["command"][:7] == ["opencode", "run", "--format", "json", "--model", agent.DEFAULT_MODEL, "--auto"]
    assert captured["command"][-2:] == ["--", "fix it"]
    assert captured["kwargs"]["stdin"] is subprocess.DEVNULL
    assert "input" not in captured["kwargs"]


def test_run_agent_pipes_an_oversized_prompt_to_stdin(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return _Completed()

    monkeypatch.setattr(agent.subprocess, "run", fake_run)
    monkeypatch.setattr(agent, "detect_auto_flag", lambda: "--auto")

    prompt = "x" * (agent.LARGE_PROMPT_CHARS + 1)
    agent.run_agent(prompt, Path("/tmp/ws"))

    assert captured["kwargs"]["input"] == prompt
    assert "stdin" not in captured["kwargs"]
    assert "--" not in captured["command"]


# --- CI guard ---


def test_drop_ci_changes_reverts_workflow_edits_but_keeps_code(repo):
    snapshot = review.snapshot_ci_config(repo)

    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / ".github" / "workflows" / "pr_test.yaml").write_text("on: push\n")
    (repo / "feature.py").write_text("value = 2\n")

    blocked = review.drop_ci_changes(repo, snapshot)

    assert blocked == [".github/workflows/pr_test.yaml"]
    assert not (repo / ".github" / "workflows" / "pr_test.yaml").exists()
    assert review.changed_paths(repo) == ["feature.py"]


def test_drop_ci_changes_leaves_code_edits_alone(repo):
    snapshot = review.snapshot_ci_config(repo)
    (repo / "feature.py").write_text("value = 2\n")

    assert review.drop_ci_changes(repo, snapshot) == []
    assert review.changed_paths(repo) == ["feature.py"]


# --- Review publication ---


def test_publish_review_outcome_replies_and_resolves(monkeypatch):
    calls = []
    monkeypatch.setattr(review, "reply_to_comment", lambda pr, cid, body: calls.append(("reply", cid)))
    monkeypatch.setattr(review, "resolve_thread", lambda tid: calls.append(("resolve", tid)))
    monkeypatch.setattr(review, "comment", lambda pr, body: calls.append(("comment", body)))
    monkeypatch.setattr(review, "add_label", lambda pr, label: calls.append(("label", label)))
    monkeypatch.setattr(review, "read_allowlist", lambda: {"maintainer"})
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: {"login": "maintainer"})
    monkeypatch.setattr(review, "ai_review_enabled", lambda pr: True)

    findings = [{"id": "F001", "comment_id": 11}]
    threads = [{"thread_id": "PRRT_1", "comments": [{"id": 12, "author": "alice", "body": "x"}]}]
    resolution = {
        "items": [
            {"id": "F001", "status": "fixed", "note": "done"},
            {"id": "PRRT_1", "status": "fixed", "note": "done"},
        ],
        "summary": "fixed everything",
    }
    review.publish_review_outcome(1, findings, threads, resolution, "deadbeef", "alice")

    assert ("reply", 11) in calls
    assert ("reply", 12) in calls
    assert ("resolve", "PRRT_1") in calls
    assert any(kind == "comment" and body.startswith("/ai-review F001") for kind, body in calls)

    del calls[:]
    monkeypatch.setattr(review, "read_allowlist", lambda: set())
    review.publish_review_outcome(1, findings, threads, resolution, "deadbeef", "alice")
    assert any(kind == "comment" and body.startswith("@alice") for kind, body in calls)


def test_publish_review_outcome_adds_the_label_when_disabled(monkeypatch):
    calls = []
    monkeypatch.setattr(review, "reply_to_comment", lambda pr, cid, body: None)
    monkeypatch.setattr(review, "resolve_thread", lambda tid: None)
    monkeypatch.setattr(review, "comment", lambda pr, body: calls.append(("comment", body)))
    monkeypatch.setattr(review, "add_label", lambda pr, label: calls.append(("label", label)))
    monkeypatch.setattr(review, "read_allowlist", lambda: {"maintainer"})
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: {"login": "maintainer"})
    monkeypatch.setattr(review, "ai_review_enabled", lambda pr: False)

    review.publish_review_outcome(1, [{"id": "F001"}], [], {"items": []}, "deadbeef", "alice")

    assert ("label", policy.AI_REVIEW_LABEL) in calls
    assert any(kind == "comment" and "re-requested" in body for kind, body in calls)


# --- resolve_review orchestration ---


class _AgentResult:
    returncode = 0
    stdout = ""
    stderr = ""


def test_resolve_review_refuses_a_personal_pr(monkeypatch):
    comments = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull(user={"login": "alice"}))
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))

    assert review.resolve_review(7, Path("/tmp/ws"), (), "alice") == 1
    assert comments and "refused" in comments[0]


def test_resolve_review_pushes_then_rearms_ci(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001", "comment_id": 1}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", lambda prompt, ws, model=None: _AgentResult())
    monkeypatch.setattr(review, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(review, "changed_paths", lambda ws: ["feature.py"])
    monkeypatch.setattr(review, "commit_changes", lambda ws, message: "newsha")
    monkeypatch.setattr(review, "push_with_lease", lambda ws, ref, sha: order.append("push"))
    monkeypatch.setattr(
        review, "update_baseline_if_current", lambda ws: order.append("baseline") or (False, "not updated")
    )
    monkeypatch.setattr(review, "rearm_ci", lambda pr: order.append("rearm"))
    monkeypatch.setattr(review, "publish_review_outcome", lambda *args: order.append("publish"))
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 0
    assert order == ["push", "baseline", "rearm", "publish"]


def test_resolve_review_announces_a_baseline_write_back(monkeypatch, tmp_path):
    comments = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001", "comment_id": 1}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", lambda prompt, ws, model=None: _AgentResult())
    monkeypatch.setattr(review, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(review, "changed_paths", lambda ws: ["feature.py"])
    monkeypatch.setattr(review, "commit_changes", lambda ws, message: "newsha")
    monkeypatch.setattr(review, "push_with_lease", lambda ws, ref, sha: None)
    monkeypatch.setattr(
        review,
        "update_baseline_if_current",
        lambda ws: (True, "updated to `newsha`; the next daily run inherits this state"),
    )
    monkeypatch.setattr(review, "rearm_ci", lambda pr: None)
    monkeypatch.setattr(review, "publish_review_outcome", lambda *args: None)
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 0
    assert comments
    assert "baseline" in comments[0]
    assert "next daily run" in comments[0]


def test_resolve_review_pushes_nothing_when_the_agent_changes_nothing(monkeypatch, tmp_path):
    pushed = []
    comments = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001"}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", lambda prompt, ws, model=None: _AgentResult())
    monkeypatch.setattr(review, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(review, "changed_paths", lambda ws: [])
    monkeypatch.setattr(review, "push_with_lease", lambda *args: pushed.append(args))
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 0
    assert pushed == []
    # A benign no-op still carries the diagnostics that prove the round was
    # really empty (and not an edit in a different checkout).
    assert comments and "made no code changes" in comments[0]
    assert "Diagnostics" in comments[0]
    assert (tmp_path / "no-changes.md").exists()


def test_resolve_review_fails_when_the_agent_claims_fixes_but_changed_nothing(monkeypatch, tmp_path):
    """A report that claims fixes over a clean tree is a lost round, not a no-op (PR 25072)."""
    pushed = []
    comments = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001"}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", lambda prompt, ws, model=None: _AgentResult())
    monkeypatch.setattr(review, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(review, "changed_paths", lambda ws: [])
    monkeypatch.setattr(
        review,
        "load_resolution",
        lambda: {
            "items": [{"id": "F001", "status": "fixed", "note": "done"}],
            "summary": "applied the fixes",
        },
    )
    monkeypatch.setattr(review, "push_with_lease", lambda *args: pushed.append(args))
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 1
    assert pushed == []
    assert comments and "lost, not applied" in comments[0]
    assert (tmp_path / "no-changes.md").exists()


def test_resolve_review_folds_back_a_commit_the_agent_made_itself(monkeypatch, repo, tmp_path):
    """A self-committed fix must not be reported as "no code changes"."""
    order = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001", "comment_id": 1}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])

    def agent_commits(prompt, ws, model=None):
        (repo / "feature.py").write_text("value = 2\n")
        subprocess.check_output(["git", "-C", str(repo), "commit", "-qam", "agent commit"])
        return _AgentResult()

    monkeypatch.setattr(review, "run_agent", agent_commits)
    monkeypatch.setattr(review, "push_with_lease", lambda ws, ref, sha: order.append("push"))
    monkeypatch.setattr(review, "update_baseline_if_current", lambda ws: (False, "not updated"))
    monkeypatch.setattr(review, "rearm_ci", lambda pr: order.append("rearm"))
    monkeypatch.setattr(review, "publish_review_outcome", lambda *args: order.append("publish"))
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, repo, (), "alice") == 0
    assert order == ["push", "rearm", "publish"]
    # The recovery unfolded the agent commit, so the harness's own commit on
    # top carries the fix into the pushed head.
    show = subprocess.check_output(["git", "-C", str(repo), "show", "HEAD:feature.py"], text=True)
    assert "value = 2" in show


def test_resolve_review_discards_ci_edits(monkeypatch, tmp_path):
    pushed = []
    comments = []
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001"}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", lambda prompt, ws, model=None: _AgentResult())
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "drop_ci_changes", lambda ws, snap: [".github/workflows/pr_test.yaml"])
    monkeypatch.setattr(review, "changed_paths", lambda ws: [".github/workflows/pr_test.yaml"])
    monkeypatch.setattr(review, "push_with_lease", lambda *args: pushed.append(args))
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 1
    assert pushed == []
    assert comments and "CI configuration" in comments[0]


def test_resolve_review_reports_an_agent_failure(monkeypatch, tmp_path):
    comments = []
    failed = _AgentResult()
    failed.returncode = 2
    failed.stderr = "boom"
    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001"}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", lambda prompt, ws, model=None: failed)
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 1
    assert comments and "exit 2" in comments[0]


def test_resolve_review_reports_a_launch_failure(monkeypatch, tmp_path):
    comments = []

    def launch_error(prompt, ws, model=None):
        raise FileNotFoundError("opencode: No such file or directory")

    monkeypatch.setattr(review, "gh_json", lambda *args, **kwargs: pull())
    monkeypatch.setattr(review, "prepare_workspace", lambda ws, payload: "abc123")
    monkeypatch.setattr(review, "ai_findings", lambda pr, selected: [{"id": "F001"}])
    monkeypatch.setattr(review, "human_threads", lambda pr: [])
    monkeypatch.setattr(review, "run_agent", launch_error)
    monkeypatch.setattr(review, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(review, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(review, "AGENT_SUMMARY_FILE", tmp_path / "guide.json")

    assert review.resolve_review(7, tmp_path / "ws", (), "alice") == 1
    assert comments and "could not be launched" in comments[0]
