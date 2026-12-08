# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Rebase and git plumbing tests for the main2main PR maintenance commands."""

import subprocess
from pathlib import Path

import pytest
from main2main_flow.pr_maintenance import github as gh
from main2main_flow.pr_maintenance import rebase as rb
from main2main_flow.pr_maintenance import workspace as ws
from main2main_flow.scripts.utils.baseline_rebase import RebaseResult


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


# --- Labels ---


def test_rearm_ci_removes_then_adds(monkeypatch):
    calls = []
    monkeypatch.setattr(gh, "ensure_label", lambda *args: calls.append(("ensure", args[0])))
    monkeypatch.setattr(gh, "remove_label", lambda pr, label: calls.append(("remove", label)))
    monkeypatch.setattr(gh, "add_label", lambda pr, label: calls.append(("add", label)))
    monkeypatch.setattr(gh.time, "sleep", lambda seconds: None)

    gh.rearm_ci(7)

    assert calls == [
        ("ensure", gh.CI_RUN_LABEL),
        ("remove", gh.CI_RUN_LABEL),
        ("add", gh.CI_RUN_LABEL),
    ]


# --- Workspace ---


def test_changed_paths_includes_untracked(repo):
    (repo / "new.py").write_text("x = 1\n")
    assert ws.changed_paths(repo) == ["new.py"]


def test_commit_changes_returns_new_head(repo):
    before = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    (repo / "feature.py").write_text("value = 2\n")
    after = ws.commit_changes(repo, "fix: change value")
    assert after != before
    assert ws.changed_paths(repo) == []


def test_commit_changes_signs_the_commit(repo):
    (repo / "feature.py").write_text("value = 3\n")
    ws.commit_changes(repo, "fix: change value again")
    body = subprocess.check_output(["git", "-C", str(repo), "log", "-1", "--format=%B"], text=True)
    assert "Signed-off-by:" in body


def test_push_with_lease_pins_the_checked_out_head(monkeypatch, repo):
    captured = []

    class _Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(command, **kwargs):
        captured.append(command)
        return _Result()

    monkeypatch.delenv("MAIN2MAIN_PUSH_TOKEN", raising=False)
    monkeypatch.setattr(ws.subprocess, "run", fake_run)
    ws.push_with_lease(repo, "main2main_auto", "abc123")

    command = captured[0]
    assert "--force-with-lease=refs/heads/main2main_auto:abc123" in command
    assert command[-1] == "HEAD:refs/heads/main2main_auto"


# --- Rebase guard ---


def test_rebase_pr_branch_refuses_to_replace_the_branch(monkeypatch, repo):
    before = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(
        "main2main_flow.scripts.utils.baseline_rebase.rebase_baseline",
        lambda *args, **kwargs: RebaseResult(mode="baseline_ahead", ok=True, use_fresh=True),
    )

    outcome = rb.rebase_pr_branch(repo, "deadbeef")

    assert outcome["ok"] is False
    assert "refusing" in outcome["detail"]
    after = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert after == before


def test_rebase_pr_branch_uses_the_strict_guarded_rebase(monkeypatch, repo):
    captured = {}

    def fake_rebase(ascend_path, **kwargs):
        captured["path"] = Path(ascend_path)
        captured.update(kwargs)
        return RebaseResult(mode="adapter", ok=True, conflict_files=["vllm_ascend/x.py"], rounds=2, resolved_pin="v1")

    monkeypatch.setattr("main2main_flow.scripts.utils.baseline_rebase.rebase_baseline", fake_rebase)

    outcome = rb.rebase_pr_branch(repo, "deadbeef")

    assert outcome["ok"] is True
    assert outcome["mode"] == "adapter"
    assert outcome["conflicts"] == ["vllm_ascend/x.py"]
    assert outcome["pin"] == "v1"
    assert captured["path"] == repo
    assert captured["upstream_sha"] == "deadbeef"
    assert captured["strict"] is True
    assert captured["allow_ai"] is True


def test_rebase_pr_branch_reports_a_failed_rebase(monkeypatch, repo):
    monkeypatch.setattr(
        "main2main_flow.scripts.utils.baseline_rebase.rebase_baseline",
        lambda *args, **kwargs: RebaseResult(mode="guard_failed", ok=False, detail="pin moved"),
    )

    outcome = rb.rebase_pr_branch(repo, "deadbeef")

    assert outcome == {"ok": False, "mode": "guard_failed", "detail": "pin moved"}


# --- Rebase flow ---


def test_rebase_publishes_the_baseline_write_back(monkeypatch, tmp_path):
    comments = []
    monkeypatch.setattr(rb, "gh_json", lambda *args, **kwargs: {"head": {"ref": "main2main_auto_1"}})
    monkeypatch.setattr(rb, "is_auto_pr", lambda pull: (True, ""))
    monkeypatch.setattr(rb, "is_conflicting", lambda pull: True)
    monkeypatch.setattr(rb, "prepare_workspace", lambda workspace, payload: "a" * 40)
    monkeypatch.setattr(rb, "fetch_upstream", lambda workspace: "u" * 40)
    monkeypatch.setattr(
        rb,
        "rebase_pr_branch",
        lambda workspace, sha: {
            "ok": True,
            "mode": "adapter",
            "conflicts": [],
            "rounds": 1,
            "pin": "v1",
            "head": "b" * 40,
        },
    )
    monkeypatch.setattr(rb, "lint_gate", lambda workspace: (True, "ruff 0.14.0"))
    monkeypatch.setattr(rb, "changed_paths", lambda workspace: [])
    monkeypatch.setattr(rb, "push_with_lease", lambda workspace, ref, sha: None)
    monkeypatch.setattr(
        rb,
        "update_baseline_if_current",
        lambda workspace: (True, "updated to `b`; the next daily run inherits this state"),
    )
    monkeypatch.setattr(rb, "rearm_ci", lambda pr: None)
    monkeypatch.setattr(rb, "comment", lambda pr, body: comments.append(body))

    assert rb.rebase(7, tmp_path / "ws", force=True) == 0

    assert comments
    assert "baseline" in comments[-1]
    assert "next daily run" in comments[-1]


def test_rebase_commits_ruff_autofixes_before_the_push(monkeypatch, tmp_path):
    comments = []
    pushed = []
    committed = {}

    def fake_rebase_pr_branch(workspace, sha):
        return {"ok": True, "mode": "adapter", "conflicts": [], "rounds": 1, "pin": "v1", "head": "b" * 40}

    monkeypatch.setattr(rb, "gh_json", lambda *args, **kwargs: {"head": {"ref": "main2main_auto_1"}})
    monkeypatch.setattr(rb, "is_auto_pr", lambda pull: (True, ""))
    monkeypatch.setattr(rb, "is_conflicting", lambda pull: True)
    monkeypatch.setattr(rb, "prepare_workspace", lambda workspace, payload: "a" * 40)
    monkeypatch.setattr(rb, "fetch_upstream", lambda workspace: "u" * 40)
    monkeypatch.setattr(rb, "rebase_pr_branch", fake_rebase_pr_branch)
    # The gate auto-fixed in place; the leftovers become the new head.
    monkeypatch.setattr(rb, "lint_gate", lambda workspace: (True, "ruff 0.14.0 (2 files auto-fixed)"))
    monkeypatch.setattr(rb, "changed_paths", lambda workspace: ["feature.py"])

    def fake_commit(workspace, message):
        committed["message"] = message
        return "c" * 40

    monkeypatch.setattr(rb, "commit_changes", fake_commit)
    monkeypatch.setattr(rb, "push_with_lease", lambda workspace, ref, sha: pushed.append((ref, sha)))
    monkeypatch.setattr(rb, "update_baseline_if_current", lambda workspace: (True, "updated"))
    monkeypatch.setattr(rb, "rearm_ci", lambda pr: None)
    monkeypatch.setattr(rb, "comment", lambda pr, body: comments.append(body))

    assert rb.rebase(7, tmp_path / "ws", force=True) == 0

    assert committed["message"] == "style: apply ruff auto-fixes after rebase"
    assert pushed == [("main2main_auto_1", "a" * 40)]
    # The style commit is the new head the completion comment reports.
    assert f"new head: `{'c' * 12}`" in comments[-1]


def test_rebase_stops_when_ruff_still_fails(monkeypatch, tmp_path):
    comments = []
    pushed = []

    def fake_rebase_pr_branch(workspace, sha):
        return {"ok": True, "mode": "adapter", "conflicts": [], "rounds": 1, "pin": "v1", "head": "b" * 40}

    monkeypatch.setattr(rb, "gh_json", lambda *args, **kwargs: {"head": {"ref": "main2main_auto_1"}})
    monkeypatch.setattr(rb, "is_auto_pr", lambda pull: (True, ""))
    monkeypatch.setattr(rb, "is_conflicting", lambda pull: True)
    monkeypatch.setattr(rb, "prepare_workspace", lambda workspace, payload: "a" * 40)
    monkeypatch.setattr(rb, "fetch_upstream", lambda workspace: "u" * 40)
    monkeypatch.setattr(rb, "rebase_pr_branch", fake_rebase_pr_branch)
    monkeypatch.setattr(rb, "lint_gate", lambda workspace: (False, "ruff 0.14.0: errors remained\nF401 feature.py:1"))
    monkeypatch.setattr(rb, "push_with_lease", lambda workspace, ref, sha: pushed.append((ref, sha)))
    monkeypatch.setattr(rb, "comment", lambda pr, body: comments.append(body))

    assert rb.rebase(7, tmp_path / "ws", force=True) == 1

    assert comments and "ruff still fails" in comments[0]
    assert "F401" in comments[0]
    assert pushed == []
