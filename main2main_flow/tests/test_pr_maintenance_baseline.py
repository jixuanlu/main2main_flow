# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Baseline write-back tests for the main2main PR maintenance commands."""

import pytest

from main2main_flow.pr_maintenance import baseline_sync

_BASELINE_SHA = "f" * 40
_HEAD_SHA = "5" * 40


def _fake_git(subjects, pushes, fail=None):
    """A ``workspace.git``/``workspace.git_net`` stand-in driven by canned output."""

    def git(repo, *args, check=True, env=None):
        if args[0] == "fetch":
            if fail == "fetch":
                raise RuntimeError("fetch failed")
            return ""
        if args[0] == "push":
            if fail == "push":
                raise RuntimeError("push rejected")
            pushes.append(args)
            return ""
        if args[0] == "rev-parse":
            return (_BASELINE_SHA if args[-1] == "FETCH_HEAD" else _HEAD_SHA) + "\n"
        if args[0] == "log":
            return subjects[args[-1]] + "\n"
        return ""

    return git


def _subjects(baseline_new="bbbbbbbb", branch_new="bbbbbbbb"):
    """Sync-commit subjects for the baseline ref and the pushed branch."""
    return {
        "FETCH_HEAD": f"main2main: sync vllm upstream (aaaaaaaa...{baseline_new}) [20261206-140000]",
        "HEAD": f"main2main: sync vllm upstream (aaaaaaaa...{branch_new}) [20261206-140000]",
    }


def _patch(monkeypatch, subjects, pushes, fail=None, gh_json=None):
    fake = _fake_git(subjects, pushes, fail=fail)
    monkeypatch.setattr(baseline_sync, "git", fake)

    def fake_net(repo, *args, what="git", timeout=0):
        # git_net only adds the route argument; the canned answers are shared.
        return fake(repo, *args)

    monkeypatch.setattr(baseline_sync, "git_net", fake_net)

    def unexpected(args):
        pytest.fail("the compare API was not expected here")

    if gh_json is None:
        gh_json = unexpected
    monkeypatch.setattr(baseline_sync, "gh_json", gh_json)


def test_equal_levels_write_back_without_the_compare_api(monkeypatch, tmp_path):
    pushes = []
    _patch(
        monkeypatch,
        _subjects(),
        pushes,
        gh_json=lambda args: pytest.fail("the compare API must not be called"),
    )

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is True
    assert "next daily run" in note
    assert len(pushes) == 1
    command = pushes[0]
    assert command[0] == "push"
    assert f"--force-with-lease=refs/heads/main2main_baseline:{_BASELINE_SHA}" in command
    assert command[-1] == "HEAD:refs/heads/main2main_baseline"


def test_a_newer_branch_is_compared_then_pushed(monkeypatch, tmp_path):
    pushes = []
    compared = []

    def fake_gh_json(args):
        compared.append(args[0])
        return {"status": "ahead"}

    _patch(monkeypatch, _subjects(baseline_new="11111111", branch_new="99999999"), pushes, gh_json=fake_gh_json)

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is True
    assert "next daily run" in note
    assert compared == ["repos/vllm-project/vllm/compare/11111111...99999999"]
    assert pushes


def test_an_older_branch_leaves_the_baseline_alone(monkeypatch, tmp_path):
    pushes = []
    _patch(
        monkeypatch,
        _subjects(baseline_new="99999999", branch_new="11111111"),
        pushes,
        gh_json=lambda args: {"status": "behind"},
    )

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is False
    assert pushes == []
    assert "11111111" in note and "99999999" in note


def test_an_unverifiable_comparison_leaves_the_baseline_alone(monkeypatch, tmp_path):
    pushes = []

    def broken(args):
        raise RuntimeError("gh api failed")

    _patch(monkeypatch, _subjects(baseline_new="11111111", branch_new="99999999"), pushes, gh_json=broken)

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is False
    assert pushes == []


@pytest.mark.parametrize("failure", ["fetch", "push"])
def test_a_failed_fetch_or_push_is_not_fatal(monkeypatch, tmp_path, failure):
    pushes = []
    _patch(monkeypatch, _subjects(), pushes, fail=failure)

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is False
    assert pushes == []
    assert "not updated" in note


def test_a_branch_without_a_sync_commit_is_skipped(monkeypatch, tmp_path):
    pushes = []
    subjects = _subjects()
    subjects["HEAD"] = "chore: address main2main review feedback"
    _patch(monkeypatch, subjects, pushes)

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is False
    assert pushes == []
    assert "sync commit" in note


def test_a_legacy_subject_without_shas_is_ignored(monkeypatch, tmp_path):
    pushes = []
    subjects = {rev: "main2main: sync vllm upstream [20261206-140000]" for rev in ("FETCH_HEAD", "HEAD")}
    _patch(monkeypatch, subjects, pushes)

    updated, note = baseline_sync.update_baseline_if_current(tmp_path)

    assert updated is False
    assert pushes == []


# --- Level comparison ---


@pytest.mark.parametrize("status", ["ahead", "identical"])
def test_statuses_that_allow_the_write(monkeypatch, status):
    monkeypatch.setattr(baseline_sync, "gh_json", lambda args: {"status": status})
    assert baseline_sync._at_or_ahead("99999999", "11111111") is True


@pytest.mark.parametrize("status", ["behind", "diverged"])
def test_statuses_that_block_the_write(monkeypatch, status):
    monkeypatch.setattr(baseline_sync, "gh_json", lambda args: {"status": status})
    assert baseline_sync._at_or_ahead("99999999", "11111111") is False


def test_equal_shas_skip_the_compare_call(monkeypatch):
    monkeypatch.setattr(baseline_sync, "gh_json", lambda args: pytest.fail("the compare API must not be called"))
    assert baseline_sync._at_or_ahead("12345678", "12345678") is True
