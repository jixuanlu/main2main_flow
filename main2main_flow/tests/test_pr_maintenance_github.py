"""Tests for the /main2main command replies carrying an Actions run link."""

import main2main_flow.pr_maintenance.github as github


def _captured(monkeypatch):
    payloads = []
    monkeypatch.setattr(github, "gh_json", lambda args, payload=None: payloads.append((args, payload)))
    return payloads


def test_comment_appends_the_run_link(monkeypatch):
    payloads = _captured(monkeypatch)
    monkeypatch.setenv("GITHUB_RUN_ID", "48052682402")

    github.comment(99, "[Bot]: main2main fix: scan finished")

    body = payloads[0][1]["body"]
    assert body.startswith("[Bot]: main2main fix: scan finished")
    assert f"Action run: https://github.com/{github.GITHUB_REPO}/actions/runs/48052682402" in body


def test_comment_is_unchanged_outside_actions(monkeypatch):
    payloads = _captured(monkeypatch)
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)

    github.comment(99, "[Bot]: plain reply")

    assert payloads[0][1]["body"] == "[Bot]: plain reply"


def test_comment_skips_a_body_that_already_names_this_run(monkeypatch):
    payloads = _captured(monkeypatch)
    monkeypatch.setenv("GITHUB_RUN_ID", "48052682402")
    body = (
        "[Bot]: the targeted verification failed.\n\n"
        f"Verification run: https://github.com/{github.GITHUB_REPO}/actions/runs/48052682402"
    )

    github.comment(99, body)

    assert payloads[0][1]["body"] == body


def test_comment_appends_when_the_body_names_a_different_run(monkeypatch):
    payloads = _captured(monkeypatch)
    monkeypatch.setenv("GITHUB_RUN_ID", "48052682402")
    body = "Round 1 failed; see https://github.com/vllm-project/vllm-ascend/actions/runs/48033319467"

    github.comment(99, body)

    appended = payloads[0][1]["body"]
    assert "actions/runs/48033319467" in appended
    assert f"actions/runs/48052682402" in appended


def test_reply_to_comment_appends_the_run_link(monkeypatch):
    payloads = _captured(monkeypatch)
    monkeypatch.setenv("GITHUB_RUN_ID", "48052682402")

    github.reply_to_comment(99, 1234, "thread reply")

    body = payloads[0][1]["body"]
    assert body.startswith("thread reply")
    assert f"actions/runs/48052682402" in body
