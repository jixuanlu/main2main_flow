# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Policy tests for the main2main PR maintenance commands."""

import json

import pytest
from main2main_flow.pr_maintenance import github as gh
from main2main_flow.pr_maintenance import policy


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


# --- Command parsing ---


@pytest.mark.parametrize(
    ("text", "action", "findings"),
    [
        ("--rebase", "rebase", ()),
        ("--fix", "fix", ()),
        ("--resolve-review", "resolve-review", ()),
        ("--resolve-review F001 F002", "resolve-review", ("F001", "F002")),
    ],
)
def test_parse_command_accepts_supported_forms(text, action, findings):
    command = policy.parse_command(text)
    assert command.action == action
    assert command.findings == findings


@pytest.mark.parametrize(
    "text",
    ["", "--unknown", "--rebase extra", "--fix extra", "--resolve-review f1", "--resolve-review 12", "--del_review", "--del_review F001"],
)
def test_parse_command_rejects_bad_forms(text):
    with pytest.raises(ValueError):
        policy.parse_command(text)


# --- Eligibility ---


def test_auto_pr_accepts_the_submitter_pr():
    eligible, reason = policy.is_auto_pr(pull())
    assert eligible is True
    assert reason == ""


@pytest.mark.parametrize(
    "override",
    [
        {"user": {"login": "zhao-stack"}},
        {"labels": [{"name": "bug"}]},
        {"state": "closed"},
        {"head": {"repo": {"full_name": "someone/vllm-ascend"}, "ref": "x", "sha": "abc"}},
    ],
)
def test_auto_pr_rejects_personal_or_malformed_prs(override):
    eligible, reason = policy.is_auto_pr(pull(**override))
    assert eligible is False
    assert reason


def test_conflicting_requires_dirty():
    assert policy.is_conflicting(pull(mergeable_state="dirty", mergeable=False))
    assert not policy.is_conflicting(pull(mergeable_state="blocked", mergeable=False))
    assert not policy.is_conflicting(pull(mergeable_state="behind", mergeable=True))
    assert not policy.is_conflicting(pull(mergeable_state="unknown", mergeable=None))


# --- Discovery ---


def test_pushed_recently(monkeypatch):
    recent = {"commit": {"committer": {"date": "2999-01-01T00:00:00Z"}}}
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: recent)
    assert gh.pushed_recently(pull()) is True

    old = {"commit": {"committer": {"date": "2000-01-01T00:00:00Z"}}}
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: old)
    assert gh.pushed_recently(pull()) is False


def test_discover_filters_to_conflicting_auto_prs(monkeypatch):
    pages = [{"items": [{"number": 1}, {"number": 2}, {"number": 3}]}]
    pulls = {
        1: pull(),
        2: pull(user={"login": "zhao-stack"}),
        3: pull(mergeable_state="clean", mergeable=True),
    }

    def fake_gh(*args, **kwargs):
        if any("search/issues" in arg for arg in args):
            return pages
        return pulls[int(args[0].rsplit("/", 1)[1])]

    monkeypatch.setattr(gh, "gh_json", fake_gh)
    monkeypatch.setattr(gh, "refresh_mergeable", lambda number: pulls[number])
    monkeypatch.setattr(gh, "pushed_recently", lambda *args, **kwargs: False)

    assert gh.discover() == [{"number": 1, "head_sha": "abc", "head_ref": "main2main_auto"}]


# --- Review feedback parsing ---


def state_comment(findings):
    payload = json.dumps({"findings": findings})
    return {"body": f"{policy.AI_REVIEW_STATE_MARKER}\n\nvisible{policy.AI_REVIEW_STATE_DATA}{payload}\n-->"}


def finding(i, status="open"):
    return {"id": i, "status": status, "path": "feature.py", "line": 1, "body": "problem"}


def test_ai_findings_returns_open_findings(monkeypatch):
    comments = [state_comment([finding("F001"), finding("F002", "resolved")])]
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: [comments])
    assert [f["id"] for f in gh.ai_findings(1, ())] == ["F001"]


def test_ai_findings_honours_the_filter(monkeypatch):
    comments = [state_comment([finding("F001"), finding("F002")])]
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: [comments])
    assert [f["id"] for f in gh.ai_findings(1, ("F002",))] == ["F002"]


def test_ai_findings_ignores_comments_without_state(monkeypatch):
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: [[{"body": "plain comment"}]])
    assert gh.ai_findings(1, ()) == []


def thread(is_resolved, authors):
    return {
        "id": "PRRT_1",
        "isResolved": is_resolved,
        "comments": {
            "nodes": [
                {
                    "databaseId": 10 + index,
                    "body": "look here",
                    "author": {"login": author},
                    "path": "feature.py",
                    "line": 8,
                }
                for index, author in enumerate(authors)
            ]
        },
    }


def graphql_response(nodes):
    return {"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": nodes}}}}}


def test_human_threads_skips_resolved_and_bot_threads(monkeypatch):
    nodes = [
        thread(False, ["alice"]),
        thread(True, ["alice"]),
        thread(False, ["github-actions[bot]"]),
        thread(False, ["submitter-dev"]),
    ]
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: graphql_response(nodes))
    threads = gh.human_threads(7)
    assert [t["thread_id"] for t in threads] == ["PRRT_1"]
    assert threads[0]["comments"][0]["author"] == "alice"


def test_human_threads_skips_ai_review_inline_findings(monkeypatch):
    node = thread(False, ["reviewer"])
    node["comments"]["nodes"][0]["body"] = f"{policy.AI_REVIEW_INLINE_MARKER}F001 -->\n\n**F001**"
    monkeypatch.setattr(gh, "gh_json", lambda *args, **kwargs: graphql_response([node]))
    assert gh.human_threads(7) == []
