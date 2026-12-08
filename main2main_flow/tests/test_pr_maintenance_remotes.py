# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Route construction and rotation for the fork's git remotes.

The runners rewrite plain ``https://github.com/`` git URLs onto an in-cluster
mirror where the ``gh`` credential helper (github.com only) gives nothing, so a
private fork stalls on read and fails on push.  ``remotes.route_urls`` builds
token-in-URL routes and ``workspace.git_net`` rotates them under a timeout.
"""

import subprocess

import pytest

from main2main_flow.pr_maintenance import remotes
from main2main_flow.pr_maintenance import workspace as ws

SLUG = "submitter-dev/vllm-ascend"
PLAIN = f"https://github.com/{SLUG}.git"


def test_without_a_token_the_plain_url_is_the_only_route(monkeypatch):
    monkeypatch.delenv("MAIN2MAIN_PUSH_TOKEN", raising=False)

    assert remotes.route_urls(SLUG) == [PLAIN]


def test_routes_carry_the_token_and_the_direct_one_is_the_fallback(monkeypatch):
    monkeypatch.setenv("MAIN2MAIN_PUSH_TOKEN", "t0k")
    monkeypatch.setattr(remotes, "_rewritten_bases", list)

    routes = remotes.route_urls(SLUG)

    assert routes[0] == f"https://x-access-token:t0k@github.com/{SLUG}.git"
    assert any("gh-proxy.test.osinfra.cn" in url for url in routes)
    assert routes[-1] == PLAIN


def test_the_runner_rewrite_becomes_the_first_token_route(monkeypatch):
    monkeypatch.setenv("MAIN2MAIN_PUSH_TOKEN", "t0k")
    monkeypatch.setattr(
        remotes,
        "_rewritten_bases",
        lambda: [("http://git-cdn-service.git-cdn.svc.cluster.local:8000/", "https://github.com/")],
    )

    routes = remotes.route_urls(SLUG)

    # The mirror the runner has proven reachable goes first; a cold direct
    # connection must not eat the clone's whole timeout budget.
    assert routes[0] == f"http://x-access-token:t0k@git-cdn-service.git-cdn.svc.cluster.local:8000/{SLUG}.git"
    assert f"https://x-access-token:t0k@github.com/{SLUG}.git" in routes


def test_a_rewrite_that_maps_onto_itself_does_not_duplicate_a_route(monkeypatch):
    monkeypatch.setenv("MAIN2MAIN_PUSH_TOKEN", "t0k")
    monkeypatch.setattr(remotes, "_rewritten_bases", lambda: [("https://github.com/", "https://github.com/")])

    routes = remotes.route_urls(SLUG)

    assert routes.count(f"https://x-access-token:t0k@github.com/{SLUG}.git") == 1


def test_a_rewrite_for_another_host_is_ignored(monkeypatch):
    monkeypatch.setenv("MAIN2MAIN_PUSH_TOKEN", "t0k")
    monkeypatch.setattr(remotes, "_rewritten_bases", lambda: [("http://mirror/", "https://gitlab.com/")])

    routes = remotes.route_urls(SLUG)

    assert not any("mirror" in url for url in routes)


def test_display_url_masks_the_token():
    assert remotes.display_url(f"https://x-access-token:secret@github.com/{SLUG}.git") == (
        f"https://***@github.com/{SLUG}.git"
    )


class _Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _pin_token(monkeypatch):
    monkeypatch.setenv("MAIN2MAIN_PUSH_TOKEN", "t0k")
    monkeypatch.setattr(remotes, "_rewritten_bases", list)


def test_git_net_bounds_the_transfer_and_rotates_routes(monkeypatch, tmp_path, capsys):
    _pin_token(monkeypatch)
    seen = []

    def fake_run(command, **kwargs):
        seen.append((command, kwargs))
        if len(seen) == 1:
            return _Result(1, stderr="fatal: could not read Username")
        return _Result(0, stdout="")

    monkeypatch.setattr(ws.subprocess, "run", fake_run)

    ws.git_net(tmp_path, "push", "{url}", "HEAD:refs/heads/x", what="push x")

    assert len(seen) == 2
    first, options = seen[0]
    # A stalled transfer aborts after ~2 minutes instead of hanging until the
    # runner watchdog kills the whole step.
    assert "http.lowSpeedTime=120" in first
    assert "http.lowSpeedLimit=1024" in first
    assert first[-2].startswith("https://x-access-token:t0k@github.com/")
    assert "gh-proxy" in seen[1][0][-2]
    assert options["timeout"] > 0
    err = capsys.readouterr().err
    assert "push x: attempt 1/3" in err
    assert "push x: ok via" in err


def test_git_net_names_every_route_when_all_fail(monkeypatch, tmp_path):
    _pin_token(monkeypatch)
    monkeypatch.setattr(ws.subprocess, "run", lambda command, **kwargs: _Result(1, stderr="fatal: nope"))

    with pytest.raises(RuntimeError) as excinfo:
        ws.git_net(tmp_path, "fetch", "{url}", "main", what="fetch main")

    message = str(excinfo.value)
    assert "failed on every route" in message
    assert "fatal: nope" in message
    assert "gh-proxy" in message


def test_git_net_does_not_rotate_a_rejected_ref(monkeypatch, tmp_path):
    """A refusal from the remote is not a route problem; report it at once."""
    _pin_token(monkeypatch)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return _Result(1, stderr="! [rejected]        main -> main (stale info)")

    monkeypatch.setattr(ws.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as excinfo:
        ws.git_net(tmp_path, "push", "{url}", "HEAD:refs/heads/main", what="push main")

    assert "rejected" in str(excinfo.value)
    assert "stale info" in str(excinfo.value)
    assert len(calls) == 1


def test_git_net_times_out_a_stalled_route(monkeypatch, tmp_path):
    _pin_token(monkeypatch)

    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 0))

    monkeypatch.setattr(ws.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as excinfo:
        ws.git_net(tmp_path, "clone", "{url}", str(tmp_path / "dest"), what="clone")

    assert "no result after" in str(excinfo.value)


def test_fetch_upstream_routes_the_public_repo(monkeypatch, tmp_path):
    _pin_token(monkeypatch)
    captured = []

    def fake_run(command, **kwargs):
        captured.append(command)
        return _Result(stdout="sha\n")

    monkeypatch.setattr(ws.subprocess, "run", fake_run)
    monkeypatch.setattr(ws, "git", lambda *args, **kwargs: "deadbeef\n")

    ws.fetch_upstream(tmp_path)

    assert any("vllm-project/vllm-ascend.git" in arg for arg in captured[0])


def test_repo_usable_rejects_a_half_written_checkout(tmp_path):
    assert ws._repo_usable(tmp_path) is False
    (tmp_path / ".git").mkdir()
    assert ws._repo_usable(tmp_path) is False


def test_push_with_lease_keeps_the_refspec_last(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("MAIN2MAIN_PUSH_TOKEN", raising=False)
    captured = []

    def fake_run(command, **kwargs):
        captured.append(command)
        return _Result()

    monkeypatch.setattr(ws.subprocess, "run", fake_run)

    ws.push_with_lease(tmp_path, "main2main_auto", "abc123")

    command = captured[0]
    assert "--force-with-lease=refs/heads/main2main_auto:abc123" in command
    assert command[-1] == "HEAD:refs/heads/main2main_auto"
    assert command[-2] == PLAIN
