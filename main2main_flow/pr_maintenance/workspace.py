"""Fork checkout, branch publishing and commit helpers.

The rebase runs against the ``submitter-dev`` fork, so ``git`` needs the
submitter token while every GitHub API call keeps the bot PAT.  ``git()`` takes
the environment explicitly for exactly that hand-off.

Every **network** git call goes through ``git_net``: a plain
``https://github.com/`` URL is rewritten onto the runners' in-cluster mirror,
where the ``gh`` credential helper (which only answers for github.com) yields
nothing — a private clone stalls silently until the runner watchdog kills the
step, and a plain-URL push fails with "could not read Username".  ``git_net``
rotates token-in-URL routes (see ``remotes.py``) and bounds every attempt, so a
mirror stall fails loudly in ~2 minutes instead of 18 silent ones.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .policy import AUTO_AUTHOR, AUTO_HEAD_REPO, UPSTREAM_REPO
from .remotes import display_url, route_urls

# A clone shares the CDN cache with the public repos, but a cold private
# entry can still spend minutes on the fill; the lowSpeed guard aborts a
# stalled transfer after ~2 minutes, these are the outer backstops.
CLONE_TIMEOUT = 600
FETCH_TIMEOUT = 300
PUSH_TIMEOUT = 900
NET_CONFIG = (
    # Abort a transfer that delivers <1 KiB/s for two minutes instead of
    # hanging until the runner watchdog kills the whole step.
    "-c",
    "http.lowSpeedLimit=1024",
    "-c",
    "http.lowSpeedTime=120",
    # An ambient checkout token (actions/checkout's extraheader) must not
    # shadow the token carried in the URL.
    "-c",
    "http.https://github.com/.extraheader=",
)
# git's way of saying "the remote answered and refused the ref".  These never
# become retryable by changing the route.
_REF_REJECTIONS = (
    "non-fast-forward",
    "stale info",
    "fetch first",
    "[remote rejected]",
    "failed to push some refs",
)


def git(repo: Path | str, *args: str, check: bool = True, env: dict | None = None) -> str:
    """Run a git command in *repo* and return stdout."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
    )
    if check and result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def credential_env() -> dict:
    """Return an environment where the push token backs the gh credential helper."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    push_token = os.environ.get("MAIN2MAIN_PUSH_TOKEN")
    if push_token:
        env["GH_TOKEN"] = push_token
    return env


def git_net(
    repo: Path | str,
    *args: str,
    what: str = "git",
    timeout: int = FETCH_TIMEOUT,
    slug: str = AUTO_HEAD_REPO,
) -> str:
    """Run a network git command, rotating token-in-URL routes.

    ``{url}`` in *args* is replaced with each candidate route in turn (see
    ``remotes.route_urls``); the first route that succeeds wins.  Every attempt
    is announced on stderr with its host and duration, and a failure names the
    route it happened on, because the previous failure mode — 18 minutes of
    silence, then a runner-level kill — left nothing to diagnose.

    *slug* names the repository the routes point at: the fork by default, the
    public upstream for ``fetch_upstream``.
    """
    routes = route_urls(slug)
    env = credential_env()
    failures: list[str] = []
    for index, url in enumerate(routes, 1):
        attempt = [arg.replace("{url}", url) for arg in args]
        label = display_url(url)
        print(
            f"[main2main-pr] {what}: attempt {index}/{len(routes)} via {label}",
            file=sys.stderr,
        )
        started = time.monotonic()
        try:
            result = subprocess.run(
                ["git", "-C", str(repo), *NET_CONFIG, *attempt],
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            failures.append(f"{label}: no result after {timeout}s")
            print(f"[main2main-pr] {what}: timed out after {timeout}s", file=sys.stderr)
            continue
        if result.returncode == 0:
            print(
                f"[main2main-pr] {what}: ok via {label} in {time.monotonic() - started:.1f}s",
                file=sys.stderr,
            )
            return result.stdout
        detail = (result.stderr or result.stdout or "no output").strip()
        failures.append(f"{label}: {detail[-600:]}")
        print(
            f"[main2main-pr] {what}: failed via {label} (exit {result.returncode})",
            file=sys.stderr,
        )
        if any(marker in detail for marker in _REF_REJECTIONS):
            # The remote answered and refused the ref (lease lost, branch
            # moved, protected ref): no other route changes that verdict, and
            # retrying would bury the real reason in "every route failed".
            raise RuntimeError(f"git {what} rejected via {label}:\n{detail[-1500:]}")
    raise RuntimeError(f"git {what} failed on every route:\n" + "\n".join(failures))


def ls_remote(workspace: Path, ref: str) -> str:
    """Return the SHA the fork's *ref* points at ("" when the ref is absent)."""
    output = git_net(workspace, "ls-remote", "{url}", ref, what=f"ls-remote {ref}")
    for line in output.splitlines():
        sha, _, name = line.partition("\t")
        if name.strip() == ref:
            return sha.strip()
    return ""


def _repo_usable(workspace: Path) -> bool:
    """Is *workspace* a git checkout a fetch can land in?

    A clone killed mid-transfer can leave a ``.git`` directory that git cannot
    open; treating it as "already cloned" would then fail every route with a
    non-network error.
    """
    if not (workspace / ".git").exists():
        return False
    try:
        git(workspace, "rev-parse", "--git-dir")
    except (RuntimeError, OSError):
        return False
    return True


def prepare_workspace(workspace: Path, pull: dict, ref: str | None = None) -> str:
    """Clone/refresh the fork and check out the PR head (or *ref*); return its SHA.

    *ref* checks out another branch of the same fork — the fix command uses it
    to continue a retry round from the previous round's verification branch
    instead of redoing its work from the PR head.
    """
    head_ref = pull["head"]["ref"] if ref is None else ref
    # Only the PR head carries a lease expectation; the caller owns any other
    # ref outright.
    expected = pull["head"]["sha"] if ref is None else ""
    workspace.parent.mkdir(parents=True, exist_ok=True)
    if not _repo_usable(workspace):
        # A half-written directory from a killed attempt would fail every
        # later route with "destination path already exists" (or leave a .git
        # whose fetch can never succeed).
        shutil.rmtree(workspace, ignore_errors=True)
        git_net(
            workspace.parent,
            "clone",
            "--no-checkout",
            # Only the branch we need: the fork advertises >600 branches and
            # none of the others is ever read here.
            "--single-branch",
            "--branch",
            head_ref,
            "--progress",
            "{url}",
            str(workspace),
            what=f"clone {AUTO_HEAD_REPO}",
            timeout=CLONE_TIMEOUT,
        )
        # origin keeps the plain URL: every network call names its route
        # explicitly, so no token is stored in the checkout's git config.
        git(workspace, "remote", "set-url", "origin", f"https://github.com/{AUTO_HEAD_REPO}.git")
    git_net(
        workspace,
        "fetch",
        "--force",
        "--progress",
        "{url}",
        f"refs/heads/{head_ref}:refs/remotes/origin/{head_ref}",
        what=f"fetch {head_ref}",
    )
    git(workspace, "checkout", "-B", head_ref, f"refs/remotes/origin/{head_ref}")
    remotes = git(workspace, "remote").split()
    if "upstream" in remotes:
        git(workspace, "remote", "set-url", "upstream", f"https://github.com/{UPSTREAM_REPO}.git")
    else:
        git(workspace, "remote", "add", "upstream", f"https://github.com/{UPSTREAM_REPO}.git")
    git(workspace, "config", "user.name", os.environ.get("MAIN2MAIN_GIT_NAME", AUTO_AUTHOR))
    git(
        workspace,
        "config",
        "user.email",
        os.environ.get("MAIN2MAIN_GIT_EMAIL", f"{AUTO_AUTHOR}@users.noreply.github.com"),
    )
    actual = git(workspace, "rev-parse", "HEAD").strip()
    if expected and actual != expected:
        raise RuntimeError(f"PR head moved from {expected[:12]} to {actual[:12]}; retry on the next run")
    return expected


def fetch_upstream(workspace: Path) -> str:
    """Fetch upstream main and return its SHA."""
    # The upstream repo is public, but the runner's mirror rewrite applies to
    # it too; routing it keeps every network call token-backed and bounded.
    git_net(
        workspace,
        "fetch",
        "--no-tags",
        "--progress",
        "{url}",
        "main",
        what="fetch upstream main",
        slug=UPSTREAM_REPO,
    )
    sha = git(workspace, "rev-parse", "FETCH_HEAD").strip()
    git(workspace, "update-ref", "refs/remotes/upstream/main", sha)
    return sha


def push_with_lease(workspace: Path, head_ref: str, expected_sha: str) -> None:
    """Force-push the rebased branch, rejecting a branch that moved under us."""
    git_net(
        workspace,
        "push",
        "--progress",
        f"--force-with-lease=refs/heads/{head_ref}:{expected_sha}",
        "{url}",
        f"HEAD:refs/heads/{head_ref}",
        what=f"push {head_ref}",
        timeout=PUSH_TIMEOUT,
    )


def changed_paths(workspace: Path) -> list[str]:
    """Return the paths the agent changed, including untracked files."""
    output = git(workspace, "status", "--porcelain", "-uall")
    paths: list[str] = []
    for line in output.splitlines():
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        paths.append(path.strip('"'))
    return paths


def commit_changes(workspace: Path, message: str) -> str:
    """Stage and commit the agent changes; return the new head SHA."""
    git(workspace, "add", "-A")
    name = os.environ.get("MAIN2MAIN_GIT_NAME", AUTO_AUTHOR)
    email = os.environ.get("MAIN2MAIN_GIT_EMAIL", f"{AUTO_AUTHOR}@users.noreply.github.com")
    # -s: vllm-ascend enforces DCO; an unsigned fix commit fails the check and
    # blocks the PR it was meant to unblock (pr_ci_monitor signs for the same
    # reason).
    git(workspace, "-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-s", "-m", message)
    return git(workspace, "rev-parse", "HEAD").strip()
