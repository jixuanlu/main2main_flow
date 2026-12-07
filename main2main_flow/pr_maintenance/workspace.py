"""Fork checkout, branch publishing and commit helpers.

The rebase runs against the ``submitter-dev`` fork, so ``git`` needs the
submitter token while every GitHub API call keeps the bot PAT.  ``git()`` takes
the environment explicitly for exactly that hand-off.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .policy import AUTO_AUTHOR, AUTO_HEAD_REPO, UPSTREAM_REPO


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
    env = dict(os.environ)
    push_token = os.environ.get("MAIN2MAIN_PUSH_TOKEN")
    if push_token:
        env["GH_TOKEN"] = push_token
    return env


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
    if not (workspace / ".git").exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", f"https://github.com/{AUTO_HEAD_REPO}.git", str(workspace)],
            check=True,
            env=credential_env(),
        )
    git(
        workspace,
        "fetch",
        "--force",
        "origin",
        f"refs/heads/{head_ref}:refs/remotes/origin/{head_ref}",
        env=credential_env(),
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
    git(workspace, "fetch", "--no-tags", "upstream", "main")
    sha = git(workspace, "rev-parse", "FETCH_HEAD").strip()
    git(workspace, "update-ref", "refs/remotes/upstream/main", sha)
    return sha


def push_with_lease(workspace: Path, head_ref: str, expected_sha: str) -> None:
    """Force-push the rebased branch, rejecting a branch that moved under us."""
    git(
        workspace,
        "push",
        f"--force-with-lease=refs/heads/{head_ref}:{expected_sha}",
        "origin",
        f"HEAD:refs/heads/{head_ref}",
        env=credential_env(),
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
