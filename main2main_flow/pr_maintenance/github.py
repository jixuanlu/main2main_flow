"""GitHub reads and writes for the main2main maintenance commands.

Every call goes through the ``gh`` CLI, which the runner has authenticated with
the bot PAT.  The rebase push is the one exception: ``workspace`` swaps in the
submitter token for ``git`` only.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from .policy import (
    AI_REVIEW_INLINE_MARKER,
    AI_REVIEW_LABEL,
    AUTO_AUTHOR,
    CI_RUN_LABEL,
    GITHUB_REPO,
    MAIN2MAIN_LABEL,
    MERGEABLE_POLL_ATTEMPTS,
    MERGEABLE_POLL_SECONDS,
    SKIP_RECENT_PUSH_MINUTES,
    is_auto_pr,
    is_conflicting,
    parse_review_state,
)

REVIEW_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100) {
        nodes {
          id
          isResolved
          comments(first: 50) {
            nodes { databaseId body author { login } path line }
          }
        }
      }
    }
  }
}
"""

RESOLVE_THREAD_MUTATION = """
mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) {
    thread { id isResolved }
  }
}
"""


def gh_json(args: list[str], payload: dict | None = None):
    """Call ``gh api`` and decode the JSON response."""
    command = ["gh", "api", *args]
    input_text = None
    if payload is not None:
        command += ["--input", "-"]
        input_text = json.dumps(payload)
    result = subprocess.run(command, input=input_text, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"gh api {' '.join(args)} failed: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else None


# --- PR state ---


def pushed_recently(pull: dict, minutes: int = SKIP_RECENT_PUSH_MINUTES) -> bool:
    """Return whether the PR head was pushed within *minutes*."""
    sha = (pull.get("head") or {}).get("sha", "")
    if not sha:
        return False
    head_repo = ((pull.get("head") or {}).get("repo") or {}).get("full_name") or GITHUB_REPO
    try:
        data = gh_json([f"repos/{head_repo}/commits/{sha}"])
        raw = ((data.get("commit") or {}).get("committer") or {}).get("date", "")
        committed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (RuntimeError, ValueError, TypeError):
        return False
    age = datetime.now(timezone.utc) - committed
    return age.total_seconds() < minutes * 60


def refresh_mergeable(number: int) -> dict:
    """Fetch a PR, polling until GitHub has computed its mergeable state."""
    pull = {}
    for attempt in range(MERGEABLE_POLL_ATTEMPTS):
        pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{number}"])
        if pull.get("mergeable_state") != "unknown":
            return pull
        if attempt + 1 < MERGEABLE_POLL_ATTEMPTS:
            time.sleep(MERGEABLE_POLL_SECONDS)
    return pull


def discover() -> list[dict]:
    """Return the conflicting submitter-dev main2main PRs for the patrol matrix."""
    query = f"repo:{GITHUB_REPO} is:pr is:open label:{MAIN2MAIN_LABEL} author:{AUTO_AUTHOR}"
    pages = gh_json(
        ["--method", "GET", "search/issues", "-f", f"q={query}", "-f", "per_page=100", "--paginate", "--slurp"]
    )
    numbers = [item["number"] for page in pages for item in page.get("items", [])]
    found: list[dict] = []
    for number in numbers:
        pull = refresh_mergeable(number)
        eligible, reason = is_auto_pr(pull)
        if not eligible:
            print(f"[main2main-pr] skip #{number}: {reason}", file=sys.stderr)
            continue
        if not is_conflicting(pull):
            continue
        if pushed_recently(pull):
            print(f"[main2main-pr] skip #{number}: head pushed recently", file=sys.stderr)
            continue
        found.append(
            {
                "number": number,
                "head_sha": pull["head"]["sha"],
                "head_ref": pull["head"]["ref"],
            }
        )
    return found


def guard(pr: int) -> dict:
    """Return the eligibility verdict for one PR as JSON."""
    pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{pr}"])
    eligible, reason = is_auto_pr(pull)
    return {
        "ok": eligible,
        "reason": reason,
        "draft": bool(pull.get("draft")),
        "head_sha": (pull.get("head") or {}).get("sha", ""),
        "head_ref": (pull.get("head") or {}).get("ref", ""),
    }


# --- Labels and comments ---


def add_label(pr: int, label: str) -> None:
    """Add a label to the PR."""
    gh_json([f"repos/{GITHUB_REPO}/issues/{pr}/labels"], payload={"labels": [label]})


def remove_label(pr: int, label: str) -> None:
    """Remove a label, ignoring a label that is not present."""
    with contextlib.suppress(RuntimeError):
        gh_json([f"repos/{GITHUB_REPO}/issues/{pr}/labels/{label}", "--method", "DELETE"])


def ensure_label(label: str, color: str, description: str) -> None:
    """Create a repository label, tolerating one that already exists."""
    with contextlib.suppress(RuntimeError):
        gh_json(
            [f"repos/{GITHUB_REPO}/labels"],
            payload={"name": label, "color": color, "description": description},
        )


def rearm_ci(pr: int) -> None:
    """Re-emit the ``ci-run`` labeled event so E2E runs on the new head.

    Removing a label that is already present emits no event, so it has to go
    first; the pause lets GitHub settle before the add is observed.
    """
    ensure_label(CI_RUN_LABEL, "1d76db", "E2E requested manually on the latest commit")
    remove_label(pr, CI_RUN_LABEL)
    time.sleep(2)
    add_label(pr, CI_RUN_LABEL)


def _with_run_link(body: str) -> str:
    """Append the Actions run link a command reply does not already carry.

    Every ``/main2main`` command executes inside a workflow run, and
    Actions sets ``GITHUB_RUN_ID`` in every job by default, so no workflow
    plumbing is needed.  The exact-run-id check keeps a body that already
    names this run (write-back's "Verification run" line) from getting a
    duplicate, while a body referencing a *different* run still gets this
    run's link — that is the "reply without a link to this action" case.
    Outside Actions (local CLI) the variable is unset and nothing changes.
    """
    run_id = os.environ.get("GITHUB_RUN_ID")
    if not run_id or f"actions/runs/{run_id}" in body:
        return body
    return f"{body}\n\nAction run: https://github.com/{GITHUB_REPO}/actions/runs/{run_id}"


def comment(pr: int, body: str) -> None:
    """Post a top-level comment on the PR."""
    gh_json([f"repos/{GITHUB_REPO}/issues/{pr}/comments"], payload={"body": _with_run_link(body)})


def reply_to_comment(pr: int, comment_id: int, body: str) -> None:
    """Reply in a review comment thread."""
    gh_json(
        [f"repos/{GITHUB_REPO}/pulls/{pr}/comments/{comment_id}/replies"],
        payload={"body": _with_run_link(body)},
    )


def resolve_thread(thread_id: str) -> None:
    """Resolve a human review thread."""
    gh_json(["graphql", "-f", f"query={RESOLVE_THREAD_MUTATION}", "-F", f"threadId={thread_id}"])


# --- Review feedback collection ---


def ai_findings(pr: int, selected: tuple[str, ...]) -> list[dict]:
    """Return the open AI-review findings recorded in the summary comment."""
    pages = gh_json([f"repos/{GITHUB_REPO}/issues/{pr}/comments?per_page=100", "--paginate", "--slurp"])
    comments = [entry for page in pages for entry in page]
    state = parse_review_state(comments)
    if not state:
        return []
    findings = [f for f in state.get("findings", []) if f.get("status") == "open"]
    if selected:
        wanted = set(selected)
        findings = [f for f in findings if f.get("id") in wanted]
    return findings


def human_threads(pr: int) -> list[dict]:
    """Return the unresolved human review threads on the PR."""
    owner, name = GITHUB_REPO.split("/", 1)
    data = gh_json(
        [
            "graphql",
            "-f",
            f"query={REVIEW_THREADS_QUERY}",
            "-F",
            f"owner={owner}",
            "-F",
            f"name={name}",
            "-F",
            f"number={pr}",
        ]
    )
    nodes = (
        ((data.get("data") or {}).get("repository") or {})
        .get("pullRequest", {})
        .get("reviewThreads", {})
        .get("nodes", [])
    )
    threads: list[dict] = []
    for node in nodes:
        if node.get("isResolved"):
            continue
        comments = [c for c in node.get("comments", {}).get("nodes", []) if c.get("author")]
        if not comments:
            continue
        if any(AI_REVIEW_INLINE_MARKER in (c.get("body") or "") for c in comments):
            continue
        authors = {c["author"]["login"] for c in comments}
        if all(a.endswith("[bot]") or a == AUTO_AUTHOR for a in authors):
            continue
        threads.append(
            {
                "thread_id": node["id"],
                "path": comments[0].get("path") or "",
                "line": comments[0].get("line"),
                "comments": [
                    {
                        "id": c.get("databaseId"),
                        "author": c["author"]["login"],
                        "body": c.get("body", ""),
                    }
                    for c in comments
                ],
            }
        )
    return threads


def ai_review_enabled(pr: int) -> bool:
    """Return whether the PR currently carries the ``ai-review`` label."""
    pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{pr}"]) or {}
    return AI_REVIEW_LABEL in {label["name"] for label in pull.get("labels", [])}


def read_allowlist() -> set[str]:
    """Read the AI review allowlist from main."""
    try:
        raw = subprocess.run(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/vnd.github.raw",
                f"repos/{GITHUB_REPO}/contents/.github/agent-review/allowlist.txt?ref=main",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, OSError):
        return set()
    return {user for line in raw.splitlines() if (user := line.split("#", 1)[0].strip())}
