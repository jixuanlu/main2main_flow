"""Policy for which pull requests the main2main maintenance commands may touch.

Everything here is pure (no I/O) so the decisions stay unit-testable: the
eligibility gate, the conflict rule, the ``/main2main`` argument grammar and
the AI-review state-comment parser.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

AUTO_AUTHOR = "submitter-dev"
AUTO_HEAD_REPO = "submitter-dev/vllm-ascend"
UPSTREAM_REPO = "vllm-project/vllm-ascend"
MAIN2MAIN_LABEL = "main2main"
CI_RUN_LABEL = "ci-run"
AI_REVIEW_LABEL = "ai-review"
AI_REVIEW_STATE_MARKER = "<!-- ai-review-orchestrator:v2 -->"
AI_REVIEW_STATE_DATA = "\n<!-- ai-review-state\n"
# Inline findings carry this hidden marker; they are already tracked through the
# state comment, so their threads must not be handled twice as human feedback.
AI_REVIEW_INLINE_MARKER = "<!-- ai-review-finding:"
GITHUB_REPO = os.environ.get("GITHUB_REPOSITORY", UPSTREAM_REPO)

# Skip a branch that the daily main2main run just rewrote; the lease would
# reject the push anyway and a needless agent run wastes the NPU/CI budget.
SKIP_RECENT_PUSH_MINUTES = 15
MERGEABLE_POLL_ATTEMPTS = 6
MERGEABLE_POLL_SECONDS = 10


@dataclass(frozen=True)
class Command:
    """A parsed ``/main2main`` command."""

    action: str
    findings: tuple[str, ...] = ()


def is_finding_id(token: str) -> bool:
    """Return whether *token* looks like an AI review finding id (``F001``)."""
    return len(token) > 1 and token[0] == "F" and token[1:].isdigit()


def parse_command(text: str) -> Command:
    """Parse the slash-command arguments into an action and finding filter."""
    tokens = text.split()
    if not tokens:
        raise ValueError("no command given; use --rebase, --fix or --resolve-review")
    flag, rest = tokens[0], tokens[1:]
    if flag == "--rebase":
        if rest:
            raise ValueError("--rebase takes no arguments")
        return Command("rebase")
    if flag == "--fix":
        if rest:
            raise ValueError("--fix takes no arguments")
        return Command("fix")
    if flag == "--resolve-review":
        for finding in rest:
            if not is_finding_id(finding):
                raise ValueError(f"invalid finding id {finding!r}; expected F001 style")
        return Command("resolve-review", tuple(rest))
    raise ValueError(f"unknown command {flag!r}; use --rebase, --fix or --resolve-review")


def is_auto_pr(pull: dict) -> tuple[bool, str]:
    """Return whether *pull* is the submitter-dev auto PR this tool may touch."""
    if pull.get("state") != "open":
        return False, f"PR is {pull.get('state')!r}, not open"
    labels = {label["name"] for label in pull.get("labels", [])}
    if MAIN2MAIN_LABEL not in labels:
        return False, f"PR is not labeled {MAIN2MAIN_LABEL!r}"
    author = (pull.get("user") or {}).get("login", "")
    if author != AUTO_AUTHOR:
        return False, f"PR author is {author!r}, not {AUTO_AUTHOR!r}"
    head_repo = ((pull.get("head") or {}).get("repo") or {}).get("full_name", "")
    if head_repo.lower() != AUTO_HEAD_REPO.lower():
        return False, f"PR head repo is {head_repo!r}, not {AUTO_HEAD_REPO!r}"
    return True, ""


def is_conflicting(pull: dict) -> bool:
    """Return whether GitHub reports a real merge conflict for *pull*.

    Only ``dirty`` counts: ``behind`` and ``blocked`` are mergeable states
    where a rebase would spend an E2E run without fixing anything, and
    ``unknown`` means the answer is not computed yet.
    """
    return pull.get("mergeable_state") == "dirty"


def parse_review_state(comments: list[dict]) -> dict | None:
    """Return the newest AI-review state payload found in *comments*."""
    for entry in comments:
        body = entry.get("body", "")
        if AI_REVIEW_STATE_MARKER not in body or AI_REVIEW_STATE_DATA not in body:
            continue
        raw = body.rsplit(AI_REVIEW_STATE_DATA, 1)[1].removesuffix("\n-->")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            continue
    return None
