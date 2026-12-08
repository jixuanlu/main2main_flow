"""Conditional write-back of a maintained PR branch to ``main2main_baseline``.

A rebase or a review resolution only reaches the PR branch, but the next daily
run rebuilds from ``main2main_baseline`` and would re-enact the same conflicts.
This module republishes the just-pushed branch to the baseline ref — but only
when the branch's vLLM adaptation level is at least the baseline's, so an
in-flight job from an older PR can never roll the baseline back.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from .github import gh_json
from .workspace import PUSH_TIMEOUT, git, git_net

BASELINE_REF = "main2main_baseline"

# push_to_github stamps every daily branch with
# "main2main: sync vllm upstream (<old>...<new>) [<ts>]"; <new> is the vLLM
# commit that branch adapts to and the level compared here.
_SYNC_GREP = "main2main: sync vllm upstream"
_SYNC_SUBJECT = re.compile(rf"{re.escape(_SYNC_GREP)} \(([0-9a-f]+)\.\.\.([0-9a-f]+)\)")

VLLM_REPO = "vllm-project/vllm"


def _sync_vllm_sha(workspace: Path, rev: str) -> str | None:
    """Return the vLLM commit the newest sync commit in *rev*'s history targets."""
    subject = git(workspace, "log", "-n", "1", "--format=%s", "--grep", _SYNC_GREP, rev).strip()
    match = _SYNC_SUBJECT.search(subject)
    return match.group(2) if match else None


def _at_or_ahead(candidate: str, baseline: str) -> bool:
    """Return whether *candidate* is at or ahead of *baseline* on vLLM main."""
    if candidate == baseline:
        return True
    try:
        compare = gh_json([f"repos/{VLLM_REPO}/compare/{baseline}...{candidate}"])
    except (RuntimeError, ValueError) as exc:
        # An ordering that cannot be verified must not touch the baseline.
        print(f"[main2main-pr] baseline comparison failed: {exc}", file=sys.stderr)
        return False
    return (compare or {}).get("status") in ("ahead", "identical")


def update_baseline_if_current(workspace: Path) -> tuple[bool, str]:
    """Publish HEAD to the baseline ref when it cannot roll the baseline back.

    Call this only after the PR branch itself was pushed.  The push is leased
    against the baseline SHA fetched here, so a concurrent daily-run update is
    never clobbered — our push is rejected instead.  Every failure is
    non-fatal (the fix already reached the PR branch) and is reported in the
    returned note.
    """
    remote_ref = f"refs/heads/{BASELINE_REF}"
    try:
        # The baseline lives on the private fork, so both calls must carry the
        # token in the URL (see ``remotes.py``).
        git_net(
            workspace,
            "fetch",
            "--no-tags",
            "--progress",
            "{url}",
            BASELINE_REF,
            what=f"fetch {BASELINE_REF}",
        )
        baseline_sha = git(workspace, "rev-parse", "FETCH_HEAD").strip()
        baseline_vllm = _sync_vllm_sha(workspace, "FETCH_HEAD")
        branch_vllm = _sync_vllm_sha(workspace, "HEAD")
        if baseline_vllm is None or branch_vllm is None:
            return False, "not updated (no vLLM sync commit found to compare)"
        if not _at_or_ahead(branch_vllm, baseline_vllm):
            return (
                False,
                f"not updated (branch targets vLLM `{branch_vllm[:8]}`, "
                f"the baseline is already at `{baseline_vllm[:8]}`)",
            )
        new_head = git(workspace, "rev-parse", "HEAD").strip()
        git_net(
            workspace,
            "push",
            "--progress",
            f"--force-with-lease={remote_ref}:{baseline_sha}",
            "{url}",
            f"HEAD:{remote_ref}",
            what=f"push {BASELINE_REF}",
            timeout=PUSH_TIMEOUT,
        )
    except RuntimeError as exc:
        print(f"[main2main-pr] baseline write-back failed: {exc}", file=sys.stderr)
        return False, "not updated (fetch or push failed; the baseline keeps its state)"
    return True, f"updated to `{new_head[:12]}`; the next daily run inherits this state"
