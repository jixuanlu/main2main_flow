"""Rebase one main2main PR branch onto the latest upstream main.

The heavy lifting and every deterministic guard (pin values, ``.github/``
surface, conflict markers, Python syntax) live in
``main2main_flow.scripts.utils.baseline_rebase``; this module owns the
PR-specific policy around it:

* a PR branch must never be replaced by a fresh upstream checkout, so a
  ``use_fresh`` outcome is rolled back and reported as a failure;
* pushing is ``--force-with-lease`` against the head the job checked out;
* a successful push re-arms ``ci-run`` because ``pr_test.yaml`` does not run on
  ``synchronize``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .baseline_sync import update_baseline_if_current
from .github import comment, gh_json, rearm_ci
from .lint_guard import lint_gate
from .policy import GITHUB_REPO, is_auto_pr, is_conflicting
from .workspace import changed_paths, commit_changes, fetch_upstream, git, prepare_workspace, push_with_lease

REBASE_MAX_ROUNDS = 3
REBASE_MAX_MINUTES = 45


def rebase_pr_branch(workspace: Path, upstream_sha: str) -> dict:
    """Rebase the checked-out PR branch, protecting the adaptation commit."""
    from main2main_flow.scripts.utils.baseline_rebase import rebase_baseline

    snapshot = git(workspace, "rev-parse", "HEAD").strip()
    result = rebase_baseline(
        workspace,
        upstream_sha=upstream_sha,
        strict=True,
        allow_ai=True,
        max_rounds=REBASE_MAX_ROUNDS,
        max_minutes=REBASE_MAX_MINUTES,
        workspace_dir=str(workspace.parent / "rebase-artifacts"),
    )
    if result.use_fresh:
        git(workspace, "reset", "--hard", snapshot)
        return {
            "ok": False,
            "mode": result.mode,
            "detail": "rebase would drop the adaptation commit; refusing to reset the PR branch",
        }
    if not result.ok:
        return {"ok": False, "mode": result.mode, "detail": result.detail}
    return {
        "ok": True,
        "mode": result.mode,
        "conflicts": list(result.conflict_files),
        "rounds": result.rounds,
        "pin": result.resolved_pin,
        "head": git(workspace, "rev-parse", "HEAD").strip(),
    }


def rebase(pr: int, workspace: Path, force: bool) -> int:
    """Rebase the PR branch onto main and publish the outcome."""
    pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{pr}"])
    eligible, reason = is_auto_pr(pull)
    if not eligible:
        comment(pr, f"[Bot]: main2main rebase refused: {reason}.")
        print(f"[main2main-pr] refused: {reason}", file=sys.stderr)
        return 1
    if not force and not is_conflicting(pull):
        print(f"[main2main-pr] #{pr} is not conflicting; nothing to do", file=sys.stderr)
        return 0

    try:
        expected = prepare_workspace(workspace, pull)
        upstream_sha = fetch_upstream(workspace)
        outcome = rebase_pr_branch(workspace, upstream_sha)
    except Exception as exc:  # noqa: BLE001 - any setup failure must be reported, not retried blindly
        comment(pr, f"[Bot]: main2main rebase failed before pushing.\n\n```\n{exc}\n```")
        print(f"[main2main-pr] rebase crashed: {exc}", file=sys.stderr)
        return 1

    if not outcome["ok"]:
        comment(
            pr,
            "[Bot]: main2main rebase could not be completed automatically.\n\n"
            f"- mode: `{outcome.get('mode', 'error')}`\n"
            f"- detail: {outcome.get('detail', 'unknown error')}\n\n"
            "The branch was left untouched; a human needs to resolve the conflict.",
        )
        print(
            f"[main2main-pr] rebase not completed ({outcome.get('mode', 'error')}): "
            f"{outcome.get('detail', 'unknown error')}",
            file=sys.stderr,
        )
        return 1

    # The rebase rounds may resolve conflicts with AI help; nothing it wrote
    # may reach the PR without passing the lint gate (auto-fixed in place,
    # committed here so the push carries them).
    ok, lint_note = lint_gate(workspace)
    if not ok:
        comment(
            pr,
            "[Bot]: main2main rebase produced a tree, but ruff still fails after the "
            f"auto-fix; nothing was pushed.\n\n```\n{lint_note}\n```",
        )
        print(f"[main2main-pr] ruff still fails: {lint_note.strip()[-500:]}", file=sys.stderr)
        return 1
    if changed_paths(workspace):
        outcome["head"] = commit_changes(workspace, "style: apply ruff auto-fixes after rebase")

    head_ref = pull["head"]["ref"]
    try:
        push_with_lease(workspace, head_ref, expected)
    except RuntimeError as exc:
        comment(pr, f"[Bot]: main2main rebase produced a tree but the push was rejected.\n\n```\n{exc}\n```")
        print(f"[main2main-pr] push rejected: {exc}", file=sys.stderr)
        return 1

    new_sha = outcome["head"]
    # The fix survives the daily rebuild only through the baseline ref.
    _, baseline_note = update_baseline_if_current(workspace)
    print(f"[main2main-pr] baseline: {baseline_note}")
    rearm_ci(pr)
    conflicts = ", ".join(outcome.get("conflicts") or []) or "none"
    comment(
        pr,
        "[Bot]: main2main rebase completed.\n\n"
        f"- base: `{upstream_sha[:12]}`\n"
        f"- new head: `{new_sha[:12]}`\n"
        f"- mode: `{outcome['mode']}`\n"
        f"- conflict files: {conflicts}\n"
        f"- baseline: {baseline_note}\n\n"
        "E2E has been requested on the rebased head.",
    )
    return 0
