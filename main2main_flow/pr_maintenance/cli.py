"""Command line entry point used by the vllm-ascend maintenance workflows.

Each sub-command keeps the JSON/exit-code contract the workflows were written
against, so moving the implementation here is invisible to the YAML side:

``parse``          stdout ``{"ok": bool, ...}``
``discover``       stdout ``{"prs": [...]}``
``guard``          stdout ``{"ok": ..., "reason": ..., ...}``
``rebase``         exit 0 on success or no-op, 1 on a reported failure
``resolve-review`` exit 0 on success or no-op, 1 on a reported failure
``fix-scan``       stdout ``{"ok": ..., "has_fixables": ..., "head_sha": ...}``
``fix-apply``      stdout ``{"ok": ..., "verify_branch": ..., "test_groups": ...}``
``fix-writeback``  exit 0 only when a green verification reached the PR head
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .github import discover, guard
from .policy import parse_command


def parse(args_text: str) -> dict:
    """Return the parsed slash-command arguments as JSON."""
    try:
        command = parse_command(args_text)
    except ValueError as exc:
        return {"ok": False, "reason": str(exc)}
    return {"ok": True, "action": command.action, "findings": list(command.findings)}


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser shared by the console script and ``-m``."""
    parser = argparse.ArgumentParser(description="Maintain the main2main auto pull requests.")
    parser.add_argument(
        "command",
        choices=(
            "parse",
            "discover",
            "guard",
            "rebase",
            "resolve-review",
            "fix-scan",
            "fix-apply",
            "fix-writeback",
        ),
    )
    parser.add_argument("--pr", type=int)
    parser.add_argument("--args", dest="args_text", default="")
    parser.add_argument("--workspace", type=Path, default=Path("/tmp/main2main-pr/repo"))
    parser.add_argument("--findings", nargs="*", default=())
    parser.add_argument("--actor", default="")
    parser.add_argument("--force", action="store_true", help="rebase even when the PR is not conflicting")
    parser.add_argument("--round", dest="round_no", type=int, default=1, help="fix chain round (1-2)")
    parser.add_argument("--source-run-id", dest="source_run_id", default="", help="run to scan instead of the PR head")
    parser.add_argument("--wait-minutes", dest="wait_minutes", type=int, default=10, help="scan wait for the head CI")
    parser.add_argument("--evidence", type=Path, default=None, help="fix-scan evidence directory")
    parser.add_argument("--verify-result", dest="verify_result", default="", help="fix-writeback verify outcome")
    parser.add_argument("--head-sha", dest="head_sha", default="", help="fix-writeback PR head lease")
    parser.add_argument("--verify-branch", dest="verify_branch", default="", help="fix-writeback verification branch")
    parser.add_argument("--verify-sha", dest="verify_sha", default="", help="fix-writeback verification sha")
    parser.add_argument("--run-id", dest="run_id", default="", help="fix-writeback chain run id")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the sub-command selected by the calling workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parse":
        print(json.dumps(parse(args.args_text)))
        return 0
    if args.command == "discover":
        print(json.dumps({"prs": discover()}))
        return 0
    if args.pr is None:
        parser.error("--pr is required for every command except parse and discover")
    if args.command == "guard":
        print(json.dumps(guard(args.pr)))
        return 0
    # Keep the heavy imports lazy: rebase needs main2main_flow's baseline
    # rebase and review needs the CI guard, neither of which parse/guard pay for.
    if args.command == "rebase":
        from .rebase import rebase

        return rebase(args.pr, args.workspace, args.force)

    if args.command == "resolve-review":
        from .review import resolve_review

        return resolve_review(args.pr, args.workspace, tuple(args.findings), args.actor)

    if args.command == "fix-scan":
        from .fix import scan_stage

        return scan_stage(args.pr, args.round_no, args.source_run_id, args.wait_minutes)

    if args.command == "fix-apply":
        from .fix import apply_stage

        return apply_stage(args.pr, args.round_no, args.workspace, args.evidence)

    from .fix import writeback_stage

    return writeback_stage(
        args.pr,
        args.round_no,
        args.verify_result,
        args.head_sha,
        args.verify_branch,
        args.verify_sha,
        args.run_id,
    )


if __name__ == "__main__":
    raise SystemExit(main())
