"""One-shot opencode invocation for the review-resolution round.

``scripts/agent/opencode_adapter.py`` owns the long, session-based adaptation
runs (streaming JSONL, retries, provider-error classification).  A review
resolution is a single, bounded round that must report its process status back
to the PR, so it uses this smaller variant: one ``opencode run`` call whose
return code and stderr drive the comment the caller publishes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
AGENT_TIMEOUT_MINUTES = 40
# Linux caps one argv element at 128 KiB; above this the prompt goes to stdin.
LARGE_PROMPT_CHARS = 100_000
AGENT_SUMMARY_FILE = Path("/tmp/main2main-review/resolution.json")
FIX_SUMMARY_FILE = Path("/tmp/main2main-fix/fix-summary.json")


def detect_auto_flag() -> str:
    """Return the opencode non-interactive flag supported by this CLI."""
    result = subprocess.run(["opencode", "run", "--help"], capture_output=True, text=True, timeout=30)
    return "--auto" if "--auto" in (result.stdout + result.stderr) else "--dangerously-skip-permissions"


def run_agent(prompt: str, workspace: Path, model: str = DEFAULT_MODEL) -> subprocess.CompletedProcess:
    """Run the opencode agent against the PR worktree."""
    command = ["opencode", "run", "--format", "json", "--model", model, detect_auto_flag()]
    options = {
        "cwd": str(workspace),
        "capture_output": True,
        "text": True,
        "timeout": AGENT_TIMEOUT_MINUTES * 60,
    }
    if len(prompt) > LARGE_PROMPT_CHARS:
        # opencode reads the message from stdin when it is passed that way.
        return subprocess.run(command, input=prompt, **options)
    # Keep stdin closed so the agent cannot block waiting for interactive input.
    return subprocess.run([*command, "--", prompt], stdin=subprocess.DEVNULL, **options)


def load_resolution() -> dict:
    """Load the agent's per-item resolution report if it wrote one."""
    try:
        return json.loads(AGENT_SUMMARY_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def load_fix_summary() -> dict:
    """Load the fix agent's summary report if it wrote one."""
    try:
        return json.loads(FIX_SUMMARY_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


TRACE_LIMIT = 2_000_000


def write_trace(output: str, path: Path) -> None:
    """Persist the agent's JSONL transcript, head and tail capped.

    ``run_agent`` captures the transcript, so without this it is lost the
    moment the process exits — which left "the agent made no changes"
    undiagnosable (PR 24841).  The job log stays readable: the caller points at
    this file, it does not print it.
    """
    if not output:
        return
    data = output
    if len(data) > TRACE_LIMIT:
        half = TRACE_LIMIT // 2
        data = f"{data[:half]}\n... [trace truncated: {len(output)} chars] ...\n{data[-half:]}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8", errors="replace")
    except OSError as exc:  # a lost trace must never fail the round
        print(f"[main2main-pr] could not write {path}: {exc}", file=sys.stderr)


def build_prompt(findings: list[dict], threads: list[dict]) -> str:
    """Build the agent prompt that addresses the collected feedback."""
    return "\n".join(
        [
            "You are resolving review feedback on a vLLM Ascend main2main pull request.",
            "",
            "Rules:",
            "- Make the smallest correct code changes that address the feedback.",
            "- Do not touch .github/ workflows or configuration.",
            "- Do not reformat unrelated code or add unrelated files.",
            "- Run `ruff check` and `ruff format` on the Python files you change when ruff is available.",
            f"- After editing, write {AGENT_SUMMARY_FILE} with this schema:",
            '  {"items": [{"id": "F001", "status": "fixed|needs-discussion", "note": "..."}], "summary": "..."}',
            "  Use the finding id (F001) or the human thread id as the item id.",
            "- A thread is only marked fixed when the code change truly addresses it.",
            "",
            "AI review findings:",
            json.dumps(findings, indent=2, ensure_ascii=False),
            "",
            "Human review threads:",
            json.dumps(threads, indent=2, ensure_ascii=False),
        ]
    )


def build_fix_prompt(
    evidence: dict,
    round_no: int,
    gate_retry: str = "",
    workspace: Path | None = None,
) -> str:
    """Build the agent prompt for one CI-fix round.

    *evidence* is the scan stage's ``scan.json``; its ``digest`` carries the
    failing-job summary and points at the log files the scan stage copied
    into the workspace's ``evidence/`` directory.  *workspace* is stated
    explicitly (and self-checked) because an agent that edits another checkout
    finishes "successfully" with an unchanged worktree, which the caller can
    only read as a no-op.
    """
    lines = [
        "You are fixing the failing CI of a vLLM Ascend main2main pull request.",
        "",
        "Rules:",
        "- Fix the root cause of each failure with the smallest correct change.",
        "- Do not touch .github/ workflows or configuration; when the root cause",
        "  lives there, report it in your summary instead of editing it.",
        "- Do not reformat unrelated code or add unrelated files.",
        "- Read the referenced evidence log files before changing code.",
        "- Do not run git commit or git push; the harness commits and publishes.",
        "- Run `ruff check` and `ruff format` on the Python files you change when ruff is available.",
    ]
    if workspace is not None:
        lines += [
            f"- The repository is checked out at {workspace}; edit files only there.",
            "- Every other checkout on this machine is read-only — an edit outside",
            "  the workspace is lost and makes this round look like a no-op.",
            f"- Before writing the summary, run `git -C {workspace} status --porcelain`;",
            "  if none of your edits are listed, you edited the wrong tree — fix that first.",
        ]
    lines += [
        f"- After editing, write {FIX_SUMMARY_FILE} with this schema:",
        '  {"summary": "...", "files": ["..."], "targets_fixed": ["tests/..."], "notes": "..."}',
        "",
        f"CI-fix round {round_no}.",
        "",
        evidence.get("digest", ""),
    ]
    if round_no > 1:
        lines += [
            "",
            "A previous fix round already ran; its commit is the HEAD you start from.",
            "Inspect it first (`git log --oneline -5`, `git show`) so you understand what",
            "was already tried — the failures below survived it, do not repeat the same fix.",
        ]
    if gate_retry:
        lines += [
            "",
            "The ruff/pre-commit gate rejected the current tree:",
            "",
            gate_retry,
        ]
    return "\n".join(lines)
