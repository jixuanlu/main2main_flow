"""Ruff gate shared by every maintenance command that pushes code changes.

The upstream pre-commit job fails a whole CI round on lint-only regressions,
so ``--rebase``, ``--resolve-review`` and ``--fix`` all auto-fix what ruff can
fix and verify the rest *before* anything is pushed:

* the ruff version is the one the workspace's ``.pre-commit-config.yaml``
  pins (``rev: v0.14.0`` → ``ruff==0.14.0``), installed via pip at runtime,
  so the gate never disagrees with CI about the rules;
* a gate that cannot run (no ruff available, no network) never blocks the
  push — the upstream pre-commit job stays the final gate;
* real ruff errors that survive ``--fix`` do block the push.

The helper that installs packages is also reused by the fix command for its
``pre-commit``/``pyyaml`` runtime dependencies.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PRE_COMMIT_CONFIG = ".pre-commit-config.yaml"

# "- repo: https://github.com/astral-sh/ruff-pre-commit\n  rev: v0.14.0"
_RUFF_REPO_RE = re.compile(r"repo:\s*\S*ruff\S*\s*\n\s*rev:\s*v?(\d+(?:\.\d+)+)")


def parse_ruff_version(config_text: str) -> str | None:
    """Return the ruff version pinned by the workspace pre-commit config."""
    match = _RUFF_REPO_RE.search(config_text)
    return match.group(1) if match else None


def ruff_version() -> str | None:
    """Return the installed ruff version, or None when ruff is unavailable."""
    try:
        result = subprocess.run(["ruff", "--version"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    match = re.search(r"\d+(?:\.\d+)+", result.stdout)
    return match.group(0) if match else None


def pip_install(*packages: str) -> bool:
    """Install python packages, tolerating PEP 668-managed environments."""
    for extra in ((), ("--break-system-packages",)):
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *extra, *packages],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if result.returncode == 0:
            return True
    print(f"[main2main-pr] pip install {packages} failed", file=sys.stderr)
    return False


def ensure_ruff(pinned: str | None) -> bool:
    """Make a ruff binary available at the pinned version when possible."""
    installed = ruff_version()
    if installed is None:
        if not pip_install(f"ruff=={pinned}" if pinned else "ruff"):
            return False
        installed = ruff_version()
    elif pinned and installed != pinned:
        # A version drift is worth correcting, but an uncorrectable one still
        # beats skipping the gate entirely.
        if pip_install(f"ruff=={pinned}"):
            installed = ruff_version() or installed
    return installed is not None


def _run_ruff(workspace: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ruff", *args], cwd=str(workspace), capture_output=True, text=True, timeout=600)


def lint_gate(workspace: Path) -> tuple[bool, str]:
    """Auto-fix ruff findings on the workspace and verify what remains.

    Returns ``(ok, note)``.  ``ok=False`` means real ruff errors survived the
    auto-fix and the tree must not be pushed; a gate that cannot run passes
    with a skip note instead.
    """
    try:
        config = (workspace / PRE_COMMIT_CONFIG).read_text(encoding="utf-8")
    except OSError:
        return True, "skipped (no .pre-commit-config.yaml)"
    pinned = parse_ruff_version(config)
    if not ensure_ruff(pinned):
        return True, "skipped (ruff unavailable)"
    # Auto-fix first: ruff check --fix rewrites fixable findings in place and
    # ruff format rewrites the layout; the verification below then proves the
    # tree is clean.
    _run_ruff(workspace, "check", "--fix", ".")
    _run_ruff(workspace, "format", ".")
    check = _run_ruff(workspace, "check", ".")
    fmt = _run_ruff(workspace, "format", "--check", ".")
    note = f"ruff {ruff_version()}"
    if pinned and ruff_version() != pinned:
        note += f" (pinned {pinned} not installable)"
    if check.returncode or fmt.returncode:
        tail = (check.stdout or fmt.stdout or "").strip()[-2000:]
        return False, f"{note}: errors remained after auto-fix\n{tail}"
    return True, note
