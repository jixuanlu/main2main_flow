"""Rebase the accumulated main2main baseline onto upstream main inside the flow.

``schedule_main2main.yaml`` used to run ``git rebase`` in ``resolve-source``
and silently ``git rebase --abort`` on conflict, then start in fresh mode.
Run #323 (2026-12-04) is the reason this lives here now: the baseline pinned
``5f898254`` (vLLM merged 2026-12-03) while vllm-ascend main had moved 39
commits, the 104-file baseline sync commit conflicted on 7 files, the abort
was silent, and the run fell back to main's ``65ada0c4`` pin — 686 commits,
21 steps, 5h28m, one commit shipped.

The flow now performs the rebase itself and hands conflicts to the
``adapter-rebase`` role.  Everything after the adapter is deterministic:
pin files must keep the baseline's values, ``.github/`` may only differ in
those pin files, no conflict markers / syntax errors may survive, and a
failed resolution aborts the rebase (loudly) instead of shipping a tree that
was never verified.

This module deliberately does not import ``opencode_adapter`` at module
level: the adapter import exits the process when the ``opencode`` binary is
missing, and the deterministic rebase fast path must keep working without it.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from main2main_flow.scripts.utils.utils import (
    BASELINE_REBASE_BASELINE_PATCH,
    BASELINE_REBASE_CONFLICT_FILE,
    BASELINE_REBASE_CONFLICT_PATCH,
    BASELINE_REBASE_DIR,
    BASELINE_REBASE_GUARD_FILE,
    BASELINE_REBASE_NOTES_FILE,
    BASELINE_REBASE_RESULT_FILE,
    BASELINE_REBASE_UPSTREAM_COMMITS,
    BASELINE_REBASE_UPSTREAM_PATCH,
    WORKSPACE_DIR,
    ts_print,
)

# The only files under .github/ a baseline sync commit may change.  Broader
# CI-config edits are stripped by ci_config_guard at the squash chokepoints;
# a rebase that resurrects them (e.g. "resolve" a workflow conflict by taking
# the baseline side) must never reach a verified-green tree.
PIN_FILES = (
    ".github/vllm-main-verified.commit",
    ".github/vllm-release-tag.commit",
)
_ALLOWED_GITHUB_FILES = frozenset(PIN_FILES)
_CONFLICT_MARKER_RE = re.compile(r"^(?:<{7} |={7}$|>{7} )", re.M)


@dataclass
class RebaseResult:
    """Outcome of one baseline rebase attempt.

    ``ok`` means the run may continue.  ``use_fresh`` means it continues in
    fresh mode (the branch was moved to upstream main): the baseline was
    ahead of main, fully upstreamed, or could not be resolved and strict mode
    is off.  ``ok=False`` is an environment/guard failure the caller must
    surface loudly.

    ``mode`` is one of: ``skipped`` (no SHA handed over), ``noop`` (baseline
    already based on upstream), ``clean`` (replayed without conflicts),
    ``adapter`` (conflicts resolved by the adapter), ``fully_upstreamed`` /
    ``baseline_ahead`` (fresh mode, not an error), ``exhausted`` /
    ``guard_failed`` / ``adapter_unavailable`` / ``timeout`` (resolution
    failed; ``ok=True`` only when strict is off and the branch was reset to
    upstream), and ``error`` (the rebase never started).
    """

    mode: str = "skipped"
    ok: bool = True
    use_fresh: bool = False
    baseline_sha: str = ""
    upstream_sha: str = ""
    baseline_pin: str = ""
    baseline_tag: str = ""
    resolved_pin: str = ""
    resolved_tag: str = ""
    conflict_files: list[str] = field(default_factory=list)
    rounds: int = 0
    adapter_calls: int = 0
    strict: bool = True
    detail: str = ""
    artifacts_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git(repo: Path, *args: str, timeout: int = 600,
         check: bool = False) -> subprocess.CompletedProcess:
    # Lenient decode: this helper carries diff text (conflict / side patches)
    # for evidence and adapter prompts, and a non-UTF-8 byte anywhere in it
    # must not abort the rebase at startup (the run 47524837508 crash shape).
    return subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, check=check,
    )


def _out(repo: Path, *args: str) -> str:
    r = _git(repo, *args)
    return r.stdout.strip() if r.returncode == 0 else ""


def _env_flag(name: str, default: str) -> bool:
    raw = os.environ.get(name) or default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


def _read_pin(repo: Path, rev: str = "") -> tuple[str, str]:
    """Return (vllm-main pin, release tag) as committed at *rev* (default: HEAD)."""
    pins = []
    for rel in PIN_FILES:
        spec = f"{rev}:{rel}" if rev else rel
        if rev:
            text = _out(repo, "show", spec)
        else:
            path = repo / rel
            text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        pins.append(text.strip())
    return pins[0], pins[1]


def _is_ancestor(repo: Path, older: str, newer: str) -> bool:
    if not older or not newer:
        return False
    return _git(repo, "merge-base", "--is-ancestor", older, newer).returncode == 0


def _rebase_in_progress(repo: Path) -> bool:
    for name in ("rebase-merge", "rebase-apply"):
        path = _out(repo, "rev-parse", "--git-path", name)
        if path:
            p = Path(path)
            if not p.is_absolute():
                p = repo / p
            if p.exists():
                return True
    return False


def _unmerged(repo: Path) -> list[str]:
    return _out(repo, "diff", "--name-only", "--diff-filter=U").splitlines()


def _markers_present(text: str) -> bool:
    return bool(_CONFLICT_MARKER_RE.search(text))


def _guard_conflict_edits(repo: Path, conflicts: list[str]) -> list[str]:
    """Deterministic checks on the adapter's resolution of *conflicts*."""
    problems: list[str] = []
    for rel in conflicts:
        path = repo / rel
        if not path.exists():
            problems.append(f"{rel}: the adapter deleted the conflicted file")
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"{rel}: unreadable ({exc})")
            continue
        if _markers_present(text):
            problems.append(f"{rel}: conflict markers still present")
        if rel.endswith((".py", ".pyi")):
            try:
                ast.parse(text)
            except SyntaxError as exc:
                problems.append(
                    f"{rel}: syntax error after resolution (line {exc.lineno}: "
                    f"{exc.msg})")
    return problems


def _changed_outside_conflicts(repo: Path, conflicts: list[str]) -> list[str]:
    """Paths the adapter touched that were not conflicted.

    Resolution must stay confined to the conflicted files: an edit elsewhere
    would silently enter the rebased sync commit without any conflict context
    or review.
    """
    allowed = set(conflicts)
    tracked = _out(repo, "diff", "--name-only").splitlines()
    return [p for p in dict.fromkeys(tracked) if p not in allowed]


def _github_surface_violations(repo: Path, upstream: str) -> list[str]:
    changed = _out(repo, "diff", "--name-only", upstream, "HEAD", "--",
                   ".github").splitlines()
    return [p for p in changed if p not in _ALLOWED_GITHUB_FILES]


def _stray_markers(repo: Path, upstream: str) -> list[str]:
    """Conflicted-looking text left anywhere the rebase touched.

    Scoped to the rebase diff (upstream..HEAD): a whole-tree grep would also
    read test fixtures and golden files that legitimately contain marker
    text, and would abort a valid rebase.
    """
    hits: list[str] = []
    for rel in _out(repo, "diff", "--name-only", upstream, "HEAD").splitlines():
        path = repo / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _markers_present(text):
            hits.append(rel)
    return hits[:20]


def _untracked(repo: Path) -> set[str]:
    return set(_out(repo, "ls-files", "--others", "--exclude-standard")
               .splitlines())


def _resolve_pin_conflicts(repo: Path, conflicts: list[str],
                           baseline_sha: str) -> list[str]:
    """Resolve `.github` pin conflicts to the baseline value, deterministically.

    The pins must keep the baseline's values no matter what the adapter does,
    so they are never delegated: a conflicted pin file is rewritten from the
    baseline commit and staged here.  Returns the files that were fixed.
    """
    fixed: list[str] = []
    for rel in list(conflicts):
        if rel not in PIN_FILES:
            continue
        text = _out(repo, "show", f"{baseline_sha}:{rel}")
        if not text:
            continue
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text if text.endswith("\n") else text + "\n",
                        encoding="utf-8")
        _git(repo, "add", "--", rel)
        fixed.append(rel)
    if fixed:
        ts_print("[baseline-rebase] pin conflict(s) resolved to the baseline "
                 f"value: {', '.join(fixed)}")
    return fixed


def _write(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n",
                    encoding="utf-8")
    return str(path)


def _default_adapter_call(inputs: dict[str, Any]) -> Any:
    from main2main_flow.scripts.agent.opencode_adapter import (
        run_opencode_adapter,
    )
    # Fresh session every round: the next round's conflicts are a different
    # file set, and the gate's fix rounds showed a poisoned long session is
    # never worth reusing (run 47376794639's 24 identical 400s).
    return run_opencode_adapter(inputs, session_id="")


def _adapter_inputs(repo: Path, round_dir: Path, conflicts: list[str],
                    baseline_sha: str, upstream_sha: str, merge_base: str,
                    baseline_pin: str, baseline_tag: str, round_no: int,
                    max_rounds: int, guard_problems: list[str]) -> dict:
    conflict_patch = _write(
        round_dir / BASELINE_REBASE_CONFLICT_PATCH, _out(repo, "diff"))
    baseline_patch = _write(
        round_dir / BASELINE_REBASE_BASELINE_PATCH,
        _out(repo, "diff", merge_base, baseline_sha, "--", *conflicts))
    upstream_patch = _write(
        round_dir / BASELINE_REBASE_UPSTREAM_PATCH,
        _out(repo, "diff", merge_base, upstream_sha, "--", *conflicts))
    commits = _write(
        round_dir / BASELINE_REBASE_UPSTREAM_COMMITS,
        _out(repo, "log", "--oneline", "--no-decorate",
             f"{merge_base}..{upstream_sha}"))
    guard_file = ""
    if guard_problems:
        guard_file = _write(round_dir / BASELINE_REBASE_GUARD_FILE,
                            "\n".join(guard_problems))
    error_logs = [conflict_patch, baseline_patch, upstream_patch, commits]
    if guard_file:
        error_logs.append(guard_file)
    error_logs.extend(str(repo / rel) for rel in conflicts)
    return {
        "role": "adapter-rebase",
        "mode": "rebase",
        "step_id": f"baseline-rebase-round-{round_no}",
        "step_dir": str(round_dir),
        "ascend_path": str(repo),
        "repo_path": str(repo),
        "conflict_files": "\n".join(conflicts),
        "conflict_patch": conflict_patch,
        "baseline_patch": baseline_patch,
        "upstream_patch": upstream_patch,
        "upstream_commits": commits,
        "baseline_sha": baseline_sha,
        "upstream_sha": upstream_sha,
        "pin_expected": json.dumps(
            {"vllm-main-verified": baseline_pin,
             "vllm-release-tag": baseline_tag}, ensure_ascii=False),
        "round": str(round_no),
        "max_rounds": str(max_rounds),
        "artifacts_dir": str(round_dir),
        "notes_file": str(round_dir / BASELINE_REBASE_NOTES_FILE),
        "error_logs": json.dumps(error_logs, ensure_ascii=False),
    }


def rebase_baseline(
    ascend_path: str | Path,
    *,
    upstream_sha: str = "",
    adapter_call: Callable[[dict[str, Any]], Any] | None = None,
    workspace_dir: str | Path | None = None,
    max_rounds: int | None = None,
    strict: bool | None = None,
    allow_ai: bool | None = None,
    max_minutes: int | None = None,
) -> RebaseResult:
    """Rebase the checked-out baseline onto *upstream_sha*.

    The working tree must already be checked out at the baseline commit (the
    workflow's ``Create working branch`` does ``git checkout -B`` at the
    baseline SHA).  On success HEAD is a rebased baseline commit; on failure
    the rebase is aborted and, unless strict, the branch is reset to
    ``upstream_sha`` so the run continues in fresh mode.
    """
    repo = Path(ascend_path)
    result = RebaseResult(
        strict=_env_flag("MAIN2MAIN_BASELINE_STRICT", "1") if strict is None
        else strict)
    strict = result.strict
    allow_ai = (_env_flag("MAIN2MAIN_BASELINE_REBASE_AI", "1")
                if allow_ai is None else allow_ai)
    max_rounds = (_env_int("MAIN2MAIN_BASELINE_REBASE_ROUNDS", 3)
                  if max_rounds is None else max_rounds)
    max_minutes = (_env_int("MAIN2MAIN_BASELINE_REBASE_MAX_MIN", 45)
                   if max_minutes is None else max_minutes)
    deadline = time.monotonic() + max_minutes * 60
    base_dir = Path(workspace_dir or WORKSPACE_DIR) / BASELINE_REBASE_DIR
    base_dir.mkdir(parents=True, exist_ok=True)
    result.artifacts_dir = str(base_dir)

    def finish() -> RebaseResult:
        result.resolved_pin, result.resolved_tag = _read_pin(repo)
        (base_dir / BASELINE_REBASE_RESULT_FILE).write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        return result

    def abort(fresh: bool) -> RebaseResult:
        # A guard failure can happen AFTER the rebase finished (the tree is
        # at the rebased commit, no rebase state left to abort).  In that case
        # put the branch back on the baseline commit first, so the caller
        # never keeps a tree the guards rejected.
        if _rebase_in_progress(repo):
            _git(repo, "rebase", "--abort")
        elif result.baseline_sha and _out(repo, "rev-parse", "HEAD") \
                != result.baseline_sha:
            _git(repo, "reset", "--hard", result.baseline_sha)
        if fresh:
            _git(repo, "reset", "--hard", upstream)
            # The run may continue in fresh mode; mode/detail still record why
            # the baseline was dropped, and _run_baseline_rebase logs it.
            result.use_fresh = True
            result.ok = True
        return finish()

    if not (repo / ".git").exists():
        result.mode, result.ok = "error", False
        result.detail = f"{repo} is not a git checkout"
        return finish()

    upstream = upstream_sha or _out(
        repo, "rev-parse", "--verify", "refs/remotes/upstream/main")
    if not upstream:
        result.mode, result.ok = "error", False
        result.detail = "no upstream SHA (pass MAIN2MAIN_BASELINE_REBASE_SHA)"
        return finish()

    head = _out(repo, "rev-parse", "HEAD")
    result.baseline_sha, result.upstream_sha = head, upstream
    result.baseline_pin, result.baseline_tag = _read_pin(repo)
    main_pin, _ = _read_pin(repo, upstream)

    if head == upstream or _is_ancestor(repo, upstream, head):
        result.mode = "noop"
        ts_print("[baseline-rebase] baseline is already based on "
                 f"{upstream[:12]} — nothing to replay")
        return finish()

    # Baseline built on a NEWER vLLM pin than main's: rebasing would downgrade
    # the pin, so the incremental state is not usable.  Fresh mode is correct.
    if (result.baseline_pin and main_pin
            and result.baseline_pin != main_pin
            and _is_ancestor(repo, main_pin, result.baseline_pin)):
        result.mode, result.use_fresh = "baseline_ahead", True
        result.detail = (f"baseline pin {result.baseline_pin[:12]} is newer "
                         f"than upstream pin {main_pin[:12]}")
        ts_print("[baseline-rebase] " + result.detail
                 + " — continuing in fresh mode")
        return abort(fresh=True)

    merge_base = _out(repo, "merge-base", head, upstream)
    ts_print(f"[baseline-rebase] replaying baseline {head[:12]} onto "
             f"upstream {upstream[:12]}")
    rb = _git(repo, "rebase", "--empty=drop", upstream)
    if rb.returncode == 0:
        return _finalise(repo, result, upstream, main_pin, finish, abort)

    if not _rebase_in_progress(repo):
        result.mode, result.ok = "error", False
        result.detail = (rb.stderr or rb.stdout or "git rebase failed").strip()
        ts_print(f"[baseline-rebase] rebase failed before any conflict: "
                 f"{result.detail[-500:]}")
        return finish()

    guard_problems: list[str] = []
    for round_no in range(1, max_rounds + 1):
        result.rounds = round_no
        if time.monotonic() > deadline:
            result.mode, result.ok = "timeout", False
            result.detail = f"adapter budget {max_minutes}min exhausted"
            ts_print(f"[baseline-rebase] {result.detail}")
            return abort(fresh=not strict)
        conflicts = _unmerged(repo)
        if conflicts:
            resolved = _resolve_pin_conflicts(repo, conflicts,
                                              result.baseline_sha)
            if resolved:
                conflicts = [c for c in conflicts if c not in resolved]
        if not conflicts:
            # Conflict-free stop (e.g. an empty commit the drop policy did not
            # cover): just continue without an adapter round.
            if _continue(repo):
                return _finalise(repo, result, upstream, main_pin, finish,
                                 abort)
            if _rebase_in_progress(repo):
                # A later commit of the baseline conflicted: handle it in the
                # next round instead of calling this a failure.
                continue
            result.mode, result.ok = "error", False
            result.detail = ("git rebase --continue failed without any "
                             "conflicted file")
            return abort(fresh=not strict)
        result.conflict_files = conflicts
        ts_print(f"[baseline-rebase] round {round_no}/{max_rounds}: "
                 f"{len(conflicts)} conflicted file(s): "
                 f"{', '.join(conflicts)}")
        if not allow_ai:
            result.mode, result.ok = "exhausted", False
            result.detail = "conflicts present and MAIN2MAIN_BASELINE_REBASE_AI=0"
            return abort(fresh=not strict)
        if adapter_call is None and not _adapter_available():
            result.mode, result.ok = "adapter_unavailable", False
            result.detail = "opencode adapter is not importable"
            return abort(fresh=not strict)

        round_dir = base_dir / f"round-{round_no}"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / BASELINE_REBASE_CONFLICT_FILE).write_text(
            "\n".join(conflicts) + "\n", encoding="utf-8")
        inputs = _adapter_inputs(
            repo, round_dir, conflicts, head, upstream, merge_base,
            result.baseline_pin, result.baseline_tag, round_no, max_rounds,
            guard_problems)
        call = adapter_call or _default_adapter_call
        result.adapter_calls += 1
        untracked_before = _untracked(repo)
        adapt = call(inputs)
        fatal = getattr(adapt, "fatal_reason", "") or ""
        if fatal:
            result.mode, result.ok = "adapter_unavailable", False
            result.detail = fatal
            ts_print(f"[baseline-rebase] adapter unavailable ({fatal}) — "
                     "aborting instead of burning the remaining rounds")
            return abort(fresh=not strict)

        guard_problems = _guard_conflict_edits(repo, conflicts)
        guard_problems += [
            f"{p}: edited but not conflicted — resolution must stay within "
            f"the conflicted files" for p in _changed_outside_conflicts(
                repo, conflicts)
        ]
        # A stray new file is not staged by the `git add -- <conflicts>`
        # below, but it would be picked up by the next step's `git add -A`.
        guard_problems += [
            f"{p}: new file created by the adapter (a rebase resolution "
            f"edits conflicted files only)" for p in
            sorted(_untracked(repo) - untracked_before)]
        if guard_problems:
            result.detail = "; ".join(guard_problems)
            ts_print(f"[baseline-rebase] round {round_no} rejected: "
                     f"{result.detail}")
            if round_no == max_rounds:
                result.mode, result.ok = "guard_failed", False
                return abort(fresh=not strict)
            continue

        _git(repo, "add", "--", *conflicts)
        if _continue(repo):
            return _finalise(repo, result, upstream, main_pin, finish, abort)
        if not _rebase_in_progress(repo):
            result.mode, result.ok = "error", False
            result.detail = "git rebase --continue failed (no rebase state left)"
            return abort(fresh=not strict)

    result.mode, result.ok = "exhausted", False
    result.detail = result.detail or (
        f"conflicts unresolved after {max_rounds} round(s)")
    ts_print(f"[baseline-rebase] {result.detail} — aborting the rebase"
             + ("" if strict else "; continuing in fresh mode"))
    return abort(fresh=not strict)


def _continue(repo: Path) -> bool:
    r = _git(repo, "-c", "core.editor=true", "rebase", "--continue")
    if r.returncode == 0:
        return True
    stderr = (r.stderr or r.stdout or "").strip()
    if stderr:
        ts_print("[baseline-rebase] rebase --continue: "
                 + stderr[-800:])
    return False


def _adapter_available() -> bool:
    try:
        from main2main_flow.scripts.agent import opencode_adapter  # noqa: F401
        return True
    except (SystemExit, ImportError, OSError):
        return False


def _finalise(repo: Path, result: RebaseResult, upstream: str,
              main_pin: str, finish: Callable[[], RebaseResult],
              abort: Callable[[bool], RebaseResult]) -> RebaseResult:
    """Verify the rebased tree, then accept it or abort deterministically."""
    head = _out(repo, "rev-parse", "HEAD")
    if head == upstream:
        # Every baseline change is already upstream: fresh planning is the
        # only meaningful mode left, but it is not a failure.
        result.mode, result.use_fresh = "fully_upstreamed", True
        result.detail = ("the rebase dropped every baseline commit — the "
                         "adaptation is already upstream")
        ts_print("[baseline-rebase] " + result.detail)
        return finish()

    result.resolved_pin, result.resolved_tag = _read_pin(repo)
    problems: list[str] = []
    if result.baseline_pin and result.resolved_pin != result.baseline_pin:
        problems.append(
            f"vllm-main-verified.commit changed from baseline "
            f"{result.baseline_pin[:12]} to {result.resolved_pin[:12]} "
            f"(upstream {main_pin[:12]}) — the rebase lost the baseline pin")
    if result.baseline_tag and result.resolved_tag != result.baseline_tag:
        problems.append(
            f"vllm-release-tag.commit changed from baseline "
            f"{result.baseline_tag} to {result.resolved_tag}")
    problems += [
        f".github/{p}: CI/config change resurrected by the rebase"
        for p in _github_surface_violations(repo, upstream)]
    problems += [f"stray conflict marker: {m}"
                 for m in _stray_markers(repo, upstream)]
    if not _is_ancestor(repo, upstream, head):
        problems.append(f"upstream {upstream[:12]} is not an ancestor of HEAD")

    if problems:
        result.mode, result.ok = "guard_failed", False
        result.detail = "; ".join(problems)
        ts_print("[baseline-rebase] GUARD FAILED: " + result.detail)
        return abort(fresh=not result.strict)

    result.mode = "clean" if result.adapter_calls == 0 else "adapter"
    result.ok = True
    ts_print(f"[baseline-rebase] baseline rebased onto {upstream[:12]} "
             f"({result.mode}, pin {result.resolved_pin[:12]}, "
             f"{len(result.conflict_files)} conflicted file(s), "
             f"{result.adapter_calls} adapter round(s))")
    return finish()
