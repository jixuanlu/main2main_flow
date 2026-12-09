"""Pre-CI verification for main2main steps.

Runs two mechanical checks before CI to catch common adaptation errors:
  1. Version string consistency: newly added vllm_version_is() calls use
     the correct release tag (scoped to current diff, not the whole repo).
  2. Temp file cleanliness: no intermediate files in the repository.

Design note:
    The version string check only examines lines ADDED in the current diff
    (git diff HEAD), not the entire repo. Previous main2main runs leave
    behind guards like vllm_version_is("0.20.2") that are correct for that
    version boundary. Scanning the full repo would flag all historical guards
    as mismatches whenever the release tag advances.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from main2main_flow.scripts.utils.utils import (FORMAT_TIMEOUT_RC,
                                                PRE_CI_FORMAT_AFTER_PATCH_FILE,
                                                PRE_CI_FORMAT_AUTOFIX_FILE,
                                                PRE_CI_FORMAT_BEFORE_PATCH_FILE,
                                                run_format_sh, run_git,
                                                pip_install_with_fallback,
                                                ts_print, WORKSPACE_DIR,
                                                EACH_STEP_SUMMARY_FILE,
                                                UPSTREAM_COMMITS_FILE)
from main2main_flow.scripts.utils.ut_check import (check_ut as _check_ut,
                                                   _numpy_drifted,
                                                   _triton_numpy_spec,
                                                   _venv_numpy_version)  # noqa: E402

_TEMP_PATTERNS = [
    ".log",
    ".patch",
    ".jsonl",
    "vllm_changes.md",
    "vllm_error_analyze.md",
    "round-ledger",
    "main2main-failure-summary",
    "ci-summary",
]

_VERSION_IS_RE = re.compile(r'vllm_version_is\(\s*["\']([^"\']+)["\']\s*\)')

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# test_schedule_body_matches_pinned_release_tag compares the copied
# BalanceScheduler.schedule() body against the pinned vLLM release tag, but
# vllm-ascend's copy deliberately tracks vllm MAIN (the drop-in replacement
# must match the installed scheduler) — the two diverge by design (the test's
# own docstring says so).  Upstream CI never executes this guard: vllm is
# installed from a wheel there, so `git show <tag>` is unreachable and the
# test skips.  main2main runs vllm as a git checkout WITH the tag fetched, so
# the test fires — and fails on BOTH batches, before any adaptation.
# Re-syncing the copy to the tag would revert upstream main's scheduler code,
# which is out of scope for main2main.  Excluded via -k (a no-op if upstream
# later renames/removes the test).


def _get_added_lines(repo: Path, base_ref: str | None = None) -> list[dict[str, str]]:
    """Get lines added in the working tree vs *base_ref*.

    Defaults to ``upstream/main`` so that incremental mode (rebase from
    baseline) catches all accumulated diffs, not just the current step's.
    Falls back to ``HEAD`` if upstream/main is unavailable.
    """
    if base_ref is None:
        try:
            run_git(repo, "merge-base", "HEAD", "upstream/main")
            base_ref = "upstream/main"
        except subprocess.CalledProcessError:
            base_ref = "HEAD"
    diff_output = run_git(repo, "diff", base_ref, "-U0")
    return _parse_added_lines(diff_output)


def _parse_added_lines(diff_output: str) -> list[dict[str, str]]:
    """Parse a ``-U0`` unified diff into its added lines.

    Every entry carries ``file``, ``line_no`` (new side), ``text`` and
    ``new_file`` (``"1"``/``"0"``).  "This file is brand new" exists only in
    the diff header (``new file mode`` / ``--- /dev/null``), and the
    maintainability check needs it to spot a newly added patch module —
    a file the adapter created on purpose, not a change to an existing one.
    """
    added: list[dict[str, str]] = []
    current_file = None
    current_line = 0
    pending_new = False
    is_new = False

    for line in diff_output.splitlines():
        if line.startswith("diff --git "):
            current_file = None
            pending_new = False
            is_new = False
        elif line.startswith("new file mode") or line.startswith("--- /dev/null"):
            pending_new = True
        elif line.startswith("+++ b/"):
            current_file = line[6:]
            is_new = pending_new
            pending_new = False
        elif line.startswith("@@ "):
            match = re.search(r'\+(\d+)', line)
            if match:
                current_line = int(match.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            if current_file:
                added.append({
                    "file": current_file,
                    "line_no": str(current_line),
                    "text": line[1:],
                    "new_file": "1" if is_new else "0",
                })
            current_line += 1
        elif not line.startswith("-"):
            current_line += 1

    return added


def _check_version_strings(added_lines: list[dict[str, str]], release_tag: str) -> dict:
    new_calls: list[dict[str, str]] = []
    mismatched: list[dict[str, str]] = []

    for entry in added_lines:
        text = entry["text"]
        if text.lstrip().startswith("#"):
            continue
        if "import " in text or "def " in text:
            continue
        match = _VERSION_IS_RE.search(text)
        if not match:
            continue
        version_used = match.group(1)
        call_info = {
            "file": entry["file"],
            "line": entry["line_no"],
            "version_used": version_used,
            "text": text.strip(),
        }
        new_calls.append(call_info)
        if version_used != release_tag:
            mismatched.append(call_info)

    return {
        "release_tag": release_tag,
        "new_calls_count": len(new_calls),
        "mismatched": mismatched,
    }


def _check_temp_files(repo: Path) -> dict:
    status_output = run_git(repo, "status", "--short")
    untracked_output = run_git(repo, "ls-files", "--others", "--exclude-standard")

    all_files: set[str] = set()
    for line in (status_output + untracked_output).strip().splitlines():
        filepath = line.strip().lstrip("MADRCU?! ").strip()
        if filepath:
            all_files.add(filepath)

    violations: list[str] = []
    for filepath in sorted(all_files):
        basename = Path(filepath).name
        for pattern in _TEMP_PATTERNS:
            if pattern in basename or basename.endswith(pattern):
                violations.append(filepath)
                break

    return {"violations": violations}


def _tracked_diff(repo: Path) -> str:
    """``git diff HEAD`` — the tracked working-tree changes (untracked excluded).

    Untracked files are deliberately out of scope here: the question this feeds
    is "did a hook rewrite a tracked file the adapter edited", and
    ``git diff HEAD`` is the same basis the flow hashes (minus the untracked
    halves, which no auto-fix hook touches).

    Decoded leniently on purpose: this runs on every attempt, and a non-UTF-8
    blob in the tree must not raise ``UnicodeDecodeError`` here (the shape
    that killed run 47524837508's gate).
    """
    r = subprocess.run(["git", "diff", "HEAD"], cwd=str(repo),
                       capture_output=True)
    return (r.stdout.decode("utf-8", "replace")
            if r.returncode == 0 else "")


def _split_diff_by_file(patch: str) -> dict[str, str]:
    """Split a unified diff into ``{repo-relative path: per-file diff}``."""
    files: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if current is not None:
                files[current] = "".join(buf)
            current = None
            head = line.split(" b/", 1)
            if len(head) == 2:
                current = head[1].strip()
            buf = [line]
        elif current is not None:
            buf.append(line)
    if current is not None:
        files[current] = "".join(buf)
    return files


def _hooks_that_modified_files(output: str) -> list[str]:
    """Hook ids pre-commit reported as having modified files.

    pre-commit prints ``- hook id: <id>`` followed by
    ``- files were modified by this hook``; that pair is the only place the
    culprit is named, and it is exactly what the adapter needs to know (a
    ``--fix`` hook, not a residual lint error).
    """
    hooks: list[str] = []
    last_hook = ""
    for line in output.splitlines():
        m = re.search(r"^-\s*hook id:\s*(\S+)", line.strip())
        if m:
            last_hook = m.group(1)
        elif "files were modified by this hook" in line and last_hook:
            if last_hook not in hooks:
                hooks.append(last_hook)
    return hooks


def _format_autofix_report(before: str, after: str, output: str,
                           artifact_dir: Path | None) -> dict:
    """Describe the tracked-file delta the format auto-fix hooks produced.

    Returns ``{"changed", "files", "hooks", "report", "before_patch",
    "after_patch"}``.  ``report``/``*_patch`` are paths inside
    *artifact_dir* and empty when nothing was written (no artifact dir, or a
    clean run).

    This exists because "format: OK (auto-fixed on first run)" is a PASS even
    though the tree was rewritten: mypy and UT then verify a tree the adapter
    never saw.  When the rewrite lands on the adapter's own hunks the fix is
    silently gone, and without this evidence the loop looks like the adapter
    failing to converge (which is how run 46925603949 wasted all 5 attempts on
    two identical mypy errors).
    """
    result: dict = {"changed": False, "files": [], "hooks": [],
                    "report": "", "before_patch": "", "after_patch": ""}
    before_files = _split_diff_by_file(before)
    after_files = _split_diff_by_file(after)
    changed = sorted(p for p in set(before_files) | set(after_files)
                     if before_files.get(p) != after_files.get(p))
    if not changed:
        return result
    result["changed"] = True
    result["files"] = changed
    result["hooks"] = _hooks_that_modified_files(output)
    if artifact_dir is None:
        return result

    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / PRE_CI_FORMAT_BEFORE_PATCH_FILE).write_text(
            before or "# (no tracked changes before format.sh)\n",
            encoding="utf-8")
        (artifact_dir / PRE_CI_FORMAT_AFTER_PATCH_FILE).write_text(
            after or "# (no tracked changes after format.sh)\n",
            encoding="utf-8")
        hooks = ", ".join(result["hooks"]) or "(hook id not reported)"
        lines = [
            "# format.sh REWROTE the working tree during pre_ci",
            "",
            "`format.sh ci` runs pre-commit with `--fix` hooks, so a green",
            "`format` check can still have CHANGED the tree the adapter",
            "produced. mypy and UT below verify the rewritten tree, not the",
            "adapter's tree — if a rewrite lands on the adapter's own hunks,",
            "the fix is silently gone and the next round looks like a",
            "no-progress retry.",
            "",
            f"Hooks that modified files: {hooks}",
            "",
            f"Files rewritten ({len(changed)}): "
            + ", ".join(f"`{p}`" for p in changed),
            "",
            "Full tree diff before/after: `"
            + PRE_CI_FORMAT_BEFORE_PATCH_FILE + "` / `"
            + PRE_CI_FORMAT_AFTER_PATCH_FILE + "`.",
            "",
            "Durable-fix rule: choose the shape BOTH checks accept. A",
            "`setattr(obj, \"CONST\", value)` used to dodge mypy is rewritten",
            "back to `obj.CONST = value` by ruff `B010` on every round — use",
            "`obj.__dict__[\"CONST\"] = value`, `ModuleType.__dict__.update(",
            "{\"CONST\": value})`, or a version-guarded branch instead.",
            "",
        ]
        for path in changed:
            lines.append(f"## {path} — as the adapter wrote it")
            lines.append("")
            lines.append("```diff")
            lines.extend((before_files.get(path) or
                          "# (file was not changed before format.sh)").splitlines()[:120])
            lines.append("```")
            lines.append("")
            lines.append(f"## {path} — after the fix hooks")
            lines.append("")
            lines.append("```diff")
            lines.extend((after_files.get(path) or
                          "# (file is back to HEAD after format.sh)").splitlines()[:120])
            lines.append("```")
            lines.append("")
        report = artifact_dir / PRE_CI_FORMAT_AUTOFIX_FILE
        report.write_text("\n".join(lines), encoding="utf-8")
    except OSError as exc:  # a summary must never kill the run
        ts_print(f"[pre_ci] format: WARNING could not write autofix "
                 f"evidence: {exc}")
        return result

    result["report"] = str(report)
    result["before_patch"] = str(
        artifact_dir / PRE_CI_FORMAT_BEFORE_PATCH_FILE)
    result["after_patch"] = str(
        artifact_dir / PRE_CI_FORMAT_AFTER_PATCH_FILE)
    return result


def _check_format(repo: Path, artifact_dir: Path | None = None) -> dict:
    """Run ``bash format.sh`` and detect real (non-auto-fixable) errors.

    Auto-fix hooks (ruff-format, ruff-check --fix) report "Failed" when they
    modify files — that's expected, not an error.  Environment-level failures
    (shellcheck not installed, Exec format error) are also ignored.

    Real errors come from hooks that CANNOT auto-fix: ruff E501/F821,
    codespell typos, typos, etc.

    Status is made TRUTHFUL by re-running format.sh after a failure: the
    pre-commit --fix hooks exit 1 after auto-fixing (they want a re-run to
    confirm), so a single exit != 0 is ambiguous.  Second run exit 0
    -> auto-fix-only, pass.  Second run still failing -> real residual
    errors; the FULL cleaned output is handed over (the output is only
    tens of lines — excerpting it lost the violation, run 33784514899).

    A pass is NOT "the tree is unchanged": the auto-fix hooks may have
    rewritten the adapter's own hunks (that is how ruff B010 undoes a
    `setattr`-based mypy workaround every round).  ``artifact_dir`` makes that
    delta auditable — see :func:`_format_autofix_report`.
    """
    fmt_script = repo / "format.sh"
    if not fmt_script.exists():
        ts_print("\n[pre_ci] format: SKIPPED — format.sh not found")
        return {"violations": [], "detail": "format.sh not found",
                "skipped": True}
    if not shutil.which("pre-commit"):
        ts_print("\n[pre_ci] format: SKIPPED — pre-commit not installed, all lint checks bypassed!")
        return {"violations": [], "detail": "pre-commit not installed",
                "skipped": True}

    before = _tracked_diff(repo)
    outputs: list[str] = []

    def _run_once(tag: str) -> tuple[int, str, str]:
        ts_print(f"\n[pre_ci] === format.sh output begin ({tag}) ===")
        # run_format_sh echoes the output live; only collect it here for
        # violation extraction and for the final completed-process record.
        rr = run_format_sh(repo)
        out = _ANSI_RE.sub("", (rr.stdout + "\n" + rr.stderr))
        outputs.append(out)
        if not out.strip():
            ts_print("(no output)")
        ts_print(f"[pre_ci] === format.sh output end (exit={rr.returncode}) ===")
        diff_after = subprocess.run(
            ["git", "diff", "--stat"], cwd=str(repo), capture_output=True,
        ).stdout.decode("utf-8", "replace").strip()
        if diff_after:
            ts_print(f"[pre_ci] format.sh modified files in working tree:\n{diff_after}")
        return rr.returncode, out, diff_after

    def _finish(result: dict) -> dict:
        autofix = _format_autofix_report(before, _tracked_diff(repo),
                                         "\n".join(outputs), artifact_dir)
        result["autofix"] = autofix
        if autofix["changed"]:
            hooks = (f" (fix hooks: {', '.join(autofix['hooks'])})"
                     if autofix["hooks"] else "")
            ts_print("\n[pre_ci] format: auto-fix REWROTE "
                     f"{len(autofix['files'])} tracked file(s) in the working "
                     f"tree{hooks}: {', '.join(autofix['files'][:6])}")
            ts_print("[pre_ci] format: mypy/UT below verify the REWRITTEN "
                     "tree — evidence: " + (
                         autofix["report"] or PRE_CI_FORMAT_AUTOFIX_FILE))
        return result

    rc, output, diff_after = _run_once("run 1")
    if rc == 0:
        ts_print("\n[pre_ci] format: OK")
        return _finish({"violations": [], "detail": "format.sh OK"})
    if rc == FORMAT_TIMEOUT_RC:
        # The hook cache / store lock is wedged, not the adapter's code.
        # A second run would hang for the same timeout again, so stop here
        # and hand the streamed log tail (which names the last hook) over.
        ts_print("\n[pre_ci] format: TIMED OUT — not retrying")
        violations = [ln for ln in output.splitlines() if ln.strip()]
        violations.append("format.sh timed out; see the last hook in the log")
        return _finish({"violations": violations,
                        "detail": "format.sh TIMED OUT (exit=124) — not retried"})
    # exit != 0: auto-fix hooks may have fixed files (they exit 1 to ask
    # for a re-run).  Re-run to separate "fixed, clean now" from "real
    # residual errors".
    rc2, output2, diff_after2 = _run_once("run 2 (post auto-fix confirm)")
    if rc2 == 0:
        ts_print("\n[pre_ci] format: OK (auto-fixed on the first run)")
        return _finish({"violations": [],
                        "detail": "format.sh OK (auto-fixed on first run)"})
    # Still failing after the auto-fix pass — real residual lint errors.
    # Hand over the FULL cleaned output: excerpting it is how an E402 was
    # lost (run 33784514899).  Prefix-normalized lines (::error::,
    # ##[error], ANSI) are stripped so the adapter sees clean violations.
    full = output if rc2 == rc and not diff_after2 else output2
    violations = [re.sub(r'^#{0,2}\[error\]\s*|^::error::\s*', '', ln)
                  for ln in full.splitlines() if ln.strip()]
    ts_print(f"\n[pre_ci] format: FAILED — {len(violations)} line(s) from "
             f"format.sh output (exit={rc2})")
    return _finish({"violations": violations,
                    "detail": f"format.sh FAILED (exit={rc2}) — residual lint errors "
                              f"after auto-fix pass; full output in violations"})



def _changed_test_py_files(repo: Path) -> list[str]:
    """tests/examples .py files changed since the adaptation base.

    Uses ``upstream/main`` when available (covers committed step changes +
    uncommitted gate-fix edits), falls back to ``HEAD`` (uncommitted only).
    """
    base = "upstream/main"
    r = subprocess.run(
        ["git", "rev-parse", "--verify", base],
        cwd=str(repo), capture_output=True, text=True)
    if r.returncode != 0:
        base = "HEAD"
    # --diff-filter=d drops deletions (the baseline tree may not carry every
    # file upstream/main has); the is_file() check drops paths that do not
    # exist in THIS working tree, so mypy is never handed a missing target
    # (it exits 2 "can't read file", which matches no error line).
    diff = subprocess.run(
        ["git", "diff", base, "--name-only", "--diff-filter=d", "--",
         "tests/", "examples/"],
        cwd=str(repo), capture_output=True)
    candidates = [f for f in diff.stdout.decode("utf-8", "replace").splitlines()
                  if f.endswith(".py") and f.startswith(("tests/", "examples/"))]
    present = [f for f in candidates if (repo / f).is_file()]
    dropped = len(candidates) - len(present)
    if dropped:
        ts_print(f"[pre_ci] mypy: ignoring {dropped} changed test file(s) "
                 f"missing from the worktree")
    return present


_MYPY_VENV_ENV = "MAIN2MAIN_MYPY_VENV"
_MYPY_VENV_MARKER = "m2m_meta.json"


def _mypy_base_dir() -> Path:
    """Home of the persistent mypy lint venv (mirrors ut_check's ut_venv)."""
    env = os.environ.get(_MYPY_VENV_ENV, "")
    return Path(env) if env else WORKSPACE_DIR / "mypy_venv"


def _ensure_mypy_venv(target_numpy_spec: str) -> tuple[Path | None, str]:
    """Create-or-reuse the persistent lint venv; return (venv_dir, venv_python).

    Mirrors ut_check's _ensure_ut_venv: the venv lives across pre_ci
    attempts and steps (the runner is ephemeral, so no end-of-run cleanup
    is needed).  Reuse requires bin/python to exist AND the numpy spec in
    the marker to match triton-ascend's current constraint AND the
    actually importable numpy to satisfy it — the marker can look healthy
    while the venv never owned its numpy (pip "already satisfied" behind
    --system-site-packages) and drifts with system upgrades, rebuilding
    instead of linting wrong (run 38220121641).  Any failure falls back
    to the system mypy (returns (None, "")).
    """
    venv_dir = _mypy_base_dir()
    venv_python = venv_dir / "bin" / "python"
    if venv_python.exists():
        reason = ""
        try:
            meta = json.loads((venv_dir / _MYPY_VENV_MARKER).read_text(
                encoding="utf-8"))
            if meta.get("numpy_spec") != target_numpy_spec:
                reason = (f"numpy spec mismatch ({meta.get('numpy_spec')!r} "
                          f"!= {target_numpy_spec!r})")
        except Exception:
            reason = "marker unreadable"
        if not reason and target_numpy_spec:
            # Probe the ACTUAL numpy, not just the marker: e2e's vllm
            # install upgraded system numpy 1.26.4 -> 2.3.5 mid-run and the
            # lint venv drifted with it for three rounds (38220121641).
            installed = _venv_numpy_version(venv_python)
            if _numpy_drifted(target_numpy_spec, installed):
                reason = (f"installed numpy {installed or 'MISSING'} "
                          f"violates numpy{target_numpy_spec}")
        if reason:
            ts_print(f"[pre_ci] mypy: persistent venv {reason} — recreating")
            shutil.rmtree(venv_dir, ignore_errors=True)
        else:
            ts_print(f"[pre_ci] mypy: reusing persistent venv at {venv_dir}")
            return venv_dir, str(venv_python)

    ts_print(f"[pre_ci] mypy: creating persistent lint venv at {venv_dir} "
             f"(numpy{target_numpy_spec} from triton-ascend, no vllm package)")
    try:
        venv_dir.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir),
             "--system-site-packages"],
            capture_output=True, text=True, timeout=180,
        )
        if r.returncode != 0:
            ts_print("[pre_ci] mypy: WARNING venv creation FAILED — "
                     "falling back to system mypy")
            return None, ""
        if target_numpy_spec:
            # A failed install silently leaves system numpy 2.x in the venv,
            # reproducing the false positives — treat it as no venv.
            # --ignore-installed: behind --system-site-packages a satisfying
            # system numpy turns this into a pip no-op ("already satisfied")
            # and the venv never owns its pin — the e2e vllm install then
            # upgrades system numpy out from under it (run 38220121641:
            # 1.26.4 -> 2.3.5 mid-run).  Forcing the wheel into the venv
            # makes the pin immune to system-side flips.
            try:
                r2 = pip_install_with_fallback(
                    venv_python,
                    ["--ignore-installed", f"numpy{target_numpy_spec}",
                     "--no-build-isolation"])
            except subprocess.TimeoutExpired:
                ts_print("[pre_ci] mypy: WARNING numpy install TIMED OUT — "
                         "falling back to system mypy")
                r2 = None
            if r2 is not None and r2.returncode != 0:
                ts_print(f"[pre_ci] mypy: WARNING numpy install FAILED "
                         f"({r2.stderr.strip()[:200]}) — falling back "
                         "to system mypy")
                return None, ""
            # pip exiting 0 is not proof the wheel landed in the venv;
            # the probe catches any remaining silent no-op.
            if _numpy_drifted(target_numpy_spec,
                              _venv_numpy_version(venv_python)):
                ts_print(f"[pre_ci] mypy: WARNING post-install numpy probe "
                         f"violates numpy{target_numpy_spec} — falling "
                         "back to system mypy")
                shutil.rmtree(venv_dir, ignore_errors=True)
                return None, ""
        (venv_dir / _MYPY_VENV_MARKER).write_text(
            json.dumps({"numpy_spec": target_numpy_spec}),
            encoding="utf-8")
        return venv_dir, str(venv_python)
    except subprocess.TimeoutExpired:
        ts_print("[pre_ci] mypy: WARNING venv creation TIMED OUT (180s) — "
                 "falling back to system mypy")
        return None, ""


_MYPY_CACHE_ROOT = (Path.home() / ".cache"
                    / f"main2main-mypy-a3-16-{platform.machine()}")


def _mypy_cache_key(repo: Path, vllm_root: str | Path | None,
                    numpy_spec: str = "") -> str | None:
    """Bucket key over the inputs mypy's own cache does NOT track.

    mypy 1.11.1 (the repo's pin) reuses green entries when its cache
    validity checks should have invalidated them:

    * removing a per-module ``ignore_missing_imports`` override from
      mypy.ini does not invalidate cached "module resolved" results (run
      38943025557's discarded adapter branch added one for
      ``vllm.transformers_utils.configs.glm5_next``; run 38996027002's
      gate then reused the green entry although the module was gone from
      the tree);
    * switching PYTHONPATH to a vllm tree where the imported module no
      longer exists does not invalidate them either.

    Partition the persistent cache by mypy.ini bytes, the vllm tree HEAD
    and the numpy constraint (installed numpy types leak into results).
    Returns None when an input is unreadable — callers must then run with
    ``--no-incremental``, never fall back to a shared directory.
    """
    if vllm_root is None:
        return None
    try:
        ini = (repo / "mypy.ini").read_bytes()
    except OSError:
        return None
    try:
        r = subprocess.run(["git", "-C", str(vllm_root), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    head = r.stdout.strip()
    if r.returncode != 0 or not head:
        return None
    digest = hashlib.sha256(ini + b"\0" + head.encode() + b"\0"
                            + numpy_spec.encode())
    return digest.hexdigest()[:12]


_MYPY_MISSING_FILE_RE = re.compile(r"can't read file '([^']+)'")


def _missing_mypy_paths(output: str) -> list[str]:
    """Paths mypy reported as unreadable from its fatal (exit 2) output.

    A missing target aborts the whole run with ``can't read file '...'``
    and no parseable error line, so a stale path (a test file deleted from
    the baseline tree) fails every python version without naming a real
    type error.
    """
    found: list[str] = []
    for match in _MYPY_MISSING_FILE_RE.finditer(output):
        path = match.group(1)
        if path not in found:
            found.append(path)
    return found


_BASE_MYPY_ISSUES_FILE = WORKSPACE_DIR / "base_mypy_issues.json"
_MYPY_ISSUE_RE = re.compile(r"^(.+\.py):(\d+):(?:\d+:)?\s*error:\s*(.*)$")


def _discard_base_snapshot(path: Path, label: str) -> None:
    """Remove a stale kickoff snapshot before deciding whether to re-record one."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        ts_print(f"[pre_ci] {label}: failed to remove stale snapshot "
                 f"{path}: {exc}")


def _base_mypy_baseline_enabled() -> bool:
    """MAIN2MAIN_BASE_MYPY_BASELINE=0 restores the strict (no-ratchet) gate."""
    return os.environ.get(
        "MAIN2MAIN_BASE_MYPY_BASELINE", "1").lower() not in (
            "0", "false", "no", "off")


def _mypy_issue_key(line: str) -> str:
    """Normalize one mypy error line to a line-number-free key.

    ``path|code|message`` (no line, no column): the adaptation shifts lines
    when it inserts code above an error, and a line-based key would silently
    un-exempt every pre-existing issue after the first edit.
    """
    m = _MYPY_ISSUE_RE.match(line.strip())
    if not m:
        return ""
    path, _line, msg = m.groups()
    code = ""
    cm = re.search(r"\[([a-z0-9-]+)\]\s*$", msg)
    if cm:
        code = cm.group(1)
        msg = msg[:cm.start()].rstrip()
    return f"{path}|{code}|{msg}"


def _load_base_mypy_issues() -> set[str]:
    if not _base_mypy_baseline_enabled():
        return set()
    try:
        record = json.loads(_BASE_MYPY_ISSUES_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return set(record.get("excluded", []))


def _check_mypy(repo: Path, vllm_path: str | Path | None = None,
                vllm_release_path: str | Path | None = None, *,
                fresh_cache: bool = False,
                targets: tuple[str, ...] | None = None,
                filter_sigs: tuple[str, ...] | None = None,
                python_versions: tuple[str, ...] | None = None,
                apply_baseline: bool = True) -> dict:
    """Run mypy with the same core command and environment as vllm-ascend's CI.

    Mirrors the CI pre-commit job's "Run mypy" step: for each python version
    in ``3.10/3.11/3.12`` (the matrix CI runs), runs::

        PYTHONPATH=<vllm_path> mypy --follow-imports skip --check-untyped-defs \\
            --python-version <X.Y> --exclude _cann_ops_custom/ \\
            vllm_ascend examples tests

    ``PYTHONPATH=<vllm_path>`` points mypy at vllm source (CI uses
    ``./vllm-empty`` at verified commit). ``--exclude _cann_ops_custom/``
    handles the build artifact dir that CI's lint image doesn't have.

    Dual-version validation: when ``vllm_release_path`` (a git worktree of
    the pinned release tag, e.g. v0.28.0) is given, the SAME sources are
    also type-checked against the release tree.  CI's pre-commit runs mypy
    on the main pin only, so release-only signature drift (a dataclass
    field required by the release base class but absent upstream) surfaces
    there as e2e TypeErrors — one extra mypy invocation catches it statically
    (PR #16296: missing ``max_seq_len_np`` killed 7 release-lane e2e jobs).
    The release pass runs at 3.10 only: it adds a different *tree*, not a
    different *grammar*; python-version-specific breakage is fully covered
    by the main pass's 3-version loop.

    Cache isolation: the persistent incremental cache is bucketed per
    (mypy.ini, vllm HEAD, numpy spec) so a verdict produced against one
    tree/config cannot leak into another (``_mypy_cache_key``).
    ``fresh_cache=True`` disables incremental reuse entirely — the
    push-time gate certifies the final diff, so it must not trust a cache
    written by an earlier round whose mypy.ini edit may have been
    discarded in between (PR 19089's false green).

    ``targets`` overrides the checked paths (default: ``vllm_ascend`` plus
    changed tests/examples).  With ``filter_sigs`` only output lines
    containing one of the given substrings count as violations and drive
    the result — used by the gate's full-tests import-resolution pass,
    where this runner's mock-pattern noise is expected but a missing
    ``vllm.*`` module is not.  ``python_versions`` overrides the main
    tree's version matrix.

    Returns all errors mypy reports across all python versions - no
    added-line filtering.  CI mypy is the source of truth; if it fails,
    the adaptation must be fixed.
    """
    mypy = shutil.which("mypy")
    if not mypy:
        return {"violations": [], "detail": "mypy not installed", "skipped": True}

    base_env = os.environ.copy()
    if vllm_path:
        vllm_abs = str(Path(vllm_path).resolve())
        existing = base_env.get("PYTHONPATH", "")
        base_env["PYTHONPATH"] = f"{vllm_abs}:{existing}" if existing else vllm_abs
        ts_print(f"\n[pre_ci] mypy: PYTHONPATH includes vllm source: {vllm_abs}")

    # CI's lint image runs mypy in a clean environment: no vllm package
    # installed (mypy uses PYTHONPATH for vllm source), numpy 1.26.4
    # (constrained by triton-ascend's metadata, installed WITHOUT --no-deps).
    #
    # main2main runner has vllm installed (target commit, for e2e) and numpy
    # 2.x (workflow installs triton-ascend with --no-deps, skipping the numpy
    # constraint).  This causes ~68 spurious mypy errors.
    #
    # Fix: run mypy inside a persistent venv with --system-site-packages
    # (inherits mypy, mypy.ini, triton-ascend, etc. from the system) holding
    # only the numpy version that triton-ascend constrains (dynamically read
    # from metadata, not hardcoded), and NO vllm (so mypy falls back to
    # PYTHONPATH).  This reproduces the CI lint image's mypy environment;
    # unlike the temp venv it replaces, it is built once and reused across
    # pre_ci attempts and steps (_ensure_mypy_venv).
    #
    # Verified: venv + numpy==1.26.4 + no vllm + PYTHONPATH=vllm source
    #   -> 0 errors (matches clean lint image exactly).
    target_numpy_spec = _triton_numpy_spec(label="mypy")

    if not target_numpy_spec:
        ts_print("[pre_ci] mypy: WARNING no triton-ascend numpy constraint found - "
                 "using system numpy (may report spurious [var-annotated] errors, "
                 "see known numpy 2.x issue)")

    # Persistent lint venv (created once, reused across attempts and steps).
    mypy_cmd = [mypy]  # default: use system mypy
    venv_python = ""
    if vllm_path and target_numpy_spec:
        _, venv_python = _ensure_mypy_venv(target_numpy_spec)
    if venv_python:
        # Re-report the actual numpy: _ensure_mypy_venv already probed it
        # and rebuilt on drift, so this stays visible in the log either
        # way and still warns if the rebuild itself failed.
        installed = _venv_numpy_version(venv_python) or "?"
        ts_print(f"[pre_ci] mypy: venv numpy installed: {installed} "
                 f"(expected spec numpy{target_numpy_spec})")
        # Check spec satisfaction - a compound spec like ">=1.26.4,<2.1"
        # may resolve to numpy 2.0.x which STILL triggers the spurious
        # [var-annotated] errors (2.x has stricter type stubs).  Warn on
        # any numpy 2.x regardless of spec satisfaction - the known-good
        # state verified in the lint image was numpy 1.26.4.
        if installed.startswith("2."):
            ts_print(f"[pre_ci] mypy: WARNING installed numpy {installed} is 2.x - "
                     f"results may contain spurious [var-annotated] errors "
                     f"(lint image uses numpy 1.26.4)")
        else:
            try:
                from packaging.specifiers import SpecifierSet
                if not SpecifierSet(target_numpy_spec).contains(installed):
                    ts_print(f"[pre_ci] mypy: WARNING installed numpy {installed} "
                             f"does NOT satisfy numpy{target_numpy_spec} - "
                             f"results may contain spurious [var-annotated] errors")
            except Exception:
                pass
        # venv inherits system-site-packages (mypy, mypy.ini, triton-ascend)
        # but vllm is NOT installed in venv (system vllm is shadowed by
        # venv's own site-packages which doesn't have it).
        # Use `python -m mypy` (mypy's console script may not exist in
        # venv/bin since it's inherited from system, not installed in venv).
        mypy_cmd = [venv_python, "-m", "mypy"]
        ts_print(f"[pre_ci] mypy: using venv mypy via {venv_python} -m mypy")

    # Persistent cache root, bucketed per tree by _mypy_cache_key: mypy's
    # own invalidation misses mypy.ini overrides and the identity of the
    # vllm tree behind PYTHONPATH (see the helper).  The push-time gate
    # passes fresh_cache=True: it certifies the final diff, so it must not
    # reuse a verdict produced by an earlier — possibly discarded — round
    # (PR 19089's false green).
    def _cache_env(env: dict[str, str], vllm_root: str | Path | None,
                   label: str) -> tuple[dict[str, str], bool]:
        """Return (env with this tree's cache bucket, incremental_ok)."""
        key = None if fresh_cache else _mypy_cache_key(
            repo, vllm_root, target_numpy_spec)
        if key is None:
            env.pop("MYPY_CACHE_DIR", None)
            why = ("fresh_cache" if fresh_cache
                   else "cache key unavailable (mypy.ini / vllm HEAD)")
            ts_print(f"[pre_ci] mypy [{label}]: incremental cache disabled "
                     f"({why}) -> --no-incremental")
            return env, False
        env["MYPY_CACHE_DIR"] = str(_MYPY_CACHE_ROOT / key)
        ts_print(f"[pre_ci] mypy [{label}]: cache dir "
                 f"{env['MYPY_CACHE_DIR']}")
        return env, True

    # Adapter-edited tests/examples files are type-checked individually:
    # full-repo tests/ mypy fails on mock-pattern noise in THIS runner's
    # environment (~336 errors on the cann runner; CI's lint image is
    # clean), but checking only vllm_ascend let adapter-edited
    # tests/e2e/conftest.py ship a type error that PR CI mypy caught
    # (PR #14135).  Diff against the adaptation base so both committed
    # step changes and uncommitted gate-fix edits are covered.  ``targets``
    # overrides the set entirely (gate-only full tests/examples audit).
    if targets is None:
        changed_extra = _changed_test_py_files(repo)
        if changed_extra:
            ts_print(f"[pre_ci] mypy: also checking {len(changed_extra)} "
                     f"changed tests/examples file(s)")
        check_targets = ["vllm_ascend", *changed_extra]
    else:
        check_targets = list(targets)

    # mypy aborts with exit 2 ("can't read file") when a *file* target is
    # missing, and that fatal output matches no error line — a stale path
    # would be reported as "FAILED but no parseable errors".  Drop only
    # missing .py targets; directories (vllm_ascend) pass through so a
    # missing tree still fails loudly instead of being silently skipped.
    existing_targets: list[str] = []
    missing_targets: list[str] = []
    for target in check_targets:
        p = Path(target)
        full = p if p.is_absolute() else repo / p
        if p.suffix == ".py" and not full.exists():
            missing_targets.append(target)
        else:
            existing_targets.append(target)
    if missing_targets:
        ts_print(f"[pre_ci] mypy: dropping {len(missing_targets)} missing "
                 f"target(s): {', '.join(missing_targets)}")
    check_targets = existing_targets
    if not check_targets:
        ts_print("\n[pre_ci] mypy: OK (no existing targets to check)")
        return {"violations": [], "detail": "mypy: no existing targets to check",
                "harness_error": False}

    all_violations: list[str] = []
    all_output: list[str] = []
    any_failed = False
    failed_units: list[str] = []
    matched: list[str] = []
    # Units that failed ONLY because mypy could not read a target (exit 2
    # fatal): no adapter edit can recover them, so the flow must not retry.
    fatal_units: set[str] = set()
    missing_paths: set[str] = set()
    real_filtered_issues = False
    env_noise_total = 0
    env_modules = _load_mypy_env_baseline()

    # Type-check against each vllm tree: the pinned main checkout plus,
    # when available, the release-tag worktree.  The release pass catches
    # call-site signature drift that the main-only pass cannot see (a
    # required release-only dataclass field reads as a normal keyword on
    # main).  No "diff looks version-sensitive" heuristic: the
    # max_seq_len_np class (PR #16296) is a plain call-site edit with no
    # vllm_version_is string anywhere near it.
    main_env, main_incremental = _cache_env(base_env, vllm_path or None,
                                            "main")
    main_vers = python_versions or ("3.10", "3.11", "3.12")
    trees: list[tuple[str, dict[str, str], tuple[str, ...], bool]] = [
        ("main", main_env, main_vers, main_incremental)]
    if vllm_release_path:
        release_abs = str(Path(vllm_release_path).resolve())
        release_env = base_env.copy()
        # Replace (not append) the vllm source in PYTHONPATH so mypy
        # resolves symbols against the release tree only.
        existing = base_env.get("PYTHONPATH", "")
        if vllm_path:
            vllm_abs = str(Path(vllm_path).resolve())
            existing = existing.replace(vllm_abs, "").strip(":")
        release_env["PYTHONPATH"] = (f"{release_abs}:{existing}"
                                     if existing else release_abs)
        release_label = f"release({Path(vllm_release_path).name})"
        release_env, release_incremental = _cache_env(
            release_env, vllm_release_path, release_label)
        trees.append((release_label, release_env, ("3.10",),
                      release_incremental))
        ts_print(f"[pre_ci] mypy: also checking against release tree: "
                 f"{release_abs}")

    for tree_label, tree_env, py_vers, incremental_ok in trees:
        for py_ver in py_vers:
            ts_print(f"[pre_ci] === mypy [{tree_label}] --python-version "
                     f"{py_ver} output begin ===")
            cmd = [*mypy_cmd, "--follow-imports", "skip",
                   "--check-untyped-defs", "--python-version", py_ver,
                   "--exclude", "_cann_ops_custom/"]
            if not incremental_ok:
                cmd.append("--no-incremental")
            unit = f"{tree_label}/{py_ver}"
            unit_targets = list(check_targets)
            r = subprocess.run(
                [*cmd, *unit_targets],
                cwd=str(repo), capture_output=True, text=True, env=tree_env,
            )
            output = r.stdout + "\n" + r.stderr
            # Exit 2 + "can't read file" is a fatal with no error line: drop
            # the named targets (they exist in neither tree of this pairing)
            # and retry the unit once so the real verdict still surfaces.
            if r.returncode == 2:
                missing = _missing_mypy_paths(output)
                if missing:
                    doomed = set(missing)
                    kept_targets = [t for t in unit_targets
                                    if t not in doomed
                                    and str(Path(t)) not in doomed]
                    if len(kept_targets) < len(unit_targets):
                        ts_print(f"[pre_ci] mypy [{unit}]: dropping "
                                 f"{len(unit_targets) - len(kept_targets)} "
                                 f"missing file(s) and retrying: "
                                 f"{', '.join(missing)}")
                        missing_paths.update(missing)
                        unit_targets = kept_targets
                        if not unit_targets:
                            ts_print(f"[pre_ci] mypy [{unit}]: all targets "
                                     f"missing from the worktree — skipping")
                            continue
                        r = subprocess.run(
                            [*cmd, *unit_targets],
                            cwd=str(repo), capture_output=True, text=True,
                            env=tree_env,
                        )
                        output = r.stdout + "\n" + r.stderr
            still_missing = _missing_mypy_paths(output)
            unit_fatal = r.returncode == 2 and bool(still_missing)
            if unit_fatal:
                # mypy stays fatal on unreadable files: adapter retries
                # cannot fix this unit (harness/env error).
                missing_paths.update(still_missing)
                fatal_units.add(unit)
            ts_print(output.strip())
            ts_print(f"[pre_ci] === mypy [{tree_label}] output end "
                     f"(py={py_ver}, exit={r.returncode}) ===")
            env_noise_total += sum(
                1 for ln in output.splitlines()
                if _is_env_noise_mypy_line(ln.strip(), env_modules))
            all_output.append(f"--- [{tree_label}] python {py_ver} "
                              f"(exit={r.returncode}) ---\n{output}")
            if filter_sigs is not None:
                # Whole-tree passes are expected to exit non-zero on this
                # runner (mock-pattern noise); only kept lines count.
                kept = [ln.strip() for ln in output.splitlines()
                        if ln.strip() and any(s in ln for s in filter_sigs)]
                matched.extend(kept)
                if kept:
                    real_filtered_issues = True
                hit = bool(kept)
                if not kept and r.returncode not in (0, 1):
                    # mypy 0 = clean, 1 = type errors (expected noise here),
                    # 2+ = fatal (unreadable config, crash).  Never record a
                    # fatal as clean just because no line matched.
                    matched.append(output.strip()[-2000:]
                                   or f"mypy exited {r.returncode}")
                    hit = True
            else:
                hit = r.returncode != 0
            if hit:
                any_failed = True
                failed_units.append(unit)

    if not any_failed:
        trees_ran = "main + release" if vllm_release_path else "main"
        vers = "/".join(main_vers)
        ts_print("\n[pre_ci] mypy: OK (all python versions clean on all trees)")
        return {"violations": [],
                "detail": f"mypy clean ({vers}, {trees_ran})"
                          + (f"; {env_noise_total} environment-shaped "
                             f"error(s) ignored" if env_noise_total else ""),
                "harness_error": False}

    if filter_sigs is not None:
        uniq: list[str] = []
        seen_filtered: set[str] = set()
        for line in matched:
            if _is_env_noise_mypy_line(line, env_modules):
                continue
            if line not in seen_filtered:
                seen_filtered.add(line)
                uniq.append(line)
        ts_print(f"\n[pre_ci] mypy: {len(uniq)} filtered issue(s) "
                 f"({', '.join(failed_units)})")
        for v in uniq[:20]:
            ts_print(f"  {v}")
        if len(uniq) > 20:
            ts_print(f"  ... and {len(uniq) - 20} more")
        harness_error = (bool(failed_units)
                         and all(u in fatal_units for u in failed_units)
                         and not real_filtered_issues)
        note = ""
        if harness_error:
            note = (f"; unrecoverable mypy fatal (can't read file: "
                    f"{', '.join(sorted(missing_paths))})")
            ts_print("[pre_ci] mypy: harness/env error — unrecoverable "
                     "mypy fatal (can't read file)")
        return {"violations": uniq,
                "detail": f"{len(uniq)} mypy issue(s) "
                          f"({', '.join(failed_units)}){note}"
                          + (f"; {env_noise_total} environment-shaped "
                             f"error(s) ignored" if env_noise_total and not uniq
                             else ""),
                "harness_error": harness_error}

    _MYPY_ERR_RE = re.compile(r"^(.+\.py):(\d+):(?:\d+:)?\s*error:")
    # Exempt issues already present on the pristine base tree (recorded at
    # kickoff by compute_base_mypy_issues).  A baseline that is not
    # upstream/main (experiment trees, accumulated sync commits) is checked
    # by _changed_test_py_files, so its inherited type errors would
    # otherwise fail every adaptation forever.
    baseline = _load_base_mypy_issues() if apply_baseline else set()
    seen: set[str] = set()
    ignored_keys: set[str] = set()
    env_ignored: list[str] = []
    for line in "\n".join(all_output).splitlines():
        stripped = line.strip()
        if _MYPY_ERR_RE.search(stripped):
            if _is_env_noise_mypy_line(stripped, env_modules):
                # The runner cannot see the module the way CI does (untyped
                # NPU extension / unbuilt C extension visible only here).
                # Report it, never block on it — CI's lint image resolves it.
                env_ignored.append(stripped)
                continue
            key = _mypy_issue_key(stripped)
            if key and key in baseline:
                ignored_keys.add(key)
                continue
            if stripped not in seen:
                seen.add(stripped)
                all_violations.append(stripped)
    ignored = len(ignored_keys)
    if env_ignored:
        ts_print(f"\n[pre_ci] mypy: {len(env_ignored)} environment-shaped "
                 f"error(s) ignored (missing stubs for untyped runtime "
                 f"modules; CI resolves them): "
                 f"{', '.join(sorted({ln.split(':', 1)[0] for ln in env_ignored}))}")

    env_note = (f"; {len(env_ignored)} environment-shaped error(s) ignored"
                if env_ignored else "")
    if all_violations:
        ts_print(f"\n[pre_ci] mypy: {len(all_violations)} unique issue(s):")
        for v in all_violations[:20]:
            ts_print(f"  {v}")
        if len(all_violations) > 20:
            ts_print(f"  ... and {len(all_violations) - 20} more (see pre_ci_check.json)")
        return {"violations": all_violations,
                "detail": f"{len(all_violations)} mypy issue(s) "
                          f"({', '.join(failed_units)}){env_note}",
                "harness_error": False}
    if ignored or env_ignored:
        if ignored:
            ts_print(f"\n[pre_ci] mypy: ignoring {ignored} pre-existing "
                     f"baseline issue(s)")
        if ignored:
            clean_detail = (f"mypy clean after ignoring {ignored} "
                            f"pre-existing baseline issue(s){env_note} "
                            f"({', '.join(failed_units)})")
        else:
            clean_detail = (f"mypy clean after ignoring {len(env_ignored)} "
                            f"environment-shaped error(s) "
                            f"({', '.join(failed_units)})")
        return {"violations": [], "detail": clean_detail,
                "harness_error": False}
    harness_error = (bool(failed_units)
                     and all(u in fatal_units for u in failed_units))
    note = ""
    if harness_error:
        note = (f"; unrecoverable mypy fatal (can't read file: "
                f"{', '.join(sorted(missing_paths))})")
    ts_print("\n[pre_ci] mypy: FAILED but no parseable error lines" + note)
    return {"violations": ["\n".join(all_output)[-2000:]],
            "detail": "mypy failed but no parseable errors "
                      f"({', '.join(failed_units)}){note}",
            "harness_error": harness_error}



def compute_base_mypy_issues(
        repo: Path, vllm_path: str | Path,
        vllm_release_path: str | Path | None = None) -> dict | None:
    """Snapshot the pristine base tree's mypy issue keys ONCE per run.

    Called by the flow at kickoff, before the adapter touches anything.
    ``_check_mypy`` type-checks every tests/examples file that
    ``_changed_test_py_files`` reports, i.e. the whole gap between the
    baseline tree and upstream/main — for a baseline that is not
    upstream/main (experiment trees, accumulated sync commits) that gap is
    hundreds of files carrying inherited errors the adaptation cannot own
    (run 46684620942: 914 issues in 97 tests/ut/ files, 922 already present
    on the first, unedited attempt).  mypy has no CI baseline exemption, so
    without this ratchet the gate can never pass on such a tree.

    Keys are ``path|code|message`` (no line numbers — the adaptation shifts
    lines).  Detection only; ``MAIN2MAIN_BASE_MYPY_BASELINE=0`` disables
    both recording and filtering.  Returns the written record, or None on
    any failure — a failed snapshot simply means no exemption.
    """
    if not _base_mypy_baseline_enabled():
        ts_print("[pre_ci] mypy: base-tree baseline disabled by env, skipping")
        return None
    # Never let a snapshot from an earlier run outlive the tree it measured.
    _discard_base_snapshot(_BASE_MYPY_ISSUES_FILE, "mypy")
    vllm_path = Path(vllm_path)
    if not (vllm_path / "vllm").exists():
        ts_print(f"[pre_ci] mypy: no vllm source at {vllm_path}, "
                 f"base-tree baseline skipped")
        return None
    try:
        r = subprocess.run(
            ["git", "diff", "upstream/main", "--name-only", "--",
             "tests/", "examples/"],
            cwd=str(repo), capture_output=True, text=True)
        if r.returncode == 0 and not r.stdout.strip():
            ts_print("[pre_ci] mypy: base tree matches upstream/main on "
                     "tests/examples — baseline snapshot unnecessary")
            return None
    except Exception:  # noqa: BLE001 — absence of the ref is not fatal
        pass
    ts_print("[pre_ci] mypy: snapshotting base-tree baseline ...")
    try:
        result = _check_mypy(repo, vllm_path, vllm_release_path,
                             apply_baseline=False)
    except Exception as exc:  # noqa: BLE001 — snapshot must never kill a run
        ts_print(f"[pre_ci] mypy: base-tree baseline snapshot failed: {exc}")
        return None
    keys = sorted({k for k in (_mypy_issue_key(v)
                               for v in result.get("violations", [])) if k})
    record = {
        "excluded": keys,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        _BASE_MYPY_ISSUES_FILE.write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        ts_print(f"[pre_ci] mypy: failed to write base-tree baseline: {exc}")
        return None
    ts_print(f"[pre_ci] mypy: base-tree baseline written "
             f"({len(keys)} issue(s)) -> {_BASE_MYPY_ISSUES_FILE}")
    return record


def _module_binding_names(src_file: Path) -> set[str]:
    """Top-level names a module defines/exports (AST-based, best-effort).

    Covers defs/classes/assignments/imports, including inside top-level
    ``if`` blocks (upstream defines symbols under version guards too —
    conservative: any branch defines the name, we count it).
    """
    if not src_file.exists():
        return set()
    try:
        tree = ast.parse(src_file.read_text(encoding="utf-8"))
    except Exception:
        return set()
    names: set[str] = set()

    def _collect(node: ast.AST) -> None:
        for sub in ast.iter_child_nodes(node):
            if isinstance(sub, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                names.add(sub.name)
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                names.add(sub.target.id)
            elif isinstance(sub, ast.Import):
                for a in sub.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(sub, ast.ImportFrom):
                for a in sub.names:
                    names.add(a.asname or a.name)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.asname or a.name)
        elif isinstance(node, ast.If):
            # upstream modules define names under top-level version guards
            for sub in node.body:
                _collect(sub)
    return names


# Main-lane base-tree known broken imports, recorded once per run while the
# ascend tree is still pristine (mirrors ut_check's base UT baseline).  The
# baseline tree carries pre-existing violations (e.g. an import of a symbol
# removed from the pinned release) that the harness cannot fix — it reverts
# every tests/e2e/ edit — so a diff-only check must exempt them.
_BASE_BROKEN_IMPORTS_FILE = WORKSPACE_DIR / "base_broken_imports.json"
_BASE_SNAPSHOT_FILES = (_BASE_MYPY_ISSUES_FILE, _BASE_BROKEN_IMPORTS_FILE)


def reset_base_snapshots() -> None:
    """Delete both kickoff snapshots so a run cannot inherit a stale one.

    MAIN2MAIN_WORKSPACE is outside the workflow's ``/tmp/main2main`` cleanup,
    so on a reused runner an exemption list recorded against a different tree
    (e.g. the experiment baseline) would otherwise survive into a production
    run and weaken the gate.
    """
    for path in _BASE_SNAPSHOT_FILES:
        _discard_base_snapshot(path, "base snapshot")


_MYPY_ENV_BASELINE_FILE = Path(__file__).parent / "mypy_env_baseline.json"
# mypy messages that mean "this runner cannot see the module the way CI does",
# not "the adaptation broke a type contract": the gate's lint venv inherits
# the NPU runtime via --system-site-packages, so untyped C extensions are
# visible here but absent from CI's lint image.
_MYPY_ENV_CODES = ("[import-untyped]", "[import-not-found]")
_MYPY_QUOTED_MODULE_RE = re.compile(r'"([\w.]+)"')


def _load_mypy_env_baseline() -> set[str]:
    """Modules whose untyped/missing-import mypy noise is environment-shaped."""
    if os.environ.get("MAIN2MAIN_MYPY_ENV_BASELINE", "1").lower() in (
            "0", "false", "no", "off"):
        return set()
    try:
        data = json.loads(
            _MYPY_ENV_BASELINE_FILE.read_text(encoding="utf-8"))
        return set(data.get("modules", []))
    except Exception:
        return set()


def _is_env_noise_mypy_line(line: str, modules: set[str]) -> bool:
    """True for an untyped/missing-import error naming a baselined module.

    Exact module match only — a ``vllm.*`` module disappearing is always a
    real break (the ``mypy-tests-imports`` audit exists for that).
    """
    if not modules or not any(code in line for code in _MYPY_ENV_CODES):
        return False
    return bool(set(_MYPY_QUOTED_MODULE_RE.findall(line)) & modules)


def _base_import_baseline_enabled() -> bool:
    """MAIN2MAIN_BASE_IMPORT_BASELINE=0 restores the old (unexempted) check."""
    return os.environ.get(
        "MAIN2MAIN_BASE_IMPORT_BASELINE", "1").lower() not in (
            "0", "false", "no", "off")


def _full_import_scan_enabled() -> bool:
    """Whole-tree import scan switch (default ON, ``..._FULL=0`` disables).

    The diff-only check cannot see the shape that broke run 47376794639: the
    target vllm commit DELETED ``...mamba.linear.minimax_linear_attn`` but
    ``vllm_ascend/ops/bailing_moe_linear_attn.py`` was unchanged, so the
    import never entered the added-line set.  Every no-op step therefore
    verified "nothing to check" and the deletion only surfaced as a UT
    collection crash in the push-time gate.  Scanning ``vllm_ascend/**`` for
    ``from vllm.X`` module existence is pure file I/O (seconds), so it runs
    by default on both the per-step checks and the gate.
    """
    return os.environ.get(
        "MAIN2MAIN_BROKEN_IMPORTS_FULL", "1").lower() not in (
            "0", "false", "no", "off")


def _all_vllm_import_lines(repo: Path) -> list[dict[str, str]]:
    """Every ``from vllm.X`` import line under ``vllm_ascend/``.

    Entries carry ``scan_only``: they are existence-checked only.  The
    per-line auto-fix (appending ``# type: ignore[import-not-found]`` to a
    guarded import) and the release-symbol check stay diff-only — touching
    or rejecting an UNMODIFIED file would add unrelated churn to a PR.
    """
    root = repo / "vllm_ascend"
    entries: list[dict[str, str]] = []
    if not root.is_dir():
        return entries
    for path in sorted(root.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(repo).as_posix()
        for lineno, raw in enumerate(text.splitlines(), 1):
            if raw.strip().startswith("from vllm."):
                entries.append({"file": rel, "line_no": str(lineno),
                                "text": raw, "scan_only": "1"})
    return entries


def _load_base_broken_imports() -> set[str]:
    """Pre-existing broken-import keys of this run's base tree.

    Written by :func:`compute_base_broken_imports` at kickoff.  A missing or
    corrupt record means "no baseline" — never an error.
    """
    if not _base_import_baseline_enabled():
        return set()
    try:
        data = json.loads(
            _BASE_BROKEN_IMPORTS_FILE.read_text(encoding="utf-8"))
        return set(data.get("excluded", []))
    except Exception:
        return set()


def _check_broken_imports(repo: Path, vllm_path: str | Path,
                          vllm_release_path: str | Path | None = None,
                          auto_fix: bool = True, *,
                          scan_all: bool = False,
                          apply_baseline: bool = True) -> dict:
    """Verify ``from vllm.X`` imports against the target vllm tree.

    1. Module must exist in the vllm tree (file or package dir).
    2. If the import is inside a ``vllm_version_is`` guard block, the line
       MUST carry ``# type: ignore[import-not-found]`` — mypy checks all
       static paths regardless of runtime guards.  No mypy needed here;
       this is a pure static check on the source text.
    3. If ``vllm_release_path`` (the pinned release worktree, e.g. v0.28.0)
       is given, every imported SYMBOL must also exist there — an unguarded
       module-level import of a main-only symbol (BatchReqState,
       cp_local_slot) crashes the whole release lane at import time
       (PRs #14517/#14580).  CI's pre-commit mypy resolves against the main
       tree only, so this is the only check that can see the class.

    ``scan_all`` also existence-checks every ``from vllm.X`` import under
    ``vllm_ascend/``, not just the added lines.  That is the ONLY way to see
    an upstream module deletion hit an unchanged ascend file (run
    47376794639: ``minimax_linear_attn`` vanished from vllm, the ops file
    still imported it, and 18 no-op steps each verified "no diff to check").
    Scan entries are existence-only (no auto-fix, no symbol audit) and are
    exempted through the same base-tree snapshot.

    ``apply_baseline=False`` returns raw keys — that is how
    :func:`compute_base_broken_imports` records the snapshot itself.

    Violations carry a stable key (``file|kind|module|symbol``, no line
    number — adaptation shifts lines) so the base-tree snapshot taken by
    :func:`compute_base_broken_imports` can exempt pre-existing ones.
    """
    vllm_src = Path(vllm_path) / "vllm"
    release_src = Path(vllm_release_path) / "vllm" if vllm_release_path else None
    entries = list(_get_added_lines(repo))
    if scan_all:
        entries += _all_vllm_import_lines(repo)
    violations: list[tuple[str, str]] = []
    _indent_cache: dict[str, set[int]] = {}

    def _indent_width(line: str) -> int:
        return len(line) - len(line.lstrip())

    def _guarded_lines(fname: str) -> set[int]:
        """Return the set of line numbers inside a vllm_version_is guard."""
        if fname in _indent_cache:
            return _indent_cache[fname]
        fp = repo / fname
        if not fp.exists():
            _indent_cache[fname] = set()
            return set()
        lines = fp.read_text(encoding="utf-8").splitlines()
        guarded: set[int] = set()
        guard_stack: list[int] = []  # indent depths of active guards
        for lineno, raw in enumerate(lines, 1):
            line = raw.strip()
            indent = _indent_width(raw)
            # Pop guards that have ended (same or lower indent than guard start)
            while guard_stack and indent <= guard_stack[-1]:
                guard_stack.pop()
            if line.startswith(("if vllm_version_is(", "if not vllm_version_is(")):
                guard_stack.append(indent)
            if guard_stack:
                guarded.add(lineno)
        _indent_cache[fname] = guarded
        return guarded

    for entry in entries:
        line = entry["text"].strip()
        if not line.startswith("from vllm."):
            continue
        scan_only = entry.get("scan_only") == "1"
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            continue
        mod = parts[1]
        if mod.startswith("vllm."):
            mod = mod[len("vllm."):]
        base = vllm_src / mod.replace(".", "/")
        exists = base.with_suffix(".py").exists() or (base / "__init__.py").exists()

        if not exists:
            hint = ""
            if "# type: ignore[import-not-found]" in line:
                # A silenced import is the WORST shape: mypy stays quiet and
                # the crash only happens at import time (the gate's UT
                # collection error).  Name it explicitly.
                hint = " (silenced by a type: ignore comment — still crashes " \
                       "at import time)"
            violations.append((
                f"{entry['file']}|module|{mod}|",
                f"{entry['file']}:{entry['line_no']}: module not found{hint} — {line}"))
            continue

        has_ignore = "# type: ignore[import-not-found]" in line
        if not scan_only and auto_fix and not has_ignore and \
                int(entry["line_no"]) in _guarded_lines(entry["file"]):
            # Auto-fix: append the comment to the import line in the source file.
            # This is a purely mechanical fix — no logic change, no reason to
            # force an adapter retry.
            fpath = repo / entry["file"]
            if fpath.exists():
                orig_lines = fpath.read_text(encoding="utf-8").splitlines()
                lineno = int(entry["line_no"]) - 1  # 0-based
                if 0 <= lineno < len(orig_lines):
                    orig_lines[lineno] = orig_lines[lineno].rstrip() + "  # type: ignore[import-not-found]"
                    fpath.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
                    ts_print(f"[pre_ci] broken_imports: auto-fixed {entry['file']}:{entry['line_no']} "
                             f"(added # type: ignore[import-not-found])")

        # Symbol-level check against the pinned release tree: an unguarded
        # module-level import of a main-only symbol crashes the whole lane
        # at import time (BatchReqState in #14517, cp_local_slot in #14580).
        # Diff-only: scan entries describe unchanged files, whose symbol
        # drift predates this adaptation (the release smoke owns it).
        if release_src is not None and not scan_only and not has_ignore and \
                int(entry["line_no"]) not in _guarded_lines(entry["file"]):
            if "import" in parts:
                idx = parts.index("import")
                symbols = [p.strip(",") for p in parts[idx + 1:]
                           if p.strip(",") and p.strip(",") != "*"]
                rel_mod_file = release_src / (mod.replace(".", "/") + ".py")
                rel_pkg_init = release_src / mod.replace(".", "/") / "__init__.py"
                release_names = (_module_binding_names(rel_mod_file)
                                 | _module_binding_names(rel_pkg_init))
                for sym in symbols:
                    if sym not in release_names:
                        violations.append((
                            f"{entry['file']}|symbol|{mod}|{sym}",
                            f"{entry['file']}:{entry['line_no']}: symbol '{sym}' "
                            f"not found in the pinned release vllm tree — "
                            f"unguarded import crashes it at import time ({line})"))

    # Exempt violations already present in the pristine base tree (recorded
    # at kickoff).  apply_baseline=False is the snapshot itself: raw keys only.
    baseline = _load_base_broken_imports() if apply_baseline else set()
    kept: list[str] = []
    keys: list[str] = []
    ignored = 0
    seen_keys: set[str] = set()
    for key, text in violations:
        if key in baseline:
            ignored += 1
            continue
        # scan_all also re-reads added lines from the whole tree: one bad
        # import must be reported once, not once per source.
        if key in seen_keys:
            continue
        seen_keys.add(key)
        keys.append(key)
        kept.append(text)
    detail = ""
    if ignored:
        ts_print(f"[pre_ci] broken_imports: ignoring {ignored} pre-existing "
                 f"baseline violation(s)")
        detail = f"{ignored} pre-existing baseline violation(s) ignored"
    return {"violations": kept, "keys": keys, "ignored": ignored,
            "detail": detail}


def compute_base_broken_imports(
        repo: Path, vllm_path: str | Path,
        vllm_release_path: str | Path | None = None) -> dict | None:
    """Snapshot the pristine base tree's broken-import keys ONCE per run.

    Called by the flow at kickoff, before the adapter touches anything:
    violations already present in the base pairing are not the adaptation's
    fault, and the harness reverts every tests/e2e/ edit, so they can never
    be fixed here (run: step 1 burned all 5 pre_ci attempts on a
    ``KVCacheGroup`` import that predates the adaptation).

    Detection only (``auto_fix=False``) — the snapshot must not mutate the
    working tree.  Returns the written record, or None on any failure; a
    failed snapshot simply means no exemption.  ``MAIN2MAIN_BASE_IMPORT_
    BASELINE=0`` disables both recording and filtering.
    """
    if not _base_import_baseline_enabled():
        ts_print("[pre_ci] broken_imports: base-tree baseline disabled by "
                 "env, skipping")
        return None
    # Never let a snapshot from an earlier run outlive the tree it measured.
    _discard_base_snapshot(_BASE_BROKEN_IMPORTS_FILE, "broken_imports")
    vllm_path = Path(vllm_path)
    if not (vllm_path / "vllm").exists():
        ts_print(f"[pre_ci] broken_imports: no vllm source at {vllm_path}, "
                 f"base-tree baseline skipped")
        return None
    ts_print("[pre_ci] broken_imports: snapshotting base-tree baseline ...")
    try:
        result = _check_broken_imports(repo, vllm_path, vllm_release_path,
                                       auto_fix=False, apply_baseline=False,
                                       scan_all=_full_import_scan_enabled())
    except Exception as exc:  # noqa: BLE001 — snapshot must never kill a run
        ts_print(f"[pre_ci] broken_imports: base-tree baseline snapshot "
                 f"failed: {exc}")
        return None
    keys = sorted(set(result.get("keys", [])))
    record = {
        "excluded": keys,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        _BASE_BROKEN_IMPORTS_FILE.write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        ts_print(f"[pre_ci] broken_imports: failed to write base-tree "
                 f"baseline: {exc}")
        return None
    ts_print(f"[pre_ci] broken_imports: base-tree baseline written "
             f"({len(keys)} violation(s)) -> {_BASE_BROKEN_IMPORTS_FILE}")
    return record


_NEW_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)")
_NEW_SELF_STATE_RE = re.compile(r"^\s*self\.(\w+)\s*(?::[^=]+)?=(?!=)")
_CAPABILITY_PROBE_RE = re.compile(
    r"\b(?:importlib\.util\.)?find_spec\s*\(|\bhasattr\s*\(")
# `a, b, c = <expr>[:3]` — unpacking a fixed-length slice swallows a field
# that upstream main added (PR #20156's `draft_split[:3]`).
_ARITY_SLICE_RE = re.compile(
    r"^\s*[\w\s,.\[\]]+,[\w\s,.\[\]]+=\s*[\w.\[\]()'\" ]+\[\s*:\s*\d+\s*\]\s*$")
# A new configuration key in `vllm_ascend/envs.py` (or an `os.getenv` read of
# one elsewhere) — a user-visible switch added to bridge a version or to make
# a container-specific failure go away (PR #20223's
# `VLLM_ASCEND_INDEX_SCORE_IMPL`).
_NEW_ENV_KEY_RE = re.compile(r'^\s*"VLLM_ASCEND_[A-Z0-9_]+"\s*:')
_NEW_ENV_READ_RE = re.compile(r'os\.getenv\(\s*["\']VLLM_ASCEND_')
# A new module registration inside `vllm_ascend/patch/**`.
_PATCH_ENTRY_RE = re.compile(r'^\s*["\']vllm_ascend\.patch\.[\w.]+["\']')
_PATCH_PREFIX = "vllm_ascend/patch/"
# The exception channel for rules 7/8: a marker comment with a concrete
# reason, on the line above the shape (or at the top of a new file).
_JUSTIFY_RE = re.compile(r"main2main-justification\s*:\s*(\S.*)$")


def _check_maintainability(added_lines: list[dict[str, str]]) -> dict:
    """ADVISORY shape check for mainline continuity (never blocks).

    The mechanical half of the "guard first, don't abstract" policy: the
    mechanical checks cannot decide whether a helper is justified, but the
    REJECTED shapes are syntactically visible.  Per file, the added lines
    are flagged when

    - a new ``def`` / new ``self.x =`` appears and the same file's added
      lines contain no ``vllm_version_is(...)`` (a compat-only helper or
      mirrored upstream state — PR #20156's ``_add_cached_input_id`` and
      ``request_hash_refs``), or
    - a capability probe (``find_spec`` / ``hasattr``) is used as a version
      boundary, or
    - a tuple unpack takes a fixed slice (``a, b, c = f(x)[:3]``), which
      hides an added upstream field from mypy and the release lane, or
    - a new ``VLLM_ASCEND_*`` environment variable is added — a key in
      ``vllm_ascend/envs.py`` or an ``os.getenv("VLLM_ASCEND_...")`` read —
      which is configuration surface, not adaptation surface, or
    - a file is added under ``vllm_ascend/patch/**`` (``new_patch_file``) or
      a new patch module is registered in a patch ``__init__``
      (``new_patch_entry``); extending an existing patch module is never
      flagged.

    A ``# main2main-justification: <reason>`` marker on the offending line,
    the two lines above it, or among the first five lines of a newly added
    file suppresses the env/patch advisories: the adapter has declared WHY
    the shape is unavoidable, and adapter-qa / the gate judge the reason.

    Returns ``{"violations": [], "advisories": [...], "detail": str}``.
    ``violations`` is always empty by design: this check reports, it does
    not fail the step — a functionally correct adaptation must not be
    blocked by shape (adapter-qa and the gate review own the verdict).
    """
    by_file: dict[str, list[dict[str, str]]] = {}
    for entry in added_lines:
        by_file.setdefault(entry["file"], []).append(entry)

    def _is_new_file(entries: list[dict[str, str]]) -> bool:
        return any(str(e.get("new_file", "0")) == "1" for e in entries)

    justified: dict[str, set[int]] = {}
    header_justified: set[str] = set()
    for fname, entries in by_file.items():
        marks = {int(e["line_no"]) for e in entries
                 if _JUSTIFY_RE.search(e["text"])}
        # A marker covers itself and the two added lines below it.
        justified[fname] = marks | {n + 1 for n in marks} | {n + 2 for n in marks}
        if _is_new_file(entries) and \
                any(_JUSTIFY_RE.search(e["text"]) for e in entries[:5]):
            header_justified.add(fname)

    advisories: list[dict[str, str]] = []
    for file_name, entries in sorted(by_file.items()):
        if not file_name.endswith(".py"):
            continue
        guarded = any("vllm_version_is(" in e["text"] for e in entries)
        if file_name.startswith(_PATCH_PREFIX) and _is_new_file(entries) \
                and file_name not in header_justified:
            advisories.append({
                "file": file_name,
                "line": entries[0]["line_no"],
                "rule": "new_patch_file",
                "text": entries[0]["text"].strip()[:160],
                "hint": ("a brand-new patch module — extend an existing "
                         "vllm_ascend/patch/** module with a vllm_version_is "
                         "branch instead (or add a `# main2main-justification:` "
                         "line at the top explaining why it is unavoidable)"),
            })
        for entry in entries:
            text = entry["text"]
            if text.lstrip().startswith("#"):
                continue
            rule = hint = ""
            marker_here = _JUSTIFY_RE.search(text) is not None
            if (_NEW_ENV_KEY_RE.match(text) or _NEW_ENV_READ_RE.search(text)) \
                    and not marker_here:
                rule = "new_env_var"
                hint = ("new VLLM_ASCEND_* environment variable / os.getenv "
                        "read — envs.py is configuration surface, not an "
                        "adaptation surface (a version difference is a "
                        "vllm_version_is branch). Ignore if the variable "
                        "already existed before this diff.")
            elif _PATCH_ENTRY_RE.match(text) and \
                    file_name.startswith(_PATCH_PREFIX) and not marker_here:
                rule = "new_patch_entry"
                hint = ("new patch-module registration — do not introduce "
                        "another patch module for a version difference")
            elif _CAPABILITY_PROBE_RE.search(text):
                rule = "capability_probe"
                hint = ("find_spec/hasattr is not a version check — guard the "
                        "contract with vllm_version_is at the call site")
            elif _ARITY_SLICE_RE.match(text):
                rule = "arity_slice"
                hint = ("unpack per version branch instead of slicing a "
                        "tuple whose arity differs across vllm versions")
            elif not guarded:
                m_def = _NEW_DEF_RE.match(text)
                m_state = _NEW_SELF_STATE_RE.match(text)
                if m_def:
                    rule = "new_def"
                    hint = (f"new definition '{m_def.group(1)}' with no version "
                            f"guard in this file — can it be one guarded "
                            f"branch instead of a compat helper?")
                elif m_state:
                    rule = "new_state"
                    hint = (f"new state attribute '{m_state.group(1)}' with no "
                            f"version guard in this file — upstream-main "
                            f"bookkeeping must not be mirrored onto both trees")
            if not rule:
                continue
            if rule in ("new_env_var", "new_patch_entry") and \
                    int(entry["line_no"]) in justified.get(file_name, set()):
                continue
            advisories.append({
                "file": file_name,
                "line": entry["line_no"],
                "rule": rule,
                "text": text.strip()[:160],
                "hint": hint,
            })

    if not advisories:
        detail = "no maintainability smells in added lines"
    else:
        detail = (f"{len(advisories)} maintainability advisory(ies) — "
                  f"non-blocking; see the adapter's guard-first rules")
        for adv in advisories[:12]:
            ts_print(f"[pre_ci][maintainability] {adv['file']}:{adv['line']}: "
                     f"{adv['rule']} — {adv['hint']}")
    return {"violations": [], "advisories": advisories, "detail": detail}


# ---------------------------------------------------------------------------
# torch import probe
#
# Version-agnostic by design: no hard-coded "2.11/2.14" table to maintain.
# The probe asks the environment itself — can it import what the upstream
# vllm code imports?  If a pin bump breaks an import (e.g. torch._opaque_base
# that only some builds ship), this fails in seconds instead of surfacing
# after a 40-minute e2e run, and the broken pins are recorded so the same
# version is not retried within the run.
# ---------------------------------------------------------------------------
_PROBE_MODULES = ("torch", "torch_npu")

_PIN_RE = re.compile(
    r"^\s*(torch|torch-npu|torchvision|torchaudio)\s*==\s*([0-9][^\s#]*)",
    re.MULTILINE,
)

_PIN_BLACKLIST_FILE = "torch_pin_blacklist.json"


def _probe_python() -> str:
    """Interpreter used for the import probe.

    ``MAIN2MAIN_PROBE_PYTHON`` overrides (e2e may run in a different venv);
    otherwise the interpreter running this check is used — in CI both pre-CI
    and e2e share the same system python (UV_SYSTEM_PYTHON=1).
    """
    return os.environ.get("MAIN2MAIN_PROBE_PYTHON") or sys.executable


def _torch_import_probe(vllm_path: str | Path | None = None) -> dict:
    """Import torch / torch_npu (and upstream torch_utils) in a subprocess."""
    mods = list(_PROBE_MODULES)
    if vllm_path:
        mods.append("vllm.utils.torch_utils")
    script = (
        "import importlib\n"
        f"for m in {mods!r}:\n"
        "    importlib.import_module(m)\n"
        "print('probe-ok')\n"
    )
    try:
        proc = subprocess.run(
            [_probe_python(), "-c", script],
            capture_output=True, text=True, timeout=180,
            env={**os.environ, "PYTHONWARNINGS": "ignore"},
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "import probe timed out after 180s"}
    except OSError as exc:
        return {"ok": False, "error": f"import probe could not start: {exc}"}
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        return {"ok": False, "error": "\n".join(tail)}
    return {"ok": True, "error": ""}


def _read_pins(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _PIN_RE.finditer(text)}


def _pin_blacklist_path() -> Path:
    return WORKSPACE_DIR / _PIN_BLACKLIST_FILE


def _load_pin_blacklist() -> dict[str, list[str]]:
    """Versions whose import probe already failed in THIS run.

    Scoped to the run via WORKSPACE_DIR (rmtree'd between runs), so a
    version blacklisted today does not block a future run once the image or
    torch-npu catches up.
    """
    try:
        data = json.loads(_pin_blacklist_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: list(v) for k, v in data.items() if isinstance(v, list)}


def _record_pin_blacklist(pins: dict[str, str]) -> None:
    data = _load_pin_blacklist()
    for pkg, ver in pins.items():
        data.setdefault(pkg, [])
        if ver not in data[pkg]:
            data[pkg].append(ver)
    try:
        _pin_blacklist_path().write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        ts_print(f"[pre_ci] could not persist pin blacklist: {exc}")


def _check_torch_import_health(repo: Path,
                               vllm_path: str | Path | None = None) -> dict:
    """Fail when the environment cannot import what upstream vllm imports.

    Skipped when there is no upstream vllm tree to probe (static-only runs and
    unit tests), or when explicitly disabled via
    ``MAIN2MAIN_SKIP_IMPORT_PROBE=1``.
    """
    if os.environ.get("MAIN2MAIN_SKIP_IMPORT_PROBE") == "1":
        return {"passed": True, "detail": "import probe disabled by env",
                "violations": []}
    if not vllm_path or not Path(vllm_path).exists():
        return {"passed": True, "detail": "import probe skipped (no vllm tree)",
                "violations": []}

    probe = _torch_import_probe(vllm_path)
    if probe["ok"]:
        return {"passed": True, "detail": "torch/torch_npu/vllm imports OK",
                "violations": []}

    cur_pins: dict[str, str] = {}
    for name in ("requirements.txt", "pyproject.toml"):
        try:
            cur_pins.update(_read_pins((repo / name).read_text(encoding="utf-8")))
        except OSError:
            continue
    _record_pin_blacklist(cur_pins)
    return {
        "passed": False,
        "detail": ("import probe failed on the current environment; "
                   "current torch pins recorded as unusable for this run"),
        "violations": [probe["error"]],
        "pins": cur_pins,
    }


_DISPOSITION_HEADING = "upstream commit dispositions"
_DISPOSITION_ENTRY = re.compile(r"^\s*[-*]\s*\[?`?([0-9a-f]{7,40})`?", re.IGNORECASE)
_RUNTIME_TAG = re.compile(r"\[runtime\]", re.IGNORECASE)


def _disposition_section(text: str) -> tuple[str, bool]:
    """Return the dispositions section body, and whether its heading exists."""
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith("#") and \
                line.lstrip("#").strip().lower() == _DISPOSITION_HEADING:
            start = index + 1
            break
    if start is None:
        return text, False
    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return "\n".join(lines[start:end]), True


def _disposition_entries(body: str) -> dict[str, bool]:
    """Map each sha8 to whether its line carries any reason text."""
    entries: dict[str, bool] = {}
    for line in body.splitlines():
        match = _DISPOSITION_ENTRY.match(line)
        if not match:
            continue
        rest = line[match.end():].strip(" \t-:—–`|")
        sha = match.group(1)[:8]
        entries[sha] = entries.get(sha, False) or bool(rest)
    return entries


def _check_commit_dispositions(step_dir: str | Path | None) -> dict:
    """Every [runtime] upstream commit must be accounted for, loosely.

    Only two things fail: a commit that never appears, and a line whose reason
    is empty.  Wording, ordering, verdict vocabulary and source references are
    deliberately unchecked -- judging those belongs to adapter-qa and e2e.

    A missing ``## Upstream commit dispositions`` heading is tolerated when
    every commit still has a non-empty line somewhere in the summary, so a
    formatting slip alone never burns a fix round.
    """
    if step_dir is None:
        return {"skipped": True, "detail": "no step directory", "violations": []}
    step = Path(step_dir)
    commits_file = step / UPSTREAM_COMMITS_FILE
    if not commits_file.exists():
        return {"skipped": True, "detail": "no upstream commit list for this step",
                "violations": []}

    runtime: list[str] = []
    commit_text = commits_file.read_text(encoding="utf-8")
    if not any(_DISPOSITION_ENTRY.match(line) for line in commit_text.splitlines()):
        # A placeholder or restored state without a real commit list proves
        # nothing; report it as skipped rather than as a clean pass.
        return {"skipped": True, "detail": "upstream commit list is empty",
                "violations": []}
    for line in commit_text.splitlines():
        if not _RUNTIME_TAG.search(line):
            continue
        match = _DISPOSITION_ENTRY.match(line)
        if match:
            runtime.append(match.group(1)[:8])

    if not runtime:
        return {"skipped": False, "passed": True, "detail": "no [runtime] commits",
                "violations": []}

    summary_file = step / EACH_STEP_SUMMARY_FILE
    if not summary_file.exists():
        return {"skipped": False, "passed": False,
                "detail": f"{EACH_STEP_SUMMARY_FILE} missing — add '## Upstream "
                          f"commit dispositions' with one line per [runtime] commit",
                "violations": [f"{sha} — no disposition" for sha in runtime]}

    body, headed = _disposition_section(summary_file.read_text(encoding="utf-8"))
    written = _disposition_entries(body)
    missing = [sha for sha in runtime if sha not in written]
    empty = [sha for sha in runtime if written.get(sha) is False]

    if missing or empty:
        return {
            "skipped": False,
            "passed": False,
            "detail": (
                f"{len(missing)} [runtime] commit(s) without disposition and "
                f"{len(empty)} with an empty reason — add one line per commit "
                f"under '## Upstream commit dispositions': - <sha8> — <reason>"
            ),
            "violations": [f"{sha} — no disposition" for sha in missing]
                          + [f"{sha} — empty reason" for sha in empty],
        }

    detail = f"{len(runtime)} [runtime] commit(s) accounted for"
    if not headed:
        detail += " (heading missing; entries found elsewhere)"
    return {"skipped": False, "passed": True, "detail": detail, "violations": []}


def run_check(ascend_path: str | Path, release_tag: str,
              vllm_path: str | Path | None = None,
              vllm_release_path: str | Path | None = None,
              artifact_dir: str | Path | None = None,
              statics: bool = True) -> dict:
    """Run pre-CI checks on the vllm-ascend working tree.

    Returns a dict with 'all_passed' (bool) and 'checks' (list of check results).
    If `vllm_path` is provided, also verifies that every ``from vllm.X``
    import under ``vllm_ascend/`` references a module that actually exists
    (whole-tree scan, not just the added lines: run 47376794639's deletion
    landed on an unchanged file), and (with ``statics=True``) runs the mypy
    + CPU-UT gates (main vllm version).  If `vllm_release_path` is also
    provided, mypy runs a second pass against the release tree and imported
    SYMBOLS must exist there too (unguarded main-only imports crash the
    release lane).

    ``statics=False`` defers mypy + CPU-UT to the final quality gate and
    records them as ``skipped`` (never failing) with a detail pointing at
    the gate.  Every attempt used to pay a full 27k-test CPU batch plus
    three mypy versions (~10-12 min), and a step that needed 19 attempts
    burned ~3.5 h of CPU time that proved nothing the gate would not have
    proven once: run 47029546736 spent 4h51m wall clock for 21.7 min of
    real e2e.  The per-attempt checks that stay are the cheap, local ones
    (version strings, temp files, broken imports, format, maintainability),
    plus the release-lane ``release_lane``/import entries.

    `artifact_dir` (the step directory) is where the format check writes its
    before/after tree patches when an auto-fix hook rewrote the working tree;
    pass it whenever the caller can persist evidence (the flow always can).
    """
    repo = Path(ascend_path)

    try:
        added_lines = _get_added_lines(repo)
        versions = _check_version_strings(added_lines, release_tag)
        temps = _check_temp_files(repo)
        imports = (_check_broken_imports(
            repo, vllm_path, vllm_release_path,
            scan_all=_full_import_scan_enabled())
            if vllm_path else {"violations": []})
    except subprocess.CalledProcessError as exc:
        return {
            "all_passed": False,
            "error": f"git command failed: {exc.stderr}",
            "checks": [],
        }

    checks: list[dict] = []
    all_passed = True

    version_ok = len(versions["mismatched"]) == 0
    checks.append({
        "name": "version_strings",
        "passed": version_ok,
        "detail": (
            f"{versions['new_calls_count']} new vllm_version_is() calls "
            f"all use {release_tag}"
            if version_ok
            else (
                f"{len(versions['mismatched'])} new vllm_version_is() calls "
                f"use wrong version (expected {release_tag})"
            )
        ),
        "mismatched": versions["mismatched"],
    })
    if not version_ok:
        all_passed = False

    temp_ok = len(temps["violations"]) == 0
    checks.append({
        "name": "temp_files",
        "passed": temp_ok,
        "detail": (
            "no temp files in repo"
            if temp_ok
            else f"{len(temps['violations'])} temp files found in repo"
        ),
        "violations": temps["violations"],
    })
    if not temp_ok:
        all_passed = False

    probe = _check_torch_import_health(repo, vllm_path)
    checks.append({
        "name": "torch_import_health",
        "passed": probe["passed"],
        "detail": probe["detail"],
        "violations": probe["violations"],
    })
    if not probe["passed"]:
        all_passed = False

    if vllm_path:
        import_ok = len(imports["violations"]) == 0
        if import_ok:
            import_detail = "all new vllm imports resolve to existing modules"
        else:
            import_detail = (f"{len(imports['violations'])} broken import(s): "
                             f"{'; '.join(imports['violations'])}")
        if imports.get("ignored"):
            import_detail += (f" ({imports['ignored']} pre-existing baseline "
                              f"violation(s) ignored)")
        checks.append({
            "name": "broken_imports",
            "passed": import_ok,
            "detail": import_detail,
            "violations": imports["violations"],
        })
        if not import_ok:
            all_passed = False

    fmt = _check_format(repo, artifact_dir=Path(artifact_dir)
                        if artifact_dir else None)
    fmt_ok = len(fmt["violations"]) == 0 or fmt.get("skipped", False)
    checks.append({
        "name": "format",
        "passed": fmt_ok,
        "detail": fmt["detail"],
        "violations": fmt["violations"],
        "skipped": fmt.get("skipped", False),
        # Present whenever a --fix hook rewrote tracked files: the checks
        # below verify the REWRITTEN tree, so the caller must be able to tell
        # the adapter what the hooks changed (see flow._ai_analysis).
        "autofix": fmt.get("autofix") or {},
    })
    if not fmt_ok:
        all_passed = False

    dispositions = _check_commit_dispositions(artifact_dir)
    checks.append({
        "name": "commit_dispositions",
        "passed": dispositions.get("passed", True),
        "detail": dispositions.get("detail", ""),
        "violations": dispositions.get("violations", []),
        "skipped": dispositions.get("skipped", False),
    })
    if not dispositions.get("skipped", False) and not dispositions.get("passed", True):
        all_passed = False

    # Maintainability (mainline-continuity) ADVISORIES — passed is always
    # True; the point is to surface the rejected shapes in
    # pre_ci_check.json / the job log while adapter-qa and the gate review
    # decide whether they block.
    maint = _check_maintainability(added_lines)
    checks.append({
        "name": "maintainability",
        "passed": True,
        "blocking": False,
        "detail": maint["detail"],
        "violations": [],
        "advisories": maint["advisories"],
    })

    if vllm_path and not statics:
        # Statics are deferred to the final quality gate (MAIN2MAIN_PRE_CI_STATICS=0).
        # They are recorded as skipped, never as passed-with-no-work, so no
        # consumer can mistake "not run here" for "verified green": the gate
        # runs the full certification pass (3 mypy versions + release lane +
        # CPU-UT main/release batches) on the cumulative diff before push.
        deferred = ("deferred to the final quality gate "
                    "(MAIN2MAIN_PRE_CI_STATICS=0)")
        checks.append({
            "name": "mypy",
            "passed": True,
            "detail": deferred,
            "violations": [],
            "skipped": True,
            "deferred": True,
            "harness_error": False,
        })
        checks.append({
            "name": "ut",
            "passed": True,
            "detail": deferred,
            "violations": [],
            "skipped": True,
            "deferred": True,
            "log_path": "",
            "venv_python": "",
            "failed_nodes": [],
        })
        ts_print("[pre_ci] mypy/ut: deferred to the final quality gate "
                 "(MAIN2MAIN_PRE_CI_STATICS=0)")
    elif vllm_path:
        # mypy + CPU-UT gates, main vllm version (+ release tree for mypy
        # when vllm_release_path is set — the release pass runs inside the
        # mypy worker, keeping the 2-worker pool's peak resources unchanged).
        # Both self-skip (skipped=True) when the tool/vllm source is
        # unavailable, and a skipped check never fails the step.  Both are
        # read-only on the working tree and build separate venvs, so run
        # them CONCURRENTLY: the pre_ci wall clock becomes max(mypy, ut)
        # instead of the sum.  _check_format stays sequential above — its
        # auto-fix hooks mutate files and must finish before either reads
        # the tree.
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_mypy = pool.submit(_check_mypy, repo, vllm_path,
                                   vllm_release_path)
            fut_ut = pool.submit(_check_ut, repo, vllm_path)
            mypy = fut_mypy.result()
            ut = fut_ut.result()
        mypy_ok = len(mypy["violations"]) == 0 or mypy.get("skipped", False)
        checks.append({
            "name": "mypy",
            "passed": mypy_ok,
            "detail": mypy.get("detail", ""),
            "violations": mypy.get("violations", []),
            "skipped": mypy.get("skipped", False),
            "harness_error": mypy.get("harness_error", False),
        })
        if not mypy_ok:
            all_passed = False

        ut_ok = len(ut["violations"]) == 0 or ut.get("skipped", False)
        checks.append({
            "name": "ut",
            "passed": ut_ok,
            "detail": ut.get("detail", ""),
            "violations": ut.get("violations", []),
            "skipped": ut.get("skipped", False),
            # Full-log path + persistent venv python — the fix-mode adapter
            # greps the log for complete tracebacks (in-session test runs
            # are guard-blocked; pre_ci stays the sole executor).
            "log_path": ut.get("log_path", ""),
            "venv_python": ut.get("venv_python", ""),
        })
        if not ut_ok:
            all_passed = False

    if not vllm_release_path:
        # Record WHY release-lane validation was absent (worktree setup
        # failed or MAIN2MAIN_RELEASE_GATE=0) so pre_ci_check.json is
        # self-explanatory.  Never fails the step.
        checks.append({
            "name": "release_lane",
            "passed": True,
            "detail": "release worktree unavailable — release-lane checks "
                      "skipped (mypy release pass + symbol imports)",
            "violations": [],
            "skipped": True,
        })

    return {"all_passed": all_passed, "checks": checks}
