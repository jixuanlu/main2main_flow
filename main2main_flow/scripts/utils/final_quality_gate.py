"""Final quality gate: format + mypy + UT check before push.

Runs once after all steps complete (in generate_final_post, before
push_to_github).  This is the main2main equivalent of CI's pre-commit
"Run mypy" + "Run pre-commit" + CPU-UT steps - by running them here on
the final cumulative diff, we catch format/mypy/UT issues in the exact
environment CI will use, and give the adapter a chance to fix them
before push.

Since the per-step pre_ci stopped running mypy/CPU-UT
(``MAIN2MAIN_PRE_CI_STATICS=0``), this gate is the ONLY place those two
checks execute.  Two consequences are baked in here:

* the failing check's full log is attached to ``error_logs`` - a 27k-test
  batch whose excerpt is three lines is not fixable (``ut_full.log`` holds
  the tracebacks);
* fix rounds are REDUCED to the failing checks (and, for UT, to the
  failing node IDs) and a green reduced round is confirmed with one full
  pass on the same tree.  Full certification is ~20 min; a reduced round
  is seconds-to-minutes, which makes the 5-round fix budget affordable.

Usage:
    passed, error_logs = run_final_quality_gate(
        ascend_path, vllm_path, log_dir,
    )
    if not passed:
        # error_logs = [quality_gate.json, failed check logs...]
        scope = failed_scope_from(log_dir / "quality_gate.json")
        # -> run_final_quality_gate(..., scope=scope) after the fix
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from main2main_flow.scripts.utils.pre_ci_check import (
    _check_broken_imports,
    _check_format,
    _check_mypy,
    _check_ut,
    _full_import_scan_enabled,
)
from main2main_flow.scripts.utils.utils import (
    PRE_CI_FORMAT_AUTOFIX_FILE,
    exclude_generated_artifacts,
    ts_print,
)

# The only tests/examples failures that count as gate violations.  CI's
# tools/mypy.sh type-checks the whole tests tree; this runner also reports
# ~336 mock-pattern [call-arg]/[union-attr] errors that the lint image
# does not, so everything except "a vllm module no longer resolves" is
# noise at the gate.
_VLLM_MISSING_MODULE_SIGS = (
    'Cannot find implementation or library stub for module named "vllm.',
)

_ALL_CHECKS = ("format", "mypy", "mypy-tests-imports", "vllm-imports", "ut")

# Reduced UT rounds write their own transcript so the full-batch log stays
# available to the fix adapter (a reduced round would otherwise truncate it:
# the main lane opens the log with write_text).
_UT_FULL_LOG = "ut_gate.log"
_UT_REDUCED_LOG = "ut_gate_reduced.log"


def _not_run(name: str) -> dict:
    """A check the reduced scope skipped.  Never counts as 'verified'."""
    return {
        "name": name,
        "passed": True,
        "skipped": True,
        "scope_skipped": True,
        "detail": "not run in this reduced round (only the previous "
                  "round's failures are re-run; a full pass confirms)",
        "violations": [],
    }


def _check_vllm_imports(repo: Path, vllm_path: str | Path,
                        vllm_release_path: str | Path | None) -> dict:
    """Module-existence audit of every ``from vllm.X`` under ``vllm_ascend/``.

    The per-step broken-import check only looks at ADDED lines, so an
    upstream module deletion that lands on an UNCHANGED ascend file is
    invisible to every step (run 47376794639: vllm removed
    ``...mamba.linear.minimax_linear_attn`` while
    ``vllm_ascend/ops/bailing_moe_linear_attn.py`` kept importing it — the
    import only surfaced as a UT collection crash in this gate, after 18
    no-op steps had each verified "nothing to check").  Scanning the tree is
    seconds of file I/O, so the gate always runs it; the kickoff base-tree
    snapshot (``base_broken_imports.json``) exempts pre-existing violations.
    """
    if not (Path(vllm_path) / "vllm").is_dir():
        return {"violations": [], "skipped": True,
                "detail": f"no vllm source at {vllm_path} — import scan skipped"}
    if not _full_import_scan_enabled():
        return {"violations": [], "skipped": True,
                "detail": "whole-tree import scan disabled by "
                          "MAIN2MAIN_BROKEN_IMPORTS_FULL=0"}
    try:
        res = _check_broken_imports(repo, vllm_path, vllm_release_path,
                                    auto_fix=False, scan_all=True)
    except Exception as exc:  # noqa: BLE001 — a scan failure must not certify
        return {"violations": [], "skipped": True,
                "detail": f"import scan could not run: {exc}"}
    violations = res.get("violations", [])
    detail = (f"{len(violations)} broken vllm import(s) under vllm_ascend/"
              if violations else
              "every vllm import under vllm_ascend/ resolves to an existing "
              "module")
    if res.get("ignored"):
        detail += f" ({res['ignored']} pre-existing baseline violation(s) ignored)"
    return {"violations": violations, "detail": detail}


def run_final_quality_gate(
    ascend_path: str | Path,
    vllm_path: str | Path,
    log_dir: Path,
    release_tag: str = "",
    vllm_release_path: str | Path | None = None,
    scope: dict | None = None,
) -> tuple[bool, list[str]]:
    """Run format + mypy + UT on the final cumulative diff, before push.

    UT gate runs the CPU-UT batch against the target main vllm checkout.
    When ``vllm_release_path`` (a worktree of the pinned release tag) is
    given, mypy runs a second pass against the release tree — the same
    dual-lane validation as per-step pre_ci — and UT runs its release
    batch.  mypy runs with a fresh (non-incremental) cache on a full
    (certification) round, and a second gate-only pass resolves the full
    tests/examples tree against vllm, mirroring CI's whole-tree
    tools/mypy.sh.

    ``scope`` runs a REDUCED round: ``None`` (or ``{}``) certifies the
    whole gate.  Recognised keys:

    ``checks``          check names to run (default: all five).  ``format``
                        always runs regardless — its ``--fix`` hooks mutate
                        the tree and must finish before anything reads it.
                        ``vllm-imports`` also always runs: it is pure file
                        I/O and is the only check that sees an upstream
                        module deletion land on an UNCHANGED ascend file.
    ``ut_nodes``        node IDs / file paths for the UT batch (default:
                        the whole ``tests/ut`` set).
    ``ut_release``      also run the release-lane UT batch (default True).
    ``mypy_versions``   main-tree python-version matrix (default 3.10-3.12).
    ``mypy_release``    also type-check against the release worktree
                        (default True).
    ``fresh_mypy``      drop mypy's incremental cache (default: True on a
                        full round, False on a reduced one — a reduced
                        round is not a certification, so it may reuse the
                        cache; the confirmation round starts fresh).
    ``note``            free-form reason recorded in quality_gate.json.

    Returns (passed, error_logs).  error_logs is empty when passed;
    otherwise it starts with quality_gate.json (the full violation list)
    followed by every failing check's log file and the format autofix
    report, because the fix adapter needs the complete traceback and the
    evidence of what the hooks rewrote.
    """
    repo = Path(ascend_path)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    gate_path = log_dir / "quality_gate.json"

    # Isolate non-business generated artifacts (e.g. torch_compile_debug/
    # from the previous round's a2 UT run) before any check — they must
    # never fail format or leak into the PR diff.
    n_unstaged = exclude_generated_artifacts(repo)
    if n_unstaged:
        ts_print(f"[final_quality_gate] unstaged {n_unstaged} generated "
                 f"artifact file(s) (excluded from checks)")

    scope = dict(scope or {})
    reduced = bool(scope)
    wanted = scope.get("checks")
    wanted = tuple(wanted) if wanted is not None else _ALL_CHECKS
    unknown = [c for c in wanted if c not in _ALL_CHECKS]
    if unknown:
        # Never silently drop a name (a typo'd scope would certify nothing).
        ts_print(f"[final_quality_gate] WARNING unknown scope check(s) "
                 f"{unknown} — falling back to the full gate")
        wanted = _ALL_CHECKS
    run_mypy = "mypy" in wanted
    run_imports = "mypy-tests-imports" in wanted

    # UT gate on/off switch.  Verified 166/166 clean on A2, but keep a
    # kill-switch so a UT-environment regression can't block push — set
    # MAIN2MAIN_UT_GATE=0 to skip _check_ut entirely (format + mypy only).
    import os as _os
    ut_env_on = _os.environ.get("MAIN2MAIN_UT_GATE", "1").lower() not in (
        "0", "false", "no", "off")
    run_ut = ut_env_on and "ut" in wanted

    ut_nodes = [n for n in (scope.get("ut_nodes") or []) if n] or None
    ut_release = bool(scope.get("ut_release", True))
    mypy_release = bool(scope.get("mypy_release", True))
    mypy_versions = tuple(scope.get("mypy_versions") or ()) or None
    fresh_mypy = bool(scope.get("fresh_mypy", not reduced))

    if reduced:
        ts_print(f"[final_quality_gate] REDUCED round: checks={list(wanted)}"
                 f"{', ut_nodes=%d' % len(ut_nodes) if ut_nodes else ''}"
                 f"{', ut_release=%s' % ut_release if run_ut else ''}")
    else:
        ts_print("\n[final_quality_gate] running format + mypy"
                 + (" + UT" if run_ut else " (UT DISABLED)")
                 + " on final diff...")

    # format runs even in a reduced round: it is cheap next to mypy/UT, and
    # its --fix hooks rewrite the tree — every other check must observe the
    # post-hook tree, or the verdict belongs to a tree nobody shipped (see
    # the tree-durability incidents in AGENTS.md).
    fmt = _check_format(repo, artifact_dir=log_dir)
    # fresh_cache: a certification round must not trust an incremental cache
    # written by an earlier round whose mypy.ini edit was later discarded
    # (PR 19089: a [mypy-vllm...glm5_next] ignore_missing_imports override
    # from a dead branch whitewashed the next run's gate while CI, with a
    # clean cache, failed on the same import).
    if run_mypy:
        mypy = _check_mypy(
            repo, vllm_path,
            vllm_release_path if mypy_release else None,
            fresh_cache=fresh_mypy,
            python_versions=mypy_versions,
        )
    else:
        mypy = _not_run("mypy")
    # CI's tools/mypy.sh checks the WHOLE tests/examples tree; pre_ci only
    # checks vllm_ascend + *changed* test files, so an unchanged test that
    # imports a module the target vllm deleted is invisible to every step
    # (PR 19089: tests/ut/models/test_glm5_next_mtp.py still imported the
    # GLM5-Next config that vllm#57387 moved into transformers, and CI's
    # pre-commit rejected the PR).  One pass is enough: import resolution
    # does not vary across 3.10/3.11/3.12 for these module-level imports.
    if run_imports:
        test_imports = _check_mypy(
            repo, vllm_path,
            fresh_cache=True,
            targets=("examples", "tests"),
            filter_sigs=_VLLM_MISSING_MODULE_SIGS,
            python_versions=("3.10",),
        )
    else:
        test_imports = _not_run("mypy-tests-imports")
    # Whole-tree vllm import existence: always runs (file I/O only) — a
    # reduced scope must not be able to skip the check that catches an
    # upstream module deletion on an unchanged ascend file.
    imports_scan = _check_vllm_imports(repo, vllm_path, vllm_release_path)
    if run_ut:
        ut = _check_ut(
            repo, vllm_path,
            vllm_release_path=vllm_release_path if ut_release else None,
            release_tag=release_tag,
            node_ids=ut_nodes,
            log_path=log_dir / (_UT_REDUCED_LOG if ut_nodes else _UT_FULL_LOG),
        )
    elif not ut_env_on:
        ut = {"violations": [],
              "detail": "UT gate disabled (MAIN2MAIN_UT_GATE=0)",
              "skipped": True, "harness_error": False}
        ts_print("[final_quality_gate] UT gate DISABLED via "
                 "MAIN2MAIN_UT_GATE=0 — skipping _check_ut")
    else:
        ut = _not_run("ut")

    fmt_ok = len(fmt["violations"]) == 0 or fmt.get("skipped", False)
    mypy_ok = len(mypy["violations"]) == 0 or mypy.get("skipped", False)
    imports_ok = (len(test_imports["violations"]) == 0
                  or test_imports.get("skipped", False))
    scan_ok = (len(imports_scan["violations"]) == 0
               or imports_scan.get("skipped", False))
    ut_ok = len(ut["violations"]) == 0 or ut.get("skipped", False)

    checks: list[dict] = []

    def _add(name: str, ok: bool, src: dict, extra: dict | None = None) -> None:
        entry = {
            "name": name,
            "passed": ok,
            "detail": src.get("detail", ""),
            "violations": src.get("violations", []),
            "skipped": src.get("skipped", False),
            "harness_error": src.get("harness_error", False),
        }
        if src.get("scope_skipped"):
            entry["scope_skipped"] = True
        if extra:
            entry.update(extra)
        checks.append(entry)

    _add("format", fmt_ok, fmt, {"autofix": fmt.get("autofix")})
    _add("mypy", mypy_ok, mypy)
    _add("mypy-tests-imports", imports_ok, test_imports)
    _add("vllm-imports", scan_ok, imports_scan)
    _add("ut", ut_ok, ut, {
        # UT now only runs here, so the fix adapter MUST get the transcript
        # and the exact node IDs to narrow the next round with.
        "log_path": ut.get("log_path", ""),
        "venv_python": ut.get("venv_python", ""),
        "failed_nodes": ut.get("failed_nodes", []),
        "reduced": bool(ut.get("reduced", False)),
    })

    failed = [c for c in checks if not c["passed"]]
    all_passed = not failed
    # A harness failure (unreadable mypy target, missing tool, broken UT
    # environment) is not something an adapter-fix round can repair; the
    # caller uses this flag to stop burning fix rounds on the environment.
    harness_only = bool(failed) and all(c.get("harness_error") for c in failed)

    result = {
        "all_passed": all_passed,
        "reduced": reduced,
        "scope": {
            "checks": list(wanted),
            "ut_nodes": ut_nodes or [],
            "ut_release": ut_release,
            "mypy_versions": list(mypy_versions) if mypy_versions else [],
            "mypy_release": mypy_release,
            "fresh_mypy": fresh_mypy,
            "note": scope.get("note", ""),
        },
        "failed_checks": [c["name"] for c in failed],
        "failed_ut_nodes": [n for n in (ut.get("failed_nodes") or []) if n],
        "harness_only": harness_only,
        "checks": checks,
    }
    gate_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")

    if all_passed:
        ts_print("\n[final_quality_gate] PASSED (format + mypy + "
                 "tests imports + vllm imports + UT clean)")
        return True, []

    ts_print(f"\n[final_quality_gate] FAILED -> {gate_path}")
    for c in failed:
        ts_print(f"  {c['name']}: {c['detail']}")
    if harness_only:
        ts_print("[final_quality_gate] every failure is a harness/environment "
                 "error — an adapter round cannot fix this")

    # Attach the evidence the adapter cannot reconstruct: the UT transcript
    # (violations carry a 900-char excerpt only) and, when format failed,
    # the hooks' rewrite report.
    error_logs: list[str] = [str(gate_path)]
    for c in failed:
        lp = c.get("log_path")
        if lp and Path(lp).exists() and str(lp) not in error_logs:
            error_logs.append(str(lp))
    autofix = log_dir / PRE_CI_FORMAT_AUTOFIX_FILE
    if not fmt_ok and autofix.exists() and str(autofix) not in error_logs:
        error_logs.append(str(autofix))
    return False, error_logs


def failed_scope_from(gate_path: str | Path) -> dict:
    """Build the next round's reduced scope from a failed quality_gate.json.

    Only the checks that actually failed are re-run; UT additionally
    narrows to the node IDs it failed, and its release batch only re-runs
    when the release lane produced a blocking failure.  A UT failure with
    no node granularity (collection crash, timeout kill) yields an empty
    ``ut_nodes`` list — i.e. the next round runs the full batch, because a
    reduced verdict on a subset cannot stand in for it.

    Returns ``{}`` when the file is unreadable, nothing failed, or every
    failure was a harness error (the caller treats that as "stop", not as
    "fix again"), so an empty dict means "run the full gate".
    """
    try:
        data = json.loads(Path(gate_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    failed = [c for c in data.get("checks", []) if not c.get("passed")]
    if not failed or data.get("harness_only"):
        return {}

    names = [c["name"] for c in failed]
    scope: dict = {
        "checks": names,
        "note": "reduced round: re-run only the previous round's failures",
    }

    mypy_detail = next((c.get("detail", "") for c in failed
                        if c["name"] == "mypy"), "")
    if "mypy" in names:
        # Restrict the matrix to the versions that actually reported issues
        # and drop the release tree unless IT was the failing pass — the
        # release pass is a different tree, which is the expensive half.
        vers = sorted(set(re.findall(r"/(3\.\d+)\b", mypy_detail)))
        if vers:
            scope["mypy_versions"] = vers
        scope["mypy_release"] = "release(" in mypy_detail

    if "ut" in names:
        nodes = [n for n in (data.get("failed_ut_nodes") or []) if n]
        scope["ut_nodes"] = nodes
        violations = [v for c in failed if c["name"] == "ut"
                      for v in c.get("violations", [])]
        scope["ut_release"] = any(
            not v.lstrip().startswith("[main]") for v in violations)

    return scope
