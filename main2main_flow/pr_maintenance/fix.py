"""Repair the failing CI of one main2main PR, verify before write-back.

``/main2main --fix`` is a four-stage chain in ``_main2main_pr_job.yaml``:

``scan``
    Collect the failing jobs of the PR head (round 1) or of the previous
    round's targeted-verification run (round 2+), fetch their logs and
    ``selected-test-logs-*`` artifacts, and classify them with the daily
    watcher's signatures.  Only the newest attempt of each check name is
    considered — a superseded run is ``cancelled`` and its log is gone, so
    six stale entries must not drown the one real failure (PR 24841 run
    47834326521).  The artifact bundle is fetched BEFORE the infra verdict
    (it is the only evidence when the job-log download fails), CI logs are
    ANSI-stripped before any signature/target regex, and a log that could
    not be read is ``unknown`` — never "environmental".  Rebase/csrc
    signatures are redirected to ``--rebase``; infra failures are reported
    only (reruns have their own commands); content failures carry on.
``apply``
    Run one agent over the evidence, restore the CI configuration it must
    not touch, auto-fix and verify ruff plus the repo's pre-commit hooks,
    and publish the tree to the fork's ``main2main/fix/{pr}/r{round}``
    verification branch — the PR head itself never moves before
    verification.  The failed targets are routed through the repo's own
    ``select_tests.py`` so the next stage verifies exactly what CI runs,
    on the runners CI would use, in parallel.
``verify``
    (workflow side) ``_selected_tests.yaml`` over those groups.
``write-back``
    Push the verified branch to the PR head with a lease against the head
    the scan saw, write the baseline, re-arm the full CI.  A failed
    verification re-runs the chain once with the new evidence; the retry
    round continues from the previous verification branch so the earlier
    fix is never lost.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .agent import (
    DEFAULT_MODEL,
    FIX_SUMMARY_FILE,
    build_fix_prompt,
    entry_sha,
    load_fix_summary,
    no_changes_report,
    recover_agent_commit,
    run_agent,
    write_trace,
)
from .baseline_sync import update_baseline_if_current
from .github import comment, gh_json, rearm_ci
from .lint_guard import lint_gate, pip_install
from .policy import AUTO_HEAD_REPO, GITHUB_REPO, is_auto_pr
from .review import drop_ci_changes, snapshot_ci_config
from .workspace import (
    PUSH_TIMEOUT,
    changed_paths,
    commit_changes,
    fetch_upstream,
    git,
    git_net,
    ls_remote,
    prepare_workspace,
    push_with_lease,
)

FIX_DIR = Path("/tmp/main2main-fix")
EVIDENCE_DIR = FIX_DIR / "evidence"
# The agent works inside the workspace, so the evidence is copied to this
# subdirectory and removed again before the fix is committed.
EVIDENCE_SUBDIR = "evidence"
DEFAULT_WORKSPACE = Path("/tmp/main2main-pr/repo")

VERIFY_BRANCH_TEMPLATE = "main2main/fix/{pr}/r{round}"
MAX_ROUNDS = 2
SCAN_WAIT_MINUTES = 10
SCAN_POLL_SECONDS = 60
COMMAND_WORKFLOW = "pr_main2main_command.yml"
SELECT_TESTS = ".github/workflows/scripts/select_tests.py"
VLLM_PIN_FILE = ".github/vllm-main-verified.commit"

# The fix chain's own CPU jobs (``_main2main_pr_job.yaml``, mode=fix) must
# never be read back as evidence: the write-back job exits non-zero on a red
# verification on purpose.  The wrapper names of ``pr_main2main_command.yml``
# are listed for the same reason (its ``run``/``fix-retry`` wrappers are
# reusable-workflow calls, and the inner ``run`` job of a fix-mode call is
# skipped, so at most a skipped check-run carries these names).
CHAIN_JOB_PREFIX = "main2main fix:"
COMMAND_JOBS = {"discover", "authorize", "react", "run", "fix-retry"}

IGNORED_CONCLUSIONS = {"success", "neutral", "skipped"}
AGGREGATOR_MARKERS = ("ci-gate",)
# A cancelled check-run is never actionable: it means the run was replaced
# (or a sibling job failed and this one never ran).  Its log is empty, so
# classifying it used to add pure noise to every round.
NON_ACTIONABLE_CONCLUSIONS = IGNORED_CONCLUSIONS | {"cancelled"}
# Job names of the checks that actually execute pytest.  A content failure
# in one of them must yield at least one routable target, or the "verify
# before write-back" promise silently degrades to push-unverified.  The
# markers are deliberately concrete: the workflow itself is called "E2E", so
# every check-run name starts with "E2E / " — matching "e2e" would sweep in
# `E2E / pre-commit`, whose findings never carry a pytest target.
TEST_JOB_MARKERS = ("cpu-ut", "card-(part", "run-selected-tests")
# The artifact bundle of one cpu-ut batch can be large (PR 24841's was a
# 7.5 MB pytest log); cap the download so an oversized bundle degrades to
# job-log-only evidence instead of killing the round.
ARTIFACT_LIMIT_ENV = "MAIN2MAIN_FIX_MAX_ARTIFACT_MB"
DEFAULT_MAX_ARTIFACT_MB = 512
_ARTIFACT_TEXT_LIMIT = 4 * 1024 * 1024

# "  FAILED: tests/e2e/foo.py::test_bar" — run_selected_tests.sh's
# === TEST SUMMARY === block.
_SUMMARY_FAILED_RE = re.compile(r"^\s*FAILED:\s+(\S+)\s*$", re.M)
# "FAILED tests/e2e/foo.py::test_bar" — pytest's own short summary.
_PYTEST_FAILED_RE = re.compile(r"^FAILED\s+(tests/\S+)", re.M)
# The vllm checkout inside a selected-tests job log:
# "From https://github.com/vllm-project/vllm\n * tag v0.34.0 -> FETCH_HEAD"
# (the verified main pin is fetched as a commit sha).
_VLLM_REF_RE = re.compile(r"vllm-project/vllm\s+\*\s+(?:tag|branch|commit)\s+(\S+)")
# Job names carry the vLLM matrix value: "cpu-ut (vllm@v0.34.0)" and the
# chain's own "fix-verify (vllm@v0.34.0)" follow the same convention.
_NAME_VERSION_RE = re.compile(r"vllm@([^\s)]+)")
_ARTIFACT_VERSION_RE = re.compile(r"^selected-test-logs-vllm-(v[0-9][0-9A-Za-z.]*|[0-9a-f]{7,40})")
# pre-commit prints this banner for every hook that produced findings; a run
# that fails without any banner is an environment/setup failure, not a code
# finding (a hook that could not install never reports "- Hook id:").
_HOOK_FAILURE_RE = re.compile(r"^- Hook id: ", re.M)


def _monitor():
    """The shared check-run/signature helpers, imported lazily.

    ``pr_ci_monitor`` pulls the PR-push plumbing, which the CLI's rebase and
    review commands never need; resolving the module at call time also keeps
    ``monkeypatch.setattr(pr_ci_monitor, "classify_log", ...)`` effective.
    """
    from main2main_flow.scripts.utils import pr_ci_monitor

    return pr_ci_monitor


def _parse_details_url(url: str) -> tuple[str, str]:
    """.../actions/runs/<run_id>/job/<job_id> -> (run_id, job_id)."""
    match = re.search(r"/actions/runs/(\d+)/job/(\d+)", url or "")
    return (match.group(1), match.group(2)) if match else ("", "")


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "job"


def _node_file(target: str) -> str:
    return target.split("::", 1)[0]


def _sanitize_target(target: str) -> str:
    """Mirror run_selected_tests.sh's per-target log file naming."""
    name = target[len("tests/") :] if target.startswith("tests/") else target
    if name.endswith(".py"):
        name = name[: -len(".py")]
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", name)


def _extract_failed_targets(text: str) -> list[str]:
    """Failed pytest targets named in one log, deduplicated in order.

    ANSI *and* the runner's per-line ``<job>\\t<step>\\t<timestamp>`` prefix are
    stripped first: ``run_selected_tests.sh`` runs ``pytest -sv --color=yes``
    (so the real line is ``\\x1b[31mFAILED\\x1b[0m tests/...``), and a
    ``gh run view --job ... --log`` download prefixes every line, so a
    ``^FAILED`` regex never fired for either reason.  Missing that made every
    round produce zero targets and therefore no targeted verification at all
    (PR 24841).
    """
    text = _monitor().normalize_log(text)
    found = [m.group(1) for m in _SUMMARY_FAILED_RE.finditer(text)]
    found += [m.group(1) for m in _PYTEST_FAILED_RE.finditer(text)]
    return [t for t in dict.fromkeys(found) if t.startswith("tests/")]


def _extract_vllm_ref(text: str) -> str:
    """The vLLM ref a selected-tests job installed, from its checkout log."""
    match = _VLLM_REF_RE.search(_monitor().normalize_log(text))
    return match.group(1) if match else ""


def _tail(text: str, lines: int = 30, width: int = 300) -> list[str]:
    stripped = [line[:width] for line in text.splitlines() if line.strip()]
    return stripped[-lines:]


# --- GitHub evidence plumbing (all through the bot PAT) ---


def _download_job_log(repo: str, job_id: str, dest: Path) -> tuple[str, str]:
    """Download one job's log into *dest*; returns ``(text, fetch_detail)``.

    ``gh api .../jobs/{id}/logs`` streams through a redirect the runner
    container's proxy can refuse, so a failure is retried once through a
    second endpoint and then *reported*.  It used to return an empty string
    silently, and ``classify_log("")`` called that "infra" — which is how
    ``/main2main --fix`` declared a real cpu-ut failure environmental
    (PR 24841, job 146708240393).  The failure detail travels with the
    record into ``scan.json``.
    """
    text = ""
    detail = "no job id in the check-run"
    if not job_id:
        dest.write_text("", encoding="utf-8")
        print(f"[main2main-pr] job log (no id): 0 byte(s) — {detail}",
              file=sys.stderr)
        return "", detail

    attempts = (
        (["gh", "api", f"repos/{repo}/actions/jobs/{job_id}/logs"], True),
        (["gh", "run", "view", "--repo", repo, "--job", job_id, "--log"],
         False),
    )
    problems: list[str] = []
    for index, (command, require_zero) in enumerate(attempts, start=1):
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"attempt {index}: {exc}")
            continue
        # `gh run view` exits non-zero for a failed run while still printing
        # the log, so only the API attempt requires a zero exit.
        candidate = result.stdout or ""
        if candidate.strip() and (result.returncode == 0 or not require_zero):
            text = candidate
            break
        problems.append(
            f"attempt {index}: exit {result.returncode}: "
            f"{(result.stderr or '').strip()[-300:] or 'empty output'}")
    if text:
        detail = ""
        if problems:
            # Keep WHY the first endpoint failed visible: the evidence artifact
            # is not uploaded when the scan refuses, so this stderr line is the
            # only trace of a proxy/redirect problem.
            detail = (
                f"recovered on attempt {len(problems) + 1} "
                f"({problems[0].replace(chr(10), ' ')[:200]})"
            )
    else:
        detail = "; ".join(problems) or "empty output"
    dest.write_text(text, encoding="utf-8")
    print(
        f"[main2main-pr] job log {job_id}: {len(text)} byte(s)"
        + (f" — {detail}" if detail else ""),
        file=sys.stderr,
    )
    return text, detail


def _check_runs(repo: str, sha: str) -> list[dict]:
    """Every check-run on *sha*, across all pages.

    ``per_page=100`` without pagination silently dropped entries once a sha
    accumulated more than 100 check-runs (several runs per sha is normal
    here: the automatic push run, a ``/run`` dispatch, the fix chain).
    """
    pages = gh_json(
        [f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
         "--paginate", "--slurp"]
    )
    return [check for page in pages for check in page.get("check_runs", [])]


def _await_checks(repo: str, sha: str, wait_minutes: int) -> list[dict] | None:
    """Poll the head's check-runs until terminal; None while still running."""
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        runs = _check_runs(repo, sha)
        if runs and all(check.get("status") == "completed" for check in runs):
            return runs
        if time.monotonic() >= deadline:
            return None
        time.sleep(SCAN_POLL_SECONDS)


def _candidate_failures(checks: list[dict]) -> list[dict]:
    """Completed, actionable, non-aggregator check-runs as plain job records."""
    failed = []
    for check in checks:
        if check.get("status") != "completed":
            continue
        if check.get("conclusion") in NON_ACTIONABLE_CONCLUSIONS:
            continue
        name = check.get("name", "")
        if any(marker in name.lower() for marker in AGGREGATOR_MARKERS):
            continue
        run_id, job_id = _parse_details_url(check.get("details_url", ""))
        failed.append({"name": name, "run_id": run_id, "job_id": job_id, "conclusion": check.get("conclusion")})
    return failed


def _split_failures(checks: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(actionable failures, superseded checks, cancelled-only checks).

    ``collapse_superseded`` keeps one attempt per check name.  Whatever it
    dropped is pure noise — those runs were replaced, they end ``cancelled``
    and their logs are gone (PR 24841: 6 of the 7 "failures" on the head came
    from a superseded run).  A name whose only attempt was cancelled is no
    evidence either, but it must not be reported as "green" — hence the third
    bucket.
    """
    current, superseded = _monitor().collapse_superseded(checks)
    cancelled = [check for check in current if check.get("conclusion") == "cancelled"]
    return _candidate_failures(current), superseded, cancelled


def _failed_from_checks(checks: list[dict]) -> list[dict]:
    """Completed failing non-aggregator check-runs, newest attempt per name.

    Superseded attempts (older runs of the same check) are dropped: they are
    ``cancelled`` by definition and their logs are gone.
    """
    return _split_failures(checks)[0]


def _failed_from_run(repo: str, run_id: str) -> list[dict]:
    """Failed jobs of one workflow run, excluding the chain's own CPU jobs.

    The check-runs of a repository_dispatch- or workflow_dispatch-triggered
    chain attach to the default-branch sha, so the check-run list has to be
    filtered back to the run that is being inspected (its id rides in every
    details_url).
    """
    run = gh_json([f"repos/{repo}/actions/runs/{run_id}"])
    sha = run.get("head_sha", "")
    if not sha:
        return []
    failed = []
    for check in _check_runs(repo, sha):
        # The chain's own write-back job is still running while it dispatches
        # the next round; an in-flight job is never evidence of anything.
        if check.get("status") != "completed":
            continue
        if check.get("conclusion") in NON_ACTIONABLE_CONCLUSIONS:
            continue
        name = check.get("name", "")
        if name.startswith(CHAIN_JOB_PREFIX) or name in COMMAND_JOBS:
            continue
        if any(marker in name.lower() for marker in AGGREGATOR_MARKERS):
            continue
        check_run_id, job_id = _parse_details_url(check.get("details_url", ""))
        if check_run_id != run_id:
            continue
        failed.append({"name": name, "run_id": run_id, "job_id": job_id, "conclusion": check.get("conclusion")})
    return failed


def _list_artifacts(repo: str, run_id: str) -> list[dict]:
    pages = gh_json([f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100", "--paginate", "--slurp"])
    return [entry for page in pages for entry in page.get("artifacts", [])]


def _download_artifact(repo: str, artifact_id: int, dest_dir: Path) -> None:
    """Download and extract one run artifact (the container has no unzip)."""
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/actions/artifacts/{artifact_id}/zip"],
        capture_output=True,
        timeout=900,
    )
    if result.returncode:
        raise RuntimeError(f"artifact {artifact_id} download failed")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(result.stdout)) as bundle:
        bundle.extractall(dest_dir)


def _target_log_paths(target: str, artifacts_root: Path) -> list[str]:
    """Per-target pytest logs inside the downloaded artifacts, if any."""
    if not artifacts_root.is_dir():
        return []
    sanitized = _sanitize_target(target)
    return sorted(
        f"{EVIDENCE_SUBDIR}/artifacts/{p.relative_to(artifacts_root).as_posix()}"
        for p in artifacts_root.rglob(f"*-{sanitized}.log")
    )


def _artifact_limit_mb() -> int:
    try:
        return int(os.getenv(ARTIFACT_LIMIT_ENV, "") or DEFAULT_MAX_ARTIFACT_MB)
    except ValueError:
        return DEFAULT_MAX_ARTIFACT_MB


def _collect_artifacts(run_ids: set[str], artifacts_root: Path) -> list[str]:
    """Download every failing run's ``selected-test-logs-*`` bundle.

    Runs before any verdict is reached.  The bundle is the complete pytest
    output; the job log is the channel that a proxy/redirect can eat.  PR
    24841 shipped a green artifact and an empty job log, and the old order
    (verdict first, artifact only for already-content records) meant the one
    usable piece of evidence was never fetched.

    Layout: ``artifacts/run-<run_id>/<artifact name>/...`` — the artifact name
    repeats across runs, so a flat layout silently overwrote one run's logs
    with another's.
    """
    notes: list[str] = []
    if artifacts_root.exists():
        shutil.rmtree(artifacts_root)
    limit_bytes = _artifact_limit_mb() * 1024 * 1024
    total = 0
    for run_id in sorted(run_ids):
        try:
            artifacts = [
                artifact
                for artifact in _list_artifacts(GITHUB_REPO, run_id)
                if str(artifact.get("name", "")).startswith("selected-test-logs")
            ]
        except (RuntimeError, OSError) as exc:
            notes.append(f"run {run_id}: artifact list failed ({exc})")
            print(f"[main2main-pr] {notes[-1]}", file=sys.stderr)
            continue
        if not artifacts:
            notes.append(f"run {run_id}: no selected-test-logs artifact")
            print(f"[main2main-pr] {notes[-1]}", file=sys.stderr)
            continue
        downloaded_here = 0
        for artifact in artifacts:
            size = int(artifact.get("size_in_bytes") or 0)
            if limit_bytes and total + size > limit_bytes:
                notes.append(
                    f"run {run_id}: {artifact['name']} skipped ({size} byte(s) > "
                    f"{ARTIFACT_LIMIT_ENV}={_artifact_limit_mb()}MB budget)"
                )
                print(f"[main2main-pr] {notes[-1]}", file=sys.stderr)
                continue
            try:
                _download_artifact(GITHUB_REPO, artifact["id"], artifacts_root / f"run-{run_id}" / artifact["name"])
            except (RuntimeError, OSError, zipfile.BadZipFile) as exc:
                notes.append(f"run {run_id}: {artifact['name']} download failed ({exc})")
                print(f"[main2main-pr] {notes[-1]}", file=sys.stderr)
                continue
            total += size
            downloaded_here += 1
        print(
            f"[main2main-pr] run {run_id}: {downloaded_here}/{len(artifacts)} artifact(s), {total} byte(s) so far",
            file=sys.stderr,
        )
    return notes


def _record_artifact_dirs(record: dict, artifacts_root: Path) -> list[Path]:
    """The artifact bundles that belong to one failed job of one run."""
    run_id = record.get("run_id") or ""
    run_dir = artifacts_root / f"run-{run_id}"
    if not run_id or not run_dir.is_dir():
        return []
    dirs = sorted(path for path in run_dir.iterdir() if path.is_dir())
    if len(dirs) > 1:
        # Same run, several matrix jobs: match the vLLM ref first, then the
        # partition ("cpu-ut card-(part 1-1)" <-> "...-cpu-0card-1-1").
        version = _NAME_VERSION_RE.search(record.get("name", ""))
        if version:
            narrowed = [path for path in dirs if f"-vllm-{version.group(1)}-" in path.name]
            dirs = narrowed or dirs
        partition = re.search(r"part (\d+-\d+)", record.get("name", ""))
        if partition and len(dirs) > 1:
            narrowed = [path for path in dirs if path.name.endswith(f"-{partition.group(1)}")]
            dirs = narrowed or dirs
    return dirs


def _artifact_text(dirs: list[Path]) -> str:
    """Concatenated log text of the given artifact bundles.

    A batch log can be several MB and the pytest summary naming the failed
    tests sits at the END of it, so the cap keeps the head AND the tail —
    truncating only the head would drop the one actionable part (PR 24841's
    `1-cpu-ut.log` is 7.5 MB with the summary at line 57k).
    """
    chunks: list[str] = []
    for directory in dirs:
        for path in sorted(directory.rglob("*.log")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(text) > _ARTIFACT_TEXT_LIMIT:
                half = _ARTIFACT_TEXT_LIMIT // 2
                text = text[:half] + "\n…[truncated]…\n" + text[-half:]
            chunks.append(text)
    return "\n".join(chunks)


def _upgrade_from_artifacts(record: dict, artifacts_root: Path, classify_log) -> None:
    """Attach a record's artifact logs and re-classify an unreadable/silent one.

    The bundle is ALWAYS attached to ``artifact_text``: it is the clean
    ``pytest`` log, so target extraction must see it even when the job log was
    readable enough to be classified ``content`` (PR 24841: a 15.5 MB
    gh-downloaded job log classified content while its 7.5 MB bundle held the
    three FAILED lines the parser needed).  Only an upgrade is accepted for
    the classification itself: an artifact that says nothing cannot turn a
    readable "infra" verdict into "unknown".
    """
    dirs = _record_artifact_dirs(record, artifacts_root)
    if not dirs:
        return
    record["artifact_logs"] = [
        f"{EVIDENCE_SUBDIR}/artifacts/{path.relative_to(artifacts_root).as_posix()}"
        for directory in dirs
        for path in sorted(directory.rglob("*.log"))
    ]
    text = _artifact_text(dirs)
    record["artifact_text"] = text
    if record["classification"] not in ("infra", "unknown"):
        return
    upgraded = classify_log(text)
    print(
        f"[main2main-pr] {record['name']}: job log {record.get('bytes', 0)} byte(s) "
        f"({record['classification']}) -> artifact {len(text)} byte(s) ({upgraded})",
        file=sys.stderr,
    )
    if upgraded in ("content", "rebase", "csrc"):
        record["classification"] = upgraded
        record["log_source"] = "artifact"
        record["fetch_error"] = record.get("fetch_error") or "job log unreadable; classified from the artifact"


def _record_text(record: dict) -> str:
    """Every readable line of evidence for one job (job log + artifact logs)."""
    return "\n".join(part for part in (record.get("log_text"), record.get("artifact_text")) if part)


def _report_unparsed_failures(name: str, text: str) -> None:
    """Dump a few FAILED-bearing lines when a content job yields no target.

    Round 1 of PR 24841 refused with "no pytest target could be parsed" while
    the log plainly carried three FAILED lines (they sat behind a
    ``<job>\\t<step>\\t<timestamp>`` prefix).  The refusal does not upload the
    evidence artifact, so the job log is the only place the next occurrence
    can be diagnosed from — show what actually matched the marker.
    """
    lines = [line.strip() for line in _monitor().normalize_log(text).splitlines() if "FAILED" in line]
    if not lines:
        print(f"[main2main-pr] {name}: no FAILED marker anywhere in the evidence", file=sys.stderr)
        return
    print(
        f"[main2main-pr] {name}: {len(lines)} evidence line(s) carry FAILED but none parsed as a target:",
        file=sys.stderr,
    )
    for line in lines[:3]:
        print(f"[main2main-pr]   {line[:200]}", file=sys.stderr)


def _is_test_job(name: str) -> bool:
    return any(marker in (name or "").lower() for marker in TEST_JOB_MARKERS)


def _job_evidence(records: list[dict]) -> list[dict]:
    """Per-job diagnostics that survive the round even when nothing is fixed."""
    return [
        {
            "name": record.get("name", ""),
            "run_id": record.get("run_id", ""),
            "job_id": record.get("job_id", ""),
            "conclusion": record.get("conclusion", ""),
            "classification": record.get("classification", ""),
            "source": record.get("log_source") or ("job-log" if record.get("bytes") else ""),
            "bytes": record.get("bytes", 0),
            # Per-job parse result: "content but 0 targets" is exactly the shape
            # that refused round 1 of PR 24841, and it must be visible in the
            # evidence rather than only in the PR comment.
            "targets": len(record.get("targets") or []),
            "artifact_logs": len(record.get("artifact_logs") or []),
            "fetch_error": record.get("fetch_error", ""),
        }
        for record in records
    ]


def _write_scan_evidence(
    evidence: Path,
    payload: dict,
    records: list[dict],
    superseded: list[dict],
    cancelled: list[dict],
) -> None:
    """Write ``scan.json`` plus a human-readable ``summary.md``.

    Written on EVERY outcome, including "nothing actionable": the old
    ``has_fixables == false`` path left no artifact at all, so a misclassified
    round could not be investigated afterwards (PR 24841).
    """
    evidence.mkdir(parents=True, exist_ok=True)
    document = {
        **payload,
        "jobs": _job_evidence(records),
        "superseded": [
            {
                "name": check.get("name", ""),
                "conclusion": check.get("conclusion", ""),
                "details_url": check.get("details_url", ""),
            }
            for check in superseded
        ],
        "cancelled": [check.get("name", "") for check in cancelled],
    }
    (evidence / "scan.json").write_text(json.dumps(document, indent=2), encoding="utf-8")

    lines = [
        f"# main2main fix scan — PR {payload.get('pr')} round {payload.get('round')}",
        "",
        f"- head sha: `{payload.get('head_sha', '')}`",
        f"- has fixables: `{payload.get('has_fixables')}`",
        f"- failed checks examined: {len(records)}",
        "",
        "| check | conclusion | classification | source | bytes | targets | artifact logs | fetch error |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in document["jobs"]:
        lines.append(
            f"| {entry['name']} | {entry['conclusion']} | {entry['classification']} | "
            f"{entry['source'] or '-'} | {entry['bytes']} | {entry['targets']} | "
            f"{entry['artifact_logs']} | {entry['fetch_error'] or '-'} |"
        )
    if document["superseded"]:
        lines += ["", "## Superseded check-runs (older attempt, not evidence)"]
        lines += [f"- {entry['name']} ({entry['conclusion']})" for entry in document["superseded"]]
    if document["cancelled"]:
        lines += ["", "## Cancelled-only check names (no attempt completed)"]
        lines += [f"- {name}" for name in document["cancelled"]]
    if document.get("notes"):
        lines += ["", "## Notes"]
        lines += [f"- {note}" for note in document["notes"]]
    (evidence / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Scan stage ---


def _build_digest(records: list[dict], infra: list[dict], notes: list[str], artifacts_root: Path) -> str:
    lines = ["## Failing checks to repair"]
    for record in records:
        lines += ["", f"### {record['name']} ({record.get('conclusion', '?')})"]
        if record.get("vllm_ref"):
            lines.append(f"vllm ref under test: `{record['vllm_ref']}`")
        lines.append(f"full log: {record['log']}")
        if record.get("fetch_error") and not record.get("bytes"):
            lines.append(f"job log unavailable: {record['fetch_error']}")
        for path in record.get("artifact_logs", []):
            lines.append(f"run log (pytest): {path}")
        job_targets = record.get("targets")
        if job_targets is None:
            job_targets = _extract_failed_targets(_record_text(record))
        if job_targets:
            lines.append("failed targets: " + ", ".join(job_targets))
            for target in job_targets:
                for path in _target_log_paths(target, artifacts_root):
                    lines.append(f"per-target log ({target}): {path}")
        lines.append("log tail:")
        lines += _tail(_record_text(record))
    if infra:
        lines += ["", "## Environmental failures (reported, not fixed)"]
        lines += [f"- {record['name']} ({record.get('conclusion', '?')})" for record in infra]
    if notes:
        lines += ["", "## Notes"]
        lines += [f"- {note}" for note in notes]
    return "\n".join(lines)


def _scan_document(
    pr: int,
    round_no: int,
    head_sha: str,
    pr_branch: str,
    has_fixables: bool,
    infra: list[dict],
    unknown: list[dict],
    notes: list[str],
    **extra,
) -> dict:
    return {
        "pr": pr,
        "round": round_no,
        "head_sha": head_sha,
        "pr_branch": pr_branch,
        "has_fixables": has_fixables,
        "infra_jobs": [record["name"] for record in infra],
        "unknown_jobs": [record["name"] for record in unknown],
        "notes": notes,
        **extra,
    }


def _version_targets_from_records(content: list[dict], vllm_versions: list[str]) -> dict[str, list[str]]:
    """Group the failed targets under the vLLM version each failed on.

    A target is verified on the version(s) it actually failed on, not on
    every version of a cross product — a skewed failure split (one a2-1
    target on the release lane) must not fan the other lane's runner
    groups onto it too.  A record whose vLLM version could not be resolved
    keeps the conservative behaviour: its targets join every known
    version, which is exactly what the flat cross product ran.
    """
    version_targets: dict[str, list[str]] = {ref: [] for ref in vllm_versions}
    for record in content:
        ref = record.get("vllm_ref")
        for target in record.get("targets") or []:
            buckets = [version_targets[ref]] if ref else list(version_targets.values())
            for bucket in buckets:
                if target not in bucket:
                    bucket.append(target)
    return version_targets


def scan_stage(pr: int, round_no: int, source_run_id: str, wait_minutes: int) -> int:
    """Collect and classify the round's failures; write the evidence."""
    classify_log = _monitor().classify_log

    if not 1 <= round_no <= MAX_ROUNDS:
        comment(pr, f"[Bot]: main2main fix round {round_no} is outside the retry budget (1-{MAX_ROUNDS}).")
        print(f"[main2main-pr] round {round_no} out of range", file=sys.stderr)
        return 1

    pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{pr}"])
    eligible, reason = is_auto_pr(pull)
    if not eligible:
        comment(pr, f"[Bot]: main2main fix refused: {reason}.")
        print(f"[main2main-pr] refused: {reason}", file=sys.stderr)
        return 1

    head_sha = pull["head"]["sha"]
    superseded: list[dict] = []
    cancelled: list[dict] = []
    if source_run_id:
        failed_jobs = _failed_from_run(GITHUB_REPO, source_run_id)
    else:
        checks = _await_checks(GITHUB_REPO, head_sha, wait_minutes)
        if checks is None:
            comment(
                pr,
                "[Bot]: main2main fix: CI on the PR head has not finished yet (or has not "
                "started). Wait for it to finish, then re-invoke `/main2main --fix` so the "
                "failures can be collected.",
            )
            print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
            return 0
        failed_jobs, superseded, cancelled = _split_failures(checks)
        if superseded:
            print(
                f"[main2main-pr] {len(superseded)} superseded check(s) ignored "
                "(an older attempt of the same check)",
                file=sys.stderr,
            )
        if cancelled:
            print(
                f"[main2main-pr] {len(cancelled)} check(s) with no completed attempt: "
                + ", ".join(str(check.get("name", "")) for check in cancelled),
                file=sys.stderr,
            )

    evidence = EVIDENCE_DIR
    logs_dir = evidence / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for job in failed_jobs:
        log_path = logs_dir / f"{_safe_name(job['name'])[:64]}-{job['job_id']}.log"
        if job["job_id"]:
            text, fetch_error = _download_job_log(GITHUB_REPO, job["job_id"], log_path)
        else:
            text, fetch_error = "", "no job id in the check-run"
            log_path.write_text("", encoding="utf-8")
        records.append(
            {
                **job,
                "classification": classify_log(text),
                "log_text": text,
                "log": f"{EVIDENCE_SUBDIR}/logs/{log_path.name}",
                "bytes": len(text),
                "fetch_error": fetch_error,
            }
        )

    # The pytest bundles are fetched for EVERY failing run, before any verdict
    # is reached: they are the only evidence when the job-log download fails,
    # and re-classifying from them is what turns a silent "environmental" into
    # an actionable failure (PR 24841).
    artifacts_root = evidence / "artifacts"
    notes: list[str] = _collect_artifacts({r["run_id"] for r in records if r["run_id"]}, artifacts_root)
    for record in records:
        _upgrade_from_artifacts(record, artifacts_root, classify_log)

    blockers = [r for r in records if r["classification"] in ("rebase", "csrc")]
    infra = [r for r in records if r["classification"] == "infra"]
    unknown = [r for r in records if r["classification"] == "unknown"]
    content = [r for r in records if r["classification"] == "content"]

    if blockers:
        comment(
            pr,
            "[Bot]: main2main fix: a failing check carries a rebase/csrc signature "
            f"(`{blockers[0]['name']}`). That is repo state, not test content — run "
            "`/main2main --rebase` first; re-invoke `/main2main --fix` afterwards for "
            "whatever still fails.",
        )
        _write_scan_evidence(
            evidence,
            _scan_document(pr, round_no, head_sha, pull["head"]["ref"], False, infra, unknown, notes),
            records,
            superseded,
            cancelled,
        )
        print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
        return 0

    if not content:
        document = _scan_document(pr, round_no, head_sha, pull["head"]["ref"], False, infra, unknown, notes)
        if unknown:
            body = [
                "[Bot]: main2main fix: the log of "
                f"{len(unknown)} failing check(s) could not be read, so the failure could not "
                "be classified:",
                "",
            ]
            body += [
                f"- {record['name']} (job {record.get('job_id') or '?'}: "
                f"{record.get('fetch_error') or 'empty log'})"
                for record in unknown
            ]
            body += [
                "",
                "This is NOT an environment verdict — the evidence was unavailable. The per-job "
                "diagnostics are in the `fix-evidence` artifact; re-invoke `/main2main --fix` once "
                "the logs are retrievable.",
            ]
            comment(pr, "\n".join(body))
            _write_scan_evidence(evidence, document, records, superseded, cancelled)
            print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
            return 1
        if infra:
            body = [
                "[Bot]: main2main fix: the log of every failing check was readable and carries no "
                "test or lint failure signature, so these look environmental (runner/setup) — "
                "there is nothing to auto-fix:",
                "",
            ]
            body += [f"- {record['name']} ({record.get('conclusion', '?')})" for record in infra]
            body += [
                "",
                "Rerun the failed jobs, or re-invoke `/main2main --fix` once they have been rerun.",
            ]
            comment(pr, "\n".join(body))
        elif not records:
            names = [str(check.get("name", "")) for check in superseded]
            if cancelled:
                body = [
                    "[Bot]: main2main fix: no actionable failure — the check(s) below never "
                    "completed (every attempt was cancelled or replaced), so their state is not "
                    "evidence:",
                    "",
                ]
                body += [f"- {check.get('name', '')}" for check in cancelled]
                if names:
                    body += ["", "Superseded earlier attempts: " + ", ".join(names)]
                body += [
                    "",
                    "This is not a green verdict. Re-invoke `/main2main --fix` once the latest run finishes.",
                ]
                comment(pr, "\n".join(body))
            elif names:
                body = [
                    "[Bot]: main2main fix: no actionable failure — the earlier failing attempt(s) "
                    "were replaced by a newer run of the same check:",
                    "",
                ]
                body += [f"- {name}" for name in names]
                comment(pr, "\n".join(body))
            else:
                comment(pr, "[Bot]: main2main fix: CI on the PR head is green; nothing to do.")
        _write_scan_evidence(evidence, document, records, superseded, cancelled)
        print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
        return 0

    targets: list[str] = []
    precommit_failed = False
    vllm_refs: list[str] = []
    for record in content:
        text = _record_text(record)
        # Parse once per job: the text can be ~20 MB (a gh-prefixed 15.5 MB job
        # log plus its 7.5 MB artifact bundle) and the digest, the refusal
        # guard and the evidence all read the same result.
        record["targets"] = _extract_failed_targets(text)
        targets.extend(record["targets"])
        print(
            f"[main2main-pr] {record['name']}: {record['classification']} "
            f"(job log {record.get('bytes', 0)} byte(s), "
            f"{len(record.get('artifact_logs') or [])} artifact log(s)) "
            f"-> {len(record['targets'])} target(s)",
            file=sys.stderr,
        )
        if not record["targets"] and _is_test_job(record["name"]):
            _report_unparsed_failures(record["name"], text)
        precommit_failed = precommit_failed or "pre-commit" in record["name"].lower()
        # The job name's matrix value is the primary source (the chain's own
        # verify jobs are named for it); the checkout log is the fallback for
        # upstream jobs whose names predate the convention.
        name_match = _NAME_VERSION_RE.search(record["name"])
        vllm_ref = name_match.group(1) if name_match else _extract_vllm_ref(text)
        if vllm_ref:
            record["vllm_ref"] = vllm_ref
            vllm_refs.append(vllm_ref)
        if "PR title must contain" in text:
            notes.append(
                "the PR title lacks a required prefix ([BugFix], [Feature], ...) — rename the "
                "PR, the agent cannot fix that"
            )
    targets = list(dict.fromkeys(targets))
    if not vllm_refs:
        for name in _artifact_names(artifacts_root):
            match = _ARTIFACT_VERSION_RE.match(name)
            if match:
                vllm_refs.append(match.group(1))
    vllm_versions = list(dict.fromkeys(vllm_refs))
    version_targets = _version_targets_from_records(content, vllm_versions)

    # Never publish an unverified fix: a content failure of a test job with no
    # parsable pytest target makes `has_targets=false`, which skips the verify
    # job, and write-back treats "skipped" as green — a silent unverified push
    # (PR 24841).  Content with neither targets nor pre-commit findings has no
    # local gate either, so it is refused for the same reason.
    blind = [
        record["name"]
        for record in content
        if _is_test_job(record["name"]) and not record["targets"]
    ]
    if blind or not (targets or precommit_failed):
        detail = blind or [record["name"] for record in content]
        body = [
            "[Bot]: main2main fix: the failing check(s) below run tests, but no pytest target "
            "could be parsed from the evidence, so a fix could not be verified:",
            "",
        ]
        body += [f"- {name}" for name in detail]
        body += [
            "",
            "Nothing was pushed. Evidence read: "
            + "; ".join(
                f"{record['name']} = job log {record.get('bytes', 0)} byte(s) + "
                f"{len(record.get('artifact_logs') or [])} artifact log(s)"
                for record in content
            )
            + ". It stays on the runner (`/tmp/main2main-fix`); re-run `/main2main --fix` to "
            "collect it again, or repair manually.",
        ]
        comment(pr, "\n".join(body))
        _write_scan_evidence(
            evidence,
            _scan_document(
                pr, round_no, head_sha, pull["head"]["ref"], False, infra, unknown, notes, targets=targets
            ),
            records,
            superseded,
            cancelled,
        )
        print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
        return 1

    digest = _build_digest(content, infra, notes, artifacts_root)
    document = _scan_document(
        pr,
        round_no,
        head_sha,
        pull["head"]["ref"],
        True,
        infra,
        unknown,
        notes,
        digest=digest,
        targets=targets,
        precommit_failed=precommit_failed,
        vllm_versions=vllm_versions,
        version_targets=version_targets,
    )
    _write_scan_evidence(evidence, document, records, superseded, cancelled)

    body = f"[Bot]: main2main fix (round {round_no}): {len(content)} failing check(s) to repair"
    if targets:
        body += f", {len(targets)} failed test target(s)"
    if precommit_failed:
        body += "; pre-commit"
    if infra:
        body += f"; {len(infra)} environmental failure(s) reported only"
    if unknown:
        body += f"; {len(unknown)} unreadable log(s) reported only"
    body += ".\n\nFixing on a verification branch — the PR head only moves after the targeted verification passes."
    comment(pr, body)
    print(json.dumps({"ok": True, "has_fixables": True, "head_sha": head_sha}))
    return 0


def _artifact_names(artifacts_root: Path) -> list[str]:
    """Names of the downloaded bundles (the directories one level below a run)."""
    if not artifacts_root.is_dir():
        return []
    return sorted({path.name for path in artifacts_root.glob("run-*/*") if path.is_dir()})


# --- Apply stage ---


def _sync_fork_main(workspace: Path) -> str:
    """Fast-forward the fork's main to upstream main; return the SHA.

    ``_selected_tests.yaml`` rebases its checkout onto ``origin main`` — from
    a fork checkout that means the fork's main, so it has to carry the
    upstream state before verification runs.

    The fork's main is the flow's own mirror, so a diverged one is reset with a
    lease against the tip read first (the ref has a single writer, the flow's
    concurrency group).  No fetch is needed for that: ``ls-remote`` is one
    round trip and the tip is all the lease requires.
    """
    sha = fetch_upstream(workspace)
    fork_main = ls_remote(workspace, "refs/heads/main")
    if fork_main == sha:
        return sha
    if fork_main:
        lease = (f"--force-with-lease=refs/heads/main:{fork_main}",)
        what = "reset fork main"
    else:
        lease = ()
        what = "create fork main"
    git_net(
        workspace,
        "push",
        "--progress",
        *lease,
        "{url}",
        f"{sha}:refs/heads/main",
        what=what,
        timeout=PUSH_TIMEOUT,
    )
    return sha


def _read_pin(workspace: Path) -> str:
    """The PR's primary vLLM ref, used when the evidence named none."""
    try:
        return (workspace / VLLM_PIN_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return "main"


def _assert_targets_routed(workspace: Path, targets: list[str], groups: list[dict]) -> None:
    """Every failed target that still exists must land on a runner group.

    A fix may legitimately delete a broken test, so a target whose file the
    agent removed is accepted without a group; one that still exists must be
    verified or the write-back would ship an unverified fix.
    """
    routed: set[str] = set()
    files: set[str] = set()
    for group in groups:
        tests = group.get("tests", "")
        for test in tests.split() if isinstance(tests, str) else list(tests):
            routed.add(test)
            files.add(_node_file(test))
    for target in targets:
        if target in routed or _node_file(target) in files:
            continue
        if (workspace / _node_file(target)).exists():
            raise RuntimeError(f"failed target {target} was not routed onto any runner group")


def _collapse_groups(groups: list[dict]) -> list[dict]:
    """Merge every group of one card-type family into its largest runner.

    ``select_tests.py`` splits every partition into ``partition: count``
    load-balanced buckets — parallelism tuned for the full PR CI, where dozens
    of one-card tests amortize seven a2 slots.  A fix round verifies only the
    failed node ids, and the same fan-out turned its 15 targets into 24
    runner jobs (PR 24841 run 48033319467: 7 a2-1 + 5 a3-2 buckets, times
    the two vLLM versions the failures were seen on), each paying the full
    checkout/install setup.

    The collapse folds two levels at once, both automatic for future labels:

    * the buckets of one partition fold into that partition's runner;
    * the partitions of one card-type family fold onto the family's largest
      runner: ``a3-2`` + ``a3-4`` become one ``a3-4`` job, ``310p-1/2/4``
      become one ``310p-4`` job.  ``run_selected_tests.sh`` reads the card
      count only for log/cache naming — each target drives its own world
      size — and the labels of one family share their image tag and csrc
      cache target, so a 2-card target on the 4-card runner sees an
      identical environment.

    The family key is the partition name without its trailing card count
    (``a3-2`` -> ``a3``), so ``a3-8`` / ``a5-2`` / ``a5-8`` ... need no
    registration here, while distinct machine classes (``a3-800i`` vs
    ``a3-800t``) stay distinct partitions and never cross-merge.  A family
    that arrives as a single group keeps its own runner: a lone ``a3-2``
    set must not occupy a scarcer 4-card machine for no job-count gain.

    ``MAIN2MAIN_FIX_COLLAPSE_GROUPS=0`` restores the fan-out for a round
    whose failures are numerous enough to need the wall-clock parallelism.
    """
    if os.environ.get("MAIN2MAIN_FIX_COLLAPSE_GROUPS", "1") == "0":
        return groups

    def group_tests(group: dict) -> list[str]:
        tests = group.get("tests", "")
        return tests.split() if isinstance(tests, str) else [str(t) for t in tests]

    def family_key(group: dict) -> str:
        name = str(group.get("partition_name") or group.get("runner") or group.get("npu_type") or "?")
        return re.sub(r"-\d+$", "", name)

    def card_count(group: dict) -> int:
        try:
            return int(group.get("num_npus") or 0)
        except (TypeError, ValueError):
            return 0

    families: dict[str, dict] = {}
    order: list[str] = []
    for group in groups:
        key = family_key(group)
        if key not in families:
            first = dict(group)
            first["partition"] = "1-1"
            first["_tests"] = set(group_tests(group))
            families[key] = first
            order.append(key)
            continue
        current = families[key]
        current["_tests"].update(group_tests(group))
        if card_count(group) > card_count(current):
            # The larger runner of the family takes over: its identity
            # (runner label, image tag, csrc cache target) wins and the
            # accumulated test set rides along.
            larger = dict(group)
            larger["partition"] = "1-1"
            larger["_tests"] = current["_tests"]
            families[key] = larger

    result: list[dict] = []
    for key in order:
        merged = families[key]
        tests = merged.pop("_tests")
        merged["tests"] = " ".join(sorted(tests))
        result.append(merged)
    return result


def _route_targets(
    workspace: Path, targets: list[str], list_name: str = "failed-targets.txt"
) -> list[dict]:
    """Route the failed targets through the repo's own selection script.

    ``select_tests.py`` maps each target to the runner group CI itself uses
    (UT -> CPU pool, E2E -> the hardware it belongs to), so the hardware
    allocation stays with the repo's configuration instead of living here.

    The script writes ``key=value`` lines to ``$GITHUB_OUTPUT`` when that
    variable is set and to stdout otherwise — and the fix chain runs inside an
    Actions step, so the inherited environment would send ``test_groups`` to
    the workflow's output file and leave our parser with nothing (PR 24841
    round 1: "select_tests.py printed no test_groups output" after the agent
    had already fixed the tree).  The copy of the environment handed to the
    child therefore drops ``GITHUB_OUTPUT``.
    """
    if not targets:
        return []
    import importlib.util

    if importlib.util.find_spec("yaml") is None and not pip_install("pyyaml"):
        raise RuntimeError("pyyaml is not available for select_tests.py")
    if not (workspace / SELECT_TESTS).is_file():
        raise RuntimeError(f"{SELECT_TESTS} not found in the workspace")
    list_file = FIX_DIR / list_name
    list_file.parent.mkdir(parents=True, exist_ok=True)
    list_file.write_text("\n".join(targets) + "\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "GITHUB_OUTPUT"}
    result = subprocess.run(
        [sys.executable, SELECT_TESTS, "--test-list-file", str(list_file)],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(f"select_tests.py failed: {(result.stderr or result.stdout).strip()[-1000:]}")
    for line in result.stdout.splitlines():
        if line.startswith("test_groups="):
            raw = json.loads(line.partition("=")[2])
            groups = _collapse_groups(raw)
            if len(groups) < len(raw):
                print(
                    f"[main2main-pr] collapsed {len(raw)} runner group(s) into {len(groups)} "
                    "(one per card-type family, onto its largest runner; "
                    "MAIN2MAIN_FIX_COLLAPSE_GROUPS=0 restores the fan-out)",
                    file=sys.stderr,
                )
            _assert_targets_routed(workspace, targets, groups)
            return groups
    detail = f"{result.stdout}\n{result.stderr}".strip()[-1500:] or "no output at all"
    raise RuntimeError(f"select_tests.py printed no test_groups output:\n{detail}")


def _precommit_argv() -> list[str]:
    which = shutil.which("pre-commit")
    return [which] if which else [sys.executable, "-m", "pre_commit"]


def _run_precommit(workspace: Path) -> tuple[bool, str]:
    """One pre-commit pass over the whole tree, mirroring the CI lint job."""
    env = dict(os.environ)
    env.setdefault("SHELLCHECK_OPTS", "--exclude=SC2046,SC2006,SC2086")
    env.setdefault("GOPROXY", "https://repo.huaweicloud.com/repository/goproxy/")
    env.setdefault("GONOSUMDB", "*")
    try:
        result = subprocess.run(
            [*(_precommit_argv()), "run", "--all-files", "--hook-stage", "manual", "--show-diff-on-failure"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=1800,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return True, f"skipped (pre-commit could not run: {exc})"
    output = f"{result.stdout}\n{result.stderr}"
    if result.returncode == 0:
        return True, "pre-commit passed"
    if not _HOOK_FAILURE_RE.search(output):
        # A failing run without a single hook finding is an environment
        # failure (hook installation, missing binaries); the upstream
        # pre-commit job stays the gate.
        return True, f"skipped (pre-commit could not run: {output.strip()[-800:]})"
    return False, output.strip()[-4000:]


def verify_precommit(workspace: Path) -> tuple[bool, str]:
    """Run the repo's pre-commit hooks on the whole tree.

    Auto-fixing hooks (``ruff --fix``, codespell ``--fix``, ...) rewrite
    files on a failing run, so a failed first pass that changed the tree gets
    one immediate second pass before the caller decides.
    """
    if shutil.which("pre-commit") is None and not pip_install("pre-commit"):
        return True, "skipped (pre-commit not installable; the CI pre-commit job remains the gate)"
    ok, output = _run_precommit(workspace)
    if not ok and changed_paths(workspace):
        ok, output = _run_precommit(workspace)
    return ok, output


def _fail(pr: int, body: str, reason: str) -> int:
    """Comment the stage failure, echo it to the job log, and exit non-zero.

    The workflow captures the stage's stdout (``RESULT=$(python3 -m ...)``), so
    a failure reported only through the PR comment leaves the job log ending in
    silence — PR 24841 round 1 died right after "fetch ... ok" and the cause
    had to be inferred.  Every comment-and-stop branch goes through here.
    """
    comment(pr, body)
    print(f"[main2main-pr] {reason}", file=sys.stderr)
    return 1


def _version_target_map(scan: dict) -> dict[str, list[str]] | None:
    """Return the scan's per-version target map when it fully covers the targets.

    An absent, empty or partial map (an old evidence round, a version that
    could not be resolved for every record) falls back to the flat
    cross-version verification instead of silently skipping a target's
    verification.
    """
    mapping = scan.get("version_targets")
    if not isinstance(mapping, dict) or not mapping:
        return None
    covered = {target for targets in mapping.values() for target in targets}
    if not covered or not set(scan.get("targets") or []) <= covered:
        return None
    return mapping


def _targets_list_name(version: str) -> str:
    """Evidence file name for one version's routing input."""
    safe = re.sub(r"[^0-9A-Za-z._-]+", "-", version).strip("-") or "unknown"
    return f"failed-targets-{safe}.txt"


def _route_for_verification(workspace: Path, scan: dict) -> tuple[list[dict], list[dict], list[str]]:
    """Route the failed targets, per vLLM version when the scan associated them.

    Returns ``(groups, verify_matrix, vllm_versions)``:

    * ``groups`` is the collapsed union of every version's groups — the
      shape the pre-matrix workflow yaml consumed, kept so the rollout is
      backward compatible (the old yaml cross-products it over all
      versions exactly as before);
    * ``verify_matrix`` is one entry per version leg, each carrying only
      the groups of the targets that failed on THAT version, as the
      matrix-include payload the verify job fans out on;
    * ``vllm_versions`` stays the flat version list for the same legacy
      consumers.

    ``MAIN2MAIN_FIX_SCOPED_VERSIONS=0`` restores the cross product: every
    version verifies the union of the failed targets.
    """
    targets = list(scan.get("targets") or [])
    scoped = os.environ.get("MAIN2MAIN_FIX_SCOPED_VERSIONS", "1") != "0"
    mapping = _version_target_map(scan) if scoped else None
    if mapping:
        groups: list[dict] = []
        verify_matrix: list[dict] = []
        for version, version_targets in mapping.items():
            if not version_targets:
                # A version with no attributed target has nothing to verify.
                continue
            version_groups = _route_targets(workspace, version_targets, list_name=_targets_list_name(version))
            verify_matrix.append(
                {
                    "vllm_version": version,
                    "test_groups": json.dumps(version_groups, separators=(",", ":")),
                }
            )
            print(
                f"[main2main-pr] apply: routed {len(version_targets)} target(s) on vllm@{version} "
                f"into {len(version_groups)} group(s)",
                file=sys.stderr,
            )
            groups.extend(version_groups)
        # Re-collapse so the legacy output stays one group per family with
        # the union of the tests, not one per (family, version).
        return _collapse_groups(groups), verify_matrix, list(mapping)
    groups = _route_targets(workspace, targets)
    vllm_versions = list(scan.get("vllm_versions") or []) or [_read_pin(workspace)]
    union = json.dumps(groups, separators=(",", ":"))
    verify_matrix = [{"vllm_version": version, "test_groups": union} for version in vllm_versions]
    return groups, verify_matrix, vllm_versions


def apply_stage(pr: int, round_no: int, workspace: Path, evidence_root: Path | None = None) -> int:
    """Fix the failures, verify the cheap gates, publish the verify branch."""
    evidence_root = evidence_root or EVIDENCE_DIR
    pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{pr}"])
    eligible, reason = is_auto_pr(pull)
    if not eligible:
        comment(pr, f"[Bot]: main2main fix refused: {reason}.")
        print(f"[main2main-pr] refused: {reason}", file=sys.stderr)
        return 1
    try:
        scan = json.loads((evidence_root / "scan.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(
            pr,
            f"[Bot]: main2main fix found no scan evidence.\n\n```\n{exc}\n```",
            f"no scan evidence at {evidence_root / 'scan.json'}: {exc}",
        )

    if round_no <= 1:
        try:
            prepare_workspace(workspace, pull)
        except Exception as exc:  # noqa: BLE001 - a broken checkout is reported, not retried blindly
            return _fail(
                pr,
                f"[Bot]: main2main fix could not prepare the PR workspace.\n\n```\n{exc}\n```",
                f"prepare workspace failed: {exc}",
            )
    else:
        previous = VERIFY_BRANCH_TEMPLATE.format(pr=pr, round=round_no - 1)
        try:
            prepare_workspace(workspace, pull, ref=previous)
        except Exception as exc:  # noqa: BLE001 - a broken checkout is reported, not retried blindly
            return _fail(
                pr,
                f"[Bot]: main2main fix round {round_no} could not continue from `{previous}`.\n\n"
                f"```\n{exc}\n```",
                f"prepare workspace on {previous} failed: {exc}",
            )

    # The evidence rides inside the workspace so the agent can read it; it
    # is removed again before anything is committed.
    evidence_in_tree = workspace / EVIDENCE_SUBDIR
    if evidence_in_tree.exists():
        shutil.rmtree(evidence_in_tree)
    shutil.copytree(evidence_root, evidence_in_tree)

    # What the agent starts from: a commit it makes itself (against the
    # prompt) is folded back with a soft reset before "no changes" is decided.
    entry = entry_sha(workspace)
    ci_snapshot = snapshot_ci_config(workspace)
    FIX_SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIX_SUMMARY_FILE.unlink(missing_ok=True)
    model = os.environ.get("MAIN2MAIN_MODEL", DEFAULT_MODEL)
    prompt = build_fix_prompt(scan, round_no, workspace=workspace)
    try:
        result = run_agent(prompt, workspace, model)
    except subprocess.TimeoutExpired:
        return _fail(
            pr,
            "[Bot]: main2main fix agent timed out; no changes were pushed.",
            "fix agent timed out",
        )
    except OSError as exc:
        return _fail(
            pr,
            f"[Bot]: main2main fix agent could not be launched.\n\n```\n{exc}\n```",
            f"fix agent could not be launched: {exc}",
        )
    write_trace(result.stdout, evidence_root / f"agent-trace-r{round_no}.jsonl")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "no output").strip()[-2000:]
        return _fail(
            pr,
            f"[Bot]: main2main fix agent failed (exit {result.returncode}).\n\n```\n{detail}\n```",
            f"fix agent failed (exit {result.returncode}): {detail[-500:]}",
        )
    recovered = recover_agent_commit(workspace, entry)
    if recovered:
        print(f"[main2main-pr] {recovered}", file=sys.stderr)

    blocked = drop_ci_changes(workspace, ci_snapshot)
    if blocked:
        return _fail(
            pr,
            "[Bot]: the main2main fix agent edited CI configuration "
            f"({', '.join(blocked)}). Those edits were discarded and nothing was pushed; "
            "CI changes need a human pull request.",
            f"agent edited CI configuration: {', '.join(blocked)}",
        )

    ok, note = lint_gate(workspace)
    if not ok:
        return _fail(
            pr,
            f"[Bot]: main2main fix: ruff still fails after the auto-fix; nothing was pushed.\n\n```\n{note}\n```",
            f"ruff still fails: {note.strip()[-500:]}",
        )

    ok, gate_output = verify_precommit(workspace)
    if not ok:
        # One bounded in-job retry: hand the gate output back to the agent.
        try:
            retry = run_agent(
                build_fix_prompt(scan, round_no, gate_retry=gate_output, workspace=workspace),
                workspace,
                model,
            )
            write_trace(retry.stdout, evidence_root / f"agent-trace-r{round_no}-retry.jsonl")
            if retry.returncode == 0:
                recover_agent_commit(workspace, entry)
            else:
                print("[main2main-pr] fix retry agent failed; the gate decides", file=sys.stderr)
        except (subprocess.TimeoutExpired, OSError) as exc:
            print(f"[main2main-pr] fix retry agent launch failed: {exc}", file=sys.stderr)
        drop_ci_changes(workspace, ci_snapshot)
        ok, gate_output = verify_precommit(workspace)
        if not ok:
            return _fail(
                pr,
                "[Bot]: main2main fix: the pre-commit gates still fail after the auto-fix and "
                "one agent retry; nothing was pushed.\n\n```\n" + gate_output.strip()[-2000:] + "\n```",
                f"pre-commit gates still fail: {gate_output.strip()[-500:]}",
            )

    shutil.rmtree(evidence_in_tree, ignore_errors=True)
    paths = changed_paths(workspace)
    summary = str(load_fix_summary().get("summary", ""))
    if not paths:
        body = "[Bot]: the main2main fix agent made no code changes, so nothing was pushed."
        if summary:
            body += f"\n\n{summary}"
        body += "\n\n" + no_changes_report(workspace, entry, result, evidence_root)
        return _fail(pr, body, "the agent left no tree change; see no-changes.md")

    new_sha = commit_changes(workspace, f"fix: repair main2main CI failures (round {round_no})")
    verify_branch = VERIFY_BRANCH_TEMPLATE.format(pr=pr, round=round_no)

    try:
        # Routing runs before anything is published: an unroutable target
        # means the verification could never be targeted, so there is no
        # point leaving a branch behind.
        groups, verify_matrix, vllm_versions = _route_for_verification(workspace, scan)
        base_sha = _sync_fork_main(workspace)
        git_net(
            workspace,
            "push",
            "--progress",
            "--force",
            "{url}",
            f"HEAD:refs/heads/{verify_branch}",
            what=f"publish {verify_branch}",
            timeout=PUSH_TIMEOUT,
        )
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        return _fail(
            pr,
            f"[Bot]: main2main fix could not route or publish the verification branch.\n\n```\n{exc}\n```",
            f"route/publish failed: {exc}",
        )

    print(
        f"[main2main-pr] apply: published {verify_branch} ({new_sha[:12]}) on fork main "
        f"{base_sha[:12]}; {len(groups)} routed group(s) for {len(scan.get('targets', []))} target(s) "
        f"over {len(verify_matrix)} version leg(s)",
        file=sys.stderr,
    )

    print(
        json.dumps(
            {
                "ok": True,
                "head_sha": scan.get("head_sha") or pull["head"]["sha"],
                "pr_branch": pull["head"]["ref"],
                "verify_branch": verify_branch,
                "verify_sha": new_sha,
                "test_groups": json.dumps(groups, separators=(",", ":")),
                "verify_matrix": verify_matrix,
                "has_targets": bool(groups),
                "vllm_versions": json.dumps(vllm_versions),
                "base_sha": base_sha,
                "head_repo": AUTO_HEAD_REPO,
                "summary": summary[:4000],
                "targets": "\n".join(scan.get("targets", []))[:4000],
            }
        )
    )
    return 0


# --- Write-back stage ---


def _report_verify_failure(pr: int, round_no: int, run_id: str) -> int:
    failed = _failed_from_run(GITHUB_REPO, run_id) if run_id else []
    names = [job["name"] for job in failed][:10] or ["(failed jobs unavailable)"]
    body = [
        f"[Bot]: main2main fix (round {round_no}): the targeted verification failed.",
        "",
    ]
    body += [f"- {name}" for name in names]
    if run_id:
        body += ["", f"Verification run: https://github.com/{GITHUB_REPO}/actions/runs/{run_id}"]
    if round_no >= MAX_ROUNDS:
        body += [
            "",
            "The retry budget is exhausted; the PR head was left untouched and needs manual attention.",
        ]
        return _fail(pr, "\n".join(body), f"verification failed and round {round_no} is the last one")
    body += ["", f"Starting round {round_no + 1} with the new evidence automatically."]
    comment(pr, "\n".join(body))
    gh_json(
        [f"repos/{GITHUB_REPO}/actions/workflows/{COMMAND_WORKFLOW}/dispatches"],
        payload={
            "ref": "main",
            "inputs": {"pr": str(pr), "round": str(round_no + 1), "source-run-id": run_id},
        },
    )
    return 1


def writeback_stage(
    pr: int,
    round_no: int,
    verify_result: str,
    head_sha: str,
    verify_branch: str,
    verify_sha: str,
    run_id: str,
) -> int:
    """Move the verified branch onto the PR, or report and retry."""
    pull = gh_json([f"repos/{GITHUB_REPO}/pulls/{pr}"])
    eligible, reason = is_auto_pr(pull)
    if not eligible:
        comment(pr, f"[Bot]: main2main fix refused: {reason}.")
        print(f"[main2main-pr] refused: {reason}", file=sys.stderr)
        return 1

    if verify_result not in ("success", "skipped"):
        return _report_verify_failure(pr, round_no, run_id)

    pr_branch = pull["head"]["ref"]
    # The lease pins the PR head the scan saw; an empty value would silently
    # degrade the push to an unconditional force.
    head_sha = head_sha or pull["head"]["sha"]
    workspace = DEFAULT_WORKSPACE
    try:
        prepare_workspace(workspace, pull, ref=verify_branch)
        actual = git(workspace, "rev-parse", "HEAD").strip()
        if verify_sha and actual != verify_sha:
            raise RuntimeError(f"verification branch moved from {verify_sha[:12]} to {actual[:12]}")
        push_with_lease(workspace, pr_branch, head_sha)
    except Exception as exc:  # noqa: BLE001 - a rejected lease is reported, not retried blindly
        return _fail(
            pr,
            "[Bot]: main2main fix could not write the verified branch back to the PR "
            f"(the PR head may have moved).\n\n```\n{exc}\n```",
            f"write-back failed: {exc}",
        )

    baseline_updated, baseline_note = update_baseline_if_current(workspace)
    rearm_ci(pr)
    body = (
        f"[Bot]: main2main fix (round {round_no}) completed.\n\n"
        f"- new head: `{(verify_sha or 'unknown')[:12]}` (verified on `{verify_branch}`)\n"
        f"- baseline: {baseline_note}\n\n"
        "The full CI has been re-armed on the new head and stays the final gate."
    )
    comment(pr, body)
    if baseline_updated:
        comment(pr, f"[Bot]: main2main baseline {baseline_note}.")
    return 0
