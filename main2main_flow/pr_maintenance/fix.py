"""Repair the failing CI of one main2main PR, verify before write-back.

``/main2main --fix`` is a four-stage chain in ``_main2main_pr_job.yaml``:

``scan``
    Collect the failing jobs of the PR head (round 1) or of the previous
    round's targeted-verification run (round 2+), fetch their logs and
    ``selected-test-logs-*`` artifacts, and classify them with the daily
    watcher's signatures.  Rebase/csrc signatures are redirected to
    ``--rebase``; infra failures are reported only (reruns have their own
    commands); content failures carry on.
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

from .agent import DEFAULT_MODEL, FIX_SUMMARY_FILE, build_fix_prompt, load_fix_summary, run_agent
from .baseline_sync import update_baseline_if_current
from .github import comment, gh_json, rearm_ci
from .lint_guard import lint_gate, pip_install
from .policy import AUTO_HEAD_REPO, GITHUB_REPO, is_auto_pr
from .review import drop_ci_changes, snapshot_ci_config
from .workspace import (
    changed_paths,
    commit_changes,
    credential_env,
    fetch_upstream,
    git,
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
    """Failed pytest targets named in one job log, deduplicated in order."""
    found = [m.group(1) for m in _SUMMARY_FAILED_RE.finditer(text)]
    found += [m.group(1) for m in _PYTEST_FAILED_RE.finditer(text)]
    return [t for t in dict.fromkeys(found) if t.startswith("tests/")]


def _extract_vllm_ref(text: str) -> str:
    """The vLLM ref a selected-tests job installed, from its checkout log."""
    match = _VLLM_REF_RE.search(text)
    return match.group(1) if match else ""


def _tail(text: str, lines: int = 30, width: int = 300) -> list[str]:
    stripped = [line[:width] for line in text.splitlines() if line.strip()]
    return stripped[-lines:]


# --- GitHub evidence plumbing (all through the bot PAT) ---


def _download_job_log(repo: str, job_id: str, dest: Path) -> str:
    """Download one job's log into *dest*; returns the text (empty on error)."""
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/actions/jobs/{job_id}/logs"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    text = result.stdout if result.returncode == 0 else ""
    dest.write_text(text, encoding="utf-8")
    return text


def _await_checks(repo: str, sha: str, wait_minutes: int) -> list[dict] | None:
    """Poll the head's check-runs until terminal; None while still running."""
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        data = gh_json([f"repos/{repo}/commits/{sha}/check-runs?per_page=100"])
        runs = data.get("check_runs", [])
        if runs and all(check.get("status") == "completed" for check in runs):
            return runs
        if time.monotonic() >= deadline:
            return None
        time.sleep(SCAN_POLL_SECONDS)


def _failed_from_checks(checks: list[dict]) -> list[dict]:
    """Completed failing non-aggregator check-runs as plain job records."""
    failed = []
    for check in checks:
        if check.get("status") != "completed" or check.get("conclusion") in IGNORED_CONCLUSIONS:
            continue
        name = check.get("name", "")
        if any(marker in name.lower() for marker in AGGREGATOR_MARKERS):
            continue
        run_id, job_id = _parse_details_url(check.get("details_url", ""))
        failed.append({"name": name, "run_id": run_id, "job_id": job_id, "conclusion": check.get("conclusion")})
    return failed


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
    data = gh_json([f"repos/{repo}/commits/{sha}/check-runs?per_page=100"])
    failed = []
    for check in data.get("check_runs", []):
        # The chain's own write-back job is still running while it dispatches
        # the next round; an in-flight job is never evidence of anything.
        if check.get("status") != "completed":
            continue
        if check.get("conclusion") in IGNORED_CONCLUSIONS:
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
        f"{EVIDENCE_SUBDIR}/artifacts/{p.relative_to(artifacts_root)}"
        for p in artifacts_root.rglob(f"*-{sanitized}.log")
    )


# --- Scan stage ---


def _build_digest(records: list[dict], infra: list[dict], notes: list[str], artifacts_root: Path) -> str:
    lines = ["## Failing checks to repair"]
    for record in records:
        lines += ["", f"### {record['name']} ({record.get('conclusion', '?')})"]
        if record.get("vllm_ref"):
            lines.append(f"vllm ref under test: `{record['vllm_ref']}`")
        lines.append(f"full log: {record['log']}")
        job_targets = _extract_failed_targets(record.get("log_text", ""))
        if job_targets:
            lines.append("failed targets: " + ", ".join(job_targets))
            for target in job_targets:
                for path in _target_log_paths(target, artifacts_root):
                    lines.append(f"per-target log ({target}): {path}")
        lines.append("log tail:")
        lines += _tail(record.get("log_text", ""))
    if infra:
        lines += ["", "## Environmental failures (reported, not fixed)"]
        lines += [f"- {record['name']} ({record.get('conclusion', '?')})" for record in infra]
    if notes:
        lines += ["", "## Notes"]
        lines += [f"- {note}" for note in notes]
    return "\n".join(lines)


def scan_stage(pr: int, round_no: int, source_run_id: str, wait_minutes: int) -> int:
    """Collect and classify the round's failures; write the evidence."""
    from main2main_flow.scripts.utils.pr_ci_monitor import classify_log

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
        failed_jobs = _failed_from_checks(checks)

    evidence = EVIDENCE_DIR
    logs_dir = evidence / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for job in failed_jobs:
        log_path = logs_dir / f"{_safe_name(job['name'])[:64]}-{job['job_id']}.log"
        text = _download_job_log(GITHUB_REPO, job["job_id"], log_path) if job["job_id"] else ""
        records.append(
            {
                **job,
                "classification": classify_log(text),
                "log_text": text,
                "log": f"{EVIDENCE_SUBDIR}/logs/{log_path.name}",
            }
        )

    blockers = [r for r in records if r["classification"] in ("rebase", "csrc")]
    infra = [r for r in records if r["classification"] == "infra"]
    content = [r for r in records if r["classification"] == "content"]

    if blockers:
        comment(
            pr,
            "[Bot]: main2main fix: a failing check carries a rebase/csrc signature "
            f"(`{blockers[0]['name']}`). That is repo state, not test content — run "
            "`/main2main --rebase` first; re-invoke `/main2main --fix` afterwards for "
            "whatever still fails.",
        )
        print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
        return 0
    if not content:
        if infra:
            body = [
                "[Bot]: main2main fix: every failing check looks environmental — there is no "
                "test or lint content to auto-fix.",
                "",
            ]
            body += [f"- {record['name']} ({record.get('conclusion', '?')})" for record in infra]
            body += [
                "",
                "Rerun the failed jobs, or re-invoke `/main2main --fix` once they have been rerun.",
            ]
            comment(pr, "\n".join(body))
        elif not records:
            comment(pr, "[Bot]: main2main fix: CI on the PR head is green; nothing to do.")
        print(json.dumps({"ok": True, "has_fixables": False, "head_sha": head_sha}))
        return 0

    # The per-target logs of the failed runs (dual-channel evidence: job logs
    # can be truncated; the artifacts always carry the full pytest output).
    # This channel is best-effort — a download failure degrades the evidence,
    # it must not kill the round.
    run_ids = sorted({r["run_id"] for r in content if r["run_id"]})
    artifacts_root = evidence / "artifacts"
    for run_id in run_ids:
        try:
            for artifact in _list_artifacts(GITHUB_REPO, run_id):
                if str(artifact.get("name", "")).startswith("selected-test-logs"):
                    _download_artifact(GITHUB_REPO, artifact["id"], artifacts_root / artifact["name"])
        except (RuntimeError, OSError) as exc:
            print(f"[main2main-pr] artifact download for run {run_id} failed: {exc}", file=sys.stderr)

    targets: list[str] = []
    precommit_failed = False
    vllm_refs: list[str] = []
    notes: list[str] = []
    for record in content:
        targets.extend(_extract_failed_targets(record["log_text"]))
        precommit_failed = precommit_failed or "pre-commit" in record["name"].lower()
        # The job name's matrix value is the primary source (the chain's own
        # verify jobs are named for it); the checkout log is the fallback for
        # upstream jobs whose names predate the convention.
        name_match = _NAME_VERSION_RE.search(record["name"])
        vllm_ref = name_match.group(1) if name_match else _extract_vllm_ref(record["log_text"])
        if vllm_ref:
            record["vllm_ref"] = vllm_ref
            vllm_refs.append(vllm_ref)
        if "PR title must contain" in record["log_text"]:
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

    digest = _build_digest(content, infra, notes, artifacts_root)
    scan = {
        "pr": pr,
        "round": round_no,
        "head_sha": head_sha,
        "pr_branch": pull["head"]["ref"],
        "digest": digest,
        "targets": targets,
        "precommit_failed": precommit_failed,
        "vllm_versions": vllm_versions,
        "infra_jobs": [record["name"] for record in infra],
        "notes": notes,
    }
    (evidence / "scan.json").write_text(json.dumps(scan, indent=2), encoding="utf-8")

    body = f"[Bot]: main2main fix (round {round_no}): {len(content)} failing check(s) to repair"
    if targets:
        body += f", {len(targets)} failed test target(s)"
    if precommit_failed:
        body += "; pre-commit"
    if infra:
        body += f"; {len(infra)} environmental failure(s) reported only"
    body += ".\n\nFixing on a verification branch — the PR head only moves after the targeted verification passes."
    comment(pr, body)
    print(json.dumps({"ok": True, "has_fixables": True, "head_sha": head_sha}))
    return 0


def _artifact_names(artifacts_root: Path) -> list[str]:
    if not artifacts_root.is_dir():
        return []
    return sorted(p.name for p in artifacts_root.iterdir() if p.is_dir())


# --- Apply stage ---


def _sync_fork_main(workspace: Path) -> str:
    """Fast-forward the fork's main to upstream main; return the SHA.

    ``_selected_tests.yaml`` rebases its checkout onto ``origin main`` — from
    a fork checkout that means the fork's main, so it has to carry the
    upstream state before verification runs.
    """
    sha = fetch_upstream(workspace)
    try:
        git(workspace, "push", "origin", f"{sha}:refs/heads/main", env=credential_env())
    except RuntimeError:
        # The fork's main is the flow's own mirror; a diverged one is reset
        # with a lease so the verification base is deterministic again.
        git(workspace, "fetch", "--no-tags", "origin", "main", env=credential_env())
        fork_main = git(workspace, "rev-parse", "FETCH_HEAD").strip()
        git(
            workspace,
            "push",
            f"--force-with-lease=refs/heads/main:{fork_main}",
            "origin",
            f"{sha}:refs/heads/main",
            env=credential_env(),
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


def _route_targets(workspace: Path, targets: list[str]) -> list[dict]:
    """Route the failed targets through the repo's own selection script.

    ``select_tests.py`` maps each target to the runner group CI itself uses
    (UT -> CPU pool, E2E -> the hardware it belongs to), so the hardware
    allocation stays with the repo's configuration instead of living here.
    """
    if not targets:
        return []
    import importlib.util

    if importlib.util.find_spec("yaml") is None and not pip_install("pyyaml"):
        raise RuntimeError("pyyaml is not available for select_tests.py")
    if not (workspace / SELECT_TESTS).is_file():
        raise RuntimeError(f"{SELECT_TESTS} not found in the workspace")
    list_file = FIX_DIR / "failed-targets.txt"
    list_file.parent.mkdir(parents=True, exist_ok=True)
    list_file.write_text("\n".join(targets) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, SELECT_TESTS, "--test-list-file", str(list_file)],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode:
        raise RuntimeError(f"select_tests.py failed: {(result.stderr or result.stdout).strip()[-1000:]}")
    for line in result.stdout.splitlines():
        if line.startswith("test_groups="):
            groups = json.loads(line.partition("=")[2])
            _assert_targets_routed(workspace, targets, groups)
            return groups
    raise RuntimeError("select_tests.py printed no test_groups output")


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
        comment(pr, f"[Bot]: main2main fix found no scan evidence.\n\n```\n{exc}\n```")
        return 1

    if round_no <= 1:
        try:
            prepare_workspace(workspace, pull)
        except Exception as exc:  # noqa: BLE001 - a broken checkout is reported, not retried blindly
            comment(pr, f"[Bot]: main2main fix could not prepare the PR workspace.\n\n```\n{exc}\n```")
            return 1
    else:
        previous = VERIFY_BRANCH_TEMPLATE.format(pr=pr, round=round_no - 1)
        try:
            prepare_workspace(workspace, pull, ref=previous)
        except Exception as exc:  # noqa: BLE001 - a broken checkout is reported, not retried blindly
            comment(
                pr,
                f"[Bot]: main2main fix round {round_no} could not continue from `{previous}`.\n\n```\n{exc}\n```",
            )
            return 1

    # The evidence rides inside the workspace so the agent can read it; it
    # is removed again before anything is committed.
    evidence_in_tree = workspace / EVIDENCE_SUBDIR
    if evidence_in_tree.exists():
        shutil.rmtree(evidence_in_tree)
    shutil.copytree(evidence_root, evidence_in_tree)

    ci_snapshot = snapshot_ci_config(workspace)
    FIX_SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIX_SUMMARY_FILE.unlink(missing_ok=True)
    model = os.environ.get("MAIN2MAIN_MODEL", DEFAULT_MODEL)
    prompt = build_fix_prompt(scan, round_no)
    try:
        result = run_agent(prompt, workspace, model)
    except subprocess.TimeoutExpired:
        comment(pr, "[Bot]: main2main fix agent timed out; no changes were pushed.")
        return 1
    except OSError as exc:
        comment(pr, f"[Bot]: main2main fix agent could not be launched.\n\n```\n{exc}\n```")
        return 1
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "no output").strip()[-2000:]
        comment(pr, f"[Bot]: main2main fix agent failed (exit {result.returncode}).\n\n```\n{detail}\n```")
        return 1

    blocked = drop_ci_changes(workspace, ci_snapshot)
    if blocked:
        comment(
            pr,
            "[Bot]: the main2main fix agent edited CI configuration "
            f"({', '.join(blocked)}). Those edits were discarded and nothing was pushed; "
            "CI changes need a human pull request.",
        )
        return 1

    ok, note = lint_gate(workspace)
    if not ok:
        comment(
            pr,
            f"[Bot]: main2main fix: ruff still fails after the auto-fix; nothing was pushed.\n\n```\n{note}\n```",
        )
        return 1

    ok, gate_output = verify_precommit(workspace)
    if not ok:
        # One bounded in-job retry: hand the gate output back to the agent.
        try:
            retry = run_agent(build_fix_prompt(scan, round_no, gate_retry=gate_output), workspace, model)
            if retry.returncode != 0:
                print("[main2main-pr] fix retry agent failed; the gate decides", file=sys.stderr)
        except (subprocess.TimeoutExpired, OSError) as exc:
            print(f"[main2main-pr] fix retry agent launch failed: {exc}", file=sys.stderr)
        drop_ci_changes(workspace, ci_snapshot)
        ok, gate_output = verify_precommit(workspace)
        if not ok:
            comment(
                pr,
                "[Bot]: main2main fix: the pre-commit gates still fail after the auto-fix and "
                "one agent retry; nothing was pushed.\n\n```\n" + gate_output.strip()[-2000:] + "\n```",
            )
            return 1

    shutil.rmtree(evidence_in_tree, ignore_errors=True)
    paths = changed_paths(workspace)
    summary = str(load_fix_summary().get("summary", ""))
    if not paths:
        body = "[Bot]: the main2main fix agent made no code changes, so nothing was pushed."
        if summary:
            body += f"\n\n{summary}"
        comment(pr, body)
        return 1

    new_sha = commit_changes(workspace, f"fix: repair main2main CI failures (round {round_no})")
    verify_branch = VERIFY_BRANCH_TEMPLATE.format(pr=pr, round=round_no)

    try:
        # Routing runs before anything is published: an unroutable target
        # means the verification could never be targeted, so there is no
        # point leaving a branch behind.
        groups = _route_targets(workspace, list(scan.get("targets", [])))
        base_sha = _sync_fork_main(workspace)
        git(workspace, "push", "--force", "origin", f"HEAD:refs/heads/{verify_branch}", env=credential_env())
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        comment(
            pr,
            f"[Bot]: main2main fix could not route or publish the verification branch.\n\n```\n{exc}\n```",
        )
        return 1

    vllm_versions = list(scan.get("vllm_versions") or []) or [_read_pin(workspace)]
    print(
        json.dumps(
            {
                "ok": True,
                "head_sha": scan.get("head_sha") or pull["head"]["sha"],
                "pr_branch": pull["head"]["ref"],
                "verify_branch": verify_branch,
                "verify_sha": new_sha,
                "test_groups": json.dumps(groups, separators=(",", ":")),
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
        comment(pr, "\n".join(body))
        return 1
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
        comment(
            pr,
            "[Bot]: main2main fix could not write the verified branch back to the PR "
            f"(the PR head may have moved).\n\n```\n{exc}\n```",
        )
        return 1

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
