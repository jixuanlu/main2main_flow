# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Fix-chain tests for the main2main PR maintenance commands."""

import json
import subprocess

import pytest

import main2main_flow.scripts.utils.pr_ci_monitor as monitor
from main2main_flow.pr_maintenance import agent, fix


def pull(**changes):
    payload = {
        "state": "open",
        "labels": [{"name": "main2main"}],
        "user": {"login": "submitter-dev"},
        "head": {"repo": {"full_name": "submitter-dev/vllm-ascend"}, "ref": "main2main_auto", "sha": "abc"},
        "draft": True,
        "mergeable": False,
        "mergeable_state": "dirty",
    }
    return payload | changes


class _AgentResult:
    returncode = 0
    stdout = ""
    stderr = ""


def check(name, conclusion, run_id, job_id, status="completed"):
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "details_url": f"https://github.com/vllm-project/vllm-ascend/actions/runs/{run_id}/job/{job_id}",
    }


PRECOMMIT_LOG = "feature.py:1:8: F401 [*] unused import\n- Hook id: ruff\n"
E2E_LOG = (
    "From https://github.com/vllm-project/vllm\n"
    " * tag v0.34.0 -> FETCH_HEAD\n"
    "=== TEST SUMMARY ===\n"
    "  FAILED: tests/e2e/foo.py::test_bar\n"
    "    log: /tmp/selected-tests-910b4-2card/1-e2e_foo.py__test_bar.log\n"
    "  FAILED: tests/ut/test_baz.py\n"
    "  PASSED: tests/e2e/other.py\n"
    "1 failed, 2 passed\n"
    "FAILED tests/e2e/foo.py::test_bar - assert False\n"
)
# The real selected-tests log: `run_selected_tests.sh` runs
# `pytest -sv --color=yes`, so every marker is wrapped in ANSI SGR sequences.
ANSI_FAILED_LOG = (
    "From https://github.com/vllm-project/vllm\n"
    " * commit 978ffa43bafcb845155318edb792259d56d09106 -> FETCH_HEAD\n"
    "\x1b[36m\x1b[1m==================== short test summary info ====================\x1b[0m\n"
    "\x1b[31mFAILED\x1b[0m tests/ut/models/test_hybrid_block_size_contract.py::"
    "\x1b[1mtest_qwen38_27b_mamba_state_page_size[1-3207168]\x1b[0m - "
    "AttributeError: 'types.SimpleNamespace' object has no attribute 'use_replayssm'\n"
    "\x1b[31m==== \x1b[31m\x1b[1m1 failed\x1b[0m, \x1b[32m28178 passed\x1b[0m"
    "\x1b[31m in 593.02s\x1b[0m\x1b[31m ====\x1b[0m\n"
)


# --- Pure helpers ---


def test_parse_details_url():
    url = "https://github.com/vllm-project/vllm-ascend/actions/runs/47506224546/job/135641197647"
    assert fix._parse_details_url(url) == ("47506224546", "135641197647")
    assert fix._parse_details_url("") == ("", "")
    assert fix._parse_details_url(None) == ("", "")


def test_sanitize_target_mirrors_run_selected_tests_sh():
    # run_selected_tests.sh: strip "tests/", strip a trailing ".py", then
    # every character outside [a-zA-Z0-9_.-] — including "/" — becomes one
    # underscore, so the log name is always a flat file name.
    assert fix._sanitize_target("tests/e2e/foo.py::test_bar") == "e2e_foo.py__test_bar"
    assert fix._sanitize_target("tests/ut/test_baz.py") == "ut_test_baz"
    assert fix._sanitize_target("tests/e2e/foo.py") == "e2e_foo"


def test_extract_failed_targets_reads_both_channels_and_dedups():
    text = E2E_LOG + "FAILED tests/ut/test_qux.py::test_n\nFAILED some/other/target.py\n"
    assert fix._extract_failed_targets(text) == [
        "tests/e2e/foo.py::test_bar",
        "tests/ut/test_baz.py",
        "tests/ut/test_qux.py::test_n",
    ]


def test_extract_failed_targets_survives_the_colored_ci_log():
    # PR 24841: pytest runs with --color=yes, so `^FAILED` never matched and
    # the round produced zero targets -> verify skipped -> unverified push.
    assert fix._extract_failed_targets(ANSI_FAILED_LOG) == [
        "tests/ut/models/test_hybrid_block_size_contract.py::test_qwen38_27b_mamba_state_page_size[1-3207168]"
    ]


def test_extract_failed_targets_survives_the_gh_line_prefix():
    # The proxied log download falls back to `gh run view --job --log`, which
    # prefixes every line with "<job>\t<step>\t<timestamp> " (cli/cli#13687).
    # That is what round 1 of PR 24841 actually read: 15.5 MB, three FAILED
    # lines, zero parsed targets -> the scan refused its own evidence.
    prefixed = "".join(
        f"cpu-ut (vllm@978ffa43) / cpu-ut card-(part 1-1)\trun-selected-tests\t2026-12-07T16:20:00.1234567Z {line}\n"
        for line in ANSI_FAILED_LOG.splitlines()
    )
    assert fix._extract_failed_targets(prefixed) == [
        "tests/ut/models/test_hybrid_block_size_contract.py::test_qwen38_27b_mamba_state_page_size[1-3207168]"
    ]
    checkout = (
        "cpu-ut\tCheckout vllm\t2026-12-07T16:20:00Z From https://github.com/vllm-project/vllm\n"
        "cpu-ut\tCheckout vllm\t2026-12-07T16:20:00Z  * commit 978ffa43bafcb845155318edb792259d56d09106"
        " -> FETCH_HEAD\n"
    )
    assert fix._extract_vllm_ref(checkout) == "978ffa43bafcb845155318edb792259d56d09106"


def test_extract_vllm_ref_accepts_tag_branch_and_commit():
    assert (
        fix._extract_vllm_ref("From https://github.com/vllm-project/vllm\n * tag v0.34.0 -> FETCH_HEAD\n") == "v0.34.0"
    )
    assert fix._extract_vllm_ref("From https://github.com/vllm-project/vllm\n * branch main -> FETCH_HEAD\n") == "main"
    assert (
        fix._extract_vllm_ref("From https://github.com/vllm-project/vllm\n * commit 9cff0f6 -> FETCH_HEAD\n")
        == "9cff0f6"
    )
    assert fix._extract_vllm_ref("no checkout here") == ""


def test_failed_from_checks_keeps_completed_failures_only():
    checks = [
        check("ci-gate", "failure", "1", "1"),
        check("pre-commit", "success", "1", "2"),
        check("build", "failure", "1", "3", status="in_progress"),
        check("310p-2 card-(part 1-1)", "failure", "12", "22"),
        check("skippable", "skipped", "1", "4"),
    ]
    assert fix._failed_from_checks(checks) == [
        {"name": "310p-2 card-(part 1-1)", "run_id": "12", "job_id": "22", "conclusion": "failure"}
    ]


def test_failed_from_run_filters_to_the_chain_jobs(monkeypatch):
    def fake_gh(args, payload=None):
        if args[0].endswith("/actions/runs/42"):
            return {"head_sha": "mainsha"}
        assert args[0].endswith("mainsha/check-runs?per_page=100")
        # `_check_runs` paginates: gh returns one JSON document per page.
        assert args[1:] == ["--paginate", "--slurp"]
        return [
            {
                "check_runs": [
                    check("someone-elses-job", "failure", "41", "9"),
                    check("main2main fix: write-back", "failure", "42", "10"),
                    check("main2main fix: write-back", None, "42", "11", status="in_progress"),
                    check("run", "failure", "42", "12"),
                    check("910b-2 card-(part 1-1)", "failure", "42", "22"),
                    check("cpu (part 1-1)", "success", "42", "23"),
                ]
            }
        ]

    monkeypatch.setattr(fix, "gh_json", fake_gh)
    assert fix._failed_from_run("vllm-project/vllm-ascend", "42") == [
        {"name": "910b-2 card-(part 1-1)", "run_id": "42", "job_id": "22", "conclusion": "failure"}
    ]


def _run_ids(checks):
    return [fix._parse_details_url(check["details_url"])[0] for check in checks]


def test_split_failures_collapses_a_superseded_failure():
    # A newer run of the same check supersedes the failure: nothing to fix.
    checks = [
        check("cpu-ut (vllm@new)", "failure", "10", "100"),
        check("cpu-ut (vllm@new)", "success", "20", "200"),
    ]
    failed, superseded, cancelled = fix._split_failures(checks)
    assert failed == []
    assert _run_ids(superseded) == ["10"]
    assert cancelled == []


def test_split_failures_keeps_the_failure_a_cancelled_attempt_replaced():
    # PR 24841 shape: the automatic run failed, the /run dispatch was
    # cancelled mid-flight.  The cancelled attempt must not hide the failure.
    checks = [
        check("cpu-ut (vllm@new)", "failure", "10", "100"),
        check("cpu-ut (vllm@new)", "cancelled", "20", "200"),
    ]
    failed, superseded, cancelled = fix._split_failures(checks)
    assert [c["run_id"] for c in failed] == ["10"]
    assert _run_ids(superseded) == ["20"]
    assert cancelled == []


def test_split_failures_reports_a_cancelled_only_check():
    checks = [check("e2e", "cancelled", "30", "300")]
    failed, superseded, cancelled = fix._split_failures(checks)
    assert failed == [] and superseded == []
    assert _run_ids(cancelled) == ["30"]


# --- Routing guard ---


def test_assert_targets_routed_accepts_string_tests_and_deleted_files(tmp_path):
    groups = [{"runner": "cpu", "tests": "tests/ut/a.py::test_x tests/e2e/b.py"}]
    fix._assert_targets_routed(tmp_path, ["tests/ut/a.py::test_x", "tests/e2e/b.py"], groups)

    # A fix that deleted the broken test needs no verification of it.
    fix._assert_targets_routed(tmp_path, ["tests/e2e/gone.py"], groups)


def test_assert_targets_routed_rejects_an_unrouted_live_target(tmp_path):
    (tmp_path / "tests" / "e2e").mkdir(parents=True)
    (tmp_path / "tests" / "e2e" / "c.py").write_text("def test_c(): pass\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="tests/e2e/c.py"):
        fix._assert_targets_routed(tmp_path, ["tests/e2e/c.py"], [{"tests": ""}])


# --- Prompt ---


def test_build_fix_prompt_carries_the_digest_and_round():
    prompt = agent.build_fix_prompt({"digest": "## Failing checks to repair\n- pre-commit"}, 1)
    assert "Failing checks" in prompt
    assert "round 1" in prompt
    assert "fix-summary.json" in prompt

    retry = agent.build_fix_prompt({"digest": "d"}, 2)
    assert "previous fix round" in retry
    assert "do not repeat the same fix" in retry

    gated = agent.build_fix_prompt({"digest": "d"}, 1, gate_retry="- Hook id: ruff\nF401 unused import")
    assert "F401 unused import" in gated


# --- Scan stage ---


def test_scan_refuses_a_personal_pr(monkeypatch):
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull(user={"login": "alice"}))
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))

    assert fix.scan_stage(7, 1, "", 10) == 1
    assert comments and "refused" in comments[0]


def test_scan_rejects_a_round_outside_the_budget(monkeypatch):
    comments = []
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))

    assert fix.scan_stage(7, 3, "", 10) == 1
    assert comments and "retry budget" in comments[0]


def test_scan_waits_and_reports_when_ci_is_still_running(monkeypatch, capsys):
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "_await_checks", lambda repo, sha, minutes: None)

    assert fix.scan_stage(7, 1, "", 10) == 0
    assert comments and "has not finished" in comments[0]
    assert json.loads(capsys.readouterr().out) == {"ok": True, "has_fixables": False, "head_sha": "abc"}


def test_scan_redirects_rebase_signatures(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(
        fix, "_await_checks", lambda repo, sha, minutes: [check("prepare-csrc-cache", "failure", "1", "5")]
    )
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])
    monkeypatch.setattr(monitor, "classify_log", lambda text: "rebase")
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: ("CONFLICT (content): merge conflict", ""))

    assert fix.scan_stage(7, 1, "", 10) == 0
    assert comments and "--rebase" in comments[0]
    assert json.loads(capsys.readouterr().out)["has_fixables"] is False


def test_scan_reports_infra_only_failures(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "_await_checks", lambda repo, sha, minutes: [check("runner-reset", "failure", "1", "6")])
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])
    monkeypatch.setattr(monitor, "classify_log", lambda text: "infra")
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: ("lost contact with the runner", ""))

    assert fix.scan_stage(7, 1, "", 10) == 0
    assert comments and "environmental" in comments[0]
    assert json.loads(capsys.readouterr().out)["has_fixables"] is False
    # The negative path leaves evidence behind now.
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is False
    assert scan["jobs"][0]["classification"] == "infra"
    assert (tmp_path / "summary.md").is_file()


def test_scan_reports_an_unreadable_log_as_unknown(monkeypatch, tmp_path, capsys):
    # PR 24841: the job-log download failed silently, `classify_log("")`
    # said "infra", and the round told the user everything was environmental.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [check("cpu-ut (vllm@978ffa4)", "failure", "47834326521", "146708240393")],
    )
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: ("", "attempt 1: exit 1: proxy refused"))

    # An unreadable log is a hard failure of the scan, not a no-op.
    assert fix.scan_stage(7, 1, "", 10) == 1
    assert comments and "could not be read" in comments[0]
    assert "NOT an environment verdict" in comments[0]
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["jobs"][0]["classification"] == "unknown"
    assert scan["jobs"][0]["bytes"] == 0
    assert "proxy refused" in scan["jobs"][0]["fetch_error"]
    assert json.loads(capsys.readouterr().out)["has_fixables"] is False


def test_scan_upgrades_an_unreadable_log_from_the_artifact(monkeypatch, tmp_path, capsys):
    # The end-to-end PR 24841 shape: empty job log, a colored pytest bundle
    # that carries the failure.  The bundle wins, and it is fetched because
    # artifacts come before the verdict.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [
            check(
                "cpu-ut (vllm@978ffa43bafcb845155318edb792259d56d09106) / cpu-ut card-(part 1-1)",
                "failure",
                "47834326521",
                "146708240393",
            )
        ],
    )
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: ("", "proxy refused the redirect"))
    monkeypatch.setattr(
        fix,
        "_list_artifacts",
        lambda repo, run_id: [
            {
                "name": "selected-test-logs-vllm-978ffa43bafcb845155318edb792259d56d09106-cpu-0card-1-1",
                "id": 7,
                "size_in_bytes": 7504861,
            }
        ]
        if run_id == "47834326521"
        else [],
    )

    def fake_artifact(repo, artifact_id, dest_dir):
        inner = dest_dir / "selected-tests-cpu-0card"
        inner.mkdir(parents=True)
        (inner / "1-cpu-ut.log").write_text(ANSI_FAILED_LOG, encoding="utf-8")

    monkeypatch.setattr(fix, "_download_artifact", fake_artifact)

    assert fix.scan_stage(7, 1, "", 10) == 0
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is True
    assert scan["targets"] == [
        "tests/ut/models/test_hybrid_block_size_contract.py::test_qwen38_27b_mamba_state_page_size[1-3207168]"
    ]
    assert scan["vllm_versions"] == ["978ffa43bafcb845155318edb792259d56d09106"]
    assert scan["jobs"][0]["classification"] == "content"
    assert scan["jobs"][0]["source"] == "artifact"
    assert scan["jobs"][0]["targets"] == 1
    assert scan["jobs"][0]["artifact_logs"] == 1
    assert "job log unavailable: proxy refused the redirect" in scan["digest"]
    assert "run log (pytest): evidence/artifacts/run-47834326521/" in scan["digest"]
    assert json.loads(capsys.readouterr().out)["has_fixables"] is True


def test_scan_parses_targets_from_the_artifact_of_a_content_job(monkeypatch, tmp_path, capsys):
    # The exact round-1 shape: the job log is readable enough to be classified
    # content (a stray AssertionError) but carries no FAILED line, while the
    # bundle holds the three real ones.  The artifact must be parsed, not just
    # listed — otherwise "content with 0 targets" refuses the round again.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: None)
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [
            check(
                "cpu-ut (vllm@978ffa43bafcb845155318edb792259d56d09106) / cpu-ut card-(part 1-1)",
                "failure",
                "47834326521",
                "146708240393",
            )
        ],
    )
    monkeypatch.setattr(
        fix,
        "_download_job_log",
        lambda repo, job_id, dest: (
            "cpu-ut (vllm@978ffa43) / cpu-ut card-(part 1-1)\trun-selected-tests\t"
            "2026-12-07T16:20:00Z AssertionError: setup probe failed\n",
            "",
        ),
    )
    monkeypatch.setattr(
        fix,
        "_list_artifacts",
        lambda repo, run_id: [
            {
                "name": "selected-test-logs-vllm-978ffa43bafcb845155318edb792259d56d09106-cpu-0card-1-1",
                "id": 7,
                "size_in_bytes": 7504861,
            }
        ],
    )

    def fake_artifact(repo, artifact_id, dest_dir):
        inner = dest_dir / "selected-tests-cpu-0card"
        inner.mkdir(parents=True)
        (inner / "1-cpu-ut.log").write_text(ANSI_FAILED_LOG, encoding="utf-8")

    monkeypatch.setattr(fix, "_download_artifact", fake_artifact)

    assert fix.scan_stage(7, 1, "", 10) == 0
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is True
    assert scan["targets"] == [
        "tests/ut/models/test_hybrid_block_size_contract.py::test_qwen38_27b_mamba_state_page_size[1-3207168]"
    ]
    assert scan["jobs"][0]["classification"] == "content"
    assert scan["jobs"][0]["source"] == "job-log"
    assert scan["jobs"][0]["targets"] == 1
    assert json.loads(capsys.readouterr().out)["has_fixables"] is True


def test_scan_reports_why_a_content_job_has_no_targets(monkeypatch, tmp_path, capsys):
    # A refusal leaves no evidence artifact behind (the upload is gated on
    # has_fixables), so the job log itself must name what went wrong.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: None)
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [check("cpu-ut (vllm@abc) / cpu-ut card-(part 1-1)", "failure", "10", "100")],
    )
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])
    monkeypatch.setattr(
        fix,
        "_download_job_log",
        lambda repo, job_id, dest: ("weird\tstep\t2026-12-07T16:20:00Z FAILED to fetch the runner cache\n", ""),
    )

    assert fix.scan_stage(7, 1, "", 10) == 1
    stderr = capsys.readouterr().err
    assert "evidence line(s) carry FAILED but none parsed as a target" in stderr
    assert "FAILED to fetch the runner cache" in stderr
    assert "cpu-ut (vllm@abc) / cpu-ut card-(part 1-1): content" in stderr


def test_scan_keeps_artifact_bundles_of_different_runs_apart(monkeypatch, tmp_path):
    # The artifact name repeats across runs; a flat directory silently
    # overwrote one run's logs with another's.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: None)
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [
            check("cpu-ut (vllm@aaa)", "failure", "10", "100"),
            check("cpu-ut (vllm@bbb)", "failure", "20", "200"),
        ],
    )
    logs = {"100": "FAILED tests/ut/one.py\n", "200": "FAILED tests/ut/two.py\n"}
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: (logs[job_id], ""))
    monkeypatch.setattr(
        fix,
        "_list_artifacts",
        lambda repo, run_id: [
            {"name": "selected-test-logs-vllm-x-cpu-0card-1-1", "id": int(run_id), "size_in_bytes": 8}
        ],
    )

    def fake_artifact(repo, artifact_id, dest_dir):
        dest_dir.mkdir(parents=True)
        (dest_dir / "1-cpu-ut.log").write_text(f"run {artifact_id}\n", encoding="utf-8")

    monkeypatch.setattr(fix, "_download_artifact", fake_artifact)

    assert fix.scan_stage(7, 1, "", 10) == 0
    bundle = "selected-test-logs-vllm-x-cpu-0card-1-1"
    assert (tmp_path / "artifacts" / "run-10" / bundle / "1-cpu-ut.log").read_text(encoding="utf-8") == "run 10\n"
    assert (tmp_path / "artifacts" / "run-20" / bundle / "1-cpu-ut.log").read_text(encoding="utf-8") == "run 20\n"


def test_record_artifact_dirs_prefers_the_matching_version_and_partition(tmp_path):
    root = tmp_path / "artifacts" / "run-7"
    for name in (
        "selected-test-logs-vllm-main-cpu-0card-1-1",
        "selected-test-logs-vllm-v0.34.0-cpu-0card-1-1",
        "selected-test-logs-vllm-main-cpu-0card-2-2",
    ):
        (root / name).mkdir(parents=True)
    record = {"run_id": "7", "name": "cpu-ut (vllm@v0.34.0) / cpu-ut card-(part 1-1)"}
    dirs = fix._record_artifact_dirs(record, tmp_path / "artifacts")
    assert [path.name for path in dirs] == ["selected-test-logs-vllm-v0.34.0-cpu-0card-1-1"]


def test_artifact_text_keeps_the_tail_of_an_oversized_batch_log(monkeypatch, tmp_path):
    # The pytest summary naming the failed tests is at the END of a 7.5 MB
    # batch log; head-only truncation would drop it.
    monkeypatch.setattr(fix, "_ARTIFACT_TEXT_LIMIT", 100)
    bundle = tmp_path / "run-1" / "bundle"
    bundle.mkdir(parents=True)
    (bundle / "1-cpu-ut.log").write_text("A" * 200 + "FAILED tests/ut/end.py\n", encoding="utf-8")
    text = fix._artifact_text([bundle])
    assert "FAILED tests/ut/end.py" in text
    assert len(text) < 300


def test_scan_refuses_a_test_failure_with_no_parsable_target(monkeypatch, tmp_path, capsys):
    # Without a target `has_targets` is false, the verify job is skipped and
    # write-back treats "skipped" as green: an unverified push.  Refuse.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [check("cpu-ut (vllm@abc) / cpu-ut card-(part 1-1)", "failure", "10", "100")],
    )
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])
    monkeypatch.setattr(
        fix,
        "_download_job_log",
        lambda repo, job_id, dest: ("something failed\nProcess completed with exit code 1", ""),
    )
    monkeypatch.setattr(monitor, "classify_log", lambda text: "content")

    assert fix.scan_stage(7, 1, "", 10) == 1
    assert comments and "no pytest target could be parsed" in comments[0]
    assert "Nothing was pushed" in comments[0]
    # The comment must not promise an evidence artifact: the upload is gated on
    # has_fixables, so a refusal leaves nothing behind on GitHub.
    assert "Evidence read:" in comments[0]
    assert "stays on the runner" in comments[0]
    assert "fix-evidence" not in comments[0]
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is False
    assert json.loads(capsys.readouterr().out)["has_fixables"] is False


def test_scan_does_not_call_a_cancelled_only_head_green(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "_await_checks", lambda repo, sha, minutes: [check("e2e", "cancelled", "30", "300")])

    assert fix.scan_stage(7, 1, "", 10) == 0
    assert comments and "not a green verdict" in comments[0]
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is False
    assert scan["cancelled"] == ["e2e"]


def test_scan_reports_a_superseded_failure_without_calling_it_green(monkeypatch, tmp_path):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [check("e2e", "failure", "10", "100"), check("e2e", "success", "20", "200")],
    )

    assert fix.scan_stage(7, 1, "", 10) == 0
    assert comments and "replaced by a newer run" in comments[0]
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["superseded"][0]["conclusion"] == "failure"


def test_scan_allows_a_precommit_only_fix_without_targets(monkeypatch, tmp_path, capsys):
    # The lint path has no pytest target by design: the local ruff +
    # pre-commit gate is its verification, so it must not be refused.
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: None)
    monkeypatch.setattr(
        fix, "_await_checks", lambda repo, sha, minutes: [check("E2E / pre-commit", "failure", "11", "21")]
    )
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])
    monkeypatch.setattr(
        fix, "_download_job_log", lambda repo, job_id, dest: ("tests/ut/x.py:8: error: bad type  [arg-type]\n", "")
    )
    monkeypatch.setattr(monitor, "classify_log", lambda text: "content")

    assert fix.scan_stage(7, 1, "", 10) == 0
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is True
    assert scan["targets"] == []
    assert scan["precommit_failed"] is True
    assert json.loads(capsys.readouterr().out)["has_fixables"] is True


def test_is_test_job_ignores_the_lint_and_review_legs():
    assert fix._is_test_job("E2E / cpu-ut (vllm@abc)") is True
    assert fix._is_test_job("E2E / cpu-ut / cpu-ut card-(part 1-1)") is True
    assert fix._is_test_job("E2E / run-selected-tests (vllm@abc)") is True
    assert fix._is_test_job("E2E / pre-commit") is False
    assert fix._is_test_job("E2E / review") is False


def test_scan_declares_green_ci(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "_await_checks", lambda repo, sha, minutes: [check("pre-commit", "success", "1", "7")])

    assert fix.scan_stage(7, 1, "", 10) == 0
    assert comments and "green" in comments[0]
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["has_fixables"] is False and scan["jobs"] == []


def test_scan_collects_targets_versions_and_per_target_logs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    comments = []
    logs = {
        "21": PRECOMMIT_LOG,
        "22": E2E_LOG,
    }

    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(
        fix,
        "_await_checks",
        lambda repo, sha, minutes: [
            check("ci-gate", "failure", "1", "1"),
            check("pre-commit", "failure", "11", "21"),
            check("310p-2 card-(part 1-1)", "failure", "12", "22"),
            check("still-running", "failure", "12", "23", status="in_progress"),
        ],
    )
    monkeypatch.setattr(monitor, "classify_log", lambda text: "content")
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: (logs.get(job_id, ""), ""))

    def fake_artifact(repo, artifact_id, dest_dir):
        inner = dest_dir / "selected-tests-910b4-2card"
        inner.mkdir(parents=True)
        (inner / "1-e2e_foo.py__test_bar.log").write_text("assert False\n", encoding="utf-8")

    monkeypatch.setattr(
        fix,
        "_list_artifacts",
        lambda repo, run_id: [{"name": "selected-test-logs-vllm-v0.34.0-910b4-2card-0", "id": 55}]
        if run_id == "12"
        else [],
    )
    monkeypatch.setattr(fix, "_download_artifact", fake_artifact)

    assert fix.scan_stage(7, 1, "", 10) == 0

    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["targets"] == ["tests/e2e/foo.py::test_bar", "tests/ut/test_baz.py"]
    assert scan["vllm_versions"] == ["v0.34.0"]
    assert scan["precommit_failed"] is True
    assert scan["round"] == 1
    # Both evidence channels are referenced from the digest.
    assert "full log: evidence/logs/" in scan["digest"]
    assert "per-target log (tests/e2e/foo.py::test_bar)" in scan["digest"]
    assert "e2e_foo.py__test_bar.log" in scan["digest"]
    assert json.loads(capsys.readouterr().out) == {"ok": True, "has_fixables": True, "head_sha": "abc"}
    assert comments and "2 failing check(s)" in comments[0]
    assert "verification branch" in comments[0]


def test_scan_records_no_version_when_no_channel_names_one(monkeypatch, tmp_path):
    monkeypatch.setattr(fix, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: None)
    monkeypatch.setattr(
        fix,
        "_failed_from_run",
        lambda repo, run_id: [{"name": "cpu (part 1-1)", "run_id": "99", "job_id": "31", "conclusion": "failure"}],
    )
    monkeypatch.setattr(monitor, "classify_log", lambda text: "content")
    monkeypatch.setattr(fix, "_download_job_log", lambda repo, job_id, dest: ("FAILED tests/ut/no_version.py\n", ""))
    monkeypatch.setattr(fix, "_list_artifacts", lambda repo, run_id: [])

    assert fix.scan_stage(7, 2, "99", 0) == 0
    scan = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert scan["targets"] == ["tests/ut/no_version.py"]
    assert scan["vllm_versions"] == []


# --- Apply stage ---


def scan_file(tmp_path, **overrides):
    scan = {
        "pr": 7,
        "round": 1,
        "head_sha": "abc",
        "digest": "## Failing checks to repair",
        "targets": ["tests/e2e/foo.py::test_bar"],
        "precommit_failed": True,
        "vllm_versions": ["v0.34.0"],
    }
    scan.update(overrides)
    evidence = tmp_path / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    return evidence


def test_apply_requires_scan_evidence(monkeypatch, tmp_path):
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    empty = tmp_path / "empty"
    empty.mkdir()

    assert fix.apply_stage(7, 1, tmp_path / "ws", empty) == 1
    assert comments and "no scan evidence" in comments[0]


def test_apply_fixes_and_publishes_the_verification_branch(monkeypatch, tmp_path, capsys):
    order = {}
    evidence = scan_file(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    summary_path = tmp_path / "fix-summary.json"
    summary_path.write_text(json.dumps({"summary": "fixed the flaky retry"}), encoding="utf-8")

    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())

    def fake_prepare(ws, payload, ref=None):
        order["ref"] = ref
        return ""

    def fake_commit(ws, message):
        order["message"] = message
        return "newsha"

    def fake_route(ws, targets):
        order["targets"] = targets
        return [{"runner": "linux-amd64-cpu-2-hk", "tests": " ".join(targets)}]

    def fake_sync(ws):
        order["fork-main"] = True
        return "basesha"

    def fake_git(ws, *args, **kwargs):
        order["push"] = args
        return ""

    monkeypatch.setattr(fix, "prepare_workspace", fake_prepare)
    monkeypatch.setattr(fix, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(fix, "run_agent", lambda prompt, ws, model: _AgentResult())
    monkeypatch.setattr(fix, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(fix, "lint_gate", lambda ws: (True, "ruff 0.14.0"))
    monkeypatch.setattr(fix, "verify_precommit", lambda ws: (True, "pre-commit passed"))
    monkeypatch.setattr(fix, "changed_paths", lambda ws: ["feature.py"])
    monkeypatch.setattr(fix, "commit_changes", fake_commit)
    monkeypatch.setattr(fix, "load_fix_summary", lambda: {"summary": "fixed the flaky retry"})
    monkeypatch.setattr(fix, "_route_targets", fake_route)
    monkeypatch.setattr(fix, "_sync_fork_main", fake_sync)
    monkeypatch.setattr(fix, "git", fake_git)
    monkeypatch.setattr(fix, "git_net", fake_git)
    monkeypatch.setattr(fix, "FIX_SUMMARY_FILE", summary_path)

    assert fix.apply_stage(7, 1, workspace, evidence) == 0

    assert order["ref"] is None
    assert order["message"] == "fix: repair main2main CI failures (round 1)"
    assert order["targets"] == ["tests/e2e/foo.py::test_bar"]
    assert order["push"][0] == "push"
    result = json.loads(capsys.readouterr().out)
    assert result["verify_branch"] == "main2main/fix/7/r1"
    assert result["verify_sha"] == "newsha"
    assert result["base_sha"] == "basesha"
    assert result["has_targets"] is True
    assert json.loads(result["vllm_versions"]) == ["v0.34.0"]
    assert json.loads(result["test_groups"])[0]["tests"] == "tests/e2e/foo.py::test_bar"
    # The evidence copy never reaches the committed tree.
    assert not (workspace / "evidence").exists()


def test_apply_round_two_continues_from_the_previous_branch(monkeypatch, tmp_path, capsys):
    refs = []
    evidence = scan_file(tmp_path, round=2)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "prepare_workspace", lambda ws, payload, ref=None: refs.append(ref) or "")
    monkeypatch.setattr(fix, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(fix, "run_agent", lambda prompt, ws, model: _AgentResult())
    monkeypatch.setattr(fix, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(fix, "lint_gate", lambda ws: (True, "ruff 0.14.0"))
    monkeypatch.setattr(fix, "verify_precommit", lambda ws: (True, "pre-commit passed"))
    monkeypatch.setattr(fix, "changed_paths", lambda ws: ["feature.py"])
    monkeypatch.setattr(fix, "commit_changes", lambda ws, message: "newsha")
    monkeypatch.setattr(fix, "load_fix_summary", lambda: {})
    monkeypatch.setattr(fix, "_route_targets", lambda ws, targets: [])
    monkeypatch.setattr(fix, "_sync_fork_main", lambda ws: "basesha")
    monkeypatch.setattr(fix, "git", lambda ws, *args, **kwargs: "")
    monkeypatch.setattr(fix, "git_net", lambda ws, *args, **kwargs: "")
    monkeypatch.setattr(fix, "FIX_SUMMARY_FILE", tmp_path / "fix-summary.json")

    assert fix.apply_stage(7, 2, workspace, evidence) == 0
    assert refs == ["main2main/fix/7/r1"]
    result = json.loads(capsys.readouterr().out)
    assert result["verify_branch"] == "main2main/fix/7/r2"
    assert result["has_targets"] is False


def test_apply_stops_when_the_lint_gate_fails(monkeypatch, tmp_path):
    comments = []
    pushed = []
    evidence = scan_file(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "prepare_workspace", lambda ws, payload, ref=None: "")
    monkeypatch.setattr(fix, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(fix, "run_agent", lambda prompt, ws, model: _AgentResult())
    monkeypatch.setattr(fix, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(fix, "lint_gate", lambda ws: (False, "ruff 0.14.0: errors remained\nF401 feature.py:1"))
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "git", lambda ws, *args, **kwargs: pushed.append(args) or "")

    assert fix.apply_stage(7, 1, workspace, evidence) == 1
    assert comments and "ruff still fails" in comments[0]
    assert not any(args[0] == "push" for args in pushed)


def test_apply_stops_when_the_agent_changes_nothing(monkeypatch, tmp_path):
    comments = []
    evidence = scan_file(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "prepare_workspace", lambda ws, payload, ref=None: "")
    monkeypatch.setattr(fix, "snapshot_ci_config", lambda ws: {})
    monkeypatch.setattr(fix, "run_agent", lambda prompt, ws, model: _AgentResult())
    monkeypatch.setattr(fix, "drop_ci_changes", lambda ws, snap: [])
    monkeypatch.setattr(fix, "lint_gate", lambda ws: (True, "ruff 0.14.0"))
    monkeypatch.setattr(fix, "verify_precommit", lambda ws: (True, "pre-commit passed"))
    monkeypatch.setattr(fix, "changed_paths", lambda ws: [])
    monkeypatch.setattr(fix, "load_fix_summary", lambda: {"summary": "everything was upstream-inherited"})
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "FIX_SUMMARY_FILE", tmp_path / "fix-summary.json")

    assert fix.apply_stage(7, 1, workspace, evidence) == 1
    assert comments and "no code changes" in comments[0]
    assert "upstream-inherited" in comments[0]
    # The comment must carry evidence of its own, not just the agent's story.
    assert "Diagnostics" in comments[0]
    assert (evidence / "no-changes.md").exists()


STUB_SELECT_TESTS = '''
import json, os, sys
targets = [line.strip() for line in open(sys.argv[-1], encoding="utf-8") if line.strip()]
outputs = {
    "test_groups": json.dumps([{
        "num_npus": 1, "npu_type": "cpu", "runner": "linux-amd64-cpu-2",
        "tests": " ".join(targets), "partition_name": "cpu-0", "partition": "1-1",
    }]),
    "has_tests": "true",
    "csrc_cache_target_ids": "[]",
    "matched_modules": "",
}
# The real script's contract: $GITHUB_OUTPUT when set, stdout otherwise.
step_output = os.environ.get("GITHUB_OUTPUT")
if step_output:
    with open(step_output, "a") as handle:
        for key, value in outputs.items():
            handle.write(f"{key}={value}\\n")
else:
    for key, value in outputs.items():
        print(f"{key}={value}")
print("Selective Test Scope Summary", file=sys.stderr)
'''


def _stub_workspace(tmp_path, script_body=STUB_SELECT_TESTS):
    workspace = tmp_path / "ws"
    script = workspace / fix.SELECT_TESTS
    script.parent.mkdir(parents=True)
    script.write_text(script_body, encoding="utf-8")
    (workspace / "tests" / "ut").mkdir(parents=True)
    (workspace / "tests" / "ut" / "test_a.py").write_text("def test_a():\n    pass\n")
    return workspace


def test_route_targets_reads_output_inside_a_workflow_step(monkeypatch, tmp_path):
    """select_tests.py writes to $GITHUB_OUTPUT in a step; we must still parse it.

    The fix chain runs inside ``actions`` steps, so the child inherited
    ``GITHUB_OUTPUT`` and the real script wrote ``test_groups`` there instead of
    stdout — the round then died with "printed no test_groups output" after the
    agent had already fixed the tree (PR 24841 round 1).
    """
    workspace = _stub_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    step_output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(step_output))

    groups = fix._route_targets(workspace, ["tests/ut/test_a.py"])

    assert groups and groups[0]["tests"] == "tests/ut/test_a.py"
    # A helper script must never append to the workflow's own output file.
    assert not step_output.exists()


def test_route_targets_reports_what_the_script_printed(monkeypatch, tmp_path):
    stub = "import sys\nprint('Selective Test Scope Summary', file=sys.stderr)\n"
    workspace = _stub_workspace(tmp_path, script_body=stub)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        fix._route_targets(workspace, ["tests/ut/test_a.py"])

    message = str(excinfo.value)
    assert "no test_groups output" in message
    assert "Selective Test Scope Summary" in message


MULTI_BUCKET_SELECT_TESTS = '''
import json, sys
targets = [line.strip() for line in open(sys.argv[-1], encoding="utf-8") if line.strip()]
a2 = [t for t in targets if t.startswith("tests/e2e/pull_request/one_card/")]
a3 = [t for t in targets if t.startswith("tests/e2e/pull_request/two_card/")]
groups = []
for i, t in enumerate(a2):
    groups.append({"num_npus": 1, "npu_type": "a2", "runner": "linux-aarch64-a2b1b3-1-hk-001",
                   "tests": t, "partition_name": "a2-1", "partition": f"{i + 1}-{len(a2)}"})
for i, t in enumerate(a3):
    groups.append({"num_npus": 2, "npu_type": "a3", "runner": "linux-aarch64-a3-800i-2",
                   "tests": t, "partition_name": "a3-2", "partition": f"{i + 1}-{len(a3)}"})
print("test_groups=" + json.dumps(groups))
'''


def _multi_bucket_workspace(tmp_path):
    workspace = _stub_workspace(tmp_path, script_body=MULTI_BUCKET_SELECT_TESTS)
    for name, sub in (("t1", "one_card"), ("t2", "one_card"), ("t3", "one_card"), ("t4", "two_card")):
        path = workspace / "tests/e2e/pull_request" / sub / f"test_{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_x():\n    pass\n")
    return workspace


_TARGETS = [
    "tests/e2e/pull_request/one_card/test_t1.py",
    "tests/e2e/pull_request/one_card/test_t2.py",
    "tests/e2e/pull_request/one_card/test_t3.py",
    "tests/e2e/pull_request/two_card/test_t4.py",
]


def test_route_targets_collapses_buckets_into_one_group_per_card_family(monkeypatch, tmp_path):
    """The bucket fan-out is full-PR-CI parallelism, not fix-round sizing.

    PR 24841 run 48033319467: 15 failed targets became 7 a2-1 + 5 a3-2
    load-balanced buckets, times two vLLM versions — 24 runner jobs for 15
    test cases.  One group per card-type family runs the identical set, and
    a family that arrives as a single group (the lone a3-2 here) keeps its
    own runner instead of occupying a scarcer 4-card machine.
    """
    workspace = _multi_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("MAIN2MAIN_FIX_COLLAPSE_GROUPS", raising=False)

    groups = fix._route_targets(workspace, _TARGETS)

    assert [g["runner"] for g in groups] == [
        "linux-aarch64-a2b1b3-1-hk-001",
        "linux-aarch64-a3-800i-2",
    ]
    a2, a3 = groups
    assert a2["tests"].split() == sorted(t for t in _TARGETS if "one_card" in t)
    assert a3["tests"] == "tests/e2e/pull_request/two_card/test_t4.py"
    assert all(g["partition"] == "1-1" for g in groups)
    # The runner identity the matrix schedules on survives the merge.
    assert (a2["num_npus"], a2["npu_type"]) == (1, "a2")
    assert (a3["num_npus"], a3["npu_type"]) == (2, "a3")


def test_route_targets_can_restore_the_bucket_fanout(monkeypatch, tmp_path):
    workspace = _multi_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setenv("MAIN2MAIN_FIX_COLLAPSE_GROUPS", "0")

    groups = fix._route_targets(workspace, _TARGETS)

    assert len(groups) == 4
    assert {g["partition"] for g in groups} == {"1-3", "2-3", "3-3", "1-1"}
    assert all(g["tests"] in _TARGETS for g in groups)


FAMILY_BUCKET_SELECT_TESTS = '''
import json, sys
targets = [line.strip() for line in open(sys.argv[-1], encoding="utf-8") if line.strip()]
ROUTES = {
    "tests/e2e/pull_request/two_card/": ("a3-2", 2, "a3", "linux-aarch64-a3-800i-2"),
    "tests/e2e/pull_request/four_card/": ("a3-4", 4, "a3", "linux-aarch64-a3-800i-4"),
    "tests/e2e/pull_request/310p_one/": ("310p-1", 1, "310p", "linux-aarch64-310p-1"),
    "tests/e2e/pull_request/310p_four/": ("310p-4", 4, "310p", "linux-aarch64-310p-4"),
}
groups = []
for t in targets:
    for prefix, (name, npus, npu_type, runner) in ROUTES.items():
        if t.startswith(prefix):
            groups.append({"num_npus": npus, "npu_type": npu_type, "runner": runner,
                           "tests": t, "partition_name": name, "partition": "1-1"})
            break
print("test_groups=" + json.dumps(groups))
'''

_FAMILY_TARGETS = [
    "tests/e2e/pull_request/two_card/test_t5.py",
    "tests/e2e/pull_request/four_card/test_t6.py",
    "tests/e2e/pull_request/310p_one/test_t7.py",
    "tests/e2e/pull_request/310p_four/test_t8.py",
]


def _family_bucket_workspace(tmp_path):
    workspace = _stub_workspace(tmp_path, script_body=FAMILY_BUCKET_SELECT_TESTS)
    for target in _FAMILY_TARGETS:
        path = workspace / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_x():\n    pass\n")
    return workspace


def test_route_targets_folds_a_family_onto_its_largest_runner(monkeypatch, tmp_path):
    """a3-2 + a3-4 fold onto one a3-4 job, 310p-1 + 310p-4 onto one 310p-4.

    The family key is the partition name minus its card count, so future
    labels (a3-8, a5-2, a5-8, ...) fold the same way with no registration,
    while distinct machine classes (a3-800i vs a3-800t) stay distinct
    partitions and never cross-merge.  run_selected_tests.sh reads the card
    count only for log/cache naming — each target drives its own world size
    — and the labels of one family share image tag and csrc cache target.
    """
    workspace = _family_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("MAIN2MAIN_FIX_COLLAPSE_GROUPS", raising=False)

    groups = fix._route_targets(workspace, _FAMILY_TARGETS)

    # First-seen family order survives; each family is its largest runner.
    assert [(g["runner"], g["num_npus"]) for g in groups] == [
        ("linux-aarch64-a3-800i-4", 4),
        ("linux-aarch64-310p-4", 4),
    ]
    a3, p310 = groups
    assert a3["tests"].split() == [
        "tests/e2e/pull_request/four_card/test_t6.py",
        "tests/e2e/pull_request/two_card/test_t5.py",
    ]
    assert p310["tests"].split() == [
        "tests/e2e/pull_request/310p_four/test_t8.py",
        "tests/e2e/pull_request/310p_one/test_t7.py",
    ]
    assert all(g["partition"] == "1-1" for g in groups)


def test_route_targets_keeps_a_lone_family_group_on_its_own_runner(monkeypatch, tmp_path):
    """A single-group family must not occupy a scarcer larger machine."""
    workspace = _family_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("MAIN2MAIN_FIX_COLLAPSE_GROUPS", raising=False)

    targets = ["tests/e2e/pull_request/two_card/test_t5.py"]
    groups = fix._route_targets(workspace, targets)

    assert len(groups) == 1
    assert groups[0]["runner"] == "linux-aarch64-a3-800i-2"
    assert groups[0]["num_npus"] == 2
    assert groups[0]["tests"] == targets[0]


def test_version_targets_from_records_splits_by_version():
    """Each failed target is attributed to the vLLM version it failed on.

    A record whose version could not be resolved keeps the conservative
    cross-version verification: its targets join every known version,
    which is what the flat cross product ran.
    """
    records = [
        {"name": "job (vllm@main)", "targets": ["t1", "t2", "t2"], "vllm_ref": "main"},
        {"name": "job (vllm@v0.34.0)", "targets": ["t3"], "vllm_ref": "v0.34.0"},
        {"name": "job without a version", "targets": ["t4"]},
    ]

    mapping = fix._version_targets_from_records(records, ["main", "v0.34.0"])

    assert mapping == {"main": ["t1", "t2", "t4"], "v0.34.0": ["t3", "t4"]}


def test_version_target_map_requires_full_coverage():
    """A partial or absent map falls back to the cross-version verification."""
    full = {"targets": ["t1", "t2"], "version_targets": {"a": ["t1"], "b": ["t2"]}}
    assert fix._version_target_map(full) == {"a": ["t1"], "b": ["t2"]}

    partial = {"targets": ["t1", "t2", "t3"], "version_targets": {"a": ["t1"]}}
    assert fix._version_target_map(partial) is None

    assert fix._version_target_map({"targets": ["t1"]}) is None
    assert fix._version_target_map({"targets": ["t1"], "version_targets": {}}) is None


def _scoped_scan():
    return {
        "targets": list(_TARGETS),
        "vllm_versions": ["978ffa43", "v0.34.0"],
        "version_targets": {
            "978ffa43": [
                "tests/e2e/pull_request/one_card/test_t1.py",
                "tests/e2e/pull_request/two_card/test_t4.py",
            ],
            "v0.34.0": [
                "tests/e2e/pull_request/one_card/test_t2.py",
                "tests/e2e/pull_request/one_card/test_t3.py",
            ],
        },
    }


def test_route_for_verification_scopes_groups_per_version(monkeypatch, tmp_path):
    """Each version leg only verifies the targets that failed on it.

    PR 24841's shape: an a2-1 + a3-2 split on main and a lone a2-1 target on
    the release lane needs three verify jobs, not the four of a cross
    product.  The legacy ``test_groups`` output stays the collapsed union
    so the pre-matrix workflow yaml behaves exactly as before.
    """
    workspace = _multi_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("MAIN2MAIN_FIX_SCOPED_VERSIONS", raising=False)

    groups, matrix, versions = fix._route_for_verification(workspace, _scoped_scan())

    assert [entry["vllm_version"] for entry in matrix] == ["978ffa43", "v0.34.0"]
    main_groups = json.loads(matrix[0]["test_groups"])
    release_groups = json.loads(matrix[1]["test_groups"])
    assert [g["tests"].split() for g in main_groups] == [
        ["tests/e2e/pull_request/one_card/test_t1.py"],
        ["tests/e2e/pull_request/two_card/test_t4.py"],
    ]
    assert [g["tests"].split() for g in release_groups] == [
        ["tests/e2e/pull_request/one_card/test_t2.py", "tests/e2e/pull_request/one_card/test_t3.py"],
    ]
    # The legacy output is the collapsed union, not one group per (family,
    # version): the old yaml's cross product must not double the runners.
    assert [g["tests"].split() for g in groups] == [
        [
            "tests/e2e/pull_request/one_card/test_t1.py",
            "tests/e2e/pull_request/one_card/test_t2.py",
            "tests/e2e/pull_request/one_card/test_t3.py",
        ],
        ["tests/e2e/pull_request/two_card/test_t4.py"],
    ]
    assert versions == ["978ffa43", "v0.34.0"]
    # Each version's routing input is a distinct evidence file.
    assert (tmp_path / "fix" / "failed-targets-978ffa43.txt").exists()
    assert (tmp_path / "fix" / "failed-targets-v0.34.0.txt").exists()


def test_route_for_verification_falls_back_without_a_map(monkeypatch, tmp_path):
    """No per-version association: every version leg verifies the union."""
    workspace = _multi_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("MAIN2MAIN_FIX_SCOPED_VERSIONS", raising=False)
    scan = {"targets": list(_TARGETS), "vllm_versions": ["978ffa43", "v0.34.0"]}

    groups, matrix, versions = fix._route_for_verification(workspace, scan)

    assert len(groups) == 2
    assert [entry["vllm_version"] for entry in matrix] == ["978ffa43", "v0.34.0"]
    for entry in matrix:
        assert json.loads(entry["test_groups"]) == groups
    assert versions == ["978ffa43", "v0.34.0"]


def test_route_for_verification_can_restore_the_cross_product(monkeypatch, tmp_path):
    """MAIN2MAIN_FIX_SCOPED_VERSIONS=0 ignores the association."""
    workspace = _multi_bucket_workspace(tmp_path)
    monkeypatch.setattr(fix, "FIX_DIR", tmp_path / "fix")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setenv("MAIN2MAIN_FIX_SCOPED_VERSIONS", "0")

    groups, matrix, versions = fix._route_for_verification(workspace, _scoped_scan())

    assert len(groups) == 2
    for entry in matrix:
        assert json.loads(entry["test_groups"]) == groups
    assert versions == ["978ffa43", "v0.34.0"]


def test_sync_fork_main_leases_the_tip_it_read(monkeypatch, tmp_path):
    pushes = []
    monkeypatch.setattr(fix, "fetch_upstream", lambda ws: "a" * 40)
    monkeypatch.setattr(fix, "ls_remote", lambda ws, ref: "b" * 40)
    monkeypatch.setattr(fix, "git_net", lambda ws, *args, **kwargs: pushes.append(args) or "")

    assert fix._sync_fork_main(tmp_path) == "a" * 40
    assert f"--force-with-lease=refs/heads/main:{'b' * 40}" in pushes[0]
    assert pushes[0][-1] == f"{'a' * 40}:refs/heads/main"


def test_sync_fork_main_creates_main_when_the_fork_has_none(monkeypatch, tmp_path):
    pushes = []
    monkeypatch.setattr(fix, "fetch_upstream", lambda ws: "a" * 40)
    monkeypatch.setattr(fix, "ls_remote", lambda ws, ref: "")
    monkeypatch.setattr(fix, "git_net", lambda ws, *args, **kwargs: pushes.append(args) or "")

    fix._sync_fork_main(tmp_path)

    assert not any(str(arg).startswith("--force-with-lease") for arg in pushes[0])


def test_apply_folds_back_a_commit_the_agent_made_itself(tmp_path):
    """A self-committed fix must not be reported as "no code changes"."""
    workspace = tmp_path / "ws"
    workspace.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(workspace), *args], text=True).strip()

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Local Test")
    git("config", "user.email", "test@example.invalid")
    (workspace / "feature.py").write_text("value = 1\n")
    git("add", "feature.py")
    git("commit", "-qm", "initial")
    entry = git("rev-parse", "HEAD")

    # The prompt forbids it, models still do it.
    (workspace / "feature.py").write_text("value = 2\n")
    git("commit", "-qam", "fix: agent commit")

    recovered = fix.recover_agent_commit(workspace, entry)

    assert "1 agent commit" in recovered
    assert git("rev-parse", "HEAD") == entry
    assert fix.changed_paths(workspace) == ["feature.py"]


def test_no_changes_report_persists_the_diagnostics(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    result = _AgentResult()
    result.stdout = '{"type":"tool","name":"write","state":{"error":"no such file"}}\n'

    text = fix.no_changes_report(workspace, "", result, evidence)

    assert "Diagnostics" in text
    report = (evidence / "no-changes.md").read_text(encoding="utf-8")
    assert "agent transcript" in report
    assert "no such file" in report


def test_fix_prompt_names_the_workspace_and_its_self_check(tmp_path):
    prompt = agent.build_fix_prompt({"digest": "d"}, 1, workspace=tmp_path)
    assert str(tmp_path) in prompt
    assert "status --porcelain" in prompt


def test_fix_prompt_without_a_workspace_stays_short():
    prompt = agent.build_fix_prompt({"digest": "d"}, 1)
    assert "status --porcelain" not in prompt


def test_write_trace_is_capped(tmp_path):
    path = tmp_path / "agent-trace.jsonl"

    agent.write_trace("x" * (agent.TRACE_LIMIT + 100), path)

    text = path.read_text(encoding="utf-8")
    assert "trace truncated" in text
    assert len(text) < agent.TRACE_LIMIT + 200


# --- Write-back stage ---


def test_writeback_dispatches_round_two_with_the_run_id(monkeypatch):
    dispatches = []
    comments = []

    def fake_gh(args, payload=None):
        if "dispatches" in args[0]:
            dispatches.append(payload)
            return {}
        return pull()

    monkeypatch.setattr(fix, "gh_json", fake_gh)
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "_failed_from_run", lambda repo, run_id: [{"name": "910b-2 card-(part 1-1)"}])

    assert fix.writeback_stage(7, 1, "failure", "abc", "main2main/fix/7/r1", "def", "42") == 1
    assert dispatches == [{"ref": "main", "inputs": {"pr": "7", "round": "2", "source-run-id": "42"}}]
    assert comments and "verification failed" in comments[0]
    assert "Starting round 2" in comments[0]


def test_writeback_reports_an_exhausted_budget(monkeypatch):
    dispatches = []
    comments = []
    monkeypatch.setattr(
        fix, "gh_json", lambda args, payload=None: dispatches.append(payload) if "dispatches" in args[0] else pull()
    )
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))
    monkeypatch.setattr(fix, "_failed_from_run", lambda repo, run_id: [])

    assert fix.writeback_stage(7, 2, "failure", "abc", "main2main/fix/7/r2", "def", "42") == 1
    assert dispatches == []
    assert comments and "budget is exhausted" in comments[0]
    assert "PR head was left untouched" in comments[0]


@pytest.mark.parametrize("verify_result", ["success", "skipped"])
def test_writeback_pushes_the_verified_branch_and_rearms(monkeypatch, verify_result):
    order = []
    comments = []
    refs = []

    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "prepare_workspace", lambda ws, payload, ref=None: refs.append(ref) or "")
    monkeypatch.setattr(fix, "git", lambda ws, *args, **kwargs: "def")
    monkeypatch.setattr(fix, "push_with_lease", lambda ws, ref, sha: order.append(("push", ref, sha)))
    monkeypatch.setattr(
        fix, "update_baseline_if_current", lambda ws: order.append("baseline") or (True, "updated to `def`; inherited")
    )
    monkeypatch.setattr(fix, "rearm_ci", lambda pr: order.append("rearm"))
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))

    assert fix.writeback_stage(7, 1, verify_result, "abc", "main2main/fix/7/r1", "def", "42") == 0
    assert refs == ["main2main/fix/7/r1"]
    assert ("push", "main2main_auto", "abc") in order
    assert order[-2:] == ["baseline", "rearm"]
    assert comments and "completed" in comments[0]
    assert "re-armed" in comments[0]


def test_writeback_reports_a_rejected_lease(monkeypatch):
    comments = []
    monkeypatch.setattr(fix, "gh_json", lambda args, payload=None: pull())
    monkeypatch.setattr(fix, "prepare_workspace", lambda ws, payload, ref=None: "")
    monkeypatch.setattr(fix, "git", lambda ws, *args, **kwargs: "def")

    def rejected(ws, ref, sha):
        raise RuntimeError("push --force-with-lease failed: stale info")

    monkeypatch.setattr(fix, "push_with_lease", rejected)
    monkeypatch.setattr(fix, "comment", lambda pr, body: comments.append(body))

    assert fix.writeback_stage(7, 1, "success", "abc", "main2main/fix/7/r1", "def", "42") == 1
    assert comments and "could not write the verified branch back" in comments[0]
