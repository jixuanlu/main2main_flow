"""run_format_sh environment contract (a3-16 branch)."""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from main2main_flow.scripts.utils import utils as utils_mod
from main2main_flow.scripts.utils.utils import (pip_install_with_fallback,
                                                run_format_sh)


def test_pip_install_with_fallback_uses_second_index_on_failure(
        monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        code = 0 if len(calls) >= 2 else 1
        return subprocess.CompletedProcess(cmd, code, "", "403")

    monkeypatch.setattr(subprocess, "run", fake_run)
    r = pip_install_with_fallback(Path("/venv/bin/python"), ["-q", "numpy==1.26.4"])
    assert r.returncode == 0
    assert len(calls) == 2
    assert calls[1][-2:] == ["-i", "https://mirrors.aliyun.com/pypi/simple/"]


def test_pip_install_with_fallback_no_retry_on_success(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    r = pip_install_with_fallback(Path("/venv/bin/python"), ["numpy==1.26.4"])
    assert r.returncode == 0
    assert len(calls) == 1


def test_run_format_sh_env_and_gitleaks_cleanup(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "ascend"
    repo.mkdir()
    (repo / "format.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    captured: dict = {}

    def fake_stream(cmd, *, cwd, env, timeout=None):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        captured["timeout"] = timeout
        # gitleaks.sh downloads the binary into the repo root mid-run.
        (repo / "gitleaks").write_bytes(b"binary")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(utils_mod, "_run_streaming", fake_stream)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("MAIN2MAIN_FORMAT_TIMEOUT", raising=False)

    run_format_sh(repo)

    assert captured["cmd"] == ["bash", str(repo / "format.sh"), "ci"]
    assert captured["cwd"] == str(repo)
    assert captured["timeout"] == 1800
    env = captured["env"]
    # Both skipped hooks are environment-only problems: gitleaks cannot run
    # in the a3 image, and actionlint's shellcheck/pyflakes subprocesses hang
    # (PR #20156 committed that suppression into .pre-commit-config.yaml;
    # the guard reverts it, so it must live here).
    assert env["SKIP"] == "gitleaks-offline-scan,actionlint"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PRE_COMMIT_HOME"] == str(
        tmp_path / ".cache"
        / f"main2main-pre-commit-a3-16-{platform.machine()}")
    # The downloaded binary must not survive the run (would pollute the diff).
    assert not (repo / "gitleaks").exists()


def test_echo_pipe_streams_cleaned_lines(monkeypatch) -> None:
    printed: list[str] = []
    monkeypatch.setattr(utils_mod, "ts_print",
                        lambda text, **kwargs: printed.append(text))

    class FakePipe:
        def __init__(self, lines: list[str]) -> None:
            self._lines = iter(lines)
            self.closed = False

        def readline(self) -> str:
            return next(self._lines, "")

        def close(self) -> None:
            self.closed = True

    pipe = FakePipe(["\x1b[32mruff check\x1b[0m\n", "Passed\n"])
    chunks: list[str] = []
    utils_mod._echo_pipe(pipe, chunks, "[stderr] ")

    # Buffers stay raw (violation extraction needs the exact text), the log
    # gets ANSI-stripped lines with the stream prefix.
    assert chunks == ["\x1b[32mruff check\x1b[0m\n", "Passed\n"]
    assert printed == ["[stderr] ruff check", "[stderr] Passed"]
    assert pipe.closed


def test_run_streaming_captures_both_pipes(tmp_path: Path) -> None:
    script = ("printf 'first\\n'; printf 'oops\\n' >&2; printf 'second\\n'")
    r = utils_mod._run_streaming(
        ["bash", "-c", script], cwd=str(tmp_path), env=os.environ.copy())

    assert r.returncode == 0
    assert r.stdout == "first\nsecond\n"
    assert r.stderr == "oops\n"


def test_run_streaming_timeout_kills_process_group(tmp_path: Path) -> None:
    """A hung pre-commit must be killed, not waited on forever.

    Five nightly runs hung 6-17 h inside format.sh (10-19..10-23); the
    timeout is the only thing that turns that into a visible failure.
    """
    import time

    start = time.monotonic()
    r = utils_mod._run_streaming(
        ["bash", "-c", "sleep 30"], cwd=str(tmp_path),
        env=os.environ.copy(), timeout=0.3)
    elapsed = time.monotonic() - start

    assert r.returncode == utils_mod.FORMAT_TIMEOUT_RC
    assert "timed out after 0.3s" in r.stderr
    assert elapsed < 10


# ---- git output decoding + artifact quarantine (run 47524837508) ----------

def test_run_git_survives_non_utf8_output(monkeypatch) -> None:
    """`git diff` of a non-UTF-8 blob must not raise UnicodeDecodeError.

    Run 47524837508 adapted 4/4 steps, applied the adapter's gate fix, and
    then died in ``_working_tree_diff_sha`` with
    ``'utf-8' codec can't decode byte 0x8b in position 1898450`` -> no PR.
    """

    def fake_run(cmd, **kwargs):
        assert kwargs.get("capture_output") is True
        assert "text" not in kwargs  # bytes only: no implicit decode
        return subprocess.CompletedProcess(cmd, 0, b"diff\x8b-tail", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = utils_mod.run_git("repo", "diff", "HEAD")
    assert out.startswith("diff")
    assert out.endswith("-tail")
    assert "\ufffd" in out  # decoded leniently, not raised


def test_run_git_bytes_is_byte_exact(monkeypatch) -> None:
    """Patch capture must stay byte-exact: it is `git apply`-ed later."""
    payload = b"diff --git a/x b/x\n\x8b\xff\n"

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, payload, b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert utils_mod.run_git_bytes("repo", "diff", "HEAD") == payload


def test_working_tree_diff_sha_hashes_raw_bytes(monkeypatch, tmp_path) -> None:
    """Two different non-UTF-8 diffs must not collapse into one sha."""
    from main2main_flow import flow as flow_mod

    payload = {"v": b"diff\x8b"}
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, b"", b""))
    monkeypatch.setattr(flow_mod, "run_git_bytes",
                        lambda *a, **k: payload["v"])
    first = flow_mod.Main2MainFlow._working_tree_diff_sha(None, str(tmp_path))
    payload["v"] = b"diff\x8b\x8b"
    second = flow_mod.Main2MainFlow._working_tree_diff_sha(None, str(tmp_path))
    assert len(first) == 64
    assert first != second


def test_working_tree_diff_sha_on_real_non_utf8_tree(tmp_path: Path) -> None:
    """The exact run-47524837508 shape, end to end and unmocked.

    A non-UTF-8 (but NUL-free, so git calls it text) file in the working
    tree makes ``git diff HEAD`` emit raw bytes; the flow hashed that diff in
    ``_working_tree_diff_sha`` and died with
    ``'utf-8' codec can't decode byte 0x8b in position 1898450``, one second
    after the adapter's gate fix had landed -> the whole run shipped nothing.
    """
    from main2main_flow import flow as flow_mod

    repo = tmp_path / "ascend"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "source.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    # Latin-1 dump: no NUL bytes, so git classifies it as text and prints it.
    (repo / "engine-dump.txt").write_bytes(b"caf\xe9 \x8b\x8b invalid utf-8\n")
    # `git diff HEAD` only sees the file once it is intent-to-add — exactly
    # what the flow's `git add -N .` does before hashing the tree.
    _git(repo, "add", "-N", ".")
    # Both the lenient text API and the sha must survive it.
    diff = utils_mod.run_git(repo, "diff", "HEAD")
    assert "engine-dump.txt" in diff
    sha = flow_mod.Main2MainFlow._working_tree_diff_sha(None, str(repo))
    assert len(sha) == 64
    int(sha, 16)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_quarantine_keeps_test_artifacts_out_of_the_diff(tmp_path: Path) -> None:
    """e2e output dropped mid-run is ignored; pre-run adapter files are not."""
    repo = tmp_path / "ascend"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "source.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    # The adapter's new file exists BEFORE the run -> never quarantined.
    (repo / "adapter_new.py").write_text("y = 2\n", encoding="utf-8")
    before = utils_mod.untracked_paths(repo)
    assert "adapter_new.py" in before
    # The test run drops a non-UTF-8 artifact into the repo root.
    (repo / "crash-dump.bin").write_bytes(b"\x8b\x8b" * 1024)
    new = utils_mod.quarantine_untracked(repo, before)
    assert new == ["crash-dump.bin"]
    assert utils_mod.untracked_paths(repo) == {"adapter_new.py"}
    exclude = (repo / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert "/crash-dump.bin" in exclude
