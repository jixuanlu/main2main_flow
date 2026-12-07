# Copyright (c) 2026 vLLM Ascend contributors. Apache-2.0.
"""Tests for the ruff gate shared by the maintenance commands."""

from types import SimpleNamespace

from main2main_flow.pr_maintenance import lint_guard

RUFF_CONFIG = """
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.14.0
    hooks:
      - id: ruff-check
"""


def _completed(returncode=0, stdout=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")


# --- Version parsing ---


def test_parse_ruff_version_reads_the_pinned_rev():
    assert lint_guard.parse_ruff_version(RUFF_CONFIG) == "0.14.0"


def test_parse_ruff_version_returns_none_without_ruff():
    assert lint_guard.parse_ruff_version("repos: []") is None


# --- Gate semantics ---


def test_gate_skips_when_the_repo_has_no_precommit_config(tmp_path):
    ok, note = lint_guard.lint_gate(tmp_path)
    assert ok is True
    assert "no .pre-commit-config.yaml" in note


def test_gate_fails_open_when_ruff_cannot_be_installed(tmp_path, monkeypatch):
    (tmp_path / ".pre-commit-config.yaml").write_text(RUFF_CONFIG, encoding="utf-8")
    monkeypatch.setattr(lint_guard, "ensure_ruff", lambda pinned: False)

    ok, note = lint_guard.lint_gate(tmp_path)

    assert ok is True
    assert "ruff unavailable" in note


def test_gate_fails_closed_when_errors_survive_the_autofix(tmp_path, monkeypatch):
    (tmp_path / ".pre-commit-config.yaml").write_text(RUFF_CONFIG, encoding="utf-8")
    monkeypatch.setattr(lint_guard, "ensure_ruff", lambda pinned: True)
    monkeypatch.setattr(lint_guard, "ruff_version", lambda: "0.14.0")
    results = {
        "check --fix .": _completed(1),
        "format .": _completed(0),
        "check .": _completed(1, "feature.py:1:8 F401 unused import"),
        "format --check .": _completed(0),
    }
    monkeypatch.setattr(
        lint_guard,
        "_run_ruff",
        lambda workspace, *args: results[" ".join(args)],
    )

    ok, note = lint_guard.lint_gate(tmp_path)

    assert ok is False
    assert "errors remained" in note
    assert "F401" in note


def test_gate_passes_a_clean_tree(tmp_path, monkeypatch):
    (tmp_path / ".pre-commit-config.yaml").write_text(RUFF_CONFIG, encoding="utf-8")
    monkeypatch.setattr(lint_guard, "ensure_ruff", lambda pinned: True)
    monkeypatch.setattr(lint_guard, "ruff_version", lambda: "0.14.0")
    monkeypatch.setattr(lint_guard, "_run_ruff", lambda workspace, *args: _completed())

    ok, note = lint_guard.lint_gate(tmp_path)

    assert ok is True
    assert note.startswith("ruff 0.14.0")


# --- Install helpers ---


def test_pip_install_tolerates_pep668_environments(monkeypatch):
    attempts = []

    def fake_run(command, **kwargs):
        attempts.append(command)
        # First plain pip fails (externally-managed), retry with the flag.
        return _completed(1) if "--break-system-packages" not in command else _completed()

    monkeypatch.setattr(lint_guard.subprocess, "run", fake_run)
    assert lint_guard.pip_install("ruff==0.14.0") is True
    assert attempts[1][-2:] == ["--break-system-packages", "ruff==0.14.0"]


def test_ensure_ruff_accepts_the_installed_pinned_version(monkeypatch):
    monkeypatch.setattr(lint_guard, "ruff_version", lambda: "0.14.0")
    monkeypatch.setattr(lint_guard, "pip_install", lambda spec: True)
    assert lint_guard.ensure_ruff("0.14.0") is True


def test_ensure_ruff_installs_when_missing(monkeypatch):
    monkeypatch.setattr(lint_guard, "ruff_version", lambda: None)
    installed = []

    def fake_install(spec):
        installed.append(spec)
        monkeypatch.setattr(lint_guard, "ruff_version", lambda: "0.14.0")
        return True

    monkeypatch.setattr(lint_guard, "pip_install", fake_install)
    assert lint_guard.ensure_ruff("0.14.0") is True
    assert installed == ["ruff==0.14.0"]


def test_ruff_version_reports_unavailable(monkeypatch):
    def missing(command, **kwargs):
        raise FileNotFoundError("ruff")

    monkeypatch.setattr(lint_guard.subprocess, "run", missing)
    assert lint_guard.ruff_version() is None


def test_ruff_version_parses_the_banner(monkeypatch):
    monkeypatch.setattr(lint_guard.subprocess, "run", lambda command, **kwargs: _completed(stdout="ruff 0.14.0\n"))
    assert lint_guard.ruff_version() == "0.14.0"
