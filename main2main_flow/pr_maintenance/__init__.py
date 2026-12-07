"""Maintenance commands for the ``main2main`` auto pull requests.

``vllm-ascend``'s ``schedule_main2main.yaml`` squashes one adaptation commit onto
the ``submitter-dev`` fork and opens a ``main2main`` PR.  When that PR is not
merged promptly upstream ``main`` moves on and the PR starts to conflict.  This
package closes that gap and is driven by three vllm-ascend workflows:

``discover``
    List the open ``main2main`` PRs from ``submitter-dev`` that actually
    conflict, so a scheduled patrol can matrix over them.
``guard``
    Re-check one PR before any work happens; personal PRs are rejected.
``rebase``
    Replay the PR's adaptation commit onto the latest main, resolve conflicts
    through the ``baseline_rebase`` adapter under deterministic guards, and
    force-push the result with a lease.
``resolve-review``
    Collect open AI-review findings and unresolved human review threads, let
    an agent address them, push the fixes, reply to every thread and ask AI
    Review to validate the result.
``fix``
    Repair failing CI: ``fix-scan`` collects and classifies the failures,
    ``fix-apply`` runs the agent and publishes a verification branch, and
    ``fix-writeback`` moves the branch onto the PR only after the targeted
    verification passed (retrying once with fresh evidence otherwise).
    ``fix-scan`` exits non-zero when it cannot read the evidence it needs
    (an unreadable job log and no usable artifact) or when a test failure
    yields no routable target — a no-op there would silently skip
    verification instead of reporting the problem.

Both ``rebase`` and ``resolve-review`` republish the fixed branch to the fork's
``main2main_baseline`` when its vLLM level is at least the baseline's, so the
next daily run inherits the fix instead of re-hitting the same conflicts;
``fix-writeback`` does the same after a green verification.

Only PRs authored by ``submitter-dev`` from ``submitter-dev/vllm-ascend`` are
eligible; personal ``main2main`` PRs are never touched.

The package keeps its import surface stdlib-only: ``parse``/``guard``/
``discover`` run in lightweight jobs, while ``main2main_flow``'s own rebase and
agent helpers are imported lazily inside ``rebase``/``resolve-review``/``fix``.
"""
