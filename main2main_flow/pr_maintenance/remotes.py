"""Git remote URLs that survive the CI runner's github rewrite.

The self-hosted runners rewrite plain ``https://github.com/`` git URLs onto an
in-cluster mirror (the job log prints ``warning: redirecting to
http://git-cdn-service.git-cdn.svc.cluster.local:8000/...``).  A plain URL
therefore arrives at the mirror *without* a usable credential: the global
``gh auth git-credential`` helper only answers for ``github.com``, so a private
repository is read anonymously — the transfer stalls with no error at all and
the runner watchdog kills the step 18 minutes later (PR 24841, run
47868813518) — and a plain-URL push dies with "could not read Username" (run
31563761175).

``push_to_github._push_via_proxy`` and ``lessons._resolve_push_targets``
already solved this for the daily flow by putting the PAT **in the URL**: the
credential travels with the request instead of coming from the helper, and the
``x-access-token@`` form no longer matches the runner's
``url.<mirror>.insteadOf = https://github.com/`` prefix, so the URL reaches the
host it names.  This module is that construction, for ``pr_maintenance``.
"""

from __future__ import annotations

import os
import re
import subprocess

GITHUB_BASE = "https://github.com/"
# The push proxy the daily flow falls back to (push_to_github._push_via_proxy).
CI_PUSH_PROXY = "gh-proxy.test.osinfra.cn"
_TOKEN_USER = "x-access-token"
_ROUTE_TOKEN = re.compile(r"//[^/@]*@")


def push_token() -> str:
    """Return the token git must carry for the fork (empty outside CI)."""
    return os.environ.get("MAIN2MAIN_PUSH_TOKEN") or ""


def display_url(url: str) -> str:
    """Mask the in-URL token so a route can be written to the job log."""
    return _ROUTE_TOKEN.sub("//***@", url)


def _rewritten_bases() -> list[tuple[str, str]]:
    """Return the runner's ``url.<base>.insteadOf`` github rewrites."""
    try:
        result = subprocess.run(
            ["git", "config", "--get-regexp", r"^url\..*\.insteadof$"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode:
        return []
    rewrites: list[tuple[str, str]] = []
    for line in result.stdout.splitlines():
        # ``url.<base>.insteadof <original>`` — the base may contain a scheme,
        # a port and even a trailing path, so split on the single space.
        key, _, value = line.partition(" ")
        value = value.strip()
        if not value or not key.startswith("url.") or not key.lower().endswith(".insteadof"):
            continue
        rewrites.append((key[len("url.") : -len(".insteadof")], value))
    return rewrites


def route_urls(repo_slug: str) -> list[str]:
    """Return candidate clone/fetch/push URLs for *repo_slug*, best first.

    Every route but the last carries the token in the URL, so a private
    repository is both readable and writable no matter which host the runner
    would have used for the plain form.
    """
    plain = f"{GITHUB_BASE}{repo_slug}.git"
    token = push_token()
    if not token:
        # Local runs: the credential helper (or an ssh rewrite) is enough.
        return [plain]
    auth = f"{_TOKEN_USER}:{token}"
    # The runner's own mirror, when the plain URL is rewritten onto it.  It
    # goes FIRST because it is the one route the runner has already been
    # proven to reach (the public clones that take 0.9-2.4 s in the same job
    # are all served from it); direct github.com is tried next, for hosts
    # without the rewrite.
    mirror = ""
    for base, value in _rewritten_bases():
        if not plain.startswith(value):
            continue
        # Build the URL exactly as git would rewrite it (base + original minus
        # the matched prefix), then embed the token after the scheme — the
        # form lessons._resolve_push_targets proved on this pool.  Splicing
        # base and plain together double-prefixes when the rewrite base
        # itself ends with the value (git-cdn: ".../https://github.com/").
        rewritten = base + plain[len(value) :]
        scheme, _, remainder = rewritten.partition("://")
        # Only an anonymous http(s) mirror can take an in-URL credential; an
        # ssh base already names its user and is left to the plain route.
        if scheme in ("http", "https") and remainder and "@" not in remainder.split("/", 1)[0]:
            mirror = f"{scheme}://{auth}@{remainder}"
            break
    routes = [mirror] if mirror else []
    routes += [
        # Direct github.com. The token-in-URL form is not matched by the
        # runner's insteadOf prefix, so this route has no mirror in the path.
        f"https://{auth}@github.com/{repo_slug}.git",
        # The CI push proxy (public WAF; the target URL rides in the path).
        f"https://{auth}@{CI_PUSH_PROXY}/{plain}",
        # The plain URL: correct wherever no rewrite applies.
        plain,
    ]
    # A `insteadOf` that maps github.com onto itself would duplicate route 1.
    unique: list[str] = []
    for url in routes:
        if url not in unique:
            unique.append(url)
    return unique
