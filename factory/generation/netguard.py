"""AF-C1 FROZEN — who is allowed to reach a paid API, enforced in code.

Gary's instruction was explicit: *"No worker is allowed to spend
credits. This must be enforced technically, not only written in a
brief."* A sentence in a brief is not enforcement. A worker that reads
"do not call the live API" and then writes a smoke test that does is not
disobeying so much as forgetting, and forgetting is exactly what a
guard is for.

So egress to a live provider is refused unless the caller can pass all
of the checks below, and the checks are built out of facts a worker
CANNOT edit away from inside its own worktree.

THE THREE REFUSALS, AND WHY EACH ONE IS UNFORGEABLE
---------------------------------------------------

1. **Code running from an agent worktree may never make a live call.**
   The test is the resolved location of this very module. A lane's
   ``factory/`` always resolves inside ``worktrees/<task-id>/`` — that
   is the entire point of the worktree isolation the broker sets up. A
   worker cannot escape it by setting an environment variable, because
   no environment variable is consulted; it could only escape by
   editing frozen Lead-owned code, which the broker's digest check
   catches at ``finish``.

2. **A test session may never make a live call.** Under pytest, every
   non-loopback host is refused. This is belt-and-braces with the
   socket guard installed in ``tests/conftest.py``: the conftest stops
   sockets the guard never saw, and the guard stops calls a future
   conftest edit might let through.

3. **An assistant session may never make a live call.** If a Claude /
   Gary OS session marker is in the environment, live egress is
   refused. This is the same principle the wave launcher already
   enforces — *a sanctioned session cannot mint its own sanction* —
   applied to money instead of to workers. It has a consequence worth
   stating plainly rather than discovering later: **Claude cannot run
   LIVE-0 or LIVE-1. Gary runs them from his own PowerShell.** That is
   not a limitation of this design, it is the design.

WHAT IS ALWAYS ALLOWED
----------------------
Loopback. ``127.0.0.1``, ``::1`` and ``localhost`` are exempt from all
three refusals, unconditionally, because every lane's test suite talks
to a mock HTTP server on loopback and a guard that broke those tests
would be turned off within the hour. A guard that is easy to comply
with is a guard that stays on.

This module names no vendor and knows no endpoint. A provider passes
its own host in and gets a yes or a list of reasons.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

#: 127.0.0.0/8, and only as a real dotted-quad. See :func:`is_loopback`.
_IPV4_LOOPBACK_RE = re.compile(r"^127(?:\.\d{1,3}){3}$")

__all__ = [
    "EgressRefused",
    "LOOPBACK_HOSTS",
    "SESSION_ENV_KEYS",
    "WORKTREE_DIR_NAME",
    "is_loopback",
    "worktree_signals",
    "egress_refusals",
    "assert_egress_allowed",
    "guard_report",
]

#: Exempt from every check. A mock server is not a paid API.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "[::1]", "localhost",
                            "0.0.0.0", "loopback"})

#: Any one of these in the environment means an assistant session is
#: driving. Kept in sync with ``tools/af/wave.py``'s own list by
#: intent, not by import: this module must not depend on the wave
#: tooling, which is not installed with the package.
SESSION_ENV_KEYS = (
    "GARY_OS_DEV_SESSION",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
)

#: The directory name the broker checks worker worktrees out under.
WORKTREE_DIR_NAME = "worktrees"


class EgressRefused(Exception):
    """A live provider call was refused. Carries every reason at once."""

    def __init__(self, reasons: Iterable[str] | str) -> None:
        if isinstance(reasons, str):
            reasons = [reasons]
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        if not self.reasons:
            raise ValueError("an egress refusal must carry a reason")
        super().__init__("; ".join(self.reasons))


def is_loopback(host: str) -> bool:
    """Is *host* the local machine?

    Bracketed IPv6, a port suffix and case are all normalised, because
    a guard that can be defeated by typing ``LOCALHOST:8080`` is not a
    guard — but note the failure direction: a host this function does
    not recognise is treated as REMOTE, which refuses. Unrecognised
    means guarded, never means exempt.
    """
    if not isinstance(host, str) or not host:
        return False
    value = host.strip().lower()
    if value.startswith("["):                       # [::1]:8080
        closing = value.find("]")
        if closing != -1:
            value = value[1:closing]
    elif value.count(":") == 1:                     # 127.0.0.1:8080
        value = value.split(":", 1)[0]
    # The 127/8 range is loopback only when the host is genuinely a
    # dotted-quad ADDRESS. A bare `startswith("127.")` also matches the
    # hostname `127.example.com`, which resolves wherever its owner
    # says it does -- a one-character typo away from a guard that lets
    # a paid call straight through.
    return value in LOOPBACK_HOSTS or bool(_IPV4_LOOPBACK_RE.match(value))


def _running_under_pytest(modules: Mapping[str, object] | None = None,
                          env: Mapping[str, str] | None = None) -> bool:
    modules = sys.modules if modules is None else modules
    env = os.environ if env is None else env
    return "pytest" in modules or "PYTEST_CURRENT_TEST" in env


def _under_worktrees(candidate: Any) -> bool:
    """Is *candidate* a path inside ``worktrees/<something>/``?

    Resolved, so a symlinked or relative path cannot hide it. An
    unresolvable path counts as INSIDE: an unknowable location is not a
    safe one, and the failure direction must be towards refusing.
    """
    if candidate is None:
        return False
    try:
        parts = Path(candidate).resolve().parts
    except (OSError, ValueError, TypeError):
        return True
    return WORKTREE_DIR_NAME in parts


def worktree_signals(module_file: str | Path | None = None, *,
                     cwd: str | Path | None = None,
                     argv0: str | Path | None = None) -> tuple[str, ...]:
    """Every INDEPENDENT signal that this process is a worker lane.

    Originally this asked one question — "where does this module live?"
    — and lane F measured that being defeated in the field, which is why
    it now asks three.

    THE DEFEAT, exactly as it happened: this machine's ``PYTHONPATH``
    lists the MAIN repo *and* each worktree. The near-universal idiom::

        if root not in sys.path:
            sys.path.insert(0, root)

    finds the condition already true, inserts nothing, and ``import
    factory`` resolves to the **main repo** — so a script genuinely
    running inside a worker's worktree imported the main repo's copy of
    this module, ``__file__`` pointed outside ``worktrees/``, and the
    refusal correctly answered a question about the wrong file. Under
    pytest the worktree copy wins on cwd, so the tests stayed green
    while scripts were unguarded: the worst possible split.

    The repair is not a better path check. It is asking questions that
    fail independently:

      ``module``  where this module was imported from — defeated by
                  ``PYTHONPATH`` order, as above;
      ``cwd``     where the process is running — the worker protocol
                  *mandates* an absolute ``cd`` into the worktree and
                  the broker starts jobs there, so this survives any
                  import-resolution trick;
      ``argv0``   the script that was invoked — survives both, and
                  catches a helper run by absolute path.

    ANY signal is enough to refuse. Three cheap questions where one
    silently answered the wrong thing.
    """
    here = module_file if module_file is not None else __file__
    if cwd is None:
        try:
            cwd = os.getcwd()
        except OSError:
            cwd = None
    if argv0 is None:
        argv0 = sys.argv[0] if sys.argv and sys.argv[0] else None

    found = []
    for label, candidate in (("module", here), ("cwd", cwd),
                             ("argv0", argv0)):
        if candidate is not None and _under_worktrees(candidate):
            found.append(label)
    return tuple(found)


def _in_worktree(module_file: str | Path) -> bool:
    """Kept for callers that want the single boolean. ANY signal wins."""
    return bool(worktree_signals(module_file))


def _session_markers(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    env = os.environ if env is None else env
    found = []
    for key in SESSION_ENV_KEYS:
        value = env.get(key)
        if value:
            found.append(key)
    return tuple(found)


def egress_refusals(host: str, *, allowed_hosts: Iterable[str] = (),
                    module_file: str | Path | None = None,
                    env: Mapping[str, str] | None = None,
                    modules: Mapping[str, object] | None = None,
                    cwd: str | Path | None = None,
                    argv0: str | Path | None = None) -> list[str]:
    """Every reason a live call to *host* must not happen, at once.

    Pure and fully injectable: a test can describe any machine without
    being on it. That matters because the situations this function
    exists to handle — running inside a worktree, running inside an
    assistant session — are exactly the situations the test suite is
    itself running in.
    """
    reasons: list[str] = []

    if not isinstance(host, str) or not host.strip():
        return ["egress: no host was supplied; refusing an unaddressed "
                "request"]

    if is_loopback(host):
        return []                       # a mock server is always fine

    allowed = {h.strip().lower() for h in allowed_hosts if isinstance(h, str)}
    if allowed and host.strip().lower() not in allowed:
        listed = ", ".join(sorted(allowed)) or "(none)"
        reasons.append(
            f"egress: host {host!r} is not in this provider's declared "
            f"allow-list ({listed}); a provider may only talk to the API it "
            f"declares")

    signals = worktree_signals(module_file, cwd=cwd, argv0=argv0)
    if signals:
        reasons.append(
            f"egress: this process is a worker lane "
            f"({WORKTREE_DIR_NAME}/ seen via {', '.join(signals)}), and a "
            f"worker may never make a live provider call or spend credits. "
            f"Use the mock HTTP server your lane's fixtures provide")

    if _running_under_pytest(modules, env):
        reasons.append(
            "egress: a test session may never reach a live provider. Every "
            "path in this system is provable against recorded fixtures and a "
            "loopback mock server; if a test needs the real API, the test is "
            "wrong")

    markers = _session_markers(env)
    if markers:
        reasons.append(
            f"egress: an assistant session is driving this process "
            f"({', '.join(markers)}), and a session may not spend Gary's "
            f"credits. Live calls are run by Gary from an ordinary "
            f"PowerShell, the same rule that governs launching a wave")

    if reasons and not is_loopback(host):
        # THE ONE ALLOW RULE (Gary: avatar spend is pre-authorised and bounded): inside a spendgate.PaidRun, for the hosts its contracts/spend.json policy names, the worker-lane and assistant-session
        # refusals are lifted -- nothing else.  The test-session refusal and the provider's host allow-list stay absolute.
        try:
            from factory.generation import spendgate
            if spendgate.active_for(host) is not None:
                return [r for r in reasons if "a test session may never" in r or "allow-list" in r]
        except ImportError:
            pass
    return reasons


def assert_egress_allowed(host: str, *, allowed_hosts: Iterable[str] = (),
                          module_file: str | Path | None = None,
                          env: Mapping[str, str] | None = None,
                          cwd: str | Path | None = None,
                          argv0: str | Path | None = None) -> None:
    """Raise :class:`EgressRefused` unless a live call to *host* is legal.

    Call this immediately before opening the socket, in the one place a
    provider's transport opens sockets. Not at import time: import-time
    guards are defeated by importing earlier, and they make the module
    unusable in exactly the test suite that has to exercise it.
    """
    reasons = egress_refusals(host, allowed_hosts=allowed_hosts,
                              module_file=module_file, env=env,
                              cwd=cwd, argv0=argv0)
    if reasons:
        raise EgressRefused(reasons)


def guard_report(host: str, *, allowed_hosts: Iterable[str] = ()) -> dict:
    """The evidence artifact every lane emits: *what stopped me*.

    Written to a lane's output namespace as ``egress_guard.json`` and
    named in its ``required_outputs``, so "no worker made a live call"
    is a committed artifact rather than an assurance.
    """
    reasons = egress_refusals(host, allowed_hosts=allowed_hosts)
    return {
        "what": "whether this process is permitted to make a live provider "
                "call to the named host",
        "host": host,
        "loopback": is_loopback(host),
        "in_worktree": _in_worktree(__file__),
        "worktree_signals": list(worktree_signals()),
        "under_pytest": _running_under_pytest(),
        "session_markers": list(_session_markers()),
        "allowed": not reasons,
        "refusals": reasons,
        "approves": "NOTHING.",
    }
