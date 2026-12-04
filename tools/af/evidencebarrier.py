"""A test run may not write into finished evidence.

THE DEFECT THIS CLOSES, measured rather than asserted. Two unit tests
in this repository wrote into a FINISHED lane's output namespace every
time `pytest` ran:

    tests/unit/generation_meshy/test_artifacts.py  -> builds/_agents/afgen-c1-transport/
    tests/unit/generation_vault/test_evidence.py   -> builds/_agents/afgen-c1-vault/

Both lanes were complete, accepted and integrated. Their `result.json`
documents cite those files by sha256. `builds/` is gitignored, so
nothing in git could notice the rewrite, and nothing in the suite
reported it. A Lead who ran the unit suite between accepting a wave and
reading its evidence was reading files the run itself had rewritten.

WHY A BARRIER RATHER THAN TWO FIXES. Fixing the two call sites removes
today's instance and leaves the class open -- the next lane that writes
its evidence from a test reintroduces it, silently, and the failure is
invisible by construction. This is the same argument the outbound
network block in `tests/conftest.py` already makes: "no test does that
today" is not a property, it is a coincidence. So the barrier makes the
whole class loud, and the two call sites are fixed as well.

WHAT IS BLOCKED. Opening a file for writing, and removing or renaming
one, anywhere under a protected evidence root. Reads are untouched.
Creating a directory is untouched -- an empty directory is not evidence
and `mkdir(exist_ok=True)` on a directory that already exists changes
nothing.

WHAT IS NOT BLOCKED, DELIBERATELY. The barrier installs only for the
duration of a pytest session. The documented regeneration commands --
`python tests/unit/motion/test_instrument.py <out-dir>` and the
techreg refusal-matrix one-liner -- run OUTSIDE pytest and are
unaffected. Regenerating evidence on purpose, from a command whose
whole job is to regenerate it, is not the failure. A unit suite doing
it as a side effect is.

ESCAPE HATCH, NARROW AND NAMED. `AF_EVIDENCE_WRITE=1` lifts the barrier
for a run that genuinely means to rewrite evidence under pytest. It is
an environment variable rather than a default because the failure being
prevented is precisely a write nobody asked for.
"""

from __future__ import annotations

import builtins
import io
import os
from pathlib import Path

#: Evidence roots a test run may never write into.
#:
#: `_agents` is lane evidence -- the artifacts a lane's `result.json`
#: cites by digest and the Lead integrates against.
#: `_ledger` is the money path: AF-C1 records real paid provider calls
#: there, and a test that can rewrite a ledger row can hide a payment.
PROTECTED_ROOTS = (
    "builds/_agents",
    "builds/_ledger",
    "docs/r14/evidence",      # TRACKED evidence and the S6 paid ledger: a test run rewrote s6/requests.json (2026-10-23, SR-13)
)

#: Set to "1" to allow evidence writes for one deliberate run.
OVERRIDE_ENV = "AF_EVIDENCE_WRITE"

#: Substrings that make the cheap pre-check worth doing. Resolving every
#: path opened by a 5,000-test suite would be a real cost; almost no
#: path contains one of these, so the expensive check runs rarely.
_HINTS = tuple(root.rsplit("/", 1)[-1] for root in PROTECTED_ROOTS)

_WRITE_MODES = frozenset("wxa+")


class EvidenceWriteBlocked(RuntimeError):
    """A test tried to write into finished evidence. Always a bug."""


class EvidenceBarrier:
    """Installs and removes the barrier. One instance per session."""

    def __init__(self, repo_root: Path,
                 protected_roots: tuple[str, ...] = PROTECTED_ROOTS,
                 allow: tuple[str, ...] = ()):
        self.repo_root = Path(repo_root).resolve()
        self.protected = tuple(
            (self.repo_root / r).resolve() for r in protected_roots)
        #: Namespaces a run is explicitly permitted to write, e.g. the
        #: lane whose evidence this very run produces.
        self.allow = tuple((self.repo_root / a).resolve() for a in allow)
        self.blocked: list[str] = []
        self._saved: dict = {}
        self._installed = False

    # -- decision ----------------------------------------------------

    def is_protected(self, path) -> bool:
        """True when `path` lies inside a protected root and outside
        every explicitly allowed namespace."""
        try:
            text = os.fspath(path)
        except TypeError:
            return False
        if isinstance(text, bytes):
            try:
                text = text.decode("utf-8", "surrogateescape")
            except Exception:                       # pragma: no cover
                return False
        if not any(h in text for h in _HINTS):
            return False
        try:
            resolved = Path(text).resolve()
        except (OSError, ValueError):               # pragma: no cover
            return False
        for allowed in self.allow:
            if resolved == allowed or allowed in resolved.parents:
                return False
        for root in self.protected:
            if resolved == root or root in resolved.parents:
                return True
        return False

    def _refuse(self, path, action: str):
        rel = str(path)
        try:
            rel = Path(os.fspath(path)).resolve().relative_to(
                self.repo_root).as_posix()
        except (ValueError, TypeError, OSError):
            pass
        self.blocked.append(f"{action} {rel}")
        raise EvidenceWriteBlocked(
            f"{action} was blocked: {rel} is finished evidence under a "
            f"protected root, and no test in this repository may write "
            f"there. builds/ is gitignored, so a test that rewrites a "
            f"lane's artifacts changes evidence nothing in git can "
            f"notice. Write to tmp_path, or to an isolated evidence "
            f"root, and assert on that instead. If this run genuinely "
            f"means to regenerate evidence, set "
            f"{OVERRIDE_ENV}=1 -- but a unit test never does.")

    # -- patched callables -------------------------------------------

    def _guarded_open(self, file, mode="r", *args, **kwargs):
        if _WRITE_MODES & set(str(mode)) and self.is_protected(file):
            self._refuse(file, "opening for write")
        return self._saved["open"](file, mode, *args, **kwargs)

    def _guard_unary(self, name):
        real = self._saved[name]

        def guarded(path, *args, **kwargs):
            if self.is_protected(path):
                self._refuse(path, name)
            return real(path, *args, **kwargs)
        return guarded

    def _guard_binary(self, name):
        real = self._saved[name]

        def guarded(src, dst, *args, **kwargs):
            for candidate in (src, dst):
                if self.is_protected(candidate):
                    self._refuse(candidate, name)
            return real(src, dst, *args, **kwargs)
        return guarded

    # -- lifecycle ---------------------------------------------------

    def install(self) -> bool:
        """Patch the write chokepoints. Returns False when overridden."""
        if os.environ.get(OVERRIDE_ENV) == "1" or self._installed:
            return False
        # `io.open is builtins.open`, but pathlib looks the name up in
        # `io`, so both module attributes must be rebound or Path.open
        # walks straight past the barrier.
        self._saved["open"] = builtins.open
        for name in ("remove", "unlink", "rmdir", "truncate"):
            self._saved[name] = getattr(os, name)
        for name in ("replace", "rename"):
            self._saved[name] = getattr(os, name)

        guarded_open = self._guarded_open
        builtins.open = guarded_open
        io.open = guarded_open
        for name in ("remove", "unlink", "rmdir", "truncate"):
            setattr(os, name, self._guard_unary(name))
        for name in ("replace", "rename"):
            setattr(os, name, self._guard_binary(name))
        self._installed = True
        return True

    def remove_barrier(self) -> None:
        if not self._installed:
            return
        builtins.open = self._saved["open"]
        io.open = self._saved["open"]
        for name in ("remove", "unlink", "rmdir", "truncate",
                     "replace", "rename"):
            setattr(os, name, self._saved[name])
        self._installed = False
