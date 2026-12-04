"""The capacity-1 Blender writer lease.

This is distinct from `factory.generation.lease`: this module serializes
Blender geometry writers with an OS descriptor lock shared across worktrees,
while the generation lease owns the single GPU/provider execution slot through
a heartbeat JSON record. Neither lease substitutes for or nests the other.

WHY THIS IS AN AUTONOMY BLOCKER AND NOT A TIDINESS ITEM. Gary authorised
the Supervisor to author geometry unattended, on one condition that the
DAG already models: `resource_classes.blender.capacity == 1`, "one
process may hold the geometry lease". That capacity is currently a
NUMBER IN A JSON FILE. Nothing enforces it. Thirty modules in
`blender_scripts/` call `save_as_mainfile(` and not one of them asks
anybody's permission first.

While a human starts every Blender run by hand that is survivable,
because the human is the scheduler. The moment a Supervisor may launch
one unattended, two concurrent writers on one `.blend` is a corrupted
master with no operator present to notice -- and `builds/` is 19 GB of
gitignored single-copy artefacts.

So: an OS-level exclusive lease, taken before any mutation, released
when the process dies whether or not it dies politely.

WHY AN ADVISORY FILE LOCK AND NOT A LOCKFILE-BY-CREATION. Workers here
get killed -- by provider 429s, by session limits, by the operator. A
lock implemented as "create a file, delete it in `finally`" leaks a
stale lock every single time that happens, and the recovery for a stale
lock is a human deciding whether it is stale, which is exactly the human
attention this is supposed to free. A lock held on an open descriptor is
released by the kernel when the process goes away. Same reasoning, same
implementation, as `factory/chronicle/writer.py`.

FAIL CLOSED. `acquire()` raises rather than waiting forever, and
`assert_held()` raises when a mutation is attempted without the lease.
A writer that cannot prove it holds the lease does not get to write.

WHAT THIS MODULE DOES NOT DO. It does not retrofit the thirty existing
writers -- see `unleased_blend_writers()`, which counts them and is a
ratchet that can only shrink. It does not schedule; the Supervisor does
that. It does not know what a good arm looks like.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

LEASE_SCHEMA = "af-resource-lease/1"

#: The DAG already declares this. Read from there rather than restated,
#: so the number cannot drift between the scheduler's idea of capacity
#: and the lock's.
DAG_PATH = Path("agents") / "dag" / "af-r14.json"

#: Leases live beside the chronicle, not in gitignored `builds/`: a lease
#: whose holder is invisible to `git status` is a lease nobody can audit.
#: The lock FILES are ignored (runtime state); the registry of who may
#: hold one is not.
LEASE_DIR = Path("chronicle") / "_leases"

BLENDER = "blender"

ACQUIRE_TIMEOUT_SECONDS = 0.0      # fail closed by default; do not queue
POLL_SECONDS = 0.05


class LeaseError(Exception):
    """A lease that could not be taken, or a mutation attempted without
    one."""


#: Where `capacity_projection` got its answer. `ABSENT` means no mission
#: graph at all; `UNDECLARED` means a graph that exists and says nothing
#: about this resource. Neither is a capacity and neither may be read as
#: one -- which is the whole point of returning the source beside the
#: number.
FROM_PROJECTION = "PROJECTION"
NO_DAG = "ABSENT"
NOT_DECLARED = "UNDECLARED"


def capacity_projection(repo_root, resource=BLENDER):
    """(capacity, source), read through the DAG projection allowlist.

    `declared_capacity` below cannot tell a declared capacity of 1 apart
    from a missing declaration -- it answers 1 for both -- and that
    conflation is what let `acquire()` enforce a number nobody wrote
    down. This pair exposes the difference so a caller can refuse it.
    """
    from factory.fidelity import dagprojection

    path = Path(repo_root) / DAG_PATH
    if not path.is_file():
        return None, NO_DAG
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = dagprojection.resource_classes(data).get(resource) or {}
    capacity = entry.get("capacity")
    if not isinstance(capacity, int) or isinstance(capacity, bool):
        return None, NOT_DECLARED
    return capacity, FROM_PROJECTION


def declared_capacity(repo_root, resource=BLENDER) -> int:
    """What the DAG says, FOR REPORTING. One source of truth for the number.

    IT CANNOT FAIL CLOSED AND IS NOT ASKED TO. A missing graph answers 1
    here deliberately -- the restrictive direction -- and
    `tests/unit/supervisor/test_orchestration_invariants.py` pins that on
    purpose. The defect was never this function; it was that `acquire()`
    guarded on `capacity != 1`, so a MISSING declaration passed the guard
    exactly as a real capacity-1 declaration would. An absence and a
    declaration became the same answer at the one moment the difference
    matters. `acquire()` now asks `require_declared_capacity`.
    """
    capacity, source = capacity_projection(repo_root, resource)
    return capacity if source == FROM_PROJECTION else 1


def require_declared_capacity(repo_root, resource=BLENDER, *,
                              require_graph=False) -> int:
    """The fail-closed accessor. No silent 1.

    TWO ABSENCES, TREATED DIFFERENTLY, AND THE DIFFERENCE IS EVIDENCE.

    `UNDECLARED` -- a mission graph that exists and says nothing about
    this resource -- ALWAYS refuses. The graph had the opportunity to
    declare and did not, so reading 1 out of it is inventing a number.

    `ABSENT` -- no graph at all -- refuses only when the caller asks for
    one. A lease is deliberately usable outside a mission: a census
    fixture, a scratch directory, a non-git tree, and
    `tests/unit/supervisor/test_inherited_transaction.py` pins that a
    non-git directory still gets a lease. Under a resolved mission the
    caller passes `require_graph=True` and gets the strict answer.
    """
    capacity, source = capacity_projection(repo_root, resource)
    if source == NO_DAG:
        if require_graph:
            raise LeaseError(
                f"no mission graph at {Path(repo_root) / DAG_PATH}, so "
                f"nothing declares a capacity for {resource!r}. Under a "
                f"resolved mission this refuses rather than defaulting to 1: "
                f"a default is indistinguishable from a real declaration at "
                f"the one moment the difference matters.")
        return 1
    if source == NOT_DECLARED:
        raise LeaseError(
            f"the mission graph at {Path(repo_root) / DAG_PATH} declares no "
            f"integer capacity for {resource!r}. An UNDECLARED capacity is "
            f"not capacity 1, and treating it as 1 is how this lease came to "
            f"enforce a number nobody wrote down. Declare it.")
    return capacity


def _acquire_fd(fd) -> None:
    try:                                          # pragma: no cover
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    except ImportError:
        pass
    import msvcrt
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _release_fd(fd) -> None:
    try:                                          # pragma: no cover
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    except ImportError:
        pass
    import msvcrt
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


#: WHO IN THIS PROCESS ALREADY HOLDS EACH RESOURCE.
#:
#: THE NESTED-ACQUISITION PROBLEM. The protected thing is an EXCLUSIVE
#: BLENDER STATE TRANSACTION, and a transaction spans an entrypoint AND
#: every helper it calls. `lb_rig/g2_weights.py` owns a transaction and
#: calls `lb_rig/common.save_as()`. If the helper also tried to acquire,
#: it would block on a lock its own process is holding -- and because
#: this lease deliberately does NOT queue, that is not a slow path, it
#: is an immediate self-inflicted refusal.
#:
#: So the lease is REENTRANT WITHIN A PROCESS and exclusive between
#: processes, which is exactly the shape of the real constraint: one
#: Blender process may hold the geometry lease, and inside it the call
#: stack is already serial.
#:
#: The depth count matters. A nested handle must NOT release on exit, or
#: the helper returning would drop the entrypoint's lease half way
#: through its own transaction -- the failure this whole mechanism
#: exists to prevent, caused by the mechanism.

#: repo_root (as given) -> canonical checkout. Resolving shells out to
#: git, so the answer is cached per path for the life of the process.
_CANONICAL = {}


def canonical_root(repo_root) -> Path:
    """The ONE checkout every worktree shares, for lease purposes.

    A LEASE FILE UNDER A WORKTREE EXCLUDES NOBODY. Lanes run in their
    own worktrees -- there are 243 of them here -- so a lease resolved
    relative to the caller's root gives every lane a private lock file
    and lets them all write Blender at once. That is the exact scenario
    capacity-1 exists for, and it was measured failing before this
    existed: lane A held the canonical lease, lane B took a second one
    under `.worktrees/af-48bone-prose/` and proceeded.

    `git rev-parse --git-common-dir` answers with the shared .git from
    inside any linked worktree, so its parent is the canonical root.
    """
    key = str(Path(repo_root).resolve())
    if key in _CANONICAL:
        return _CANONICAL[key]
    root = None
    try:
        done = subprocess.run(
            ["git", "-C", key, "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=30)
        if done.returncode == 0 and done.stdout.strip():
            common = Path(done.stdout.strip())
            if not common.is_absolute():
                common = Path(key) / common
            root = common.resolve().parent
    except (OSError, subprocess.SubprocessError):
        root = None
    if root is None:
        # git could not answer. A checkout's own files say the same thing
        # (a worktree's `.git` file -> its admin dir -> `commondir`); read
        # them. A folder with no `.git` anywhere above it is a genuine
        # non-git root (a test fixture) and keeps its own path. A checkout
        # whose shared root CANNOT be established refuses: accepting the
        # caller's path would give that lane a private lock and a private
        # builds tree, and caching it would keep the split for the life of
        # the process (audit 2026-11-12 O5). A failure is never cached.
        root = _root_from_files(Path(key))
    _CANONICAL[key] = root
    return root


class CanonicalRootUnresolved(RuntimeError):
    """This is a git checkout but its shared root cannot be established: no
    lease, lock or builds path may be derived from the caller's own path."""


def _is_git_dir(d: Path) -> bool:
    """a real git directory: it has HEAD and an object store (what `git rev-parse --git-common-dir` would name)"""
    return d.is_dir() and (d / "HEAD").is_file() and (d / "objects").is_dir()


def _root_from_files(start: Path) -> Path:
    """The shared checkout root, PROVEN from the checkout's own files, for when git cannot answer.

      no `.git` at or above `start`        -> `start` (a genuine non-git folder, e.g. a test fixture)
      `.git` is a real git directory       -> its parent (the main checkout)
      `.git` is a file `gitdir: <dir>`:
          <dir>/commondir names a real git directory   -> that directory's parent (a linked worktree)
          no commondir, <dir> is itself a real git directory and is not a worktree admin directory
                                                       -> the folder holding the `.git` file (separate git dir, submodule)
      anything else (missing, empty, malformed or unreadable metadata; a worktree admin directory without commondir;
      a common directory that is not a git directory)  -> CanonicalRootUnresolved

    Nothing is inferred from a path's shape: a root is returned only when the files prove it (audit 2026-11-12 O5, review R2)."""
    marker = next((d / ".git" for d in (start, *start.parents) if (d / ".git").exists()), None)
    if marker is None:
        return start
    try:
        if marker.is_dir():
            if not _is_git_dir(marker):
                raise ValueError("%s is not a git directory (no HEAD and object store)" % marker)
            return marker.parent.resolve()
        text = marker.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:") or not text[len("gitdir:"):].strip():
            raise ValueError("%s holds no gitdir pointer" % marker)
        admin = Path(text[len("gitdir:"):].strip())
        if not admin.is_absolute():
            admin = marker.parent / admin
        if not admin.is_dir():
            raise ValueError("the git directory %s it points at does not exist" % admin)
        cd = admin / "commondir"
        if cd.exists():
            rel = cd.read_text(encoding="utf-8").strip()
            if not rel:
                raise ValueError("%s is empty" % cd)
            common = (Path(rel) if Path(rel).is_absolute() else admin / rel).resolve()
            if not _is_git_dir(common):
                raise ValueError("the common git directory %s named by %s is not a git directory" % (common, cd))
            return common.parent
        if admin.parent.name == "worktrees" or (admin / "gitdir").exists():
            raise ValueError("the worktree admin directory %s has no commondir, so the shared git directory is not established" % admin)
        if not _is_git_dir(admin):
            raise ValueError("%s is not a git directory (no HEAD and object store)" % admin)
        return marker.parent.resolve()                # a separate git dir / submodule: this folder is its own checkout root
    except (OSError, ValueError) as exc:
        raise CanonicalRootUnresolved(
            "%s is a git checkout but its shared root cannot be proven (git did not answer and %s): refusing to derive a lock or builds root from the caller's path"
            % (start, exc)) from exc


def builds_root(repo_root) -> Path:
    """The ONE runtime `builds/` tree, beneath the canonical checkout.

    Project rule ("Runtime builds checkout ownership"): a production
    worktree may author tracked code and evidence, but its launchers must
    resolve candidate output, job state, preview ledgers and review queues
    beneath the canonical builds root.  Measured failing before this
    existed: the relay-producer-integration worktree accumulated 7 GB of
    `builds/` of its own (the whole lord-z finish mission, 266 preview
    ledger rows, the z4a chain evidence) that `preview-status`, `mission
    status` and `finish-status` run from the main checkout could not see.
    Outside a git checkout this is `<repo_root>/builds`, so tests with a
    bare temporary root are unaffected.
    """
    return canonical_root(repo_root) / "builds"


_HELD = {}
#: resource -> the identity of the real holder in THIS process.
#: `_HELD` counts reentrancy depth; it cannot answer WHO holds it.
_HOLDER = {}


def held_locally(resource=BLENDER) -> bool:
    """Does THIS process already own this transaction?"""
    return resource in _HELD


def require_transaction(resource=BLENDER) -> None:
    """Assert an owner exists, without becoming one.

    For a helper classified CALLER_ALREADY_OWNS_TRANSACTION: it must not
    acquire (that is nested acquisition dressed up as safety) and it must
    not proceed unowned either. It asserts, and fails closed.
    """
    if resource not in _HELD:
        raise LeaseError(
            f"this code mutates {resource} state but no transaction is "
            f"open in this process. It is a HELPER: its caller is "
            f"supposed to own the transaction. Wrap the entrypoint in "
            f"`with BlendWriter(repo_root, stage=...)` rather than "
            f"acquiring here -- a helper that acquires makes every "
            f"caller's transaction end early.")


class WriterLease:
    """Exclusive, capacity-1, released by the kernel on death.

    Usage is deliberately a context manager, because the failure mode
    being prevented is "a writer forgot to release", and a `with` block
    cannot forget.
    """

    def __init__(self, repo_root, resource=BLENDER, *, holder=None,
                 mission_authority_digest=None,
                 timeout=ACQUIRE_TIMEOUT_SECONDS):
        self.repo_root = Path(repo_root)
        self.resource = resource
        self.holder = holder or f"pid:{os.getpid()}"
        self.timeout = timeout
        self._fd = None
        self.nested = False
        self.acquired_utc = None
        #: Set when this lease is taken UNDER a resolved mission. It is
        #: what turns the capacity check strict: with a mission in force
        #: there is a graph, and a graph that declares nothing about this
        #: resource must refuse rather than default.
        self.mission_authority_digest = mission_authority_digest
        #: PROJECTION / ABSENT / UNDECLARED, recorded at acquire() so a
        #: reader of a held lease can tell what was actually enforced
        #: rather than assuming the number came from somewhere.
        self.capacity_source = None

    @property
    def path(self) -> Path:
        # CANONICAL, never the caller's worktree -- see canonical_root().
        return (canonical_root(self.repo_root) / LEASE_DIR
                / f"{self.resource}.lease")

    @property
    def held(self) -> bool:
        """True for the real holder AND for a nested handle: both are
        inside the transaction, which is what callers actually ask."""
        return self._fd is not None or self.nested

    def acquire(self) -> "WriterLease":
        # REENTRANT WITHIN THE PROCESS. A helper called by an entrypoint
        # that already owns the transaction gets a nested handle, not a
        # deadlock against itself.
        if self.resource in _HELD:
            self.nested = True
            _HELD[self.resource] += 1
            self.acquired_utc = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            return self

        capacity = require_declared_capacity(
            self.repo_root, self.resource,
            require_graph=bool(self.mission_authority_digest))
        self.capacity_source = capacity_projection(
            self.repo_root, self.resource)[1]
        if capacity != 1:
            raise LeaseError(
                f"{self.resource} declares capacity {capacity}; this "
                f"lease implements capacity 1 only and will not pretend "
                f"to enforce a number it cannot")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                _acquire_fd(fd)
                self._fd = fd
                _HELD[self.resource] = 1
                _HOLDER[self.resource] = (
                    f"{self.holder}:{uuid.uuid4().hex[:12]}")
                self.acquired_utc = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise LeaseError(
                        f"the {self.resource} writer lease is already "
                        f"held. Capacity is 1 -- one process may hold "
                        f"the geometry lease -- so this run does not "
                        f"get to write. It is not queued: a second "
                        f"Blender writer waiting to start is a second "
                        f"Blender writer.")
                time.sleep(POLL_SECONDS)

    def release(self) -> None:
        """A NESTED handle releases nothing.

        If it did, a helper returning would drop the entrypoint's lease
        half way through its transaction -- the exact failure this
        mechanism exists to prevent, caused by the mechanism.
        """
        if self.nested:
            self.nested = False
            if _HELD.get(self.resource):
                _HELD[self.resource] -= 1
            return
        if self._fd is not None:
            _release_fd(self._fd)
            os.close(self._fd)
            self._fd = None
            _HELD.pop(self.resource, None)
            _HOLDER.pop(self.resource, None)

    def assert_held(self) -> None:
        """Call before mutating. Fail closed."""
        if not self.held:
            raise LeaseError(
                f"a {self.resource}-mutating operation was attempted "
                f"without the writer lease. Take it with "
                f"`with WriterLease(repo_root): ...` or prove the path "
                f"is read-only.")

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


# ---------------------------------------------------------------------
# the census: who mutates Blender WITHOUT asking
# ---------------------------------------------------------------------

#: A module is protected when it goes through the sanctioned writer, or
#: when it takes the lease directly. `BlendWriter` is the preferred form
#: because it binds the lease AND the stage report together and covers
#: the WHOLE transaction; the raw lease is accepted for paths that
#: mutate without saving a candidate.
_TAKES_LEASE = re.compile(
    r"BlendWriter\(|WriterLease\(|assert_held\("
    r"|from factory\.supervisor import (lease|blendwriter)"
    r"|from factory\.supervisor\.(lease|blendwriter) import")


#: DETECTION LIVES IN `census.py`. It was rewritten against an
#: adversarial audit that broke the previous version six ways -- the
#: sharpest being that keying on `save_as_mainfile(` alone missed
#: `bpy.ops.export_scene.fbx(`, and so missed `lb_unity/u0_export.py`,
#: the module that produces the FBX that becomes the Unity avatar.
#: This module owns the LEASE; that one owns finding who needs it.
from factory.supervisor.census import (          # noqa: E402
    DELEGATED_NESTED_DIR, parent_owned_writers,
    MUTATION_APIS, blend_writers, mutation_apis_in,
    prose_only_lease_claims as _prose_claims, untracked_blend_writers)

#: Still the canonical "saved a candidate" call, kept for readers.
_MUTATES = "save_as_mainfile("


def prose_only_lease_claims(repo_root) -> list:
    return _prose_claims(repo_root, _TAKES_LEASE)


def unleased_blend_writers(repo_root) -> list:
    """Every tracked module that mutates a .blend without taking the
    lease.

    THIS IS A RATCHET, NOT AN ALLOWANCE. The list may only get shorter.
    It is long today -- every one of these predates the lease existing --
    and that is precisely the measured size of the autonomy blocker,
    stated as a number rather than as a worry.
    """
    out = []
    for rel in sorted(blend_writers(repo_root)):
        if _TAKES_LEASE.search(sources_of(repo_root, rel)):
            continue
        out.append(rel)
    # PARENT-OWNED nested Lord Z writers are protected by the dispatcher
    # that asserts the launcher's token before any of them can run
    # (census.PARENT_OWNED_RULE). Proven structurally, and only when the
    # dispatcher census has no problem at all; an unregistered nested
    # writer stays here and fails the ratchet.
    if any(rel.startswith(DELEGATED_NESTED_DIR) for rel in out):
        owned = set(parent_owned_writers(repo_root))
        out = [rel for rel in out if rel not in owned]
    return out


def _tracked(repo_root, pattern="blender_scripts/*.py") -> list:
    from factory.supervisor.census import _tracked as tracked
    return tracked(repo_root, pattern)


def sources_of(repo_root, rel) -> str:
    return (Path(repo_root) / rel).read_text(encoding="utf-8",
                                             errors="replace")


#: Where each unleased writer is accounted for. Read here, and by
#: `tests/unit/supervisor/test_blend_write_paths.py`, from ONE file --
#: two copies of this list would drift, and the thing they would drift
#: about is whether a robot may run Blender unsupervised.
WRITE_PATHS_CONTRACT = Path("contracts") / "pipeline" / \
    "blend-write-paths.json"

#: Classifications that still owe work. The other three
#: (ALREADY_INDIRECTLY_PROTECTED, TEST_OR_FIXTURE, LEGACY_OR_DEAD) are
#: finished answers.
OPEN_DEBT = ("SANCTIONED_WRITER_NEEDS_LEASE", "UNSAFE_HIDDEN_WRITER")


def write_path_classifications(repo_root) -> dict:
    path = Path(repo_root) / WRITE_PATHS_CONTRACT
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["path"]: row for row in data.get("paths") or []}


def autonomy_report(repo_root) -> dict:
    """Can unattended Blender authoring be trusted yet? Measured.

    THREE THINGS MUST ALL HOLD, and the verdict is derived from them
    rather than asserted: nothing mutates a .blend without the lease;
    every module that does is classified; and no classification is still
    an open debt. A module nobody has looked at is not a safe module --
    it is an unexamined one, and unexamined counts as unsafe here.
    """
    unleased = unleased_blend_writers(repo_root)
    classified = write_path_classifications(repo_root)

    unaccounted = [rel for rel in unleased if rel not in classified]
    debt = sorted(path for path, row in classified.items()
                  if row.get("classification") in OPEN_DEBT
                  and path in unleased)
    unsafe = sorted(path for path, row in classified.items()
                    if row.get("classification") == "UNSAFE_HIDDEN_WRITER"
                    and path in unleased)

    trustworthy = not unleased
    if trustworthy:
        why = ("every tracked module that calls save_as_mainfile( goes "
               "through the sanctioned writer or takes the capacity-1 "
               "lease first.")
    elif unaccounted:
        why = (f"{len(unaccounted)} of {len(unleased)} unleased writers "
               f"are not classified in {WRITE_PATHS_CONTRACT.as_posix()} "
               f"at all. An unexamined write path counts as unsafe: "
               f"nobody has established whether it can run beside a "
               f"sanctioned writer.")
    else:
        why = (f"all {len(unleased)} unleased writers are classified, and "
               f"{len(debt)} still owe a lease ({len(unsafe)} of those "
               f"are UNSAFE_HIDDEN_WRITER). Until that reaches 0 a module "
               f"can still mutate a .blend without asking, so two writers "
               f"remain possible and unattended authoring is NOT "
               f"trustworthy.")

    return {
        "schema": "af-blender-autonomy/2",
        "declared_capacity": declared_capacity(repo_root),
        "lease_enforced": True,
        "unleased_writers": unleased,
        "unleased_count": len(unleased),
        "classified_count": len([p for p in unleased if p in classified]),
        "unaccounted_writers": unaccounted,
        "open_debt": debt,
        "unsafe_hidden_writers": unsafe,
        "unattended_blender_trustworthy": trustworthy,
        "why": why,
        "classification": "ORCHESTRATION / RESOURCE-SAFETY",
    }


# ---------------------------------------------------------------------
# THE TRANSACTION CROSSES A PROCESS BOUNDARY
#
# The 73 sanctioned writers do not run in this process. They run INSIDE
# Blender, spawned as `blender --background --python <script>`, and the
# mutation transaction Gary defined -- open, mutate, save -- is bounded
# by that subprocess, not by any function inside it.
#
# So converting the 73 in-Blender scripts to take a lease would protect
# the middle of the transaction and leave both ends open: Blender loads
# the .blend before the script's first line runs, and flushes after its
# last. A second Blender launched in that window collides with the
# first, and every in-script lease would have reported success.
#
# The owner is therefore the LAUNCHER, which is the only thing alive for
# the whole transaction. It holds the real OS lock and passes a token
# down; the in-Blender script asserts the token rather than acquiring
# anything, because a child taking its own lock on a resource its parent
# already holds is either a deadlock or a lie.
# ---------------------------------------------------------------------

TRANSACTION_ENV = "AF_BLENDER_TRANSACTION"


def transaction_env(base=None, resource=BLENDER) -> dict:
    """Environment for a spawned Blender, proving an owner upstream.

    Refuses when this process does not hold the lease. A launcher that
    forgot to acquire would otherwise stamp the token anyway and the
    child would trust it -- which is worse than no token, because it
    looks like proof.
    """
    if resource not in _HELD:
        raise LeaseError(
            f"refusing to spawn Blender without holding the {resource} "
            f"transaction. The launcher is the only thing alive for the "
            f"whole open-mutate-save cycle, so it is the only thing that "
            f"can own it.")
    #: pid + a per-acquisition nonce, so a stale token from an earlier
    #: run cannot be mistaken for this transaction. It is a COOPERATION
    #: token, not a security boundary -- the real exclusion is the OS
    #: lock the launcher is holding while the child runs.
    env = dict(os.environ if base is None else base)
    env[TRANSACTION_ENV] = _HOLDER[resource]
    return env


def inherited_transaction() -> str | None:
    """The upstream owner, when this process was spawned inside one."""
    return os.environ.get(TRANSACTION_ENV) or None


def assert_inherited_transaction(what="this script") -> str:
    """In-Blender side. Assert an owner exists; never acquire one.

    Fails closed. An unsanctioned `blender -b --python foo.py` run by
    hand has no owner, and that is exactly the case that has been
    corrupting files -- so it stops here rather than being warned about.
    """
    holder = inherited_transaction()
    if not holder:
        raise LeaseError(
            f"{what} mutates Blender state but was not launched inside a "
            f"transaction. Launch it through a tool that holds the "
            f"capacity-1 lease; running it directly can collide with "
            f"another Blender that is already open on the same file.")
    return holder
