"""The single canonical writer for factory history.

ONE WRITER, ON PURPOSE. Before this module the release history had two
independent writers -- `factory/avatar/certify.py` and
`factory/avatar/humantest.py` -- both opening the same JSON file, both
re-reading before writing to lose a race gracefully. That worked because
the file was small and the races were rare, not because it was safe. A
third writer would have made it a matter of time.

So every producer of history now goes through `Chronicle.append`, and
the concurrency is handled once, here, with an actual lock rather than
with a hopeful re-read.

WHY JSONL AND NOT ONE BIG JSON OBJECT. The parity ledger rewrote its
entire document on every append -- read, mutate, serialise, atomic
replace. That is correct and it does not scale to the volume the
Supervisor will produce, and worse, it means every append rewrites bytes
that are supposed to be immutable, so `git diff` on the history shows a
whole-file change for a one-row addition. One event per line means an
append touches only the end of the file and a diff shows exactly the
events that were added.

WHAT IS PRESERVED FROM THE LEDGER, deliberately and by name:

  * the monotonic `seq` check -- "a sequence that repeats or goes
    backwards is a ledger that was edited, and an edited append-only
    ledger answers nothing";
  * `fsync` before the lock is dropped, so a crash cannot lose an event
    the caller was told was written;
  * a rollback is a new row, never a deletion.

WHAT IS NEW: idempotency. `event_id` is derived from the event's
content, so a worker that retries after a timeout, or a migration that
is run twice, appends nothing the second time and is told so. The old
ledger had no protection against this at all.

THE WRITER DOES NOT COMMIT. `chronicle/` is tracked, but a git commit
per event would make the working tree unusable during a wave. Commits
happen at checkpoint boundaries -- a lane delivered, a candidate
promoted, a Gary decision, a workflow version change -- which is the
Supervisor's job and not this module's.
"""
from __future__ import annotations

import json
import subprocess
import os
import time
from pathlib import Path

from factory.chronicle.event import (SCHEMA, ChronicleError, build,
                                     canonical, verify_digest)

#: Tracked, at the repository root. Verified against `.gitignore`: the
#: ignore list covers `builds/`, `worktrees/`, `.worktrees/` and
#: friends, and nothing there matches `chronicle/`. That is the entire
#: point of the location -- the previous home, `builds/_avatar/`, was
#: gitignored AND absent from the 506 MB backup, so the one enforced
#: record of what was built, requested and worn was a single copy on one
#: disk.
CHRONICLE_DIR = Path("chronicle")
EVENTS_NAME = "events.jsonl"
LOCK_NAME = ".lock"

#: Who is allowed to admit an event to canonical history. A worker is
#: NOT on this list, and that is the point -- see
#: `assert_canonical_checkout` below.
ADMITTING_ACTORS = ("lead", "supervisor")


def _require_gary_quote(event: dict) -> None:
    """Refuse claims attributed to Gary without his words and their location.

    A human actor label is provenance, not a convenience default.  The quote
    and its evidence path are deliberately top-level fields so every reader can
    audit the attribution without knowing an event-specific payload shape.
    """
    if event.get("actor_type") != "gary":
        return
    quote = event.get("user_quote")
    location = event.get("evidence_path")
    if not isinstance(quote, str) or not quote.strip():
        raise ChronicleError(
            "actor_type 'gary' requires user_quote with an exact Gary quote")
    if not isinstance(location, str) or not location.strip():
        raise ChronicleError(
            "actor_type 'gary' requires evidence_path naming where the exact "
            "Gary quote was recorded")


def is_linked_worktree(repo_root) -> bool:
    """True in a `git worktree` checkout, false in the canonical clone.

    Cheap and exact: git puts a `.git` DIRECTORY in the main working
    tree and a `.git` FILE containing `gitdir: ...` in every linked
    worktree. Verified against this repo's own `worktrees/` tree.
    """
    marker = Path(repo_root) / ".git"
    return marker.is_file()


COORDINATING_MARKER = Path("chronicle") / "COORDINATING_CHECKOUT.json"
_LINKED_MESSAGE = ("{} is a linked git worktree, and canonical chronicle history is written only from the coordinating checkout by the Lead or Supervisor. "
                   "A worker records facts with factory.chronicle.proposal.propose(); the Lead admits them after verifying the evidence. Worker claims are REPORTED until something checks them.")


def _read_lines(path):
    try:
        return Path(path).read_bytes().splitlines()
    except OSError:
        return []


def coordinating_refusal(repo_root, avatar_id=None):
    """None when this linked worktree is a DECLARED coordinating checkout that may record; otherwise why it may not.

    Why this exists (2026-10-15): the work of the Lord Z rebuild moved into a linked worktree, where every append raised and nothing was recorded after 2026-10-01 -
    while the main checkout's Chronicle (18 events, 2026-09-29..2026-10-01) was never committed, so the worktree's copy even stopped on 2026-09-29.  A declared coordinator is allowed ONLY if
      1. `chronicle/COORDINATING_CHECKOUT.json` in THIS worktree names THIS worktree and a reason, and
      2. for the avatar being written, the main checkout's events file is a byte-for-byte PREFIX of this worktree's: the worktree can only EXTEND the canonical history, never fork it.
    The main checkout itself is never written by this path."""
    root = Path(repo_root)
    marker = root / COORDINATING_MARKER
    if not marker.is_file():
        return "no chronicle/COORDINATING_CHECKOUT.json in this worktree"
    try:
        doc = json.loads(marker.read_text("utf-8"))
    except (OSError, ValueError):
        return "COORDINATING_CHECKOUT.json is unreadable"
    if not doc.get("reason") or Path(str(doc.get("checkout", ""))).resolve() != root.resolve():
        return "COORDINATING_CHECKOUT.json does not name this worktree with a reason"
    try:
        common = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "cannot locate the main checkout"
    main = Path(common).parent if common else None
    if main is None or not main.is_dir():
        return "cannot locate the main checkout"
    names = [avatar_id] if avatar_id else [d.name for d in (main / CHRONICLE_DIR).iterdir() if (d / EVENTS_NAME).is_file()]
    for name in names:
        theirs, ours = _read_lines(main / CHRONICLE_DIR / name / EVENTS_NAME), _read_lines(root / CHRONICLE_DIR / name / EVENTS_NAME)
        if ours[:len(theirs)] != theirs:
            return f"this worktree's {name} chronicle is not an extension of the main checkout's ({len(theirs)} events there, {len(ours)} here): copy the main checkout's tail first"
    return None


def assert_canonical_checkout(repo_root, avatar_id=None) -> None:
    """Canonical history is written in ONE place, by ONE role.

    Every lane runs in its own `worktrees/<task-id>` checkout. If each
    of them appended to `chronicle/<avatar>/events.jsonl` directly, the
    file would diverge per worktree and every integration would be a
    JSONL merge conflict -- rebuilding, inside a nicer directory, the
    exact fragmentation this subsystem exists to end. Worse, a worker's
    unverified claim would enter the record as history.

    So the flow is one-directional:

        worker -> af-lane-result/1 + proposed events + evidence
               -> Lead/Supervisor VERIFIES
               -> one canonical writer
               -> chronicle/

    A worker that wants to record something calls
    `factory.chronicle.proposal.propose`, which writes into the lane's
    own output namespace and conflicts with nobody.
    """
    if is_linked_worktree(repo_root):
        why = coordinating_refusal(repo_root, avatar_id)
        if why is None:
            return
        raise ChronicleError(_LINKED_MESSAGE.format(repo_root) + " Declared-coordinator refusal: " + why + ".")


#: How long a writer waits for the lock before giving up. Long enough
#: that a slow fsync on a busy disk is not an error; short enough that a
#: genuinely stuck holder is reported rather than waited on forever.
LOCK_TIMEOUT_SECONDS = 30.0
LOCK_POLL_SECONDS = 0.05


def _acquire(fd) -> None:
    """Take an exclusive advisory lock, or raise OSError."""
    try:                                          # pragma: no cover
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    except ImportError:
        pass
    import msvcrt
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _release(fd) -> None:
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
        # Already released, or the handle is going away with the
        # process. Either way the lock is not held.
        pass


class _ExclusiveLock:
    """An OS-level lock, so it dies with the process that holds it.

    A lock implemented as "create a file, delete it afterwards" leaks a
    stale lock every time a worker is killed, and workers here ARE
    killed -- by session limits, by provider 429s, by the operator. An
    advisory lock on an open descriptor is released by the kernel when
    the process goes away, which is the property that matters.
    """

    def __init__(self, path, timeout=LOCK_TIMEOUT_SECONDS):
        self.path = Path(path)
        self.timeout = timeout
        self._fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                _acquire(self._fd)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    os.close(self._fd)
                    self._fd = None
                    raise ChronicleError(
                        f"could not take the chronicle lock at "
                        f"{self.path} within {self.timeout}s. Another "
                        f"writer is holding it, or a previous one is "
                        f"wedged.")
                time.sleep(LOCK_POLL_SECONDS)

    def __exit__(self, *exc):
        if self._fd is not None:
            _release(self._fd)
            os.close(self._fd)
            self._fd = None
        return False


#: The one actor whose decisions this factory may not overwrite for
#: him. `verdict.record()` stamps every human verdict with it.
HUMAN_ACTOR = "gary"

#: The event type a human verdict is recorded as.
VERDICT_EVENT = "decided"


#: The human verdicts that REFUSE something. Duplicated from
#: `factory.chronicle.verdict` rather than imported, to keep the single
#: canonical writer free of a dependency on the vocabulary layer above
#: it; `tests/unit/chronicle/test_supersession_scope.py` pins the two
#: lists together so a new refusal cannot be added to one alone.
REFUSAL_VERDICTS = ("REJECT_VISUAL", "CHANGE_AGAIN", "PHYSICAL_QA_FAIL")


def is_human_verdict(row) -> bool:
    """A decision Gary made, as opposed to one derived on his behalf."""
    if not row or row.get("actor_type") != HUMAN_ACTOR:
        return False
    # A Relay face-assembly verdict (factory.qa.face_records) is Gary's answer too: without this a machine could supersede his REJECT of a region or a baseline.
    return row.get("event_type") == VERDICT_EVENT or (row.get("event_type") == "face_assembly_record" and row.get("kind") == "verdict")


def _verdict_of(row) -> str:
    """The verdict string, or empty when the row does not carry one.

    `decision` IS NOT ALWAYS A MAPPING, and this used to assume it was.
    Five canonical rows prove otherwise: seqs 402, 414 and 419 record a
    prose ruling as a bare STRING, and 407 and 410 carry `null`. The old
    body called `.get()` on the string and raised AttributeError.

    It was LATENT rather than live only because no `supersedes` edge
    currently targets one of those rows -- and every one of them is a
    scope-of-work ruling, which is exactly the kind of record a Lead
    closes out with a supersession. `may_supersede` is the caller, so
    the crash would have landed in the one function that decides whether
    a machine may withdraw a human refusal.

    THE ANSWER FOR A ROW WITH NO STRUCTURED VERDICT IS "" AND THAT IS
    THE SAFE ANSWER, not a convenient one. `may_supersede` refuses when
    the target's verdict is in REFUSAL_VERDICTS; "" is not in that list,
    so a prose ruling stays supersedable, which is what a scope ruling
    should be. A row that really is a human REFUSAL carries the
    structured shape `verdict.record()` writes and is still protected.

    Found by lane w1-approval-reader while repairing the same assumption
    in `factory/visualapproval.py`, and reported rather than reached
    for: the lane did not own this file.
    """
    decision = (row or {}).get("decision")
    if not isinstance(decision, dict):
        return ""
    return str(decision.get("verdict") or "")


def may_supersede(by, target) -> bool:
    """May `by` retract `target`?

    One rule, and it is ASYMMETRIC on purpose:

        A MACHINE MAY WITHDRAW A HUMAN APPROVAL.
        A MACHINE MAY NOT WITHDRAW A HUMAN REFUSAL.

    The asymmetry is the whole point, and it is this repository's
    standing discipline applied to supersession. Withdrawing an
    APPROVAL moves a candidate toward RED -- it removes a permission,
    and a correction that says "that approval was overtaken" must be
    able to land, which is exactly what `test_lb_freeze.py` clause 3
    requires and has required all along. Withdrawing a REFUSAL moves it
    toward GREEN, and a machine handing itself a green light by erasing
    Gary's "no" is the false-green failure this tree keeps paying for.

    THE INCIDENT. On 2026-09-06 a `lead` event closing the R1 arm line
    of work declared `supersedes` on Gary's REJECT_VISUAL of that
    candidate, meaning only "stop scheduling this". Because every
    declared edge was honored, his rejection vanished from
    `verdict.state_of` -- which then reported the shipped avatar's
    visual verdict as None -- and from `current_status`, which stopped
    counting the one verdict resting on unverifiable evidence.

    NOT FROM `visualapproval`, and the reason is luck rather than
    design: that module filters superseded decisions through this same
    function, but it binds by GATE and candidate digest, and event
    c4439d14 carries `gate: None` and `candidate_sha256: None`. So no
    gate answer flipped. This log holds exactly one gate-scoped
    decision today -- GATE-LB-VR1-VISUAL -- and it is an approval, so
    there is currently no gate-scoped REFUSAL for such an edge to
    erase. What is fixed here is therefore an exposure, not a harm
    that was done: the first gate-scoped rejection Gary records would
    have been retractable by any Lead note that named it.

    A refusal that was recorded in error is corrected by Gary, or by
    leaving it in place and recording why it was wrong. It is not
    corrected by a machine deleting it from the derived views.

    An UNKNOWN target is honored. An edge naming an event id this log
    does not contain says nothing about a human verdict, and treating a
    dangling reference as a violation would turn a typo into a silent
    resurrection of whatever it meant to retract.
    """
    if target is None:
        return True
    if not is_human_verdict(target):
        return True
    if _verdict_of(target) not in REFUSAL_VERDICTS:
        return True
    return is_human_verdict(by)


class Chronicle:
    """One avatar's history: append, read, verify."""

    def __init__(self, repo_root, avatar_id: str):
        self.repo_root = Path(repo_root)
        self.avatar_id = avatar_id

    # -- locations ----------------------------------------------------
    @property
    def dir(self) -> Path:
        return self.repo_root / CHRONICLE_DIR / self.avatar_id

    @property
    def path(self) -> Path:
        return self.dir / EVENTS_NAME

    @property
    def lock_path(self) -> Path:
        return self.dir / LOCK_NAME

    # -- reading ------------------------------------------------------
    def read(self) -> list:
        """Every event, in file order.

        A torn final line -- the signature of a crash mid-append -- is
        REPORTED, not silently dropped. Silently dropping it would mean
        the log quietly loses an event and still looks healthy, which is
        the false-green pattern this whole subsystem exists to end.
        """
        if not self.path.is_file():
            return []
        rows = []
        with self.path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    rows.append(json.loads(text))
                except ValueError as exc:
                    raise ChronicleError(
                        f"{self.path}:{number} is not valid JSON "
                        f"({exc}). If this is the last line it is a "
                        f"torn append from a killed writer; the event "
                        f"was never acknowledged, and truncating that "
                        f"one line restores the log.") from exc
        return rows

    def _next_seq(self, rows) -> int:
        return max((row.get("seq", -1) for row in rows), default=-1) + 1

    # -- appending ----------------------------------------------------
    def append(self, event_type, *, actor_type, status, subject=None,
               logical_key=None, admitted_by="lead", **payload):
        """Append one event. Returns `(event, created)`.

        `created` is False when the event was already present -- the
        idempotent case. Callers that care about the difference (a
        migration reporting how many rows it actually wrote) get it
        without having to diff the log themselves.
        """
        event = build(avatar_id=self.avatar_id, event_type=event_type,
                      actor_type=actor_type, status=status,
                      subject=subject, logical_key=logical_key,
                      **payload)
        return self.append_event(event, admitted_by=admitted_by)

    def append_event(self, event: dict, *, admitted_by="lead"):
        """The one place bytes are added to a chronicle.

        `admitted_by` names the role that took responsibility for this
        event being true. It is recorded on the row, so "who let this
        in" is answerable later without archaeology.
        """
        if admitted_by not in ADMITTING_ACTORS:
            raise ChronicleError(
                f"{admitted_by!r} may not admit events to canonical "
                f"history; the admitting roles are "
                f"{list(ADMITTING_ACTORS)}. A worker proposes, the Lead "
                f"admits.")
        _require_gary_quote(event)
        assert_canonical_checkout(self.repo_root, self.avatar_id)
        if event.get("schema_version") != SCHEMA:
            raise ChronicleError(
                f"event declares schema {event.get('schema_version')!r},"
                f" not {SCHEMA!r}")
        if event.get("avatar_id") != self.avatar_id:
            raise ChronicleError(
                f"event belongs to {event.get('avatar_id')!r}, not "
                f"{self.avatar_id!r}")
        if not verify_digest(event):
            raise ChronicleError(
                "this event's provenance_digest does not match its "
                "content. It was built wrong or edited after the fact; "
                "either way it is not going into an append-only log.")

        self.dir.mkdir(parents=True, exist_ok=True)
        with _ExclusiveLock(self.lock_path):
            # Read INSIDE the lock. Reading outside it is how the old
            # two-writer ledger could still interleave.
            rows = self.read()
            for existing in rows:
                if existing.get("event_id") == event["event_id"]:
                    return existing, False

            if event.get("event_type") == "visual_review_requested":
                from factory.qa import approval_readiness
                try:
                    approval_readiness.require(
                        self.repo_root, self.avatar_id, (event.get("subject") or {}).get("sha256"),
                        event.get("component_id") or event.get("scope"),
                        purpose=event.get("review_purpose", "appearance"),
                        subject_kind=event.get("subject_kind", "candidate"))
                except approval_readiness.NotReady as exc:
                    raise ChronicleError(str(exc)) from exc
            stamped = dict(event)
            stamped["seq"] = self._next_seq(rows)
            stamped["admitted_by"] = admitted_by
            line = canonical(stamped) + "\n"

            with self.path.open("a", encoding="utf-8",
                                newline="\n") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return stamped, True

    # -- integrity ----------------------------------------------------
    def verify(self) -> dict:
        """Is this log still an append-only log?

        Three questions, because three different things can go wrong:
        an event edited in place (digest), the file reordered or a row
        removed (sequence), and the same event written twice (id).
        """
        rows = self.read()
        bad_digest, duplicate_ids, sequence_faults = [], [], []
        seen, last = {}, -1
        for index, row in enumerate(rows):
            if not verify_digest(row):
                bad_digest.append(row.get("event_id") or f"row {index}")
            event_id = row.get("event_id")
            if event_id in seen:
                duplicate_ids.append(event_id)
            seen[event_id] = index
            seq = row.get("seq")
            if not isinstance(seq, int) or seq <= last:
                sequence_faults.append(
                    f"row {index}: seq {seq!r} after {last}")
            else:
                last = seq
        ok = not (bad_digest or duplicate_ids or sequence_faults)
        return {
            "schema": "af-chronicle-verify/1",
            "avatar_id": self.avatar_id,
            "path": str(self.path),
            "events": len(rows),
            "ok": ok,
            "tampered_digests": bad_digest,
            "duplicate_event_ids": duplicate_ids,
            "sequence_faults": sequence_faults,
            "what_ok_means": (
                "every event still hashes to its recorded "
                "provenance_digest, no event_id appears twice, and the "
                "sequence is strictly increasing. It does NOT mean the "
                "claims in the events are true -- that is what each "
                "event's own `status` field is for."),
        }

    # -- questions ----------------------------------------------------
    def by_type(self, event_type: str) -> list:
        return [row for row in self.read()
                if row.get("event_type") == event_type]

    def latest(self, event_type: str):
        rows = self.by_type(event_type)
        return rows[-1] if rows else None

    def supersession_edges(self) -> list:
        """Every DECLARED edge, honored or not.

        Declaring an edge and having it honored are different things --
        see `superseded_ids`. A scheduler legitimately wants every
        declaration, because "the Lead closed this line of work" is a
        real fact about the plan even when the Lead had no standing to
        retract the verdict underneath it.
        """
        rows = self.read()
        by_id = {row.get("event_id"): row for row in rows}
        out = []
        for row in rows:
            for event_id in row.get("supersedes") or ():
                out.append({
                    "by": row.get("event_id"),
                    "by_event_type": row.get("event_type"),
                    "by_actor_type": row.get("actor_type"),
                    "target": event_id,
                    "target_event_type": (
                        by_id.get(event_id) or {}).get("event_type"),
                    "target_actor_type": (
                        by_id.get(event_id) or {}).get("actor_type"),
                    "honored": may_supersede(row, by_id.get(event_id)),
                })
        return out

    def superseded_ids(self) -> set:
        """Which events a later event LEGITIMATELY overtook.

        Computed on read and never written back into the superseded
        event, because editing a row in an append-only log is the thing
        that makes it stop being one.

        NOT EVERY DECLARED EDGE IS HONORED, and this file is why. On
        2026-09-06 a `lead` event closing a line of work declared
        `supersedes` on Gary's REJECT_VISUAL of the R1 arm candidate,
        intending only "stop scheduling this". Because this function
        honored every edge unconditionally, the effect was far larger:
        `verdict.state_of` reported the shipped avatar's visual verdict
        as None, and `current_status` stopped counting the one verdict
        that rests on unverifiable SESSION_TRANSCRIPT evidence.
        `visualapproval` escaped only because that event carries no
        gate and no candidate digest to bind by -- luck, not design.

        That is a machine retracting a human decision, which no amount
        of good intent makes acceptable. `may_supersede` states the
        rule and the asymmetry that goes with it: a machine may
        withdraw a human APPROVAL, never a human REFUSAL.

        Nothing else changes. Every other edge in this repository's
        history -- promoted over promoted, certified over certified,
        note over note -- is like-for-like and is honored exactly as
        before; the scoped rule was measured against all 378 events and
        changed the disposition of precisely one.
        """
        return {edge["target"] for edge in self.supersession_edges()
                if edge["honored"]}


def avatars(repo_root) -> list:
    """Every avatar with a chronicle, by directory."""
    root = Path(repo_root) / CHRONICLE_DIR
    if not root.is_dir():
        return []
    return sorted(child.name for child in root.iterdir()
                  if (child / EVENTS_NAME).is_file())
