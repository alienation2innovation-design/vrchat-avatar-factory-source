"""How a worker records a fact without touching canonical history.

THE PROBLEM THIS SOLVES. Every lane runs in its own
`worktrees/<task-id>` checkout. Forty-one lanes have already run in this
campaign. If each of them appended to `chronicle/<avatar>/events.jsonl`
the file would diverge in forty-one directions and every integration
would be a JSONL merge conflict -- which would rebuild, inside a tidier
directory, exactly the fragmentation the Chronicle exists to end.

There is a second and worse problem. A worker appending directly would
put its own unverified claim into the record AS HISTORY. This repo has
measured what that costs: `af-lane-result/1` exists because 41 lanes
spelled pass/fail three incompatible ways, 55 of 158 results were
invalid against their own schema, and `result.json` turned out not even
to be the completion signal -- the commit was. Worker prose is REPORTED
until something checks it.

SO THE FLOW IS ONE-DIRECTIONAL:

    worker  ->  proposed-events.jsonl  (its own output namespace)
            ->  af-lane-result/1 names the file
            ->  Lead/Supervisor VERIFIES the evidence
            ->  admit() -> the one canonical writer
            ->  chronicle/<avatar>/events.jsonl

A proposal is an ordinary event object, so nothing is translated on
admission and the worker's own digest travels with it. What admission
adds is the part a worker cannot honestly supply: a judgement that the
evidence holds.

ADMISSION MAY DOWNGRADE, NEVER UPGRADE. A worker may propose `REPORTED`
and the Lead may admit it as `REPORTED` or, having checked the hash,
as `VERIFIED`. A worker may NOT propose `VERIFIED` and have it pass
through unexamined -- `admit()` re-derives the subject hash from the
bytes on disk and refuses if it does not match. That is the whole
difference between a record and a rumour.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.chronicle.event import (SCHEMA, ChronicleError, build,
                                     canonical, provenance_digest,
                                     verify_digest)

PROPOSAL_SCHEMA = "af-chronicle-proposal/1"
PROPOSALS_NAME = "proposed-events.jsonl"

#: 4 MiB, matching `factory/avatar/gc.py` and `localtest.py`. Their two
#: implementations of this loop are byte-identical to each other, which
#: is why consolidating the ~130 digest helpers in this repo onto one
#: implementation is on the plan.
_CHUNK = 4 * 1024 * 1024


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def propose(out_dir, *, avatar_id, event_type, actor_type, status,
            subject=None, logical_key=None, **payload) -> dict:
    """Write one proposed event into the lane's OWN namespace.

    `out_dir` is the worker's assigned output namespace -- the one path
    set it owns and nobody else writes to. Two lanes proposing at the
    same moment touch two different files, so there is no lock here and
    no contention to have one about.
    """
    if status == "VERIFIED":
        raise ChronicleError(
            "a worker may not propose an event as VERIFIED. VERIFIED "
            "means the Lead re-derived the subject hash from the bytes "
            "and it matched; a lane asserting it about its own output "
            "is the worker vouching for itself. Propose REPORTED and "
            "name the evidence.")
    event = build(avatar_id=avatar_id, event_type=event_type,
                  actor_type=actor_type, status=status, subject=subject,
                  logical_key=logical_key, **payload)
    path = Path(out_dir) / PROPOSALS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(event) + "\n")
    _queue_for_lead(path.parent, avatar_id, event)
    return event


def _queue_for_lead(out_dir, avatar_id, event) -> None:
    """A proposal is untrusted evidence: put it in the Lead review queue automatically, so it cannot
    vanish into an agent report. Best effort outside a git checkout (tests, scratch dirs)."""
    try:
        from factory.chronicle import lessons as L
        from factory.chronicle import review_queue as Q
        repo = Q.main_repo(out_dir)
        if repo is None:
            return
        try:
            product = L.product_scope(repo, avatar_id)["product"]
        except Exception:
            product = avatar_id
        Q.enqueue(repo, product, event, source_dir=out_dir)
    except Exception:
        pass


def read_proposals(out_dir) -> list:
    path = Path(out_dir) / PROPOSALS_NAME
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except ValueError as exc:
                raise ChronicleError(
                    f"{path}:{number} is not valid JSON ({exc})"
                ) from exc
    return rows


def admit(chronicle, proposals, *, repo_root, admitted_by="lead",
          verify_subject=True) -> dict:
    """Verify proposed events and append the ones that earn it.

    Returns a report rather than raising on the first bad row, because
    a lane that got one event wrong should not cost the other nine --
    and because the Lead needs to see the whole picture to decide
    whether the lane is PARTIAL or REFUSED.

    `verify_subject` re-reads the bytes each event claims to be about
    and re-derives their sha256. An event whose subject file is missing
    or has changed underneath it is REFUSED, not quietly downgraded:
    this is the check that would have caught a stale artefact
    satisfying a newer generation, which is a documented failure class
    here.
    """
    admitted, refused, already = [], [], []
    for event in proposals:
        problem = _problem_with(event, repo_root, verify_subject)
        if problem:
            refused.append({"event_id": event.get("event_id"),
                            "event_type": event.get("event_type"),
                            "why": problem})
            continue
        row, created = chronicle.append_event(event,
                                              admitted_by=admitted_by)
        (admitted if created else already).append(row["event_id"])
    return {
        "schema": "af-chronicle-admission/1",
        "avatar_id": chronicle.avatar_id,
        "admitted_by": admitted_by,
        "proposed": len(proposals),
        "admitted": admitted,
        "already_present": already,
        "refused": refused,
        "what_admission_means": (
            "the Lead re-read each event's subject bytes and confirmed "
            "the recorded sha256. It does NOT mean the measurement is "
            "correct -- only that the event is about the artefact it "
            "says it is about."),
    }


def _problem_with(event, repo_root, verify_subject):
    if event.get("schema_version") != SCHEMA:
        return (f"declares schema {event.get('schema_version')!r}, not "
                f"{SCHEMA!r}")
    if not verify_digest(event):
        return ("provenance_digest does not match the event body; it "
                "was edited after it was proposed")
    subject = event.get("subject") or {}
    recorded = subject.get("sha256")
    if not verify_subject or not recorded:
        return None
    raw = subject.get("path")
    if not raw:
        return "carries a subject sha256 with no path to check it against"
    path = Path(raw)
    if not path.is_absolute():
        path = Path(repo_root) / path
    if not path.is_file():
        return (f"subject {raw} does not exist, so its sha256 "
                f"{recorded[:12]} cannot be confirmed")
    actual = sha256_file(path)
    if actual != recorded:
        return (f"subject {raw} hashes to {actual[:12]} but the event "
                f"claims {recorded[:12]} -- the artefact changed, or "
                f"the event is about a different file with the same "
                f"name")
    return None


def upgrade_to_verified(event: dict) -> dict:
    """Re-stamp a REPORTED event as VERIFIED after admission checked it.

    Returns a NEW dict; the digest is recomputed because the status is
    part of the event body. The `event_id` is unchanged -- status is not
    an identity field, so upgrading does not create a second event.
    """
    if event.get("status") == "VERIFIED":
        return event
    upgraded = {key: value for key, value in event.items()
                if key not in ("provenance_digest", "seq", "admitted_by")}
    upgraded["status"] = "VERIFIED"
    upgraded["provenance_digest"] = provenance_digest(upgraded)
    return upgraded
