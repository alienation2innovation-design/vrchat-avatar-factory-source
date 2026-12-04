"""Admit extracted memory claims -- as the Lead, after checking them.

THE DOGFOOD. Step 4 is the first end-to-end run of the flow the whole
Chronicle exists to enforce:

    worker  -> extracts claims, attaches provenance, PROPOSES
    Lead    -> re-derives hashes, classifies, ADMITS
    writer  -> one canonical append-only log

The worker that produced the extraction could not mark anything
`VERIFIED`; its strongest verdict is `VERIFIED_CANDIDATE`, which means
"this names an artefact and a full digest, so a Lead COULD check it."
Whether it actually checks out is decided here, by reading bytes.

THE 168 FILES ARE SOURCES, NOT RECORDS. Nothing is bulk-copied. Each
event carries the one-sentence CLAIM plus a pointer back to the memory
file it came from; the prose stays where it is. Copying 940 KB into a
tidier directory would rebuild the present problem with a better path.

STATUS IS EARNED, AND MAY GO DOWN:

    VERIFIED_CANDIDATE + digest re-derives          -> VERIFIED
    VERIFIED_CANDIDATE + artefact gone or mismatched -> REPORTED
    REPORTED                                         -> REPORTED
    UNKNOWN                                          -> UNKNOWN
    SUPERSEDED                                       -> SUPERSEDED

It never goes up. A claim cannot become VERIFIED because it is
important, or old, or because the worker was confident.

WHY UNKNOWN CLAIMS ARE ADMITTED AT ALL. Ninety-three of these name no
artefact. They are still worth keeping -- "the Blender palm frame is
left-handed on the right hand" cost a 137.6 mm error to learn and cites
no file -- but they are admitted at the status their evidence supports
and a retrieval query ranks them last. An unsupported claim in the
record labelled UNKNOWN is useful. The same claim labelled VERIFIED is
a landmine.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from factory.chronicle.event import build
from factory.chronicle.proposal import sha256_file

ADMISSION_SCHEMA = "af-memory-admission/1"

#: What the worker may propose, and what each maps to before checking.
#: `VERIFIED_CANDIDATE` is deliberately not a Chronicle status: it is a
#: REQUEST for verification, and requests are not records.
_PROPOSED = {
    "VERIFIED_CANDIDATE": "REPORTED",   # until a hash re-derives
    "REPORTED": "REPORTED",
    "UNKNOWN": "UNKNOWN",
    "SUPERSEDED": "SUPERSEDED",
}

_FULL_SHA = re.compile(r"^[0-9a-f]{64}$")


def _verify_claim(repo_root, record):
    """Can this claim's own evidence be re-derived right now?

    Returns (status, subject, why). A claim is VERIFIED only when some
    artefact it names is on disk AND hashes to a full digest it quotes.
    Everything else is REPORTED with the reason recorded.
    """
    digests = [d for d in record.get("digests") or [] if _FULL_SHA.match(d)]
    artifacts = record.get("artifacts") or []
    if not digests:
        return (None, None,
                "quotes no full-length digest, so there is nothing to "
                "re-derive")
    if not artifacts:
        return (None, None,
                "quotes a digest but names no artefact to hash")

    tried = []
    for rel in artifacts:
        path = Path(repo_root) / rel
        if not path.is_file():
            tried.append(f"{rel} (absent)")
            continue
        actual = sha256_file(path)
        if actual in digests:
            return ("VERIFIED",
                    {"path": rel, "sha256": actual},
                    f"{rel} re-hashed and matched a digest the memory "
                    f"file quotes")
        tried.append(f"{rel} (hashes to {actual[:12]})")
    return (None, None,
            "named artefacts did not reproduce any quoted digest: "
            + "; ".join(tried[:3]))


def admit_extraction(chronicle, repo_root, extraction_path, *,
                     admitted_by="lead", source_dir=None) -> dict:
    """Verify then admit every extracted claim. Returns a receipt."""
    payload = json.loads(
        Path(extraction_path).read_text(encoding="utf-8"))
    records = payload.get("records") or []

    counts = {"VERIFIED": 0, "REPORTED": 0, "UNKNOWN": 0,
              "SUPERSEDED": 0}
    written, already, skipped, upgrades, refused_upgrades = 0, 0, [], [], []

    for record in records:
        claim = (record.get("claim") or "").strip()
        if not claim:
            skipped.append(record.get("source_file"))
            continue

        proposed = record.get("proposed_status")
        if proposed not in _PROPOSED:
            skipped.append(record.get("source_file"))
            continue
        status = _PROPOSED[proposed]

        subject, why = None, None
        if proposed == "VERIFIED_CANDIDATE":
            verified, subject, why = _verify_claim(repo_root, record)
            if verified:
                status = "VERIFIED"
                upgrades.append(record["source_file"])
            else:
                refused_upgrades.append(
                    {"source_file": record["source_file"], "why": why})

        counts[status] += 1
        event = build(
            avatar_id=chronicle.avatar_id,
            event_type="note",
            actor_type="lead",
            status=status,
            logical_key=f"memory:{record.get('name') or record['source_file']}",
            subject=subject,
            claim=claim,
            memory_type=record.get("type"),
            cited_artifacts=record.get("artifacts") or None,
            cited_digests=record.get("digests") or None,
            measurements=record.get("measurements") or None,
            supersedes_hint=record.get("supersedes_hint"),
            verification_why=why,
            why=("extracted from a memory file that lived OUTSIDE the "
                 "repository, where no worker could read it. The prose "
                 "stays where it is; this is the claim plus a pointer."),
            migrated_from={
                "schema": payload.get("schema"),
                "source_dir": source_dir or payload.get("source_dir"),
                "source_file": record.get("source_file"),
                "proposed_by": "worker",
                "proposed_status": proposed,
            })
        _, created = chronicle.append_event(event,
                                            admitted_by=admitted_by)
        if created:
            written += 1
        else:
            already += 1

    verify = chronicle.verify()
    return {
        "schema": ADMISSION_SCHEMA,
        "avatar_id": chronicle.avatar_id,
        "outcome": "ADMITTED" if verify["ok"] else "REFUSED_VERIFY_FAILED",
        "records_in": len(records),
        "events_written": written,
        "already_present": already,
        "skipped_no_claim": skipped,
        "status_counts": counts,
        "upgraded_to_verified": upgrades,
        "refused_upgrade": refused_upgrades,
        "chronicle_events": verify["events"],
        "verify_ok": verify["ok"],
        "what_admission_did": (
            "re-derived every digest a worker proposed as verifiable. "
            "A claim became VERIFIED only where an artefact it names is "
            "on disk and hashes to a digest it quotes. No status was "
            "raised for any other reason, and the worker could not "
            "propose VERIFIED in the first place."),
        "what_was_not_done": (
            "no memory file was copied into the repository. The 168 "
            "files remain migration SOURCES; each event carries one "
            "claim and a pointer back to its source."),
    }
