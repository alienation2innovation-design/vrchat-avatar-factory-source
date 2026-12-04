"""One canonical digest, so two modules cannot disagree about a number.

WHY THIS IS ITS OWN MODULE. `factory/fidelity/context.py` needed to seal
records; `factory/fidelity/dagprojection.py` needed to VERIFY sealed
records handed to it as frontier authority. Importing context from
dagprojection would close an import cycle, and the obvious workaround --
each module keeping its own copy of "canonical JSON, then sha256" -- is
how two implementations of one number drift apart and start disagreeing
about whether a record was edited.

WHAT SEALING IS AND IS NOT. It answers "was this record edited after it
was written?" and NOTHING ELSE. It says nothing about whether the record
says anything true, or useful, or authorised. Those are separate
questions with separate validators, and conflating them is exactly how
an `UNMEASURED` verdict once passed a check named "certificate
verified": the hash was correct, so the object looked verified, and
nobody had asked what it said.

A MISSING DIGEST IS NEVER COMPUTED AT READ TIME. Minting one now would
give a record that never had authority the appearance of having had it
all along, which is the same move as writing a receipt for a run nobody
witnessed.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

import hashlib
import json

from factory.fidelity.identity import FidelityRefused

DIGEST_FIELD = "digest"


def canonical(payload) -> str:
    """Sorted keys, no whitespace, unicode kept. One serialisation."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def sealed_body(record) -> dict:
    """The record as it is digested: everything except the digest."""
    return {key: value for key, value in record.items()
            if key != DIGEST_FIELD}


def digest_of(record) -> str:
    """The digest a record's content implies, digest field excluded."""
    if not isinstance(record, dict):
        raise FidelityRefused("cannot digest %r; a sealed record is an object"
                              % type(record).__name__)
    return hashlib.sha256(
        canonical(sealed_body(record)).encode("utf-8")).hexdigest()


def seal(record) -> dict:
    """Stamp a record with its own digest, in place, and return it."""
    record[DIGEST_FIELD] = digest_of(record)
    return record


def verify_digest(record) -> str:
    """Recompute and compare. INTEGRITY ONLY -- never merit.

    Passing this proves the bytes have not moved since somebody sealed
    them. It proves nothing whatever about what they say.
    """
    if not isinstance(record, dict):
        raise FidelityRefused("not a sealed record: %r" % (record,))
    claimed = record.get(DIGEST_FIELD)
    if not claimed:
        raise FidelityRefused(
            "this record carries no digest, and one may not be computed for "
            "it now. Minting a digest at read time would give a record that "
            "never had authority the appearance of having had it all along.")
    actual = digest_of(record)
    if actual != claimed:
        raise FidelityRefused(
            "the record's digest %s does not match its content, which "
            "digests to %s. Something was edited after it was sealed."
            % (claimed, actual))
    return actual
