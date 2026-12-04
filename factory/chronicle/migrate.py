"""Move the parity ledger into the Chronicle without losing a row.

WHAT IS BEING MOVED AND WHY. `builds/_avatar/<id>/parity-ledger.json` is
the only genuinely enforced append-only record this factory has: 33 rows
saying which generation was opened, which platform was built and
uploaded, what the server confirmed, what a person was asked to wear and
what they answered. It is also **gitignored**, which means it is
invisible to git history and to every worker, and it is **absent from
the 506 MB backup**, which means it is a single copy on one disk. The
one record that can answer "which build was Gary wearing when the floor
was wrong?" was the least durable artefact in the repository.

THE MIGRATION IS A CHANGE OF CONTAINER, NOT OF MEANING. Every one of the
ten `af-parity-ledger/1` event names is carried into the Chronicle
verbatim -- a test asserts `set(ledger.EVENTS) <= set(EVENT_TYPES)` --
so no historical row is reinterpreted on the way across. The row's own
fields travel verbatim too, in `ledger_fields`, so the original row can
be reconstructed exactly.

LOSSLESSNESS IS PROVEN, NOT ASSERTED. `migrate()` does not simply claim
the move worked. For every row it round-trips: row -> event -> row, and
compares the canonical JSON of the reconstruction with the canonical
JSON of the original. A single mismatched byte anywhere and the
migration REFUSES and writes no chronicle events. The receipt records
the source file's sha256 before the move and the chronicle's after, so a
reader can check the claim rather than believe it.

WHY THE ROWS BECOME `REPORTED` AND NOT `VERIFIED`. `VERIFIED` in this
system means someone re-derived the subject's sha256 from bytes on disk
and it matched. These rows reference builds, uploads and packages from
weeks of history, many of whose artefacts are gone or were never local
(a server package has no local bytes at all). Marking them `VERIFIED`
would be asserting a check nobody performed -- the precise habit the
Chronicle exists to break. They are `REPORTED`: the factory's own
contemporaneous record, faithfully carried, honestly labelled. What IS
verified is the migration itself, and that is what the receipt covers.

WHAT IS NOT DELETED. Nothing. The old file stays exactly where it is and
becomes read-compatibility only. Deleting it is a separate, later,
explicitly-authorized step that happens after certification -- and only
once the compatibility view has been proven to render the same bytes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.avatar import ledger as ledger_mod
from factory.chronicle.event import ChronicleError, build, canonical

MIGRATION_SCHEMA = "af-chronicle-migration/1"
RECEIPT_NAME = "migration-receipt.json"

#: Fields the Chronicle owns, so they must not be copied into
#: `ledger_fields` or the round-trip would duplicate them.
_ROW_STRUCTURAL = ("sequence", "event", "utc")

#: Marks every migrated event, so "which of these did we import and
#: which were written natively?" is answerable with a filter rather than
#: with archaeology.
MIGRATION_SOURCE = "af-parity-ledger/1"


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_to_event(row: dict, *, avatar_id: str, source_path: str,
                 source_sha256: str) -> dict:
    """One ledger row -> one chronicle event, reversibly.

    `logical_key` is the row's own sequence number. That makes the
    derived `event_id` unique per row -- two `platform_built` rows for
    the same generation are genuinely two events -- while keeping the
    whole thing idempotent: re-running the migration derives the same
    ids and appends nothing.
    """
    sequence = row.get("sequence")
    event_name = row.get("event")
    if not isinstance(sequence, int):
        raise ChronicleError(
            f"ledger row has no integer sequence: {row!r}")
    if event_name not in ledger_mod.EVENTS:
        raise ChronicleError(
            f"{event_name!r} is not an `af-parity-ledger/1` event; the "
            f"migration refuses to invent a meaning for it")

    carried = {key: value for key, value in row.items()
               if key not in _ROW_STRUCTURAL}

    return build(
        avatar_id=avatar_id,
        event_type=event_name,
        actor_type="lead",
        status="REPORTED",
        timestamp_utc=row.get("utc"),
        logical_key=f"{MIGRATION_SOURCE}#{sequence}",
        ledger_sequence=sequence,
        ledger_fields=carried,
        migrated_from={
            "schema": MIGRATION_SOURCE,
            "path": source_path,
            "sha256": source_sha256,
            "why_reported": (
                "carried verbatim from the factory's own append-only "
                "ledger. VERIFIED would mean someone re-derived this "
                "row's artefact hash from bytes on disk; for uploads, "
                "server confirmations and superseded builds those bytes "
                "are gone or were never local, so asserting VERIFIED "
                "would be claiming a check nobody ran."),
        },
    )


def event_to_row(event: dict) -> dict:
    """The inverse. This is what makes losslessness checkable."""
    row = {
        "sequence": event["ledger_sequence"],
        "event": event["event_type"],
        "utc": event["timestamp_utc"],
    }
    row.update(event.get("ledger_fields") or {})
    return row


def check_roundtrip(rows) -> list:
    """Prove row -> event -> row is the identity, before writing anything.

    Returns the mismatches. An empty list is the only acceptable result;
    the caller refuses on anything else. Compared by CANONICAL json so
    key order and whitespace cannot make a real difference look like a
    formatting one, or hide one.
    """
    mismatches = []
    for row in rows:
        event = row_to_event(row, avatar_id="placeholder",
                             source_path="", source_sha256="")
        back = event_to_row(event)
        if canonical(back) != canonical(row):
            mismatches.append({
                "sequence": row.get("sequence"),
                "original": canonical(row),
                "reconstructed": canonical(back),
            })
    return mismatches


def migrate(chronicle, repo_root, *, admitted_by="lead",
            receipt_dir=None) -> dict:
    """Carry one avatar's ledger into its chronicle. Returns a receipt.

    Refuses -- writing nothing -- if the round-trip is not exact. A
    partial migration of an append-only history is worse than none: it
    would leave two incomplete records and no way to tell which was
    authoritative.
    """
    avatar_id = chronicle.avatar_id
    source = ledger_mod.ledger_path(repo_root, avatar_id)

    if not source.is_file():
        return {
            "schema": MIGRATION_SCHEMA,
            "avatar_id": avatar_id,
            "outcome": "NOTHING_TO_MIGRATE",
            "source": str(source),
            "why": "no parity ledger exists for this avatar",
        }

    source_sha = _sha256_file(source)
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("schema") != ledger_mod.SCHEMA:
        raise ChronicleError(
            f"{source} declares schema {data.get('schema')!r}, not "
            f"{ledger_mod.SCHEMA!r}")
    rows = data.get("rows") or []

    # The ledger's own guarantee, re-checked before we depend on it.
    ledger_mod.Ledger._check_append_only(rows, source)

    mismatches = check_roundtrip(rows)
    if mismatches:
        return {
            "schema": MIGRATION_SCHEMA,
            "avatar_id": avatar_id,
            "outcome": "REFUSED_NOT_LOSSLESS",
            "source": str(source),
            "source_sha256": source_sha,
            "rows_in": len(rows),
            "events_written": 0,
            "mismatches": mismatches,
            "why": ("row -> event -> row was not the identity for at "
                    "least one row. Nothing was written. A partial "
                    "migration of an append-only history leaves two "
                    "incomplete records and no way to tell which is "
                    "authoritative."),
        }

    written, already = [], []
    for row in rows:
        event = row_to_event(row, avatar_id=avatar_id,
                             source_path=str(source),
                             source_sha256=source_sha)
        stored, created = chronicle.append_event(
            event, admitted_by=admitted_by)
        (written if created else already).append(stored["event_id"])

    verify = chronicle.verify()
    receipt = {
        "schema": MIGRATION_SCHEMA,
        "avatar_id": avatar_id,
        "outcome": "MIGRATED" if verify["ok"] else "REFUSED_VERIFY_FAILED",
        "source": str(source),
        "source_sha256": source_sha,
        "source_rows": len(rows),
        "events_written": len(written),
        "already_present": len(already),
        "chronicle": str(chronicle.path),
        "chronicle_sha256": (_sha256_file(chronicle.path)
                             if chronicle.path.is_file() else None),
        "chronicle_events": verify["events"],
        "roundtrip_lossless": True,
        "verify": verify,
        "source_preserved": True,
        "what_this_proves": (
            "every row round-tripped byte-for-byte through the event "
            "form before anything was written, the source file's "
            "sha256 is recorded so the input can be re-checked, and "
            "the source was not modified or deleted. It does NOT "
            "prove the historical rows were true -- they are carried "
            "as REPORTED, which is what they were."),
        "old_path_status": (
            "READ-COMPATIBILITY ONLY. It is still on disk and still "
            "readable; it is no longer the source of truth and must "
            "not be appended to. Deleting it is a separate step that "
            "happens after certification."),
    }

    target = Path(receipt_dir) if receipt_dir else chronicle.dir
    target.mkdir(parents=True, exist_ok=True)
    (target / RECEIPT_NAME).write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return receipt


def ledger_rows_from_chronicle(chronicle) -> list:
    """Render the chronicle back into `af-parity-ledger/1` rows.

    This is the compatibility view. `Ledger` reads it so that the seven
    modules already calling `Ledger.load(...)` -- certify, cli, depgraph,
    humantest, parity, release, gc -- keep working unchanged while the
    bytes underneath them move.
    """
    rows = []
    for event in chronicle.read():
        if "ledger_sequence" in event:
            rows.append(event_to_row(event))
            continue
        # Natively-written chronicle events that correspond to a ledger
        # event type still belong in the view, or a caller reading the
        # view would miss history written after the cutover.
        if event.get("event_type") in ledger_mod.EVENTS:
            row = {"sequence": event["seq"],
                   "event": event["event_type"],
                   "utc": event["timestamp_utc"]}
            row.update(event.get("ledger_fields") or {})
            rows.append(row)
    rows.sort(key=lambda row: row["sequence"])
    return rows
