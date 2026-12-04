"""The append-only release / parity ledger.

WHY A LEDGER AT ALL, when VRChat already knows what it holds.

Because VRChat does not tell us enough. `VRCUnityPackage` exposes `ID`,
`AssetVersion`, `CreatedAt`, `UnitySortNumber`, `Variant`,
`UnityVersion` and an asset URL -- and no content hash of the bundle.
So there is no way to ask the server "is the Windows package built
from master b8f1ac69?" and get an answer. The strongest binding
available is the one this file provides: the factory writes down what
it transmitted and when, VRChat reports when it received something,
and the two are correlated by time.

That is weaker than a hash and it is named accordingly. Every row and
every provenance link that depends on it carries
`server_binding: "timestamp_correlation"`, in those words, so no
reader ever mistakes a timestamp for a content hash. Inventing a
`bundle_sha256` VRChat never gave us would be worse than admitting the
limit.

APPEND-ONLY, AND WHY THAT IS NOT PEDANTRY. The question this whole
wave exists to answer -- "which build was Gary wearing when the floor
was wrong?" -- is only answerable if nothing was ever overwritten. A
rollback is therefore a new `rollback_to` row rather than a deletion,
which is the same discipline `CURRENT-PC-MASTER.json` already uses for
masters and for the same reason.

GENERATIONS. Promoting a master OPENS one. A generation is identified
by the master's own sha256 -- there is nothing else that is both
stable and honest -- and the ledger's `generation_opened` rows are the
authority on their ORDER, because "Windows is at N-1" is a statement
about order and a hash has none.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "af-parity-ledger/1"
SCHEMA_FILE = "af-parity-ledger-1.schema.json"

#: One ledger per avatar, beside the rest of its evidence.
LEDGER_DIR = Path("builds") / "_avatar"
LEDGER_NAME = "parity-ledger.json"

#: The events a row may carry. Kept here as well as in the schema so a
#: caller gets a Python-level refusal without a JSON round trip.
EVENTS = (
    "generation_opened",
    "platform_built",
    "platform_uploaded",
    "platform_server_confirmed",
    "platform_attested",
    "attestation_invalidated",
    "rollback_to",
    "note",
    # THE PRE-HUMAN-TEST GATE. `human_test_requested` is the factory
    # deciding a candidate is machine-ready; `human_test_result` is a
    # PERSON'S answer bound to that exact candidate by its receipt
    # hash. Neither is `platform_attested`: an attestation is about
    # the LIVE package, and a local Build & Test bundle has never been
    # near a server.
    "human_test_requested",
    "human_test_result",
)

#: Which avatar a person actually wore. Rows written before this
#: existed are server rows by construction -- `attest` has always
#: required link 5 to be current -- so `None` reads as LIVE_SERVER.
ENVIRONMENTS = ("LOCAL_BUILD_TEST", "LIVE_SERVER")

#: How link 5 is bound. Named, not implied.
TIMESTAMP_CORRELATION = "timestamp_correlation"


class LedgerError(Exception):
    """A ledger that cannot be trusted, or a write that would break the
    append-only rule."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ledger_path(repo_root, avatar_id: str) -> Path:
    return Path(repo_root) / LEDGER_DIR / avatar_id / LEDGER_NAME


def generation_id(source_sha256: str) -> str:
    """A generation IS its master. Short form for reading, and the full
    sha is carried beside it in every row that names one."""
    if not source_sha256 or len(source_sha256) < 12:
        raise LedgerError(
            f"a generation is identified by its master's sha256; "
            f"{source_sha256!r} is not one")
    return source_sha256[:12]


class Ledger:
    """The rows, and the questions they can answer."""

    def __init__(self, avatar_id: str, rows=None, path=None,
                 note=None):
        self.avatar_id = avatar_id
        self.rows = list(rows or [])
        self.path = Path(path) if path else None
        #: True once the Chronicle is the source of truth. Set by
        #: `load`; consulted by `write` so a caller cannot accidentally
        #: append to the retired file.
        self.backed_by_chronicle = False
        self.repo_root = None
        self.note = note or (
            "Append-only. A rollback is a `rollback_to` row, never a "
            "deletion. `server_binding: timestamp_correlation` means "
            "exactly that: VRChat exposes no bundle hash, so a server "
            "package is bound to the row written when it was "
            "transmitted, by time. It is not a content hash and must "
            "never be read as one.")

    # -- io -----------------------------------------------------------
    @classmethod
    def load(cls, repo_root, avatar_id: str) -> "Ledger":
        """Read the rows -- from the Chronicle once one exists.

        THE STORAGE MOVED; THIS API DID NOT. Seven modules call
        `Ledger.load` (certify, cli, depgraph, gc, humantest, parity,
        release) and three of them append. Rewriting all seven to speak
        Chronicle in one step would put the release path at risk to buy
        nothing, so instead this class became a VIEW over the Chronicle
        and its callers did not change at all.

        When `chronicle/<avatar>/events.jsonl` exists it is the source
        of truth and the old `builds/_avatar/.../parity-ledger.json` is
        read-compatibility only. The old file is never appended to
        again -- there is exactly one writer, and it is the Chronicle's.
        """
        chronicle_rows = cls._chronicle_rows(repo_root, avatar_id)
        path = ledger_path(repo_root, avatar_id)
        if chronicle_rows is not None:
            cls._check_append_only(chronicle_rows, path)
            led = cls(avatar_id, rows=chronicle_rows, path=path)
            led.backed_by_chronicle = True
            led.repo_root = repo_root
            return led
        if not path.is_file():
            return cls(avatar_id, path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LedgerError(f"{path} is unreadable: {exc}") from exc
        if data.get("schema") != SCHEMA:
            raise LedgerError(
                f"{path} declares schema {data.get('schema')!r}, not "
                f"{SCHEMA!r}")
        if data.get("avatar_id") != avatar_id:
            raise LedgerError(
                f"{path} belongs to {data.get('avatar_id')!r}, not "
                f"{avatar_id!r}")
        rows = data.get("rows") or []
        cls._check_append_only(rows, path)
        return cls(avatar_id, rows=rows, path=path,
                   note=data.get("note"))

    @staticmethod
    def _chronicle_rows(repo_root, avatar_id):
        """The Chronicle's rows in ledger shape, or None if it has none.

        Imported lazily. `factory.chronicle.migrate` imports this
        module for `EVENTS` and `ledger_path`, so importing it at module
        scope here would be a cycle.
        """
        if repo_root is None:
            return None
        try:
            from factory.chronicle.migrate import ledger_rows_from_chronicle
            from factory.chronicle.writer import Chronicle
        except ImportError:                        # pragma: no cover
            return None
        chronicle = Chronicle(repo_root, avatar_id)
        if not chronicle.path.is_file():
            return None
        return ledger_rows_from_chronicle(chronicle)

    @staticmethod
    def _check_append_only(rows, path):
        """A sequence that repeats or goes backwards is a ledger that
        was edited, and an edited append-only ledger answers nothing."""
        last = -1
        for index, row in enumerate(rows):
            sequence = row.get("sequence")
            if not isinstance(sequence, int):
                raise LedgerError(
                    f"{path}: row {index} has no integer sequence")
            if sequence <= last:
                raise LedgerError(
                    f"{path}: sequence went from {last} to {sequence} "
                    f"at row {index}. This ledger is append-only; a "
                    f"repeated or decreasing sequence means it was "
                    f"rewritten, and a rewritten ledger cannot answer "
                    f"the question it exists for.")
            last = sequence

    def as_dict(self) -> dict:
        return {"schema": SCHEMA, "avatar_id": self.avatar_id,
                "note": self.note, "rows": self.rows}

    def write(self, repo_root=None):
        """Atomic, and it re-reads first.

        Two processes appending to one ledger is not hypothetical --
        an Android publish and a Windows publish are two runs of the
        same command. Reading immediately before writing means the
        loser of a race appends rather than clobbers.
        """
        root = repo_root if repo_root is not None else self.repo_root
        if self.backed_by_chronicle or (
                root is not None
                and self._chronicle_rows(root, self.avatar_id) is not None):
            return self._write_through_chronicle(root)

        path = self.path or ledger_path(repo_root, self.avatar_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.as_dict(), indent=2,
                             sort_keys=True) + "\n"
        handle, temporary = tempfile.mkstemp(
            dir=str(path.parent), prefix=".ledger-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8",
                           newline="\n") as out:
                out.write(payload)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.path = path
        return path

    def _write_through_chronicle(self, repo_root):
        """Send new rows to the ONE canonical writer, then re-render the
        compatibility view.

        The old file is REGENERATED from the Chronicle, never appended
        to. That distinction is the whole point: a derived view that is
        rewritten wholesale cannot drift from its source, whereas a
        second file that is appended to is a second ledger and this
        factory has already paid for having two of anything.

        Regenerating it rather than freezing it is deliberate too. A
        frozen copy would go stale the moment a new row landed, and
        "stale artefact read as current" is a documented failure class
        here -- it is how a seven-hour-old package was worn while every
        local report was green.
        """
        from factory.chronicle.event import build as build_event
        from factory.chronicle.writer import Chronicle

        chronicle = Chronicle(repo_root, self.avatar_id)
        known = {row.get("sequence") for row in
                 (self._chronicle_rows(repo_root, self.avatar_id) or [])}

        for row in self.rows:
            if row.get("sequence") in known:
                continue
            carried = {key: value for key, value in row.items()
                       if key not in ("sequence", "event", "utc")}
            event = build_event(
                avatar_id=self.avatar_id,
                event_type=row["event"],
                actor_type="lead",
                status="REPORTED",
                timestamp_utc=row.get("utc"),
                logical_key=f"af-parity-ledger/1#{row['sequence']}",
                ledger_sequence=row["sequence"],
                ledger_fields=carried,
            )
            chronicle.append_event(event, admitted_by="lead")

        path = self.path or ledger_path(repo_root, self.avatar_id)
        self._render_compat_view(chronicle, path)
        self.path = path
        self.backed_by_chronicle = True
        return path

    @staticmethod
    def _render_compat_view(chronicle, path):
        """Write the retired file as a DERIVED, read-only rendering."""
        from factory.chronicle.migrate import ledger_rows_from_chronicle

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({
            "schema": SCHEMA,
            "avatar_id": chronicle.avatar_id,
            "derived": True,
            "derived_from": str(chronicle.path),
            "read_only": True,
            "note": ("COMPATIBILITY VIEW -- do not append to this file. "
                     "The source of truth is the Chronicle named in "
                     "`derived_from`; this rendering exists so readers "
                     "that still open the old path keep working, and it "
                     "is regenerated wholesale rather than appended to "
                     "so it cannot drift from its source."),
            "rows": ledger_rows_from_chronicle(chronicle),
        }, indent=2, sort_keys=True) + "\n"
        handle, temporary = tempfile.mkstemp(
            dir=str(path.parent), prefix=".ledger-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8",
                           newline="\n") as out:
                out.write(payload)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    # -- appending ----------------------------------------------------
    def append(self, event: str, repo_root=None, **fields) -> dict:
        """One new row. Nothing existing is ever touched."""
        if event not in EVENTS:
            raise LedgerError(
                f"{event!r} is not a ledger event; the events are "
                f"{list(EVENTS)}")
        # Re-read so a concurrent writer's rows are not lost. The
        # ledger is small and this is the cheap half of correctness.
        root = repo_root or self.repo_root
        if root is None and self.path is not None:
            # `<repo>/builds/_avatar/<id>/parity-ledger.json` -- four
            # levels up is the repo root, not three. The old arithmetic
            # landed on `builds/`, which is why this only ever worked
            # when the caller passed `repo_root` explicitly.
            root = self.path.parent.parent.parent.parent
        if root is not None:
            try:
                fresh = Ledger.load(root, self.avatar_id)
                if len(fresh.rows) > len(self.rows):
                    self.rows = fresh.rows
            except LedgerError:
                pass
        row = {"sequence": self._next_sequence(),
               "event": event,
               "utc": fields.pop("utc", None) or utc_now()}
        row.update({key: value for key, value in fields.items()
                    if value is not None})
        self.rows.append(row)
        return row

    def _next_sequence(self) -> int:
        return (max((row.get("sequence", -1) for row in self.rows),
                    default=-1) + 1)

    # -- questions ----------------------------------------------------
    def generations(self) -> list:
        """Every generation ever opened, IN ORDER.

        The order is the ledger's, not a hash's. "Windows is at N-1"
        is a statement about order, and a sha256 does not have one.
        """
        out = []
        for row in self.rows:
            if row["event"] != "generation_opened":
                continue
            gen = row.get("generation")
            if gen and gen not in out:
                out.append(gen)
        return out

    def generation_index(self, generation) -> int | None:
        order = self.generations()
        return order.index(generation) if generation in order else None

    def intended_generation(self):
        """The most recently opened generation, honouring rollbacks."""
        current = None
        for row in self.rows:
            if row["event"] == "generation_opened":
                current = row.get("generation")
            elif row["event"] == "rollback_to":
                current = row.get("generation", current)
        return current

    def platform_rows(self, platform: str) -> list:
        return [row for row in self.rows
                if row.get("platform") == platform]

    def last(self, event: str, platform=None):
        """The most recent row of one kind, or None."""
        for row in reversed(self.rows):
            if row["event"] != event:
                continue
            if platform is not None and row.get("platform") != platform:
                continue
            return row
        return None

    def platforms(self) -> list:
        seen = []
        for row in self.rows:
            name = row.get("platform")
            if name and name not in seen:
                seen.append(name)
        return seen

    def platform_generation(self, platform: str):
        """Which generation this platform's LAST CONFIRMED upload
        carried. Confirmed by the server, not merely transmitted: an
        upload the server never acknowledged is not a platform state."""
        row = self.last("platform_server_confirmed", platform)
        return row.get("generation") if row else None

    def attestation(self, platform: str, generation: str,
                    environment="LIVE_SERVER"):
        """The physical attestation current for this platform at this
        generation, if any -- and only if it was not invalidated after
        it was given.

        ENVIRONMENT-SCOPED, and defaulting to the server. Link 6
        certifies the package VRChat serves; a person wearing a LOCAL
        Build & Test bundle has certified the bytes on their own
        machine and nothing about the server. Pooling the two would
        let a local test mark the live avatar physically verified,
        which is the same species of mistake as reading presence as
        parity.
        """
        found = None
        for row in self.rows:
            if row.get("platform") != platform:
                continue
            if (row.get("environment") or "LIVE_SERVER") != environment:
                continue
            if row["event"] == "platform_attested" \
                    and row.get("generation") == generation:
                found = row
            elif row["event"] == "attestation_invalidated" \
                    and row.get("generation") == generation:
                found = None
        return found

    def bind_server_package(self, platform: str, package: dict):
        """Match a server package to the row that transmitted it.

        BY TIME, because that is the only handle VRChat gives. The
        package's `created_at` is compared with the `upload_started_utc`
        of this platform's upload rows and the nearest one at or after
        it wins. The result says `timestamp_correlation` in the
        returned dict, every time, so a caller cannot use it while
        believing it is stronger than it is.
        """
        created = _parse_utc(package.get("created_at")
                             or package.get("created_utc"))
        best = None
        best_gap = None
        for row in self.rows:
            if row["event"] != "platform_uploaded":
                continue
            if row.get("platform") != platform:
                continue
            started = _parse_utc(row.get("upload_started_utc")
                                 or row.get("utc"))
            if created is None or started is None:
                continue
            gap = (created - started).total_seconds()
            # An upload cannot be acknowledged before it began; a
            # negative gap is a different upload, not a close match.
            if gap < -5:
                continue
            if best_gap is None or gap < best_gap:
                best, best_gap = row, gap
        return {
            "server_binding": TIMESTAMP_CORRELATION,
            "why": ("VRChat exposes no bundle hash. This binds the "
                    "server's package to the factory's own upload row "
                    "by time, and it is NOT a content hash."),
            "matched_sequence": best.get("sequence") if best else None,
            "matched_generation": best.get("generation") if best else None,
            "gap_seconds": (round(best_gap, 3)
                            if best_gap is not None else None),
            "package_created_at": package.get("created_at")
                                  or package.get("created_utc"),
        }


def _parse_utc(text):
    if not text:
        return None
    cleaned = str(text).strip().replace("Z", "").replace("z", "")
    cleaned = cleaned.replace("T", " ")
    for shape in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
                  "%Y%m%d %H%M%S"):
        try:
            return datetime.strptime(cleaned, shape).replace(
                tzinfo=timezone.utc)
        except ValueError:
            continue
    return None
