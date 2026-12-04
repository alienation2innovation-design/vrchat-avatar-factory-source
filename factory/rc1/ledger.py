"""AF-RC1 CAMPAIGN LEDGER — immutable convergence evidence.

A campaign is a run of iterations, each one a candidate that was
built, rendered, measured and judged. The ledger is the record of what
actually happened, and its one job is to be UNFALSIFIABLE after the
fact: an iteration that has been written can never be rewritten, so a
later story about how the head got here can always be checked against
what was recorded at the time.

    <root>/<campaign>/
        campaign.json          opened once, plus a stop record
        iteration-000/
            iteration.json     the record
        iteration-001/
        ...

WHY OVERWRITING IS REFUSED EVEN WHEN THE PAYLOAD IS IDENTICAL

Silent idempotence hides a controller bug. If a convergence loop
writes iteration-003 twice, something upstream has lost track of where
it is, and the ledger noticing is worth more than the convenience of
letting it pass. `append_iteration` therefore raises on any existing
index, byte-identical or not.

THE ATOMIC CLAIM

The iteration directory is created with `os.mkdir`, which is atomic on
every platform this runs on: if two writers race for index 7, exactly
one gets the directory and the other gets FileExistsError, which
becomes `ImmutabilityError`. A check-then-write would let both believe
they had won. This does not make the ledger a distributed database —
it makes a race loud instead of silent.

THE LEDGER HAS NO APPROVAL AUTHORITY

It records a decision. It cannot promote an asset, write canonical
state, or record Gary's visual approval — `stop()` and
`append_iteration` refuse any decision or stop reason that claims a
human approved something. That approval is Gary's to give, in person,
outside this system. AF-RC1 may only ever say "this candidate
measured better", never "this candidate is accepted".
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from factory.rc1.contracts import (
    ImmutabilityError,
    RC1Error,
    RightsMode,
    StopReason,
    canonical_json,
    digest,
)

LEDGER_VERSION = "rc1-ledger-0.1.0"

CAMPAIGN_FILE = "campaign.json"
ITERATION_FILE = "iteration.json"
STOP_FILE = "stop.json"

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
_ITER_RE = re.compile(r"^iteration-(\d{3,})$")

#: Fields every iteration must carry. A record missing any of them
#: cannot be audited later, which defeats the point of writing it.
REQUIRED_FIELDS = (
    "parent_candidate_sha",
    "target_digest",
    "camera_digest",
    "geometry_hash",
    "parameter_changes",
    "render_hashes",
    "metric_report",
    "regression_report",
    "worker_tasks",
    "qa_state",
    "decision",
)

#: Decision values the ledger will not accept, because they claim an
#: authority it does not have.
_FORBIDDEN_DECISION = re.compile(
    r"gary[- _]?approved|human[- _]?approved|visually[- _]?approved"
    r"|promoted?[- _]to[- _]production|canonical[- _]write"
    r"|gate[- _]passed",
    re.IGNORECASE)


class LedgerError(RC1Error):
    """A campaign or iteration could not be recorded."""


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------


def _write_atomic(path: Path, payload: dict) -> None:
    """Write through a temporary file in the same directory, then
    replace. A half-written iteration record is worse than none."""
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(canonical_json(payload), encoding="utf-8")
    os.replace(temporary, path)


def _read(path: Path) -> dict:
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def _campaign_root(root, name: str) -> Path:
    if not _NAME_RE.match(name):
        raise LedgerError(
            f"campaign name {name!r} must be lower-kebab-case, "
            f"2-63 chars")
    return Path(root) / name


def _guard_decision(value, where: str) -> None:
    """Refuse anything claiming a human approval or a promotion."""
    if value is None:
        return
    text = value if isinstance(value, str) else canonical_json(value)
    if _FORBIDDEN_DECISION.search(text):
        raise LedgerError(
            f"{where} claims an authority the ledger does not have "
            f"({text[:80]!r}). AF-RC1 may record that a candidate "
            f"MEASURED better; recording a human visual approval or a "
            f"promotion is Gary's, in person, outside this system")


def iteration_dirs(campaign_root) -> list[Path]:
    root = Path(campaign_root)
    if not root.exists():
        return []
    found = [(int(m.group(1)), p) for p in root.iterdir()
             if p.is_dir() and (m := _ITER_RE.match(p.name))]
    return [path for _index, path in sorted(found)]


def next_index(campaign_root) -> int:
    dirs = iteration_dirs(campaign_root)
    if not dirs:
        return 0
    return int(_ITER_RE.match(dirs[-1].name).group(1)) + 1


# ---------------------------------------------------------------------
# Opening a campaign
# ---------------------------------------------------------------------


def open_campaign(root, name: str, *, target_digest: str,
                  rights: dict, note: str | None = None) -> dict:
    """Create a campaign. Refuses to reopen an existing one.

    `rights` is a reference-package rights record; it is copied in so
    a campaign can always be audited against the rights it was started
    under, even if the package later changes.
    """
    campaign_root = _campaign_root(root, name)
    path = campaign_root / CAMPAIGN_FILE
    if path.exists():
        raise ImmutabilityError(
            f"campaign {name!r} already exists at {campaign_root}; a "
            f"campaign is opened once and never reopened")
    if not isinstance(rights, dict) or "mode" not in rights:
        raise LedgerError(
            "a campaign must record the rights it runs under")
    RightsMode(rights["mode"])          # validates, raises on unknown
    if not target_digest:
        raise LedgerError(
            "a campaign must record the target digest it converges "
            "toward; without it no iteration can be checked against "
            "what it was aiming at")

    campaign_root.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": LEDGER_VERSION,
        "campaign": name,
        "target_digest": target_digest,
        "rights": dict(rights),
        "note": note,
        "authority": "AF-RC1 records measurement and comparison only. "
                     "It cannot promote an asset, write canonical "
                     "state, or record a human visual approval.",
        "stopped": None,
    }
    _write_atomic(path, record)
    return record


def read_campaign(campaign_root) -> dict:
    """The campaign record plus every iteration, in index order."""
    root = Path(campaign_root)
    path = root / CAMPAIGN_FILE
    if not path.exists():
        raise LedgerError(f"no campaign at {root}")
    campaign = _read(path)
    campaign["iterations"] = [
        _read(d / ITERATION_FILE) for d in iteration_dirs(root)
        if (d / ITERATION_FILE).exists()]
    stop_path = root / STOP_FILE
    campaign["stop"] = _read(stop_path) if stop_path.exists() else None
    return campaign


def is_stopped(campaign_root) -> bool:
    return (Path(campaign_root) / STOP_FILE).exists()


# ---------------------------------------------------------------------
# Appending an iteration
# ---------------------------------------------------------------------


def append_iteration(campaign_root, record: dict, *,
                     index: int | None = None) -> Path:
    """Write the next iteration. Never overwrites.

    Validates the record's completeness and its parent linkage before
    claiming the directory, so a rejected record leaves no trace.
    """
    root = Path(campaign_root)
    if not (root / CAMPAIGN_FILE).exists():
        raise LedgerError(
            f"no campaign at {root}; open_campaign first")
    if is_stopped(root):
        raise ImmutabilityError(
            f"campaign at {root} has stopped; a stopped campaign "
            f"accepts no further iterations")
    if not isinstance(record, dict):
        raise LedgerError("an iteration record must be a mapping")

    missing = [field for field in REQUIRED_FIELDS
               if field not in record]
    if missing:
        raise LedgerError(
            f"iteration record is missing {missing}; an incomplete "
            f"record cannot be audited later")
    _guard_decision(record.get("decision"), "iteration decision")

    existing = iteration_dirs(root)
    expected = next_index(root)
    if index is None:
        index = expected
    # reusing an index is an OVERWRITE (immutability); skipping one is
    # a sequencing mistake. They are different failures and a caller
    # should be able to tell them apart.
    if (root / f"iteration-{index:03d}").exists():
        raise ImmutabilityError(
            f"iteration-{index:03d} already exists at {root}; "
            f"iteration evidence is never overwritten, not even with "
            f"an identical payload — a repeated write means the "
            f"controller has lost track of where it is")
    if index != expected:
        raise LedgerError(
            f"iteration index {index} would leave a gap; the next "
            f"index is {expected}")

    parent = record.get("parent_iteration")
    if not existing:
        if parent not in (None, -1):
            raise LedgerError(
                f"the first iteration cannot have parent {parent!r}")
    else:
        previous = [int(_ITER_RE.match(d.name).group(1))
                    for d in existing]
        if parent is None:
            raise LedgerError(
                "every iteration after the first must name its parent")
        if parent not in previous:
            raise LedgerError(
                f"parent iteration {parent} does not exist; known "
                f"iterations are {previous}")
        if parent >= index:
            raise LedgerError(
                f"iteration {index} names parent {parent}; an "
                f"iteration cannot descend from itself or the future")

    directory = root / f"iteration-{index:03d}"
    try:
        # atomic: two racing writers cannot both win this
        directory.mkdir(parents=False, exist_ok=False)
    except FileExistsError as error:
        raise ImmutabilityError(
            f"iteration-{index:03d} already exists at {root}; "
            f"iteration evidence is never overwritten, not even with "
            f"an identical payload — a repeated write means the "
            f"controller has lost track of where it is"
        ) from error

    payload = dict(record)
    payload.update({
        "schema_version": LEDGER_VERSION,
        "index": index,
        "campaign": _read(root / CAMPAIGN_FILE)["campaign"],
    })
    payload["record_digest"] = digest(
        {k: v for k, v in payload.items() if k != "record_digest"})
    _write_atomic(directory / ITERATION_FILE, payload)
    return directory


def read_iteration(campaign_root, index: int) -> dict:
    path = (Path(campaign_root) / f"iteration-{index:03d}"
            / ITERATION_FILE)
    if not path.exists():
        raise LedgerError(f"no iteration {index} at {campaign_root}")
    return _read(path)


def verify_campaign(campaign_root) -> list[dict]:
    """Re-check every iteration's digest and parent linkage.

    `[]` is the only pass. This is what makes the ledger evidence
    rather than a log: a record that was edited after the fact no
    longer matches the digest written with it.
    """
    problems = []
    campaign = read_campaign(campaign_root)
    seen = set()
    for iteration in campaign["iterations"]:
        index = iteration.get("index")
        recorded = iteration.get("record_digest")
        actual = digest({k: v for k, v in iteration.items()
                         if k != "record_digest"})
        if recorded != actual:
            problems.append({
                "index": index, "problem": "digest mismatch",
                "expected": recorded, "actual": actual,
                "note": "this record was modified after it was "
                        "written",
            })
        parent = iteration.get("parent_iteration")
        if index != 0 and parent not in seen:
            problems.append({
                "index": index, "problem": "broken parent linkage",
                "parent": parent,
            })
        seen.add(index)
    expected = list(range(len(campaign["iterations"])))
    actual_indices = [i.get("index") for i in campaign["iterations"]]
    if actual_indices != expected:
        problems.append({
            "problem": "index sequence has a gap or a duplicate",
            "expected": expected, "actual": actual_indices,
        })
    return problems


# ---------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------


def stop(campaign_root, reason, note: str, *,
         detail: dict | None = None) -> dict:
    """Close a campaign with one of the nine stop reasons."""
    root = Path(campaign_root)
    if not (root / CAMPAIGN_FILE).exists():
        raise LedgerError(f"no campaign at {root}")
    path = root / STOP_FILE
    if path.exists():
        raise ImmutabilityError(
            f"campaign at {root} has already stopped: "
            f"{_read(path)['reason']}")
    reason = StopReason(reason)
    if not note or not note.strip():
        raise LedgerError(
            "a stop must carry a note; a bare reason code cannot be "
            "acted on later")
    _guard_decision(note, "stop note")
    _guard_decision(detail, "stop detail")
    record = {
        "schema_version": LEDGER_VERSION,
        "reason": reason.value,
        "note": note,
        "detail": detail or {},
        "iterations_recorded": len(iteration_dirs(root)),
        "authority": "a stop records why measurement ended. It is not "
                     "an approval and not a promotion.",
    }
    _write_atomic(path, record)
    return record


def campaign_digest(campaign_root) -> str:
    """One digest over the whole campaign, iterations included."""
    return digest(read_campaign(campaign_root))
