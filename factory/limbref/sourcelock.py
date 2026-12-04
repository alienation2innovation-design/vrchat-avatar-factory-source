"""AF-R14 SOURCE LOCK — every canonical visual artefact, hashed.

NO CANONICAL IMAGE MAY SILENTLY DISAPPEAR. Every artefact registered in
`contracts/reference/zyvrax-limb-source-lock.json` is either MAPPED to
at least one limb feature or marked NOT_APPLICABLE with a reason.
`UNMAPPED` is a coverage failure and is never quietly promoted to
NOT_APPLICABLE.

Every digest in that file was MEASURED in this lane, not transcribed.
Where a digest also appears in an existing manifest — `assets/
reference/lord-beeruz/MANIFEST.json`, the vault's `checksums.json`,
the master's `VERSION.json`, both headset-capture manifests, the Quest
`session.json` — the two agree, and the agreement is recorded in the
file's `cross_checked_against`. A hash somebody typed into a document
is a claim; this one was recomputed.

WHY THE TABLE IS DATA AND THIS MODULE ONLY LOADS IT

The provider-neutrality test
`test_only_this_package_names_the_vendor_inside_factory` greps every
`factory/**/*.py` outside the provider's own package for the vendor's
name and fails if it finds one. That is the provider-neutrality rule,
and it is right: the Factory must not be architected around one AI
vendor. (This docstring may not name the test's own FILE either — the
path contains the vendor. The rule is stricter than it first looks,
and the first draft of this module tripped it twice.)

Two of the artefacts this lane must pin live in directories named after
the generation vendor, and their paths have to be EXACT to be usable.
The first draft of this module wrote them as Python literals and
correctly failed the gate. The fix is not to assemble the strings to
dodge the grep — that would be reparameterising a gate to make
something pass. The fix is that A SOURCE LOCK IS DATA. The paths,
digests, classes and reasons live in the committed JSON; this module
loads them and enforces the coverage rules on the way in. It is also
better design independently: re-cutting a generation should change a
data file, not a code file.

WHAT THE REGISTRATION PASS FOUND

  1. THE ART-DIRECTION BANNER IS NOT LIMB-IRRELEVANT. It is classified
     in MANIFEST.json as branding — palette, logo, taglines — and
     nothing in this repository has ever read it for anatomy. It is the
     ONLY artefact in the entire asset set that draws a FUNCTIONAL
     GRIP: the character's left hand holds a lit joint between opposed
     digits, and the right hand rests splayed. Thumb opposition is
     drawn exactly once, there, and no document cites it. It still
     cannot supply a measurement — stylised perspective, no scale
     datum, no landmark shared with the turnaround — so it is
     registered MAPPED at RESTRICTED_DIAGNOSTIC authority.

  2. THE FOUR "NEVER INGESTED" QUEST FRAMES ARE REAL EVIDENCE, and the
     brief slightly under-describes them. They were PULLED and they
     ARE recorded in the session's `session.json`, with
     `evidence_repo_path: null` — pulled from
     `/sdcard/Pictures/.thumbnails/`, which is why the ingester dropped
     them. They are 1280x720, not thumbnails, and two of them are the
     best candidate-side limb evidence that exists. They are
     CANDIDATE_EVIDENCE, so they grant no authority, and they live only
     in a gitignored directory on one machine.

  3. THE COMMITTED CAPTURE MANIFEST DOUBLE-COUNTS: eight capture
     entries for four unique files, because the puller enumerated two
     paths to one filesystem and recorded both.

  4. THE SHEET AND THE APPROVED MASTER MAY DISAGREE ABOUT THE ARM. See
     `AUTHORITY_CONFLICTS`. This is the finding that most changes what
     a downstream wave should do.
"""

from __future__ import annotations

import json
from pathlib import Path

from factory.limbref.contracts import (
    CoverageState,
    LimbRefError,
    SourceClass,
)

SOURCE_LOCK_VERSION = "af-limbref-source-lock-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_LOCK_PATH = (REPO_ROOT / "contracts" / "reference"
                    / "zyvrax-limb-source-lock.json")

__all__ = [
    "SOURCE_LOCK_VERSION", "SOURCE_LOCK_PATH", "SOURCE_LOCK",
    "AUTHORITY_CONFLICTS", "CROSS_CHECKED_AGAINST", "MEASURED_UTC",
    "DOCUMENT", "unmapped_sources", "assert_no_unmapped_source",
    "sources_for_feature", "source_class_counts", "by_id",
    "path_of", "digest_of",
]


def _validate(entry: dict) -> dict:
    """One source-lock entry, with the coverage rule enforced ON LOAD.

    A `MAPPED` entry must name at least one feature; a
    `NOT_APPLICABLE` entry must carry a reason and name none. Enforced
    at import so a half-filled row cannot sit in the table looking
    complete — the same guard the table had when it was Python.
    """
    for required in ("id", "path", "coverage", "source_class",
                     "reproducible", "committed"):
        if required not in entry:
            raise LimbRefError(
                f"source-lock entry {entry.get('id')!r} is missing "
                f"{required!r}")

    state = CoverageState(entry["coverage"])
    maps_to = tuple(entry.get("maps_to") or ())
    reason = entry.get("na_reason")

    if state is CoverageState.MAPPED and not maps_to:
        raise LimbRefError(f"{entry['id']!r} is MAPPED but names no "
                           f"feature")
    if state is CoverageState.NOT_APPLICABLE:
        if not reason:
            raise LimbRefError(
                f"{entry['id']!r} is NOT_APPLICABLE with no reason; "
                f"'not applicable' without a reason is an unexamined "
                f"image, which is what this table exists to prevent")
        if maps_to:
            raise LimbRefError(
                f"{entry['id']!r} is NOT_APPLICABLE but maps to "
                f"{maps_to}")

    entry["coverage"] = state
    entry["source_class"] = SourceClass(entry["source_class"])
    entry["maps_to"] = maps_to
    per_file = entry.get("per_file")
    if per_file:
        entry["per_file"] = {
            name: (value[0], value[1])
            for name, value in per_file.items()
        }
    return entry


def _load() -> dict:
    if not SOURCE_LOCK_PATH.exists():
        raise LimbRefError(
            f"the limb source lock is missing at {SOURCE_LOCK_PATH}. "
            f"It is committed data, not a generated artefact; a "
            f"checkout without it cannot ground anything.")
    document = json.loads(SOURCE_LOCK_PATH.read_text(encoding="utf-8"))
    if document.get("version") != SOURCE_LOCK_VERSION:
        raise LimbRefError(
            f"source lock declares version "
            f"{document.get('version')!r}, this module expects "
            f"{SOURCE_LOCK_VERSION!r}")
    document["entries"] = tuple(
        _validate(e) for e in document["entries"])
    ids = [e["id"] for e in document["entries"]]
    if len(ids) != len(set(ids)):
        raise LimbRefError("source-lock ids are not unique")
    document["authority_conflicts"] = tuple(
        document.get("authority_conflicts", ()))
    return document


DOCUMENT: dict = _load()

SOURCE_LOCK: tuple[dict, ...] = DOCUMENT["entries"]
AUTHORITY_CONFLICTS: tuple[dict, ...] = DOCUMENT["authority_conflicts"]
CROSS_CHECKED_AGAINST: tuple[str, ...] = tuple(
    DOCUMENT["cross_checked_against"])
MEASURED_UTC: str = DOCUMENT["measured_utc"]


# ---------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------


def unmapped_sources() -> tuple[dict, ...]:
    """Entries in neither MAPPED nor NOT_APPLICABLE."""
    return tuple(s for s in SOURCE_LOCK
                 if s["coverage"] is CoverageState.UNMAPPED)


def assert_no_unmapped_source() -> dict:
    """The pre-stage half of the REFERENCE_COVERAGE gate, for images.

    100% of applicable canonical references mapped to at least one
    feature, or NOT_APPLICABLE with a reason.
    """
    bad = unmapped_sources()
    if bad:
        raise LimbRefError(
            "these canonical sources are UNMAPPED: "
            + ", ".join(s["id"] for s in bad)
            + ". An image nothing points at is how a reference "
              "silently disappears.")
    return {
        "source_lock_version": SOURCE_LOCK_VERSION,
        "measured_utc": MEASURED_UTC,
        "entries": len(SOURCE_LOCK),
        "mapped": sum(1 for s in SOURCE_LOCK
                      if s["coverage"] is CoverageState.MAPPED),
        "not_applicable": sum(
            1 for s in SOURCE_LOCK
            if s["coverage"] is CoverageState.NOT_APPLICABLE),
        "unmapped": 0,
    }


def sources_for_feature(feature: str) -> tuple[dict, ...]:
    return tuple(s for s in SOURCE_LOCK if feature in s["maps_to"])


def source_class_counts() -> dict:
    out: dict = {}
    for s in SOURCE_LOCK:
        out[s["source_class"].value] = \
            out.get(s["source_class"].value, 0) + 1
    return out


def by_id(source_id: str) -> dict:
    for s in SOURCE_LOCK:
        if s["id"] == source_id:
            return s
    raise LimbRefError(f"{source_id!r} is not in the source lock")


def path_of(source_id: str) -> str:
    """The one place a limb module may learn an artefact's path.

    Everything downstream — the render recipe's subject, a coverage
    claim, a comparison — resolves through here rather than restating a
    path, so there is exactly one string to change when a generation is
    re-cut, and so no `factory/**/*.py` has to name a vendor.
    """
    return by_id(source_id)["path"]


def digest_of(source_id: str) -> str | None:
    return by_id(source_id).get("sha256")
