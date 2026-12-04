"""AF-RC1 REFERENCE PACKAGE + RIGHTS CONTRACT.

A reference package is the hash-bound, rights-qualified answer to
"what are we converging toward, and are we allowed to?". Nothing
downstream may read a reference file except through one.

WHAT THIS EXISTS TO PREVENT

  1. Drift. A reference image that changed on disk after a campaign
     started would silently move the target. Every entry binds to the
     file's SHA-256 and `verify_bindings` re-checks it.
  2. An excluded reference leaking into a target. The Lord Beeruz
     package contains one image classified
     EXCLUDED_FROM_DESIGN_TARGET *because it sits visibly closer to a
     protected character*. `design_target_views` can never return it,
     on any code path.
  3. Rights drift. Rights are read from the tracked records and
     derived conservatively. `build_package_from_manifest` cannot
     produce LICENSED_EXACT_REPRODUCTION — that mode is only ever set
     by a caller who passes an explicit rights record, and even then
     likeness convergence additionally requires
     `exact_reproduction=True` (see `contracts.require_likeness_convergence`).
  4. Invented confidence. Anything the tracked manifest does not
     state is recorded UNKNOWN with no value, never guessed.

WHAT IT DOES NOT DO

It never writes to `assets/`. The tracked manifest and registry are
the provenance of record and are read-only here; a package is a
derived view over them, and ingesting one changes nothing on disk.

`schema/` is LEAD_ONLY in this repo's ownership model, so the JSON
Schema lives here as `REFERENCE_SCHEMA` rather than as a file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from factory.rc1.contracts import (
    Confidence,
    RC1Error,
    RightsError,
    RightsMode,
    ViewRole,
    digest,
    file_digest,
)
from factory.rc1.pngio import read_png_info

REFERENCE_SCHEMA_VERSION = "rc1-reference-package-0.1.0"

CLASSIFICATIONS = ("PRIMARY", "SECONDARY", "EXCLUDED_FROM_DESIGN_TARGET")

#: The one classification that may never become a positive target.
EXCLUDED = "EXCLUDED_FROM_DESIGN_TARGET"


class ReferenceError(RC1Error):
    """A reference package is malformed, unbound or not permitted."""


REFERENCE_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AF-RC1 reference package",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "campaign", "root", "rights",
                 "entries"],
    "properties": {
        "schema_version": {"const": REFERENCE_SCHEMA_VERSION},
        "campaign": {"type": "string", "minLength": 1},
        "root": {"type": "string", "minLength": 1},
        "source_record": {"type": ["string", "null"]},
        "rights": {
            "type": "object",
            "additionalProperties": False,
            "required": ["mode", "exact_reproduction",
                         "commercial_use_cleared",
                         "originality_constraint", "record_paths"],
            "properties": {
                "mode": {"enum": [m.value for m in RightsMode]},
                "exact_reproduction": {"type": "boolean"},
                "commercial_use_cleared": {"type": "boolean"},
                "originality_constraint": {"type": ["string", "null"]},
                "record_paths": {
                    "type": "array", "minItems": 1,
                    "items": {"type": "string", "minLength": 1},
                },
                "notes": {"type": ["string", "null"]},
            },
        },
        "entries": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "sha256", "bytes", "width",
                             "height", "classification", "view_role",
                             "role", "source_provenance",
                             "confidence"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "sha256": {"type": "string",
                               "pattern": "^[0-9a-f]{64}$"},
                    "bytes": {"type": "integer", "minimum": 1},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "classification": {"enum": list(CLASSIFICATIONS)},
                    "view_role": {
                        "type": ["string", "null"],
                        "enum": [v.value for v in ViewRole] + [None],
                    },
                    "role": {"type": "string", "minLength": 1},
                    "source_provenance": {"type": "string",
                                          "minLength": 1},
                    "confidence": {
                        "enum": [c.value for c in Confidence]},
                    "exclusion_reason": {"type": ["string", "null"]},
                    "duplicate_of": {"type": ["string", "null"]},
                    "notes": {"type": ["string", "null"]},
                },
            },
        },
    },
}

_VALIDATOR = None


def _validator():
    """jsonschema is imported lazily.

    `blender_scripts/authoring/` drivers run under Blender's OWN Python
    3.11, which carries none of this project's pip dependencies. Every
    other part of this module is stdlib, so a module-level import would
    make the whole reference contract — hash binding, rights, exclusion
    — unusable from a render driver purely because it could not
    validate a schema it was not asked to validate.
    """
    global _VALIDATOR
    if _VALIDATOR is None:
        try:
            from jsonschema import Draft202012Validator
        except ImportError as error:            # pragma: no cover
            raise ReferenceError(
                "jsonschema is required to validate a reference "
                "package and is not available in this interpreter "
                "(Blender's bundled Python does not carry it). Build "
                "and validate packages in the project interpreter."
            ) from error
        _VALIDATOR = Draft202012Validator(REFERENCE_SCHEMA)
    return _VALIDATOR


# ---------------------------------------------------------------------
# Rights
# ---------------------------------------------------------------------


def rights_record(mode: RightsMode, *, exact_reproduction: bool = False,
                  commercial_use_cleared: bool = False,
                  originality_constraint: str | None = None,
                  record_paths=(), notes: str | None = None) -> dict:
    """Build a rights record, fail-closed.

    `exact_reproduction` may only be True under a likeness-capable
    mode, and even then it is the caller's explicit assertion backed
    by `record_paths`. There is no path by which a default becomes a
    reproduction licence.
    """
    mode = RightsMode(mode)
    paths = [str(p) for p in record_paths]
    if not paths:
        raise RightsError(
            "a rights record must cite at least one record path; "
            "rights with no provenance are not rights")
    if exact_reproduction and mode not in (
            RightsMode.LICENSED_EXACT_REPRODUCTION,
            RightsMode.PERSONAL_FAN_BUILD):
        raise RightsError(
            f"exact_reproduction is not available under "
            f"{mode.value}; it requires rights records that license "
            f"reproducing the depicted character")
    if mode is RightsMode.LICENSED_EXACT_REPRODUCTION and not paths:
        raise RightsError(
            "LICENSED_EXACT_REPRODUCTION requires the licence records")
    return {
        "mode": mode.value,
        "exact_reproduction": bool(exact_reproduction),
        "commercial_use_cleared": bool(commercial_use_cleared),
        "originality_constraint": originality_constraint,
        "record_paths": sorted(paths),
        "notes": notes,
    }


_NOT_CLEARED = re.compile(r"not\s+yet\s+cleared", re.IGNORECASE)


def derive_rights_from_registry(registry: dict, key: str,
                                record_paths) -> dict:
    """Read a rights posture off the tracked asset registry.

    Deliberately conservative and deliberately incapable of producing
    a reproduction licence:

      - `license: owned-original` or an internal AI-generated
        reference set authored at the owner's direction maps to
        OWNED_ORIGINAL;
      - anything else maps to INSPIRATION_ONLY, the mode that permits
        style/proportion direction but not likeness convergence;
      - commercial clearance is granted only when the registry says so
        without a "NOT YET CLEARED" qualifier;
      - a registry entry demanding a protected-character similarity
        review becomes a non-empty `originality_constraint`, which the
        convergence controller must honour.

    LICENSED_EXACT_REPRODUCTION is never derived. A licence is a human
    assertion with paperwork behind it; inferring one from a registry
    string would be exactly the silent elevation this forbids.
    """
    entries = registry.get("assets", registry)
    if key not in entries:
        raise ReferenceError(
            f"registry has no entry {key!r}; rights cannot be derived "
            f"from an absent record")
    entry = entries[key]
    licence = str(entry.get("license", "")).strip().lower()
    commercial = str(entry.get("commercial_use", ""))
    creator = str(entry.get("creator", ""))

    if licence == "owned-original":
        mode = RightsMode.OWNED_ORIGINAL
    elif licence == "internal-reference" and creator:
        # authored at the owner's direction, no third-party asset
        # claimed — owned, but not therefore cleared for sale
        mode = RightsMode.OWNED_ORIGINAL
    else:
        mode = RightsMode.INSPIRATION_ONLY

    cleared = (bool(commercial)
               and not _NOT_CLEARED.search(commercial)
               and commercial.strip().lower().startswith("yes"))

    constraint = None
    haystack = " ".join([commercial, str(entry.get("notes", "")),
                         str(entry.get("asset", ""))])
    if re.search(r"protected[- ]character|similarity review",
                 haystack, re.IGNORECASE):
        constraint = (
            "protected-character similarity review is REQUIRED by the "
            "tracked registry; a high image-similarity score may "
            "never override it")
    return rights_record(
        mode,
        exact_reproduction=False,
        commercial_use_cleared=cleared,
        originality_constraint=constraint,
        record_paths=record_paths,
        notes=commercial or None,
    )


# ---------------------------------------------------------------------
# Building a package
# ---------------------------------------------------------------------

_VIEW_HINTS = (
    (re.compile(r"\bturnaround|character sheet|concept sheet",
                re.IGNORECASE), None),
    (re.compile(r"\bthree[- ]quarter|3-4|3/4", re.IGNORECASE),
     ViewRole.THREE_QUARTER),
    (re.compile(r"\bprofile|\bside view", re.IGNORECASE),
     ViewRole.PROFILE),
    (re.compile(r"\bfront view", re.IGNORECASE), ViewRole.FRONT),
    (re.compile(r"\bback view", re.IGNORECASE), ViewRole.BACK),
)


def _view_role_for(notes: str) -> tuple:
    """Infer a view role ONLY from an unambiguous statement.

    A sheet that contains several views has no single view role, and a
    guess here would silently mis-target every downstream comparison.
    Anything unclear returns (None, UNKNOWN).
    """
    matched = []
    for pattern, role in _VIEW_HINTS:
        if pattern.search(notes or ""):
            matched.append(role)
    if len(matched) == 1 and matched[0] is not None:
        return matched[0], Confidence.MEASURED
    return None, Confidence.UNKNOWN


def build_package_from_manifest(manifest_path, rights: dict, *,
                                campaign: str,
                                registry_path=None) -> dict:
    """Derive a reference package from a tracked reference MANIFEST.

    The manifest and the registry are READ-ONLY provenance of record.
    Nothing under `assets/` is written, moved or reinterpreted; each
    entry's classification, role, hash and notes are carried through
    verbatim, and only the AF-RC1 fields (view role, confidence) are
    added — conservatively.
    """
    manifest_path = Path(manifest_path)
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ReferenceError(
            f"{manifest_path} declares no files")

    entries = []
    for name in sorted(files):
        record = files[name]
        path = root / name
        if not path.exists():
            raise ReferenceError(
                f"reference {name!r} is declared but missing at "
                f"{path}")
        classification = record.get("classification")
        if classification not in CLASSIFICATIONS:
            raise ReferenceError(
                f"reference {name!r} has classification "
                f"{classification!r}, which AF-RC1 does not recognise; "
                f"an unclassified reference must not be usable")
        notes = record.get("notes", "") or ""
        view_role, confidence = _view_role_for(notes)
        info = read_png_info(path)
        entries.append({
            "path": name,
            "sha256": record["sha256"],
            "bytes": int(record["bytes"]),
            "width": info["width"],
            "height": info["height"],
            "classification": classification,
            "view_role": view_role.value if view_role else None,
            "role": record.get("role") or classification,
            "source_provenance": (
                record.get("source_path")
                or manifest.get("ingested_from")
                or str(manifest_path)),
            "confidence": confidence.value,
            "exclusion_reason": record.get("exclusion_reason"),
            "duplicate_of": record.get("duplicate_of"),
            "notes": notes or None,
        })

    package = {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "campaign": campaign,
        "root": str(root.as_posix()),
        "source_record": str(manifest_path.as_posix()),
        "rights": dict(rights),
        "entries": entries,
    }
    validate_package(package)
    return package


def validate_package(package: dict) -> None:
    """Schema validation plus the semantic rules a schema cannot say."""
    errors = sorted(_validator().iter_errors(package),
                    key=lambda e: list(e.absolute_path))
    if errors:
        raise ReferenceError(
            "reference package failed schema validation: "
            + "; ".join(f"{list(e.absolute_path)}: {e.message}"
                        for e in errors))
    seen = set()
    for entry in package["entries"]:
        if entry["path"] in seen:
            raise ReferenceError(
                f"duplicate entry for {entry['path']!r}")
        seen.add(entry["path"])
        if (entry["classification"] == EXCLUDED
                and not entry.get("exclusion_reason")):
            raise ReferenceError(
                f"{entry['path']!r} is excluded but records no "
                f"reason; an unexplained exclusion cannot be audited")
        if (entry["confidence"] == Confidence.UNKNOWN.value
                and entry["view_role"] is not None):
            raise ReferenceError(
                f"{entry['path']!r} claims view role "
                f"{entry['view_role']!r} at UNKNOWN confidence; an "
                f"unknown quantity carries no value")
    if not any(e["classification"] == "PRIMARY"
               for e in package["entries"]):
        raise ReferenceError(
            "a reference package needs at least one PRIMARY entry to "
            "converge toward")


# ---------------------------------------------------------------------
# Loading, binding, targets
# ---------------------------------------------------------------------


def load_package(path) -> dict:
    """Read and validate a package from disk."""
    package = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_package(package)
    return package


def verify_bindings(package: dict, *, root=None) -> list[dict]:
    """Re-hash every referenced file. `[]` is the only pass.

    A campaign that starts against one image and finishes against
    another has measured nothing, so this is checked rather than
    assumed at every point a package is used.
    """
    base = Path(root) if root is not None else Path(package["root"])
    failures = []
    for entry in package["entries"]:
        path = base / entry["path"]
        if not path.exists():
            failures.append({"path": entry["path"],
                             "problem": "missing",
                             "expected": entry["sha256"],
                             "actual": None})
            continue
        actual = file_digest(path)
        if actual != entry["sha256"]:
            failures.append({"path": entry["path"],
                             "problem": "hash mismatch",
                             "expected": entry["sha256"],
                             "actual": actual})
            continue
        size = path.stat().st_size
        if size != entry["bytes"]:
            failures.append({"path": entry["path"],
                             "problem": "size mismatch",
                             "expected": entry["bytes"],
                             "actual": size})
    return failures


def design_target_views(package: dict) -> list[dict]:
    """The entries a campaign may converge toward.

    PRIMARY only, never EXCLUDED, and byte-duplicate downloads are
    collapsed so one image cannot be weighted twice merely because it
    was downloaded twice.
    """
    chosen, seen_hashes = [], set()
    for entry in package["entries"]:
        if entry["classification"] == EXCLUDED:
            continue
        if entry["classification"] != "PRIMARY":
            continue
        if entry.get("duplicate_of"):
            continue
        if entry["sha256"] in seen_hashes:
            continue
        seen_hashes.add(entry["sha256"])
        chosen.append(entry)
    if not chosen:
        raise ReferenceError(
            "no PRIMARY reference survives exclusion; there is "
            "nothing this campaign is permitted to converge toward")
    return chosen


def excluded_views(package: dict) -> list[dict]:
    """The entries that may never be a positive target. Returned so a
    report can PROVE the exclusion held, not so anything may use them."""
    return [entry for entry in package["entries"]
            if entry["classification"] == EXCLUDED]


def package_digest(package: dict) -> str:
    return digest(package)


def assert_convergence_permitted(package: dict, *,
                                 likeness: bool = False) -> dict:
    """Gate a convergence campaign against the package's rights.

    `likeness=True` means "reconstruct the depicted character", and it
    goes through `contracts.require_likeness_convergence`, which needs
    both a likeness-capable mode and an explicit exact_reproduction
    flag. Everything else is art-direction convergence, permitted
    under any mode but still subject to the originality constraint,
    which is returned so the caller must carry it.
    """
    from factory.rc1.contracts import require_likeness_convergence

    rights = package["rights"]
    mode = RightsMode(rights["mode"])
    if likeness:
        require_likeness_convergence(mode,
                                     rights["exact_reproduction"])
    return {
        "mode": mode.value,
        "likeness_convergence": bool(likeness),
        "originality_constraint": rights["originality_constraint"],
        "commercial_use_cleared": rights["commercial_use_cleared"],
        "note": "a high image-similarity score never overrides an "
                "originality constraint",
    }
