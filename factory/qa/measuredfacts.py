"""A raw receipt, and a separate envelope that VERIFIES it.

A file cannot contain its own final SHA-256, so a single self-describing
record is circular by construction. The receipt is written first and
holds only the measurement and what produced it. The envelope is a
DIFFERENT file naming the receipt by repo-relative path and digest,
naming the candidate and the input geometry by path and digest, and
naming the instrument, its version and the operation.

`verify` does the work that makes the difference. It resolves every path
INSIDE the repository, reads the actual bytes, recomputes every digest
and compares, cross-checks the receipt's own header against the envelope
that claims it, checks the operation, checks the instrument and version
against an allow-list, and refuses an envelope that names itself.

The shape this exists to refuse is:

    {"counted_by": "ray_crossings", "instances": 1}

which is an assertion wearing a measurement's clothes: the caller
supplied both the method and the answer, and nothing about it can be
checked. `measurement_of` is the only route from an envelope to a
number, so a gate that reads a value has necessarily re-read and
re-hashed the file the value came from.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

RECEIPT_SCHEMA = "af-measurement-receipt/1"
ENVELOPE_SCHEMA = "af-measurement-envelope/1"

#: instrument -> the versions a gate will read. A CLOSED literal: a new
#: instrument is a reviewed line here, beside the module that produces
#: it. An unregistered name cannot smuggle a number into a gate.
ALLOWED_INSTRUMENTS = {
    "master_regions": ("1",),
    "instance_census": ("1",),
    "triangle_census": ("1",),
    "subject_selector": ("1",),
    "duplicate_census": ("1",),
    "head_face_ears": ("1",),
    "hands_digits": ("1",),
    "whole_character_render": ("1", "2"),
    "whole_character_interfaces": ("1",),
}

REQUIRED_BINDING = ("receipt_path", "receipt_sha256", "candidate_path",
                    "candidate_sha256", "input_geometry_path",
                    "input_geometry_sha256", "instrument",
                    "instrument_version", "operation_id")

_HEX64 = 64


class FactError(ValueError):
    """An envelope or receipt this module refuses."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(repo_root, relative: str):
    """A path inside the repository, or None. `..` never escapes."""
    root = Path(repo_root).resolve()
    try:
        target = (root / str(relative)).resolve()
    except (OSError, ValueError):
        return None
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target


def write_receipt(path, *, measurement, instrument, instrument_version,
                  operation_id):
    """Write the raw receipt and return (path, its digest).

    It never writes a digest of itself, and it refuses to overwrite: a
    measurement receipt that can be rewritten is not evidence of the run
    that produced it.
    """
    path = Path(path)
    if path.exists():
        raise FactError(
            f"{path} already exists; a measurement receipt is written once "
            f"and never overwritten")
    document = {
        "schema": RECEIPT_SCHEMA,
        "instrument": str(instrument),
        "instrument_version": str(instrument_version),
        "operation_id": str(operation_id),
        "written_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),
        "measurement": dict(measurement),
        "approves": "NOTHING.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(document, indent=2) + "\n")
    return path, _sha256_file(path)


def envelope(*, receipt_path, receipt_sha256, candidate_path,
             candidate_sha256, input_geometry_path, input_geometry_sha256,
             instrument, instrument_version, operation_id) -> dict:
    """The binding record. A DIFFERENT file from the receipt it names."""
    return {
        "schema": ENVELOPE_SCHEMA,
        "receipt_path": str(receipt_path),
        "receipt_sha256": str(receipt_sha256),
        "candidate_path": str(candidate_path),
        "candidate_sha256": str(candidate_sha256),
        "input_geometry_path": str(input_geometry_path),
        "input_geometry_sha256": str(input_geometry_sha256),
        "instrument": str(instrument),
        "instrument_version": str(instrument_version),
        "operation_id": str(operation_id),
        "approves": "NOTHING.",
    }


def _check_artifact(repo_root, env, path_key, sha_key, label, problems):
    """Resolve, read and re-hash one bound artifact."""
    target = _resolve(repo_root, env.get(path_key) or "")
    if target is None:
        problems.append(
            f"the {label} path {env.get(path_key)!r} must be inside the "
            f"repository")
        return None
    if not target.is_file():
        problems.append(f"the {label} {env.get(path_key)!r} does not exist")
        return None
    actual = _sha256_file(target)
    if actual != env.get(sha_key):
        problems.append(
            f"the {label} recomputed {actual[:12]}, which does not match "
            f"the declared {str(env.get(sha_key))[:12]}")
        return None
    return target


def verify(env, *, repo_root, operation_id, candidate_sha256) -> list:
    """Every reason this envelope cannot be read, or []."""
    if not isinstance(env, dict) or env.get("schema") != ENVELOPE_SCHEMA:
        return [f"this is not a measurement envelope; a gate reads only "
                f"{ENVELOPE_SCHEMA}, which carries the binding "
                f"{list(REQUIRED_BINDING)}"]

    problems = [f"the binding field {name!r} is missing or empty"
                for name in REQUIRED_BINDING if not env.get(name)]
    if problems:
        return problems

    if env.get("envelope_path") and (env["envelope_path"]
                                     == env["receipt_path"]):
        problems.append(
            "self-referential: the envelope names itself as its own "
            "receipt, which is the circularity this design exists to break")

    receipt_file = _check_artifact(repo_root, env, "receipt_path",
                                   "receipt_sha256", "receipt", problems)
    _check_artifact(repo_root, env, "candidate_path", "candidate_sha256",
                    "candidate", problems)
    _check_artifact(repo_root, env, "input_geometry_path",
                    "input_geometry_sha256", "input geometry", problems)

    if receipt_file is not None:
        try:
            receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            problems.append(f"the receipt is malformed JSON ({exc})")
            receipt = None
        if isinstance(receipt, dict):
            if receipt.get("schema") != RECEIPT_SCHEMA:
                problems.append(
                    f"the receipt declares schema {receipt.get('schema')!r}, "
                    f"not {RECEIPT_SCHEMA}")
            for field in ("instrument", "instrument_version", "operation_id"):
                if receipt.get(field) != env.get(field):
                    problems.append(
                        f"the receipt disagrees with its envelope about "
                        f"{field}: {receipt.get(field)!r} against "
                        f"{env.get(field)!r}")
            if "measurement" not in receipt:
                problems.append("the receipt carries no measurement")
        elif receipt is not None:
            problems.append("the receipt is not a JSON object")

    if env.get("candidate_sha256") != candidate_sha256:
        problems.append(
            f"this fact was measured on candidate "
            f"{str(env.get('candidate_sha256'))[:12]}, and the current "
            f"operation is building {str(candidate_sha256)[:12]}")
    if env.get("operation_id") != operation_id:
        problems.append(
            f"this fact belongs to operation {env.get('operation_id')!r}; "
            f"the current operation is {operation_id!r}, so it is stale")

    versions = ALLOWED_INSTRUMENTS.get(env.get("instrument"))
    if versions is None:
        problems.append(
            f"unknown instrument {env.get('instrument')!r}; a gate reads "
            f"only {sorted(ALLOWED_INSTRUMENTS)}")
    elif env.get("instrument_version") not in versions:
        problems.append(
            f"unknown instrument version {env.get('instrument_version')!r} "
            f"for {env.get('instrument')!r}; registered: {list(versions)}")

    return problems


def require(env, *, repo_root, operation_id, candidate_sha256) -> dict:
    problems = verify(env, repo_root=repo_root, operation_id=operation_id,
                      candidate_sha256=candidate_sha256)
    if problems:
        raise FactError("; ".join(problems))
    return env


def measurement_of(env, *, repo_root, operation_id, candidate_sha256) -> dict:
    """The ONLY route from an envelope to a number.

    A gate never touches a field on the envelope directly, so by the time
    any value reaches a comparison the receipt has been re-read and
    re-hashed. There is no code path by which an unverified number gets
    in.
    """
    require(env, repo_root=repo_root, operation_id=operation_id,
            candidate_sha256=candidate_sha256)
    receipt_file = _resolve(repo_root, env["receipt_path"])
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    return dict(receipt["measurement"])
