"""Load a DCC manifest and refuse it if the contract is not met.

TWO LAYERS, AND THE SECOND IS THE POINT. JSON Schema decides shape:
required fields, closed objects, digest pattern, positive byte counts.
It cannot decide that `../source.obj` escapes the repository, because
that is a statement about the filesystem rather than about the string.
So every artifact path is checked semantically afterwards.

Both layers raise the same `DccContractError`, so a caller never has to
know which one refused, and a `jsonschema.ValidationError` never
escapes this module.
"""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from factory.dcc.model import DccContractError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "schema"

#: Closed. An unknown name is a refusal, not a lookup miss -- a typo
#: that silently validated against the wrong contract is the failure
#: this dictionary exists to prevent.
SCHEMAS = {
    "exchange": SCHEMA_DIR / "af-dcc-exchange-1.schema.json",
    "return": SCHEMA_DIR / "af-dcc-return-1.schema.json",
    # Task 11: what ONE external-tool invocation actually did, recorded
    # by the adapter around the process and never by the tool.
    "invocation_receipt": SCHEMA_DIR / "dcc-invocation-receipt-0.1.0.schema.json",
}


def schema_path(schema_name: str) -> Path:
    """The file backing one contract name, or a refusal."""
    try:
        return SCHEMAS[schema_name]
    except KeyError:
        raise DccContractError(
            f"unknown schema {schema_name!r}; the contracts are "
            f"{sorted(SCHEMAS)}") from None


def check_artifact_paths(document: dict) -> None:
    """Every declared path stays inside the repository.

    An absolute path and a `..` segment are both ways for a manifest to
    name a file the operation never declared -- the approved master, or
    somewhere outside the tree entirely.
    """
    for row in document.get("artifacts", []) or []:
        relative = Path(str(row.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise DccContractError(
                f"artifact paths must be repository-relative: {relative}")
    for image in document.get("review_images", []) or []:
        relative = Path(str(image))
        if relative.is_absolute() or ".." in relative.parts:
            raise DccContractError(
                f"review image paths must be repository-relative: "
                f"{relative}")


def validate(document: dict, schema_name: str) -> dict:
    """Validate an already-loaded document against one contract."""
    schema = json.loads(schema_path(schema_name).read_text(encoding="utf-8"))
    try:
        jsonschema.Draft202012Validator(schema).validate(document)
    except jsonschema.ValidationError as problem:
        where = "$" + "".join(f"[{p!r}]" for p in problem.absolute_path)
        raise DccContractError(
            f"{schema_name} manifest refused at {where}: "
            f"{problem.message}") from None
    check_artifact_paths(document)
    return document


def load_and_validate(path: Path, schema_name: str) -> dict:
    """Read one manifest from disk and return it, or refuse."""
    schema_path(schema_name)
    text = Path(path).read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as problem:
        raise DccContractError(
            f"{path} is not valid JSON: {problem}") from None
    return validate(document, schema_name)
