"""Avatar-spec validation: JSON Schema pass + semantic pass.

All violations are reported at once as machine-readable errors.
The input is never mutated, clamped, or defaulted — out-of-range or
unknown content is an error, full stop.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

SPEC_VERSION = "0.1.0"  # legacy default, kept for the frozen M0 code path
REPO_ROOT = Path(__file__).resolve().parent.parent

# Registry: every supported spec_version maps to its own complete schema
# file. Additive evolution only — old versions stay supported forever
# (v0.1.0 buildability is a permanent regression contract).
SUPPORTED_VERSIONS = ("0.1.0", "0.2.0")
SCHEMA_PATH = REPO_ROOT / "schema" / f"avatar-spec-{SPEC_VERSION}.schema.json"

# Top-level keys reserved for future milestones; rejected with a targeted
# message so spec authors know they are not misspellings.
RESERVED_KEYS = (
    "expressions",
    "physbones",
    "contacts",
    "optimization",
    "platforms",
    "face",
    "eyes",
    "components",
    "hair",
    "clothing",
)


def _schema_path(version: str) -> Path:
    return REPO_ROOT / "schema" / f"avatar-spec-{version}.schema.json"


def load_schema(version: str = SPEC_VERSION) -> dict[str, Any]:
    schema = json.loads(_schema_path(version).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return schema


def _error(path: str, message: str) -> dict[str, str]:
    return {"path": path, "message": message}


def _spec_version(spec: Any) -> str:
    """The schema version a spec declares, defaulting to the M0 version.

    An unparseable/missing declaration falls back to 0.1.0 so the M0
    schema produces its usual required/const violations (all errors in
    one pass, matching M0 behavior for malformed input).
    """
    if isinstance(spec, dict):
        version = spec.get("spec_version")
        if isinstance(version, str) and version in SUPPORTED_VERSIONS:
            return version
    return SPEC_VERSION


def _version_errors(spec: Any) -> list[dict[str, str]]:
    if not isinstance(spec, dict):
        return []
    version = spec.get("spec_version")
    if isinstance(version, str) and version not in SUPPORTED_VERSIONS:
        return [
            _error(
                "$.spec_version",
                f"spec_version {version!r} is not supported; supported versions: "
                + ", ".join(SUPPORTED_VERSIONS),
            )
        ]
    return []


def _schema_errors(spec: Any) -> list[dict[str, str]]:
    validator = Draft202012Validator(load_schema(_spec_version(spec)))
    errors = []
    for err in sorted(validator.iter_errors(spec), key=lambda e: list(map(str, e.absolute_path))):
        message = err.message
        if err.context:
            closest = best_match(err.context)
            if closest is not None:
                message = f"{err.message}; closest failing branch: {closest.message}"
        errors.append(_error(err.json_path, message))
    return errors


def _reserved_key_errors(spec: Any) -> list[dict[str, str]]:
    if not isinstance(spec, dict):
        return []
    version = _spec_version(spec)
    return [
        _error(
            f"$.{key}",
            f"'{key}' is reserved for a later M1+ schema version and not supported in spec_version {version}",
        )
        for key in RESERVED_KEYS
        if key in spec
    ]


def _semantic_errors(spec: Any) -> list[dict[str, str]]:
    """Cross-field rules the schema cannot express.

    Defensive isinstance guards keep this pass useful even when the schema
    pass already failed — all violations must surface in one run.
    """
    if not isinstance(spec, dict):
        return []
    errors = []

    names: list[str] = []
    materials = spec.get("materials")
    if isinstance(materials, list):
        names = [m["name"] for m in materials if isinstance(m, dict) and isinstance(m.get("name"), str)]
        seen: set[str] = set()
        duplicates: set[str] = set()
        for name in names:
            if name in seen:
                duplicates.add(name)
            seen.add(name)
        for name in sorted(duplicates):
            errors.append(_error("$.materials", f"duplicate material name '{name}'; material names must be unique"))

    defined = set(names)
    parts = spec.get("parts")
    if isinstance(parts, dict):
        for part, ref in parts.items():
            if isinstance(ref, str) and ref not in defined:
                errors.append(
                    _error(f"$.parts.{part}", f"part '{part}' references material '{ref}' which is not defined in materials")
                )
    features = spec.get("features")
    if isinstance(features, list):
        for i, feature in enumerate(features):
            if isinstance(feature, dict):
                ref = feature.get("material")
                if isinstance(ref, str) and ref not in defined:
                    errors.append(
                        _error(
                            f"$.features[{i}].material",
                            f"feature references material '{ref}' which is not defined in materials",
                        )
                    )
    return errors


def validate_spec_data(spec: Any) -> list[dict[str, str]]:
    """Return every violation found in the parsed spec (empty list = valid)."""
    return (
        _version_errors(spec)
        + _reserved_key_errors(spec)
        + _schema_errors(spec)
        + _semantic_errors(spec)
    )


def validate_spec_file(path: str | Path) -> dict[str, Any]:
    """Validate a spec file; returns {"status": "valid"} or {"status": "invalid", "errors": [...]}."""
    raw = Path(path).read_bytes()
    try:
        spec = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"status": "invalid", "errors": [_error("$", f"not parseable as UTF-8 JSON: {exc}")]}
    errors = validate_spec_data(spec)
    if errors:
        return {"status": "invalid", "errors": errors}
    return {"status": "valid"}
