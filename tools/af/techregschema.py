"""Generate the technology-registry JSON Schema FROM the code.

THE PROBLEM THIS SOLVES, stated by the lane that hit it. AF-F1 Lane C
delivered `factory/techreg.py` with its whole vocabulary as module
constants -- CLASSIFICATIONS, LICENCE_STATUSES, ADOPTION_LADDER,
CONTAMINATION_RISKS, COMMERCIAL_USE_VALUES -- and then wrote, in
`open_for_the_lead`:

    "The brief says the schema is Lead-authored in schema/, but no such
    file exists at base ae5665f and schema/ is forbidden to this lane.
    The vocabulary currently lives in factory/techreg.py and two sources
    of truth will drift the moment the registry is authored."

That is the correct warning, and hand-writing the schema would have
walked straight into it. An enum written down twice is an enum that
disagrees with itself on some future Tuesday, and the failure is silent:
the schema accepts a value the code refuses, or the code accepts a value
the schema refuses, and which one a caller hits depends on which
validator ran.

THE DERIVATION PATH IS ONE-WAY AND CHECKED. `factory/techreg.py` is
authoritative. This module reads its constants and emits the schema.
`schema/af-technology-registry-1.schema.json` is a GENERATED artifact,
committed so that consumers outside Python can use it, and
`tests/unit/test_techreg_schema.py` asserts the committed bytes equal
what this generator produces right now. Change a constant without
regenerating and that test fails, naming the drift.

WHY COMMIT A GENERATED FILE AT ALL. Because a JSON Schema that only
exists when Python runs is not usable by a JSON Schema validator, and
`schema/` is how every other contract in this repository is published.
The test is what keeps the committed copy honest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory import techreg                                # noqa: E402

SCHEMA_PATH = REPO_ROOT / "schema" / "af-technology-registry-1.schema.json"

SCHEMA_ID = ("https://vrchat-avatar-factory.local/schema/"
             "af-technology-registry-1.schema.json")


def _licence_block(title: str, description: str) -> dict:
    """One licence block. `status` is the enum that drives enforcement."""
    return {
        "type": "object",
        "title": title,
        "description": description,
        "required": list(techreg.LICENCE_BLOCK_REQUIRED_FIELDS),
        "properties": {
            "license": {
                "type": ["string", "null"],
                "description": "SPDX identifier where one exists, or the "
                               "vendor's own name for the licence.",
            },
            "status": {
                "enum": list(techreg.LICENCE_STATUSES),
                "description": "Derived from factory.techreg.LICENCE_STATUSES. "
                               f"{', '.join(techreg.UNCLEAR_STATUSES)} cap "
                               f"adoption_status at "
                               f"{techreg.ADOPTION_CAP_WHEN_UNCLEAR} and force "
                               f"canonical_output_dependency false.",
            },
            "reviewed_by": {
                "type": "string",
                "description": "Who read it. A blank is not a review.",
            },
            "retrieved_utc": {
                "type": "string",
                "description": "ISO-8601 UTC instant the source was read.",
            },
            "evidence_url": {
                "type": ["string", "null"],
                "description": "The primary source. Pointing a model or "
                               "dataset block at a repository's top-level "
                               "LICENSE/COPYING file is refused: a project "
                               "licence never covers derived weights or data.",
            },
            "evidence_path": {
                "type": ["string", "null"],
                "description": "A primary source read from disk rather than "
                               "the web -- e.g. the licence text shipped "
                               "inside a pinned build, which is stronger "
                               "evidence about THAT build than the vendor's "
                               "website. VERIFIED_PRIMARY_SOURCE requires "
                               "this or evidence_url. Checked with the same "
                               "suspicion as a URL on model and dataset "
                               "blocks.",
            },
            "component": {
                "type": "string",
                "description": "Only on dependency_licenses entries: the "
                               "named component this licence covers. "
                               "'a dependency' is not identifiable.",
            },
            "note": {"type": "string"},
        },
    }


def build_schema() -> dict:
    """The schema, derived entirely from factory.techreg constants."""
    record = {
        "type": "object",
        "required": list(techreg.REQUIRED_RECORD_FIELDS),
        "properties": {
            "technology_id": {
                "type": "string",
                "pattern": techreg.TECHNOLOGY_ID_RE.pattern,
                "description": "Optional in the mapping form; when present it "
                               "must equal the key it is filed under.",
            },
            "name": {"type": "string"},
            "source_url": {"type": "string"},
            "pinned_version": {
                "type": ["string", "null"],
                "description": "Commit, tag or version this record is about. "
                               "null means the technology is not pinned, "
                               "which is itself a fact a reviewer needs.",
            },
            "classification": {
                "enum": list(techreg.CLASSIFICATIONS),
                "description": "Derived from factory.techreg.CLASSIFICATIONS. "
                               f"Only {', '.join(techreg.SHIPPING_CLASSIFICATIONS)} "
                               f"travels inside an avatar; "
                               f"{', '.join(techreg.NEVER_CANONICAL_CLASSIFICATIONS)} "
                               f"can never be a canonical output dependency.",
            },
            "code_license": _licence_block(
                "Code licence",
                "The licence of the software itself."),
            "model_license": _licence_block(
                "Model licence",
                "The licence of trained weights. A repository's top-level "
                "licence never satisfies this block."),
            "dataset_license": _licence_block(
                "Dataset licence",
                "The licence of training or reference data. A repository's "
                "top-level licence never satisfies this block."),
            "dependency_licenses": {
                "type": "array",
                "description": "Empty means 'checked, none' -- a different "
                               "claim from absent. Each entry names the "
                               "component it covers.",
                "items": _licence_block(
                    "Dependency licence",
                    "One named dependency's licence."),
            },
            "commercial_use": {
                "enum": list(techreg.COMMERCIAL_USE_VALUES),
                "description": "Derived from "
                               "factory.techreg.COMMERCIAL_USE_VALUES.",
            },
            "redistributed_by_us": {
                "type": ["boolean", "null"],
                "description": "Whether WE hand this to a buyer. A "
                               "PLATFORM_REQUIRED_COMPONENT must assert "
                               "false: that is the ground on which it "
                               "escapes the canonical clearance and "
                               "vendor-pin rules, and an exemption nobody "
                               "asserted is a hole. Distinct from "
                               "`redistribution`, which is prose about "
                               "what the licence permits.",
            },
            "redistribution": {"type": ["string", "null"]},
            "attribution": {"type": ["string", "null"]},
            "contamination_risk": {
                "enum": list(techreg.CONTAMINATION_RISKS),
                "description": "Derived from "
                               "factory.techreg.CONTAMINATION_RISKS. "
                               f"{', '.join(techreg.CONTAMINATION_BLOCKS_CANONICAL)} "
                               f"block canonical output dependency.",
            },
            "supported_os": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "role_in_factory": {"type": "string"},
            "canonical_output_dependency": {
                "type": "boolean",
                "description": "Whether canonical output depends on this. A "
                               "boolean, because a truthy string is not a "
                               "decision.",
            },
            "adoption_status": {
                "enum": list(techreg.ADOPTION_STATUSES),
                "description": "Derived from "
                               "factory.techreg.ADOPTION_STATUSES. The ladder "
                               f"is {' < '.join(techreg.ADOPTION_LADDER)}; "
                               "REJECTED is terminal and off the ladder.",
            },
            "evidence": {
                "type": "array",
                "description": "Records supporting the claims above, e.g. "
                               f"{techreg.EVIDENCE_VENDOR_PIN} or "
                               f"{techreg.EVIDENCE_COMMERCIAL_GRANT}.",
                "items": {
                    "type": "object",
                    "required": ["kind"],
                    "properties": {
                        "kind": {"type": "string"},
                        "where": {"type": "string"},
                        "detail": {"type": "string"},
                        "retrieved_utc": {"type": "string"},
                    },
                },
            },
            "last_license_review": {
                "type": "string",
                "description": "ISO-8601 date or timestamp. There is "
                               "deliberately NO maximum age here: a staleness "
                               "horizon is a policy value nobody has measured, "
                               "and inventing one is the failure this "
                               "repository keeps refusing. Re-review is "
                               "triggered by change, and required again at "
                               "commercial release certification.",
            },
            "notes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Prose. Checked for stale licence claims: a "
                               "note naming a licence family the record does "
                               "not carry is refused unless it is written as "
                               "history.",
            },
        },
    }

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "AF technology registry",
        "description": (
            "GENERATED FILE -- do not hand-edit. Produced by "
            "tools/af/techregschema.py from the constants in "
            "factory/techreg.py, which is the single authoritative source "
            "for every vocabulary below. tests/unit/test_techreg_schema.py "
            "asserts the committed bytes equal what the generator emits, so "
            "a constant changed without regenerating fails loudly instead of "
            "drifting silently."),
        "type": "object",
        "required": ["schema_version", "technologies"],
        "properties": {
            "schema_version": {"const": techreg.SCHEMA_VERSION},
            "technologies": {
                "description": "Mapping form (id -> record) or array form. "
                               "Both are accepted because the registry file "
                               "is Lead-authored and this schema must not "
                               "dictate which shape the Lead picked.",
                "oneOf": [
                    {
                        "type": "object",
                        "propertyNames": {
                            "pattern": techreg.TECHNOLOGY_ID_RE.pattern},
                        "additionalProperties": record,
                    },
                    {"type": "array", "items": record},
                ],
            },
        },
    }


def render(schema: dict | None = None) -> str:
    """The exact bytes the committed file must contain (LF, trailing NL)."""
    return json.dumps(schema if schema is not None else build_schema(),
                      indent=2, sort_keys=False) + "\n"


def write(path: Path = SCHEMA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render())
    return path


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--check":
        if not SCHEMA_PATH.is_file():
            print(f"MISSING: {SCHEMA_PATH}")
            return 1
        current = SCHEMA_PATH.read_text(encoding="utf-8")
        if current != render():
            print(f"DRIFTED: {SCHEMA_PATH} differs from the generator output")
            return 1
        print(f"CURRENT: {SCHEMA_PATH}")
        return 0
    path = write()
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
