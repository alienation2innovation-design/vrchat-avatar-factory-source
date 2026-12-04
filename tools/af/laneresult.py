"""What ONE lane reports back, in a shape the Lead can read.

WHY THIS EXISTS, measured rather than asserted. Across the 41
`builds/_agents/*/result.json` documents lanes had already written, the
most consistent field was `deliberately_not_done` (40 of 41) and the
second was `assumptions` (39). The one thing the Lead most needs — did
this lane pass? — was split three ways across `status` (14), `outcome`
(6) and `verdict` (5), and 5 of 41 carried none of them. `task_id`
appeared in 36. `schema_version` appeared in 4.

So a Lead integrating a wave could not mechanically answer "which lanes
delivered, and what must I decide?" without reading 41 differently
shaped documents by hand. That is the "result collection" step of the
operator flow, and it was prose.

THE CONTRACT IS DERIVED FROM THAT CORPUS, NOT INVENTED. Every required
field is one lanes were already writing; the prose fields are REQUIRED
rather than dropped, because they were the most consistently written
thing there and they are what a reviewer actually reads. What changes is
that the fields now have ONE name, one shape, and a schema that says so.

A LANE APPROVES NOTHING. `approves` is required so that the claim is
explicit and checkable: `check_authority` refuses approval-claiming
language in it, reusing the rule `factory/rc1/ledger.py` already applies
to campaign records. A worker marking its own work approved is the
failure this prevents.

`tests[]` MEANS RUNS ASSERTED GREEN, AND THAT LEFT NO ROOM FOR A
MEASUREMENT. Measured 2026-09-05: `z31-visual-gates` did its work, passed
its required tests and produced every required output, and `broker
finish` refused it on three `tests[]` rows — a BASELINE taken before any
code (exit 1, pre-existing reds), a NEGATIVE CONTROL with the module
deliberately removed (exit 2, collection error, which is the point of a
negative control), and an AFTER run carrying the same pre-existing reds.
Every one of those non-zero exits was the evidence, not a failure. The
lane's only alternatives were to look red or to omit the runs, and
`tests/unit/motion/test_certify_verbs.py:40` records two F1 lanes filing
PARTIAL for the same reason.

**Omitting the run is the outcome the guard is least able to detect**, so
the answer is expressive room, never a relaxation. `measurements[]` holds
runs that are EVIDENCE rather than ASSERTIONS. The guard on `tests[]` is
untouched. A measurement must declare `expected_nonzero` and say `why` in
a field a reviewer reads, it may not claim an authority, it may not carry
a zero exit while claiming to expect a non-zero one, and — the hole that
would otherwise open — **a run naming one of the manifest's
`required_tests` may not be filed here with a non-zero exit at all**. A
lane cannot move its own required test out of the assertion column.

`schema/` IS NOT OWNABLE BY A CANDIDATE-WORKER (`af.NEVER_OWNABLE`), and
that is right: a contract schema change is release authority. So the
schema half is a PROPOSAL — `PROPOSED_MEASUREMENTS_PATCH` below, bound by
`PROPOSED_AGAINST_SCHEMA_SHA256` to the schema bytes it was written
against. This reader enforces the shape itself, so it behaves EXACTLY as
today for a document without `measurements`, and identically before and
after the patch lands. `tests/unit/af/test_lane_result_schema.py` proves
both, which is what makes applying the proposal a schema edit and
nothing else.

Pure logic, host-side, no mutation. `broker.finish` calls
`validate_result` and refuses; `wave.collect_wave` calls `classify` and
reports.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

import manifest as af

SCHEMA_VERSION = "af-lane-result/1"
SCHEMA_PATH = af.REPO_ROOT / "schema" / "af-lane-result-1.schema.json"

#: v2 ADDS; it does not replace. `af-lane-result-1.schema.json` stays on
#: disk unchanged, every v1 field is retained, and no lane record already
#: written becomes invalid. v2 requires `receipt_digest` and gains the
#: outcome `QUARANTINED_UNMEASURED`, which v1 has no word for -- which is
#: exactly why an E0 run may not be recorded in v1.
SCHEMA_VERSION_V2 = "af-lane-result/2"
SCHEMA_VERSIONS = (SCHEMA_VERSION, SCHEMA_VERSION_V2)
SCHEMA_PATHS = {
    SCHEMA_VERSION: SCHEMA_PATH,
    SCHEMA_VERSION_V2: af.REPO_ROOT / "schema" / "af-lane-result-2.schema.json",
}

#: The evidence a v2 lane files beside its result. Named here so the
#: broker and the collector agree on one set of filenames rather than
#: two that drift.
RECEIPT_BASENAME = "receipt.json"
CERTIFICATE_BASENAME = "certificate.json"

#: The filename a lane's structured report must use. A `required_outputs`
#: entry with this basename is the trigger for validation at finish.
RESULT_BASENAME = "result.json"

OUTCOMES = ("DELIVERED", "PARTIAL", "BLOCKED", "REFUSED")

#: v1's four, retained EXACTLY, plus the one v2 addition. `FAILED` is
#: deliberately absent: BLOCKED means somebody else must move first and
#: REFUSED means the lane declined on principle, and neither is "it
#: failed".
OUTCOMES_V2 = OUTCOMES + ("QUARANTINED_UNMEASURED",)

#: Runs that are EVIDENCE rather than ASSERTIONS. Optional: a document
#: without this key validates and classifies exactly as it did before the
#: key existed.
MEASUREMENTS_KEY = "measurements"

#: The exact schema fragment this reader already enforces, offered to
#: whoever holds release authority over `schema/`. Applying it is a
#: schema edit and nothing else: `test_lane_result_schema.py` proves the
#: patch adds one property and changes no other byte of the schema, and
#: that `validate_result` returns the same verdict before and after.
PROPOSED_MEASUREMENTS_PATCH = {
    "type": "array",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["command", "exit_code", "expected_nonzero", "why"],
        "properties": {
            "command": {"type": "string", "minLength": 1},
            "exit_code": {"type": "integer"},
            "expected_nonzero": {"type": "boolean"},
            "why": {
                "type": "string",
                "minLength": 20,
                "description": (
                    "Why a non-zero exit is the expected reading of this "
                    "run. A reviewer reads this field, so a lane cannot "
                    "move a genuine failure here without saying so."),
            },
            "passed": {"type": ["integer", "null"], "minimum": 0},
            "failed": {"type": ["integer", "null"], "minimum": 0},
            "skipped": {"type": ["integer", "null"], "minimum": 0},
            "note": {"type": "string"},
        },
    },
    "description": (
        "Runs recorded as EVIDENCE, not as assertions: a baseline, a "
        "negative control, a proven-red pre-existing failure. `tests[]` "
        "means runs asserted GREEN and its guard is unchanged; this array "
        "exists because a lane whose job is to MEASURE otherwise had to "
        "look red or quietly omit the run, and omitting is what the guard "
        "is least able to detect. It is not a second `tests[]`: every "
        "entry must declare `expected_nonzero` and say `why`, and "
        "laneresult refuses a run naming one of the manifest's "
        "`required_tests` here with a non-zero exit."),
}

#: The schema bytes `PROPOSED_MEASUREMENTS_PATCH` was written against. If
#: the live schema neither hashes to this NOR already carries the patch,
#: the proposal is STALE and must be re-derived rather than applied.
#:
#: RE-DERIVED 2026-09-06, from d3d1c508, after `blockers.items` gained the
#: optional `needs` and `decision_id` fields that let a lane declare a
#: blocker only Gary can clear. The guard did its job: it refused a
#: proposal written against bytes that no longer existed, and this is a
#: re-derivation rather than a bump because the two changes were checked
#: to be disjoint. Measured: applying the patch to the NEW schema adds
#: `properties.measurements` and nothing else, removes nothing, and
#: leaves `properties.blockers` byte-identical -- so the proposal means
#: exactly what it meant before and none of its proof changes.
PROPOSED_AGAINST_SCHEMA_SHA256 = (
    "fefcbc1e261e102b3c8284dc8027c72cc89491de213cb3fa7343566a18ee12bd")

#: Conformance classes for a document already on disk. LEGACY is not a
#: failure: 41 results predate this contract and none of them are being
#: rewritten. It means "the Lead must read this one by hand".
CONFORMS = "CONFORMS"
LEGACY = "LEGACY"
MALFORMED = "MALFORMED"
ABSENT = "ABSENT"

#: Borrowed verbatim in spirit from factory/rc1/ledger.py: a record may
#: state what it MEASURED; it may not state that a human approved it.
_FORBIDDEN_AUTHORITY = re.compile(
    r"gary[- _]?approved|human[- _]?approved|visually[- _]?approved"
    r"|promoted?[- _]to[- _]production|canonical[- _]write"
    r"|gate[- _]passed|ready[- _]to[- _]promote",
    re.IGNORECASE)


class LaneResultError(af.TaskManifestError):
    """A lane result that cannot be trusted. Carries `problems` so every
    violation is reported at once, the factory's standing discipline."""

    def __init__(self, message, path=None, problems=None):
        super().__init__(message)
        self.path = str(path) if path else None
        self.problems = list(problems or [])


def _error(path: str, message: str) -> dict[str, str]:
    return {"path": path, "message": message}


def document_version(doc: Any) -> str:
    """Which schema this result claims. Read, never inferred from fields.

    Inferring the version from which fields happen to be present would
    validate a v1 document that had picked up a `receipt_digest` as
    though it were v2, and pass it.
    """
    if isinstance(doc, dict):
        declared = doc.get("schema_version")
        if declared in SCHEMA_VERSIONS:
            return declared
    return SCHEMA_VERSION


def load_schema(version: str = SCHEMA_VERSION) -> dict[str, Any]:
    """Load one version's schema. A nullary call keeps its old meaning."""
    path = SCHEMA_PATHS.get(version)
    if path is None:
        raise LaneResultError(
            f"unknown lane-result schema_version {version!r}; supported: "
            + ", ".join(SCHEMA_VERSIONS))
    return json.loads(path.read_text(encoding="utf-8"))


def _schema_for(doc: Any) -> dict[str, Any]:
    """The schema this document is validated against.

    A v1 document goes through the NULLARY `load_schema()` call, which is
    the exact seam that existed before version dispatch. That is not
    incidental: `tests/unit/af/test_lane_result_schema.py` substitutes a
    zero-argument `load_schema` to prove the reader gives the same
    verdict before and after the measurements patch, and a v1 document
    must keep reaching that substitution. Dispatch is additive here in
    the same way the schema itself is.
    """
    version = document_version(doc)
    if version == SCHEMA_VERSION:
        return load_schema()
    return load_schema(version)


def _schema_errors(doc: Any) -> list[dict[str, str]]:
    validator = Draft202012Validator(_schema_for(doc))
    return [_error("$." + ".".join(str(p) for p in e.absolute_path)
                   if e.absolute_path else "$", e.message)
            for e in sorted(validator.iter_errors(doc),
                            key=lambda e: list(e.absolute_path))]


def schema_carries_measurements(schema: dict[str, Any] | None = None) -> bool:
    """Has the proposal already been applied to `schema/`?"""
    schema = load_schema() if schema is None else schema
    return MEASUREMENTS_KEY in (schema.get("properties") or {})


def proposed_schema(schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """The live schema with `PROPOSED_MEASUREMENTS_PATCH` applied. Used by
    the proof that applying it is a schema edit and nothing else — never
    to validate real traffic, which always reads the file on disk."""
    schema = load_schema() if schema is None else schema
    patched = json.loads(json.dumps(schema))
    patched.setdefault("properties", {})[MEASUREMENTS_KEY] = json.loads(
        json.dumps(PROPOSED_MEASUREMENTS_PATCH))
    return patched


def _required_test_tokens(manifest: dict[str, Any] | None) -> list[str]:
    """The manifest's required tests, in both slash forms, because a
    command string is written however the worker's shell wrote it."""
    tokens = []
    for rel in (manifest or {}).get("required_tests") or []:
        rel = str(rel).strip()
        if not rel:
            continue
        tokens.append(rel.replace("\\", "/"))
        tokens.append(rel.replace("/", "\\"))
    return tokens


def check_measurements(doc: dict[str, Any],
                       manifest: dict[str, Any] | None = None
                       ) -> list[dict[str, str]]:
    """`measurements[]` is expressive room for evidence, not a second
    `tests[]`. Absent key, empty list: no problems, and no behaviour
    change for any document written before this existed."""
    problems: list[str] = []
    rows = doc.get(MEASUREMENTS_KEY)
    if rows is None:
        return []
    if not isinstance(rows, list):
        return [_error(f"$.{MEASUREMENTS_KEY}",
                       f"{MEASUREMENTS_KEY} must be an array of runs")]

    allowed = set(PROPOSED_MEASUREMENTS_PATCH["items"]["properties"])
    required = PROPOSED_MEASUREMENTS_PATCH["items"]["required"]
    required_tests = _required_test_tokens(manifest)

    for i, row in enumerate(rows):
        at = f"$.{MEASUREMENTS_KEY}[{i}]"
        if not isinstance(row, dict):
            problems.append(_error(at, "each measurement must be an object"))
            continue
        for key in required:
            if key not in row:
                problems.append(_error(
                    f"{at}.{key}",
                    f"a measurement must declare {key!r}; without it the "
                    f"array is indistinguishable from a place to hide a "
                    f"failing run"))
        extra = sorted(set(row) - allowed)
        if extra:
            problems.append(_error(
                at, f"unknown measurement field(s) {extra}; the shape is "
                    f"fixed so a reviewer knows where to look"))

        command = str(row.get("command", ""))
        exit_code = row.get("exit_code")
        expected = row.get("expected_nonzero")
        why = str(row.get("why", ""))

        if not isinstance(exit_code, int) or isinstance(exit_code, bool):
            problems.append(_error(f"{at}.exit_code",
                                   "exit_code must be an integer"))
            exit_code = None
        if expected is not None and not isinstance(expected, bool):
            problems.append(_error(f"{at}.expected_nonzero",
                                   "expected_nonzero must be true or false"))
            expected = None

        if exit_code is not None and exit_code != 0 and expected is not True:
            problems.append(_error(
                at,
                f"{command[:80]!r} exited {exit_code} and does not declare "
                f"expected_nonzero: true. An undeclared non-zero exit is a "
                f"FAILURE, and a failure belongs in tests[] where the "
                f"DELIVERED guard can see it"))
        if exit_code == 0 and expected is True:
            problems.append(_error(
                at,
                f"{command[:80]!r} exited 0 while declaring "
                f"expected_nonzero: true; a run that passed is an "
                f"assertion and belongs in tests[]"))
        if "why" in row and len(why.strip()) < 20:
            problems.append(_error(
                f"{at}.why",
                "say why a non-zero exit is the expected reading of this "
                "run; a reviewer reads this field and one word is not it"))
        if _FORBIDDEN_AUTHORITY.search(why):
            problems.append(_error(
                f"{at}.why",
                "a measurement claims a human approval or a promotion; "
                "record what was MEASURED instead"))

        # THE HOLE THIS CLOSES. Without it a lane could take the test its
        # manifest requires, let it fail, and re-file it as evidence with
        # a plausible sentence. A required test is an ASSERTION by
        # definition; it never becomes evidence.
        if exit_code not in (None, 0) and any(
                tok in command for tok in required_tests):
            problems.append(_error(
                at,
                f"{command[:80]!r} names a required_test and exited "
                f"{exit_code}; a required test is an assertion and cannot "
                f"be filed as a measurement — report PARTIAL or BLOCKED"))
    return problems


def check_authority(doc: dict[str, Any]) -> list[dict[str, str]]:
    """A lane may report what it measured. It may not report that a
    human approved it, or that anything is ready to promote."""
    problems = []
    text = str(doc.get("approves", ""))
    if _FORBIDDEN_AUTHORITY.search(text):
        problems.append(_error(
            "$.approves",
            f"a lane result claims an authority it does not have "
            f"({text[:80]!r}). A lane produces candidates and evidence; "
            f"the visual gate is Gary, in person, outside this system"))
    for i, row in enumerate(doc.get("findings") or []):
        if isinstance(row, dict) and _FORBIDDEN_AUTHORITY.search(
                str(row.get("what", ""))):
            problems.append(_error(
                f"$.findings[{i}].what",
                "a finding claims a human approval or a promotion; "
                "record what was MEASURED instead"))
    return problems


def _semantic_errors(doc: dict[str, Any],
                     manifest: dict[str, Any] | None) -> list[dict[str, str]]:
    problems = check_authority(doc)
    problems += check_measurements(doc, manifest)

    if manifest is not None:
        if doc.get("task_id") != manifest.get("task_id"):
            problems.append(_error(
                "$.task_id",
                f"result names {doc.get('task_id')!r} but the manifest is "
                f"{manifest.get('task_id')!r}; a result filed against "
                f"another lane is a filing error, not a rename"))
        role = doc.get("role")
        if role is not None and role != manifest.get("role"):
            problems.append(_error(
                "$.role",
                f"result says role {role!r}, manifest says "
                f"{manifest.get('role')!r}"))

    # DELIVERED is the strongest claim a lane can make about itself, so
    # it is the one with prerequisites. BLOCKED/REFUSED deliberately have
    # none beyond naming the reason -- a lane that could not start must
    # still be able to file a truthful report.
    outcome = doc.get("outcome")
    if outcome == "DELIVERED":
        if not doc.get("produced"):
            problems.append(_error(
                "$.produced",
                "DELIVERED with nothing produced; use PARTIAL, BLOCKED "
                "or REFUSED, or list what was made"))
        if doc.get("blockers"):
            problems.append(_error(
                "$.blockers",
                "DELIVERED while naming blockers; a lane that is blocked "
                "reports BLOCKED or PARTIAL rather than both at once"))
    if outcome in ("BLOCKED", "REFUSED") and not doc.get("blockers"):
        problems.append(_error(
            "$.blockers",
            f"{outcome} with no blocker named; the reason is the whole "
            f"content of that outcome"))

    # An empty test list is legitimate and must not read as green, so it
    # is recorded as a stated fact rather than allowed to pass silently.
    for i, row in enumerate(doc.get("tests") or []):
        if not isinstance(row, dict):
            continue
        if row.get("exit_code") not in (None, 0) and outcome == "DELIVERED":
            problems.append(_error(
                f"$.tests[{i}]",
                f"DELIVERED while {row.get('command')!r} exited "
                f"{row.get('exit_code')}; a non-zero exit is not a pass"))
    return problems


def validate_result(doc: Any,
                    manifest: dict[str, Any] | None = None
                    ) -> list[dict[str, str]]:
    """Every violation at once. `[]` is the only pass."""
    problems = _schema_errors(doc)
    if problems:
        return problems                    # shape first; semantics need it
    return _semantic_errors(doc, manifest)


def require_valid(doc: Any, manifest: dict[str, Any] | None = None,
                  path=None) -> dict[str, Any]:
    problems = validate_result(doc, manifest)
    if problems:
        raise LaneResultError(
            f"lane result is not {SCHEMA_VERSION}", path, problems)
    return doc


def result_path(manifest: dict[str, Any],
                repo_root: Path = af.REPO_ROOT) -> Path | None:
    """The declared result document, or None if this lane does not
    promise one. Read from `required_outputs` rather than assumed, so a
    lane whose brief genuinely produces no report is not failed for it."""
    for rel in manifest.get("required_outputs") or []:
        if Path(rel).name == RESULT_BASENAME:
            return Path(repo_root) / rel
    return None


def read_result(manifest: dict[str, Any],
                repo_root: Path = af.REPO_ROOT):
    """(document, path) or (None, path/None). Never raises on bad JSON —
    the caller classifies."""
    path = result_path(manifest, repo_root)
    if path is None or not path.is_file():
        return None, path
    try:
        return json.loads(path.read_text(encoding="utf-8")), path
    except (OSError, ValueError):
        return None, path


def classify(manifest: dict[str, Any],
             repo_root: Path = af.REPO_ROOT) -> dict[str, Any]:
    """How readable is this lane's report, and what does it say?

    LEGACY is not a failure. Forty-one results predate this contract and
    none of them are being rewritten; the class exists so the Lead's
    consolidated report can say which lanes it read mechanically and
    which a human still has to open.
    """
    doc, path = read_result(manifest, repo_root)
    row: dict[str, Any] = {
        "task_id": manifest.get("task_id"),
        "result_path": str(path) if path else None,
        "conformance": ABSENT,
        "problems": [],
        "outcome": None,
        "headline": None,
        "open_for_the_lead": [],
        "blockers": [],
        "tests": [],
        # Surfaced beside `tests` rather than folded into it: a reader
        # that cannot see the two columns apart is back where it started.
        "measurements": [],
    }
    if path is None:
        row["conformance"] = ABSENT
        row["problems"] = ["this lane's required_outputs declares no "
                           f"{RESULT_BASENAME}, so it promises no report"]
        return row
    if doc is None:
        row["problems"] = ["result.json is missing or is not JSON"]
        return row

    if doc.get("schema_version") != SCHEMA_VERSION:
        row["conformance"] = LEGACY
        # Read what can be read, and say it was guessed.
        for key in ("outcome", "status", "verdict"):
            if doc.get(key):
                row["outcome"] = str(doc[key])
                break
        for key in ("headline", "the_headline"):
            if doc.get(key):
                row["headline"] = str(doc[key])
                break
        row["problems"] = [
            f"pre-contract document (schema_version "
            f"{doc.get('schema_version')!r}); the Lead reads this one by "
            f"hand"]
        return row

    problems = validate_result(doc, manifest)
    row["conformance"] = CONFORMS if not problems else MALFORMED
    row["problems"] = [f"{p['path']}: {p['message']}" for p in problems]
    row["outcome"] = doc.get("outcome")
    row["headline"] = doc.get("headline")
    row["open_for_the_lead"] = list(doc.get("open_for_the_lead") or [])
    row["blockers"] = list(doc.get("blockers") or [])
    row["tests"] = list(doc.get("tests") or [])
    row["measurements"] = list(doc.get(MEASUREMENTS_KEY) or [])
    return row
