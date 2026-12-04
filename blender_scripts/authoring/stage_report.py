"""The stage report a candidate needs in order to prove what it is.

`blender_scripts/authoring/lb_unity/common.py::candidate_master` will
build a derivative from a candidate `.blend` instead of the promoted
master, but only if the candidate can identify itself. It requires a
stage report BESIDE the blend -- `named.with_suffix(".json")` -- that
declares `output.sha256`, and it re-hashes the file and compares. It
refuses to fall back to the master pointer, because "a fallback here is
exactly the silent wrong-master build".

That check has never been the problem. The problem is that almost
nothing produces what it asks for. Measured across every module in
`blender_scripts/` that calls `bpy.ops.wm.save_as_mainfile`:

    ACCEPTED                   6    the lb_correct c-stages, basis_repair
    OUTPUT_IS_A_STRING         2    palm/palmshell.py, thumb/thumbaxis.py
    HASHED_UNDER_ANOTHER_KEY   1    limb/limbjob.py
    SILENT                    23    everything else, including the module
                                    that wrote the current R14 candidate

`builds/_work/lord-beeruz/8.4.0-pc-thumb-flesh/f2-tight.blend` has no
stage report beside it, and the two evidence files its producing lane
wrote both carry `output: null`. The lane recorded the path it wrote and
never hashed what it wrote. So Critical Path E cannot start from it.

This module is what a Blender writer calls on the line after it saves.
It costs one hash of a file the process just wrote, and nobody
downstream can supply it honestly.

WHY IT REFUSES OLD FILES. Without the age interlock this module is
precisely the tool for hand-writing a report for a candidate somebody
found on disk, which is a session minting its own sanction -- the shape
`netguard` and `af-vrchat bootstrap` both refuse by construction. The
rule against doing that was written down and depended on being
remembered. Here it is mechanical.

The `output` block is deliberately the shape
`blender_scripts/authoring/lb_correct/common.py::source_record` already
emits, so the six modules that already validate keep validating and the
rest converge on one shape rather than a second one.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

#: Same chunk size as `lb_unity.common._sha256`, so a large blend is
#: streamed identically by the writer and by the reader that checks it.
_CHUNK = 1 << 22

#: A producer hashes what it saved seconds ago. Generous by two orders of
#: magnitude on purpose: this is an interlock against a category of
#: action, not a performance budget.
MAX_OUTPUT_AGE_SECONDS = 3600

CANDIDATE_ABSENT = "CANDIDATE_ABSENT"
STAGE_REPORT_ABSENT = "STAGE_REPORT_ABSENT"
STAGE_REPORT_UNREADABLE = "STAGE_REPORT_UNREADABLE"
OUTPUT_NOT_AN_OBJECT = "OUTPUT_NOT_AN_OBJECT"
OUTPUT_SHA256_ABSENT = "OUTPUT_SHA256_ABSENT"
OUTPUT_SHA256_TRUNCATED = "OUTPUT_SHA256_TRUNCATED"
OUTPUT_SHA256_MISMATCH = "OUTPUT_SHA256_MISMATCH"

_HEX = re.compile(r"^[0-9a-fA-F]+$")


def sha256_of(path) -> str:
    """The full 64-character digest. There is no short form of this."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_report_path(blend) -> Path:
    """Where the export path looks. Beside the blend, same stem."""
    return Path(blend).with_suffix(".json")


def output_record(blend) -> dict:
    """The `output` block, in the shape the export path reads."""
    blend = Path(blend)
    return {"path": str(blend),
            "sha256": sha256_of(blend),
            "bytes": blend.stat().st_size}


def write_stage_report(blend, stage: str, extra: dict | None = None) -> Path:
    """Hash what was just written, beside what was just written."""
    blend = Path(blend)
    if not blend.is_file():
        raise SystemExit(
            f"write_stage_report called for {blend}, which is not on "
            f"disk. A stage report is a hash of a file that exists; "
            f"there is nothing to vouch for.")
    age = time.time() - blend.stat().st_mtime
    if age > MAX_OUTPUT_AGE_SECONDS:
        raise SystemExit(
            f"REFUSED: {blend.name} was last written {age / 3600.0:.1f} "
            f"hours ago. A stage report is the PRODUCER hashing what it "
            f"just saved. Writing one now would vouch for a candidate "
            f"this process did not produce. Re-run the stage that makes "
            f"the file; do not describe a file you found.")
    report = dict(extra or {})
    report["stage"] = stage
    report["output"] = output_record(blend)
    target = stage_report_path(blend)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return target


def verify_candidate(blend) -> list[str]:
    """Every reason this candidate cannot vouch for itself.

    Empty means `candidate_master()` will accept it. Strictly no wider
    than that check: every code corresponds to a refusal it already
    makes. The one addition is that TRUNCATED is named separately from
    MISMATCH, because the export path's own message prints twelve
    characters of each side and therefore renders a sixteen-character
    prefix as the same twelve characters on both sides of the word
    "but".
    """
    blend = Path(blend)
    if not blend.is_file():
        return [CANDIDATE_ABSENT]

    report_path = stage_report_path(blend)
    if not report_path.is_file():
        return [STAGE_REPORT_ABSENT]

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [STAGE_REPORT_UNREADABLE]

    output = report.get("output")
    if output is None:
        return [OUTPUT_SHA256_ABSENT]
    if not isinstance(output, dict):
        return [OUTPUT_NOT_AN_OBJECT]

    declared = str(output.get("sha256") or "")
    if not declared:
        return [OUTPUT_SHA256_ABSENT]

    actual = sha256_of(blend)
    if declared == actual:
        return []
    if (len(declared) < 64 and _HEX.fullmatch(declared)
            and actual.startswith(declared.lower())):
        return [OUTPUT_SHA256_TRUNCATED]
    return [OUTPUT_SHA256_MISMATCH]
