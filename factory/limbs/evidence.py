"""An evidence record whose three verdicts cannot be derived from each other.

THREE QUESTIONS, THREE SOURCES OF TRUTH:

  execution_certification  -- did the tools RUN to completion? Source:
                              exit codes and the logs/artefacts they
                              wrote. A green exit says nothing about the
                              skin.
  deformation_verification -- did the EXACT candidate deform as measured
                              in the runtime? Source: a `runtime.verify`
                              verdict and/or a section census ratio set
                              against rest, bound to a candidate sha256.
                              INVALID there is INVALID here.
  visual_acceptance        -- does it LOOK right? Source: a HUMAN verdict
                              record with the candidate's sha256 in it.
                              Nothing in this package can produce one;
                              absent, it is PENDING.

CLAUDE.md records the collapse of these into one: a Gary/PASS copied
into both VERSION and FROZEN by a freeze tool's default, so that "two
sources" were one; and a board that read "finished" because nothing was
WITHHELD. So `build()` REFUSES two status lines that cite the same
source-of-truth kind, refuses a visual acceptance that names no human,
and never fills one line from another.

Files are cited by sha256 (`file_record`). A record that names a file
without its hash names nothing durable.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "af-limb-evidence/1"

EXECUTION = "execution_certification"
DEFORMATION = "deformation_verification"
VISUAL = "visual_acceptance"

#: Source-of-truth kinds. Each status line must cite exactly one and no
#: two lines may cite the same one.
SOURCE_EXIT_CODE = "tool_exit_codes_and_artifacts"
SOURCE_RUNTIME_MEASUREMENT = "runtime_or_census_measurement"
SOURCE_HUMAN_VERDICT = "human_verdict_record"

REQUIRED_SOURCE = {EXECUTION: SOURCE_EXIT_CODE,
                   DEFORMATION: SOURCE_RUNTIME_MEASUREMENT,
                   VISUAL: SOURCE_HUMAN_VERDICT}

PASS = "PASS"
FAIL = "FAIL"
INVALID = "INVALID"
PENDING = "PENDING"


class EvidenceError(ValueError):
    pass


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_record(path) -> dict:
    p = Path(path)
    return {"path": p.as_posix(), "sha256": sha256_file(p),
            "bytes": p.stat().st_size}


@dataclass(frozen=True)
class StatusLine:
    name: str
    status: str
    source_kind: str
    source: dict = field(default_factory=dict)
    note: str = ""

    def to_json(self) -> dict:
        return {"status": self.status, "source_kind": self.source_kind,
                "source": self.source, "note": self.note}


def execution_from_exit(exit_code: int, artifacts=(), note: str = "") -> StatusLine:
    """PASS iff exit code 0 AND every named artefact exists (hashed here).

    An exit code of 0 with a missing artefact is a swallowed failure --
    a pipeline that reported the wrong stage's status -- and is FAIL.
    """
    recs, missing = [], []
    for a in artifacts:
        p = Path(a)
        if p.is_file():
            recs.append(file_record(p))
        else:
            missing.append(p.as_posix())
    status = PASS if (int(exit_code) == 0 and not missing) else FAIL
    return StatusLine(EXECUTION, status, SOURCE_EXIT_CODE,
                      {"exit_code": int(exit_code), "artifacts": recs,
                       "missing_artifacts": missing}, note)


def deformation_from_runtime(verdict_json: dict, candidate_sha256: str,
                             census_ratio_summary: dict | None = None,
                             note: str = "") -> StatusLine:
    """Carry a `runtime.verify` verdict (its `to_json()`) into the record.

    INVALID stays INVALID. PASS is carried as PASS-of-the-detectors and
    means only that nothing the detectors look for was found; the note
    says so. `census_ratio_summary`, if given, is recorded beside it
    verbatim -- it is measurement, not a verdict.
    """
    if not candidate_sha256:
        raise EvidenceError("deformation verification must be bound to a "
                            "candidate sha256")
    status = verdict_json.get("status")
    if status not in (PASS, INVALID):
        raise EvidenceError(f"runtime verdict status {status!r} is not PASS or "
                            "INVALID")
    src = {"candidate_sha256": candidate_sha256, "runtime_verdict": verdict_json}
    if census_ratio_summary is not None:
        src["census_ratio_summary"] = census_ratio_summary
    return StatusLine(DEFORMATION, status, SOURCE_RUNTIME_MEASUREMENT, src,
                      note or ("PASS here means the runtime detectors found "
                               "nothing; it is not visual acceptance"))


def visual_from_human(verdict_record: dict | None, candidate_sha256: str) -> StatusLine:
    """PENDING unless a human verdict record names a human, a verdict and
    THIS candidate. A record for another candidate is not a verdict on
    this one and is refused, not carried."""
    if not candidate_sha256:
        raise EvidenceError("visual acceptance must be bound to a candidate sha256")
    if verdict_record is None:
        return StatusLine(VISUAL, PENDING, SOURCE_HUMAN_VERDICT,
                          {"candidate_sha256": candidate_sha256, "record": None},
                          "no human verdict recorded; nothing here can supply one")
    who = verdict_record.get("human")
    verdict = verdict_record.get("verdict")
    bound = verdict_record.get("candidate_sha256")
    if not who:
        raise EvidenceError("a visual verdict must name the human who gave it")
    if verdict not in (PASS, FAIL):
        raise EvidenceError(f"visual verdict {verdict!r} is not PASS or FAIL")
    if bound != candidate_sha256:
        raise EvidenceError(
            f"visual verdict is bound to candidate {bound!r}, not "
            f"{candidate_sha256!r}; a verdict on another candidate is not "
            "carried")
    return StatusLine(VISUAL, verdict, SOURCE_HUMAN_VERDICT,
                      {"candidate_sha256": candidate_sha256,
                       "record": dict(verdict_record)}, "")


def build(subject_files, execution: StatusLine, deformation: StatusLine,
          visual: StatusLine, produced_by: str, extra: dict | None = None) -> dict:
    """Assemble the record. Refuses mislabelled or shared sources."""
    lines = {EXECUTION: execution, DEFORMATION: deformation, VISUAL: visual}
    for name, line in lines.items():
        if line.name != name:
            raise EvidenceError(f"status line {line.name!r} passed as {name!r}")
        if line.source_kind != REQUIRED_SOURCE[name]:
            raise EvidenceError(
                f"{name} must cite {REQUIRED_SOURCE[name]!r}, not "
                f"{line.source_kind!r}")
    kinds = [l.source_kind for l in lines.values()]
    if len(set(kinds)) != 3:
        raise EvidenceError("two status lines share a source of truth")
    rec = {"schema": SCHEMA, "produced_by": produced_by,
           "subject_files": [file_record(p) for p in subject_files],
           "status_lines": {k: v.to_json() for k, v in lines.items()},
           "rule": ("each status line has its own source of truth and none "
                    "is derived from another; a missing visual verdict is "
                    "PENDING, never inferred")}
    if extra:
        rec["extra"] = dict(extra)
    return rec


def write(record: dict, path) -> str:
    """Write the record with LF newlines; return its sha256."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8",
                 newline="\n")
    return sha256_file(p)
