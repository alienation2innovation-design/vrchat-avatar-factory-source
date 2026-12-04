# -*- coding: utf-8 -*-
"""Which joint stations are actually measured, DERIVED (Gary's ruling, 2026-09-24).

A reader asked `contracts/components/lord-z/foundation.json` whether the wrist
had a station, read `UNMEASURED`, and reported that the avatar has none. It
does. `contracts/components/lord-z/pre-authoring-geometry.json` -- status
BINDS, the same lineage, the same approved GLB, seven days later -- carries
both wrist rings with a station, a plane normal, a centroid and 24
digest-bound points. The older record's `UNMEASURED` was a statement about
ONE INSTRUMENT'S WINDOW: `factory/components/foundation.py` cuts horizontal
slabs, and its own refusal text says a hanging arm's horizontal sections taper
into the fingertips without a resolvable joint.

So this module is the join, and it enforces four rules the stale reader broke:

  1. an `UNMEASURED` NEVER overrides a measurement, whatever their dates;
  2. CHRONOLOGY ALONE DECIDES NOTHING -- two binding measurements of the same
     subject and lineage that disagree are AMBIGUOUS until one of them
     declares it supersedes the other;
  3. the join is over subject hash, lineage, authority, supersession and
     MEASUREMENT KIND -- not over any one of them;
  4. a SECTION or a CONNECTOR is not a PIVOT. Asking for a bend pivot and
     being handed the narrowest limb section is the substitution that put a
     bone 49-55 mm away from the elbow it was supposed to be, and this module
     refuses it rather than returning it.

`resolve_station` returns an answer or a refusal. It never returns a weaker
kind than was asked for, and it never invents one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

#: What a recorded station actually IS. The ordering is deliberate: a later
#: entry may answer a question an earlier one cannot, and never the reverse.
UNMEASURED = "UNMEASURED"
CONNECTOR = "CONNECTOR"      # where two components are joined, or a replacement seam sits
SECTION = "SECTION"          # a measured limb cross-section; a fact about the surface
PIVOT = "PIVOT"              # where the limb actually bends; a fact about motion
KINDS = (UNMEASURED, CONNECTOR, SECTION, PIVOT)

#: A kind answers a request when it IS that kind. A section does not answer a
#: pivot request by being nearby, and a connector does not answer either.
def answers(kind: str, wanted: str) -> bool:
    return kind == wanted


@dataclass
class Candidate:
    """One record's claim about one station."""
    name: str
    kind: str
    source: str
    authority: str                  # "BINDS" or anything weaker
    lineage_id: str | None = None
    subject_sha256: str | None = None
    utc: str | None = None
    supersedes: tuple = ()
    value: dict = field(default_factory=dict)

    @property
    def binding(self) -> bool:
        return self.authority == "BINDS"

    @property
    def measured(self) -> bool:
        return self.kind != UNMEASURED


@dataclass
class Answer:
    name: str
    wanted: str
    kind: str | None
    value: dict | None
    source: str | None
    refusals: list
    considered: list

    @property
    def resolved(self) -> bool:
        return self.kind is not None and not self.refusals


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def candidates_for(repo_root, name: str) -> list:
    """Every record in the tree that says anything about this station."""
    root = Path(repo_root)
    out = []

    foundation = root / "contracts/components/lord-z/foundation.json"
    doc = _load(foundation)
    if doc:
        itf = (doc.get("interfaces") or {}).get(name)
        if isinstance(itf, dict):
            st = itf.get("station") if isinstance(itf.get("station"), dict) else itf
            z = st.get("z_m") if isinstance(st, dict) else None
            # foundation's horizontal-slab method yields a HEIGHT, and when it
            # fails it says so in the value itself rather than omitting the key.
            kind = UNMEASURED if (z is None or z == UNMEASURED) else SECTION
            out.append(Candidate(
                name=name, kind=kind, source=str(foundation.relative_to(root)),
                authority=str(doc.get("status") or "ADVISORY"),
                lineage_id=doc.get("lineage_id"), subject_sha256=doc.get("subject_sha256"),
                utc=doc.get("utc") or doc.get("measured_utc"),
                value={} if kind == UNMEASURED else {"z_m": z, "confidence": (st or {}).get("confidence")}))

    pre = root / "contracts/components/lord-z/pre-authoring-geometry.json"
    doc = _load(pre)
    if doc:
        itf = (doc.get("interfaces") or {}).get(name)
        if isinstance(itf, dict) and isinstance(itf.get("loop"), dict):
            loop = itf["loop"]
            st = itf.get("station") or {}
            meas = itf.get("measurement") or {}
            out.append(Candidate(
                name=name, kind=SECTION, source=str(pre.relative_to(root)),
                authority=str(doc.get("status") or "ADVISORY"),
                lineage_id=doc.get("lineage_id"), subject_sha256=meas.get("candidate_sha256"),
                utc=meas.get("utc") or doc.get("utc"),
                supersedes=tuple(itf.get("supersedes") or ()),
                value={"station": st, "centroid_m": loop.get("centroid_m"), "normal": loop.get("normal"),
                       "perimeter_mm": loop.get("perimeter_mm"), "digest": loop.get("digest"),
                       "planarity_error_mm": loop.get("planarity_error_mm"),
                       "reconciled_into_candidate_frame": itf.get("reconciled_into_candidate_frame")}))
    return out


def resolve_station(repo_root, name: str, wanted: str = SECTION, extra=(), scan: bool = True) -> Answer:
    """The live answer for one station, or the reasons there isn't one.

    `scan=False` answers from `extra` alone, which is how a fixture states a
    record set without the live tree's own records joining in behind it.
    """
    if wanted not in KINDS:
        raise ValueError("unknown station kind %r" % (wanted,))
    cands = (list(candidates_for(repo_root, name)) if scan else []) + list(extra)
    considered = [{"source": c.source, "kind": c.kind, "authority": c.authority,
                   "lineage_id": c.lineage_id, "utc": c.utc} for c in cands]
    refusals = []
    if not cands:
        return Answer(name, wanted, None, None, None, ["no record mentions this station"], considered)

    measured = [c for c in cands if c.measured]
    if not measured:
        return Answer(name, wanted, None, None, None,
                      ["every record that mentions it records UNMEASURED"], considered)

    # RULE 1: an UNMEASURED never outranks a measurement, whatever the dates.
    binding = [c for c in measured if c.binding]
    pool = binding or measured
    if binding and len(binding) < len(measured):
        pass                                   # weaker records simply do not compete

    # RULE 4: kind first. A section cannot answer a pivot request.
    fit = [c for c in pool if answers(c.kind, wanted)]
    if not fit:
        have = sorted({c.kind for c in pool})
        return Answer(name, wanted, None, None, None,
                      ["asked for %s; the measured records are %s, and a %s is not a %s"
                       % (wanted, ", ".join(have), have[0], wanted)], considered)

    # RULE 2 and 3: among equals, chronology alone decides nothing.
    if len(fit) > 1:
        superseded = {s for c in fit for s in c.supersedes}
        live = [c for c in fit if c.source not in superseded] or fit
        if len(live) > 1:
            lineages = {c.lineage_id for c in live}
            subjects = {c.subject_sha256 for c in live if c.subject_sha256}
            if len(lineages) > 1:
                refusals.append("records disagree across lineages %s; a lineage join is required"
                                % sorted(str(x) for x in lineages))
            elif len(subjects) > 1:
                refusals.append("records measure different subjects %s; the subject hash must match"
                                % sorted(str(x) for x in subjects))
            else:
                refusals.append("%d binding records of the same subject and lineage and neither supersedes the other; "
                                "the later date does not decide it" % len(live))
            return Answer(name, wanted, None, None, None, refusals, considered)
        fit = live
    best = fit[0]
    return Answer(name, wanted, best.kind, best.value, best.source, [], considered)
