# factory/preserve/publish.py
"""publish_component: evidence-bound rows, or a typed refusal (spec 9).

A publication refuses any draft face (DRAFT_IN_CANDIDATE), any unresolved
face (VISIBILITY_UNRESOLVED), a failed vertex-writer census (CENSUS_FAILED)
and, for a canonical publication, absent certification fixtures
(CERTIFICATION_FIXTURES_ABSENT). Every technical row is built through
`receipts.row` from a sealed evidence file under the staging root, so a
missing, unsealed or refusing evidence file is RECEIPT_ROW_WITHOUT_EVIDENCE:
the status is read off the evidence, never supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from factory.components import catalog
from factory.fidelity import sealed
from factory.preserve import certfixtures, receipts
from factory.preserve.drafts import DRAFT
from factory.preserve.refusals import refuse

INSTRUMENTS = {"bind_source": "preserve.source", "inspect_source": "preserve.exterior",
               "map_construction": "preserve.coverage", "rest_form": "preserve.fidelity",
               "functional_surface": "preserve.drafts", "topology_interface": "preserve.ownership",
               "uv_bake": "preserve.hits", "rig_weights": "preserve.skinning", "motion": "preserve.motion",
               "matched_review": "preserve.visualgate"}


@dataclass(frozen=True, slots=True)
class Publication:
    candidate_sha256: str
    technical: dict
    evidence_digests: dict
    canonical: bool
    digest: str


def publish_component(*, candidate_sha256: str, staging: Path, classification, fidelity, visual, census,
                      certification_manifests, canonical: bool, evidence_paths: dict,
                      repo_root: Path = Path(".")) -> Publication:
    classes = np.asarray(classification.face_class).astype(str)
    if (classes == DRAFT).any():
        refuse("DRAFT_IN_CANDIDATE", f"{int((classes == DRAFT).sum())} draft face(s) remain; a draft cannot publish",
               faces=np.flatnonzero(classes == DRAFT).tolist()[:200])
    if (classes == "UNRESOLVED").any():
        refuse("VISIBILITY_UNRESOLVED", f"{int((classes == 'UNRESOLVED').sum())} face(s) are unresolved",
               faces=np.flatnonzero(classes == "UNRESOLVED").tolist()[:200])
    if not getattr(census, "ok", False):
        refuse("CENSUS_FAILED", "the vertex-writer census did not pass",
               findings=[getattr(f, "__dict__", f) for f in getattr(census, "findings", ())][:20])
    if canonical:
        certfixtures.require_all(certification_manifests or [], repo_root)
    technical, digests = {}, {}
    for stage in catalog.TECHNICAL_STAGES:
        instrument = INSTRUMENTS.get(stage)
        if instrument is None:
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: no instrument is declared for this stage", stage=stage)
        rel = (evidence_paths or {}).get(stage)
        if rel is None:
            refuse("RECEIPT_ROW_WITHOUT_EVIDENCE", f"{stage}: no evidence path was supplied", stage=stage)
        row = receipts.row(stage, instrument, rel, Path(staging))
        technical[stage] = row
        digests[stage] = row["evidence_sha256"]
    digest = sealed.digest_of({"schema": "af-preserve-publication/1", "candidate_sha256": candidate_sha256,
                               "evidence_digests": digests, "canonical": canonical,
                               "fidelity_digest": getattr(fidelity, "digest", None),
                               "visual_digest": getattr(visual, "digest", None)})
    return Publication(candidate_sha256, technical, digests, canonical, digest)
