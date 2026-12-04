# factory/preserve/finalize.py
"""Phase 4 promotion of draft faces; protection is never withdrawn (spec 2.3).

Only a `VisibilityEnvelope` (the exact rigged candidate posed through a
declaration Gary reviewed) may replace `UNVERIFIED_MISSING_SURFACE_DRAFT`:
covered -> OCCLUDED_RECONSTRUCTION, visible -> VISIBLE_MISSING_SOURCE_AUTHORED
(flagged for Gary's scoped approval; it never claims source fidelity). A
provisional record grants nothing, an unresolved state blocks, and an
inspection digest is not an input -- the signature has no parameter for it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve.coverage import FINAL_VISIBLE, UNRESOLVED, VisibilityEnvelope
from factory.preserve.drafts import DRAFT, MissingSurfaceDraft
from factory.preserve.refusals import refuse

CLASSES = ("VISIBLE_SOURCE_PRESERVED", "VISIBLE_SOURCE_PROJECTED", "OCCLUDED_RECONSTRUCTION",
           "VISIBLE_MISSING_SOURCE_AUTHORED", "FUNCTIONAL_SURFACE_AUTHORED", "INTERFACE_TRANSITION",
           "UNRESOLVED")


@dataclass(frozen=True, slots=True)
class SurfaceClassification:
    candidate_sha256: str
    exterior_digest: str
    product_states_sha256: str
    states_review_event_id: str
    envelope_digest: str
    face_class: np.ndarray
    owner_domain: np.ndarray
    needs_gary_scoped_approval: np.ndarray
    classifier_version: str
    digest: str


def finalize_authored_surface_classes(exterior, draft: MissingSurfaceDraft, envelope, product_states_sha256: str,
                                      *, owner_domain, classifier_version: str = "1") -> SurfaceClassification:
    if not isinstance(envelope, VisibilityEnvelope):
        refuse("PROVISIONAL_USED_AS_FINAL", f"{type(envelope).__name__} is not a phase-4 visibility "
               f"envelope; a provisional check grants no classification")
    if envelope.product_states_sha256 != product_states_sha256:
        refuse("VISIBILITY_UNRESOLVED", "the envelope was computed for another product-state declaration")
    face_state = np.asarray(draft.face_state).astype(str)
    per = np.asarray(envelope.per_face).astype(str)
    if per.shape != face_state.shape:
        refuse("VISIBILITY_UNRESOLVED", "envelope and draft disagree in face count")
    draft_faces = np.flatnonzero(face_state == DRAFT)
    unresolved = draft_faces[per[draft_faces] == UNRESOLVED]
    if unresolved.size:
        refuse("VISIBILITY_UNRESOLVED", f"{unresolved.size} draft face(s) have an unevaluated product state",
               faces=unresolved.tolist()[:200], states_unresolved=list(envelope.states_unresolved))
    face_class = face_state.copy().astype(object)
    face_class[draft_faces] = np.where(per[draft_faces] == FINAL_VISIBLE,
                                       "VISIBLE_MISSING_SOURCE_AUTHORED", "OCCLUDED_RECONSTRUCTION")
    flagged = np.flatnonzero(face_class == "VISIBLE_MISSING_SOURCE_AUTHORED")
    owner = np.asarray(owner_domain, dtype=np.int64)
    digest = sealed.digest_of({"schema": "af-preserve-surface-classification/1",
                               "candidate_sha256": envelope.candidate_sha256, "exterior_digest": exterior.digest,
                               "product_states_sha256": product_states_sha256,
                               "states_review_event_id": envelope.states_review_event_id,
                               "envelope_digest": envelope.digest,
                               "face_class_sha256": hashlib.sha256("|".join(face_class.tolist()).encode()).hexdigest(),
                               "owner_sha256": hashlib.sha256(np.ascontiguousarray(owner).tobytes()).hexdigest(),
                               "classifier_version": classifier_version})
    return SurfaceClassification(envelope.candidate_sha256, exterior.digest, product_states_sha256,
                                 envelope.states_review_event_id, envelope.digest, face_class, owner, flagged,
                                 classifier_version, digest)
