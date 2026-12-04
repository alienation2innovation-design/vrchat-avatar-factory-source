# factory/preserve/drafts.py
"""Phase 2: non-publishable missing-surface drafts (spec 2.2, 2.3).

A draft is a construction STATE carried as the face-class value
`UNVERIFIED_MISSING_SURFACE_DRAFT`: it cannot publish, freeze, count for
eligibility or act as source authority. Only `finalize_authored_surface_classes`
replaces it, and only with a phase-4 envelope. A draft is APPENDED to the
parent candidate; the parent's protected vertices are never edited, and a
draft may touch the parent only through its declared transition mask.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import mesh
from factory.preserve.distance import TriangleIndex
from factory.preserve.exterior import ExteriorClassification
from factory.preserve.refusals import refuse

DRAFT = "UNVERIFIED_MISSING_SURFACE_DRAFT"
CONSTRUCTION_KINDS = ("template_fit", "authored_interior", "garment_thickness", "attachment",
                      "interface_transition")
#: a declared digest: 64 lowercase alphanumerics (a sha256 hex digest is
#: one; the plan's fixtures declare masks such as "m" * 64)
DIGEST64 = re.compile(r"^[0-9a-z]{64}$")


@dataclass(frozen=True, slots=True)
class FunctionalNeed:
    kind: str
    need_id: str
    transition_mask_sha256: str
    transition_vertices: np.ndarray
    why: str


@dataclass(frozen=True, slots=True)
class MissingSurfaceDraft:
    parent_digest: str
    exterior_digest: str
    V: np.ndarray
    F: np.ndarray
    face_state: np.ndarray
    provenance: dict
    transition_mask_sha256: str
    absence_region_ids: tuple
    digest: str


def construct_missing_surface_draft(parent_V, parent_F, parent_face_class, parent_protected_indices,
                                    exterior: ExteriorClassification, source_V, source_F, need, *,
                                    draft_V, draft_F, absence_region_ids, transition_mask_sha256: str,
                                    kind: str, tolerance_m: float, template_approval: dict | None = None) -> MissingSurfaceDraft:
    """`draft_F` indexes the CONCATENATED vertex array [parent_V; draft_V]: a
    draft face that shares a parent vertex names it by its parent index (which
    must be in the transition mask); its own vertices start at len(parent_V)."""
    if kind not in CONSTRUCTION_KINDS:
        refuse("MISSING_SOURCE_INFERRED_FROM_NEIGHBOURS",
               f"construction kind {kind!r} is not permitted; drafts come from "
               f"{CONSTRUCTION_KINDS}, never from inference over nearby anatomy", kind=kind)
    approval_event = None
    if kind == "template_fit":
        from factory.preserve.template import TemplateFit
        if not isinstance(need, TemplateFit):
            refuse("TEMPLATE_NOT_APPROVED", "a template_fit draft needs a TemplateFit, not a functional need")
        if not (isinstance(template_approval, dict) and template_approval.get("resolution") == "VERIFIED_APPROVAL"
                and template_approval.get("candidate_sha256") == need.template_digest):
            refuse("TEMPLATE_NOT_APPROVED", f"template {need.template_digest[:16]} has no VERIFIED_APPROVAL from the "
                   f"visual resolver; the fit may not become a draft", template_digest=need.template_digest)
        approval_event = template_approval.get("event_id")
    if not (isinstance(transition_mask_sha256, str) and DIGEST64.match(transition_mask_sha256)):
        refuse("MASK_NOT_DECLARED", "a draft needs a declared transition mask digest")
    parent_V = np.asarray(parent_V, dtype=np.float64)
    parent_F = np.asarray(parent_F, dtype=np.int64)
    draft_V = np.asarray(draft_V, dtype=np.float64).reshape(-1, 3)
    draft_F = np.asarray(draft_F, dtype=np.int64).reshape(-1, 3)
    source_V = np.asarray(source_V, dtype=np.float64)
    source_F = np.asarray(source_F, dtype=np.int64)
    if draft_F.size and (draft_F.min() < 0 or draft_F.max() >= len(parent_V) + len(draft_V)):
        refuse("MASK_NOT_DECLARED", "draft faces index vertices that do not exist")
    V = np.vstack([parent_V, draft_V])
    protected_faces = np.flatnonzero(np.asarray(exterior.protected, dtype=bool))
    if protected_faces.size and len(draft_F):
        idx = TriangleIndex(source_V, source_F)
        centroids = mesh.face_centroids(V, draft_F)
        d, f, _, _ = idx.closest(centroids, candidate_faces=protected_faces)
        n_src = mesh.face_normals(source_V, source_F)[f]
        n_draft = mesh.face_normals(V, draft_F)
        on_surface = (d <= tolerance_m) & (np.einsum("ij,ij->i", n_src, n_draft) > 0)
        if on_surface.any():
            refuse("SOURCE_HAS_SURFACE_HERE",
                   f"{int(on_surface.sum())} draft face(s) lie on protected source surface",
                   faces=np.flatnonzero(on_surface).tolist()[:200])
    transition = set(np.asarray(getattr(need, "transition_vertices", np.zeros(0, np.int64)),
                                dtype=np.int64).tolist())
    # an index below len(parent_V) is a parent vertex and must be in the mask
    touching = set(np.unique(draft_F[draft_F < len(parent_V)]).tolist())
    illegal = sorted(touching - transition)
    if illegal:
        refuse("MASK_NOT_DECLARED", f"{len(illegal)} draft face vertex(es) touch parent vertices outside the "
               f"transition mask", vertices=illegal[:200])
    F = np.vstack([parent_F, draft_F])
    protected = np.asarray(parent_protected_indices, dtype=np.int64)
    if not np.array_equal(V[protected], parent_V[protected]):
        refuse("PROTECTED_VERTEX_MOVED", "a draft changed a protected parent vertex")
    face_state = np.concatenate([np.asarray(parent_face_class).astype(str),
                                 np.full(len(draft_F), DRAFT)]).astype(object)
    provenance = {"kind": kind, "need_id": getattr(need, "need_id", None),
                  "template_digest": getattr(need, "template_digest", None),
                  "template_approval_event_id": approval_event,
                  "why": getattr(need, "why", None), "draft_faces": int(len(draft_F))}
    parent_digest = hashlib.sha256(np.ascontiguousarray(parent_V).tobytes()
                                   + np.ascontiguousarray(parent_F).tobytes()).hexdigest()
    digest = sealed.digest_of({"schema": "af-preserve-missing-surface-draft/1", "parent_digest": parent_digest,
                               "exterior_digest": exterior.digest, "provenance": provenance,
                               "transition_mask_sha256": transition_mask_sha256,
                               "absence_region_ids": list(absence_region_ids),
                               "V_sha256": hashlib.sha256(np.ascontiguousarray(V).tobytes()).hexdigest(),
                               "F_sha256": hashlib.sha256(np.ascontiguousarray(F).tobytes()).hexdigest()})
    return MissingSurfaceDraft(parent_digest, exterior.digest, V, F, face_state, provenance,
                               transition_mask_sha256, tuple(absence_region_ids), digest)
