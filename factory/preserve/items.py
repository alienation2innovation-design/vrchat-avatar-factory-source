# factory/preserve/items.py
"""Fused items inside a host carrier (spec 4.5, Amendment 4).

A necklace strand or trim fused into the source exterior is remeshed with
the sheet it is fused to; its gold/item class travels as PROVENANCE: every
candidate vertex's semantic class is READ from the source face its
correspondence names, never assigned. These functions make that provenance
checkable and make losing it, or dropping the item, a typed refusal. The
atomic replacement transaction (Plan 3 Task 9) locates the fused
representation with `fused_item_faces`.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import distance, mesh
from factory.preserve.refusals import refuse


def candidate_semantic(state, partition) -> np.ndarray:
    """Per candidate vertex: the semantic class of the source face its
    origin correspondence names (-1 where the source face is unresolved)."""
    return np.asarray(partition.semantic_class, dtype=np.int64)[np.asarray(state.origin_face, dtype=np.int64)]


def face_semantic(F, vertex_semantic) -> np.ndarray:
    """Per candidate face: the majority semantic class of its vertices
    (ties go to the lowest index; -1 only if every vertex is unresolved)."""
    F = np.asarray(F, dtype=np.int64)
    vs = np.asarray(vertex_semantic, dtype=np.int64)[F]
    out = np.full(len(F), -1, dtype=np.int64)
    for i, row in enumerate(vs):
        row = row[row >= 0]
        if row.size:
            out[i] = int(np.bincount(row).argmax())
    return out


def fused_item_faces(F, vertex_semantic, item: int) -> np.ndarray:
    """The candidate faces that ARE the fused item: majority-item faces."""
    return np.flatnonzero(face_semantic(F, vertex_semantic) == int(item))


def provenance_intact(state, partition) -> bool:
    """A vertex born on an item face keeps that row for ever (the history is
    append-only), and every later row that moves it to another class belongs
    to an operation the state log RECORDS (a loop stitch placing it on the
    shared source loop; a bounded relaxation evening the tessellation across
    the material edge, whose effect the registration measure bounds). A row
    from an unrecorded operation is `ITEM_PROVENANCE_LOST`."""
    sem = np.asarray(partition.semantic_class, dtype=np.int64)
    rows = state.history.rows()
    if not len(rows):
        return True
    logged_ops = {int(e["op"]) for e in state.log if isinstance(e, dict) and isinstance(e.get("op"), (int, np.integer))}
    first = {}
    for r in rows[np.argsort(rows["op"], kind="stable")]:
        v = int(r["vertex"])
        first.setdefault(v, int(sem[int(r["face"])]))
    carriers = set(range(len(partition.domain_names)))
    lost = sorted({int(r["vertex"]) for r in rows
                   if first[int(r["vertex"])] not in carriers and first[int(r["vertex"])] >= 0
                   and int(sem[int(r["face"])]) != first[int(r["vertex"])] and int(r["op"]) not in logged_ops})
    if lost:
        refuse("ITEM_PROVENANCE_LOST", f"{len(lost)} vertex(es) born on an item face were moved to a face of "
               f"another class by an operation the log does not record", vertices=lost[:200])
    return True


def require_item_retained(partition, F, vertex_semantic, item_name: str, *, replacement: dict | None) -> None:
    """A candidate whose faces no longer include the fused item refuses
    `ITEM_REMOVED_WITHOUT_REPLACEMENT` unless an atomic replacement record
    (item candidate + coverage proof) accompanies it (spec 4.5)."""
    item = list(partition.semantic_names).index(item_name)
    present = len(fused_item_faces(F, vertex_semantic, item))
    if present:
        return
    if not (partition.semantic_class == item).any():
        return                                  # the source has no such item here
    ok = replacement and len(str(replacement.get("item_candidate_sha256", ""))) == 64 \
        and len(str(replacement.get("coverage_proof_digest", ""))) == 64
    if not ok:
        refuse("ITEM_REMOVED_WITHOUT_REPLACEMENT",
               f"the candidate carries no {item_name!r} face while the source has "
               f"{int((partition.semantic_class == item).sum())}; a fused item leaves only in the atomic replacement",
               item=item_name, source_faces=int((partition.semantic_class == item).sum()))


def item_coverage(source_V, source_F, partition, state, item_name: str, *, cut_points=None,
                  cut_band_m: float = 0.0) -> dict:
    """Is the item visibly present: the candidate carries faces with the
    item's provenance, and every source face of the item lies on the
    candidate surface (distance from its centroid to the nearest candidate
    face; a bare patch would show as a distance, not as a missing face)."""
    item = list(partition.semantic_names).index(item_name)
    sem = candidate_semantic(state, partition)
    cand = fused_item_faces(state.F, sem, item)
    src = np.flatnonzero(partition.semantic_class == item)
    out = {"item": item_name, "source_faces": int(src.size), "candidate_faces": int(cand.size),
           "candidate_vertices": int((sem == item).sum()), "p95_m": None, "max_m": None}
    if not src.size or not cand.size:
        return out
    cen = mesh.face_centroids(source_V, source_F)[src]
    index = distance.TriangleIndex(np.asarray(state.V, dtype=np.float64), np.asarray(state.F, dtype=np.int64))
    d = index.closest(cen)[0]
    out["p95_m"] = float(np.percentile(d, 95)); out["max_m"] = float(d.max())
    band = np.broadcast_to(np.asarray(cut_band_m, dtype=np.float64), (len(source_F),))[src]
    if cut_points is not None and len(cut_points) and (band > 0).any():
        # a crop's outer CUT is not the source's boundary; the remesher trims
        # an open boundary by up to a row, so the item is also measured away
        # from that band (the spike's verdict), beside the whole (production's).
        # The band is per source face: two edges of the component that
        # remeshed it, so a crop of mixed densities is judged locally.
        C = np.asarray(cut_points, dtype=np.float64)
        away = np.ones(len(cen), dtype=bool)
        for a in range(0, len(cen), 512):
            d2 = ((cen[a:a + 512, None, :] - C[None, :, :]) ** 2).sum(axis=2).min(axis=1)
            away[a:a + 512] = d2 > band[a:a + 512] ** 2
        out["cut_band_m"] = float(band.max())
        out["source_faces_away_from_cut"] = int(away.sum())
        out["p95_m_away_from_cut"] = float(np.percentile(d[away], 95)) if away.any() else None
        out["max_m_away_from_cut"] = float(d[away].max()) if away.any() else None
    return out


def semantic_registration(source_V, source_F, partition, state, *, band_m) -> dict:
    """Material registration: for every source face farther than its band
    from a semantic-class boundary, the nearest candidate face must carry the
    same semantic class. `band_m` is one width or one per source face (two
    edges of the component that remeshed that face, so a crop of mixed
    densities is judged locally). Reported per class as an agreement
    fraction."""
    sem_src = np.asarray(partition.semantic_class, dtype=np.int64)
    F = np.asarray(source_F, dtype=np.int64)
    cen = mesh.face_centroids(source_V, F)
    band = np.broadcast_to(np.asarray(band_m, dtype=np.float64), (len(F),))
    interior = np.ones(len(F), dtype=bool)
    if (band > 0).any():
        edges = mesh.domain_edges(F, sem_src) if len(F) else np.zeros((0, 4), np.int64)
        bverts = np.unique(edges[:, :2])                       # rows are (u, v, face_a, face_b)
        if bverts.size:
            B = np.asarray(source_V)[bverts]
            for a in range(0, len(cen), 1024):
                chunk = cen[a:a + 1024]
                d2 = ((chunk[:, None, :] - B[None, :, :]) ** 2).sum(axis=2).min(axis=1)
                interior[a:a + 1024] = d2 > band[a:a + 1024] ** 2
    vsem = candidate_semantic(state, partition)
    fsem = face_semantic(state.F, vsem)
    index = distance.TriangleIndex(np.asarray(state.V, dtype=np.float64), np.asarray(state.F, dtype=np.int64))
    # only source faces whose CARRIER the candidate contains can register
    present = np.isin(np.asarray(partition.owner_domain), np.unique(np.asarray(state.domain)))
    out = {}
    for si, name in enumerate(partition.semantic_names):
        sel = np.flatnonzero((sem_src == si) & interior & present)
        if not sel.size:
            out[name] = {"faces": 0, "agreement": None}
            continue
        _, face, _, _ = index.closest(cen[sel])
        agree = fsem[face] == si
        out[name] = {"faces": int(sel.size), "agreement": float(agree.mean()),
                     "disagreeing_source_faces": sel[~agree][:50].tolist()}
    return out


# --- the atomic replacement transaction (spec 4.5; Plan 3 Task 9) ------------

@dataclass(frozen=True, slots=True)
class ItemReplacement:
    exterior_digest: str
    item_candidate_sha256: str
    removed_faces: np.ndarray
    patch_faces: np.ndarray
    envelope_digest: str
    V: np.ndarray
    F: np.ndarray
    face_class: np.ndarray
    digest: str


def replace_fused_item(frozen_exterior_V, frozen_exterior_F, face_class, owner_face, partition, *, item_domain: int,
                       item_candidate_sha256: str, item_V, item_F, patch_draft, final_envelope_with_item,
                       tolerance_m: float) -> ItemReplacement:
    """One candidate, or nothing (spec 4.5, Amendment 4).

    `item_domain` indexes `partition.semantic_names`: the fused item is
    located by its SEMANTIC provenance (`partition.semantic_class` per
    exterior face), never by the carrier `owner_face`. The transaction
    returns exterior minus the item's faces, plus the replacement item
    (FUNCTIONAL_SURFACE_AUTHORED, an attachment), plus the patch
    (OCCLUDED_RECONSTRUCTION) -- and only when the phase-4 envelope with the
    item in place covers EVERY patch face. A partial removal never happens;
    the surviving exterior vertices are bit-identical.
    """
    from factory.preserve.coverage import FINAL_COVERED, VisibilityEnvelope
    from factory.preserve.drafts import DIGEST64, DRAFT
    if not isinstance(final_envelope_with_item, VisibilityEnvelope):
        refuse("PROVISIONAL_USED_AS_FINAL", "the item transaction needs the phase-4 envelope with the item in place")
    item_V = np.asarray(item_V, dtype=np.float64).reshape(-1, 3)
    item_F = np.asarray(item_F, dtype=np.int64).reshape(-1, 3)
    if not (isinstance(item_candidate_sha256, str) and DIGEST64.match(item_candidate_sha256)) or len(item_F) == 0             or len(item_V) == 0:
        refuse("SOURCE_SEPARATION_UNRESOLVED", "the replacement item is not ready (no candidate digest or no faces)",
               rule="item ready before removal")
    V0 = np.asarray(frozen_exterior_V, dtype=np.float64)
    F0 = np.asarray(frozen_exterior_F, dtype=np.int64)
    owner = np.asarray(owner_face, dtype=np.int64)
    cls = np.asarray(face_class).astype(str)
    sem = np.asarray(partition.semantic_class, dtype=np.int64)
    names = tuple(partition.semantic_names)
    if not (0 <= int(item_domain) < len(names)):
        refuse("ITEM_PROVENANCE_LOST", f"item_domain {item_domain} names no semantic class of {list(names)}",
               item_domain=int(item_domain))
    if sem.shape != (len(F0),) or owner.shape != (len(F0),) or cls.shape != (len(F0),):
        refuse("ITEM_PROVENANCE_LOST", "the partition's semantic rows, the owner array or the face classes do not "
               "describe this exterior face for face", faces=int(len(F0)), semantic_rows=int(sem.shape[0]))
    item_name = names[int(item_domain)]
    removed = np.flatnonzero(sem == int(item_domain))
    if removed.size == 0:
        refuse("ITEM_REMOVED_WITHOUT_REPLACEMENT",
               f"the exterior carries no face whose semantic provenance is {item_name!r}; there is nothing to "
               f"replace, and an item that left before this transaction left without one",
               item=item_name)
    if (owner[removed] < 0).any():
        refuse("ITEM_PROVENANCE_LOST", f"{int((owner[removed] < 0).sum())} face(s) of {item_name!r} have no carrier",
               item=item_name, faces=removed[owner[removed] < 0].tolist()[:200])
    keep = np.flatnonzero(sem != int(item_domain))
    draft_faces = np.flatnonzero(np.asarray(patch_draft.face_state).astype(str) == DRAFT)
    per = np.asarray(final_envelope_with_item.per_face).astype(str)
    if per.shape[0] != len(patch_draft.F):
        refuse("SOURCE_SEPARATION_UNRESOLVED", "the envelope was not computed on the patch draft", rule="envelope shape")
    not_covered = draft_faces[per[draft_faces] != FINAL_COVERED]
    if not_covered.size:
        refuse("SOURCE_SEPARATION_UNRESOLVED",
               f"{not_covered.size} patch face(s) are not covered in every product state with the item in place; "
               f"the fused exterior stays as frozen", faces=not_covered.tolist()[:200],
               rule="patch covered in all product states")
    n_ext = len(V0)
    patch_V = np.asarray(patch_draft.V, dtype=np.float64)[n_ext:] if len(patch_draft.V) > n_ext else np.zeros((0, 3))
    patch_F_local = np.asarray(patch_draft.F, dtype=np.int64)[draft_faces]
    V = np.vstack([V0, item_V, patch_V])
    F = np.vstack([F0[keep], item_F + n_ext,
                   np.where(patch_F_local >= n_ext, patch_F_local + len(item_V), patch_F_local)])
    face_class_out = np.concatenate([cls[keep], np.full(len(item_F), "FUNCTIONAL_SURFACE_AUTHORED"),
                                     np.full(len(patch_F_local), "OCCLUDED_RECONSTRUCTION")]).astype(object)
    if not np.array_equal(V[:n_ext], V0):
        refuse("PROTECTED_VERTEX_MOVED", "the item transaction changed an exterior vertex")
    digest = sealed.digest_of({"schema": "af-preserve-item-replacement/1", "item": item_name,
                               "item_candidate_sha256": item_candidate_sha256,
                               "removed_sha256": hashlib.sha256(np.ascontiguousarray(removed).tobytes()).hexdigest(),
                               "envelope_digest": final_envelope_with_item.digest,
                               "V_sha256": hashlib.sha256(np.ascontiguousarray(V).tobytes()).hexdigest(),
                               "F_sha256": hashlib.sha256(np.ascontiguousarray(F).tobytes()).hexdigest()})
    return ItemReplacement(patch_draft.exterior_digest, item_candidate_sha256, removed, draft_faces,
                           final_envelope_with_item.digest, V, F, face_class_out, digest)
