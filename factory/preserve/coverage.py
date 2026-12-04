# factory/preserve/coverage.py
"""Coverage: provisional (phase 3, declared skeleton) and final (phase 4,
exact rigged candidate). Spec 2.3.

Occlusion is a ray test in posed space. A draft face is VISIBLE in a
configuration when, for some declared view, it faces the viewer and the ray
from its centroid toward the viewer hits no occluder before leaving the
mesh; occluders are every non-draft face (a draft never covers itself or
another draft). Provisional poses are conservative rigid sweeps on the
declared foundation skeleton; final poses are host LBS over the candidate's
final weights and skeleton, driven only by a product-state declaration Gary
reviewed. A state this rig cannot pose is UNRESOLVED, never COVERED.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import mesh, rays, skinning
from factory.preserve.drafts import DRAFT, MissingSurfaceDraft
from factory.preserve.refusals import refuse

COVERED = "PROVISIONALLY_COVERED"
EXPOSED = "PROVISIONALLY_EXPOSED"
FINAL_COVERED = "COVERED_IN_ALL_PRODUCT_STATES"
FINAL_VISIBLE = "VISIBLE_IN_SOME_PRODUCT_STATE"
UNRESOLVED = "UNRESOLVED"
PROTECTED = "PROTECTED"
FINAL_KEYS = ("skeleton_sha256", "weights_sha256", "garments_sha256", "physbones_sha256",
              "toggles_sha256", "assembly_sha256")
OFFSET_M = 1e-4


@dataclass(frozen=True, slots=True)
class ProvisionalCoverage:
    draft_digest: str
    foundation_sha256: str
    per_face: np.ndarray
    poses_evaluated: tuple
    digest: str


@dataclass(frozen=True, slots=True)
class VisibilityEnvelope:
    candidate_sha256: str
    product_states_sha256: str
    states_review_event_id: str
    camera_digest: str
    per_face: np.ndarray
    states_evaluated: tuple
    states_unresolved: tuple
    evidence: dict
    digest: str


def _view_dirs(views: list, centroids: np.ndarray) -> list[np.ndarray]:
    """Per view, the unit direction FROM each face TOWARD the viewer."""
    out = []
    for v in views:
        if v.get("kind") == "first_person":
            origin = np.asarray(v["origin"], dtype=np.float64)
            d = origin[None, :] - centroids
        else:
            d = -np.asarray(v["direction"], dtype=np.float64)[None, :].repeat(len(centroids), 0)
        out.append(d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None])
    return out


def _visible_faces(V, F, faces, occluder_faces, views) -> np.ndarray:
    """Boolean per `faces`: facing some view with nothing in between."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    faces = np.asarray(faces, dtype=np.int64)
    centroids = mesh.face_centroids(V, F)[faces]
    normals = mesh.face_normals(V, F)[faces]
    reach = float(np.linalg.norm(V.max(0) - V.min(0))) * 2 + 1.0
    visible = np.zeros(len(faces), dtype=bool)
    for d in _view_dirs(views, centroids):
        facing = np.einsum("ij,ij->i", normals, d) > 0
        if not facing.any():
            continue
        t, _ = rays.first_hit(centroids[facing] + normals[facing] * OFFSET_M, d[facing], V, F,
                              candidate_faces=occluder_faces, t_max=reach)
        visible[np.flatnonzero(facing)[np.isinf(t)]] = True
    return visible


def _sweep(V, head, axis, degrees):
    """Conservative rigid sweep: every vertex above the bone head rotates."""
    R = skinning._axis_angle(axis, degrees)
    head = np.asarray(head, dtype=np.float64)
    moved = V.copy()
    above = V[:, 2] > head[2]
    moved[above] = (V[above] - head) @ R.T + head
    return moved


def evaluate_provisional_coverage(draft: MissingSurfaceDraft, *, foundation_sha256: str, bones: dict,
                                  joint_ranges: dict, garment_V, garment_F, clearance_m: float,
                                  physbone_max: dict, toggles: list, views: list) -> ProvisionalCoverage:
    """Phase 3: unlocks rigging and nothing else. Configurations are rest,
    every joint-range extreme and every PhysBone maximum, each a rigid sweep
    of every draft AND garment vertex above the bone head; an offered toggle
    that removes a garment exposes what is under it."""
    draft_faces = np.flatnonzero(np.asarray(draft.face_state).astype(str) == DRAFT)
    if draft_faces.size == 0:
        refuse("PROVISIONALLY_EXPOSED", "the draft has no draft faces to evaluate")
    garment_V = np.asarray(garment_V, dtype=np.float64)
    garment_F = np.asarray(garment_F, dtype=np.int64)
    # one configuration = draft vertices + garment vertices (the garment is the occluder)
    V0 = np.vstack([draft.V, garment_V])
    F0 = np.vstack([draft.F, garment_F + len(draft.V)])
    occluders = np.arange(len(draft.F), len(F0))
    configs = [("rest", V0)]
    for bone, rots in joint_ranges.items():
        for k, (ax, ay, az, deg) in enumerate(rots):
            configs.append((f"{bone}:{k}", _sweep(V0, bones[bone]["head"], [ax, ay, az], float(deg))))
    for bone, deg in physbone_max.items():
        if deg is None:
            refuse("PROVISIONALLY_EXPOSED", f"physbone {bone!r} declares no maximum; a limit nobody can "
                   f"evaluate is not assumed", bone=bone)
        for sign in (1, -1):
            configs.append((f"physbone:{bone}:{sign}",
                            _sweep(V0, bones[bone]["head"], bones[bone]["axis"], sign * float(deg))))
    exposed = np.zeros(len(draft_faces), dtype=bool)
    for name, Vc in configs:
        exposed |= _visible_faces(Vc, F0, draft_faces, occluders, views)
    if any("off" in (t.get("states") or []) for t in toggles):
        exposed[:] = True        # the garment that covers this draft can be removed
    per_face = np.full(len(draft.F), "", dtype=object)
    per_face[draft_faces] = np.where(exposed, EXPOSED, COVERED)
    if exposed.any():
        refuse("PROVISIONALLY_EXPOSED", f"{int(exposed.sum())} draft face(s) are exposed in the "
               f"declared sweeps or toggles", faces=draft_faces[exposed].tolist()[:200],
               configurations=[c for c, _ in configs])
    digest = sealed.digest_of({"schema": "af-preserve-provisional-coverage/1", "draft_digest": draft.digest,
                               "foundation_sha256": foundation_sha256, "poses": [c for c, _ in configs],
                               "clearance_m": float(clearance_m)})
    return ProvisionalCoverage(draft.digest, foundation_sha256, per_face, tuple(c for c, _ in configs), digest)


def _applies(state: dict, component_id: str) -> bool:
    targets = state.get("applies_to") or []
    return "*" in targets or component_id in targets


def evaluate_final_product_visibility(*, component_id: str, candidate_V, candidate_F, face_state, weights, bone_order,
                                      bones, product_states, camera_digest: str, final: dict,
                                      axis_resolver=None) -> VisibilityEnvelope:
    """Phase 4, on the EXACT final candidate. `product_states` must carry
    Gary's review binding; `final` must name every final digest; a pose or
    PhysBone applies when its `applies_to` names `"*"` or this component;
    one it names that this rig cannot pose is UNRESOLVED and blocks."""
    if product_states.review is None:
        refuse("PRODUCT_STATE_UNEVALUABLE", f"the product-state declaration {product_states.digest[:16]} carries no "
               f"verified review; only a declaration Gary reviewed decides occlusion")
    for key in FINAL_KEYS:
        v = (final or {}).get(key)
        if not (isinstance(v, str) and len(v) == 64):
            refuse("CANDIDATE_NOT_FINAL", f"the candidate carries no {key}; phase 4 runs only on the "
                   f"exact final candidate", missing=key)
    V = np.asarray(candidate_V, dtype=np.float64)
    F = np.asarray(candidate_F, dtype=np.int64)
    face_state = np.asarray(face_state).astype(str)
    if face_state.shape != (len(F),):
        refuse("CANDIDATE_NOT_FINAL", f"face_state has {face_state.shape} entries for {len(F)} faces")
    draft_faces = np.flatnonzero(face_state == DRAFT)
    occluders = np.flatnonzero(face_state != DRAFT)          # a draft never covers itself
    per_face = np.where(face_state == DRAFT, UNRESOLVED, PROTECTED).astype(object)
    doc = product_states.document
    views = doc["views"]
    unresolved, evaluated, evidence = [], [], {}
    visible_any = np.zeros(len(draft_faces), dtype=bool)
    bone_set = set(bone_order)

    def _evaluate(state_id: str, rots: dict) -> None:
        nonlocal visible_any
        M = skinning.pose_matrices(bones, rots)
        Vp = skinning.skin(V, weights, bone_order, M)
        vis = _visible_faces(Vp, F, draft_faces, occluders, views)
        visible_any |= vis
        evaluated.append(state_id)
        evidence[state_id] = {"visible_draft_faces": int(vis.sum())}

    for pose in doc["poses"]:
        if not _applies(pose, component_id):
            continue
        rots = {b: list(map(float, r)) for b, r in (pose.get("bone_rotations") or {}).items()}
        why = None
        for ch in pose.get("channels") or []:
            if axis_resolver is None:
                why = f"channel {ch['axis_ref']} ({ch['role']}) has no resolver on {component_id}"
                break
            try:
                bone, axis = axis_resolver(ch["role"], ch["axis_ref"])
            except LookupError as exc:
                why = f"channel {ch['axis_ref']}: {exc}"
                break
            if bone is None or axis is None:
                why = f"channel {ch['axis_ref']} ({ch['role']}) resolves to nothing on {component_id}"
                break
            rots[bone] = [*map(float, axis), float(ch["degrees"])]
        missing = sorted(b for b in rots if b not in bone_set)
        if why is None and missing:
            why = f"the candidate's rig lacks {missing}"
        if why is not None:
            unresolved.append(pose["id"])
            evidence[pose["id"]] = {"unresolved": why}
            continue
        _evaluate(pose["id"], rots)
    for pb in doc["physbones"]:
        if not _applies(pb, component_id):
            continue
        sid = f"physbone:{pb['id']}"
        missing = [b for b in pb["chain"] if b not in bone_set]
        if missing:
            unresolved.append(sid)
            evidence[sid] = {"unresolved": f"the candidate's rig lacks {missing}"}
            continue
        if float(pb["max_stretch"]) != 0.0:
            unresolved.append(sid)
            evidence[sid] = {"unresolved": "max_stretch != 0 and no stretch simulation exists"}
            continue
        root = pb["chain"][0]
        a1 = np.asarray(bones[root]["axis"], dtype=np.float64)
        a1 = a1 / max(float(np.linalg.norm(a1)), 1e-12)
        a2 = np.cross(a1, np.array([0.0, 0.0, 1.0]))
        a2 = a2 / np.linalg.norm(a2) if np.linalg.norm(a2) > 1e-9 else np.array([1.0, 0.0, 0.0])
        for k, (ax, sign) in enumerate(((a1, 1.0), (a1, -1.0), (a2, 1.0), (a2, -1.0))):
            _evaluate(f"{sid}:{k}", {root: [*ax.tolist(), sign * float(pb["max_swing_deg"])]})
    if draft_faces.size:
        if unresolved:
            per_face[draft_faces] = UNRESOLVED
        else:
            per_face[draft_faces] = np.where(visible_any, FINAL_VISIBLE, FINAL_COVERED)
    digest = sealed.digest_of({"schema": "af-preserve-visibility-envelope/1",
                               "candidate_sha256": final["assembly_sha256"], "component_id": component_id,
                               "product_states_sha256": product_states.digest,
                               "states_review_event_id": product_states.review.event_id,
                               "camera_digest": camera_digest,
                               "evaluated": evaluated, "unresolved": unresolved, "evidence": evidence})
    return VisibilityEnvelope(final["assembly_sha256"], product_states.digest, product_states.review.event_id,
                              camera_digest, per_face, tuple(evaluated), tuple(sorted(set(unresolved))), evidence, digest)
