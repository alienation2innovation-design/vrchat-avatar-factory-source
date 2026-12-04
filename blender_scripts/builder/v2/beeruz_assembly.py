"""LB-2 — the derived Lord Beeruz avatar: APPROVED body + feline head.

Deterministic assembly of the first real Beeruz character mesh:

    canonical lb1-r9-body
      -> body_morphology.morph(APPROVED body vector)      [GATE-LB-BODY]
      -> remove the human head component
      -> feline_head.build_head(derived neck interface)    [LB-2]
      -> weld at the audited 54-vertex interface ring
      -> regenerated weights, blended across the weld

Everything here is DERIVED: no canonical byte is written, the frozen
54-core skeleton contract is untouched, and the whole result is a
pure function of (canonical data, approved vector, head parameters).

THE WELD is exact by construction, not by fitting. Removing the human
head component from the body leaves precisely the 54 interface-ring
vertices as an open boundary loop (the frozen `ring_ordered`
traversal); the feline head's row 0 IS that loop, so the two surfaces
share vertices rather than merely touching. No vertex is duplicated,
no seam is stitched, and the check battery proves the result is a
single closed manifold.

WEIGHTS follow the body's own convention rather than a convenient
fiction: the interface ring is a Neck/UpperChest blend and the human
head blended Head/Neck near it, so the feline head blends from the
ring's own weights to pure `Head` across the same weld band, and
insert vertices (sockets, oral cavity, ears) inherit their rim's
blend. Ears bind rigidly to `Head` in LB-2 — auxiliary ear bones are
LB-4's business and are only PREPARED for here.

UVs are deliberately DEFERRED: LB-2 is geometry/topology, and
authoring a texture layout for the feline head belongs with the
material/markings stage (LB-8). The canonical body's own UV data is
never modified — only the derived assembly omits it.
"""

from __future__ import annotations

import math

from builder.v2 import (
    base_data,
    body_landmarks,
    body_morphology as bm,
    body_presets,
    feline_head,
    head_presets,
    mesh_checks,
    skeleton_fit,
    weights3,
)

ASSEMBLY_VERSION = "beeruz-assembly-1.0.0"
MILESTONE = "LB-2"
HEAD_BONE = "Head"
MAX_INFLUENCES = 4


class AssemblyError(RuntimeError):
    """A refusal: a contract this module will not silently bend."""


def _round6(value: float) -> float:
    out = round(value + 0.0, 6)
    return 0.0 if out == 0.0 else out


def _normalize_weights(weights: dict) -> dict:
    """Trim to MAX_INFLUENCES and renormalise to exactly 1.0."""
    kept = dict(sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
                [:MAX_INFLUENCES])
    total = math.fsum(kept.values())
    if total <= 0.0:
        raise AssemblyError("a vertex ended with no skin weight")
    return {name: value / total for name, value in
            sorted(kept.items())}


def _blend_weights(ring_weights: dict, blend: float) -> dict:
    """Ring weights -> pure Head across the weld band."""
    out = {name: value * (1.0 - blend)
           for name, value in ring_weights.items()}
    out[HEAD_BONE] = out.get(HEAD_BONE, 0.0) + blend
    return _normalize_weights({n: v for n, v in out.items() if v > 1e-9})


def _rounded_weights(entry: dict) -> dict:
    """Round for storage, then give the residual to the dominant bone
    so the stored weights sum to EXACTLY 1.0 (rounding must never be
    allowed to leave the normalisation contract slightly broken)."""
    out = {name: round(value, 6) for name, value in
           sorted(entry.items())}
    dominant = max(out, key=lambda name: (out[name], name))
    out[dominant] = round(out[dominant]
                          + (1.0 - math.fsum(out.values())), 6)
    return out


def _mean_weights(dicts: list) -> dict:
    total: dict = {}
    for entry in dicts:
        for name, value in entry.items():
            total[name] = total.get(name, 0.0) + value
    return _normalize_weights(
        {name: value / len(dicts) for name, value in total.items()})


def build_beeruz_avatar(params: dict | None = None,
                        head_params: dict | None = None,
                        with_weights: bool = True,
                        head_module=None) -> dict:
    """Build the complete derived Beeruz avatar (body + feline head).

    `params` overrides the body vector (defaults to the APPROVED
    GATE-LB-BODY selection — production callers pass nothing).
    """
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    body_doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks, body_doc, sym)

    vector = dict(params) if params else \
        body_presets.resolve_approved_body()
    body, report = bm.morph(base, landmarks, body_doc, sym, vector,
                            ctx=ctx)
    interface = bm.derived_neck_interface(body_doc, body, ctx)
    builder = head_module or feline_head
    head = builder.build_head(interface, head_params)

    head_region = set(ctx["regions"]["head_verts"])
    ring_order = list(interface["ring_ordered"])

    # ---- 1. drop the human head component ---------------------------
    body_verts = body["verts"]
    keep = [index for index in range(len(body_verts))
            if index not in head_region]
    remap = {old: new for new, old in enumerate(keep)}
    kept_faces = [face for face in body["faces"]
                  if not any(v in head_region for v in face)]

    boundary = mesh_checks.boundary_edges(kept_faces)
    if len(boundary) != builder.MERIDIANS:
        raise AssemblyError(
            f"removing the human head left {len(boundary)} boundary "
            f"edges; the weld contract requires exactly "
            f"{builder.MERIDIANS} (the interface ring)")
    boundary_verts = {v for edge in boundary for v in edge}
    if boundary_verts != set(ring_order):
        raise AssemblyError(
            "the open boundary after head removal is not the frozen "
            "neck interface ring; the weld contract is violated")

    verts = [tuple(body_verts[old]) for old in keep]
    faces = [tuple(remap[v] for v in face) for face in kept_faces]

    # ---- 2. weld the feline head ------------------------------------
    # row 0 of the head IS the interface ring: those slots are mapped
    # onto the body's own vertices, never duplicated.
    slot_map: dict[int, int] = {}
    for k, head_index in enumerate(head["interface_slots"]):
        body_index = ring_order[builder.k_to_j(k)]
        slot_map[head_index] = remap[body_index]

    head_regions = head["regions"]
    vertex_regions: list[str] = [None] * len(verts)
    head_offsets: dict[int, int] = {}
    for head_index, point in enumerate(head["verts"]):
        if head_index in slot_map:
            continue
        head_offsets[head_index] = len(verts)
        verts.append(tuple(point))
        vertex_regions.append(head_regions[head_index])

    def resolve(head_index: int) -> int:
        mapped = slot_map.get(head_index)
        return mapped if mapped is not None else head_offsets[head_index]

    for face in head["faces"]:
        faces.append(tuple(resolve(v) for v in face))

    for index in range(len(vertex_regions)):
        if vertex_regions[index] is None:
            vertex_regions[index] = "body"

    verts = [(_round6(x), _round6(y), _round6(z)) for x, y, z in verts]

    avatar = {
        "version": ASSEMBLY_VERSION,
        "milestone": MILESTONE,
        "verts": verts,
        "faces": faces,
        "regions": vertex_regions,
        "uv": None,
        # the head lattice's meridian -> interface-slot convention,
        # recorded so downstream reports stay architecture-independent
        # instead of re-deriving it from one hard-coded head module
        "weld_k_to_j": [builder.k_to_j(k)
                        for k in range(builder.MERIDIANS)],
        "uv_status": "DEFERRED to LB-8 — LB-2 is geometry/topology; "
                     "the feline head carries no authored UV layout "
                     "and the canonical body's own UV data is "
                     "untouched at source",
    }

    # ---- 3. weights, blended across the weld ------------------------
    if with_weights:
        generated = weights3.generate(body, landmarks, sym,
                                      weights3.load_overrides())
        body_weights = generated["weights_doc"]["weights"]
        weights: list[dict] = [dict(body_weights[old]) for old in keep]
        weights += [None] * (len(verts) - len(weights))

        ring_weight_by_k = {}
        for k in range(builder.MERIDIANS):
            body_index = ring_order[builder.k_to_j(k)]
            ring_weight_by_k[k] = dict(body_weights[body_index])

        # blend from the ring's own weights to pure Head across the
        # weld band, by ROW FRACTION so it works for any head lattice
        rows_total = len(head["grid_rows"]) - 1
        blend_end = head["params"].get("weld_blend_end", 0.30)
        for row in range(1, rows_total + 1):
            t = row / rows_total
            blend = builder._smoothstep(0.0, blend_end, t)
            for k, head_index in enumerate(head["grid_rows"][row]):
                if head_index is None:      # cut away by an insert
                    continue
                target = head_offsets.get(head_index)
                if target is None:
                    continue
                weights[target] = _blend_weights(ring_weight_by_k[k],
                                                 blend)
        # crown pole and every inserted vertex: inherit from the rim
        # they grew out of, so no weight discontinuity is introduced.
        #
        # The pole is read through the ACCESSOR, never by a literal
        # key. `feline_head`/`feline_head2`/`gator_head` publish the
        # skull-cap pole as `crown_index`; `kairo_head` publishes the
        # same vertex as `apex_index`, because for Kairo "crown"
        # already names the asymmetric bone growths. Both are the one
        # x==0 pole of the cap and both are pinned to a pure `Head`
        # weight, so this is a NAMING divergence and not a missing
        # concept — see docs/r9/KAIRO-HEAD-STAGE.md.
        pole_index = head_presets.head_pole_index(head)
        if pole_index is None:
            raise AssemblyError(
                f"head module {builder.__name__!r} publishes no "
                f"skull-cap pole under any of "
                f"{list(head_presets.POLE_KEYS)}; the weld band blends "
                f"the ring's weights to pure {HEAD_BONE} and then pins "
                f"the pole, so a head with no pole cannot be weighted "
                f"correctly. This is a head-module contract violation "
                f"to fix at the module, NOT a default to substitute")
        crown_target = head_offsets.get(pole_index)
        if crown_target is not None:
            weights[crown_target] = {HEAD_BONE: 1.0}

        # Every vertex an insert created (sockets, lids, lips, oral
        # cavity, ear shells) inherits from the surface it grew out of,
        # by flooding weights along the mesh graph. Enumerating insert
        # metadata keys instead would silently miss any new ring kind a
        # future head architecture introduces — as 2.0.0's eyelid and
        # lip loops immediately did.
        adjacency: dict[int, set] = {}
        for face in faces:
            for corner in range(len(face)):
                a = face[corner]
                b = face[(corner + 1) % len(face)]
                adjacency.setdefault(a, set()).add(b)
                adjacency.setdefault(b, set()).add(a)
        pending = [i for i, w in enumerate(weights) if w is None]
        while pending:
            resolved_now = []
            for index in pending:            # ascending: deterministic
                known = [weights[n] for n in sorted(adjacency.get(
                    index, ())) if weights[n] is not None]
                if known:
                    weights[index] = _mean_weights(known)
                    resolved_now.append(index)
            if not resolved_now:
                raise AssemblyError(
                    f"{len(pending)} vertices are unreachable from any "
                    f"weighted vertex (first: {pending[:5]})")
            pending = [i for i in pending if weights[i] is None]
        avatar["weights"] = [_rounded_weights(entry)
                             for entry in weights]
        avatar["skeleton_layout"] = skeleton_fit.fit_skeleton(
            body, landmarks)

    avatar["body"] = body
    avatar["body_report"] = report
    avatar["interface"] = interface
    avatar["head"] = head
    avatar["body_vector"] = vector
    avatar["counts"] = {
        "body_verts_before": len(body_verts),
        "human_head_verts_removed": len(head_region),
        "body_verts_kept": len(keep),
        "head_verts_added": len(head_offsets),
        "interface_verts_shared": len(slot_map),
        "total_verts": len(verts),
        "total_faces": len(faces),
        "triangles": sum(len(f) - 2 for f in faces),
    }
    return avatar


def mesh_hash(avatar: dict) -> str:
    """Canonical-JSON sha256 over the derived geometry alone (no UVs:
    LB-2 authors none, see uv_status)."""
    return base_data.sha256_of_canonical(
        {"verts": avatar["verts"], "faces": [list(f)
                                             for f in avatar["faces"]]})


def fingerprint(avatar: dict) -> dict:
    """The deterministic LB-2 replay record: identical inputs must
    reproduce every one of these values byte for byte."""
    doc = {
        "assembly_version": ASSEMBLY_VERSION,
        "head_version": avatar["head"]["version"],
        "body_engine": bm.BODY_MORPHOLOGY_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "approved_body": body_presets.APPROVED_BODY,
        "body_vector_digest":
            body_presets.vector_digest(body_presets.APPROVED_BODY),
        "counts": dict(avatar["counts"]),
        "mesh_hash": mesh_hash(avatar),
        "topology_hash": mesh_checks.topology_hash(avatar["faces"]),
        "region_summary": region_summary(avatar),
        "weld": weld_report(avatar),
    }
    if "weights" in avatar:
        doc["weights_hash"] = base_data.sha256_of_canonical(
            avatar["weights"])
        doc["skeleton_hash"] = base_data.sha256_of_canonical(
            avatar["skeleton_layout"])
    return doc


def symmetry_violations(avatar: dict) -> list:
    """Vertices with no EXACT mirror partner. The LB-2 contract is
    exactness, not a tolerance: [] is the only pass."""
    positions = {tuple(v) for v in avatar["verts"]}
    bad = []
    for index, (x, y, z) in enumerate(avatar["verts"]):
        if x == 0.0:
            continue
        if (-x, y, z) not in positions:
            bad.append(index)
    return bad


def region_summary(avatar: dict) -> dict:
    counts: dict = {}
    for name in avatar["regions"]:
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def weld_report(avatar: dict) -> dict:
    """Machine proof that the head meets the body exactly."""
    interface = avatar["interface"]
    head = avatar["head"]
    ring_order = interface["ring_ordered"]
    slots = head["interface_slots"]
    k_to_j = avatar.get("weld_k_to_j") or [
        feline_head.k_to_j(k) for k in range(feline_head.MERIDIANS)]
    deltas = []
    for k, head_index in enumerate(slots):
        head_point = head["verts"][head_index]
        body_point = interface["positions"][k_to_j[k]]
        deltas.append(max(abs(head_point[i] - body_point[i])
                          for i in range(3)))
    return {
        "interface_version": interface["derived_from"],
        "rigid_offset": interface["rigid_offset"],
        "ring_vertex_count": len(ring_order),
        "shared_vertices": avatar["counts"]["interface_verts_shared"],
        "duplicated_vertices": 0,
        "worst_ring_delta_m": _round6(max(deltas)),
        "criterion": "the head's row 0 IS the body's interface ring "
                     "(shared vertices, zero delta) — a weld, not a "
                     "stitch",
    }


def readiness_report(avatar: dict) -> dict:
    """What LB-2 hands to the downstream milestones."""
    meta = avatar["head"]["metadata"]
    return {
        "s4_eyes": {
            side: {
                "aperture_vertex_count":
                    eye["aperture_vertex_count"],
                "rim_centre": eye["rim_centre"],
                "socket_axis": eye["socket_axis"],
                "socket_depth_m": eye["socket_depth_m"],
                "reserved_eye_radius_m": eye["reserved_eye_radius_m"],
                "reserved_eye_centre": eye["reserved_eye_centre"],
                "lid_clearance_m": eye["lid_clearance_m"],
                "gaze_frame": eye["gaze_frame"],
            } for side, eye in meta["eyes"].items()},
        "visemes": {
            "lip_vertex_count": meta["mouth"]["lip_vertex_count"],
            "cavity_depth_m": meta["mouth"]["cavity_depth_m"],
            "corner_left": meta["mouth"]["corner_left"],
            "corner_right": meta["mouth"]["corner_right"],
            "status": meta["mouth"]["viseme_substrate"],
        },
        "ears": {
            side: {
                "base_vertex_count": ear["base_vertex_count"],
                "base_centre": ear["base_centre"],
                "tip_point": ear["tip_point"],
                "axis": ear["axis"],
                "height_m": ear["height_m"],
                "pierce_anchor_vertices": ear["pierce_anchor_vertices"],
                "aux_bone_anchor": ear["aux_bone_anchor"],
            } for side, ear in meta["ears"].items()},
        "skeleton": {
            "core_contract": "54-core humanoid, FROZEN and untouched",
            "head_binding": "rigid to Head, blended to the interface "
                            "ring's own weights across the weld band",
            "auxiliary_bones": "NONE created — LB-4 scope; ear anchors "
                               "are recorded only",
        },
    }
