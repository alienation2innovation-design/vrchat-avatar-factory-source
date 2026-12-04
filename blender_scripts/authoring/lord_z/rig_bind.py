# -*- coding: utf-8 -*-
"""RIG BIND AND DEFORMATION GATES for the adopted whole-character candidate
(Gary 2026-09-22: "bind and test rigging/deformation").

THE SUBJECT is the exact accepted candidate (its receipt re-resolved through
`factory.qa.repaireligibility`, Gary's VISUAL_ACCEPTED_FOR_V1 on record). THE
RIG AUTHORITY is the working avatar `Beeruz_Armature` (65 bones) and its
`Beeruz_Body`, whose skinning Gary physically wore; the phase-2 candidate is
the same Meshy master reduced, so the working body's weights are transferred
by nearest-face interpolation as the GENERIC BASELINE the standard allows.
No weight is authored by hand here; a region that fails visually gets its own
override stage later, never a silent edit in this one.

WHAT THIS WRITES: one new .blend holding the candidate moved into the rig
frame (rest coordinates + candidate_to_master_offset_m, proved by hash),
parented to a COPY of the armature with an ARMATURE modifier and 65 vertex
groups; pose boards; a receipt. The input candidate file is never written.

GATES (refusals): the candidate's rest form is byte-identical to the input
once the frame offset is subtracted; every vertex carries weight (0
unweighted); at most 4 influences per vertex, weights summing to 1; the
floor and crown of the candidate match the working body's within
FRAME_TOLERANCE_M; no NaN under any pose; no edge stretched beyond
STRETCH_HARD under any library pose. Everything else -- stretch percentiles,
collapsed and spiked faces, self-intersections added per pose -- is
MEASURED AND REPORTED beside pose boards for Gary's eyes. A numeric pass is
not a visual pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head

RECEIPT_SCHEMA = "af-lord-z-rig-bind/1"
INSTRUMENT = "rig_bind"
INSTRUMENT_VERSION = "1"
ARMATURE_NAME = "Beeruz_Armature"
BODY_NAME = "Beeruz_Body"
MAX_INFLUENCES = 4
#: generic-baseline weighting policy, fixed and recorded; no weight is authored by hand
OWNERSHIP_FLOOR = 0.02
SHRINK = 0.04
RELIABLE_M = 0.02
SMOOTH_ITERATIONS = 3
SMOOTH_FACTOR = 0.5
FRAME_TOLERANCE_M = 0.012
STRETCH_HARD = 10.0
#: edges beyond this are not a refusal but are COUNTED and located for Gary's eyes
STRETCH_REVIEW = 5.0
P99_HARD = 2.0
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}
#: the library poses that exercise the BODY; face/eye/finger poses belong to later stages
BODY_POSES = ("rest", "tpose", "shoulder_raise", "elbow_bend", "wrist_bend", "hip_flex", "knee_bend", "ankle_flex", "neck_turn", "head_tilt", "tail_sway", "ear_tilt")
BOARD_VIEWS = ("front", "three-quarter-front-left")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _coords(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); return co.reshape(-1, 3)


def _coord_hash(co) -> str:
    return _sha_bytes(np.round(np.asarray(co, dtype=np.float64), 7).tobytes())


def _load(source: Path, names, images=False):
    import bpy
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        missing = [n for n in names if n not in src.objects]
        if missing:
            raise common.JobError("%s lacks objects %s" % (source, missing))
        dst.objects = list(names)
        if images:
            dst.images = list(src.images); dst.materials = list(src.materials)
    out = {}
    for o in dst.objects:
        if o is not None:
            bpy.context.scene.collection.objects.link(o); out[o.name] = o
    bpy.context.view_layer.update()
    return out


def _weights_matrix(obj, group_names):
    """(V, G) dense weights read back from the vertex groups."""
    me = obj.data; V = len(me.vertices); G = len(group_names)
    index = {g.name: g.index for g in obj.vertex_groups}
    col = {index[n]: j for j, n in enumerate(group_names) if n in index}
    W = np.zeros((V, G), dtype=np.float64)
    for vi, v in enumerate(me.vertices):
        for g in v.groups:
            j = col.get(g.group)
            if j is not None:
                W[vi, j] = g.weight
    return W


def _write_weights(obj, group_names, W):
    for g in list(obj.vertex_groups):
        obj.vertex_groups.remove(g)
    groups = [obj.vertex_groups.new(name=n) for n in group_names]
    nz = np.nonzero(W > 0.0)
    by_group = {}
    for vi, j in zip(*nz):
        by_group.setdefault(int(j), []).append((int(vi), float(W[vi, j])))
    for j, rows in by_group.items():
        g = groups[j]
        for vi, w in rows:
            g.add([vi], w, "REPLACE")


def _apply_pose(rig, name):
    from blender_scripts.authoring.lb_rig import rigboards     # imports bpy at module level: Blender-side only
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"; b.rotation_euler = (0.0, 0.0, 0.0); b.location = (0.0, 0.0, 0.0); b.scale = (1.0, 1.0, 1.0)
    rotations = dict(dict(rigboards.POSES)[name])
    for bone_name, axis, degrees in rigboards.CHAIN_POSES.get(name, []):
        rotations[bone_name] = (axis, degrees)
    applied = {}
    for bone_name, (axis, degrees) in rotations.items():
        b = rig.pose.bones.get(bone_name)
        if b is None:
            continue
        e = list(b.rotation_euler); e[AXIS_INDEX[axis]] = math.radians(degrees); b.rotation_euler = e
        applied[bone_name] = [axis, degrees]
    import bpy
    bpy.context.view_layer.update()
    return applied


def _evaluated(obj):
    import bpy
    dg = bpy.context.evaluated_depsgraph_get(); ev = obj.evaluated_get(dg); me = ev.to_mesh()
    co = _coords(me); m = np.array(ev.matrix_world); pts = co @ m[:3, :3].T + m[:3, 3]
    tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64) if len(me.loop_triangles) else None
    if tris is None:
        me.calc_loop_triangles(); tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    ev.to_mesh_clear()
    return pts, tris


def _self_crossings(pts, tris) -> int:
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons([tuple(p) for p in pts], [list(map(int, t)) for t in tris], all_triangles=True)
    n = 0
    for a, b in tree.overlap(tree):
        if a < b and not (set(tris[a]) & set(tris[b])):
            n += 1
    return n


def run_bind(job: dict) -> dict:
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance
    from factory.qa import repaireligibility as RE

    owner = assert_inherited_transaction("lord_z rig_bind")
    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"; boards_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    subject = Path(job["subject"]["path"]); subject_sha, subject_bytes = common.sha256_file(subject)
    rig_path = Path(job["rig"]["path"]); rig_sha, _ = common.sha256_file(rig_path)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the accepted candidate: %s" % subject_sha)
    if job["rig"].get("sha256") and job["rig"]["sha256"] != rig_sha:
        raise common.JobError("the rig file is not the pinned working avatar: %s" % rig_sha)
    eligible = RE.resolve_repaired_candidate(job["repo_root"], job["subject_receipt"], expected_source_sha256=job["expected_source_sha256"])
    if eligible["candidate_sha256"] != subject_sha:
        raise common.JobError("the subject is not the eligible output of its receipt")
    visual = RE.visual_acceptance(job["repo_root"], subject_sha)
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None); glb_sha, _ = common.sha256_file(Path(glb.path))

    bpy.ops.wm.read_homefile(use_empty=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    cand = _load(subject, ["af_candidate"], images=True)["af_candidate"]
    loaded = _load(rig_path, [ARMATURE_NAME, BODY_NAME]); rig = loaded[ARMATURE_NAME]; body = loaded[BODY_NAME]
    mark("loaded candidate, armature (%d bones) and body (%d verts)" % (len(rig.data.bones), len(body.data.vertices)))
    me = cand.data
    co0 = _coords(me); rest_hash_master_frame = _coord_hash(co0)
    n_verts, n_faces = len(me.vertices), len(me.polygons)

    # ---- into the rig frame: rest + offset, applied to the coordinates, proved reversible ----
    co1 = co0 + offset
    me.vertices.foreach_set("co", co1.ravel()); me.update()
    # Blender stores float32: the move is proved reversible to float32 precision (max
    # residual recorded), not by re-hashing values rounded at 1e-7 (run 045952Z refused)
    residual = float(np.abs((_coords(me) - offset) - co0).max())
    if residual > 2e-6:
        raise common.JobError("the frame move is not reversible: residual %.3e m" % residual)
    bpy.context.view_layer.update()
    # floor / crown against the working body
    bco = _coords(body.data); bm_ = np.array(body.matrix_world); bco = bco @ bm_[:3, :3].T + bm_[:3, 3]
    frame_delta = {"floor_mm": round(float(co1[:, 2].min() - bco[:, 2].min()) * 1000, 2), "crown_mm": round(float(co1[:, 2].max() - bco[:, 2].max()) * 1000, 2),
                   "centre_x_mm": round(float(co1[:, 0].mean() - bco[:, 0].mean()) * 1000, 2), "centre_y_mm": round(float(co1[:, 1].mean() - bco[:, 1].mean()) * 1000, 2)}
    if abs(frame_delta["floor_mm"]) > FRAME_TOLERANCE_M * 1000 or abs(frame_delta["crown_mm"]) > FRAME_TOLERANCE_M * 1000:
        problems.append("the candidate does not stand where the working body stands: %s" % frame_delta)
    mark("frame: %s" % frame_delta)

    # ---- weights: the GENERIC BASELINE the standard allows is Blender's bone heat
    # (ARMATURE_AUTO), exactly what supplied the shipped body's shell weighting; the
    # working body's skinning is transferred nearest-face ONLY to fill vertices bone heat
    # leaves unweighted, and every such fill is counted. Run 050035Z measured a pure
    # nearest-face transfer at 7.6-16.9x edge stretch (tpose, shoulder_raise, hip_flex,
    # knee_bend) and three finger bones with no vertices: the working body's hands and
    # arms are not where the master's are, so "nearest face" is the wrong bone there.
    group_names = [b.name for b in rig.data.bones]
    for g in list(cand.vertex_groups):
        cand.vertex_groups.remove(g)
    with bpy.context.temp_override(object=rig, active_object=rig, selected_objects=[cand, rig], selected_editable_objects=[cand, rig]):
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    W_heat = _weights_matrix(cand, group_names)
    heat_sum = W_heat.sum(axis=1)
    heat_unweighted = np.nonzero(heat_sum <= 1e-6)[0]
    # the working body's nearest-face skinning, for REGION OWNERSHIP and for filling
    fill = cand.copy(); fill.data = cand.data.copy(); bpy.context.scene.collection.objects.link(fill)
    fill.parent = None; fill.modifiers.clear()
    for g in list(fill.vertex_groups):
        fill.vertex_groups.remove(g)
    for n in group_names:
        fill.vertex_groups.new(name=n)
    mod = fill.modifiers.new("af_transfer", "DATA_TRANSFER")
    mod.object = body; mod.use_vert_data = True; mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"; mod.layers_vgroup_select_src = "ALL"; mod.layers_vgroup_select_dst = "NAME"; mod.mix_mode = "REPLACE"
    with bpy.context.temp_override(object=fill, active_object=fill, selected_objects=[fill], selected_editable_objects=[fill]):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    W_tr = _weights_matrix(fill, group_names)
    bpy.data.objects.remove(fill, do_unlink=True)
    # OWNERSHIP MASK: bone heat may only spend weight on bones the working body's skinning
    # uses within reach of the vertex (run 050451Z: heat put LeftShoulder 0.62 on a waist
    # vertex, 7.3x under hip_flex); where the mask leaves nothing, heat stands unmasked
    allowed = W_tr > OWNERSHIP_FLOOR
    W_h = W_heat * allowed
    masked_out = np.nonzero((W_h.sum(axis=1) <= 1e-6) & (heat_sum > 1e-6))[0]
    W_h[masked_out] = W_heat[masked_out]
    sh = W_h.sum(axis=1, keepdims=True); W_h = np.divide(W_h, sh, out=np.zeros_like(W_h), where=sh > 0)
    st = W_tr.sum(axis=1, keepdims=True); W_t = np.divide(W_tr, st, out=np.zeros_like(W_tr), where=st > 0)
    # RELIABILITY BLEND: where the candidate surface lies ON the working body (distance
    # under RELIABLE_M) the working body's tested skinning is the better baseline; where
    # the surfaces part (rebuilt hands and arms, hanging garments, jewellery) bone heat is.
    # The blend is continuous in the distance so no seam is introduced.
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bbm = body.data; bco_l = _coords(bbm); bm4 = np.array(body.matrix_world); bco_w = bco_l @ bm4[:3, :3].T + bm4[:3, 3]
    bbm.calc_loop_triangles()
    btris = [[bbm.loops[l].vertex_index for l in t.loops] for t in bbm.loop_triangles]
    btree = BVHTree.FromPolygons([tuple(q) for q in bco_w], btris, all_triangles=True)
    dist = np.empty(len(co1))
    for i, q in enumerate(co1):
        hit = btree.find_nearest(Vector(q), 0.2)
        dist[i] = hit[3] if hit[0] is not None else 0.2
    r = np.clip(1.0 - dist / RELIABLE_M, 0.0, 1.0)[:, None]
    W = r * W_t + (1.0 - r) * W_h
    reliability = {"reliable_m": RELIABLE_M, "vertices_on_working_body": int((dist < RELIABLE_M).sum()), "vertices_fully_heat": int((dist >= RELIABLE_M).sum()),
                   "distance_mm": {"p50": round(float(np.percentile(dist, 50)) * 1000, 2), "p95": round(float(np.percentile(dist, 95)) * 1000, 2), "max": round(float(dist.max()) * 1000, 2)}}
    filled = 0
    if len(heat_unweighted):
        W[heat_unweighted] = W_t[heat_unweighted]; filled = int((W[heat_unweighted].sum(axis=1) > 1e-6).sum())
    # smooth across mesh neighbours, then a SOFT shrink (continuous in the weight, unlike a
    # threshold drop that seeded 6-13x edges on neighbours disagreeing about a 4th bone)
    me_ = cand.data; ne = len(me_.edges); ev = np.empty(ne * 2, dtype=np.int64); me_.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    deg = np.bincount(ev.ravel(), minlength=len(me_.vertices)).astype(np.float64)
    for _ in range(SMOOTH_ITERATIONS):
        acc = np.zeros_like(W); np.add.at(acc, ev[:, 0], W[ev[:, 1]]); np.add.at(acc, ev[:, 1], W[ev[:, 0]])
        nb = np.divide(acc, deg[:, None], out=np.zeros_like(acc), where=deg[:, None] > 0)
        W = (1.0 - SMOOTH_FACTOR) * W + SMOOTH_FACTOR * nb
    W = np.maximum(W - SHRINK, 0.0)
    raw_sum = W.sum(axis=1)
    unweighted = int((raw_sum <= 1e-6).sum())
    if unweighted:
        problems.append("%d vertices carry no weight after bone heat and the nearest-face fill" % unweighted)
    # limit to MAX_INFLUENCES, normalise
    order = np.argsort(-W, axis=1)[:, MAX_INFLUENCES:]
    np.put_along_axis(W, order, 0.0, axis=1)
    s = W.sum(axis=1, keepdims=True); W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
    influences = (W > 0).sum(axis=1)
    _write_weights(cand, group_names, W)
    W2 = _weights_matrix(cand, group_names)
    sums = W2.sum(axis=1)
    if not np.allclose(sums[raw_sum > 1e-6], 1.0, atol=1e-4):
        problems.append("weights do not sum to 1 after normalisation (min %.4f max %.4f)" % (sums.min(), sums.max()))
    if int((W2 > 0).sum(axis=1).max()) > MAX_INFLUENCES:
        problems.append("a vertex carries more than %d influences" % MAX_INFLUENCES)
    per_bone = {n: int((W2[:, j] > 0).sum()) for j, n in enumerate(group_names)}
    empty_bones = [n for n, c in per_bone.items() if c == 0]
    mark("weights: bone heat left %d unweighted, %d filled from the working body, %d vertices kept unmasked heat; influences max %d, mean %.2f, empty bones %d" % (len(heat_unweighted), filled, len(masked_out), int(influences.max()), float(influences.mean()), len(empty_bones)))

    # ---- bind (parent_set already parented and added the Armature modifier; assert, never assume) ----
    if cand.parent is not rig or not any(m.type == "ARMATURE" and m.object is rig for m in cand.modifiers):
        raise common.JobError("ARMATURE_AUTO did not parent the candidate to the armature with an Armature modifier")
    for m in cand.modifiers:
        if m.type == "ARMATURE":
            m.use_vertex_groups = True; m.name = "Armature"
    bpy.data.objects.remove(body, do_unlink=True)      # the weight source leaves the file; its weights stay in the groups
    bpy.context.view_layer.update()
    mark("bound")

    # ---- deformation under the library poses ----
    rest_pts, tris = _evaluated(cand)
    if not np.allclose(rest_pts, co1, atol=1e-6):
        problems.append("the bound rest pose does not reproduce the moved rest coordinates (max %.6f m)" % float(np.abs(rest_pts - co1).max()))
    edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    rest_len = np.linalg.norm(rest_pts[edges[:, 0]] - rest_pts[edges[:, 1]], axis=1)
    rest_area = 0.5 * np.linalg.norm(np.cross(rest_pts[tris[:, 1]] - rest_pts[tris[:, 0]], rest_pts[tris[:, 2]] - rest_pts[tris[:, 0]]), axis=1)
    rest_cross = _self_crossings(rest_pts, tris)
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    from blender_scripts.authoring.lord_z import fast_preview, t4_donor
    segments = t4_donor.bone_segments(rig)
    cams = fast_preview.frame_cameras(cand, segments, np.zeros(3))
    cams = {k: v for k, v in cams.items() if k in BOARD_VIEWS}
    bpy.context.view_layer.update()
    poses, boards = {}, {}
    ok_edges = rest_len > 1e-7; ok_faces = rest_area > 1e-12
    for name in BODY_POSES:
        applied = _apply_pose(rig, name)
        pts, _t = _evaluated(cand)
        if not np.isfinite(pts).all():
            problems.append("pose %s produced non-finite coordinates" % name)
        ln = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
        ratio = np.divide(ln, rest_len, out=np.ones_like(ln), where=ok_edges)
        area = 0.5 * np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1)
        aratio = np.divide(area, rest_area, out=np.ones_like(area), where=ok_faces)
        cross = _self_crossings(pts, tris)
        # WHERE the worst edges are: rest midpoint, the bones that own the two ends, their weights
        worst = np.argsort(-ratio)[:6]
        worst_rows = []
        for ei in worst:
            a_, b_ = int(edges[ei, 0]), int(edges[ei, 1])
            mid = ((rest_pts[a_] + rest_pts[b_]) / 2).round(4).tolist()
            owners = lambda vi: {group_names[j]: round(float(W2[vi, j]), 3) for j in np.nonzero(W2[vi] > 0)[0]}
            worst_rows.append({"ratio": round(float(ratio[ei]), 3), "rest_mid_m": mid, "rest_len_mm": round(float(rest_len[ei]) * 1000, 3), "a": owners(a_), "b": owners(b_)})
        rec = {"applied": applied, "edge_stretch": {"max": round(float(ratio.max()), 3), "p99": round(float(np.percentile(ratio, 99)), 3), "min": round(float(ratio.min()), 3), "worst_edges": worst_rows},
               "faces_collapsed_below_0.05": int((aratio < 0.05).sum()), "faces_spiked_above_4": int((aratio > 4.0).sum()),
               "self_crossings": {"rest": rest_cross, "posed": cross, "added": cross - rest_cross}}
        if ratio.max() > STRETCH_HARD:
            problems.append("pose %s tears an edge %.2fx" % (name, ratio.max()))
        if np.percentile(ratio, 99) > P99_HARD:
            problems.append("pose %s stretches its 99th-percentile edge %.2fx" % (name, np.percentile(ratio, 99)))
        rec["edges_over_review_%.0fx" % STRETCH_REVIEW] = int((ratio > STRETCH_REVIEW).sum())
        poses[name] = rec
        for view, cam in cams.items():
            image = boards_dir / f"pose-{name}-{view}-textured.png"
            boards[f"{name}|{view}"] = {"path": str(image), "block": render_common.render_to(image, cam, treatment="textured", allow_list=[cand.name], subject="candidate", tile="whole-character", subject_of={cand.name: "candidate"})}
        mark("pose %s: stretch max %.2f p99 %.2f, crossings +%d" % (name, ratio.max(), np.percentile(ratio, 99), cross - rest_cross))
    _apply_pose(rig, "rest")
    boards["lighting"] = render_common.lighting_block(bpy.context.scene)

    blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "RIG_BOUND_AWAITING_GARY" if not problems else "RIG_BIND_REFUSED"
    report_path = stage_report.write_stage_report(blend, "lord_z rig_bind", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "rig-bind", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(subject), "sha256": subject_sha, "bytes": subject_bytes, "object": "af_candidate", "vertices": n_verts, "faces": n_faces,
                  "eligibility": {k: eligible[k] for k in ("candidate_sha256", "repair_operation_id", "route")}, "adopted_diagnostic": eligible.get("adopted_diagnostic"), "visual": visual},
        "rig_authority": {"blend": str(rig_path), "sha256": rig_sha, "armature": ARMATURE_NAME, "bones": len(group_names), "weight_source": BODY_NAME},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "frame": {"candidate_to_master_offset_m": offset.tolist(), "rest_hash_master_frame": rest_hash_master_frame, "rest_hash_rig_frame": _coord_hash(co1), "reversible": True, "float32_residual_m": residual, "delta_to_working_body": frame_delta, "tolerance_m": FRAME_TOLERANCE_M},
        "weights": {"method": "reliability blend of the working body's nearest-face skinning (where the surfaces coincide within %.0f mm) and ARMATURE_AUTO bone heat masked to the bones the working body owns nearby (floor %.2f); %d smoothing passes at %.2f; soft shrink %.2f; top-%d; normalised" % (RELIABLE_M * 1000, OWNERSHIP_FLOOR, SMOOTH_ITERATIONS, SMOOTH_FACTOR, SHRINK, MAX_INFLUENCES),
                    "policy": {"ownership_floor": OWNERSHIP_FLOOR, "reliable_m": RELIABLE_M, "shrink": SHRINK, "smooth_iterations": SMOOTH_ITERATIONS, "smooth_factor": SMOOTH_FACTOR}, "reliability": reliability,
                    "bone_heat_unweighted": int(len(heat_unweighted)), "filled_from_working_body": filled, "kept_unmasked_heat": int(len(masked_out)), "unweighted_vertices": unweighted, "influences": {"max": int(influences.max()), "mean": round(float(influences.mean()), 3), "histogram": {str(k): int((influences == k).sum()) for k in range(0, MAX_INFLUENCES + 1)}},
                    "per_bone_vertex_counts": per_bone, "empty_bones": empty_bones, "hand_authored": False},
        "limits": {"max_influences": MAX_INFLUENCES, "stretch_hard": STRETCH_HARD, "stretch_review": STRETCH_REVIEW, "p99_hard": P99_HARD, "frame_tolerance_m": FRAME_TOLERANCE_M,
                   "why": "a tear (>= %.0fx on one edge) or a broadly stretched pose (p99 >= %.1fx) refuses; single edges over %.0fx are counted and located for Gary's visual judgement, which no number replaces" % (STRETCH_HARD, P99_HARD, STRETCH_REVIEW)},
        "poses": poses, "boards": boards, "timeline": timeline, "problems": problems, "verdict": verdict,
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path), "object": "af_candidate", "armature": rig.name, "is_bound": not problems},
        "approves": "NOTHING. A numeric pass is not a visual pass; Gary judges the pose boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
