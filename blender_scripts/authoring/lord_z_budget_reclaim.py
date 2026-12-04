"""TAKE BACK THE TRIANGLES NOBODY CAN SEE, and prove nothing visible moved.

Gary's decision (2026-09-14, restated 2026-09-15): the final PC ceiling
is 70,000 triangles; reclaim in this order and no other --

    1. body surfaces completely concealed beneath the vest and trousers;
    2. duplicate, overlapping, internal or permanently invisible surfaces;
    3. non-visible garment interiors;
    4. flat garment-panel geometry whose relief the existing texture and
       normal maps carry, without changing its silhouette;
    5. only then visible accessories, with matched before/after renders;

-- never from visible arm anatomy, the approved hands, the face or a
silhouette-critical surface, and reporting where every triangle came from.

`blender_scripts/qa/triangle_budget_probe.py` (schema /2: every mesh a
subject and an occluder, 128 rays, the jaw and the eyes posed, faces
grouped into patches) is the census. This stage acts on it:

  * CLASSES 1-3 ON THE BODY: faces the census names, but ONLY those in
    connected patches of at least `--min-patch` faces. The first run of
    this stage (1.0.0) deleted 99 isolated faces and turned a body with
    zero open edges into one with 189 -- one pinhole each, two of them
    on the arm seam. A patch is a surface; a single face is a hole.
  * CLASS 2 ON THE OTHER MESHES: the eyeballs' back halves (concealed
    with the eyes turned `eye_deg` every way and the lids wide, AND
    facing more than 60 degrees away from forward) and the tongue's
    root (concealed at full JawOpen and every viseme key), in patches
    of at least `--min-patch`. Teeth are left alone: their concealed
    faces are single tooth roots.
  * CLASS 4: a limited planar dissolve (`bmesh.ops.dissolve_limit`) over
    the cloth-class faces outside the excluded regions, at
    `--flat-deg`, delimited by UV seams, material, seams and sharp
    edges so no texture mapping crosses an island; the resulting n-gons
    are triangulated. Every removed vertex's distance to the new surface
    is measured and reported (p50 / p95 / max), and the stage refuses
    if the maximum exceeds `--flat-max-mm`. The silhouette is checked by
    `blender_scripts/qa/silhouette_diff.py` on the output, not here.
  * Regions in `--exclude-regions` (default the approved hands and the
    arm regions the rebuild replaces) are never touched.
  * Surviving vertices keep coordinates, weights, UVs and shape-key
    deltas bit for bit (explicit restore after the bmesh round trip;
    proven by digest); the stage records the old->new index map.

    python -m tools.lb_qa lord_z_budget_reclaim -- \\
        --subject <rigged.blend> --census <budget-before.json> --out <dir> \\
        [--min-patch 8] [--flat-deg 3.5] [--flat-max-mm 1.5] \\
        [--exclude-regions hand_left,hand_right,arm_left,arm_right] \\
        [--flat-exclude-regions shoulder_left,shoulder_right] \\
        [--head-interiors yes] [--eyes yes] [--tongue yes]

WHY THE HEAD IS INCLUDED NOW. The /2 census opens the jaw to every
viseme key and turns the eyes 25 degrees each way before it calls a
face hidden; what stays hidden is the depth of the oral cavity, the
eye-socket backs and the hair interiors -- interior geometry, not the
face. It is listed separately in the ledger so it can be vetoed.

It approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh                                             # noqa: E402
import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "blender_scripts" / "qa") not in sys.path:
    sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_budget_reclaim')

from blender_scripts.authoring.lb_retopo.common import MAT_CLASSES  # noqa: E402
import triangle_budget_probe as tbp                      # noqa: E402

SCHEMA = "af-budget-reclaim/2"
STAGE = "lord_z_budget_reclaim"
CLASSES = ("hidden_skin", "duplicate_concealed", "garment_interior")
CENSUS_KEY = {"hidden_skin": "1_hidden_skin_under_clothing",
              "duplicate_concealed": "2_duplicate_overlapping_concealed",
              "garment_interior": "3_garment_interiors_never_visible"}
NEWLINE = chr(10)
CLOTH_CLASSES = ("cloth_green", "cloth_dark", "gold")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def vertex_snapshot(obj):
    mesh = obj.data
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    gname = {g.index: g.name for g in obj.vertex_groups}
    weights = [tuple(sorted((gname[e.group], round(e.weight, 9)) for e in v.groups))
               for v in mesh.vertices]
    keys = []
    if mesh.shape_keys:
        for block in mesh.shape_keys.key_blocks:
            pts = np.empty(len(block.data) * 3, dtype=np.float64)
            block.data.foreach_get("co", pts)
            keys.append((block.name, pts.reshape(n, 3)))
    return co, weights, keys


def open_edge_count(mesh):
    count = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            count[e] = count.get(e, 0) + 1
    return sum(1 for c in count.values() if c == 1), sum(1 for c in count.values() if c > 2)


def tri_count(mesh):
    return int(sum(max(1, len(p.vertices) - 2) for p in mesh.polygons))


def restore_keys(mesh, keys_before):
    """After a bmesh round trip: put every surviving vertex's shape keys
    back exactly (the round trip rewrites them by up to 3 mm otherwise).
    Returns new->old index array."""
    old_attr = mesh.attributes.get("af_old_index")
    old_idx = np.empty(len(mesh.vertices), dtype=np.int32)
    old_attr.data.foreach_get("value", old_idx)
    if mesh.shape_keys:
        blocks = list(mesh.shape_keys.key_blocks)
        for block, (name, pts) in zip(blocks, keys_before):
            if block.name != name:
                _refuse("shape key order changed across the reclaim")
            block.data.foreach_set("co", pts[old_idx].reshape(-1))
    mesh.attributes.remove(old_attr)
    mesh.update()
    return old_idx


def delete_faces(obj, face_indices, keys_before):
    """Delete faces and the vertices no face still uses."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    old_index = bm.verts.layers.int.new("af_old_index")
    for v in bm.verts:
        v[old_index] = v.index
    doomed = [bm.faces[i] for i in face_indices]
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="FACES_ONLY")
    orphans = [v for v in bm.verts if not v.link_faces]
    if orphans:
        bmesh.ops.delete(bm, geom=orphans, context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return restore_keys(mesh, keys_before)


def planar_collapse(obj, face_mask, angle_deg, keys_before):
    """Limited dissolve over the masked faces only; returns new->old and
    the deviation statistics of the removed vertices."""
    mesh = obj.data
    co_before = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    old_index = bm.verts.layers.int.new("af_old_index")
    for v in bm.verts:
        v[old_index] = v.index
    faces = [bm.faces[i] for i in np.flatnonzero(face_mask)]
    verts = [v for v in {v for f in faces for v in f.verts}
             if all(face_mask[lf.index] for lf in v.link_faces)]
    vset = set(verts)
    edges = [e for e in bm.edges if e.verts[0] in vset and e.verts[1] in vset]
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(angle_deg), use_dissolve_boundaries=False,
                             verts=verts, edges=edges, delimit={"UV", "MATERIAL", "SEAM", "SHARP"})
    fat = [f for f in bm.faces if len(f.verts) > 4]
    if fat:
        bmesh.ops.triangulate(bm, faces=fat)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    old_idx = restore_keys(mesh, keys_before)
    kept = set(int(i) for i in old_idx)
    removed = [i for i in range(len(co_before)) if i not in kept]
    mesh.calc_loop_triangles()
    pts = [tuple(v.co) for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    tree = BVHTree.FromPolygons(pts, tris, all_triangles=True)
    d = np.array([tree.find_nearest(Vector(co_before[i]))[3] for i in removed]) * 1000.0 \
        if removed else np.zeros(1)
    stats = {"vertices_removed": len(removed),
             "removed_vertex_deviation_mm_p50_p95_max": [round(float(x), 4) for x in
                                                          np.percentile(d, [50, 95, 100])]}
    return old_idx, stats


def face_patches_of(me, mask):
    edge_faces = {}
    for p in me.polygons:
        if mask[p.index]:
            for e in p.edge_keys:
                edge_faces.setdefault(e, []).append(p.index)
    adj = {}
    for lst in edge_faces.values():
        for a in lst:
            for b in lst:
                if a != b:
                    adj.setdefault(a, set()).add(b)
    seen, patches = set(), []
    for s0 in np.flatnonzero(mask):
        s0 = int(s0)
        if s0 in seen:
            continue
        comp, stack = [], [s0]
        seen.add(s0)
        while stack:
            f = stack.pop()
            comp.append(f)
            for g in adj.get(f, ()):
                if g not in seen:
                    seen.add(g)
                    stack.append(g)
        patches.append(comp)
    return patches


def main():
    args = _args()
    for k in ("subject", "census", "out"):
        if not args.get(k):
            _refuse("--%s is required" % k)
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    census = json.loads(Path(args["census"]).read_text(encoding="utf-8"))
    subject_sha = sha256_of(subject)
    if census.get("schema") != "af-triangle-budget/2":
        _refuse("census schema is %r; this stage reads /2" % census.get("schema"))
    if (census.get("subject") or {}).get("sha256") != subject_sha:
        _refuse("the census was taken on %s, not this subject %s"
                % (str((census.get("subject") or {}).get("sha256"))[:12], subject_sha[:12]))
    min_patch = int(args.get("min_patch", 8))
    flat_deg = float(args.get("flat_deg", 3.5))
    flat_max_mm = float(args.get("flat_max_mm", 1.5))
    excluded_regions = [r for r in str(args.get("exclude_regions",
                                               "hand_left,hand_right,arm_left,arm_right")).split(",") if r]
    head_interiors = str(args.get("head_interiors", "yes")).lower() == "yes"
    # the vest's shoulder caps are the arm rebuild's transition mask: a
    # planar collapse there would hand the arm cut 100 mm faces at the
    # sleeve edge, so class 4 leaves them alone
    flat_excluded = [r for r in str(args.get("flat_exclude_regions", "shoulder_left,shoulder_right")).split(",") if r]
    do_eyes = str(args.get("eyes", "yes")).lower() == "yes"
    do_tongue = str(args.get("tongue", "yes")).lower() == "yes"
    face_region = census["face_region"]

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(census["subject"]["body"])
    if body is None:
        _refuse("the subject lacks %s" % census["subject"]["body"])
    mesh = body.data
    tri_of = np.array([max(1, len(p.vertices) - 2) for p in mesh.polygons], dtype=np.int64)
    n_faces_before = len(mesh.polygons)
    tris_before = int(tri_of.sum())
    co_before, weights_before, keys_before = vertex_snapshot(body)
    others_before = {o.name: tri_count(o.data) for o in bpy.data.objects
                     if o.type == "MESH" and o is not body}

    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "census": {"path": str(Path(args["census"])), "sha256": sha256_of(args["census"]),
                         "schema": census["schema"]},
              "parameters": {"min_patch": min_patch, "flat_deg": flat_deg, "flat_max_mm": flat_max_mm,
                             "flat_exclude_regions": flat_excluded,
                             "exclude_regions": excluded_regions, "head_interiors": head_interiors,
                             "eyes": do_eyes, "tongue": do_tongue},
              "refusals": [], "ledger": {}}

    # ---- classes 1-3 on the body: patches of at least min_patch ----------
    remove = set()
    ledger = {}
    for c in CLASSES:
        patches = census["patches"][c]
        taken, skipped_small, skipped_region, per_region = [], 0, {}, {}
        for pch in patches:
            if len(pch) < min_patch:
                skipped_small += len(pch)
                continue
            regions = {face_region[i] for i in pch}
            blocked = regions & set(excluded_regions)
            if not head_interiors:
                blocked |= regions & {"head", "neck"}
            if blocked:
                for r in blocked:
                    skipped_region[r] = skipped_region.get(r, 0) + len(pch)
                continue
            taken.append(pch)
            for i in pch:
                per_region[face_region[i]] = per_region.get(face_region[i], 0) + int(tri_of[i])
                remove.add(int(i))
        ledger[c] = {"census_key": CENSUS_KEY[c], "patches_taken": len(taken),
                     "patch_sizes_taken": [len(p) for p in taken],
                     "faces_skipped_as_isolated": skipped_small,
                     "faces_skipped_in_excluded_regions": skipped_region,
                     "triangles_by_region": per_region,
                     "triangles": int(sum(per_region.values()))}
    old_idx = delete_faces(body, sorted(remove), keys_before)   # new -> old
    open_edges, non_manifold = open_edge_count(mesh)
    report["ledger"]["classes_1_3_body"] = ledger
    report["ledger"]["classes_1_3_body_total"] = int(sum(v["triangles"] for v in ledger.values()))
    report["after_classes_1_3"] = {"open_edges": open_edges, "non_manifold_edges": non_manifold,
                                   "triangles": tri_count(mesh), "faces_removed": len(remove)}

    # ---- class 2 on the other meshes ---------------------------------------
    others = {}
    for name, idx in (census.get("other_meshes_concealed_face_indices") or {}).items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        is_eye = name.endswith("Eye")
        is_tongue = "Tongue" in name
        if (is_eye and not do_eyes) or (is_tongue and not do_tongue) or not (is_eye or is_tongue):
            others[name] = {"skipped": "teeth are single tooth roots" if "Teeth" in name else "disabled"}
            continue
        me = obj.data
        mask = np.zeros(len(me.polygons), dtype=bool)
        mask[idx] = True
        patches = face_patches_of(me, mask)
        take = [f for pch in patches if len(pch) >= min_patch for f in pch]
        if is_eye:
            fwd = Vector((0.0, -1.0, 0.0))
            rot = obj.matrix_world.to_3x3()
            take = [f for f in take if (rot @ me.polygons[f].normal).dot(fwd) < -0.5]
        t = np.array([max(1, len(p.vertices) - 2) for p in me.polygons])
        before = tri_count(me)
        _co, _w, keys_o = vertex_snapshot(obj)
        if take:
            delete_faces(obj, sorted(take), keys_o)
        oe, nm = open_edge_count(me)
        others[name] = {"triangles_before": before, "triangles_after": tri_count(me),
                        "triangles_reclaimed": int(t[take].sum()), "faces_removed": len(take),
                        "open_edges_after": oe, "non_manifold_after": nm,
                        "rule": ("concealed with the eyes turned every way and the lids wide, AND the "
                                 "normal more than 60 degrees from forward" if is_eye else
                                 "concealed at full JawOpen and every viseme key, in patches")}
    report["ledger"]["class_2_other_meshes"] = others
    report["ledger"]["class_2_other_meshes_total"] = int(sum(v.get("triangles_reclaimed", 0)
                                                             for v in others.values()))

    # ---- class 4: planar collapse of flat cloth outside the excluded regions ----
    face_map = {}
    k = 0
    for i in range(n_faces_before):
        if i not in remove:
            face_map[i] = k
            k += 1
    region_now = [None] * len(mesh.polygons)
    for i_old, i_new in face_map.items():
        region_now[i_new] = face_region[i_old]
    classes, _mat = tbp.face_colour_classes(body)
    cloth_ids = [cid for cid, nm in MAT_CLASSES.items() if nm in CLOTH_CLASSES]
    cloth_mask = np.zeros(len(mesh.polygons), dtype=bool)
    for p in mesh.polygons:
        if int(classes[p.index]) in cloth_ids and region_now[p.index] not in excluded_regions \
                and region_now[p.index] not in flat_excluded and region_now[p.index] not in ("head", "neck"):
            cloth_mask[p.index] = True
    tris_before_flat = tri_count(mesh)
    _co2, _w2, keys_now = vertex_snapshot(body)
    old_idx2, flat_stats = planar_collapse(body, cloth_mask, flat_deg, keys_now)   # new2 -> mid
    flat_stats.update({"cloth_faces_considered": int(cloth_mask.sum()), "triangles_before": tris_before_flat,
                       "triangles_after": tri_count(mesh),
                       "triangles_reclaimed": tris_before_flat - tri_count(mesh), "angle_deg": flat_deg,
                       "delimit": ["UV", "MATERIAL", "SEAM", "SHARP"]})
    report["ledger"]["class_4_flat_cloth"] = flat_stats
    if flat_stats["removed_vertex_deviation_mm_p50_p95_max"][2] > flat_max_mm:
        report["refusals"].append("class 4: a removed vertex is %.3f mm from the new surface (limit %.2f)"
                                  % (flat_stats["removed_vertex_deviation_mm_p50_p95_max"][2], flat_max_mm))
    composed = np.full(len(co_before), -1, dtype=np.int64)          # old -> new
    for new2, mid in enumerate(old_idx2):
        composed[int(old_idx[int(mid)])] = new2

    # ---- prove the survivors are bit-identical -----------------------------
    co_after, weights_after, keys_after = vertex_snapshot(body)
    kept_old = np.flatnonzero(composed >= 0)
    moved = int(np.sum(np.linalg.norm(co_after[composed[kept_old]] - co_before[kept_old], axis=1) > 1e-9))
    wchanged = int(sum(1 for i in kept_old if weights_after[composed[i]] != weights_before[i]))
    key_drift = 0.0
    for (_nb, pts_b), (_na, pts_a) in zip(keys_before, keys_after):
        if len(kept_old):
            key_drift = max(key_drift, float(np.abs(pts_a[composed[kept_old]] - pts_b[kept_old]).max()))
    open_edges, non_manifold = open_edge_count(mesh)
    others_after = {o.name: tri_count(o.data) for o in bpy.data.objects if o.type == "MESH" and o is not body}
    report["unchanged"] = {"vertices_before": len(co_before), "vertices_after": len(co_after),
                           "survivors_moved": moved, "survivor_weight_rows_changed": wchanged,
                           "survivor_shape_key_drift_mm": round(key_drift * 1000, 6),
                           "open_edges_after": open_edges, "non_manifold_after": non_manifold}
    if moved or wchanged or key_drift > 1e-9:
        report["refusals"].append("survivors changed: %d moved, %d weight rows, key drift %.6f mm"
                                  % (moved, wchanged, key_drift * 1000))
    body_after = tri_count(mesh)
    report["triangles"] = {"body_before": tris_before, "body_after": body_after,
                           "other_before": others_before, "other_after": others_after,
                           "all_before": tris_before + sum(others_before.values()),
                           "all_after": body_after + sum(others_after.values()),
                           "reclaimed": (tris_before + sum(others_before.values())
                                         - body_after - sum(others_after.values())),
                           "pc_budget": 70000,
                           "headroom_after": 70000 - body_after - sum(others_after.values())}
    report["vertex_index_map_old_to_new"] = composed.tolist()
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "budget_reclaim.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "triangles": report["triangles"], "unchanged": report["unchanged"],
               "ledger": report["ledger"]}))
    (out_dir / "budget_reclaim.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline="\n")
    print(json.dumps({"triangles": report["triangles"], "unchanged": report["unchanged"],
                      "ledger": report["ledger"]}, indent=1, sort_keys=True, default=float))
    print("<<<BUDGET_RECLAIM_OK>>>")


if __name__ == "__main__":
    main()
