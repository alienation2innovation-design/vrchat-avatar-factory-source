"""Restore a region's rest form towards its approved source -- coordinates only.

GENERIC production stage for the design in
`docs/r14/evidence/replay-r1/limbs/03-rest-form-plan.md` ("Palm
restoration", R1-R6). It knows no character: bone names come from the
anatomy contract and the side, the region from a part table keyed by
segment, the source and its registration from the arguments, and every
number it moves by is MEASURED on the candidate against the mapped source.

    blender -b --python blender_scripts/authoring/limb/rest_form_restore.py -- \\
        --subject <candidate.blend> --out <dir> --mesh <object> --armature <object> \\
        --anatomy <contract.json> --side Left|Right|Left,Right --part hand-palm \\
        --source <model.glb|master.blend> [--source-mesh <object>] \\
        --registration Left=<registration.json>,Right=<registration.json> \\
        [--cap-mm <float>] [--margin-rings 2] [--subdivide 0|1] \\
        [--search-mm 30] [--stations 11] [--ceiling <triangles>]

THE STEPS, each measured and recorded in `<out>/rest_form_restore.json`:

  R1 region     core = vertices whose DOMINANT deform group is the part's
                bone (digits dominate their own vertices and fall out),
                between the segment frame's origin plane and its distal
                plane (for the palm: the wrist crease and the MCP row, from
                `factory.limbs.frames.hand_frame_from_rig`). Margin = within
                `--margin-rings` edge hops outside the core, smoothstep by
                hop; margin vertices proximal of the origin plane are frozen
                (the crease is a boundary). Everything else is FROZEN.
  R2 thickness  the source (GLB or .blend) is mapped INTO candidate metres
                by the side's registration (`p_c = linear @ p_src + offset`),
                a BVH is built on it, and every region vertex is ray-cast
                along +/- its normal; the nearer hit is the signed gap. The
                cap is 2 x p95(|gap|) over the core unless `--cap-mm` is
                given (then RECORDED as supplied). Core moves by its gap,
                margin by weight x gap. REFUSED: any move over the cap;
                more than 5 % of the core with no hit within 3 x cap.
  R3 subdivide  only with `--subdivide 1`: one `bmesh.ops.subdivide_edges`
                (cuts=1) of the core faces, then R1 and R2 AGAIN on the
                subdivided mesh. BUDGET FIRST: the depsgraph-evaluated
                triangles of EVERY mesh object in the file are counted
                (`factory.limbs.budget`; the ceiling is `--ceiling` or the
                integration stage's, its origin recorded) and the cut is
                REFUSED before it is made when the projected total would
                exceed the ceiling, and again after it when the measured
                total does. SHAPE KEYS: the bmesh is loaded with every key as
                a layer; afterwards every new vertex's coordinates, its
                offset from the Basis in every key and its deform weights
                are WRITTEN as the mean of its parents' (the two ends of its
                edge; the corners of a grid-filled quad), weights
                normalised, and PROVED: original vertices bit-identical in
                coordinates, every key and every weight; new vertices within
                float32 of the rule; every new face on its parent's material
                with its corner UVs the parents' means and its UV centroid
                inside the parent's UV polygon (`factory.limbs.subdivision`).
                A vertex whose parents cannot be proven is a refusal, never
                a guess. Region self-intersection is counted BEFORE the cut
                on the original faces and on the SAME subdivided face set
                before and after the restore.
  R4 freeze     every frozen vertex bit-identical (exact float32 compare;
                after a subdivision also the pass-1 frozen originals by
                index, and the index-free set proof); UV corners, face
                materials, material slots, shape keys, vertex groups and
                weights digested before and after (`factory.limbs.proofs`).
                REFUSED on any difference a coordinate-only move (or, under
                R3, the proven subdivision transfer) cannot explain.
  R5 texture    UVs never change, so the texel assignment per face is
                unchanged; what a move implies is the distance each touched
                face's centroid travelled from where its texels were baked.
                Judged with `hand_attach.backprojection_verdict` (the limit
                already bound for the hands). REFUSED on its problems.
  R6 record     `<out>/rigged.blend` (a saved COPY; the subject is never
                saved) and the JSON: inputs with sha256, region counts and a
                membership dump per side, the cap and its derivation, move
                statistics, the section census of the segment BEFORE and
                AFTER in the candidate's own frame (11 stations, mm) with
                ratios against the mapped source census in the SAME frame,
                the triangle ledger (subject AND whole file, before,
                projected, after the cut, after), the proofs, and
                `refusals[]`.

Any refusal: `refusals` is non-empty, NO rigged.blend is written, exit 1.
An uncaught exception is recorded as a refusal the same way. Nothing here
approves appearance; Gary judges the matched views.
"""
from __future__ import annotations

import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.limbs import anatomy as limb_anatomy   # noqa: E402
from factory.limbs import budget as limb_budget     # noqa: E402
from factory.limbs import frames as limb_frames     # noqa: E402
from factory.limbs import proofs                    # noqa: E402
from factory.limbs import restore                   # noqa: E402
from factory.limbs import sections                  # noqa: E402
from factory.limbs import subdivision as limb_subdiv  # noqa: E402

SCHEMA = "af-rest-form-restore/1"
STAGE = "limb rest_form_restore"
M_TO_MM = 1000.0

#: Transfer-proof tolerances of the subdivision (R3), all recorded in the
#: ledger. Coordinates and key offsets are float32 in the host, so a
#: rule stated in float64 and written back can differ by rounding of the
#: order 1e-7 m at metre scale; 1e-6 m is ten times that and a thousandth
#: of the smallest move the evaluated-surface proof registers.
SUBDIV_PARENT_TOL_M = 1e-6
SUBDIV_KEY_TOL_M = 1e-6
SUBDIV_WEIGHT_TOL = 1e-6
SUBDIV_UV_TOL = 1e-6

#: part -> (segment in `factory.limbs.anatomy`, what the segment's frame is)
PARTS = {"hand-palm": {"segment": "hand",
                       "frame": "hand_frame_from_rig: origin = palm bone head (wrist), "
                                "distal = centroid of the non-opposable digits' MCP heads"}}

DEFAULTS = {"margin_rings": 2, "subdivide": 0, "search_mm": 30.0, "stations": 11}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _registrations(spec: str, sides) -> dict:
    """`Left=<path>,Right=<path>`, or one bare path when one side is asked."""
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            side, path = item.split("=", 1)
            out[side.strip()] = Path(path.strip()).resolve()
        elif len(sides) == 1 and not out:
            out[sides[0]] = Path(item).resolve()
        else:
            raise ValueError("--registration needs Side=<path> per side when more than one "
                             "side is asked: %r" % spec)
    missing = [s for s in sides if s not in out]
    if missing:
        raise ValueError("--registration has no entry for side(s) %s" % missing)
    return out


def _ceiling(args):
    """(ceiling, origin). `--ceiling` when given; else the platform budget the
    hands were integrated under, imported LAZILY from the integration stage
    and recorded by its module path -- a budget, not a character constant,
    but it lives there today. (None, why) when neither is available."""
    if args.get("ceiling"):
        return int(args["ceiling"]), "--ceiling"
    try:
        from blender_scripts.authoring.lord_z import hand_integration as HI
    except Exception as e:                                   # recorded, judged by the caller
        return None, "unavailable: %s: %s" % (type(e).__name__, e)
    return int(HI.CEILING), "blender_scripts/authoring/lord_z/hand_integration.CEILING"


def _file_triangle_census(subject_name):
    """Depsgraph-EVALUATED triangle count of EVERY mesh object linked to a
    scene -- what an export or a render of this file carries, not the
    subject alone -- beside each object's base count and modifier stack.
    Mesh objects linked to no scene are listed separately and NOT counted:
    they leave with no export. Returns (counted rows, unlinked rows)."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    rows, unlinked = [], []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        o.data.calc_loop_triangles()
        base = int(len(o.data.loop_triangles))
        row = {"name": o.name, "base_triangles": base, "vertices": int(len(o.data.vertices)),
               "modifiers": [m.type for m in o.modifiers], "subject": o.name == subject_name,
               "shape_key_blocks": (len(o.data.shape_keys.key_blocks)
                                    if o.data.shape_keys is not None else 0)}
        if not o.users_scene:
            row["triangles"] = base
            row["counted"] = False
            unlinked.append(row)
            continue
        ev = o.evaluated_get(dg)
        em = ev.to_mesh()
        try:
            em.calc_loop_triangles()
            row["triangles"] = int(len(em.loop_triangles))
        finally:
            ev.to_mesh_clear()
        row["evaluated_differs_from_base"] = row["triangles"] != base
        rows.append(row)
    return rows, unlinked


def _file_budget(subject_name, ceiling, ceiling_from):
    rows, unlinked = _file_triangle_census(subject_name)
    if ceiling is None:
        b = {"total": sum(r["triangles"] for r in rows), "ceiling": None, "spare": None,
             "within": None, "objects": len(rows),
             "by_object": {r["name"]: {k: v for k, v in r.items() if k != "name"} for r in rows}}
    else:
        b = limb_budget.triangle_budget(rows, ceiling)
    b["ceiling_from"] = ceiling_from
    b["counted"] = "depsgraph-evaluated triangles of every mesh object linked to a scene"
    b["unlinked_not_counted"] = unlinked
    return b


def _core_face_projection(me, core):
    """Sizes of the faces wholly in the core, and how many (face, edge)
    incidences OUTSIDE the core share a cut edge -- the inputs of
    `budget.projected_triangles` -- read off the mesh before any cut."""
    sizes: dict = {}
    cut = set()
    core_faces = []
    for p in me.polygons:
        if all(core[v] for v in p.vertices):
            sizes[len(p.vertices)] = sizes.get(len(p.vertices), 0) + 1
            cut.update(tuple(sorted(k)) for k in p.edge_keys)
            core_faces.append(p.index)
    core_set = set(core_faces)
    adjacent = 0
    for p in me.polygons:
        if p.index in core_set:
            continue
        adjacent += sum(1 for k in p.edge_keys if tuple(sorted(k)) in cut)
    return sizes, len(cut), adjacent


# --------------------------------------------------------------------------
# host reads
# --------------------------------------------------------------------------

def _read_source(path: Path, mesh_name):
    """(V, F, note) of the source in its OWN units, read in an EMPTY file so
    nothing of it is saved with the candidate. GLB: imported, welded and
    matrix-baked exactly as the registration stage read it
    (`qa/hand_source_registration.py`). .blend: the named mesh, or the single
    one, matrix-baked."""
    import bmesh
    import bpy
    bpy.ops.wm.read_homefile(use_empty=True)
    if path.suffix.lower() in (".glb", ".gltf"):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(path))
        objs = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
        how = "gltf import, remove_doubles at 1e-5 x max dimension, matrix baked"
    else:
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        objs = [o for o in bpy.data.objects if o.type == "MESH"]
        how = "blend open, matrix baked"
    if mesh_name:
        objs = [o for o in objs if o.name == mesh_name]
        if not objs:
            raise ValueError("source has no mesh object %r" % mesh_name)
    elif path.suffix.lower() not in (".glb", ".gltf") and len(objs) != 1:
        raise ValueError("source .blend has %d meshes; pass --source-mesh: %s"
                         % (len(objs), [o.name for o in objs]))
    V, F, base = [], [], 0
    for o in objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        if path.suffix.lower() in (".glb", ".gltf"):
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(max(o.dimensions)) * 1e-5)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.verts.index_update()
        M = np.array(o.matrix_world, dtype=np.float64)
        v = np.array([tuple(x.co) for x in bm.verts], dtype=np.float64) @ M[:3, :3].T + M[:3, 3]
        f = np.array([[x.index for x in face.verts] for face in bm.faces], dtype=np.int64)
        bm.free()
        V.append(v)
        F.append(f + base)
        base += len(v)
    if not V:
        raise ValueError("source %s has no mesh" % path)
    return np.vstack(V), np.vstack(F), {"read_as": how, "objects": [o.name for o in objs]}


def _mesh_arrays(obj):
    """Local float32 co (n,3), world float64 points, triangles, edges, loop count."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world, dtype=np.float64)
    world = co.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    edges = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", edges)
    return co, world, tris.reshape(-1, 3), edges.reshape(-1, 2)


def _dominant_groups(obj):
    """Per vertex: the NAME of its heaviest deform group (None if unweighted)."""
    names = {g.index: g.name for g in obj.vertex_groups}
    out = np.full(len(obj.data.vertices), None, dtype=object)
    for v in obj.data.vertices:
        best, bw = None, 0.0
        for g in v.groups:
            if g.weight > bw:
                bw, best = g.weight, names.get(g.group)
        out[v.index] = best
    return out


def _rest_bones_world(arm):
    """bone -> (head, tail) of the REST bone in world metres."""
    M = np.array(arm.matrix_world, dtype=np.float64)
    out = {}
    for b in arm.data.bones:
        out[b.name] = (M[:3, :3] @ np.array(b.head_local) + M[:3, 3],
                       M[:3, :3] @ np.array(b.tail_local) + M[:3, 3])
    return out


def _posed_bones(arm):
    from mathutils import Matrix
    return [pb.name for pb in arm.pose.bones if pb.matrix_basis != Matrix.Identity(4)]


def _signed_hits(tree, points, normals, search_m):
    """Signed distance along each normal to the nearer BVH hit (NaN: none)."""
    from mathutils import Vector
    out = np.full(len(points), np.nan, dtype=np.float64)
    for k, (p, n) in enumerate(zip(points, normals)):
        if not np.linalg.norm(n) > 0.0:
            continue
        o, d = Vector(p.tolist()), Vector(n.tolist())
        fwd = tree.ray_cast(o, d, search_m)
        back = tree.ray_cast(o, -d, search_m)
        df = fwd[3] if fwd[0] is not None else None
        db = back[3] if back[0] is not None else None
        if df is None and db is None:
            continue
        if db is None or (df is not None and df <= db):
            out[k] = float(df)
        else:
            out[k] = -float(db)
    return out


def _census(V_m, F, frame_m, stations):
    fr = limb_frames.SegmentFrame(frame_m.segment, frame_m.side, frame_m.origin * M_TO_MM,
                                  frame_m.axis, frame_m.flexion, frame_m.depth,
                                  frame_m.length * M_TO_MM, frame_m.flexion_source,
                                  dict(frame_m.notes, scaled_by=M_TO_MM))
    return sections.census(V_m * M_TO_MM, F, fr, stations, "mm")


def _ratios(subject, reference):
    try:
        return [r.to_json() for r in sections.ratios(subject, reference)]
    except sections.SectionError as e:
        return {"comparable": False, "why": str(e)}


def _newly_invalid(before, after):
    out = []
    for b, a in zip(before.stations, after.stations):
        if b.validity.ok and not a.validity.ok:
            out.append({"fraction": b.fraction, "reasons": list(a.validity.reasons)})
    return out


# --------------------------------------------------------------------------
# one R1+R2 pass over the current mesh
# --------------------------------------------------------------------------

def _pass(obj, arm, contract, sides, part, regs, sources, search_m, margin_rings, cap_supplied_m,
          stations, label, smooth_iterations=3):
    """R1 and R2 on the mesh as it is now. Returns (record, combined plan or None)."""
    from mathutils.bvhtree import BVHTree
    co, world, F, edges = _mesh_arrays(obj)
    dominant = _dominant_groups(obj)
    normals = restore.vertex_normals(world, F)
    n = len(world)
    disp = np.zeros(n, dtype=np.float64)
    hops_all = np.full(n, -1, dtype=np.int64)
    weights_all = np.zeros(n, dtype=np.float64)
    core_all = np.zeros(n, dtype=bool)
    hits_all = np.full(n, np.nan, dtype=np.float64)
    record = {"label": label, "vertices": int(n), "triangles": int(len(F)), "sides": {},
              "refusals": []}
    frames_by_side = {}
    bones = _rest_bones_world(arm)
    for side in sides:
        rec = {"refusals": []}
        record["sides"][side] = rec
        try:
            anat = limb_anatomy.from_contract(contract, side)
            seg = anat.segments[PARTS[part]["segment"]]
            missing = limb_anatomy.check_rig(anat, bones)
            need = {seg.axis_bone, *(b for chain in anat.digits.values() for b in chain[:1])}
            if need & set(missing):
                raise limb_frames.FrameError("rig lacks %s" % sorted(need & set(missing)))
            opposable = tuple(d["name"] for d in (contract.get("hands") or {}).get("digits", [])
                              if d.get("opposable"))
            frame = limb_frames.hand_frame_from_rig(bones, side, seg.axis_bone, anat.digits,
                                                    exclude=opposable, segment_name=seg.name)
        except (limb_anatomy.AnatomyError, limb_frames.FrameError, KeyError) as e:
            rec["refusals"].append("frame: %s" % e)
            continue
        frames_by_side[side] = frame
        rec["region_bone"] = seg.axis_bone
        rec["frame"] = frame.to_json()
        rec["frame_is"] = PARTS[part]["frame"]
        station = ((world - frame.origin) @ frame.axis) / frame.length
        core = restore.core_mask(dominant == seg.axis_bone, station)
        if not core.any():
            rec["refusals"].append("region core is empty: no vertex is dominated by %s between "
                                   "station 0 and 1 of the %s frame" % (seg.axis_bone, seg.name))
            continue
        if (station[core] < 0.0).any():
            rec["refusals"].append("region core crosses the origin (wrist crease) plane")
            continue
        if (core & core_all).any():
            rec["refusals"].append("region core overlaps another side's region")
            continue
        hops = restore.hop_counts(core, edges, margin_rings)
        proximal = (hops > 0) & (station < 0.0)
        hops[proximal] = -1
        weights = restore.margin_weights(hops, margin_rings)
        region = hops >= 0
        rec["region"] = {"core": int(core.sum()), "margin": int((hops > 0).sum()),
                         "frozen": int((hops < 0).sum()),
                         "margin_excluded_proximal_of_crease": int(proximal.sum()),
                         "core_station_range": [float(station[core].min()), float(station[core].max())],
                         "margin_rings": margin_rings,
                         "margin_weights_by_hop": {int(h): float(restore.margin_weights(np.array([h]), margin_rings)[0])
                                                   for h in range(1, margin_rings + 1)},
                         "dominant_groups_in_region": sorted({str(g) for g in dominant[region]})}
        rec["membership"] = {"core": np.flatnonzero(core).tolist(),
                             "margin": {int(i): int(hops[i]) for i in np.flatnonzero(hops > 0)}}
        # R2: the source mapped into candidate metres, hit along the normals
        Vs, Fs = sources[side]
        tree = BVHTree.FromPolygons([tuple(p) for p in Vs], [tuple(int(i) for i in f) for f in Fs],
                                    all_triangles=True)
        hits = np.full(n, np.nan)
        idx = np.flatnonzero(region)
        hits[idx] = _signed_hits(tree, world[idx], normals[idx], search_m)
        # low-pass the hit field over the region: thickness is restored, the
        # source's creases are not chased vertex by vertex into folds
        raw_hits = hits.copy()
        hits = restore.smooth_hits(hits, edges, region, smooth_iterations)
        fin = np.isfinite(raw_hits) & np.isfinite(hits)
        rec["hit_smoothing"] = {"iterations": int(smooth_iterations),
                                "raw_hit_abs_p95_mm": round(float(np.percentile(np.abs(raw_hits[fin]), 95)) * M_TO_MM, 3),
                                "smoothed_hit_abs_p95_mm": round(float(np.percentile(np.abs(hits[fin]), 95)) * M_TO_MM, 3),
                                "max_change_by_smoothing_mm": round(float(np.abs(hits[fin] - raw_hits[fin]).max()) * M_TO_MM, 3)}
        try:
            cap = restore.derive_cap(hits, core, cap_supplied_m)
        except restore.RestoreError as e:
            rec["refusals"].append("cap: %s" % e)
            continue
        plan = restore.plan_moves(world, normals, hits, weights, core, cap)
        rec["cap_m"] = cap.to_json()
        rec["cap_mm"] = cap.value * M_TO_MM
        rec["search_m"] = search_m
        rec["search_bounds_reach"] = bool(search_m < plan.stats["missing_reach"])
        rec["moves"] = plan.to_json()
        rec["moves_mm"] = ({k: v * M_TO_MM for k, v in plan.stats["move_abs"].items()}
                           if plan.stats["move_abs"] else None)
        rec["refusals"].extend(plan.refusals)
        rec["census_before"] = _census(world, F, frame, stations).to_json()
        rec["census_source_mapped"] = _census(Vs, Fs, frame, stations).to_json()
        rec["ratios_before_vs_source"] = _ratios(sections.Census.from_json(rec["census_before"]),
                                                 sections.Census.from_json(rec["census_source_mapped"]))
        disp += plan.displacement
        hops_all = np.where(region, hops, hops_all)
        weights_all = np.where(region, weights, weights_all)
        core_all |= core
        hits_all = np.where(region, hits, hits_all)
    for side, rec in record["sides"].items():
        record["refusals"].extend("%s: %s" % (side, r) for r in rec["refusals"])
    plan = {"co": co, "world": world, "F": F, "edges": edges, "normals": normals, "disp": disp,
            "hops": hops_all, "weights": weights_all, "core": core_all, "hits": hits_all,
            "frames": frames_by_side, "dominant": dominant}
    return record, plan


def _key_array(kb):
    """A shape key block's coordinates as (n, 3) float64."""
    a = np.empty(len(kb.data) * 3, dtype=np.float64)
    kb.data.foreach_get("co", a)
    return a.reshape(-1, 3)


def _evaluated_world(obj):
    """World positions of the DEPSGRAPH-EVALUATED mesh (what renders, exports
    and skins), index-aligned with the base mesh when no modifier changes
    the vertex count. Read this, never the arrays a stage wrote."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    em = ev.to_mesh()
    try:
        M = np.array(obj.matrix_world, dtype=np.float64)
        V = np.array([v.co[:] for v in em.vertices], dtype=np.float64)
        return V @ M[:3, :3].T + M[:3, 3]
    finally:
        ev.to_mesh_clear()


def _region_crossings(P, reg_faces):
    """Non-adjacent crossing face pairs among `reg_faces` at positions `P`,
    and up to twelve of their centroids in mm."""
    from mathutils.bvhtree import BVHTree
    if not reg_faces:
        return 0, []
    tree = BVHTree.FromPolygons([tuple(p) for p in P], reg_faces, all_triangles=True)
    seen, n_cross, where = set(), 0, []
    for a_, b_ in tree.overlap(tree):
        if a_ == b_ or (b_, a_) in seen:
            continue
        seen.add((a_, b_))
        if set(reg_faces[a_]) & set(reg_faces[b_]):
            continue
        n_cross += 1
        if len(where) < 12:
            c_ = np.mean([P[i] for i in reg_faces[a_]], axis=0)
            where.append([round(float(x) * 1000, 1) for x in c_])
    return n_cross, where


def _co32(me):
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def _key_array32(kb):
    a = np.empty(len(kb.data) * 3, dtype=np.float32)
    kb.data.foreach_get("co", a)
    return a.reshape(-1, 3)


def _weight_tables(me):
    """Per vertex: {group index: weight} exactly as the host holds it."""
    return [{int(g.group): float(g.weight) for g in v.groups} for v in me.vertices]


def _face_records(me):
    """Per polygon: (vertex tuple, material index, corner UVs of the active
    layer as float32 pairs or None), read with foreach_get."""
    n_loops, n_polys = len(me.loops), len(me.polygons)
    lv = np.empty(n_loops, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    starts = np.empty(n_polys, dtype=np.int32)
    totals = np.empty(n_polys, dtype=np.int32)
    mats = np.empty(n_polys, dtype=np.int32)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", totals)
    me.polygons.foreach_get("material_index", mats)
    uvl = me.uv_layers.active if me.uv_layers else None
    uv = None
    if uvl is not None:
        uv = np.empty(n_loops * 2, dtype=np.float32)
        uvl.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
    out = []
    for i in range(n_polys):
        s, t = int(starts[i]), int(totals[i])
        out.append((tuple(int(v) for v in lv[s:s + t]), int(mats[i]),
                    None if uv is None else [(uv[j, 0], uv[j, 1]) for j in range(s, s + t)]))
    return out


def _subdivide_core(obj, core, refusals):
    """R3: subdivide every edge of a face whose vertices are all core, once,
    WITH the mesh's shape keys, weights and UVs carried by a stated rule and
    proven. Faces that were triangles stay triangles. Returns the ledger;
    appends to `refusals` and leaves the mesh wherever it got to (the
    driver writes nothing on a refusal)."""
    import bmesh
    from mathutils.kdtree import KDTree
    me = obj.data
    n_old = len(me.vertices)
    key_blocks = list(me.shape_keys.key_blocks) if me.shape_keys is not None else []
    ledger = {"tolerances": {"parent_geometry_m": SUBDIV_PARENT_TOL_M, "key_offset_m": SUBDIV_KEY_TOL_M,
                             "weight": SUBDIV_WEIGHT_TOL, "uv": SUBDIV_UV_TOL},
              "rule": "every attribute of a new vertex is the mean of its parents' (weights "
                      "normalised); a new corner's UV is the mean of its parents' corners in "
                      "the parent face"}

    # ---- BEFORE: everything the transfer must preserve or derive from
    co0 = _co32(me)
    keys0 = {kb.name: _key_array32(kb) for kb in key_blocks}
    if key_blocks:
        basis_name = key_blocks[0].name
        d = np.abs(keys0[basis_name].astype(np.float64) - co0.astype(np.float64)).max()
        ledger["basis_vs_coordinates_max_diff_m"] = float(d)
        if d > 0.0:
            refusals.append("subdivide: the Basis key differs from the coordinates by %.6g m; the "
                            "plan was measured on the coordinates and the evaluated surface follows "
                            "the keys, so the two are not one surface" % d)
            return ledger
    weights0 = _weight_tables(me)
    faces0 = _face_records(me)
    was_tris = all(len(f[0]) == 3 for f in faces0)

    # ---- bmesh with every key as a layer
    bm = bmesh.new()
    if key_blocks:
        bm.from_mesh(me, use_shape_key=True, shape_key_index=0)
    else:
        bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    ledger["shape_layers_loaded"] = [layer.name for layer in bm.verts.layers.shape]
    ledger["shape_layers_match_blocks"] = ledger["shape_layers_loaded"] == [kb.name for kb in key_blocks]
    orig_verts = list(bm.verts)
    orig_co_before = np.array([v.co[:] for v in orig_verts], dtype=np.float64)
    faces = [f for f in bm.faces if all(core[v.index] for v in f.verts)]
    edges = list({e for f in faces for e in f.edges})
    if not edges:
        refusals.append("subdivide: no face lies wholly in the core")
        bm.free()
        return ledger
    cut = [(e, int(e.verts[0].index), int(e.verts[1].index)) for e in edges]
    sizes: dict = {}
    for f in faces:
        sizes[len(f.verts)] = sizes.get(len(f.verts), 0) + 1
    ledger.update({"faces_subdivided": len(faces), "core_faces_by_size": sizes,
                   "edges_subdivided": len(edges), "vertices_before": n_old,
                   "triangulated_after": was_tris})

    res = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    split_verts = [g for g in res["geom_split"] if isinstance(g, bmesh.types.BMVert)]
    inner_verts = [g for g in res["geom_inner"] if isinstance(g, bmesh.types.BMVert)]
    if was_tris:
        bm.faces.ensure_lookup_table()
        touched = {f for v in split_verts + inner_verts if v.is_valid
                   for f in v.link_faces if len(f.verts) > 3}
        bmesh.ops.triangulate(bm, faces=list(touched))
    # PYTHON PROXIES TO BMESH ELEMENTS DO NOT SURVIVE AN OPERATOR: after
    # subdivide_edges every BMVert held in `orig_verts` read is_valid False
    # (the first two R3 runs refused on "renumbered" and "destroyed", both
    # that effect). So the originals are proven by VALUE, index-aligned:
    # the first n_old vertices after the cut must carry exactly the
    # coordinates captured before it. A cut never moves an original.
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()
    if len(bm.verts) < n_old:
        refusals.append("subdivide: vertex count fell below the original")
        bm.free()
        return ledger
    co_first = np.array([bm.verts[i].co[:] for i in range(n_old)], dtype=np.float64)
    if co_first.shape != orig_co_before.shape or not np.array_equal(co_first, orig_co_before):
        refusals.append("subdivide: the original vertices are not the first %d after the cut "
                        "(index alignment lost)" % n_old)
        bm.free()
        return ledger
    ledger["originals_first_and_unmoved"] = True
    n_total = len(bm.verts)
    new_idx = list(range(n_old, n_total))
    ledger["vertices_after"] = n_total
    ledger["new_vertices"] = {"split": len(split_verts), "inner": len(inner_verts)}

    # ---- parents: the two ends of a split edge, proven by the edge object
    # that survived the split; the corners of one original face for an inner
    # vertex; a midpoint match on coordinates only as a recorded fallback
    parents: dict = {}
    method = {"edge_reference": 0, "midpoint_match": 0, "inner_face": 0}
    for e, a, b in cut:
        if not e.is_valid:
            continue
        va, vb = e.verts
        if va.index < n_old <= vb.index:
            o, nv = va, vb
        elif vb.index < n_old <= va.index:
            o, nv = vb, va
        else:
            continue
        if o.index not in (a, b) or nv.index in parents:
            continue
        parents[int(nv.index)] = (a, b)
        method["edge_reference"] += 1
    pending = [v for v in split_verts if v.is_valid and v.index not in parents]
    if pending:
        tree = KDTree(len(cut))
        for k, (_, a, b) in enumerate(cut):
            m = 0.5 * (co0[a].astype(np.float64) + co0[b].astype(np.float64))
            tree.insert(m.tolist(), k)
        tree.balance()
        for v in pending:
            found = tree.find_range(v.co, SUBDIV_PARENT_TOL_M)
            if len(found) == 1:
                _, k, _ = found[0]
                parents[int(v.index)] = (cut[k][1], cut[k][2])
                method["midpoint_match"] += 1
    face_keys0: dict = {}
    for fi, (vs, _, _) in enumerate(faces0):
        face_keys0.setdefault(frozenset(vs), []).append(fi)
    ledger["duplicate_face_vertex_sets_before"] = len(faces0) - len(face_keys0)
    for v in inner_verts:
        # geom_inner lists the split (midpoint) vertices too; one already
        # parented by its edge is never re-parented to a face centroid (the
        # third R3 run put a midpoint 4.8 mm from its "parents" that way)
        if not v.is_valid or int(v.index) in parents:
            continue
        S: set = set()
        ok = True
        for e in v.link_edges:
            w = e.other_vert(v)
            if w.index < n_old:
                S.add(int(w.index))
            elif int(w.index) in parents:
                S |= set(parents[int(w.index)])
            else:
                ok = False
        if ok and frozenset(S) in face_keys0:
            parents[int(v.index)] = tuple(sorted(S))
            method["inner_face"] += 1
    ledger["parent_method"] = method
    missing = [i for i in new_idx if i not in parents]
    ledger["new_vertices_without_provable_parents"] = len(missing)
    if missing:
        refusals.append("subdivide: %d of %d new vertices have no provable parents; nothing is "
                        "borrowed for them" % (len(missing), len(new_idx)))
        bm.free()
        return ledger
    plist = [parents[i] for i in new_idx]
    bm_co = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    expect_co = limb_subdiv.parent_mean(co0, plist)
    geo_err = limb_subdiv.max_abs_error(bm_co[n_old:], expect_co)
    ledger["parent_geometry_max_error_m"] = geo_err
    if geo_err > SUBDIV_PARENT_TOL_M:
        refusals.append("subdivide: a new vertex lies %.3g m from the mean of its claimed parents"
                        % geo_err)
        bm.free()
        return ledger

    # ---- to mesh
    bm.to_mesh(me)
    me.update()
    bm.free()
    n_new = len(me.vertices)
    if n_new != n_total:
        refusals.append("subdivide: to_mesh wrote %d vertices, bmesh had %d" % (n_new, n_total))
        return ledger
    co1 = _co32(me)
    if not np.array_equal(co1[:n_old], co0):
        refusals.append("subdivide: pre-existing vertices were renumbered or moved by to_mesh")
        return ledger
    ledger["to_mesh_new_coordinates_max_diff_from_rule_m"] = limb_subdiv.max_abs_error(
        co1[n_old:], expect_co)
    co_new = expect_co.astype(np.float32)
    co_final = co1.copy()
    co_final[n_old:] = co_new
    me.vertices.foreach_set("co", co_final.ravel())

    # ---- shape keys: every block kept; originals bit-identical; new offsets = parents' mean
    key_blocks = list(me.shape_keys.key_blocks) if me.shape_keys is not None else []
    sk = {"blocks_before": len(keys0), "blocks_after": len(key_blocks),
          "names_kept": [kb.name for kb in key_blocks] == list(keys0),
          "lengths_ok": all(len(kb.data) == n_new for kb in key_blocks)}
    ledger["shape_keys"] = sk
    if key_blocks and not (sk["names_kept"] and sk["lengths_ok"]):
        refusals.append("subdivide: to_mesh did not keep the shape key blocks (%d -> %d, names kept "
                        "%s, lengths ok %s)" % (sk["blocks_before"], sk["blocks_after"],
                                                sk["names_kept"], sk["lengths_ok"]))
        return ledger
    if key_blocks:
        basis0 = keys0[basis_name].astype(np.float64)
        rel0 = {n: keys0[n].astype(np.float64) - basis0 for n in keys0 if n != basis_name}
        host_err, restored = {}, []
        for kb in key_blocks:
            got = _key_array32(kb)
            if kb.name == basis_name:
                expected_new = co_new
            else:
                expected_new = (co_new.astype(np.float64)
                                + limb_subdiv.parent_mean(rel0[kb.name], plist)).astype(np.float32)
            host_err[kb.name] = limb_subdiv.max_abs_error(got[n_old:], expected_new)
            if not np.array_equal(got[:n_old], keys0[kb.name]):
                restored.append(kb.name)
            arr = np.empty((n_new, 3), dtype=np.float32)
            arr[:n_old] = keys0[kb.name]
            arr[n_old:] = expected_new
            kb.data.foreach_set("co", arr.ravel())
        me.update()
        keys1 = {kb.name: _key_array32(kb) for kb in key_blocks}
        basis1 = keys1[basis_name].astype(np.float64)
        off_err = 0.0
        for n, r in rel0.items():
            off_err = max(off_err, limb_subdiv.max_abs_error(
                keys1[n][n_old:].astype(np.float64) - basis1[n_old:], limb_subdiv.parent_mean(r, plist)))
        sk.update({"host_interpolation_max_error_by_block_m": {k: v for k, v in host_err.items()},
                   "host_interpolation_max_error_m": max(host_err.values()) if host_err else 0.0,
                   "originals_restored_from_record": restored,
                   "originals_bit_identical": all(np.array_equal(keys1[n][:n_old], keys0[n]) for n in keys0),
                   "new_offsets_from_basis_max_error_m": off_err,
                   "coordinates_equal_basis": bool(np.array_equal(_co32(me), keys1[basis_name])),
                   "written": "Basis = coordinates = mean of parents; every other block = Basis + "
                              "mean of parents' offsets"})
        sk["proved"] = bool(sk["originals_bit_identical"] and sk["coordinates_equal_basis"]
                            and off_err <= SUBDIV_KEY_TOL_M)
        if not sk["proved"]:
            refusals.append("subdivide: shape key transfer not proven (originals identical %s, "
                            "coordinates equal Basis %s, new offsets max error %.3g m)"
                            % (sk["originals_bit_identical"], sk["coordinates_equal_basis"], off_err))
    else:
        me.update()
        sk["proved"] = True

    # ---- weights: originals exact; new = normalised mean of parents
    w1 = _weight_tables(me)
    orig_changed = sum(1 for i in range(n_old) if w1[i] != weights0[i])
    expected_w = [limb_subdiv.normalised_weight_mean([weights0[p] for p in ps]) for ps in plist]
    host_w_err = 0.0
    for i, tab in zip(new_idx, expected_w):
        for g in set(tab) | set(w1[i]):
            host_w_err = max(host_w_err, abs(w1[i].get(g, 0.0) - tab.get(g, 0.0)))
    for g in obj.vertex_groups:
        g.remove(new_idx)
    for i, tab in zip(new_idx, expected_w):
        for g, w in tab.items():
            obj.vertex_groups[g].add([i], float(w), "REPLACE")
    w2 = _weight_tables(me)
    w_err, sum_err, unweighted = 0.0, 0.0, 0
    for i, tab in zip(new_idx, expected_w):
        for g in set(tab) | set(w2[i]):
            w_err = max(w_err, abs(w2[i].get(g, 0.0) - tab.get(g, 0.0)))
        if tab:
            sum_err = max(sum_err, abs(sum(w2[i].values()) - 1.0))
        else:
            unweighted += 1
    parent_ids = sorted({p for ps in plist for p in ps})
    parent_sum_err = max((abs(sum(weights0[p].values()) - 1.0) for p in parent_ids if weights0[p]),
                         default=0.0)
    wl = {"original_vertices_changed": orig_changed,
          "host_interpolation_max_error": host_w_err,
          "new_vertices": len(new_idx), "new_vertices_unweighted": unweighted,
          "new_max_error_vs_normalised_parent_mean": w_err,
          "new_max_abs_sum_minus_one": sum_err,
          "parents_max_abs_sum_minus_one": parent_sum_err,
          "note": "when every parent sums to 1 the normalisation is a no-op; the figure above says "
                  "whether it was"}
    wl["proved"] = bool(orig_changed == 0 and w_err <= SUBDIV_WEIGHT_TOL and sum_err <= SUBDIV_WEIGHT_TOL)
    ledger["weights"] = wl
    if not wl["proved"]:
        refusals.append("subdivide: weight transfer not proven (%d originals changed, max error %.3g, "
                        "sum error %.3g)" % (orig_changed, w_err, sum_err))

    # ---- faces: untouched ones identical; new ones on their parent's material
    # with corner UVs the parents' means and the centroid inside the parent
    faces1 = _face_records(me)
    vert_faces: dict = {}
    for fi, (vs, _, _) in enumerate(faces0):
        for v in vs:
            vert_faces.setdefault(v, set()).add(fi)
    has_uv = bool(faces0) and faces0[0][2] is not None
    fl = {"faces_before": len(faces0), "faces_after": len(faces1), "untouched": 0,
          "untouched_mismatch": 0, "new_faces": 0, "parent_unresolved": 0,
          "material_mismatch": 0, "corner_uv_max_error": 0.0,
          "original_corner_uv_not_identical": 0, "uv_centroid_outside_parent": 0,
          "uv_checked": has_uv}
    parents_used = set()

    def _same_face(p, vs, mat, uvs):
        pvs, pmat, puvs = faces0[p]
        if pmat != mat or pvs != vs:
            return False
        return not has_uv or all(a[0] == b[0] and a[1] == b[1] for a, b in zip(puvs, uvs))

    for vs, mat, uvs in faces1:
        key = frozenset(vs)
        all_orig = all(v < n_old for v in vs)
        if all_orig and key in face_keys0:
            fl["untouched"] += 1
            if not any(_same_face(p, vs, mat, uvs) for p in face_keys0[key]):
                fl["untouched_mismatch"] += 1
            continue
        fl["new_faces"] += 1
        sources: set = set()
        for v in vs:
            sources |= {v} if v < n_old else set(parents[v])
        cands = list(face_keys0.get(frozenset(sources), []))
        if not cands:
            inter = None
            for s in sources:
                fs = vert_faces.get(s, set())
                inter = set(fs) if inter is None else inter & fs
            cands = sorted(inter) if inter else []
        if len(cands) > 1:
            cands = [p for p in cands if faces0[p][1] == mat]
        if len(cands) != 1:
            fl["parent_unresolved"] += 1
            continue
        pi = cands[0]
        parents_used.add(pi)
        pvs, pmat, puvs = faces0[pi]
        if pmat != mat:
            fl["material_mismatch"] += 1
        if not has_uv:
            continue
        puv = {v: np.array(u, dtype=np.float64) for v, u in zip(pvs, puvs)}
        for v, u in zip(vs, uvs):
            if v < n_old:
                exp = puv[v]
                if not (u[0] == puvs[pvs.index(v)][0] and u[1] == puvs[pvs.index(v)][1]):
                    fl["original_corner_uv_not_identical"] += 1
            else:
                exp = np.mean([puv[p] for p in parents[v]], axis=0)
            fl["corner_uv_max_error"] = max(fl["corner_uv_max_error"],
                                            float(np.abs(np.array(u, dtype=np.float64) - exp).max()))
        if not limb_subdiv.centroid_inside_parent(uvs, puvs, SUBDIV_UV_TOL):
            fl["uv_centroid_outside_parent"] += 1
    fl["parent_faces_touched"] = len(parents_used)
    fl["proved"] = bool(fl["untouched_mismatch"] == 0 and fl["parent_unresolved"] == 0
                        and fl["material_mismatch"] == 0 and fl["uv_centroid_outside_parent"] == 0
                        and fl["original_corner_uv_not_identical"] == 0
                        and fl["corner_uv_max_error"] <= SUBDIV_UV_TOL
                        and fl["untouched"] + fl["parent_faces_touched"] == len(faces0))
    ledger["faces"] = fl
    if not fl["proved"]:
        refusals.append("subdivide: face/UV transfer not proven (%d untouched mismatched, %d parents "
                        "unresolved, %d material mismatches, %d original corners changed, corner UV "
                        "max error %.3g, %d centroids outside their parent, %d+%d of %d faces accounted)"
                        % (fl["untouched_mismatch"], fl["parent_unresolved"], fl["material_mismatch"],
                           fl["original_corner_uv_not_identical"], fl["corner_uv_max_error"],
                           fl["uv_centroid_outside_parent"], fl["untouched"], fl["parent_faces_touched"],
                           len(faces0)))
    ledger["parents_dump"] = {int(i): [int(p) for p in parents[i]] for i in new_idx}
    return ledger


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": SCHEMA, "stage": STAGE, "produced_by": HERE.relative_to(REPO).as_posix(),
              "part": a.get("part"), "refusals": [], "candidate": None}
    report_path = out / "rest_form_restore.json"
    try:
        code = _run(a, out, report)
    except Exception as e:                                   # recorded, never swallowed
        report["refusals"].append("exception: %s: %s" % (type(e).__name__, e))
        report["traceback"] = traceback.format_exc()
        code = 1
    report_path.write_text(json.dumps(report, indent=1, default=_jsonable) + "\n", encoding="utf-8")
    print(json.dumps({"refusals": report["refusals"][:12], "candidate": report.get("candidate"),
                      "report": report_path.as_posix()}))
    return code


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return x.as_posix()
    return str(x)


def _run(a, out, report) -> int:
    import bpy
    for k in ("subject", "out", "mesh", "armature", "anatomy", "side", "part", "source", "registration"):
        if k not in a:
            report["refusals"].append("--%s is required" % k.replace("_", "-"))
    if report["refusals"]:
        return 1
    part = a["part"]
    if part not in PARTS:
        report["refusals"].append("part %r is not implemented; known: %s" % (part, sorted(PARTS)))
        return 1
    sides = [s for s in a["side"].split(",") if s]
    subject = Path(a["subject"]).resolve()
    source = Path(a["source"]).resolve()
    anatomy_path = Path(a["anatomy"]).resolve()
    margin_rings = int(a.get("margin_rings", DEFAULTS["margin_rings"]))
    subdivide = int(a.get("subdivide", DEFAULTS["subdivide"]))
    search_m = float(a.get("search_mm", DEFAULTS["search_mm"])) / M_TO_MM
    cap_supplied_m = float(a["cap_mm"]) / M_TO_MM if a.get("cap_mm") else None
    #: Laplacian passes over the signed hit field before it is applied (0 = raw
    #: hits). Three by default: enough to take a crease-fold out of a
    #: 10 mm-quad mesh, recorded either way.
    smooth_iterations = int(a.get("smooth_iterations", 3))
    stations = limb_frames.station_fractions(int(a.get("stations", DEFAULTS["stations"])))
    regs = {s: {"path": p} for s, p in _registrations(a["registration"], sides).items()}
    contract = json.loads(anatomy_path.read_text(encoding="utf-8"))

    subject_sha = _sha(subject)
    source_sha = _sha(source)
    report["inputs"] = {"subject": {"path": subject.as_posix(), "sha256": subject_sha},
                        "source": {"path": source.as_posix(), "sha256": source_sha},
                        "anatomy": {"path": anatomy_path.as_posix(), "sha256": _sha(anatomy_path),
                                    "contract_id": contract.get("contract_id")},
                        "registrations": {}}
    report["parameters"] = {"sides": sides, "mesh": a["mesh"], "armature": a["armature"],
                            "margin_rings": margin_rings, "subdivide": subdivide,
                            "search_mm": search_m * M_TO_MM,
                            "cap_mm_supplied": a.get("cap_mm"), "stations": list(stations),
                            "source_mesh": a.get("source_mesh"), "ceiling_supplied": a.get("ceiling")}
    for side, r in regs.items():
        doc = json.loads(r["path"].read_text(encoding="utf-8"))
        r["similarity"] = restore.similarity_from_registration(doc)
        rec = {"path": r["path"].as_posix(), "sha256": _sha(r["path"]), "schema": doc.get("schema"),
               "side_recorded": doc.get("side"), **r["similarity"].to_json(),
               "registered_source": doc.get("source")}
        report["inputs"]["registrations"][side] = rec
        if doc.get("side") not in (None, side):
            report["refusals"].append("%s: registration %s was measured for side %r"
                                      % (side, r["path"].name, doc.get("side")))
        reg_src = (doc.get("source") or {}).get("sha256")
        if reg_src and reg_src != source_sha:
            report["refusals"].append("%s: registration binds source sha256 %s.., --source hashes %s.."
                                      % (side, reg_src[:12], source_sha[:12]))
    if report["refusals"]:
        return 1

    # the source, read in an empty file so nothing of it reaches the candidate
    Vs_units, Fs, src_note = _read_source(source, a.get("source_mesh"))
    report["inputs"]["source"].update(src_note)
    report["inputs"]["source"]["vertices"] = int(len(Vs_units))
    report["inputs"]["source"]["triangles"] = int(len(Fs))
    sources = {s: (regs[s]["similarity"].to_candidate(Vs_units), Fs) for s in sides}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects.get(a["mesh"])
    arm = bpy.data.objects.get(a["armature"])
    if obj is None or obj.type != "MESH":
        report["refusals"].append("no mesh object %r in the subject" % a["mesh"])
    if arm is None or arm.type != "ARMATURE":
        report["refusals"].append("no armature object %r in the subject" % a["armature"])
    if report["refusals"]:
        return 1
    me = obj.data
    posed = _posed_bones(arm)
    report["frame_source"] = {"bones": "REST bones (head_local/tail_local) in world space",
                              "note": "the base mesh is authored; the pose is not evaluated",
                              "pose_bones_not_at_identity": posed}
    group_names = [g.name for g in obj.vertex_groups]
    before_digests = proofs.attribute_digests(me, group_names)
    before_uv = proofs.uv_census(me)
    co0, world0, F0, _ = _mesh_arrays(obj)
    report["triangles"] = {"before": int(len(F0))}

    # THE BUDGET IS THE WHOLE FILE'S. The plan once carried a spare count
    # derived from the body mesh alone; the complete export counted every
    # mesh object. So every run measures the evaluated triangles of every
    # mesh object linked to a scene, against a ceiling whose origin is
    # recorded, before anything is decided about a cut.
    ceiling, ceiling_from = _ceiling(a)
    budget_before = _file_budget(obj.name, ceiling, ceiling_from)
    report["budget"] = {"before": budget_before}
    report["triangles"]["file_before"] = budget_before["total"]
    report["triangles"]["ceiling"] = {"value": ceiling, "from": ceiling_from}

    # R1 + R2 on the mesh as delivered
    rec1, plan = _pass(obj, arm, contract, sides, part, regs, sources, search_m, margin_rings,
                       cap_supplied_m, stations, "as delivered", smooth_iterations=smooth_iterations)
    report["pass_1"] = rec1
    _finish_membership(out, rec1)
    report["refusals"].extend(rec1["refusals"])
    if report["refusals"]:
        return 1

    # R3 (option): subdivide the core faces, then R1 + R2 again
    n_old = len(co0)
    hops1 = plan["hops"].copy()
    selfx_pre_subdivision = None
    if subdivide:
        if ceiling is None:
            report["refusals"].append("subdivide: no triangle ceiling (%s); pass --ceiling" % ceiling_from)
            return 1
        # self-intersection of the region on the ORIGINAL faces, evaluated
        # surface, so the subdivided-set counts below have a pre-cut figure
        region1 = hops1 >= 0
        reg_faces1 = [tuple(int(i) for i in f) for f in F0 if region1[f].all()]
        n_pre, where_pre = _region_crossings(_evaluated_world(obj), reg_faces1)
        selfx_pre_subdivision = {"region_faces": len(reg_faces1), "crossing_pairs": n_pre,
                                 "at_mm": where_pre, "face_set": "pre-subdivision (original faces)"}
        # projected BEFORE the cut: refuse without touching the mesh
        sizes, n_cut_edges, adjacent = _core_face_projection(me, plan["core"])
        try:
            projected = limb_budget.projected_triangles(budget_before["total"], sizes, adjacent)
        except limb_budget.BudgetError as e:
            report["refusals"].append("subdivide: %s" % e)
            return 1
        projected["cut_edges"] = n_cut_edges
        projected["ceiling"] = ceiling
        projected["within"] = projected["projected_total"] <= ceiling
        report["budget"]["projected"] = projected
        report["triangles"]["file_projected_after_subdivision"] = projected["projected_total"]
        if not projected["within"]:
            report["refusals"].append("subdivide: the projected file total %d would exceed the ceiling %d "
                                      "(%d now, +%d); the cut is not made"
                                      % (projected["projected_total"], ceiling, budget_before["total"],
                                         projected["added"]))
            return 1
        ledger = _subdivide_core(obj, plan["core"], report["refusals"])
        if ledger is not None and "parents_dump" in ledger:
            p = out / "subdivision_parents.json"
            p.write_text(json.dumps(ledger.pop("parents_dump"), separators=(",", ":")) + "\n",
                         encoding="utf-8")
            ledger["parents_dump"] = p.as_posix()
        report["subdivision"] = ledger
        if report["refusals"]:
            return 1
        co_sub, world_sub, F_sub, _ = _mesh_arrays(obj)
        report["triangles"]["after_subdivision"] = int(len(F_sub))
        budget_after = _file_budget(obj.name, ceiling, ceiling_from)
        report["budget"]["after_subdivision"] = budget_after
        report["triangles"]["file_after_subdivision"] = budget_after["total"]
        report["budget"]["projection_matched_measurement"] = (
            budget_after["total"] == projected["projected_total"])
        if not budget_after["within"]:
            report["refusals"].append("subdivide: the measured file total %d exceeds the ceiling %d"
                                      % (budget_after["total"], ceiling))
            return 1
        if len(co_sub) < n_old or not np.array_equal(co_sub[:n_old], co0):
            report["refusals"].append("subdivide: pre-existing vertices were renumbered or moved")
            return 1
        rec2, plan = _pass(obj, arm, contract, sides, part, regs, sources, search_m, margin_rings,
                           cap_supplied_m, stations, "after subdivision", smooth_iterations=smooth_iterations)
        report["pass_2"] = rec2
        _finish_membership(out, rec2)
        report["refusals"].extend(rec2["refusals"])
        if report["refusals"]:
            return 1
        final_pass = rec2
    else:
        final_pass = rec1

    # apply: only the vertices with a move are written, in LOCAL coordinates.
    # A MESH WITH SHAPE KEYS IS EVALUATED FROM ITS KEYS, NOT ITS COORDINATES:
    # the first run of this stage wrote `me.vertices[i].co` on a body that
    # carries a Basis and 50-odd face keys, reported 1,400 vertices written,
    # and rendered byte-identical to its source -- the evaluated surface had
    # not moved at all (2026-09-27, delta probe: coordinates 1,383 changed /
    # 5.5 mm, evaluated 0 / 0.0 mm). So the same LOCAL delta goes into the
    # coordinates AND every key block, which keeps each shape's offset from
    # the Basis exactly what it was, and the proof below reads the
    # EVALUATED mesh rather than the arrays this stage wrote.
    Minv = np.linalg.inv(np.array(obj.matrix_world, dtype=np.float64))
    world_pre = plan["world"]

    # LOCAL EXCLUSION of moves that would create a self-intersection. On this
    # palm twelve crossing face pairs appear at the same two spots whatever
    # the smoothing (0 -> 12 at 3, 5, 8 and 12 passes): a pre-existing
    # near-fold that any outward move tips over. A vertex of a face that
    # would cross, and its 1-ring, keeps its rest position; the plan is
    # re-checked; at most EXCLUSION_ROUNDS rounds. Everything excluded is
    # listed, and a plan that still crosses after that is refused below.
    from mathutils.bvhtree import BVHTree as _BVHx
    region_all_x = plan["hops"] >= 0
    reg_faces_x = [tuple(int(i) for i in f) for f in plan["F"] if region_all_x[f].all()]
    nbrs = {}
    for a_, b_ in plan["edges"]:
        nbrs.setdefault(int(a_), set()).add(int(b_))
        nbrs.setdefault(int(b_), set()).add(int(a_))

    def _crossing_vertices(P):
        tree = _BVHx.FromPolygons([tuple(p) for p in P], reg_faces_x, all_triangles=True)
        seen, verts = set(), set()
        for a_, b_ in tree.overlap(tree):
            if a_ == b_ or (b_, a_) in seen:
                continue
            seen.add((a_, b_))
            if set(reg_faces_x[a_]) & set(reg_faces_x[b_]):
                continue
            verts |= set(reg_faces_x[a_]) | set(reg_faces_x[b_])
        return verts
    EXCLUSION_ROUNDS = 5
    baseline_cross = _crossing_vertices(world_pre)
    excluded, rounds = set(), 0
    disp = plan["disp"].copy()
    for rounds in range(1, EXCLUSION_ROUNDS + 1):
        post = world_pre + plan["normals"] * disp[:, None]
        bad = _crossing_vertices(post) - baseline_cross
        bad = {v for v in bad if disp[v] != 0.0}
        if not bad:
            rounds -= 1
            break
        ring = set(bad)
        for v in bad:
            ring |= nbrs.get(v, set())
        ring = {v for v in ring if disp[v] != 0.0}
        disp[list(ring)] = 0.0
        excluded |= ring
    plan["disp"] = disp
    plan["crossing_exclusion"] = {"rounds": int(rounds), "vertices_excluded": int(len(excluded)),
                                  "excluded_mm": [[round(float(x) * 1000, 1) for x in world_pre[v]]
                                                  for v in sorted(excluded)[:24]],
                                  "rule": "a vertex of a face pair that would cross, plus its 1-ring, "
                                          "keeps its rest position; the plan is re-checked"}
    moved_idx = np.flatnonzero(plan["disp"] != 0.0)
    world_post = world_pre + plan["normals"] * plan["disp"][:, None]
    ev_before = _evaluated_world(obj)
    key_blocks = list(me.shape_keys.key_blocks) if me.shape_keys is not None else []
    # every shape's OFFSET from the Basis, before: the thing the write below
    # must leave exactly as it was (the Basis and every block move together)
    rel_before = None
    if key_blocks:
        basis0 = _key_array(key_blocks[0])
        rel_before = {kb.name: _key_array(kb) - basis0 for kb in key_blocks[1:]}
    for i in moved_idx:
        p_new = Minv[:3, :3] @ world_post[i] + Minv[:3, 3]
        p_old = Minv[:3, :3] @ world_pre[i] + Minv[:3, 3]
        d = p_new - p_old
        me.vertices[int(i)].co = (float(p_new[0]), float(p_new[1]), float(p_new[2]))
        for kb in key_blocks:
            q = kb.data[int(i)].co
            kb.data[int(i)].co = (q[0] + float(d[0]), q[1] + float(d[1]), q[2] + float(d[2]))
    me.update()
    ev_after = _evaluated_world(obj)
    intended = np.abs(plan["disp"])
    shape_key_proof = None
    if key_blocks:
        basis1 = _key_array(key_blocks[0])
        worst = 0.0
        for kb in key_blocks[1:]:
            worst = max(worst, float(np.abs((_key_array(kb) - basis1) - rel_before[kb.name]).max()))
        shape_key_proof = {"blocks": len(key_blocks), "offsets_from_basis_max_change_mm": round(worst * 1000, 6),
                           "unchanged": worst <= 1e-6}
        if not shape_key_proof["unchanged"]:
            report.setdefault("refusals", []).append(
                "a shape key's offset from the Basis changed by %.4f mm" % (worst * 1000))
    # SELF-INTERSECTION in the region, before and after, on the evaluated
    # surface: the first run folded the Left palm from 0 to 51 crossing face
    # pairs and nothing here said so. A rise is a refusal.
    selfx_proof = None
    if len(ev_after) == len(ev_before):
        region_all = plan["hops"] >= 0
        _, _, F_now, _ = _mesh_arrays(obj)
        reg_faces = [tuple(int(i) for i in f) for f in F_now if region_all[f].all()]
        # BEFORE and AFTER are the SAME face set: the one the restore moved
        # (after a subdivision, the subdivided one). The pre-cut figure on
        # the original faces is carried beside them, not compared to them:
        # a cut leaves the surface where it was but turns one crossing
        # pair into several smaller ones.
        nb, _ = _region_crossings(ev_before, reg_faces)
        na, wa = _region_crossings(ev_after, reg_faces)
        selfx_proof = {"region_faces": len(reg_faces), "crossing_pairs_before": nb,
                       "crossing_pairs_after": na, "after_at_mm": wa,
                       "face_set": "after subdivision" if subdivide else "as delivered",
                       "pre_subdivision": selfx_pre_subdivision}
        if selfx_proof["crossing_pairs_after"] > selfx_proof["crossing_pairs_before"]:
            report.setdefault("refusals", []).append(
                "self-intersection in the region rose %d -> %d crossing face pairs"
                % (selfx_proof["crossing_pairs_before"], selfx_proof["crossing_pairs_after"]))
    proofs_rec_selfx = selfx_proof
    if len(ev_after) == len(ev_before) == len(intended):
        got = np.linalg.norm(ev_after - ev_before, axis=1)
        # the same threshold on both sides: a margin move below 0.01 mm is
        # not expected to register as an evaluated move either
        n_intended = int((intended > 1e-5).sum())
        n_got = int((got > 1e-5).sum())
        eval_proof = {"read_from": "depsgraph-evaluated mesh, rest pose, world",
                      "shape_key_blocks_written": [kb.name for kb in key_blocks],
                      "shape_key_offsets": shape_key_proof,
                      "vertices_written": int(len(moved_idx)),
                      "moved_vertices_intended_gt_0.01mm": n_intended,
                      "moved_vertices_evaluated_gt_0.01mm": n_got,
                      "max_intended_mm": round(float(intended.max()) * 1000, 3),
                      "max_evaluated_mm": round(float(got.max()) * 1000, 3),
                      "max_abs_difference_mm": round(float(np.abs(got - intended).max()) * 1000, 4)}
        # a vertex counts as a mismatch only when it moved on one side of the
        # 0.01 mm line and not the other AND the two figures differ by more
        # than 1e-6 m: a planned 0.0099 mm move that evaluates to 0.0101 mm
        # is the same move, not an unmoved vertex
        mismatch = ((got > 1e-5) != (intended > 1e-5)) & (np.abs(got - intended) > 1e-6)
        eval_proof["threshold_edge_vertices"] = int(((got > 1e-5) != (intended > 1e-5)).sum())
        if np.abs(got - intended).max() > 1e-6 or mismatch.any():
            refusals_now = report.setdefault("refusals", [])
            refusals_now.append("the EVALUATED surface did not move as intended: %d intended, %d moved, "
                                "%d mismatched, max difference %.4f mm"
                                % (n_intended, n_got, int(mismatch.sum()), np.abs(got - intended).max() * 1000))
    else:
        eval_proof = {"read_from": "depsgraph-evaluated mesh", "comparable": False,
                      "why": "vertex count changed (subdivision); evaluated deltas are not index-aligned"}

    # R4 proofs
    co_after, world_after, F_after, _ = _mesh_arrays(obj)
    frozen = plan["hops"] < 0
    proofs_rec = {"vertices_written": int(len(moved_idx)),
                  "frozen_vertices": int(frozen.sum()),
                  "evaluated_surface": eval_proof,
                  "self_intersection": proofs_rec_selfx,
                  "crossing_exclusion": plan.get("crossing_exclusion")}
    if len(co_after) == len(plan["co"]):
        proofs_rec["frozen_rows_changed_index_aligned"] = restore.frozen_rows_changed(
            plan["co"], co_after, frozen)
    proofs_rec["frozen_original_vertices_missing_from_final"] = restore.changed_vertex_count(
        co0, frozen[:n_old] if len(frozen) >= n_old else np.zeros(n_old, bool), co_after)
    if subdivide and len(co_after) >= n_old:
        # the originals keep their indices through the cut (proven above),
        # so the pass-1 frozen set is checked EXACTLY by index as well
        proofs_rec["frozen_pass1_original_rows_changed"] = restore.frozen_rows_changed(
            co0, co_after[:n_old], hops1 < 0)
        if proofs_rec["frozen_pass1_original_rows_changed"]:
            report["refusals"].append("%d vertices frozen in pass 1 moved through the subdivision"
                                      % proofs_rec["frozen_pass1_original_rows_changed"])
    after_digests = proofs.attribute_digests(me, [g.name for g in obj.vertex_groups])
    changed = proofs.changed_attributes(before_digests, after_digests)
    after_uv = proofs.uv_census(me)
    proofs_rec["attributes_changed"] = changed
    proofs_rec["uv_census_before"] = before_uv
    proofs_rec["uv_census_after"] = after_uv
    allowed = set()
    if key_blocks and shape_key_proof and shape_key_proof["unchanged"]:
        # the keys were written on purpose, Basis and blocks together, and
        # every block's offset from the Basis is proven unchanged above
        allowed.add("shape_keys")
    if subdivide:
        # a subdivision necessarily rewrites corners, per-face material
        # indices, per-loop UVs and the weight table; the SETS must hold.
        # Its shape keys are allowed to differ ONLY on the subdivision's own
        # proof (originals bit-identical, new offsets the parents' mean) AND
        # the apply-time proof that no offset changed afterwards.
        allowed = {"corners", "material_index", "weights"} | {k for k in changed if k.startswith("uv:")}
        sub_sk = (report.get("subdivision") or {}).get("shape_keys") or {}
        if key_blocks and sub_sk.get("proved") and shape_key_proof and shape_key_proof["unchanged"]:
            allowed.add("shape_keys")
        if after_uv["degenerate_uv_faces"] is not None and before_uv["degenerate_uv_faces"] is not None \
                and after_uv["degenerate_uv_faces"] > before_uv["degenerate_uv_faces"]:
            report["refusals"].append("subdivide: degenerate UV faces rose %d -> %d"
                                      % (before_uv["degenerate_uv_faces"], after_uv["degenerate_uv_faces"]))
        if after_uv["faces_on_empty_slot"] > before_uv["faces_on_empty_slot"]:
            report["refusals"].append("subdivide: faces on an empty material slot rose")
        if set(after_uv["faces_by_material"]) != set(before_uv["faces_by_material"]):
            report["refusals"].append("subdivide: the set of materials in use changed")
    else:
        if before_uv != after_uv:
            report["refusals"].append("UV census changed under a coordinate-only move")
    for k in changed:
        if k not in allowed:
            report["refusals"].append("attribute %r changed" % k)
    if proofs_rec.get("frozen_rows_changed_index_aligned"):
        report["refusals"].append("%d frozen vertices moved" % proofs_rec["frozen_rows_changed_index_aligned"])
    if proofs_rec["frozen_original_vertices_missing_from_final"]:
        report["refusals"].append("%d frozen original vertices are not at their position in the final mesh"
                                  % proofs_rec["frozen_original_vertices_missing_from_final"])
    report["proofs"] = proofs_rec

    # R5: what a coordinate-only move implies for the texels of touched faces
    from blender_scripts.authoring.hand.hand_attach import backprojection_verdict
    offsets_mm = [d * M_TO_MM for d in restore.face_centroid_offsets(
        F_after, world_pre, world_after, plan["disp"] != 0.0)]
    bp = backprojection_verdict(offsets_mm)
    bp["offset_is"] = ("distance each touched face's centroid moved: its texels were baked at the "
                       "old place and UVs are untouched, so this is the sampling offset the move implies")
    report["texture"] = bp
    report["refusals"].extend("texture: %s" % p for p in bp["problems"])

    # R6: census AFTER, same frames, ratios vs the mapped source and vs before
    report["census"] = {}
    for side, frame in plan["frames"].items():
        rec = final_pass["sides"][side]
        after_c = _census(world_after, F_after, frame, stations)
        before_c = sections.Census.from_json(rec["census_before"])
        source_c = sections.Census.from_json(rec["census_source_mapped"])
        newly = _newly_invalid(before_c, after_c)
        report["census"][side] = {"before": rec["census_before"], "after": after_c.to_json(),
                                  "source_mapped": rec["census_source_mapped"],
                                  "ratios_before_vs_source": rec["ratios_before_vs_source"],
                                  "ratios_after_vs_source": _ratios(after_c, source_c),
                                  "ratios_after_vs_before": _ratios(after_c, before_c),
                                  "stations_newly_invalid": newly,
                                  "frame_note": "the candidate's own %s frame, metres x 1000; the source "
                                                "is measured in the SAME frame after its registration"
                                                % frame.segment}
        if newly:
            report["refusals"].append("%s: %d census stations became INVALID: %s" % (side, len(newly), newly))
        del rec["census_before"], rec["census_source_mapped"], rec["ratios_before_vs_source"]
    report["triangles"]["after"] = int(len(F_after))
    budget_final = _file_budget(obj.name, ceiling, ceiling_from)
    report["budget"]["after"] = budget_final
    report["triangles"]["file_after"] = budget_final["total"]
    if budget_final["within"] is False:
        report["refusals"].append("the file's %d triangles exceed the ceiling %d"
                                  % (budget_final["total"], ceiling))

    if report["refusals"]:
        return 1
    blend = out / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
    report["candidate"] = {"path": blend.as_posix(), "sha256": _sha(blend)}
    report["subject_after"] = {"sha256": _sha(subject), "untouched": _sha(subject) == subject_sha}
    from blender_scripts.authoring import stage_report
    report["stage_report"] = str(stage_report.write_stage_report(
        blend, stage=STAGE, extra={"report": str(out / "rest_form_restore.json")}))
    return 0


def _finish_membership(out, rec):
    """Dump each side's membership beside the report and keep the report lean."""
    for side, s in rec.get("sides", {}).items():
        m = s.pop("membership", None)
        if m is None:
            continue
        p = out / ("region_%s_%s.json" % (side, rec["label"].replace(" ", "_")))
        p.write_text(json.dumps(m, separators=(",", ":")) + "\n", encoding="utf-8")
        s["membership_dump"] = p.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
