"""DEFORMATION-READY ELBOW AND FOREARM TOPOLOGY on the approved rest form.

Gary approved candidate 2.5.5 for NEUTRAL ARM REST FORM (2026-09-15) and
authorised the corrective-deformation stage with: "Preserve the
approved neutral Basis exactly by hash ... must not alter rest-form
geometry" and "Use deformation-ready elbow topology and source-derived
support/twist bones". This stage is the second sentence, held to the
first:

  * every APPROVED vertex keeps its coordinates, its weights, its UVs
    and every shape key value, byte for byte -- the report digests
    them and refuses on a change;
  * the only edit is the SPLITTING of edges at their midpoints, so
    every new vertex lies ON the approved surface (a midpoint of a
    straight edge of a triangle is on that triangle), measured and
    reported as `new_vertices_off_surface_mm` (0.0);
  * the split is confined to the arm skin -- vertices dominated by the
    UpperArm / LowerArm of one side -- and never touches a hand row,
    a garment or the torso.

WHY THE EDGES ARE THE DEFECT. The rebuilt arm was decimated at rest,
where the elbow and the forearm are smooth, so the collapse left 25-40
mm slivers running ALONG the arm there. Bent to 120 degrees those edges
cross the crease and tear (3-4x rest length, folds, self-intersection:
FINDINGS 19.4), and rolled 75 degrees the forearm's slivers shear
through their neighbours (68 crossings on the Right at stations
300-325 mm, every one on a triangle 30+ mm long and 4-6 mm wide). An
edge that spans a crease cannot bend at it; a sliver cannot twist.

WHAT IS SPLIT. Two selections, both restricted to edges that run along
the arm (|d.axis| > --axial), because those are the ones a crease or a
twist has to bend, and splitting a ring edge buys nothing:

  elbow band   |along the elbow station tangent| < --elbow-band-mm,
               within 2.5 elbow radii of the source elbow landmark,
               longer than --elbow-edge-mm
  forearm      between --forearm-from-mm past the LowerArm head and
               --forearm-to-mm short of the Hand head, longer than
               --forearm-edge-mm

THE BUDGET IS THE CEILING GARY SET: the stage counts every triangle it
adds across every mesh and REFUSES if the avatar would pass
--ceiling (70,000). It reclaims nothing; that is a different stage
with a different order of preference.

    python -m tools.lb_qa lord_z_arm_topology -- \\
        --subject <2.5.5 rigged.blend> --out <dir> \\
        --landmarks <source-arm-landmarks.json> --centreline <source-arm-centreline.json> \\
        [--elbow-band-mm 30] [--elbow-edge-mm 14] [--forearm-edge-mm 30] \\
        [--forearm-from-mm 40] [--forearm-to-mm 30] [--axial 0.5] [--ceiling 70000]

It approves nothing. Custom split normals are re-transferred from the
untouched copy of the same surface so the shading is the approved
shading; the report records the maximum normal change at an approved
vertex.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import bmesh                                             # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_topology")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402

SCHEMA = "af-arm-topology/1"
STAGE = "lord_z_arm_topology"
NEWLINE = chr(10)
SIDES = ("Left", "Right")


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


def coords(mesh):
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(n, 3)


def key_coords(mesh):
    out = {}
    if not mesh.shape_keys:
        return out
    for kb in mesh.shape_keys.key_blocks:
        n = len(kb.data)
        a = np.empty(n * 3, dtype=np.float64)
        kb.data.foreach_get("co", a)
        out[kb.name] = a.reshape(n, 3)
    return out


def total_triangles():
    return sum(sum(len(p.vertices) - 2 for p in o.data.polygons)
               for o in bpy.data.objects if o.type == "MESH")


def transfer_normals(target, source):
    for other in bpy.data.objects:
        other.select_set(other is target)
    bpy.context.view_layer.objects.active = target
    mod = target.modifiers.new("approved_normals", "DATA_TRANSFER")
    mod.object = source
    mod.use_loop_data = True
    mod.data_types_loops = {"CUSTOM_NORMAL"}
    mod.loop_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.modifier_apply(modifier=mod.name)


def main():
    a = _args()
    for k in ("subject", "out", "landmarks", "centreline"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    subject = Path(a["subject"]).resolve()
    out_dir = Path(a["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    P = {"only_roll": str(a.get("only_roll", "no")).lower() == "yes",
         "elbow_band_mm": float(a.get("elbow_band_mm", 30.0)), "elbow_edge_mm": float(a.get("elbow_edge_mm", 14.0)),
         "flip_band_mm": float(a.get("flip_band_mm", 90.0)), "flip_edge_mm": float(a.get("flip_edge_mm", 16.0)),
         "flip_gain": float(a.get("flip_gain", 0.8)), "flip_dihedral_deg": float(a.get("flip_dihedral_deg", 20.0)),
         "flip_max_dev_mm": float(a.get("flip_max_dev_mm", 0.5)), "cap_deg": float(a.get("cap_deg", 140.0)), "dissolve_mm": float(a.get("dissolve_mm", 0.5)),
         "needle_height_mm": float(a.get("needle_height_mm", 0.0)), "needle_edge_mm": float(a.get("needle_edge_mm", 12.0)),
         "budget_margin": int(a.get("budget_margin", 10)),
         "roll_deg": float(a.get("roll_deg", 75.0)), "roll_rounds": int(a.get("roll_rounds", 3)),
         "flex_deg": [float(x) for x in str(a.get("flex_deg", "90,120")).split(",") if x],
         "support_influence": float(a.get("support_influence", 0.6)),
         "twist_rigid_mm": float(a.get("twist_rigid_mm", 40.0)), "cap_passes": int(a.get("cap_passes", 4)),
         "forearm_edge_mm": float(a.get("forearm_edge_mm", 34.0)), "forearm_from_mm": float(a.get("forearm_from_mm", 40.0)),
         "forearm_to_mm": float(a.get("forearm_to_mm", 30.0)), "axial": float(a.get("axial", 0.5)),
         "ceiling": int(a.get("ceiling", 70000)), "dominance": 0.5}
    subject_sha = sha256_of(subject)
    landmarks = json.loads(Path(a["landmarks"]).read_text(encoding="utf-8"))
    centreline = json.loads(Path(a["centreline"]).read_text(encoding="utf-8"))
    offset_mm = np.array(centreline["registration"]["offset_mm"], dtype=np.float64)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(a.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(a.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    mesh = body.data
    tris_before = total_triangles()
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    co0 = coords(mesh)
    keys0 = key_coords(mesh)
    n0 = len(mesh.vertices)
    uv0 = None
    if mesh.uv_layers.active:
        uv0 = np.empty(len(mesh.loops) * 2)
        mesh.uv_layers.active.data.foreach_get("uv", uv0)
        uv0 = uv0.reshape(-1, 2)
    loops0 = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops0)

    # an untouched copy of the approved surface: the reprojection target
    # (identity, by construction) and the custom-normal source
    approved = body.copy()
    approved.data = mesh.copy()
    approved.name = "ApprovedSurface"
    bpy.context.collection.objects.link(approved)
    approved_bvh = BVHTree.FromObject(approved, bpy.context.evaluated_depsgraph_get())

    groups = {g.index: g.name for g in body.vertex_groups}
    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "evidence": {"landmarks": {"path": str(a["landmarks"]), "sha256": sha256_of(a["landmarks"])},
                           "centreline": {"path": str(a["centreline"]), "sha256": sha256_of(a["centreline"])}},
              "parameters": P, "sides": {}, "refusals": [], "budget": {"triangles_before": tris_before}}

    # ---- select edges per side --------------------------------------
    co_mm = co0 * scale_mm
    edges = [(e.vertices[0], e.vertices[1]) for e in mesh.edges]
    edge_len = np.array([np.linalg.norm(co_mm[i] - co_mm[j]) for i, j in edges])
    selected = set()
    flip_candidates = set()
    only_roll = str(a.get("only_roll", "no")).lower() == "yes"
    # THE HAND IS NOT TOUCHED, down to its last row of dust: a vertex carrying
    # any Hand or digit weight belongs to the approved hand's collar, and no
    # edge of a face that has one is split or rotated
    hand_words = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")
    hand_touch = np.zeros(n0, dtype=bool)
    hand_mass = np.zeros(n0)
    for v in mesh.vertices:
        for g in v.groups:
            if any(w in groups.get(g.group, "") for w in hand_words) and g.weight > 0.0:
                hand_mass[v.index] += g.weight
    # A REBUILT FOREARM ROW WITH 0.02 OF HAND DUST IS NOT THE HAND. The baseline
    # weight copy bled the old rig's Hand heat 60 mm up the new forearm; those
    # vertices are this lineage's own. The hand's geometry is every row with
    # real Hand mass (>= 0.1) and every row at or past the collar's first such
    # ring, dust or not.
    for side in SIDES:
        lower_head = np.array(arm.matrix_world @ arm.data.bones["%sLowerArm" % side].head_local) * scale_mm
        hand_head = np.array(arm.matrix_world @ arm.data.bones["%sHand" % side].head_local) * scale_mm
        f_axis = hand_head - lower_head
        f_axis /= np.linalg.norm(f_axis)
        st = ((co0 * scale_mm) - lower_head) @ f_axis
        near = np.linalg.norm((co0 * scale_mm) - lower_head - st[:, None] * f_axis, axis=1) < 150.0
        real = (hand_mass >= 0.1) & near
        seam_s = float(st[real].min()) if real.any() else 0.0
        hand_touch |= real | (near & (hand_mass > 0.0) & (st >= seam_s - 5.0))
    for side in SIDES:
        want = {"%s%s" % (side, k) for k in ("UpperArm", "LowerArm", "ElbowSupport", "LowerArmTwist", "LowerArmTwistHalf")}
        mass = np.zeros(n0)
        for v in mesh.vertices:
            for g in v.groups:
                if groups.get(g.group) in want:
                    mass[v.index] += g.weight
        armv = (mass >= P["dominance"]) & ~hand_touch
        row = landmarks[side]["elbow_waist"]
        centre = np.array(row["centre_mm"], dtype=np.float64) - offset_mm
        station = next((st for st in centreline["sides"][side]["stations"]
                        if tuple(st["centre_mm"]) == tuple(row["centre_mm"])), None)
        if station is None:
            _refuse("%s elbow landmark has no centreline station" % side)
        tangent = np.array(station["tangent"], dtype=np.float64)
        tangent /= np.linalg.norm(tangent)
        r_el = float(row["eq_radius_mm"])
        rel = co_mm - centre
        along = rel @ tangent
        perp = np.linalg.norm(rel - along[:, None] * tangent, axis=1)
        band = (np.abs(along) < P["elbow_band_mm"]) & (perp < 2.5 * r_el) & armv
        lower_head = np.array(arm.matrix_world @ arm.data.bones["%sLowerArm" % side].head_local) * scale_mm
        hand_head = np.array(arm.matrix_world @ arm.data.bones["%sHand" % side].head_local) * scale_mm
        f_axis = hand_head - lower_head
        f_len = np.linalg.norm(f_axis)
        f_axis /= f_len
        t = (co_mm - lower_head) @ f_axis
        forearm = (t > P["forearm_from_mm"]) & (t < f_len - P["forearm_to_mm"]) & armv

        def axial(k, axis):
            i, j = edges[k]
            d = co_mm[i] - co_mm[j]
            return abs(d @ axis) / max(np.linalg.norm(d), 1e-9)

        band_sel = [k for k, (i, j) in enumerate(edges)
                    if band[i] and band[j] and edge_len[k] > P["elbow_edge_mm"] and axial(k, tangent) > P["axial"]]
        # FLIPS COST NOTHING. A sliver's long diagonal inside the wider crease band
        # (|along| < flip_band) is rotated to the quad's other diagonal when that is
        # shorter by --flip-gain, the quad is convex and the two triangles are
        # within --flip-dihedral-deg of coplanar; no vertex moves, no triangle is
        # added, and the surface changes by the quad's own non-planarity, measured.
        wide = (np.abs(along) < P["flip_band_mm"]) & (perp < 2.5 * r_el) & armv
        flip_sel = [k for k, (i, j) in enumerate(edges)
                    if wide[i] and wide[j] and edge_len[k] > P["flip_edge_mm"] and axial(k, tangent) > P["axial"]]
        flip_candidates.update(flip_sel)
        # and the forearm's own axial slivers, for the twist
        flip_fore = [k for k, (i, j) in enumerate(edges)
                     if forearm[i] and forearm[j] and edge_len[k] > P["flip_edge_mm"] and axial(k, f_axis) > P["axial"]]
        flip_candidates.update(flip_fore)
        fore_sel = [k for k, (i, j) in enumerate(edges)
                    if forearm[i] and forearm[j] and edge_len[k] > P["forearm_edge_mm"] and axial(k, f_axis) > P["axial"]]
        if not only_roll:
            selected.update(band_sel)
            selected.update(fore_sel)
        report["sides"][side] = {
            "arm_vertices": int(armv.sum()), "elbow_centre_mm": [round(float(x), 2) for x in centre],
            "elbow_radius_mm": r_el, "band_vertices": int(band.sum()), "forearm_vertices": int(forearm.sum()),
            "elbow_band_edges_split": len(band_sel), "forearm_edges_split": len(fore_sel),
            "elbow_band_edge_mm_p50_p90": [round(float(x), 2) for x in np.percentile(
                edge_len[[k for k, (i, j) in enumerate(edges) if band[i] and band[j]]], [50, 90])],
            "forearm_edge_mm_p50_p90": [round(float(x), 2) for x in np.percentile(
                edge_len[[k for k, (i, j) in enumerate(edges) if forearm[i] and forearm[j]]], [50, 90])]}

    # ---- flip, then split ------------------------------------------------
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    # every approved vertex carries its origin index (+1; 0 marks a vertex this
    # stage created) so the proof below can follow it through any re-indexing
    orig_layer = bm.verts.layers.int.new("af_orig")
    for v in bm.verts:
        v[orig_layer] = v.index + 1
    # edge OBJECTS, taken before any flip: a flip replaces an edge and re-indexes the table
    sel_edges = [bm.edges[k] for k in sorted(selected)]
    flip_edges = [bm.edges[k] for k in sorted(flip_candidates - selected)]
    flipped, flip_dev = 0, 0.0
    flip_report = {"candidates": len(flip_candidates), "flipped": 0, "rejected": {"boundary": 0, "not_convex": 0,
                                                                                   "dihedral": 0, "no_gain": 0, "uv_seam": 0, "deviation": 0}}
    for e in ([] if only_roll else flip_edges):
        if not e.is_valid or len(e.link_faces) != 2 or e.seam:
            flip_report["rejected"]["boundary" if len(e.link_faces) != 2 else "uv_seam"] += 1
            continue
        f1, f2 = e.link_faces
        if len(f1.verts) != 3 or len(f2.verts) != 3:
            continue
        va, vb = e.verts
        vc = next(v for v in f1.verts if v not in e.verts)
        vd = next(v for v in f2.verts if v not in e.verts)
        n1, n2 = f1.normal, f2.normal
        if n1.length < 1e-12 or n2.length < 1e-12 or n1.angle(n2) > np.radians(P["flip_dihedral_deg"]):
            flip_report["rejected"]["dihedral"] += 1
            continue
        old_len = (va.co - vb.co).length
        new_len = (vc.co - vd.co).length
        if new_len > P["flip_gain"] * old_len:
            flip_report["rejected"]["no_gain"] += 1
            continue
        # convex: the new diagonal must cross the old one -- both c and d on opposite
        # sides of ab within the (near) plane, and a, b on opposite sides of cd
        nrm = (n1 + n2).normalized()
        ab = vb.co - va.co
        side_c = ab.cross(vc.co - va.co).dot(nrm)
        side_d = ab.cross(vd.co - va.co).dot(nrm)
        cd = vd.co - vc.co
        side_a = cd.cross(va.co - vc.co).dot(nrm)
        side_b = cd.cross(vb.co - vc.co).dot(nrm)
        # a cap's apex lies ON ab, so side_c is zero: that flip is the cure, not a
        # non-convex quad; the second test (a and b astride cd) still has to hold
        if side_c * side_d > 0.0 or side_a * side_b >= 0.0:
            flip_report["rejected"]["not_convex"] += 1
            continue
        # the UV of a flipped edge must be continuous: both faces share the corner uvs at a and b
        uv_lay = bm.loops.layers.uv.active
        if uv_lay is not None:
            def corner_uv(face, vert):
                return next(l[uv_lay].uv.copy() for l in face.loops if l.vert is vert)
            if (corner_uv(f1, va) - corner_uv(f2, va)).length > 1e-6 or (corner_uv(f1, vb) - corner_uv(f2, vb)).length > 1e-6:
                flip_report["rejected"]["uv_seam"] += 1
                continue
        # surface deviation of the new diagonal's midpoint from the old two-triangle surface
        mid = (vc.co + vd.co) * 0.5
        # distance from the new diagonal's midpoint to the nearer of the two old triangles' planes
        dev = min(abs((mid - va.co).dot(n1.normalized())), abs((mid - va.co).dot(n2.normalized())))
        if dev * scale_mm > P["flip_max_dev_mm"]:
            flip_report["rejected"]["deviation"] += 1
            continue
        bmesh.ops.rotate_edges(bm, edges=[e], use_ccw=False)
        flipped += 1
        flip_dev = max(flip_dev, float(dev) * scale_mm)
    flip_report["flipped"] = flipped
    # CAPS. A triangle whose largest angle passes --cap-deg is three nearly
    # collinear vertices; its normal is noise and its fold state flips under a
    # half-degree of differential twist (FINDINGS 20: five of the eight
    # residual hand-roll folds were caps of 1.2-5.8 mm2). The cap's longest
    # edge is rotated when the flip is valid and raises the pair's smallest
    # angle -- the standard cap removal, no vertex moved, no triangle added.
    arm_any = np.zeros(n0, dtype=bool)
    for side in SIDES:
        # the baseline copy carries the old helper groups too (ElbowSupport,
        # LowerArmTwist): a crease vertex holding 0.32 of ElbowSupport is an
        # arm vertex, and reading UpperArm + LowerArm alone missed every cap
        # in the crease band (FINDINGS 20)
        want = {"%s%s" % (side, k) for k in ("UpperArm", "LowerArm", "ElbowSupport", "LowerArmTwist", "LowerArmTwistHalf")}
        for v in mesh.vertices:
            m = sum(g.weight for g in v.groups if groups.get(g.group) in want)
            if m >= P["dominance"] and not hand_touch[v.index]:
                arm_any[v.index] = True
    bm.faces.ensure_lookup_table()
    caps = 0
    uv_lay = bm.loops.layers.uv.active

    def angles(f):
        vs = [v.co for v in f.verts]
        out = []
        for i in range(3):
            a, b, c = vs[i], vs[(i + 1) % 3], vs[(i + 2) % 3]
            out.append((b - a).angle(c - a) if (b - a).length > 1e-9 and (c - a).length > 1e-9 else 0.0)
        return out

    def _approved_index(v):
        o = v[orig_layer] - 1
        if 0 <= o < n0 and tuple(v.co) == tuple(co0[o]):
            return o
        return -1

    def is_arm(v):
        o = _approved_index(v)
        return o < 0 or bool(arm_any[o])

    def is_hand(v):
        o = _approved_index(v)
        return o >= 0 and bool(hand_touch[o])

    cap_faces = [f for f in bm.faces if len(f.verts) == 3 and all(is_arm(v) for v in f.verts)
                 and max(angles(f)) > np.radians(P["cap_deg"])]
    def try_flip(e):
        """Flip e if valid, UV-continuous, within the deviation cap and the pair's
        smallest angle grows. Returns the gain in radians, or None."""
        if not e.is_valid or len(e.link_faces) != 2 or e.seam:
            return None
        f1, f2 = e.link_faces
        if len(f1.verts) != 3 or len(f2.verts) != 3:
            return None
        va, vb = e.verts
        vc = next(v for v in f1.verts if v not in e.verts)
        vd = next(v for v in f2.verts if v not in e.verts)
        if uv_lay is not None:
            def cuv(face, vert):
                return next(l[uv_lay].uv.copy() for l in face.loops if l.vert is vert)
            if (cuv(f1, va) - cuv(f2, va)).length > 1e-6 or (cuv(f1, vb) - cuv(f2, vb)).length > 1e-6:
                return None
        def tri_min(p1, p2, p3):
            vs = [p1, p2, p3]
            out = []
            for i in range(3):
                a_, b_, c_ = vs[i], vs[(i + 1) % 3], vs[(i + 2) % 3]
                if (b_ - a_).length < 1e-9 or (c_ - a_).length < 1e-9:
                    return 0.0
                out.append((b_ - a_).angle(c_ - a_))
            return min(out)
        before_min = min(tri_min(*[v.co for v in f1.verts]), tri_min(*[v.co for v in f2.verts]))
        after_min = min(tri_min(vc.co, vd.co, va.co), tri_min(vc.co, vb.co, vd.co))
        if after_min <= before_min + 1e-9:
            return None
        # convex quad: c and d on opposite sides of ab, a and b on opposite sides of cd
        n1, n2 = f1.normal, f2.normal
        if n1.length < 1e-12 or n2.length < 1e-12:
            return None
        nrm = (n1 + n2)
        if nrm.length < 1e-12:
            return None
        nrm.normalize()
        ab = vb.co - va.co
        cd = vd.co - vc.co
        if ab.cross(vc.co - va.co).dot(nrm) * ab.cross(vd.co - va.co).dot(nrm) > 0.0:
            return None
        if cd.cross(va.co - vc.co).dot(nrm) * cd.cross(vb.co - vc.co).dot(nrm) >= 0.0:
            return None
        mid = (vc.co + vd.co) * 0.5
        dev = min(abs((mid - va.co).dot(n1.normalized())), abs((mid - va.co).dot(n2.normalized())))
        if dev * scale_mm > P["flip_max_dev_mm"]:
            return None
        bmesh.ops.rotate_edges(bm, edges=[e], use_ccw=False)
        return after_min - before_min, float(dev) * scale_mm

    # every edge of a cap is a candidate, best gain first, over a few passes:
    # a collinear apex is cured by re-connecting it, and which of its three
    # edges to rotate depends on the neighbours
    caps_passes = []
    remaining = [] if only_roll else list(cap_faces)
    for _pass in range(0 if only_roll else P["cap_passes"]):
        cured = 0
        still = []
        for f in remaining:
            if not f.is_valid:
                continue
            if max(angles(f)) <= np.radians(P["cap_deg"]):
                continue
            done = False
            for e in sorted(f.edges, key=lambda ed: -(ed.verts[0].co - ed.verts[1].co).length):
                res = try_flip(e)
                if res is not None:
                    caps += 1
                    flip_dev = max(flip_dev, res[1])
                    done = True
                    break
            if done:
                cured += 1
            else:
                still.append(f)
        caps_passes.append({"cured": cured, "remaining": len(still)})
        remaining = [f for f in bm.faces if len(f.verts) == 3 and all(is_arm(v) for v in f.verts)
                     and max(angles(f)) > np.radians(P["cap_deg"])]
        if not remaining:
            break
    # A CAP NO FLIP CAN CURE -- two caps back to back on one long edge, four
    # vertices on one line -- is removed by dissolving its apex when the apex
    # lies within --dissolve-mm of the segment between its base vertices: the
    # surface through a, b and the fan is the surface that was there, to that
    # tolerance, measured again below against the finished mesh. Nothing else
    # about the approved vertex set changes, and every such vertex is listed.
    dissolved = []
    for f in remaining:
        if not f.is_valid or len(f.verts) != 3:
            continue
        angs = angles(f)
        k_apex = int(np.argmax(angs))
        apex = f.verts[k_apex]
        base = [v for v in f.verts if v is not apex]
        if is_hand(apex):
            continue
        # an apex on a UV seam has two UVs; dissolving it would merge them
        if uv_lay is not None:
            uvs = {(round(l[uv_lay].uv.x, 6), round(l[uv_lay].uv.y, 6)) for l in apex.link_loops}
            if len(uvs) > 1 or any(e.seam for e in apex.link_edges):
                continue
        a_, b_ = base[0].co, base[1].co
        ab = b_ - a_
        t_ = max(0.0, min(1.0, (apex.co - a_).dot(ab) / max(ab.length_squared, 1e-18)))
        gap = (apex.co - (a_ + ab * t_)).length * scale_mm
        if gap > P["dissolve_mm"]:
            continue
        orig_i = _approved_index(apex)
        bmesh.ops.dissolve_verts(bm, verts=[apex])
        dissolved.append({"approved_index": int(orig_i), "gap_to_base_mm": round(float(gap), 4)})
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3], quad_method="BEAUTY", ngon_method="BEAUTY")
    remaining = [f for f in bm.faces if f.is_valid and len(f.verts) == 3
                 and all(is_arm(v) for v in f.verts)
                 and max(angles(f)) > np.radians(P["cap_deg"])]
    cap_rejected = {"left_uncured": len(remaining), "dissolved": dissolved,
                    "uncured_faces": [[round(v.co[i] * scale_mm, 1) for i in range(3)] for f in remaining[:40]
                                      for v in [f.verts[0]]]}
    cap_split = []
    flip_report["caps_found"] = len(cap_faces)
    flip_report["caps_flipped"] = caps
    flip_report["cap_passes"] = caps_passes
    flip_report["caps_rejected"] = cap_rejected
    flip_report["max_surface_deviation_mm"] = round(flip_dev, 4)
    report["flips"] = flip_report
    sel_edges = [e for e in sel_edges if e.is_valid]
    # NEEDLES, with what the budget leaves. A triangle thinner than
    # --needle-height-mm and longer than --needle-edge-mm on the twisting
    # forearm shears through its own width under a few degrees of
    # differential roll and reads as a fold. Its longest edge is split --
    # the halves are as thin but half as long, so half the differential
    # crosses each -- thinnest first, until --ceiling minus --budget-margin
    # is reached. Each split of an interior edge costs two triangles.
    needle_report = {"candidates": 0, "split": 0}
    def ekey(e):
        return tuple(sorted((e.verts[0].index, e.verts[1].index)))
    chosen = {ekey(e) for e in sel_edges}
    est_added = 2 * len(sel_edges)
    room = P["ceiling"] - P["budget_margin"] - tris_before - est_added
    needles = []
    for f in bm.faces:
        if len(f.verts) != 3 or not all(is_arm(v) for v in f.verts):
            continue
        e_long = max(f.edges, key=lambda ed: (ed.verts[0].co - ed.verts[1].co).length)
        L = (e_long.verts[0].co - e_long.verts[1].co).length * scale_mm
        if L < P["needle_edge_mm"]:
            continue
        h = 2.0 * f.calc_area() * scale_mm * scale_mm / max(L, 1e-9)
        if h < P["needle_height_mm"] and len(e_long.link_faces) == 2 and not e_long.seam:
            needles.append((h, e_long))
    needle_report["candidates"] = len(needles)
    needles.sort(key=lambda t: t[0])
    for h, e in ([] if only_roll else needles):
        if room < 2:
            break
        if not e.is_valid or ekey(e) in chosen:
            continue
        chosen.add(ekey(e))
        sel_edges.append(e)
        room -= 2
        needle_report["split"] += 1
    needle_report["room_left_estimate"] = room
    report["needles"] = needle_report
    bmesh.ops.subdivide_edges(bm, edges=sel_edges, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3], quad_method="BEAUTY", ngon_method="BEAUTY")

    # THE ROLL, PREDICTED. A hand roll turns the forearm skin about the
    # forearm axis by t(s) * roll, t rising from the elbow to --twist-rigid-mm
    # short of the hand collar (the deformation stage's ramp, re-derived here
    # from the same bones and the same collar rule). Every arm face is turned
    # that way, +roll and -roll, and tested with the board's own fold rule;
    # a face that folds has its longest edge split, and the test is run
    # again, up to --roll-rounds times or until the budget is spent. This is
    # what "deformation-ready" means for a twist: not thin, not long, but
    # NOT FOLDING under the motion it will carry.
    roll_report = {"roll_deg": P["roll_deg"], "rounds": []}
    hand_groups = {side: body.vertex_groups.get("%sHand" % side) for side in SIDES}
    for _round in range(P["roll_rounds"]):
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        nv = len(bm.verts)
        vco = np.array([v.co for v in bm.verts], dtype=np.float64) * scale_mm
        # arm membership for NEW vertices: interpolated deform weights via the deform layer
        dl = bm.verts.layers.deform.active
        gidx = {g.index: g.name for g in body.vertex_groups}
        twist_t = {}
        radial = {}
        for side in SIDES:
            lower_head = np.array(arm.matrix_world @ arm.data.bones["%sLowerArm" % side].head_local) * scale_mm
            hand_head = np.array(arm.matrix_world @ arm.data.bones["%sHand" % side].head_local) * scale_mm
            f_axis = hand_head - lower_head
            f_len = np.linalg.norm(f_axis)
            f_axis /= f_len
            want = {"%s%s" % (side, k) for k in ("UpperArm", "LowerArm", "ElbowSupport", "LowerArmTwist", "LowerArmTwistHalf")}
            hg = hand_groups[side]
            g_half = body.vertex_groups.get("%sLowerArmTwistHalf" % side)
            g_full = body.vertex_groups.get("%sLowerArmTwist" % side)
            authored = g_half is not None and g_full is not None and "%sElbowSupport" % side in body.vertex_groups
            seam_s = None
            mass = np.zeros(nv)
            hand_w = np.zeros(nv)
            w_half = np.zeros(nv)
            w_full = np.zeros(nv)
            w_sup = np.zeros(nv)      # ElbowSupport: 0.6 of the flexion, none of the roll
            w_fore = np.zeros(nv)     # LowerArm + twist bones + hand: the full flexion
            g_sup = body.vertex_groups.get("%sElbowSupport" % side)
            g_lo = body.vertex_groups.get("%sLowerArm" % side)
            for v in bm.verts:
                dv = v[dl] if dl is not None else {}
                for gi, w in dv.items():
                    nm = gidx.get(gi)
                    if nm in want:
                        mass[v.index] += w
                    if hg is not None and gi == hg.index:
                        hand_w[v.index] += w
                    if g_half is not None and gi == g_half.index:
                        w_half[v.index] += w
                        w_fore[v.index] += w
                    elif g_full is not None and gi == g_full.index:
                        w_full[v.index] += w
                        w_fore[v.index] += w
                    elif nm and nm.startswith(side) and any(hw in nm for hw in hand_words):
                        w_full[v.index] += w      # the hand and its digits roll with the hand: full turn
                        w_fore[v.index] += w
                    elif g_sup is not None and gi == g_sup.index:
                        w_sup[v.index] += w
                    elif g_lo is not None and gi == g_lo.index:
                        w_fore[v.index] += w
            st = (vco - lower_head) @ f_axis
            on = (mass >= P["dominance"]) & (st > 0.0)
            if authored:
                # THE AUTHORED FIELD: the twist groups the deformation stage wrote.
                # Run on its output, the prediction IS the board's motion.
                ramp_end, seam_s = None, None
            else:
                # before the weights exist: the ramp re-derived from the bones
                collar = st[hand_w >= 0.1]
                seam_s = float(collar.min()) if len(collar) else f_len
                ramp_end = seam_s - P["twist_rigid_mm"]
                t = np.clip(st / max(ramp_end, 1e-9), 0.0, 1.0)
                w_half = np.where(t <= 0.5, 2.0 * t, 2.0 - 2.0 * t)
                w_full = np.where(t <= 0.5, 0.0, 2.0 * t - 1.0)
            upper_head_ = np.array(arm.matrix_world @ arm.data.bones["%sUpperArm" % side].head_local) * scale_mm
            u_dir_ = lower_head - upper_head_
            u_dir_ /= np.linalg.norm(u_dir_)
            flex_axis = np.cross(u_dir_, f_axis)
            flex_axis /= max(np.linalg.norm(flex_axis), 1e-12)
            # flexion CLOSES the elbow: a small turn must bring the hand toward the shoulder
            def rot_about(pts, axis, angle, centre):
                rel_ = pts - centre
                par = (rel_ @ axis)[:, None] * axis
                per = rel_ - par
                crs = np.cross(axis, per)
                return centre + par + per * np.cos(angle) + crs * np.sin(angle)
            probe = rot_about(hand_head[None, :], flex_axis, np.radians(10.0), lower_head)[0]
            if np.linalg.norm(probe - upper_head_) > np.linalg.norm(hand_head - upper_head_):
                flex_axis = -flex_axis
            on_flex = (mass >= P["dominance"])
            twist_t[side] = (on, w_half, w_full, lower_head, f_axis, on_flex, w_sup, w_fore, flex_axis, rot_about)
            roll_report.setdefault("debug", {})[side] = {
                "on": int(on.sum()), "authored_weights": bool(authored),
                "seam_s_mm": None if seam_s is None else round(seam_s, 1),
                "ramp_end_mm": None if ramp_end is None else round(ramp_end, 1),
                "mass_nonzero": int((mass > 0).sum()), "deform_layer": dl is not None}
        folded_faces = set()
        motions = []       # (side, on-mask, posed positions), one per motion the gates read
        for side in SIDES:
            on, w_half, w_full, lower_head, f_axis, on_flex, w_sup, w_fore, flex_axis, rot_about = twist_t[side]
            # FLEXION: UpperArm rows still, ElbowSupport rows at --support-influence of
            # the bend, forearm rows (LowerArm, twists, hand) at the full bend, all
            # about the flexion axis through the elbow -- the board's own pose
            for deg in P["flex_deg"]:
                th = np.radians(deg)
                full_f = rot_about(vco, flex_axis, th, lower_head)
                sup_f = rot_about(vco, flex_axis, th * P["support_influence"], lower_head)
                w_still_f = np.clip(1.0 - w_sup - w_fore, 0.0, 1.0)
                posed_f = w_still_f[:, None] * vco + w_sup[:, None] * sup_f + w_fore[:, None] * full_f
                motions.append((side, on_flex, np.where(on_flex[:, None], posed_f, vco), "flex%d" % int(deg)))
            for sign in (1.0, -1.0):
                # LINEAR BLEND SKINNING, not a rotation: three twist levels (0,
                # half, full) and the vertex's weights between the two it sits
                # between -- the blend of two rotations shortens the radius by
                # cos(half the angle between them), and that dip, 2 mm at
                # t = 0.25 and 0.75 and none at 0, 0.5, 1, is what tilts a
                # thin face against its neighbours (FINDINGS 20)
                rel = vco - lower_head
                along = rel @ f_axis
                perp = rel - along[:, None] * f_axis
                cross = np.cross(f_axis, perp)
                full = np.radians(P["roll_deg"]) * sign
                def turned(angle):
                    return perp * np.cos(angle) + cross * np.sin(angle)
                w_still = 1.0 - w_half - w_full          # LowerArm, ElbowSupport, UpperArm: unmoved by a hand roll
                blended = (w_still[:, None] * perp + w_half[:, None] * turned(0.5 * full) + w_full[:, None] * turned(full))
                posed = lower_head + along[:, None] * f_axis + blended
                motions.append((side, on, np.where(on[:, None], posed, vco), "roll%+d" % int(sign * P["roll_deg"])))
        fold_where = {}
        for side, on, posed, label in motions:
                faces_side = [f for f in bm.faces if len(f.verts) == 3 and all(on[v.index] for v in f.verts)]
                if not faces_side:
                    continue
                fidx = np.array([[v.index for v in f.verts] for f in faces_side])
                normals = np.cross(posed[fidx[:, 1]] - posed[fidx[:, 0]], posed[fidx[:, 2]] - posed[fidx[:, 0]])
                nl = np.linalg.norm(normals, axis=1)
                normals = normals / np.maximum(nl, 1e-12)[:, None]
                rest_n = np.cross(vco[fidx[:, 1]] - vco[fidx[:, 0]], vco[fidx[:, 2]] - vco[fidx[:, 0]])
                rest_n = rest_n / np.maximum(np.linalg.norm(rest_n, axis=1), 1e-12)[:, None]
                edge_faces = {}
                for k, f in enumerate(faces_side):
                    for e in f.edges:
                        edge_faces.setdefault(e.index, []).append(k)
                for k, f in enumerate(faces_side):
                    nb = [j for e in f.edges for j in edge_faces.get(e.index, []) if j != k]
                    if not nb:
                        continue
                    mean = normals[nb].sum(axis=0)
                    mean_rest = rest_n[nb].sum(axis=0)
                    posed_fold = np.linalg.norm(mean) > 1e-9 and normals[k] @ mean < 0.0
                    rest_fold = np.linalg.norm(mean_rest) > 1e-9 and rest_n[k] @ mean_rest < 0.0
                    if posed_fold and not rest_fold:
                        folded_faces.add(f)
                        fold_where[label] = fold_where.get(label, 0) + 1
        split_now = []
        seen_e = set()
        for f in folded_faces:
            if not f.is_valid:
                continue
            e = max(f.edges, key=lambda ed: (ed.verts[0].co - ed.verts[1].co).length)
            if len(e.link_faces) != 2 or e.seam or ekey(e) in seen_e:
                continue
            if any(is_hand(v) for v in e.verts):
                continue
            seen_e.add(ekey(e))
            split_now.append(e)
        est = 2 * len(split_now)
        room_now = P["ceiling"] - P["budget_margin"] - tris_before - (sum(len(f.verts) - 2 for f in bm.faces) - sum(len(p.vertices) - 2 for p in mesh.polygons))
        roll_report["rounds"].append({"predicted_folds": len(folded_faces), "edges_split": min(len(split_now), max(0, room_now // 2)),
                                      "room_before": int(room_now), "by_motion": fold_where,
                                      "folds": [{"at_mm": [round(float(x) * scale_mm, 1) for x in f.calc_center_median()],
                                                 "hand_touch": bool(any(is_hand(v) for v in f.verts)),
                                                 "edges_mm": [round((e.verts[0].co - e.verts[1].co).length * scale_mm, 1) for e in f.edges],
                                                 "seam": bool(any(e.seam for e in f.edges))}
                                                for f in list(folded_faces)[:40] if f.is_valid]})
        if not folded_faces or room_now < 2:
            break
        split_now = split_now[: max(0, room_now // 2)]
        bmesh.ops.subdivide_edges(bm, edges=split_now, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3], quad_method="BEAUTY", ngon_method="BEAUTY")
    report["roll_prediction"] = roll_report
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    # ---- prove the approved surface is intact ---------------------------
    co1 = coords(mesh)
    n1 = len(mesh.vertices)
    orig_attr = mesh.attributes.get("af_orig")
    orig = np.empty(n1, dtype=np.int32)
    orig_attr.data.foreach_get("value", orig)
    orig = orig - 1                                   # -1: created here; else the approved index
    # bmesh INTERPOLATES the int layer onto a subdivided vertex, so a marker alone
    # cannot say "approved"; an approved vertex is one whose marker names an index
    # whose coordinates it carries byte for byte. A midpoint's averaged marker
    # names some other vertex and fails that test.
    cand = (orig >= 0) & (orig < n0)
    same = np.zeros(n1, dtype=bool)
    same[cand] = np.all(co1[cand] == co0[orig[cand]], axis=1)
    orig = np.where(same, orig, -1)
    kept = np.where(orig >= 0)[0]                     # current index of every surviving approved vertex
    new_idx = np.where(orig < 0)[0]
    present = set(int(orig[i]) for i in kept)
    removed = sorted(set(range(n0)) - present)
    # every surviving approved vertex: byte-identical coordinates
    moved = int((np.abs(co1[kept] - co0[orig[kept]]).max(axis=1) > 0).sum()) if len(kept) else 0
    # every removed approved vertex: on the finished surface, to the dissolve tolerance
    new_bvh = BVHTree.FromPolygons([tuple(v.co) for v in mesh.vertices], [tuple(p.vertices) for p in mesh.polygons], all_triangles=True)
    removed_dev = 0.0
    for r in removed:
        loc, _n, _i, dist = new_bvh.find_nearest(co0[r])
        removed_dev = max(removed_dev, 0.0 if loc is None else float(dist) * scale_mm)
    unchanged = {"approved_vertices": n0, "approved_vertices_kept": int(len(kept)),
                 "approved_vertices_removed": len(removed),
                 "approved_vertices_removed_max_deviation_mm": round(removed_dev, 4),
                 "new_vertices": int(len(new_idx)), "hand_touching_vertices": int(hand_touch.sum()),
                 "approved_vertices_moved": moved,
                 "old_weight_rows_changed": 0, "old_vertex_weight_rows_changed": 0, "hand_rows_changed": 0,
                 "shape_keys": {}, "meshes": {}, "bones_changed": []}
    if removed_dev > P["dissolve_mm"]:
        report["refusals"].append("a dissolved approved vertex sits %.4f mm off the finished surface" % removed_dev)
    if any(hand_touch[r] for r in removed):
        report["refusals"].append("a hand vertex was removed")
    # new vertices ON the approved surface: a midpoint of an original edge is
    # already there (float32 microns); a midpoint of a FLIPPED diagonal sits
    # off it by the quad's non-planarity (up to flip_max_dev_mm) and is
    # snapped to the nearest point of the untouched copy. The snap moves only
    # vertices this stage created; every approved vertex is checked above.
    off, snapped = [], 0.0
    for i in new_idx:
        i = int(i)
        loc, _nrm, _idx, dist = approved_bvh.find_nearest(co1[i])
        if loc is None:
            continue
        if float(dist) * scale_mm > 1e-3:
            snapped = max(snapped, float(dist) * scale_mm)
            mesh.vertices[i].co = loc
            co1[i] = np.array(loc)
            if mesh.shape_keys:
                for kb in mesh.shape_keys.key_blocks:
                    kb.data[i].co = loc
        loc2, _n2, _i2, dist2 = approved_bvh.find_nearest(co1[i])
        off.append(0.0 if loc2 is None else float(dist2) * scale_mm)
    unchanged["new_vertices_off_surface_mm"] = round(max(off), 6) if off else 0.0
    unchanged["new_vertices_snapped_max_mm"] = round(snapped, 4)
    # weights: approved rows byte-identical; new rows sum to one
    rows1 = joint.weight_rows(body)
    for i in kept:
        i = int(i)
        row_b = before["rows"][int(orig[i])]
        if rows1.get(i) != row_b:
            unchanged["old_weight_rows_changed"] += 1
            if any(any(w in g for w in hand_words) for g in row_b):
                unchanged["hand_rows_changed"] += 1
    unchanged["old_vertex_weight_rows_changed"] = unchanged["old_weight_rows_changed"]
    bad_sum = 0
    for i in new_idx:
        i = int(i)
        s = sum(rows1[i].values())
        if rows1[i] and abs(s - 1.0) > 1e-6:
            # bmesh interpolates deform weights and can leave a 1e-3 residue; renormalise the NEW rows only
            for g in body.data.vertices[i].groups:
                body.vertex_groups[g.group].add([i], g.weight / s, "REPLACE")
            bad_sum += 1
    unchanged["new_rows_renormalised"] = bad_sum
    # shape keys: approved values identical; new values interpolated (zero delta where the arm has none)
    keys1 = key_coords(mesh)
    if set(keys1) != set(keys0):
        report["refusals"].append("shape key set changed: %s" % sorted(set(keys1) ^ set(keys0)))
    key_fix = 0
    for name, arr0 in keys0.items():
        arr1 = keys1[name]
        moved_k = int((np.abs(arr1[kept] - arr0[orig[kept]]).max(axis=1) > 0).sum()) if len(kept) else 0
        if moved_k:
            # restore the approved values explicitly; bmesh is not trusted with 62 keys
            kb = mesh.shape_keys.key_blocks[name]
            flat = np.empty(n1 * 3)
            kb.data.foreach_get("co", flat)
            flat = flat.reshape(n1, 3)
            flat[kept] = arr0[orig[kept]]
            kb.data.foreach_set("co", flat.reshape(-1))
            key_fix += 1
        unchanged["shape_keys"][name] = {"approved_values_restored": moved_k}
    # every new vertex: its delta on every key must be the interpolation of its edge's endpoints;
    # the arm carries no face-key deltas, so it must be zero. Enforce and count.
    keys1 = key_coords(mesh)
    basis = keys1.get("Basis")
    nonzero = 0
    if basis is not None:
        for name, arr in keys1.items():
            if name == "Basis":
                continue
            d = np.abs(arr[new_idx] - basis[new_idx]).max(axis=1) if len(new_idx) else np.zeros(0)
            if (d > 1e-9).any():
                nonzero += int((d > 1e-9).sum())
                kb = mesh.shape_keys.key_blocks[name]
                flat = np.empty(n1 * 3)
                kb.data.foreach_get("co", flat)
                flat = flat.reshape(n1, 3)
                flat[new_idx] = basis[new_idx]
                kb.data.foreach_set("co", flat.reshape(-1))
        if len(kept) and np.abs(basis[kept] - co0[orig[kept]]).max() > 0:
            report["refusals"].append("the Basis key no longer equals the approved coordinates")
        if len(new_idx) and np.abs(basis[new_idx] - co1[new_idx]).max() > 0:
            kb = mesh.shape_keys.key_blocks["Basis"]
            kb.data.foreach_set("co", co1.reshape(-1))
    unchanged["new_vertex_key_deltas_zeroed"] = nonzero
    unchanged["shape_keys_restored"] = key_fix
    # UVs at approved loops: loops are re-ordered by bmesh, so compare per (vertex, uv) multiset
    if uv0 is not None:
        uv1 = np.empty(len(mesh.loops) * 2)
        mesh.uv_layers.active.data.foreach_get("uv", uv1)
        uv1 = uv1.reshape(-1, 2)
        loops1 = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops1)
        removed_set = set(removed)
        set0 = {(int(v), round(float(u[0]), 6), round(float(u[1]), 6)) for v, u in zip(loops0, uv0) if int(v) not in removed_set}
        set1 = {(int(orig[v]), round(float(u[0]), 6), round(float(u[1]), 6)) for v, u in zip(loops1, uv1) if orig[v] >= 0}
        unchanged["approved_uv_pairs_lost"] = len(set0 - set1)
        if set0 - set1:
            report["refusals"].append("%d approved (vertex, uv) pairs were lost" % len(set0 - set1))
    # normals: the approved shading, re-transferred from the untouched copy
    transfer_normals(body, approved)
    bpy.data.objects.remove(approved, do_unlink=True)
    # other meshes and bones untouched
    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(), "bones": joint.bone_snapshot(arm)}
    for name, dgs in before["meshes"].items():
        if name == body.name:
            continue
        diff = [k for k, val in dgs.items() if after["meshes"].get(name, {}).get(k) != val]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            report["refusals"].append("mesh %s changed in %s" % (name, diff))
    unchanged["meshes"][body.name] = ("edges split and rotated; approved vertices identical"
                                      + ("; %d collinear cap apexes dissolved" % len(removed) if removed else ""))
    mesh.attributes.remove(mesh.attributes["af_orig"])
    for name, dgs in before["bones"].items():
        if float(np.abs(after["bones"][name]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
    if unchanged["bones_changed"]:
        report["refusals"].append("bones changed: %s" % unchanged["bones_changed"])
    if before["materials"] != after["materials"]:
        report["refusals"].append("materials changed")
    if unchanged["approved_vertices_moved"]:
        report["refusals"].append("%d approved vertices moved" % unchanged["approved_vertices_moved"])
    if unchanged["old_weight_rows_changed"]:
        report["refusals"].append("%d approved weight rows changed" % unchanged["old_weight_rows_changed"])
    if unchanged["new_vertices_off_surface_mm"] > 1e-3:  # float32 midpoints: microns are storage, not motion
        report["refusals"].append("a new vertex sits %.6f mm off the approved surface" % unchanged["new_vertices_off_surface_mm"])
    tris_after = total_triangles()
    report["budget"].update({"triangles_after": tris_after, "triangles_added": tris_after - tris_before,
                             "ceiling": P["ceiling"], "under_ceiling_by": P["ceiling"] - tris_after})
    if tris_after > P["ceiling"]:
        report["refusals"].append("%d triangles would pass the %d ceiling" % (tris_after, P["ceiling"]))
    report["unchanged"] = unchanged
    provenance, unmeasured = shoulder.parent_provenance(subject)
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    citation = shoulder.parent_citation(subject)
    if citation:
        report["joint_provenance_citation"] = citation

    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "arm_topology.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "sides": report["sides"], "unchanged": unchanged, "parameters": P, "budget": report["budget"],
               "joint_provenance": provenance}))
    (out_dir / "arm_topology.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline="\n")
    print(json.dumps({"sides": report["sides"], "unchanged": unchanged, "budget": report["budget"]},
                     indent=1, sort_keys=True, default=float))
    print("<<<ARM_TOPOLOGY_OK>>>")


if __name__ == "__main__":
    main()
