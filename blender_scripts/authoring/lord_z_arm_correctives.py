"""CORRECTIVE SHAPES FOR THE ELBOW, authored from the failed frames and driven at runtime.

Gary (2026-09-15) authorised the corrective-deformation stage on the
approved rest form: correct the 90 / 120 degree elbow failures (inner-
elbow folds, tears and crossings; the outer-elbow stretch), author
each side independently from its own failed frame, keep the Basis
exactly, keep the hands, relax no threshold, and prove the correction
is driven by a VRChat-supported runtime mechanism after export and
Unity assembly.

WHAT LINEAR SKINNING CANNOT DO. With the joints at the source elbow and
the support bone at 0.6 of the flexion, the skin on the olecranon side
still has to lengthen by r*theta (about 100 mm at 120 degrees) across
the blend, and the skin on the inner side has to lose the same amount.
Skinning has no material: it stretches the outer edges to 1.7-2.0x and
folds the inner ones through each other. A real arm recruits skin from
up the triceps and bulges the flesh of the crease sideways. That
motion is a SHAPE, not a weight, and this stage authors it.

HOW A SHAPE IS AUTHORED HERE, per side, per pose, from the frame that
failed:

  1. pose the rig exactly as the deformation board does (its own POSES
     and rig-derived axes, imported), evaluate the skinned surface P;
  2. in POSED space, over the elbow region (arm rows within
     --region-radii elbow radii of the joint, hand rows excluded,
     boundary ring pinned), relax the surface:
       * every edge toward its REST length (position-based), which
         moves outer-elbow strain up the arm and un-compresses the
         crease -- what skin does;
       * the crease sheets kept apart: the plane through the flexion
         axis and the crease bisector separates upper-arm skin from
         forearm skin, and no inner-side vertex may cross it by more
         than --crease-gap-mm/2;
       * the displacement field smoothed (edge-length weighted) so the
         result is flesh, not noise;
     until the board's hard counts (folds, tears, crossings over rest)
     are zero and its percentiles (p01, p99) are inside the gate limits
     for that pose, or --iterations is spent (then the stage REFUSES);
  3. take the corrected posed positions back to REST space through the
     inverse of each vertex's own skinning matrix (skinning is linear
     in the rest position, so the key reproduces the corrected frame
     EXACTLY, verified to --verify-mm); write it as a shape key that is
     zero everywhere outside the region and zero at neutral because it
     is never applied there.

THE DRIVER, AND WHY IT IS THE SAME IN BOTH APPLICATIONS. VRChat has no
elbow-angle parameter. What it has is Contacts: a VRCContactReceiver
in Proximity mode writes a 0..1 float to an animator parameter as a
sender approaches it, and an FX-layer 1D blend tree turns that float
into blend-shape weights. Two marker bones are added per side --
`{Side}ElbowContactU` on the UpperArm and `{Side}ElbowContactL` on the
LowerArm, each --contact-offset-mm from the joint on its bone's axis --
so the distance between them is a function of the elbow angle alone:
d = 2 * offset * cos(bend/2). The receiver's radius R turns it into
p = 1 - d/R. The same two bones drive the Blender shape keys through
a LOC_DIFF driver with the same expression, and the thresholds in
`corrective-driver.json` are the blend tree the Unity bridge builds.
The Blender board therefore measures the mechanism, not a stand-in.

    python -m tools.lb_qa lord_z_arm_correctives -- \\
        --subject <deformation rigged.blend> --out <dir> \\
        --landmarks <source-arm-landmarks.json> --centreline <source-arm-centreline.json> \\
        [--poses flex90,flex120] [--zero-pose flex45] [--region-radii 2.5] \\
        [--iterations 400] [--crease-gap-mm 3.0] [--contact-offset-mm 100] [--receiver-radius-mm 200]

It approves nothing. The board on its output is the measurement, the
Unity probe is the proof of the runtime path, and appearance is Gary's.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Matrix, Quaternion, Vector         # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_correctives")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402
from blender_scripts.qa import arm_deformation_board as board               # noqa: E402

SCHEMA = "af-arm-correctives/1"
STAGE = "lord_z_arm_correctives"
NEWLINE = chr(10)
SIDES = ("Left", "Right")
KEY_PREFIX = "LZ_Corrective"
#: the gate limits the solver aims at, per pose -- the same numbers
#: factory/qa/armgates.py reads; nothing here may be looser than there
P01_FLOOR = 0.70
P99_TO_90 = 1.35
P99_FULL = 1.50
FULL_FLEXION = ("flex120",)
SEAM_HAND_MASS = 0.1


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


def pose_angle_deg(pose_name):
    """The flexion this pose applies, from the board's own programme."""
    for role, axis_role, magnitude in board.POSES[pose_name]:
        if role == "lower" and axis_role == "flex":
            return float(magnitude)
    return 0.0


# --------------------------------------------------------------------- rig

class Rig:
    def __init__(self, arm, body, sides):
        self.arm, self.body = arm, body
        self.names = {s: board._bone_names(arm, s) for s in sides}
        self.axes = {s: board._derive_axes(arm, s, self.names[s]) for s in sides}

    def clear(self):
        for pb in self.arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    def apply(self, pose_name, side):
        self.clear()
        for role, axis_role, magnitude in board.POSES[pose_name]:
            degrees = (self.axes[side]["to_horizontal_deg"] if magnitude == "to_horizontal" else float(magnitude))
            if abs(degrees) < 1e-12:
                continue
            bone = self.names[side][role]
            rest = self.arm.data.bones[bone].matrix_local.to_3x3()
            local = rest.inverted() @ Vector(self.axes[side]["%s_axis" % axis_role])
            pb = self.arm.pose.bones[bone]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local.normalized(), math.radians(degrees))
        bpy.context.view_layer.update()

    def evaluated(self, obj=None):
        obj = obj or self.body
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        mw = np.array(obj.matrix_world)
        out = co @ mw[:3, :3].T + mw[:3, 3]
        ev.to_mesh_clear()
        return out

    def key_values(self, obj=None, prefix=KEY_PREFIX):
        """Driver results, read from the EVALUATED datablock (drivers write there)."""
        obj = obj or self.body
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        keys = ev.data.shape_keys
        if keys is None:
            return {}
        return {kb.name: float(kb.value) for kb in keys.key_blocks if kb.name.startswith(prefix)}

    def skin_matrices(self, obj):
        """Per vertex: the 4x4 world-space skinning matrix, from the weights and the pose."""
        arm = self.arm
        mw = np.array(arm.matrix_world)
        mw_inv = np.linalg.inv(mw)
        per_bone = {}
        for pb in arm.pose.bones:
            if not pb.bone.use_deform:
                continue
            per_bone[pb.name] = mw @ np.array(pb.matrix) @ np.linalg.inv(np.array(pb.bone.matrix_local)) @ mw_inv
        names = {g.index: g.name for g in obj.vertex_groups}
        n = len(obj.data.vertices)
        M = np.zeros((n, 4, 4))
        total = np.zeros(n)
        for v in obj.data.vertices:
            for g in v.groups:
                bm = per_bone.get(names.get(g.group))
                if bm is None or g.weight <= 0.0:
                    continue
                M[v.index] += g.weight * bm
                total[v.index] += g.weight
        for i in range(n):
            if total[i] > 1e-9:
                M[i] /= total[i]
            else:
                M[i] = np.eye(4)
        return M


# ------------------------------------------------------------------ measure

def hard_and_percentiles(pts, rest, faces, adj, arm_edges, rest_len, seg_members):
    normals = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])
    nl = np.linalg.norm(normals, axis=1)
    normals = normals / np.maximum(nl, 1e-12)[:, None]
    flipped = 0
    flipped_faces = []
    for k in range(len(faces)):
        nb = adj[k]
        if not nb:
            continue
        mean = normals[nb].sum(axis=0)
        if np.linalg.norm(mean) > 1e-9 and normals[k] @ mean < 0.0:
            flipped += 1
            flipped_faces.append(k)
    ratio = np.linalg.norm(pts[arm_edges[:, 0]] - pts[arm_edges[:, 1]], axis=1) / rest_len
    torn = int((ratio > board.TEAR_RATIO).sum())
    tree = BVHTree.FromPolygons([tuple(q) for q in pts], [tuple(int(i) for i in f) for f in faces], all_triangles=True)
    seen, crossing = set(), 0
    crossing_faces = set()
    fsets = [set(int(i) for i in f) for f in faces]
    for a, b in tree.overlap(tree):
        if a == b or (b, a) in seen:
            continue
        seen.add((a, b))
        if fsets[a] & fsets[b]:
            continue
        crossing += 1
        crossing_faces.add(a)
        crossing_faces.add(b)
    # per-vertex mean edge ratio, then segment percentiles, as the board does
    vsum = np.zeros(len(pts))
    vcount = np.zeros(len(pts))
    np.add.at(vsum, arm_edges[:, 0], ratio)
    np.add.at(vsum, arm_edges[:, 1], ratio)
    np.add.at(vcount, arm_edges[:, 0], 1)
    np.add.at(vcount, arm_edges[:, 1], 1)
    vr = np.where(vcount > 0, vsum / np.maximum(vcount, 1), 1.0)
    pct = {}
    for seg, members in seg_members.items():
        vals = vr[members]
        pct[seg] = {"p01": float(np.percentile(vals, 1)), "p99": float(np.percentile(vals, 99)),
                    "min": float(vals.min()), "max": float(vals.max())}
    return ({"flipped_faces": flipped, "torn_edges": torn, "self_intersecting_pairs": crossing,
             "_flipped_faces": flipped_faces, "_crossing_faces": sorted(crossing_faces)}, pct, vr)


# -------------------------------------------------------------------- main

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
    poses = [p for p in str(a.get("poses", "flex90,flex120")).split(",") if p]
    zero_pose = str(a.get("zero_pose", "flex45"))
    for p in poses + [zero_pose]:
        if p not in board.POSES or pose_angle_deg(p) <= 0.0:
            _refuse("pose %r is not a flexion pose of the board" % p)
    P = {"region_radii": float(a.get("region_radii", 3.5)), "iterations": int(a.get("iterations", 600)),
         "crease_gap_mm": float(a.get("crease_gap_mm", 8.0)), "contact_offset_mm": float(a.get("contact_offset_mm", 100.0)),
         "receiver_radius_mm": float(a.get("receiver_radius_mm", 200.0)), "sender_radius_mm": float(a.get("sender_radius_mm", 0.0)),
         "edge_stiffness": float(a.get("edge_stiffness", 0.5)), "smooth_lambda": float(a.get("smooth_lambda", 0.15)),
         "stay": float(a.get("stay", 0.0)), "untangle": float(a.get("untangle", 0.2)), "verify_mm": float(a.get("verify_mm", 0.01)),
         "radius_slack": float(a.get("radius_slack", -1.0)), "compress_floor": float(a.get("compress_floor", 0.75)),
         "check_every": int(a.get("check_every", 20)), "min_iterations": int(a.get("min_iterations", 200)),
         "margin": float(a.get("margin", 0.05)),
         "poses": poses, "zero_pose": zero_pose,
         "limits": {"p01_floor": P01_FLOOR, "p99_to_90": P99_TO_90, "p99_full_flexion": P99_FULL}}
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
    garments = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Beeruz_Arm")]
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    if mesh.shape_keys is None:
        _refuse("the body carries no shape keys; the Basis must exist to be preserved")
    basis0 = np.empty(len(mesh.vertices) * 3)
    mesh.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis0)
    basis0 = basis0.reshape(-1, 3).copy()
    for kb in mesh.shape_keys.key_blocks:
        if kb.name.startswith(KEY_PREFIX):
            _refuse("shape key %s already exists; this stage authors it once" % kb.name)
    existing_keys = [kb.name for kb in mesh.shape_keys.key_blocks]
    for kb in mesh.shape_keys.key_blocks:
        kb.value = 0.0

    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "evidence": {"landmarks": {"path": str(a["landmarks"]), "sha256": sha256_of(a["landmarks"])},
                           "centreline": {"path": str(a["centreline"]), "sha256": sha256_of(a["centreline"])}},
              "parameters": P, "sides": {}, "contacts": {}, "driver": {}, "refusals": [], "keys": []}

    rig = Rig(arm, body, SIDES)
    rig.clear()
    rest_world = rig.evaluated()
    n = len(mesh.vertices)
    groups = {g.index: g.name for g in body.vertex_groups}
    edges = np.array([(e.vertices[0], e.vertices[1]) for e in mesh.edges], dtype=np.int64)
    rest_len_all = np.linalg.norm(rest_world[edges[:, 0]] - rest_world[edges[:, 1]], axis=1)
    adjacency = [[] for _ in range(n)]
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)

    # ---- contact bones ----------------------------------------------
    offset_m = P["contact_offset_mm"] / scale_mm
    bpy.context.view_layer.objects.active = arm
    for other in bpy.data.objects:
        other.select_set(other is arm)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        for side in SIDES:
            up, lo = rig.names[side]["upper"], rig.names[side]["lower"]
            e_up, e_lo = ebs[up], ebs[lo]
            for nm in ("%sElbowContactU" % side, "%sElbowContactL" % side):
                if nm in ebs:
                    _refuse("bone %s already exists" % nm)
            u_dir = (e_up.tail - e_up.head).normalized()
            l_dir = (e_lo.tail - e_lo.head).normalized()
            cu = ebs.new("%sElbowContactU" % side)
            cu.head = Vector(e_lo.head) - u_dir * offset_m
            cu.tail = cu.head + u_dir * (0.01)
            cu.parent = e_up
            cu.use_connect = False
            cu.use_deform = False
            clo = ebs.new("%sElbowContactL" % side)
            clo.head = Vector(e_lo.head) + l_dir * offset_m
            clo.tail = clo.head + l_dir * (0.01)
            clo.parent = e_lo
            clo.use_connect = False
            clo.use_deform = False
            report["contacts"][side] = {
                "receiver_bone": cu.name, "sender_bone": clo.name,
                "receiver_head_mm": [round(v * scale_mm, 3) for v in cu.head],
                "sender_head_mm": [round(v * scale_mm, 3) for v in clo.head],
                "offset_from_joint_mm": P["contact_offset_mm"], "receiver_radius_mm": P["receiver_radius_mm"],
                "sender_radius_mm": P["sender_radius_mm"],
                "rest_distance_mm": round(float((cu.head - clo.head).length * scale_mm), 3),
                "model": "p = max(0, 1 - max(0, d - r_s) / R); d = |receiver - sender| in world space"}
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    def proximity(d_mm):
        return max(0.0, 1.0 - max(0.0, d_mm - P["sender_radius_mm"]) / P["receiver_radius_mm"])

    # ---- per side -------------------------------------------------------
    hand_groups = {side: body.vertex_groups.get(rig.names[side]["hand"]) for side in SIDES}
    key_deltas = {}      # key name -> (n,3) rest-space delta
    for side in SIDES:
        up, lo, hd = rig.names[side]["upper"], rig.names[side]["lower"], rig.names[side]["hand"]
        helper = ["%s%s" % (side, s) for s in ("ElbowSupport", "LowerArmTwist", "LowerArmTwistHalf")]
        want = {up: "upper", lo: "lower"}
        for h_ in helper:
            want[h_] = "lower"
        seg = {"upper": [], "lower": []}
        arm_mass = np.zeros(n)
        hand_mass = np.zeros(n)
        for v in mesh.vertices:
            m = {"upper": 0.0, "lower": 0.0}
            for g in v.groups:
                nm = groups.get(g.group)
                if nm in want:
                    m[want[nm]] += g.weight
                if hand_groups[side] is not None and g.group == hand_groups[side].index:
                    hand_mass[v.index] += g.weight
            arm_mass[v.index] = m["upper"] + m["lower"]
            best = max(m, key=m.get)
            if m[best] >= board.DOMINANCE:
                seg[best].append(v.index)
        members = set(seg["upper"]) | set(seg["lower"])
        seg_members = {k: np.array(sorted(v), dtype=np.int64) for k, v in seg.items()}
        if any(len(p.vertices) != 3 for p in mesh.polygons):
            _refuse("the body is not a triangle mesh; the hard counts are defined on triangles")
        faces = np.array([tuple(p.vertices) for p in mesh.polygons if all(i in members for i in p.vertices)], dtype=np.int64)
        face_index = [p.index for p in mesh.polygons if all(i in members for i in p.vertices)]
        edge_faces = {}
        for k, f in enumerate(faces):
            for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edge_faces.setdefault(tuple(sorted(e)), []).append(k)
        adj = [[] for _ in range(len(faces))]
        for lst in edge_faces.values():
            for x in lst:
                for y in lst:
                    if x != y:
                        adj[x].append(y)
        arm_edge_mask = np.array([(i in members and j in members) for i, j in edges])
        arm_edges = edges[arm_edge_mask]
        rest_len = rest_len_all[arm_edge_mask]

        # the elbow region: arm rows within region_radii of the joint, no hand rows
        row = landmarks[side]["elbow_waist"]
        elbow_c = (np.array(row["centre_mm"]) - offset_mm) / scale_mm
        r_el = float(row["eq_radius_mm"]) / scale_mm
        joint_w = np.array(arm.matrix_world @ arm.data.bones[lo].head_local)
        dist = np.linalg.norm(rest_world - joint_w, axis=1)
        region = (dist < P["region_radii"] * r_el) & (arm_mass > 0.0) & (hand_mass < SEAM_HAND_MASS)
        region_idx = np.where(region)[0]
        region_set = set(int(i) for i in region_idx)
        pinned = np.zeros(n, dtype=bool)
        for i in region_idx:
            if any(j not in region_set for j in adjacency[i]):
                pinned[i] = True
        free = region & ~pinned
        # side of the crease, by rest station relative to the joint
        u_head = np.array(arm.matrix_world @ arm.data.bones[up].head_local)
        u_dir_rest = (joint_w - u_head) / np.linalg.norm(joint_w - u_head)
        upper_side = ((rest_world - joint_w) @ u_dir_rest) < 0.0
        # edges inside the region (either end free)
        reg_edge_mask = np.array([(free[i] or free[j]) and (i in region_set and j in region_set) for i, j in edges])
        reg_edges = edges[reg_edge_mask]
        reg_len = rest_len_all[reg_edge_mask]
        inv_len = 1.0 / np.maximum(reg_len, 1e-6)
        # the flesh's rest radius: distance from each row to the nearer of the two bone
        # segments at rest. Under a bend the crease's excess skin must go OUTWARD --
        # it buckles into the arm otherwise, and two sheets buckling into each other
        # are exactly the crossings a flat separating plane cannot stop.
        def seg_dist(pts, a, b):
            ab = b - a
            t_ = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
            foot = a + t_[:, None] * ab
            d_ = pts - foot
            return np.linalg.norm(d_, axis=1), d_
        hand_head_rest = np.array(arm.matrix_world @ arm.data.bones[hd].head_local)
        r_up, _ = seg_dist(rest_world, u_head, joint_w)
        r_lo, _ = seg_dist(rest_world, joint_w, hand_head_rest)
        r_rest = np.minimum(r_up, r_lo)
        side_rec = {"region_vertices": int(region.sum()), "free_vertices": int(free.sum()), "pinned_ring": int(pinned.sum()),
                    "region_radius_mm": round(P["region_radii"] * r_el * scale_mm, 2), "poses": {}}
        rest_hard_full = None

        for pose_name in poses:
            rig.apply(pose_name, side)
            Pw = rig.evaluated()
            M = rig.skin_matrices(body)
            # self-check: the formula reproduces the evaluated skin (no key is active)
            check = np.einsum("nij,nj->ni", M[:, :3, :3], rest_world) + M[:, :3, 3]
            formula_err = float(np.abs(check - Pw).max() * scale_mm)
            if formula_err > P["verify_mm"]:
                _refuse("%s %s: the skinning formula misses the evaluated surface by %.4f mm; the shape "
                        "could not be inverted honestly" % (side, pose_name, formula_err))
            hard0, pct0, _ = hard_and_percentiles(Pw, rest_world, faces, adj, arm_edges, rest_len, seg_members)
            # the crease plane in this pose
            joint_p = np.array(arm.matrix_world @ arm.pose.bones[lo].head)
            hand_p = np.array(arm.matrix_world @ arm.pose.bones[hd].head)
            u_head_p = np.array(arm.matrix_world @ arm.pose.bones[up].head)
            u_dir = (joint_p - u_head_p) / np.linalg.norm(joint_p - u_head_p)
            l_dir = (hand_p - joint_p) / np.linalg.norm(hand_p - joint_p)
            axis = np.cross(u_dir, l_dir)
            axis /= max(np.linalg.norm(axis), 1e-12)
            bis = (-u_dir + l_dir)
            bis /= max(np.linalg.norm(bis), 1e-12)
            n_plane = np.cross(axis, bis)
            n_plane /= max(np.linalg.norm(n_plane), 1e-12)
            if (-u_dir) @ n_plane < 0:
                n_plane = -n_plane          # +n is the upper-arm side
            gap = 0.5 * P["crease_gap_mm"] / scale_mm
            limit_p99 = P99_FULL if pose_name in FULL_FLEXION else P99_TO_90

            X = Pw.copy()
            if rest_hard_full is None:
                rig.clear()
                rest_hard_full, _, _ = hard_and_percentiles(rest_world, rest_world, faces, adj, arm_edges, rest_len, seg_members)
                rig.apply(pose_name, side)
            rest_hard = rest_hard_full
            side_rec["rest_hard"] = {k: v for k, v in rest_hard.items() if not k.startswith("_")}
            log = []
            converged = False
            it_done = 0
            defect_verts = np.zeros(n, dtype=bool)
            # a rest fold or crossing is the hand collar's and is not this stage's to untangle
            rest_defect_faces = set(rest_hard["_flipped_faces"]) | set(rest_hard["_crossing_faces"])
            for it in range(1, P["iterations"] + 1):
                it_done = it
                # (e) untangle: the vertices of a folded or crossing face are drawn to the
                # mean of their neighbours (a positional umbrella), which flattens a
                # flipped sliver and separates two sheets the plane did not catch
                if defect_verts.any():
                    num = np.zeros_like(X)
                    den = np.zeros(n)
                    np.add.at(num, reg_edges[:, 0], X[reg_edges[:, 1]] * inv_len[:, None])
                    np.add.at(num, reg_edges[:, 1], X[reg_edges[:, 0]] * inv_len[:, None])
                    np.add.at(den, reg_edges[:, 0], inv_len)
                    np.add.at(den, reg_edges[:, 1], inv_len)
                    mean_pos = num / np.maximum(den, 1e-12)[:, None]
                    sel = defect_verts & free
                    X[sel] += P["untangle"] * (mean_pos[sel] - X[sel])
                # (a) edges toward rest length, Jacobi-accumulated
                d = X[reg_edges[:, 1]] - X[reg_edges[:, 0]]
                ln = np.linalg.norm(d, axis=1)
                dirv = d / np.maximum(ln, 1e-9)[:, None]
                # ONE-SIDED: stretched edges come back to rest length; compressed
                # edges are skin folding into a crease, which is what a crease is,
                # and are corrected only below --compress-floor of rest length
                # (the p01 gate reads 0.70; the floor sits above it)
                target = np.where(ln > reg_len, reg_len,
                                  np.where(ln < P["compress_floor"] * reg_len, P["compress_floor"] * reg_len, ln))
                corr = (ln - target)[:, None] * dirv * P["edge_stiffness"]
                acc = np.zeros_like(X)
                cnt = np.zeros(n)
                wi = free[reg_edges[:, 0]].astype(float)
                wj = free[reg_edges[:, 1]].astype(float)
                both = wi + wj
                both[both == 0] = 1.0
                np.add.at(acc, reg_edges[:, 0], corr * (wi / both)[:, None])
                np.add.at(acc, reg_edges[:, 1], -corr * (wj / both)[:, None])
                np.add.at(cnt, reg_edges[:, 0], wi)
                np.add.at(cnt, reg_edges[:, 1], wj)
                move = acc / np.maximum(cnt, 1.0)[:, None]
                X[free] += move[free]
                # (b0) the flesh keeps its radius: no free row nearer its bone than at rest
                du, vu = seg_dist(X, u_head_p, joint_p)
                dl, vl = seg_dist(X, joint_p, hand_p)
                use_up = du <= dl
                dcur = np.where(use_up, du, dl)
                vrad = np.where(use_up[:, None], vu, vl)
                short = free & (dcur < r_rest * (1.0 - P["radius_slack"])) if P["radius_slack"] >= 0.0 else np.zeros(n, dtype=bool)
                if short.any():
                    scale_ = (r_rest[short] * (1.0 - P["radius_slack"]) / np.maximum(dcur[short], 1e-9))[:, None]
                    foot = X[short] - vrad[short]
                    X[short] = foot + vrad[short] * scale_
                # (b) the crease sheets kept apart (inner side only)
                rel = X - joint_p
                inner = (rel @ bis) > 0.0
                sd = rel @ n_plane
                push_up = free & inner & upper_side & (sd < gap)
                push_lo = free & inner & ~upper_side & (sd > -gap)
                X[push_up] += (gap - sd[push_up])[:, None] * n_plane
                X[push_lo] -= (sd[push_lo] + gap)[:, None] * n_plane
                # (c) smooth the displacement field, edge-length weighted, free rows only
                disp = X - Pw
                num = np.zeros_like(X)
                den = np.zeros(n)
                np.add.at(num, reg_edges[:, 0], disp[reg_edges[:, 1]] * inv_len[:, None])
                np.add.at(num, reg_edges[:, 1], disp[reg_edges[:, 0]] * inv_len[:, None])
                np.add.at(den, reg_edges[:, 0], inv_len)
                np.add.at(den, reg_edges[:, 1], inv_len)
                mean_disp = num / np.maximum(den, 1e-12)[:, None]
                disp[free] = (1.0 - P["smooth_lambda"]) * disp[free] + P["smooth_lambda"] * mean_disp[free]
                # (d) a whisper of stay, for uniqueness
                disp[free] *= (1.0 - P["stay"])
                X = Pw + disp
                if it % P["check_every"] == 0 or it == P["iterations"]:
                    hard, pct, _ = hard_and_percentiles(X, rest_world, faces, adj, arm_edges, rest_len, seg_members)
                    over = {"folds": max(0, hard["flipped_faces"] - rest_hard["flipped_faces"]),
                            "torn": hard["torn_edges"],
                            "crossings": max(0, hard["self_intersecting_pairs"] - rest_hard["self_intersecting_pairs"])}
                    p01 = min(pct["upper"]["p01"], pct["lower"]["p01"])
                    p99 = max(pct["upper"]["p99"], pct["lower"]["p99"])
                    log.append({"iteration": it, **over, "p01": round(p01, 4), "p99": round(p99, 4),
                                "max_disp_mm": round(float(np.linalg.norm(disp, axis=1).max() * scale_mm), 2)})
                    defect_verts[:] = False
                    for k in set(hard["_flipped_faces"]) | set(hard["_crossing_faces"]):
                        if k in rest_defect_faces:
                            continue
                        for vi in faces[k]:
                            defect_verts[vi] = True
                    # converged: the gate limits hold -- and keep relaxing for margin
                    # until --min-iterations, because the first passing check sits at the
                    # limit (1.343 against 1.35 on the Right at 90 degrees, measured)
                    clean = over["folds"] == 0 and over["torn"] == 0 and over["crossings"] == 0
                    inside = p01 >= P01_FLOOR and p99 <= limit_p99
                    # with margin (--margin), a clean frame is accepted at once: the
                    # relaxation keeps moving material into the crease afterwards and
                    # can buy 0.03 of p99 with seven new crossings (3.9.3, measured)
                    with_margin = p01 >= P01_FLOOR + P["margin"] and p99 <= limit_p99 - P["margin"]
                    if clean and inside and (with_margin or it >= P["min_iterations"]):
                        converged = True
                        break
            hard1, pct1, _ = hard_and_percentiles(X, rest_world, faces, adj, arm_edges, rest_len, seg_members)
            residual = []
            for k in (set(hard1["_flipped_faces"]) | set(hard1["_crossing_faces"])) - rest_defect_faces:
                c = X[faces[k]].mean(axis=0)
                residual.append({"face": int(face_index[k]), "kind": "fold" if k in hard1["_flipped_faces"] else "crossing",
                                 "at_mm": [round(float(x) * scale_mm, 1) for x in c],
                                 "free": [bool(free[i]) for i in faces[k]], "in_region": [bool(region[i]) for i in faces[k]]})
            disp = X - Pw
            # (3) back to rest space through each vertex's own skinning matrix
            delta = np.zeros_like(rest_world)
            for i in region_idx:
                if np.linalg.norm(disp[i]) > 0.0:
                    delta[i] = np.linalg.solve(M[i, :3, :3], disp[i])
            # verify: skin (rest + delta) == X
            recon = np.einsum("nij,nj->ni", M[:, :3, :3], rest_world + delta) + M[:, :3, 3]
            inv_err = float(np.abs(recon - X).max() * scale_mm)
            key_name = "%s_%s_%s" % (KEY_PREFIX, side, pose_name.replace("flex", "Flex"))
            key_deltas[key_name] = delta
            d_mm = float(np.linalg.norm(
                np.array(arm.matrix_world @ arm.pose.bones["%sElbowContactU" % side].head)
                - np.array(arm.matrix_world @ arm.pose.bones["%sElbowContactL" % side].head)) * scale_mm)
            side_rec["poses"][pose_name] = {
                "key": key_name, "flexion_deg": pose_angle_deg(pose_name), "converged": converged,
                "iterations": it_done, "skin_formula_error_mm": round(formula_err, 5),
                "inverse_skin_error_mm": round(inv_err, 5),
                "before": {"hard": {k: v for k, v in hard0.items() if not k.startswith("_")}, "percentiles": pct0},
                "after": {"hard": {k: v for k, v in hard1.items() if not k.startswith("_")}, "percentiles": pct1},
                "residual_defects": residual[:40],
                "max_posed_displacement_mm": round(float(np.linalg.norm(disp, axis=1).max() * scale_mm), 3),
                "max_rest_delta_mm": round(float(np.linalg.norm(delta, axis=1).max() * scale_mm), 3),
                "vertices_moved": int((np.linalg.norm(delta, axis=1) > 1e-9).sum()),
                "contact_distance_mm": round(d_mm, 3), "proximity": round(proximity(d_mm), 5),
                "crease_plane": {"axis": [round(float(x), 6) for x in axis], "bisector": [round(float(x), 6) for x in bis],
                                 "normal_upper_side": [round(float(x), 6) for x in n_plane]},
                "log": log}
            if not converged:
                # the last check may still satisfy the limits (the cap reached after min_iterations)
                last = log[-1] if log else None
                ok_last = bool(last and last["folds"] == 0 and last["torn"] == 0 and last["crossings"] == 0
                               and last["p01"] >= P01_FLOOR and last["p99"] <= limit_p99)
                if ok_last:
                    converged = True
                else:
                    report["refusals"].append("%s %s: the solver did not reach the gate limits in %d iterations "
                                             "(last: %s)" % (side, pose_name, it_done, last))
            if inv_err > P["verify_mm"]:
                report["refusals"].append("%s %s: the rest-space key reproduces the corrected frame to %.4f mm, "
                                         "over %.3f" % (side, pose_name, inv_err, P["verify_mm"]))
        # the zero pose's contact reading, for the driver's threshold
        rig.apply(zero_pose, side)
        d0 = float(np.linalg.norm(
            np.array(arm.matrix_world @ arm.pose.bones["%sElbowContactU" % side].head)
            - np.array(arm.matrix_world @ arm.pose.bones["%sElbowContactL" % side].head)) * scale_mm)
        rig.clear()
        dr = float(np.linalg.norm(
            np.array(arm.matrix_world @ arm.pose.bones["%sElbowContactU" % side].head)
            - np.array(arm.matrix_world @ arm.pose.bones["%sElbowContactL" % side].head)) * scale_mm)
        side_rec["zero_pose"] = {"pose": zero_pose, "contact_distance_mm": round(d0, 3), "proximity": round(proximity(d0), 5)}
        side_rec["rest_contact"] = {"contact_distance_mm": round(dr, 3), "proximity": round(proximity(dr), 5)}
        report["sides"][side] = side_rec
    rig.clear()

    # ---- the keys, on the body and interpolated onto the garments ----------
    def add_key(obj, name, delta_obj):
        kb = obj.shape_key_add(name=name, from_mix=False)
        kb.slider_min, kb.slider_max = 0.0, 1.0
        base = np.empty(len(obj.data.vertices) * 3)
        obj.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", base)
        base = base.reshape(-1, 3)
        kb.data.foreach_set("co", (base + delta_obj).reshape(-1))
        kb.value = 0.0
        return kb

    mw_body = np.array(body.matrix_world)
    body_bvh = BVHTree.FromPolygons([tuple(v.co) for v in mesh.vertices], [tuple(p.vertices) for p in mesh.polygons], all_triangles=True)
    garment_keys = {}
    for name, delta_w in key_deltas.items():
        # world delta -> body object space
        delta_o = delta_w @ np.linalg.inv(mw_body[:3, :3]).T
        add_key(body, name, delta_o)
        report["keys"].append(name)
        for ob in garments:
            if ob.data.shape_keys is None:
                ob.shape_key_add(name="Basis", from_mix=False)
            gd = np.zeros((len(ob.data.vertices), 3))
            mw_g = np.array(ob.matrix_world)
            moved = 0
            for v in ob.data.vertices:
                pw = mw_g[:3, :3] @ np.array(v.co) + mw_g[:3, 3]
                pb_ = np.linalg.inv(mw_body[:3, :3]) @ (pw - mw_body[:3, 3])
                loc, _nrm, fidx, _dist = body_bvh.find_nearest(Vector(pb_))
                if loc is None:
                    continue
                poly = mesh.polygons[fidx]
                tri = [np.array(mesh.vertices[i].co) for i in poly.vertices]
                # barycentric weights of the nearest point
                v0, v1, v2 = tri
                d00 = (v1 - v0) @ (v1 - v0); d01 = (v1 - v0) @ (v2 - v0); d11 = (v2 - v0) @ (v2 - v0)
                d20 = (np.array(loc) - v0) @ (v1 - v0); d21 = (np.array(loc) - v0) @ (v2 - v0)
                den = d00 * d11 - d01 * d01
                if abs(den) < 1e-18:
                    w = np.array([1.0, 0.0, 0.0])
                else:
                    b1 = (d11 * d20 - d01 * d21) / den
                    b2 = (d00 * d21 - d01 * d20) / den
                    w = np.array([1.0 - b1 - b2, b1, b2])
                dl = sum(w[k] * delta_o[poly.vertices[k]] for k in range(3))
                if np.linalg.norm(dl) > 0.0:
                    gd[v.index] = np.linalg.inv(mw_g[:3, :3]) @ (mw_body[:3, :3] @ dl)
                    moved += 1
            add_key(ob, name, gd)
            garment_keys.setdefault(ob.name, {})[name] = {"vertices_moved": moved,
                                                          "max_delta_mm": round(float(np.linalg.norm(gd, axis=1).max() * scale_mm), 3)}
    report["garments"] = garment_keys

    # ---- the driver: one expression, the blend tree the bridge builds ------
    thresholds = {}
    for side in SIDES:
        rows = [(P["zero_pose"], report["sides"][side]["zero_pose"]["proximity"], None)]
        for pose_name in poses:
            rec = report["sides"][side]["poses"][pose_name]
            rows.append((pose_name, rec["proximity"], rec["key"]))
        rows.sort(key=lambda r: r[1])
        thresholds[side] = [{"pose": r[0], "threshold": r[1], "key": r[2]} for r in rows]
    report["driver"] = {
        "parameter": {side: "LZ_ElbowFlex_%s" % side for side in SIDES},
        "proximity": "p = max(0, 1 - max(0, d - r_s) / R), d = |receiver - sender| (mm), R = %.1f, r_s = %.1f"
                     % (P["receiver_radius_mm"], P["sender_radius_mm"]),
        "blend_tree": "1D, thresholds ascending; clip weights piecewise-linear between neighbours, clamped at the ends "
                      "(Unity BlendTree, blendType Simple1D)",
        "thresholds": thresholds}

    def driver_expression(side, key):
        rows = thresholds[side]
        k = next(i for i, r in enumerate(rows) if r["key"] == key)
        R, rs = P["receiver_radius_mm"], P["sender_radius_mm"]
        p = "max(0, 1 - max(0, d * %.6f - %.6f) / %.6f)" % (scale_mm, rs, R)
        t_prev = rows[k - 1]["threshold"]
        t_k = rows[k]["threshold"]
        rise = "((%s) - %.6f) / %.6f" % (p, t_prev, max(t_k - t_prev, 1e-9))
        if k + 1 < len(rows):
            t_next = rows[k + 1]["threshold"]
            fall = "(%.6f - (%s)) / %.6f" % (t_next, p, max(t_next - t_k, 1e-9))
            return "max(0, min(%s, %s))" % (rise, fall)
        return "max(0, min(%s, 1))" % rise

    def add_driver(obj, key_name, side):
        kb = obj.data.shape_keys.key_blocks[key_name]
        fc = kb.driver_add("value")
        drv = fc.driver
        drv.type = "SCRIPTED"
        var = drv.variables.new()
        var.name = "d"
        var.type = "LOC_DIFF"
        var.targets[0].id = arm
        var.targets[0].bone_target = "%sElbowContactU" % side
        var.targets[0].transform_space = "WORLD_SPACE"
        var.targets[1].id = arm
        var.targets[1].bone_target = "%sElbowContactL" % side
        var.targets[1].transform_space = "WORLD_SPACE"
        drv.expression = driver_expression(side, key_name)
        drv.use_self = False
        return drv.expression

    report["driver"]["expressions"] = {}
    for side in SIDES:
        for pose_name in poses:
            key = report["sides"][side]["poses"][pose_name]["key"]
            expr = add_driver(body, key, side)
            for ob in garments:
                add_driver(ob, key, side)
            report["driver"]["expressions"][key] = expr
    bpy.context.view_layer.update()

    # ---- prove: the Basis is the approved Basis, every other key untouched, the driven frame is the solved one
    basis1 = np.empty(n * 3)
    mesh.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis1)
    unchanged = {"basis_identical": bool(np.array_equal(basis1.reshape(-1, 3), basis0)),
                 "existing_keys_present": all(k in mesh.shape_keys.key_blocks for k in existing_keys),
                 "keys_added": list(key_deltas), "meshes": {}, "bones_changed": [], "bones_added": [],
                 "weight_rows_changed": 0, "driven_frames": {}}
    if not unchanged["basis_identical"]:
        report["refusals"].append("the Basis changed")
    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(), "bones": joint.bone_snapshot(arm),
             "rows": joint.weight_rows(body)}
    for name, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(name, {}).get(k) != val]
        # shape keys are expected to differ (new keys); coordinates, topology, uv, materials must not
        diff = [k for k in diff if "shape" not in k and "key" not in k]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            report["refusals"].append("mesh %s changed in %s" % (name, diff))
    for name in after["bones"]:
        if name not in before["bones"]:
            unchanged["bones_added"].append(name)
    for name, dgs in before["bones"].items():
        if float(np.abs(after["bones"][name]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
    if unchanged["bones_changed"]:
        report["refusals"].append("bones changed: %s" % unchanged["bones_changed"])
    for i, r in before["rows"].items():
        if after["rows"][i] != r:
            unchanged["weight_rows_changed"] += 1
    if unchanged["weight_rows_changed"]:
        report["refusals"].append("%d weight rows changed" % unchanged["weight_rows_changed"])
    if before["materials"] != after["materials"]:
        report["refusals"].append("materials changed")
    # the driven frame: pose, let the driver run, compare with the solved X (through the key at its driven value)
    for side in SIDES:
        for pose_name in poses:
            rec = report["sides"][side]["poses"][pose_name]
            rig.apply(pose_name, side)
            values = {k_: round(v_, 5) for k_, v_ in rig.key_values().items()}
            Pd = rig.evaluated()
            # expected: skin(rest + sum(value_k * delta_k))
            M = rig.skin_matrices(body)
            total = np.zeros_like(rest_world)
            for k_, dlt in key_deltas.items():
                total += values.get(k_, 0.0) * dlt
            expect = np.einsum("nij,nj->ni", M[:, :3, :3], rest_world + total) + M[:, :3, 3]
            err = float(np.abs(Pd - expect).max() * scale_mm)
            hard_d, pct_d, _ = None, None, None
            unchanged["driven_frames"]["%s/%s" % (side, pose_name)] = {
                "key_values": values, "driver_vs_expected_mm": round(err, 5),
                "own_key_value": values.get(rec["key"])}
            if abs(values.get(rec["key"], 0.0) - 1.0) > 1e-3:
                report["refusals"].append("%s %s: the driver reads %.4f for its own key at its own pose, not 1.0"
                                         % (side, pose_name, values.get(rec["key"], 0.0)))
            if err > P["verify_mm"]:
                report["refusals"].append("%s %s: the driven surface differs from the solved one by %.4f mm"
                                         % (side, pose_name, err))
    rig.clear()
    neutral_values = rig.key_values()
    unchanged["keys_at_neutral"] = {k: round(v, 6) for k, v in neutral_values.items()}
    if any(abs(v) > 1e-6 for v in neutral_values.values()):
        report["refusals"].append("a corrective is not zero at neutral: %s" % neutral_values)
    report["unchanged"] = unchanged
    # the joints are not touched here; their provenance is carried, not re-stated
    provenance, unmeasured = shoulder.parent_provenance(subject)
    for side in SIDES:
        provenance.setdefault(rig.names[side]["hand"], "approved_protected")
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    citation = shoulder.parent_citation(subject)
    if citation:
        report["joint_provenance_citation"] = citation

    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "arm_correctives.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(report["refusals"]))
    # the Unity probe's expectations: per side/pose, the LowerArm's world rotation and the region's corrected points
    expect_doc = {"schema": "af-arm-corrective-expectations/1", "units": "mm", "frame": "blender world (Z up, -Y forward)",
                  "sides": {}}
    for side in SIDES:
        expect_doc["sides"][side] = {}
        for pose_name in poses:
            rig.apply(pose_name, side)
            rec = report["sides"][side]["poses"][pose_name]
            lo = rig.names[side]["lower"]
            pb = arm.pose.bones[lo]
            rest_m = np.array(arm.data.bones[lo].matrix_local)
            posed_m = np.array(pb.matrix)
            rot = Matrix(posed_m[:3, :3].tolist()) @ Matrix(rest_m[:3, :3].tolist()).inverted()
            q = rot.to_quaternion()
            Pd = rig.evaluated()
            idx = np.where(np.linalg.norm(key_deltas[rec["key"]], axis=1) > 1e-9)[0]
            expect_doc["sides"][side][pose_name] = {
                "key": rec["key"], "lower_arm_world_rotation_quaternion_wxyz": [round(float(x), 8) for x in q],
                "lower_arm_rotation_axis_angle": {"axis": [round(float(x), 8) for x in q.axis], "angle_deg": round(math.degrees(q.angle), 6)},
                "contact_distance_mm": rec["contact_distance_mm"], "proximity": rec["proximity"],
                "expected_key_values": unchanged["driven_frames"]["%s/%s" % (side, pose_name)]["key_values"],
                "region_vertices": [int(i) for i in idx],
                "rest_mm": [[round(float(x) * scale_mm, 3) for x in rest_world[i]] for i in idx],
                "posed_corrected_mm": [[round(float(x) * scale_mm, 3) for x in Pd[i]] for i in idx]}
    rig.clear()
    (out_dir / "corrective-expectations.json").write_text(json.dumps(expect_doc, separators=(",", ":")) + NEWLINE,
                                                          encoding="utf-8", newline=NEWLINE)
    # THE DRIVER DOCUMENT, in the shape Unity's JsonUtility can read (arrays,
    # no dictionaries): what the bridge builds is exactly this, per side.
    support_influence = None
    for side in SIDES:
        pb_sup = arm.pose.bones.get("%sElbowSupport" % side)
        if pb_sup is not None and pb_sup.constraints:
            support_influence = float(pb_sup.constraints[0].influence)
    driver_doc = {
        "schema": "af-arm-corrective-driver/2",
        "proximity": {"receiver_radius_mm": P["receiver_radius_mm"], "sender_radius_mm": P["sender_radius_mm"],
                      "formula": "p = max(0, 1 - max(0, d_mm - sender_radius_mm) / receiver_radius_mm)"},
        "sides": [{"side": side, "parameter": report["driver"]["parameter"][side],
                   "receiver_bone": report["contacts"][side]["receiver_bone"],
                   "sender_bone": report["contacts"][side]["sender_bone"],
                   "tag": "LZ_Elbow_%s" % side,
                   "thresholds": [{"pose": r["pose"], "threshold": r["threshold"], "key": r["key"] or ""}
                                  for r in thresholds[side]]} for side in SIDES],
        "keys": report["keys"],
        "renderers": [body.name] + sorted(garment_keys),
        "poses": [{"pose": pn, "flexion_deg": pose_angle_deg(pn)} for pn in poses],
        "support_influence": support_influence if support_influence is not None else 0.0,
        "blender": {"contacts": report["contacts"], "driver": report["driver"]},
    }
    (out_dir / "corrective-driver.json").write_text(
        json.dumps(driver_doc, indent=2, sort_keys=True) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "sides": {s: {k: v for k, v in r.items() if k != "poses"} for s, r in report["sides"].items()},
               "unchanged": unchanged, "parameters": P, "keys": report["keys"],
               "joint_provenance": provenance}))
    (out_dir / "arm_correctives.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    summary = {s: {p: {k: v for k, v in rec.items() if k in ("converged", "iterations", "after", "before",
                                                           "max_rest_delta_mm", "vertices_moved", "proximity")}
                   for p, rec in r["poses"].items()} for s, r in report["sides"].items()}
    print(json.dumps(summary, indent=1, sort_keys=True, default=float))
    print("<<<ARM_CORRECTIVES_OK>>>")


if __name__ == "__main__":
    main()
