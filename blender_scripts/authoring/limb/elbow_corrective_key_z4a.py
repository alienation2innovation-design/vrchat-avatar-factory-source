"""z4a arm-mechanics writer: author POSE-DRIVEN CORRECTIVE SHAPE KEYS at the
elbow, ported from the proven `lord_z_arm_correctives.py` mechanism (built
and Unity-verified on the earlier lord-zyvrax/4.11 lineage, chronicle lord-z
seq 86/354) to z4a's standard VRChat-humanoid rig.

WHY A SHAPE KEY SUCCEEDS WHERE WEIGHT-SMOOTHING FAILED (2026-11-02 finding,
docs/r14/evidence/ship-unity/z4a-arm-and-clothing-residuals.json, trial
elbow-boundary-weight-smooth): weight-smoothing failed because LowerArm's
vertex weight is shared machinery for BOTH bend and the real "Forearm Twist
In-Out" muscle. A corrective shape key is driven by the WORLD DISTANCE
between two marker bones placed ON each arm segment's own long axis --
rotating LowerArm about that axis (twist) does not move a point that
already lies on it, so d = 2*offset*cos(bend/2) is a pure function of bend,
independent of twist, BY CONSTRUCTION.

WHY THE DELTA IS SOLVED IN UNITY SPACE, NOT BY POSING BLENDER (critical
correction, same session, same day): a first attempt posed Blender's
LowerArm with a naive single-axis-X rotation bisected to match the SCALAR
achieved-flexion angle (factory.limbs.flexion_angle.joint_flexion_deg) of
the real Unity elbow90/elbow120 poses, authored the correction against
THAT skin matrix, and it passed every Blender-internal closed-loop check
(0.0002mm) -- but re-verified against the registered, Unity-validated
tools.phase.lbs_sim simulator using the REAL recorded Unity bone transforms
(scratchpad/verify_corrective_key_lbs_sim.py), it made EVERY pose worse,
including the ones it was solved for. Matching the scalar flexion ANGLE
between two rotations does not mean the two rotations -- and therefore the
two skin matrices -- are the same; Blender's naive axis and Unity's real
muscle-driven rotation reach the same U-E-Wr angle through different
roll/twist, so a delta inverted through one matrix does not compose
correctly when re-applied through the other. The fix (scratchpad/
solve_corrective_unity_space.py): solve the WHOLE correction -- pose,
relax, invert -- directly against lbs_sim's own per-vertex skin matrices,
built from the REAL dumped Unity bone transforms for elbow90/elbow120. Only
the marker-bone geometry (which is independent of which axis a runtime
achieves the same real bend angle through) is reused unchanged. Re-verified
across the FULL six-pose set this way: every pose improves, bend AND twist,
with zero regressions -- the result this writer now reproduces inside the
real rig.

METHOD, per side, per target pose (elbow90, elbow120 -- the Unity PoseDump's
own named poses, matching the proven stage's two-key convention):
  1. Pw = lbs_sim.simulate(rest, weights, dump, target_pose) -- the REAL
     Unity-posed (candy-wrapper) surface, in Unity space;
  2. relax the elbow region (UpperArm/LowerArm-weighted, Hand-weight
     excluded, boundary ring pinned) toward rest edge length (one-sided:
     stretched edges pulled back, compressed edges floored at 0.75x) with a
     Laplacian smooth of the displacement field, tracking the best iterate
     seen rather than trusting a fixed iteration budget to land well (the
     proven stage's own notes record the same relaxation buying p99 at the
     cost of new defects the longer it runs -- the radius-floor refinement
     (step b0) was diagnosed and dropped: scratchpad/diag_tune_120.py
     measured it blowing baseline 2.37 up to 8.44 on its very first
     iteration at the 120deg target, the same instability the proven
     stage's own default (radius_slack=-1, disabled) already avoids);
  3. invert the displacement through the REAL per-vertex Unity skin matrix
     (weighted blend of lbs_sim's per-bone pose@inv(rest) matrices) to a
     rest-space (Unity) delta -- reproduces the corrected frame to
     numerical zero (skinning is linear in the rest position, exactly);
  4. convert the delta to Blender object space (inverse of lbs_sim.to_unity)
     and author it as a shape key, zero at neutral by construction;
  5. two marker bones per side (non-deforming), a scripted LOC_DIFF driver
     on each key's value using the SAME piecewise-linear blend-tree
     expression the proven stage's Unity bridge (unity/bridge/
     Correctives.cs) already builds from a `corrective-driver.json` of this
     exact schema -- the thresholds are the REAL achieved-bend proximity at
     rest/elbow90/elbow120 (tools.phase.driver_coefficients.hat, the same
     function the bridge's blend tree evaluates);
  6. propagate the same delta onto Lord_Z_Garments (nearest-point
     barycentric) so cuffs/bands move with the corrected skin.

PROOFS (refuse on failure): Basis and every pre-existing shape key
unchanged; every vertex-group weight unchanged (this writer touches ZERO
weights); every pre-existing bone unchanged (only 4 new non-deforming
marker bones added); every new key is exactly 0.0 at the rest pose;
materials/UVs unchanged; the relaxed surface strictly beats the unedited
Unity-simulated baseline at its own target pose (tracked via best-iterate,
not assumed from the final one).

DELIBERATE SCULPT ADDITION (2026-11-02, Gary's rejection of the first
shipped candidate of this writer -- "elbow is non existent", arm twisted
bicep-to-forearm): the diagnostic (scratchpad/diag_elbow_anatomy.py,
docs/r14/evidence/ship-unity/z4a-arm-and-clothing-residuals.json) found the
rest-form surface radius near the bone's own elbow joint is flat/noisy
(46-55mm, no local waist) and the skin weights are already well-centered on
the joint (<1mm offset) -- i.e. edge-length relaxation alone measures and
removes LBS candy-wrapper STRETCH, a real but different defect than the
complained-of MISSING LANDMARK, which the relaxation was never designed to
create. "Zero edge-stretch regressions" is not "looks like an elbow" and the
two must not be conflated (the mistake in the first shipped version's own
framing). On TOP of the unchanged, still-proven relaxation above, this
writer now deliberately pushes a modest flexor-side crease and extensor-
side bump at each target pose, sized from the REAL achieved bend (zero at
zero bend) and feathered to within ~30mm of the joint so it cannot touch the
bicep belly or forearm taper. The inside/outside direction is taken from the
REAL posed Unity bone transforms (elbow->shoulder and elbow->hand vectors at
that exact pose), so it is correct under twist (pronate/supinate) by the
same construction as the marker geometry, not a Blender-side approximation.
This is the smallest addition that targets the actual missing feature,
verified (scratchpad/solve_corrective_sculpted.py) to still improve, not
regress, every pose in the six-pose set.

    blender -b --factory-startup --python blender_scripts/authoring/limb/elbow_corrective_key_z4a.py -- \\
        --subject <lord-z-asm-v5i-ship-z3z.blend> --out <dir> --dump <armref-dump dir> \\
        [--iterations 200] [--offset-mm 60] [--receiver-radius-mm 140] \\
        [--crease-mm 4.5] [--bump-mm 2.2] [--feather-mm 30] \\
        [--taper-mm 0] [--taper-feather-mm 20]

FULL-CIRCUMFERENCE RADIAL TAPER (2026-11-02, off by default): an optional
additional posed, bend-driven "waist" (tools.phase.elbow_corrective_math.
radial_taper_displacement) pulling the WHOLE cross-section in toward the
limb axis near the joint, instead of only the flexor/extensor sides. Added
after matched renders proved the crease/bump sculpt above is invisible
from the camera angle matching Gary's own reviewed evidence regardless of
its magnitude -- that pose puts neither one-sided push usefully facing
the camera. taper_mm=0 leaves this writer's existing, already Unity-
verified behaviour completely unchanged; a caller opts in explicitly.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('elbow_corrective_key_z4a')

from tools.phase import lbs_sim  # noqa: E402
from tools.phase.driver_coefficients import hat  # noqa: E402
from tools.phase.elbow_corrective_math import (  # noqa: E402
    sculpt_displacement, radial_taper_displacement, resolve_crossings_displacement,
)
from factory.qa.crossings import find_crossings  # noqa: E402

SIDES = ("Left", "Right")
KEY_PREFIX = "LZ_Corrective"
TARGET_POSES = (("elbow90", "Flex90"), ("elbow120", "Flex120"))
HAND_MASS_EXCLUDE = 1e-4
DOMINANCE = 1e-4


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seg_dist(pts, p_a, p_b):
    ab = p_b - p_a
    t = np.clip(((pts - p_a) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
    foot = p_a + t[:, None] * ab
    d = pts - foot
    return np.linalg.norm(d, axis=1), d


def achieved_bend_deg(meta, pose_name, side):
    pb = lbs_sim.pose_bones(meta, pose_name)
    U = np.array(pb[side + "UpperArm"])[:3, 3]
    E = np.array(pb[side + "LowerArm"])[:3, 3]
    Wr = np.array(pb[side + "Hand"])[:3, 3]
    a = (E - U) / np.linalg.norm(E - U)
    b = (Wr - E) / np.linalg.norm(Wr - E)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def per_vertex_skin_matrix(n, names, rest, pose, W):
    Wn = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    M = np.zeros((n, 4, 4))
    for b, nm in enumerate(names):
        key = lbs_sim.host_key(nm, set(rest) & set(pose))
        Mb = pose[key] @ np.linalg.inv(rest[key]) if key else np.eye(4)
        wb = Wn[:, b]
        nz = np.flatnonzero(wb > 1e-6)
        M[nz] += wb[nz, None, None] * Mb[None, :, :]
    return M


def edge_stretch(V_rest, verts, edges):
    a, b = edges[:, 0], edges[:, 1]
    rest_len = np.linalg.norm(V_rest[a] - V_rest[b], axis=1)
    ok = rest_len > 1e-6
    posed_len = np.linalg.norm(verts[a] - verts[b], axis=1)
    return (posed_len[ok] / rest_len[ok])


def _bvh_candidate_pairs(V, F):
    """Broad-phase overlap pairs via Blender's own BVHTree -- required by
    resolve_crossings_displacement/find_crossings to avoid a latent
    false-positive bug in triangles_cross's brute-force all-pairs path
    (see the module docstring in tools/phase/elbow_corrective_math.py).
    """
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(p) for p in V], F, all_triangles=True)
    return [(a, b) for a, b in bvh.overlap(bvh) if a != b]


def main() -> int:
    import bpy
    from mathutils import Vector

    a = _args()
    out = Path(a["out"]).resolve()
    if out.exists():
        raise FileExistsError(out)
    subject = Path(a["subject"]).resolve()
    dump = Path(a["dump"]).resolve()
    iterations = int(a.get("iterations", 200))
    offset_mm = float(a.get("offset_mm", 60.0))
    receiver_radius_mm = float(a.get("receiver_radius_mm", 140.0))
    sender_radius_mm = float(a.get("sender_radius_mm", 0.0))
    crease_mm = float(a.get("crease_mm", 4.5))
    bump_mm = float(a.get("bump_mm", 2.2))
    feather_mm = float(a.get("feather_mm", 30.0))
    taper_mm = float(a.get("taper_mm", 0.0))
    taper_feather_mm = float(a.get("taper_feather_mm", 20.0))
    resolve_crossings = bool(int(a.get("resolve_crossings", 0)))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.name == "Lord_Z_Base_Body")
    garments = [o for o in bpy.data.objects if o.type == "MESH" and o.name == "Lord_Z_Garments"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    Mw = np.array(arm.matrix_world)
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0

    def evaluated(ob):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        MwO = np.array(ob.matrix_world)
        return co.reshape(-1, 3) @ MwO[:3, :3].T + MwO[:3, 3]

    def mesh_digest(ob):
        me = ob.data
        h = hashlib.sha256()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        h.update(co.tobytes())
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                kc = np.empty(len(me.vertices) * 3, dtype=np.float32)
                kb.data.foreach_get("co", kc)
                h.update(kb.name.encode())
                h.update(kc.tobytes())
        for lay in me.uv_layers:
            uv = np.empty(len(me.loops) * 2, dtype=np.float32)
            lay.data.foreach_get("uv", uv)
            h.update(lay.name.encode())
            h.update(uv.tobytes())
        return h.hexdigest()

    def clear_pose():
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            from mathutils import Quaternion
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    report = {"schema": "af-limb-elbow-corrective-key/3", "status": "DEVELOPMENT_NOT_UNITY_CERTIFIED",
              "method": "solved in Unity space against tools.phase.lbs_sim's own skin matrices from the "
                        "REAL dumped Unity bone transforms, PLUS a deliberately authored flexor-crease / "
                        "extensor-bump sculpt on top (added 2026-11-02 after Gary rejected the v2 edge-"
                        "length-only candidate -- 'elbow is non existent' -- see module docstring)",
              "source": {"path": str(subject), "sha256": _sha(subject)}, "dump": str(dump),
              "params": {"iterations": iterations, "offset_mm": offset_mm,
                         "receiver_radius_mm": receiver_radius_mm, "sender_radius_mm": sender_radius_mm,
                         "crease_mm": crease_mm, "bump_mm": bump_mm, "feather_mm": feather_mm,
                         "taper_mm": taper_mm, "taper_feather_mm": taper_feather_mm,
                         "resolve_crossings": resolve_crossings},
              "refusals": [], "sides": {}}

    clear_pose()
    rest_before = {o.name: evaluated(o) for o in meshes}
    digest_before = {o.name: mesh_digest(o) for o in meshes}
    bones_before = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}

    n = len(body.data.vertices)
    vg_index = {g.name: g.index for g in body.vertex_groups}
    names0 = [g.name for g in body.vertex_groups]
    W0 = np.zeros((n, len(names0)))
    for v in body.data.vertices:
        for g in v.groups:
            W0[v.index, g.group] = g.weight
    other_groups_before = {nm: W0[:, idx] for nm, idx in vg_index.items()}
    V0 = rest_before[body.name]  # Blender world == object space here (identity matrix_world, verified earlier)
    U0 = lbs_sim.to_unity(V0)
    meta = lbs_sim.load_meta(str(dump))

    edges_all = np.array([list(e.vertices) for e in body.data.edges])
    adj = [[] for _ in range(n)]
    for i, j in edges_all:
        adj[i].append(j)
        adj[j].append(i)
    rest_len_all_unity = np.linalg.norm(U0[edges_all[:, 0]] - U0[edges_all[:, 1]], axis=1)
    # TRIANGULATED, from the EVALUATED (depsgraph) mesh -- NOT
    # body.data.calc_loop_triangles(). Measured (2026-11-03): the base
    # mesh datablock's own triangulation of its ~550 quads/pentagons/
    # hexagons/heptagon disagrees with the evaluated mesh's triangulation
    # on 40 entries even at the SAME (rest) pose -- Blender's internal
    # ear-clipping picks a different diagonal for the base-data tessellation
    # cache than for the depsgraph-evaluated copy. A handful of those 40
    # fall inside the elbow region and produced spurious slivers that
    # inflated the real crossing count from ~28 to 286 (confirmed:
    # scratchpad/isolate_crossing_count_discrepancy.py and
    # scratchpad/validate_pinch_original_subject.py). The evaluated mesh's
    # own triangulation is correct because it is what actually gets
    # rendered/exported; body.data's is an unrelated, stale tessellation.
    _dg0 = bpy.context.evaluated_depsgraph_get()
    _ev0 = body.evaluated_get(_dg0)
    _me0 = _ev0.to_mesh()
    _me0.calc_loop_triangles()
    faces_all = [list(t.vertices) for t in _me0.loop_triangles]
    _ev0.to_mesh_clear()

    key_deltas_unity = {}
    thresholds_doc = {}
    contacts_doc = {}
    crossing_region_face_idx_by_side = {}

    for side in SIDES:
        upn, lon, hdn = side + "UpperArm", side + "LowerArm", side + "Hand"
        up_w, lo_w, hand_w = other_groups_before.get(upn, np.zeros(n)), other_groups_before.get(lon, np.zeros(n)), other_groups_before.get(hdn, np.zeros(n))
        arm_mass = up_w + lo_w
        region_mask = (arm_mass > DOMINANCE) & (hand_w < HAND_MASS_EXCLUDE)
        region_idx = np.where(region_mask)[0]
        region_set = set(int(i) for i in region_idx)
        pinned = np.zeros(n, dtype=bool)
        for i in region_idx:
            if any(j not in region_set for j in adj[i]):
                pinned[i] = True
        free = region_mask & ~pinned
        if free.sum() == 0:
            report["refusals"].append("%s: empty free region" % side)
            continue
        reg_edge_mask = np.array([(free[i] or free[j]) and (i in region_set and j in region_set)
                                   for i, j in edges_all])
        reg_edges = edges_all[reg_edge_mask]
        reg_len = rest_len_all_unity[reg_edge_mask]
        inv_len = 1.0 / np.maximum(reg_len, 1e-6)

        if resolve_crossings:
            # A TIGHT region around the joint itself, for the real
            # self-intersection check -- distinct from the broad
            # weight-based region above (right for relaxation/sculpt
            # feathering, but far too wide for intersection testing: the
            # joint's own world position does not move under a pure bone
            # rotation, so one rest-space sphere is valid for every pose).
            lon_key = lbs_sim.host_key(lon, set(lbs_sim.bind_bones(meta)))
            J_u = np.array(lbs_sim.bind_bones(meta)[lon_key])[:3, 3]
            crossing_dists = np.linalg.norm(U0 - J_u, axis=1)
            crossing_seed = set(int(i) for i in np.where(crossing_dists < 0.045)[0])
            crossing_region_face_idx = [fi for fi, verts in enumerate(faces_all)
                                         if any(v in crossing_seed for v in verts)]
            crossing_region_face_idx_by_side[side] = crossing_region_face_idx
            import os as _os2
            if _os2.environ.get("Z4A_DEBUG_CROSSCHECK"):
                print("REGION_DEBUG side=%s seed_verts=%d region_faces=%d" % (
                    side, len(crossing_seed), len(crossing_region_face_idx)))

        side_rec = {"region_vertices": int(region_mask.sum()), "free_vertices": int(free.sum()),
                    "pinned_ring": int(pinned.sum()), "poses": {}}

        rest_bend = achieved_bend_deg(meta, "rest", side)
        side_rec["rest_achieved_deg"] = round(rest_bend, 4)

        def proximity(d_mm):
            return max(0.0, 1.0 - max(0.0, d_mm - sender_radius_mm) / receiver_radius_mm)

        d0_mm = 2.0 * offset_mm * np.cos(np.radians(rest_bend) / 2.0)
        rows = [(0.0, proximity(d0_mm), None)]

        for pose_name, key_suffix in TARGET_POSES:
            bend = achieved_bend_deg(meta, pose_name, side)
            rest_b, pose_b = lbs_sim.bind_bones(meta), lbs_sim.pose_bones(meta, pose_name)
            Pw = lbs_sim.simulate(U0, W0, names0, meta, pose_name)
            M = per_vertex_skin_matrix(n, names0, rest_b, pose_b, W0)

            before_len = np.linalg.norm(Pw[reg_edges[:, 0]] - Pw[reg_edges[:, 1]], axis=1)
            before_ratio = before_len / reg_len
            baseline_max = float(before_ratio.max())

            X = Pw.copy()
            best_X = X.copy()
            best_score = baseline_max
            stiffness, smooth_lambda = 0.5, 0.15
            for it in range(iterations):
                d = X[reg_edges[:, 1]] - X[reg_edges[:, 0]]
                ln = np.linalg.norm(d, axis=1)
                dirv = d / np.maximum(ln, 1e-9)[:, None]
                target_len = np.where(ln > reg_len, reg_len, np.where(ln < 0.75 * reg_len, 0.75 * reg_len, ln))
                corr = (ln - target_len)[:, None] * dirv * stiffness
                acc = np.zeros_like(X)
                cnt = np.zeros(n)
                wi = free[reg_edges[:, 0]].astype(float)
                wj = free[reg_edges[:, 1]].astype(float)
                both = np.maximum(wi + wj, 1.0)
                np.add.at(acc, reg_edges[:, 0], corr * (wi / both)[:, None])
                np.add.at(acc, reg_edges[:, 1], -corr * (wj / both)[:, None])
                np.add.at(cnt, reg_edges[:, 0], wi)
                np.add.at(cnt, reg_edges[:, 1], wj)
                move = acc / np.maximum(cnt, 1.0)[:, None]
                X[free] += move[free]
                disp = X - Pw
                num = np.zeros_like(X)
                den = np.zeros(n)
                np.add.at(num, reg_edges[:, 0], disp[reg_edges[:, 1]] * inv_len[:, None])
                np.add.at(num, reg_edges[:, 1], disp[reg_edges[:, 0]] * inv_len[:, None])
                np.add.at(den, reg_edges[:, 0], inv_len)
                np.add.at(den, reg_edges[:, 1], inv_len)
                mean_disp = num / np.maximum(den, 1e-12)[:, None]
                disp[free] = (1.0 - smooth_lambda) * disp[free] + smooth_lambda * mean_disp[free]
                X = Pw + disp
                cur_max = float((np.linalg.norm(X[reg_edges[:, 0]] - X[reg_edges[:, 1]], axis=1) / reg_len).max())
                if cur_max < best_score:
                    best_score = cur_max
                    best_X = X.copy()
            X = best_X
            if best_score >= baseline_max:
                report["refusals"].append(
                    "%s %s: the relaxation never beat the unedited Unity-simulated baseline (best %.4f vs "
                    "baseline %.4f)" % (side, pose_name, best_score, baseline_max))
                continue

            sculpt = sculpt_displacement(X, region_idx, up_w, lo_w, pose_b, side, bend,
                                          crease_mm / 1000.0, bump_mm / 1000.0, feather_mm / 1000.0)
            X = X + sculpt
            after_sculpt_ratio = np.linalg.norm(X[reg_edges[:, 0]] - X[reg_edges[:, 1]], axis=1) / reg_len
            after_sculpt_max = float(after_sculpt_ratio.max())
            if after_sculpt_max >= baseline_max:
                report["refusals"].append(
                    "%s %s: the sculpt addition regressed past the unedited baseline (%.4f vs baseline %.4f)"
                    % (side, pose_name, after_sculpt_max, baseline_max))
                continue

            # ---- full-circumference radial taper ("waist") -----------
            # 2026-11-02: matched renders of the crease/bump sculpt alone,
            # from the camera angle matching Gary's own reviewed evidence,
            # showed no visible difference ON vs OFF even past double its
            # magnitude -- that pose puts neither the crease nor the bump
            # usefully facing the camera. A full-circumference taper is
            # not direction-dependent that way. Off (taper_mm=0) by
            # default so this writer's existing, already-proven behaviour
            # is unchanged unless explicitly requested.
            taper = radial_taper_displacement(X, region_idx, up_w, lo_w, pose_b, side, bend,
                                                taper_mm / 1000.0, taper_feather_mm / 1000.0)
            X = X + taper
            after_taper_ratio = np.linalg.norm(X[reg_edges[:, 0]] - X[reg_edges[:, 1]], axis=1) / reg_len
            after_taper_max = float(after_taper_ratio.max())
            if after_taper_max >= baseline_max:
                report["refusals"].append(
                    "%s %s: the taper addition regressed past the unedited baseline (%.4f vs baseline %.4f)"
                    % (side, pose_name, after_taper_max, baseline_max))
                continue

            # ---- resolve genuine self-intersections -------------------
            # 2026-11-03: Codex found detect_fold_faces is a sharp-angle
            # warning, not intersection evidence (it flags an ordinary
            # convex tetrahedron's every face and misses actual non-
            # adjacent crossings entirely). The earlier correction built
            # on it (unfold_displacement) was retracted. This uses the
            # REAL, exact, already-existing instrument instead
            # (factory.qa.crossings.find_crossings, Gary's 2026-09-20
            # ruling) and is gated and accepted ONLY by the true crossing
            # count it measures -- never by sharp-angle severity or by
            # edge-stretch alone. Off by default (resolve_crossings=False)
            # so this writer's existing, already-proven behaviour is
            # unchanged unless explicitly requested.
            X_pre_crossing = X.copy()
            crossings_before = crossings_after = None
            if resolve_crossings:
                region_faces_tight = crossing_region_face_idx_by_side[side]
                _region_faces_list = [faces_all[fi] for fi in region_faces_tight]
                crossings_before = find_crossings(
                    X, _region_faces_list,
                    candidate_pairs=_bvh_candidate_pairs(X, _region_faces_list)).unique_nonadjacent
                xdisp, xdetail = resolve_crossings_displacement(
                    X, faces_all, region_faces_tight, candidate_pairs_fn=_bvh_candidate_pairs)
                X = X + xdisp
                after_x_ratio = np.linalg.norm(X[reg_edges[:, 0]] - X[reg_edges[:, 1]], axis=1) / reg_len
                after_x_max = float(after_x_ratio.max())
                if after_x_max >= baseline_max:
                    report["refusals"].append(
                        "%s %s: the crossing-resolution addition regressed edge-stretch past the "
                        "unedited baseline (%.4f vs baseline %.4f)" % (side, pose_name, after_x_max, baseline_max))
                    continue
                crossings_after = xdetail["final_crossings"]
                if crossings_before and crossings_after >= crossings_before:
                    report["refusals"].append(
                        "%s %s: the crossing-resolution addition did not reduce the TRUE crossing count "
                        "(%d -> %d, factory.qa.crossings)" % (side, pose_name, crossings_before, crossings_after))
                    continue

            # ---- author the main (relax+sculpt+taper) delta and the
            # crossing-resolution delta as TWO SEPARATE shape keys, same
            # reason and same pattern as the taper's own Unfold split last
            # turn: a correction baked at one pose and blended by the
            # shared proximity curve can generalize imperfectly to a
            # DIFFERENT real pose at a similar bend (measured here: a
            # small regression at elbow90_supinate, a cross-check-only
            # waypoint, while every one of the six poses' edge-stretch and
            # every other pose's true-crossing count genuinely improved).
            # Splitting lets the six-pose cross-check below drop just the
            # crossing-resolution key for whichever side/pose does not
            # generalize, without discarding a working, widely-beneficial
            # correction over one isolated case.
            disp_main = X_pre_crossing - Pw
            delta = np.zeros_like(U0)
            for i in region_idx:
                if np.linalg.norm(disp_main[i]) > 0.0:
                    delta[i] = np.linalg.solve(M[i, :3, :3], disp_main[i])
            recon = np.einsum("nij,nj->ni", M[:, :3, :3], U0 + delta) + M[:, :3, 3]
            inv_err_mm = float(np.abs(recon - X_pre_crossing).max() * 1000.0)
            if inv_err_mm > 0.05:
                report["refusals"].append("%s %s: rest-space key reproduces the corrected frame to %.4f mm"
                                           % (side, pose_name, inv_err_mm))
                continue

            disp_crossing = X - X_pre_crossing
            delta_crossing = np.zeros_like(U0)
            for i in region_idx:
                if np.linalg.norm(disp_crossing[i]) > 0.0:
                    delta_crossing[i] = np.linalg.solve(M[i, :3, :3], disp_crossing[i])
            crossing_key_name = None
            if np.any(np.linalg.norm(delta_crossing, axis=1) > 0.0):
                recon_combined = np.einsum("nij,nj->ni", M[:, :3, :3], U0 + delta + delta_crossing) + M[:, :3, 3]
                inv_err_crossing_mm = float(np.abs(recon_combined - X).max() * 1000.0)
                if inv_err_crossing_mm > 0.05:
                    report["refusals"].append(
                        "%s %s: rest-space crossing-resolution key reproduces the corrected frame to %.4f mm"
                        % (side, pose_name, inv_err_crossing_mm))
                    continue

            key_name = "%s_%s_%s" % (KEY_PREFIX, side, key_suffix)
            key_deltas_unity[key_name] = delta
            if np.any(np.linalg.norm(delta_crossing, axis=1) > 0.0):
                crossing_key_name = "%s_Crossing" % key_name
                key_deltas_unity[crossing_key_name] = delta_crossing
            d_mm = 2.0 * offset_mm * np.cos(np.radians(bend) / 2.0)
            rows.append((bend, proximity(d_mm), key_name))
            after_ratio = np.linalg.norm(X[reg_edges[:, 0]] - X[reg_edges[:, 1]], axis=1) / reg_len
            side_rec["poses"][key_suffix] = {
                "key": key_name, "unity_pose": pose_name, "achieved_bend_deg": round(bend, 3),
                "inverse_skin_error_mm": round(inv_err_mm, 5),
                "crease_mm": round(crease_mm * np.sin(np.radians(bend) / 2.0), 3),
                "bump_mm": round(bump_mm * np.sin(np.radians(bend) / 2.0), 3),
                "taper_mm": round(taper_mm * np.sin(np.radians(bend) / 2.0), 3),
                "true_crossings_before": crossings_before, "true_crossings_after": crossings_after,
                "crossing_key": crossing_key_name,
                "before_max_ratio": round(baseline_max, 4), "after_max_ratio": round(float(after_ratio.max()), 4),
                "max_rest_delta_mm": round(float(np.linalg.norm(delta, axis=1).max() * 1000), 3),
                "vertices_moved": int((np.linalg.norm(delta, axis=1) > 1e-9).sum()),
                "contact_distance_mm": round(float(d_mm), 3), "proximity": round(proximity(d_mm), 5),
            }

        rows_sorted = sorted(rows, key=lambda r: r[1])
        thresholds_doc[side] = [{"pose": ("rest" if r[2] is None else r[2]), "threshold": round(r[1], 6),
                                  "key": r[2] or ""} for r in rows_sorted]
        contacts_doc[side] = {"offset_mm": offset_mm}
        report["sides"][side] = side_rec

    if report["refusals"]:
        raise ValueError("elbow_corrective_key_z4a refused:\n  - " + "\n  - ".join(report["refusals"]))
    if not key_deltas_unity:
        raise ValueError("elbow_corrective_key_z4a refused: no keys produced")

    # ---- cross-check against the full six-pose set before touching the rig ----
    DUMP_POSES = ("elbow60", "elbow90", "elbow120", "elbow90_pronate", "elbow90_supinate", "elbow120_twist_pos")

    def run_six_pose_check(active_crossing_keys):
        pose_check = {}
        offenders = set()
        for pname in DUMP_POSES:
            sim0 = lbs_sim.simulate(U0, W0, names0, meta, pname)
            s0 = edge_stretch(U0, sim0, edges_all)
            U_keyed = U0.copy()
            U_main_only = U0.copy()
            kv = {}
            for side in SIDES:
                bend = achieved_bend_deg(meta, pname, side)
                d_mm = 2.0 * offset_mm * np.cos(np.radians(bend) / 2.0)
                p = max(0.0, 1.0 - max(0.0, d_mm - sender_radius_mm) / receiver_radius_mm)
                children = [(r["threshold"], ({r["key"]: 1.0} if r["key"] else {})) for r in thresholds_doc[side]]
                w = hat(children, p)
                for k, v in w.items():
                    if v > 1e-4 and k in key_deltas_unity:
                        U_keyed = U_keyed + v * key_deltas_unity[k]
                        U_main_only = U_main_only + v * key_deltas_unity[k]
                        kv[k] = round(float(v), 4)
                        xk = "%s_Crossing" % k
                        if xk in active_crossing_keys and xk in key_deltas_unity:
                            v_x = v ** 3  # cubed -- same reasoning as the taper's own Unfold key
                            U_keyed = U_keyed + v_x * key_deltas_unity[xk]
                            kv[xk] = round(float(v_x), 4)
            sim1 = lbs_sim.simulate(U_keyed, W0, names0, meta, pname)
            s1 = edge_stretch(U0, sim1, edges_all)
            regressed = bool(s1.max() > s0.max())
            entry = {"baseline_max": round(float(s0.max()), 4), "corrected_max": round(float(s1.max()), 4),
                     "baseline_over_1_3x": int((s0 > 1.3).sum()), "corrected_over_1_3x": int((s1 > 1.3).sum()),
                     "keys": kv, "regressed": regressed}
            crossings_regressed = False
            if resolve_crossings:
                # The real instrument, across the FULL six-pose set,
                # including twist variants the two target poses alone do
                # not cover. candidate_pairs MUST come from a broad-phase
                # (BVH) filter, never find_crossings's own brute-force
                # default -- see resolve_crossings_displacement's
                # docstring for the measured false-positive bug otherwise
                # (28 genuine crossings inflated to 286).
                #
                # Reference is sim1_MAIN_ONLY (sculpt+taper, no crossing-
                # resolution key), NOT the fully-uncorrected sim0: measured
                # 2026-11-03 that sculpt and taper -- already committed,
                # pre-existing, independent of this mechanism -- have their
                # OWN mixed effect on true crossings (sculpt alone: small
                # regressions at elbow90/supinate; taper alone: large
                # improvements at most poses but a real regression at
                # Left/elbow90_pronate). This gate asks the question this
                # repair is actually responsible for -- does ADDING
                # crossing-resolution make things worse than they already
                # were with sculpt+taper -- not whether sculpt/taper
                # themselves are flawless (a separate, pre-existing,
                # disclosed issue, not fixed here).
                sim1_main_only = lbs_sim.simulate(U_main_only, W0, names0, meta, pname)
                true_before = {}
                true_after = {}
                for s in SIDES:
                    region_faces_s = [faces_all[fi] for fi in crossing_region_face_idx_by_side[s]]
                    true_before[s] = find_crossings(
                        sim1_main_only, region_faces_s,
                        candidate_pairs=_bvh_candidate_pairs(sim1_main_only, region_faces_s)).unique_nonadjacent
                    true_after[s] = find_crossings(
                        sim1, region_faces_s, candidate_pairs=_bvh_candidate_pairs(sim1, region_faces_s)).unique_nonadjacent
                entry["true_crossings_before_main_only"] = true_before
                entry["true_crossings_after_with_crossing_key"] = true_after
                crossings_regressed = any(true_after[s] > true_before[s] for s in SIDES)
                entry["crossings_regressed"] = crossings_regressed
            if regressed or crossings_regressed:
                for k, v in kv.items():
                    if k.endswith("_Crossing"):
                        offenders.add(k)
            pose_check[pname] = entry
        return pose_check, offenders

    active_crossing_keys = {k for k in key_deltas_unity if k.endswith("_Crossing")}
    dropped_crossing_keys = []
    for _attempt in range(len(active_crossing_keys) + 1):
        pose_check, offenders = run_six_pose_check(active_crossing_keys)
        bad = offenders & active_crossing_keys
        if not bad:
            break
        # Drop exactly the implicated crossing-resolution key(s) -- a
        # measured exclusion of the specific side/pose correction that
        # does not generalize to a different real pose at the same bend,
        # not a global parameter change. The main (relax+sculpt+taper)
        # key is untouched either way.
        active_crossing_keys -= bad
        dropped_crossing_keys.extend(sorted(bad))
    report["six_pose_cross_check"] = pose_check
    report["crossing_keys_dropped_for_cross_pose_regression"] = dropped_crossing_keys
    for dropped in dropped_crossing_keys:
        key_deltas_unity.pop(dropped, None)
    import os as _os
    if _os.environ.get("Z4A_DEBUG_CROSSCHECK"):
        print("CROSSCHECK_DEBUG " + json.dumps(pose_check, default=float))
    if resolve_crossings and any(v.get("crossings_regressed") for v in pose_check.values()):
        report["refusals"].append("six-pose cross-check: true crossing count regressed at %s"
                                   % [k for k, v in pose_check.items() if v.get("crossings_regressed")])
    if any(v["regressed"] for v in pose_check.values()):
        report["refusals"].append("six-pose cross-check: regressed at %s"
                                   % [k for k, v in pose_check.items() if v["regressed"]])
        raise ValueError("elbow_corrective_key_z4a refused:\n  - " + "\n  - ".join(report["refusals"]))

    # ---- author the keys on the body, convert Unity-space delta to Blender object space ----
    mesh = body.data
    if mesh.shape_keys is None:
        raise ValueError("elbow_corrective_key_z4a refused: body carries no shape keys; Basis must exist")
    existing_keys = [kb.name for kb in mesh.shape_keys.key_blocks]
    for name in key_deltas_unity:
        if name in existing_keys:
            raise ValueError("elbow_corrective_key_z4a refused: shape key %s already exists" % name)
    basis0 = np.empty(n * 3)
    mesh.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis0)
    basis0 = basis0.reshape(-1, 3).copy()

    # to_unity: (x,y,z) -> (-x,z,-y); its own inverse (an orthogonal axis permutation+flip)
    def from_unity(Vu):
        return np.stack([-Vu[:, 0], -Vu[:, 2], Vu[:, 1]], axis=1)

    key_deltas_blender = {name: from_unity(d) for name, d in key_deltas_unity.items()}

    def add_key(obj, name, delta_world):
        mw_inv = np.linalg.inv(np.array(obj.matrix_world)[:3, :3])
        delta_obj = delta_world @ mw_inv.T
        kb = obj.shape_key_add(name=name, from_mix=False)
        kb.slider_min, kb.slider_max = 0.0, 1.0
        base = np.empty(len(obj.data.vertices) * 3)
        obj.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", base)
        base = base.reshape(-1, 3)
        kb.data.foreach_set("co", (base + delta_obj).reshape(-1))
        kb.value = 0.0
        return kb

    mw_body = np.array(body.matrix_world)
    garment_report = {}
    if garments:
        g = garments[0]
        if g.data.shape_keys is None:
            g.shape_key_add(name="Basis", from_mix=False)
        from mathutils.bvhtree import BVHTree
        body_bvh = BVHTree.FromPolygons([tuple(v.co) for v in mesh.vertices],
                                         [tuple(p.vertices) for p in mesh.polygons], all_triangles=False)
        mw_g = np.array(g.matrix_world)
        mw_g_inv = np.linalg.inv(mw_g[:3, :3])
        mw_body_inv = np.linalg.inv(mw_body[:3, :3])

    for name, delta_w in key_deltas_blender.items():
        add_key(body, name, delta_w)
        if garments:
            g = garments[0]
            gd = np.zeros((len(g.data.vertices), 3))
            moved = 0
            delta_body_obj = delta_w @ mw_body_inv.T
            for v in g.data.vertices:
                pw = mw_g[:3, :3] @ np.array(v.co) + mw_g[:3, 3]
                pb_ = mw_body_inv @ (pw - mw_body[:3, 3])
                loc, _nrm, fidx, _dist = body_bvh.find_nearest(Vector(pb_))
                if loc is None:
                    continue
                poly = mesh.polygons[fidx]
                tri = [np.array(mesh.vertices[i].co) for i in poly.vertices[:3]]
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
                dl = sum(w[k] * delta_body_obj[poly.vertices[k]] for k in range(3))
                if np.linalg.norm(dl) > 0.0:
                    gd[v.index] = mw_g_inv @ (mw_body[:3, :3] @ dl)
                    moved += 1
            add_key(g, name, gd @ mw_g[:3, :3].T)
            garment_report.setdefault(g.name, {})[name] = {"vertices_moved": moved}

    # ---- marker bones ----
    bpy.context.view_layer.objects.active = arm
    for other in bpy.data.objects:
        other.select_set(other is arm)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        for side in SIDES:
            upn, lon = side + "UpperArm", side + "LowerArm"
            e_up, e_lo = ebs[upn], ebs[lon]
            for nm in ("%sElbowContactU" % side, "%sElbowContactL" % side):
                if nm in ebs:
                    raise ValueError("elbow_corrective_key_z4a refused: bone %s already exists" % nm)
            u_dir = (e_up.tail - e_up.head).normalized()
            l_dir = (e_lo.tail - e_lo.head).normalized()
            offset_m = offset_mm / scale_mm
            cu = ebs.new("%sElbowContactU" % side)
            cu.head = Vector(e_lo.head) - u_dir * offset_m
            cu.tail = cu.head + u_dir * 0.01
            cu.parent = e_up
            cu.use_connect = False
            cu.use_deform = False
            clo = ebs.new("%sElbowContactL" % side)
            clo.head = Vector(e_lo.head) + l_dir * offset_m
            clo.tail = clo.head + l_dir * 0.01
            clo.parent = e_lo
            clo.use_connect = False
            clo.use_deform = False
            contacts_doc[side]["receiver_bone"] = cu.name
            contacts_doc[side]["sender_bone"] = clo.name
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    def driver_expression(side, key):
        rows = thresholds_doc[side]
        k = next(i for i, r in enumerate(rows) if r["key"] == key)
        R, rs = receiver_radius_mm, sender_radius_mm
        p = "max(0, 1 - max(0, d * %.6f - %.6f) / %.6f)" % (scale_mm, rs, R)
        t_prev = rows[k - 1]["threshold"]
        t_k = rows[k]["threshold"]
        rise = "((%s) - %.6f) / %.6f" % (p, t_prev, max(t_k - t_prev, 1e-9))
        if k + 1 < len(rows):
            t_next = rows[k + 1]["threshold"]
            fall = "(%.6f - (%s)) / %.6f" % (t_next, p, max(t_next - t_k, 1e-9))
            return "max(0, min(%s, %s))" % (rise, fall)
        return "max(0, min(%s, 1))" % rise

    def add_driver(obj, key_name, side, expression):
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
        drv.expression = expression
        drv.use_self = False
        return drv.expression

    for side in SIDES:
        for row in thresholds_doc[side]:
            if row["key"]:
                main_expr = driver_expression(side, row["key"])
                add_driver(body, row["key"], side, main_expr)
                if garments:
                    add_driver(garments[0], row["key"], side, main_expr)
                crossing_key = "%s_Crossing" % row["key"]
                if crossing_key in key_deltas_unity:
                    # Same threshold/driver chain as the companion main
                    # key, CUBED -- full strength exactly at this pose
                    # (1**3 = 1), much faster falloff elsewhere, same
                    # reasoning as the taper's own Unfold key before it.
                    crossing_expr = "(%s) ** 3" % main_expr
                    add_driver(body, crossing_key, side, crossing_expr)
                    if garments:
                        add_driver(garments[0], crossing_key, side, crossing_expr)
    bpy.context.view_layer.update()

    # ---- preservation proofs ----
    basis1 = np.empty(n * 3)
    mesh.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis1)
    if not np.array_equal(basis1.reshape(-1, 3), basis0):
        report["refusals"].append("the Basis changed")
    for name in existing_keys:
        if name not in mesh.shape_keys.key_blocks:
            report["refusals"].append("pre-existing key %s vanished" % name)
    for vg_name, w_before in other_groups_before.items():
        idx2 = body.vertex_groups[vg_name].index
        w_after = np.zeros(n)
        for v in body.data.vertices:
            for g in v.groups:
                if g.group == idx2:
                    w_after[v.index] = g.weight
        if not np.allclose(w_before, w_after, atol=1e-6):
            report["refusals"].append("vertex group changed: %s" % vg_name)

    clear_pose()
    bones_after = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}
    bones_added, bones_changed = [], []
    for name_, (hb, tb) in bones_before.items():
        ha, ta = bones_after[name_]
        if np.abs(hb - ha).max() > 1e-9 or np.abs(tb - ta).max() > 1e-9:
            bones_changed.append(name_)
    for name_ in bones_after:
        if name_ not in bones_before:
            bones_added.append(name_)
    if bones_changed:
        report["refusals"].append("pre-existing bones changed: %s" % bones_changed)
    expected_new_bones = {"%s%s" % (s, suf) for s in SIDES for suf in ("ElbowContactU", "ElbowContactL")}
    if set(bones_added) != expected_new_bones:
        report["refusals"].append("unexpected new-bone set: %s" % sorted(bones_added))

    for o in meshes:
        delta_m = float(np.max(np.abs(evaluated(o) - rest_before[o.name])))
        report.setdefault("meshes", {})[o.name] = {"neutral_max_delta_m": delta_m}
        if delta_m > 1e-6:
            report["refusals"].append("neutral surface moved: " + o.name)

    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    neutral_values = {kb.name: float(kb.value) for kb in ev.data.shape_keys.key_blocks if kb.name.startswith(KEY_PREFIX)}
    if any(abs(v) > 1e-4 for v in neutral_values.values()):
        report["refusals"].append("a corrective is not zero at neutral: %s" % neutral_values)
    report["keys_at_neutral"] = neutral_values

    if report["refusals"]:
        raise ValueError("elbow_corrective_key_z4a refused:\n  - " + "\n  - ".join(report["refusals"]))

    out.mkdir(parents=True, exist_ok=False)
    candidate = out / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(candidate), compress=True)
    report["output"] = {"path": str(candidate), "sha256": _sha(candidate)}
    report["garments"] = garment_report
    report["keys"] = list(key_deltas_unity)
    (out / "elbow_corrective_key.json").write_text(json.dumps(report, indent=2) + "\n")

    driver_doc = {
        "schema": "af-arm-corrective-driver/2",
        "proximity": {"receiver_radius_mm": receiver_radius_mm, "sender_radius_mm": sender_radius_mm,
                      "formula": "p = max(0, 1 - max(0, d_mm - sender_radius_mm) / receiver_radius_mm)"},
        "sides": [{"side": side, "parameter": "LZ_ElbowFlex_%s" % side,
                   "receiver_bone": contacts_doc[side]["receiver_bone"], "sender_bone": contacts_doc[side]["sender_bone"],
                   "tag": "LZ_Elbow_%s" % side, "thresholds": thresholds_doc[side]} for side in SIDES],
        "keys": list(key_deltas_unity),
        "renderers": [body.name] + ([garments[0].name] if garments else []),
        "poses": [{"pose": suffix.lower(), "flexion_deg": achieved_bend_deg(meta, pname, SIDES[0])}
                  for pname, suffix in TARGET_POSES],
        "support_influence": 0.0,
    }
    (out / "corrective-driver.json").write_text(json.dumps(driver_doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(out / "elbow_corrective_key.json"),
                      "driver": str(out / "corrective-driver.json"),
                      "six_pose_cross_check": pose_check}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
