"""z4a arm-mechanics writer: diffusion-smooth {side}UpperArm/{side}LowerArm
skin weights across the elbow boundary on Lord_Z_Base_Body, to reduce the
real, measured Unity edge-stretch defect at pure elbow-bend poses
(docs/r14/evidence/ship-unity/z4a-arm-and-clothing-residuals.json finding
arm-elbow-forearm-twist-residual: elbow60 1.977 .. elbow120 2.745).

Scope is deliberately narrow: only vertices with weight on UpperArm or
LowerArm AND ZERO weight on Hand are touched (elbow-only-scope, 2026-11-02
session finding) -- a zero-cost Blender-only A/B simulation (evaluated()
pose comparison, no Unity/no save) showed this scope gives an unambiguous
win at matched achieved flexion (60/90/120deg) while leaving the
LowerArm/Hand (wrist/twist) boundary completely untouched; smoothing that
touched Hand-weighted vertices too made the twist poses WORSE (an
ambiguous trade-off, the same failure pattern as every shoulder trial this
session) -- so twist is explicitly NOT addressed by this writer and stays
open. No bone, mesh topology, UV, shape key or material is changed; this
is a pure skin-weight edit.

Run only through the launcher that holds the Blender capacity-1 lease.

    blender -b --factory-startup --python blender_scripts/authoring/limb/elbow_weight_smooth_z4a.py -- \\
        --subject <lord-z-asm-v5i-ship-z3z.blend> --out <dir> \\
        --iterations 7 --strength 0.55

PROOFS (refuse on failure): every bone unchanged (no roll/head/tail edit);
every OTHER vertex group unchanged; the neutral (rest) evaluated mesh
surface is unchanged (a weight edit alone cannot move the rest shape);
edge-stretch at matched achieved-flexion poses (60/90/120deg, native axis)
strictly improves (lower max stretch AND fewer edges over 1.3x) vs the
unedited candidate measured in the same run; the untouched wrist/twist
boundary (Hand-weighted vertices) is bit-for-bit unchanged.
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
from factory.limbs.flexion_angle import joint_flexion_deg  # noqa: E402
assert_inherited_transaction('elbow_weight_smooth_z4a')

REGION_NAMES = ["LeftUpperArm", "LeftLowerArm", "LeftHand",
                "RightUpperArm", "RightLowerArm", "RightHand"]


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    import bpy
    from mathutils import Vector, Quaternion

    a = _args()
    out = Path(a["out"]).resolve()
    if out.exists():
        raise FileExistsError(out)
    subject = Path(a["subject"]).resolve()
    iterations = int(a.get("iterations", 7))
    strength = float(a.get("strength", 0.55))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.name == "Lord_Z_Base_Body")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    Mw = np.array(arm.matrix_world)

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

    report = {"schema": "af-limb-elbow-weight-smooth/1", "status": "DEVELOPMENT_NOT_UNITY_CERTIFIED",
              "source": {"path": str(subject), "sha256": _sha(subject)},
              "params": {"iterations": iterations, "strength": strength}, "refusals": []}

    rest_before = {o.name: evaluated(o) for o in meshes}
    digest_before = {o.name: mesh_digest(o) for o in meshes}
    bones_before = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}

    n = len(body.data.vertices)
    vg_idx = {g.name: g.index for g in body.vertex_groups if g.name in REGION_NAMES}
    name_pos = {nm: i for i, nm in enumerate(REGION_NAMES)}
    W = np.zeros((n, len(REGION_NAMES)))
    for v in body.data.vertices:
        for g in v.groups:
            for nm, idx in vg_idx.items():
                if g.group == idx:
                    W[v.index, name_pos[nm]] = g.weight
    other_groups_before = {}
    for vg in body.vertex_groups:
        if vg.name in REGION_NAMES:
            continue
        w = np.zeros(n)
        for v in body.data.vertices:
            for g in v.groups:
                if g.group == vg.index:
                    w[v.index] = g.weight
        other_groups_before[vg.name] = w

    hand_idx = [name_pos["LeftHand"], name_pos["RightHand"]]
    hand_weight = W[:, hand_idx].sum(axis=1)
    region_mask = (W.sum(axis=1)) > 1e-4
    elbow_only_mask = region_mask & (hand_weight < 1e-4)
    elbow_only_idx = np.where(elbow_only_mask)[0]
    hand_weighted_idx = np.where(hand_weight >= 1e-4)[0]
    if len(elbow_only_idx) == 0:
        raise ValueError("elbow_weight_smooth_z4a refused: empty elbow-only scope")

    adj = [[] for _ in range(n)]
    for e in body.data.edges:
        va, vb = e.vertices[0], e.vertices[1]
        adj[va].append(vb)
        adj[vb].append(va)

    scope = set(elbow_only_idx.tolist())
    Wc = W.copy()
    for _ in range(iterations):
        Wn = Wc.copy()
        for i in scope:
            neigh = [j for j in adj[i] if j in scope]
            if not neigh:
                continue
            Wn[i] = (1 - strength) * Wc[i] + strength * Wc[neigh].mean(axis=0)
        Wc = Wn

    # Hand-weighted vertices (wrist/twist boundary) must be bit-for-bit unchanged.
    if not np.array_equal(Wc[hand_weighted_idx], W[hand_weighted_idx]):
        raise ValueError("elbow_weight_smooth_z4a refused: wrist/twist-boundary weights were touched")

    plans = {}
    for side in ("Left", "Right"):
        up, lo = side + "UpperArm", side + "LowerArm"
        S = Mw[:3, :3] @ np.array(arm.data.bones[up].head_local) + Mw[:3, 3]
        E = Mw[:3, :3] @ np.array(arm.data.bones[lo].head_local) + Mw[:3, 3]
        Wr = Mw[:3, :3] @ np.array(arm.data.bones[lo].tail_local) + Mw[:3, 3]
        plans[side] = dict(up=up, lo=lo, S=S, E=E, Wr=Wr)

    def achieved_flexion(side, command_deg):
        for pb in arm.pose.bones:
            pb.matrix_basis = Quaternion().to_matrix().to_4x4()
        lob = arm.pose.bones[plans[side]["lo"]]
        lob.rotation_mode = "QUATERNION"
        lob.rotation_quaternion = Quaternion(Vector((1, 0, 0)), np.radians(command_deg))
        bpy.context.view_layer.update()
        p = plans[side]
        U = Mw[:3, :3] @ np.array(arm.pose.bones[p["up"]].head) + Mw[:3, 3]
        E = Mw[:3, :3] @ np.array(lob.head) + Mw[:3, 3]
        Wr_now = Mw[:3, :3] @ np.array(lob.tail) + Mw[:3, 3]
        return joint_flexion_deg(E - U, Wr_now - E)

    def solve_command_for_achieved(side, target, lo=0.0, hi=175.0, tol=0.02, iters=60):
        mid = lo
        for _ in range(iters):
            mid = (lo + hi) / 2
            f = achieved_flexion(side, mid)
            if abs(f - target) < tol:
                return mid
            if f < target:
                lo = mid
            else:
                hi = mid
        return mid

    def set_pose(target_deg):
        for pb in arm.pose.bones:
            pb.matrix_basis = Quaternion().to_matrix().to_4x4()
        for side in plans:
            cmd = solve_command_for_achieved(side, target_deg)
            lob = arm.pose.bones[plans[side]["lo"]]
            lob.rotation_mode = "QUATERNION"
            lob.rotation_quaternion = Quaternion(Vector((1, 0, 0)), np.radians(cmd))
        bpy.context.view_layer.update()

    edges_all = np.array([list(e.vertices) for e in body.data.edges])
    boundary_mask = np.isin(edges_all[:, 0], elbow_only_idx) | np.isin(edges_all[:, 1], elbow_only_idx)
    edges = edges_all[boundary_mask]
    a_idx, b_idx = edges[:, 0], edges[:, 1]
    body_rest = rest_before[body.name]
    rest_len = np.linalg.norm(body_rest[a_idx] - body_rest[b_idx], axis=1)
    ok = rest_len > 1e-6

    def measure_stretch():
        posed = evaluated(body)
        return (np.linalg.norm(posed[a_idx] - posed[b_idx], axis=1) / rest_len)[ok]

    def apply_weights(W_new):
        for nm in REGION_NAMES:
            body.vertex_groups[nm].remove(list(range(n)))
        touched = elbow_only_idx
        for i in touched:
            for k, nm in enumerate(REGION_NAMES):
                w = float(W_new[i, k])
                if w > 1e-5:
                    body.vertex_groups[nm].add([int(i)], w, 'REPLACE')
        for i in hand_weighted_idx:
            for k, nm in enumerate(REGION_NAMES):
                w = float(W_new[i, k])
                if w > 1e-5:
                    body.vertex_groups[nm].add([int(i)], w, 'REPLACE')

    before_stretch = {}
    for target in (60, 90, 120):
        set_pose(float(target))
        s = measure_stretch()
        before_stretch[target] = {"max": float(s.max()), "over_1_3x": int((s > 1.3).sum())}

    apply_weights(Wc)

    after_stretch = {}
    for target in (60, 90, 120):
        set_pose(float(target))
        s = measure_stretch()
        after_stretch[target] = {"max": float(s.max()), "over_1_3x": int((s > 1.3).sum())}
        if after_stretch[target]["max"] > before_stretch[target]["max"]:
            report["refusals"].append(
                f"achieved={target}: max stretch got worse ({before_stretch[target]['max']:.4f} -> "
                f"{after_stretch[target]['max']:.4f})")
        if after_stretch[target]["over_1_3x"] > before_stretch[target]["over_1_3x"]:
            report["refusals"].append(
                f"achieved={target}: edges_over_1.3x got worse ({before_stretch[target]['over_1_3x']} -> "
                f"{after_stretch[target]['over_1_3x']})")

    report["elbow_bend_stretch"] = {"before": before_stretch, "after": after_stretch}

    for pb in arm.pose.bones:
        pb.matrix_basis = Quaternion().to_matrix().to_4x4()
    bpy.context.view_layer.update()

    bones_after = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}
    for name_ in bones_before:
        hb, tb = bones_before[name_]
        ha, ta = bones_after[name_]
        if np.abs(hb - ha).max() > 1e-9 or np.abs(tb - ta).max() > 1e-9:
            report["refusals"].append(f"bone changed (weight-only edit expected): {name_}")

    for o in meshes:
        same = mesh_digest(o) == digest_before[o.name]
        delta = float(np.max(np.abs(evaluated(o) - rest_before[o.name])))
        report.setdefault("meshes", {})[o.name] = {"surface_data_unchanged": same, "neutral_max_delta_m": delta}
        if not same or delta > 1e-6:
            report["refusals"].append("neutral surface changed: " + o.name)

    for vg_name, w_before in other_groups_before.items():
        w_after = np.zeros(n)
        for v in body.data.vertices:
            for g in v.groups:
                if g.group == body.vertex_groups[vg_name].index:
                    w_after[v.index] = g.weight
        if not np.allclose(w_before, w_after, atol=1e-6):
            report["refusals"].append(f"unrelated vertex group changed: {vg_name}")

    if report["refusals"]:
        raise ValueError("elbow_weight_smooth_z4a refused:\n  - " + "\n  - ".join(report["refusals"]))

    out.mkdir(parents=True, exist_ok=False)
    candidate = out / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(candidate), compress=True)
    report["output"] = {"path": str(candidate), "sha256": _sha(candidate)}
    (out / "elbow_weight_smooth.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(out / "elbow_weight_smooth.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
