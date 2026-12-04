"""Stage m2: move the elbow joint to where the rig contract and the sculpt put it,
and the UpperArm/LowerArm skin-weight rule with it -- without moving the surface.
Core and WHY: `factory/limbs/elbowmove.py`.

    blender -b --factory-startup --python blender_scripts/authoring/limb/elbow_relocate.py -- \\
        --subject <rigged.blend> --out <dir> --fraction 0.51 \\
        --upper-bone {side}UpperArm --lower-bone {side}LowerArm --hand-bone {side}Hand \\
        [--garments LeftForearmCuff:Left,RightForearmCuff:Right] [--mesh Beeruz_Body] [--sides Left,Right]
        [--capsule-mm 160]

Per side: the LowerArm head moves ONTO the UpperArm line (so the UpperArm
direction and the bind hinge plane are unchanged) to the chord fraction
UpperArm/(UpperArm+LowerArm) = `fraction`, refused outside the contract window
(the gate library's own `elbow_fraction` / `min_reach`). The wrist (Hand head)
does not move; the LowerArm tail stays on it; the UpperArm tail follows the new
head; the LowerArm's roll is re-aligned so its bend axis (local X) is the one
it had. The UpperArm/LowerArm weight pair of the body (and of any garment on
the forearm) is re-centred by the SAME distance, proximally, in K2's delta form
(pair mass per vertex kept, every other group untouched, deviations kept).

PROOFS (refuse on failure): the evaluated surface of every mesh at rest is
unchanged (<= 1e-6 m); coordinates, shape keys, UVs and material slots
unchanged; only the UpperArm/LowerArm bones moved and the Hand did not; weights
changed only in the UpperArm/LowerArm groups; the new bind bend and the
fraction are reported before/after. Writes `<out>/rigged.blend` and
`<out>/elbow_relocate.json`.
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

from factory.limbs import elbowmove as EM   # noqa: E402

# a WRITER: it runs only inside the family launcher's owned transaction
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_elbow_relocate')


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _evaluated(bpy, ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def _mesh_digest(ob):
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
    mi = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", mi)
    h.update(mi.tobytes())
    h.update(json.dumps([m.name if m else None for m in me.materials]).encode())
    return h.hexdigest()


def _weights(ob):
    names = [g.name for g in ob.vertex_groups]
    W = np.zeros((len(ob.data.vertices), len(names)), dtype=np.float64)
    for v in ob.data.vertices:
        for g in v.groups:
            if g.group < len(names):
                W[v.index, g.group] = g.weight
    return names, W


def _world_points(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def _bones(arm):
    return {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}


def _station(P, U, L, H):
    s, dist = EM.arm_station(P, U, L, H)
    return s * 1000.0, dist * 1000.0


def _shift_pair(names, W, ip, il, s_mm, mask, d_mm, s_hi_mm):
    """Re-centre the (UpperArm, LowerArm) pair by d_mm proximally; returns (Wnew, profile)."""
    wu, wl = W[:, ip], W[:, il]
    M = wu + wl
    pU = np.where(M > 1e-9, wu / np.maximum(M, 1e-9), 1.0)
    prof = EM.share_profile(s_mm, pU, mask & (M > 0.5), s_hi_mm)
    a, b = EM.shifted_pair_weights(wu, wl, s_mm, prof, d_mm, apply_mask=mask)
    Wn = W.copy()
    Wn[:, ip], Wn[:, il] = a, b
    return Wn, prof


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subject = Path(a["subject"]).resolve()
    fraction = float(a["fraction"])
    mesh_name = a.get("mesh") or "Beeruz_Body"
    sides = [s for s in (a.get("sides") or "Left,Right").split(",") if s]
    capsule_mm = float(a.get("capsule_mm") or 160.0)
    garments = dict(x.split(":") for x in (a.get("garments") or "").split(",") if x)
    rep = {"schema": "af-limb-elbow-relocate/1",
           "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)}},
           "parameters": {"fraction": fraction, "capsule_mm": capsule_mm,
                          "window": list(EM.fraction_window())},
           "refusals": [], "sides": {}, "garments": {}}
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rest_before = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_before = {o.name: _mesh_digest(o) for o in meshes}
    bones_before = _bones(arm)
    M = np.array(arm.matrix_world)
    Minv = np.linalg.inv(M)
    body = bpy.data.objects[mesh_name]
    names, Wb = _weights(body)
    Wnew = Wb.copy()
    Pw = _world_points(body)

    plans = {}
    for side in sides:
        up = (a.get("upper_bone") or "{side}UpperArm").format(side=side)
        lo = (a.get("lower_bone") or "{side}LowerArm").format(side=side)
        ha = (a.get("hand_bone") or "{side}Hand").format(side=side)
        w = lambda v: M[:3, :3] @ np.array(v) + M[:3, 3]                     # noqa: E731
        U, L, H = (w(arm.data.bones[n].head_local) for n in (up, lo, ha))
        try:
            Ln, info = EM.solve_elbow(U, L, H, fraction)
        except EM.ElbowMoveError as e:
            rep["refusals"].append("%s: %s" % (side, e))
            continue
        plans[side] = (up, lo, ha, U, L, H, Ln, info)

    # --- move the bones (edit mode) --------------------------------------------
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    from mathutils import Vector
    for side, (up, lo, ha, U, L, H, Ln, info) in plans.items():
        e, eu = eb[lo], eb[up]
        old_z = e.z_axis.copy()                       # armature space
        old_x = e.x_axis.copy()
        hand_head = np.array(eb[ha].head)
        e.head = (Minv[:3, :3] @ Ln + Minv[:3, 3]).tolist()
        if e.use_connect is False and eu.use_connect is False:
            pass
        # the UpperArm tail follows its child's head when the two are joined
        if e.use_connect:
            eu.tail = e.head
        else:
            eu.tail = e.head                          # the segment ends at the elbow either way
        e.align_roll(old_z)
        info["bend_axis_change_deg"] = round(float(np.degrees(np.arccos(np.clip(
            np.dot(old_x.normalized(), e.x_axis.normalized()), -1, 1)))), 4)
        if np.abs(np.array(eb[ha].head) - hand_head).max() > 1e-9:
            rep["refusals"].append("%s: the Hand head moved" % side)
    bpy.ops.object.mode_set(mode="OBJECT")
    bones_after = _bones(arm)
    moved = sorted(n for n in bones_before if np.abs(bones_before[n][0] - bones_after[n][0]).max() > 1e-9
                   or np.abs(bones_before[n][1] - bones_after[n][1]).max() > 1e-9)
    allowed = {p[0] for p in plans.values()} | {p[1] for p in plans.values()}
    if set(moved) - allowed:
        rep["refusals"].append("bones outside the pair moved: %s" % sorted(set(moved) - allowed))

    # --- re-centre the weight pair by the same distance ---------------------------
    def _side_mask(P, U, L, H, s_mm, dist_mm):
        return (dist_mm <= capsule_mm) & (s_mm >= 0.0) & (s_mm <= (np.linalg.norm(L - U) + np.linalg.norm(H - L)) * 1000.0 + 20.0)

    for side, (up, lo, ha, U, L, H, Ln, info) in plans.items():
        d_mm = -info["shift_along_arm_m"] * 1000.0     # positive = the joint moved proximally
        ip, il = names.index(up), names.index(lo)
        s_mm, dist = _station(Pw, U, L, H)
        mask = _side_mask(Pw, U, L, H, s_mm, dist)
        s_hi = (np.linalg.norm(L - U) + np.linalg.norm(H - L)) * 1000.0 + 12.0
        Wn, _prof = _shift_pair(names, Wnew, ip, il, s_mm, mask, d_mm, s_hi)
        Wnew = Wn
        changed = (np.abs(Wn[:, ip] - Wb[:, ip]) > 1e-6) | (np.abs(Wn[:, il] - Wb[:, il]) > 1e-6)
        rep["sides"][side] = {
            "bones": {"upper": up, "lower": lo, "hand": ha},
            "elbow_before_world_m": L.round(6).tolist(), "elbow_after_world_m": Ln.round(6).tolist(),
            "shift_proximal_mm": round(float(d_mm), 3), "vertices_reweighted": int(changed.sum()),
            "reweighted_reach_from_old_elbow_mm": ([round(float(s_mm[changed].min() - np.linalg.norm(L - U) * 1000.0), 2),
                                                    round(float(s_mm[changed].max() - np.linalg.norm(L - U) * 1000.0), 2)]
                                                   if changed.any() else None),
            "fraction_before": round(info["fraction_before"], 4), "fraction_after": round(info["fraction_after"], 4),
            "upper_mm": [round(info["upper_mm_before"], 2), round(info["upper_mm_after"], 2)],
            "lower_mm": [round(info["lower_mm_before"], 2), round(info["lower_mm_after"], 2)],
            "bind_bend_deg": [round(info["bind_bend_before_deg"], 3), round(info["bind_bend_after_deg"], 3)],
            "bend_axis_change_deg": info["bend_axis_change_deg"], "window": info["window"]}
    for j, gname in enumerate(names):
        col = Wnew[:, j]
        if np.array_equal(col, Wb[:, j]):
            continue
        vg = body.vertex_groups[gname]
        for i in np.flatnonzero(col > 1e-6):
            vg.add([int(i)], float(col[i]), "REPLACE")
        z = np.flatnonzero((col <= 1e-6) & (Wb[:, j] > 0))
        if len(z):
            vg.remove([int(i) for i in z])
    changed_groups = sorted({names[j] for j in range(len(names)) if not np.allclose(Wnew[:, j], Wb[:, j], atol=1e-6)})
    rep["body_groups_changed"] = changed_groups
    if set(changed_groups) - allowed:
        rep["refusals"].append("groups outside the pair changed: %s" % sorted(set(changed_groups) - allowed))

    # --- garments on the forearm: the same rule, from their own profile ---------------
    for gname, side in garments.items():
        g = bpy.data.objects.get(gname)
        if g is None or side not in plans:
            rep["refusals"].append("garment %s missing or its side was not moved" % gname)
            continue
        up, lo, ha, U, L, H, Ln, info = plans[side]
        gn, GW = _weights(g)
        if up not in gn or lo not in gn:
            rep["garments"][gname] = {"skipped": "no UpperArm/LowerArm pair on this garment"}
            continue
        ip, il = gn.index(up), gn.index(lo)
        pair_mass = GW[:, ip] + GW[:, il]
        rep["garments"][gname] = {"upper_weight_mass_before": round(float(GW[:, ip].sum()), 3),
                                  "vertices_with_upper_weight": int((GW[:, ip] > 1e-6).sum())}
        if not np.any(GW[:, ip] > 1e-6):
            rep["garments"][gname]["skipped"] = "the garment carries no UpperArm weight: it rides the forearm rigidly"
            continue
        Pg = _world_points(g)
        s_mm, _dist = _station(Pg, U, L, H)
        d_mm = -info["shift_along_arm_m"] * 1000.0
        s_hi = (np.linalg.norm(L - U) + np.linalg.norm(H - L)) * 1000.0 + 12.0
        Wn, _ = _shift_pair(gn, GW, ip, il, s_mm, np.ones(len(s_mm), bool), d_mm, s_hi)
        for k in (ip, il):
            vg = g.vertex_groups[gn[k]]
            for i in np.flatnonzero(Wn[:, k] > 1e-6):
                vg.add([int(i)], float(Wn[i, k]), "REPLACE")
            z = np.flatnonzero((Wn[:, k] <= 1e-6) & (GW[:, k] > 0))
            if len(z):
                vg.remove([int(i) for i in z])
        rep["garments"][gname].update({"upper_weight_mass_after": round(float(Wn[:, ip].sum()), 3),
                                       "pair_mass_kept": bool(np.allclose(Wn[:, ip] + Wn[:, il], pair_mass, atol=1e-9))})

    # --- proofs ------------------------------------------------------------------
    bpy.context.view_layer.update()
    rest_after = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_after = {o.name: _mesh_digest(o) for o in meshes}
    worst = {n: float(np.abs(rest_after[n] - rest_before[n]).max()) if len(rest_before[n]) else 0.0
             for n in rest_before}
    rep["proofs"] = {"rest_evaluated_max_delta_m": worst,
                     "coordinates_shapekeys_uvs_materials_unchanged": {n: digest_before[n] == digest_after[n]
                                                                        for n in digest_before},
                     "bones_moved": moved}
    if max(worst.values()) > 1e-6:
        rep["refusals"].append("the rest surface moved (worst %.3g m)" % max(worst.values()))
    if not all(rep["proofs"]["coordinates_shapekeys_uvs_materials_unchanged"].values()):
        rep["refusals"].append("coordinates, shape keys, UVs or materials changed")
    if not rep["refusals"]:
        path = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
        rep["output"] = {"blend": path.as_posix(), "sha256": _sha(path)}
        from blender_scripts.authoring import stage_report
        rep["stage_report"] = str(stage_report.write_stage_report(
            path, stage="limb elbow_relocate", extra={"sides": list(plans)}))
    rep["verdict"] = "REFUSED" if rep["refusals"] else "RELOCATED"
    (out / "elbow_relocate.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("verdict", "sides", "garments", "body_groups_changed", "refusals")},
                     indent=1))
    print(json.dumps(rep["proofs"], indent=1))
    return 1 if rep["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
