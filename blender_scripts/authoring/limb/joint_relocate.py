"""Stage m1: move a misplaced joint onto the anatomy it belongs to, and the
skin-weight split with it -- without moving the surface. Core and WHY:
`factory/limbs/jointmove.py`.

    blender -b --factory-startup --python blender_scripts/authoring/limb/joint_relocate.py -- \\
        --subject <rigged.blend> --out <dir> --audit <wrist-pivot audit.json> \\
        --proximal-bone {side}LowerArm --distal-bone {side}Hand \\
        --band-before-mm 4 --band-after-mm 16 --max-angle-deg 0.5 \\
        --garments LeftForearmCuff:Left,RightForearmCuff:Right [--mesh Beeruz_Body] [--sides Left,Right]

Per side: the distal bone is TRANSLATED onto the designed joint the audit
recorded (the approved part's own bone carried through its recorded
placement) -- refused when that frame is rotated beyond `max-angle-deg`; its
connected parent's tail follows; its children stay where they are (refused
if any would move). The proximal/distal weight pair is re-split over
[joint - before, joint + after] along the distal bone's own axis, pair mass
kept. A garment on the proximal segment drops every weight of the distal
bone's subtree and is renormalised: a rigid cuff follows its segment, never
the hand.

PROOFS (refuse on failure): the evaluated surface of every mesh at rest is
unchanged (max |delta| reported, must be <= 1e-6 m); coordinates, shape keys,
UVs and material slots unchanged; every other bone unchanged; weights changed
only in the pair (body) and the garments. Writes `<out>/rigged.blend` and
`<out>/joint_relocate.json`.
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

from factory.limbs import jointmove as JM   # noqa: E402

# a WRITER: it runs only inside the family launcher's owned transaction
# (tools/af/lord_z_replay.run_cli_stage holds the capacity-1 lease)
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_joint_relocate')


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


def _bones(arm):
    return {b.name: (np.array(b.head_local), np.array(b.tail_local), float(b.matrix_local.to_euler()[1]))
            for b in arm.data.bones}


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subject = Path(a["subject"]).resolve()
    audit = json.loads(Path(a["audit"]).read_text(encoding="utf-8"))
    mesh_name = a.get("mesh") or "Beeruz_Body"
    sides = [s for s in (a.get("sides") or "Left,Right").split(",") if s]
    before_mm, after_mm = float(a.get("band_before_mm") or 4.0), float(a.get("band_after_mm") or 16.0)
    max_ang = float(a.get("max_angle_deg") or 0.5)
    garments = dict(x.split(":") for x in (a.get("garments") or "").split(",") if x)
    rep = {"schema": "af-limb-joint-relocate/1",
           "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
                      "audit": {"path": Path(a["audit"]).as_posix(), "sha256": _sha(a["audit"])}},
           "parameters": {"band_before_mm": before_mm, "band_after_mm": after_mm, "max_angle_deg": max_ang},
           "refusals": [], "sides": {}}
    if audit.get("subject", {}).get("sha256") != rep["inputs"]["subject"]["sha256"]:
        rep["refusals"].append("the audit was measured on another file (%s)" % audit.get("subject", {}).get("sha256"))
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rest_before = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_before = {o.name: _mesh_digest(o) for o in meshes}
    bones_before = _bones(arm)
    body = bpy.data.objects[mesh_name]
    names, Wb = _weights(body)
    Wnew = Wb.copy()
    M = np.array(arm.matrix_world)
    Minv = np.linalg.inv(M)
    moves = {}
    for side in sides:
        prox = (a.get("proximal_bone") or "{side}LowerArm").format(side=side)
        dist = (a.get("distal_bone") or "{side}Hand").format(side=side)
        rec = audit["sides"][side]["designed_joint"]
        dh_w = np.array(rec["head_world_m"])
        dt_w = np.array(rec["tail_world_m"])
        b = arm.data.bones[dist]
        head_w = M[:3, :3] @ np.array(b.head_local) + M[:3, 3]
        tail_w = M[:3, :3] @ np.array(b.tail_local) + M[:3, 3]
        try:
            v_w = JM.translation_onto(head_w, tail_w, dh_w, target_tail=dt_w, max_angle_deg=max_ang)
        except JM.JointMoveError as e:
            rep["refusals"].append("%s: %s" % (side, e))
            continue
        moves[side] = (prox, dist, v_w, head_w, tail_w)
    # --- move the bones (edit mode, armature space) -------------------------
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for side, (prox, dist, v_w, _h, _t) in moves.items():
        v_l = Minv[:3, :3] @ v_w
        e = eb[dist]
        roll = e.roll
        child_heads = {c.name: np.array(c.head) for c in e.children}
        new_head = np.array(e.head) + v_l
        new_tail = np.array(e.tail) + v_l
        if e.use_connect and e.parent is not None:
            e.parent.tail = new_head.tolist()
        e.head = new_head.tolist()
        e.tail = new_tail.tolist()
        e.roll = roll
        for c in e.children:
            if np.abs(np.array(c.head) - child_heads[c.name]).max() > 1e-9:
                rep["refusals"].append("%s: child %s would move" % (side, c.name))
    bpy.ops.object.mode_set(mode="OBJECT")
    bones_after = _bones(arm)
    moved = [n for n in bones_before if np.abs(bones_before[n][0] - bones_after[n][0]).max() > 1e-9
             or np.abs(bones_before[n][1] - bones_after[n][1]).max() > 1e-9]
    allowed = {m[1] for m in moves.values()} | {m[0] for m in moves.values()}
    if set(moved) - allowed:
        rep["refusals"].append("bones outside the pair moved: %s" % sorted(set(moved) - allowed))
    # --- re-split the pair along the distal bone's own axis ------------------
    me = body.data
    Mb = np.array(body.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    Wpts = co.reshape(-1, 3) @ Mb[:3, :3].T + Mb[:3, 3]
    for side, (prox, dist, v_w, head_w, tail_w) in moves.items():
        new_head = head_w + v_w
        ax = (tail_w - head_w) / np.linalg.norm(tail_w - head_w)
        s = (Wpts - new_head) @ ax * 1000.0
        ip, idd = names.index(prox), names.index(dist)
        p_new, d_new = JM.resplit_pair(Wb[:, ip], Wb[:, idd], s, -before_mm, after_mm)
        changed = (np.abs(p_new - Wb[:, ip]) > 1e-6) | (np.abs(d_new - Wb[:, idd]) > 1e-6)
        Wnew[:, ip], Wnew[:, idd] = p_new, d_new
        old_head_mm = float((head_w - new_head) @ ax * 1000.0)
        rep["sides"][side] = {
            "bone": dist, "parent": prox, "translation_mm": (v_w * 1000).round(3).tolist(),
            "translation_along_axis_mm": round(float(v_w @ ax * 1000), 3),
            "new_head_world_m": new_head.round(6).tolist(),
            "band_mm_along_hand_axis": [-before_mm, after_mm],
            "vertices_reweighted": int(changed.sum()),
            "old_joint_station_on_new_axis_mm": round(old_head_mm, 3)}
    for j, gname in enumerate(names):
        col = Wnew[:, j]
        if np.array_equal(col, Wb[:, j]):
            continue
        vg = body.vertex_groups[gname]
        nz = np.flatnonzero(col > 1e-6)
        z = np.flatnonzero((col <= 1e-6) & (Wb[:, j] > 0))
        for i in nz:
            vg.add([int(i)], float(col[i]), "REPLACE")
        if len(z):
            vg.remove([int(i) for i in z])
    changed_groups = sorted({names[j] for j in range(len(names)) if not np.allclose(Wnew[:, j], Wb[:, j], atol=1e-6)})
    rep["body_groups_changed"] = changed_groups
    allowed_groups = {m[0] for m in moves.values()} | {m[1] for m in moves.values()}
    if set(changed_groups) - allowed_groups:
        rep["refusals"].append("groups outside the pair changed: %s" % sorted(set(changed_groups) - allowed_groups))
    # --- garments follow their segment only -------------------------------------
    rep["garments"] = {}
    for gname, side in garments.items():
        g = bpy.data.objects.get(gname)
        if g is None or side not in moves:
            rep["refusals"].append("garment %s missing or its side was not moved" % gname)
            continue
        dist = moves[side][1]
        subtree = {dist} | {c.name for c in arm.data.bones[dist].children_recursive}
        gn, GW = _weights(g)
        drop = [k for k, n in enumerate(gn) if n in subtree]
        dropped_mass = float(GW[:, drop].sum()) if drop else 0.0
        GW2 = GW.copy()
        GW2[:, drop] = 0.0
        tot = GW2.sum(axis=1)
        if np.any(tot <= 1e-9):
            rep["refusals"].append("%s: %d vertices carried only the hand's subtree" % (gname, int((tot <= 1e-9).sum())))
            continue
        GW2 = GW2 / tot[:, None]
        for k, n in enumerate(gn):
            vg = g.vertex_groups[n]
            if k in drop:
                g.vertex_groups.remove(vg)
                continue
            for i in range(len(GW2)):
                if GW2[i, k] > 1e-6:
                    vg.add([i], float(GW2[i, k]), "REPLACE")
        rep["garments"][gname] = {"dropped_groups": [gn[k] for k in drop], "dropped_weight_mass": round(dropped_mass, 4)}
    # --- proofs ------------------------------------------------------------------
    bpy.context.view_layer.update()
    rest_after = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_after = {o.name: _mesh_digest(o) for o in meshes}
    worst = {n: float(np.abs(rest_after[n] - rest_before[n]).max()) if len(rest_before[n]) else 0.0
             for n in rest_before}
    rep["proofs"] = {"rest_evaluated_max_delta_m": worst,
                     "coordinates_shapekeys_uvs_materials_unchanged": {n: digest_before[n] == digest_after[n]
                                                                        for n in digest_before},
                     "bones_moved": sorted(moved)}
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
            path, stage="limb joint_relocate", extra={"sides": list(moves)}))
    rep["verdict"] = "REFUSED" if rep["refusals"] else "RELOCATED"
    (out / "joint_relocate.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("verdict", "sides", "garments", "body_groups_changed", "refusals")},
                     indent=1))
    print(json.dumps(rep["proofs"], indent=1))
    return 1 if rep["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
