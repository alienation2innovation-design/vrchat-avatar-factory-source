"""Stage t1: add the runtime twist helpers to an arm rig and split the skin
onto them -- without moving the surface. Mechanism, placement and WHY:
`factory/limbs/twist.py`.

    blender -b --factory-startup --python blender_scripts/authoring/limb/twist_helpers.py -- \\
        --subject <rigged.blend> --out <dir> [--mesh Beeruz_Body] [--sides Left,Right] \\
        [--garments LeftForearmCuff:Left,RightForearmCuff:Right] [--segments forearm] \\
        [--forearm-segments auto|<int>]

DEFAULT IS THE FOREARM ONLY (recipe arm-mechanics 0.3.0). The `upperarm`
segment -- a single-aim helper on a ball joint -- is SUPERSEDED: its
medial-up form flipped at arm.overhead and its WorldUp-None form is not a
local minimal swing (lessons #86); the upper arm's twist is Unity's native
upperArmTwist, measured separately. It stays selectable only as an explicit
experiment and the report records it as `superseded_segments`.

Per side and segment: a deforming `Z<Bone>Twist` helper (child of the
segment's bone, at its proximal joint) and a non-deforming `Z<Bone>TwistUp`
up-object (child of the PROXIMAL segment), placed from the rig's own joints.
The segment bone's weight on every vertex -- body and each listed garment of
that side -- is divided between helper (1.0 at the proximal joint) and bone
(1.0 at the distal joint) by the vertex's station along the segment; every
other group is untouched and each vertex's total is kept.

THE FOREARM TWIST CHAIN (recipe arm-mechanics 0.4.0; B10 step 2). With
`--forearm-segments auto` (the default) k is DERIVED
(`factory.limbs.twist.forearm_chain_derivation`: the smallest k with
cos(required twist / 2k) >= the wrist-seam girth floor; required twist from
the probe's angle steps). k > 1 adds k - 1 deforming nodes
`Z<Side>LowerArmTwist<i>`, children of the elbow helper, heads at station i/k
along LowerArm -> Hand, declared kind "rotation" on the LowerArm at source
weight 1 and GLOBAL weight i/k (a single source's weight cannot fraction the
rotation: factory.limbs.twist.SINGLE_SOURCE_WEIGHT_FINDING) (world space,
xyz), and the forearm split becomes a CHAIN split: the
LowerArm's weight, body and listed garments alike, distributed
piecewise-linearly by station across helper, nodes and LowerArm. An integer
forces k (an experiment, recorded as `explicit` beside the derived value);
k = 1 is the stage exactly as it was. The derivation is in the report
(`forearm_chain`) and in each side's plan (`plans.<side>.chain`).

The helpers are DRIVEN AT RUNTIME, not here: the stage writes the manifest
declarations (`rig.helper_constraints`, kind "aim") that the Unity bridge
turns into VRC Aim constraints. A rig with these bones and no declaration
is a rig with dead bones; the report carries both so the verify chain can
refuse one without the other.

PROOFS (refuse on failure): the evaluated surface of every mesh at rest is
unchanged (<= 1e-6 m); coordinates, shape keys, UVs and material slots
unchanged; no existing bone moved; weights changed only in the split
segments' bones and the new helper groups; every vertex's weight total kept
(1e-6). Writes `<out>/rigged.blend` and `<out>/twist_helpers.json`.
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

from factory.limbs import twist as TW   # noqa: E402

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_twist_helpers')

from blender_scripts.authoring.limb.joint_relocate import (  # noqa: E402
    _args, _bones, _evaluated, _mesh_digest, _sha, _weights)


def _set_group(ob, name, col, old=None):
    vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
    nz = np.flatnonzero(col > 1e-6)
    for i in nz:
        vg.add([int(i)], float(col[i]), "REPLACE")
    if old is not None:
        z = np.flatnonzero((col <= 1e-6) & (old > 0))
        if len(z):
            vg.remove([int(i) for i in z])


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subject = Path(a["subject"]).resolve()
    mesh_name = a.get("mesh") or "Beeruz_Body"
    sides = [s for s in (a.get("sides") or "Left,Right").split(",") if s]
    segments = [s for s in (a.get("segments") or "forearm").split(",") if s]
    garments = dict(x.split(":") for x in (a.get("garments") or "").split(",") if x)
    fs = (a.get("forearm_segments") or "auto").strip().lower()
    rep = {"schema": "af-limb-twist-helpers/1",
           "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)}},
           "superseded_segments": [s for s in segments if s == "upperarm"],
           "parameters": {"sides": sides, "segments": segments, "garments": garments,
                          "up_lever_fraction": TW.UP_LEVER_FRACTION,
                          "helper_length_fraction": TW.HELPER_LENGTH_FRACTION,
                          "forearm_segments": fs},
           "refusals": [], "sides": {}}
    try:
        if fs != "auto" and not fs.isdigit():
            raise TW.TwistPlanError("--forearm-segments must be auto or a positive integer, not %r" % fs)
        chain = TW.forearm_chain_derivation(segments=None if fs == "auto" else int(fs))
    except TW.TwistPlanError as e:
        chain = None
        rep["refusals"].append("forearm chain: %s" % e)
    # the chain rides the forearm helper: no forearm segment, no chain
    k = chain["segments"] if chain and "forearm" in segments else 1
    rep["forearm_chain"] = dict(chain or {}, applied_segments=k)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rest_before = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_before = {o.name: _mesh_digest(o) for o in meshes}
    bones_before = _bones(arm)
    M = np.array(arm.matrix_world)
    Minv = np.linalg.inv(M)
    world = lambda v: M[:3, :3] @ np.asarray(v) + M[:3, 3]          # noqa: E731
    local = lambda v: Minv[:3, :3] @ np.asarray(v) + Minv[:3, 3]    # noqa: E731
    heads = {b.name: world(b.head_local) for b in arm.data.bones}
    plans = {}
    for side in sides:
        try:
            plans[side] = TW.plan(heads, side, forearm_segments=k, derivation=chain if k > 1 else None)
        except TW.TwistPlanError as e:
            rep["refusals"].append("%s: %s" % (side, e))
            continue
        rep["refusals"].extend("%s: %s" % (side, x) for x in TW.chain_problems(plans[side]))
    existing = [n for p in plans.values() for n in p["bones"] if n in arm.data.bones]
    if existing:
        rep["refusals"].append("helper bones already exist: %s" % existing)
    if rep["refusals"]:
        (out / "twist_helpers.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(rep["refusals"]))
        return 1
    keep = {"forearm": ("forearm", "forearm_up"), "upperarm": ("upperarm",)}
    # --- bones (edit mode, armature space) ------------------------------------
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    added = []
    for side, p in plans.items():
        names = TW.helper_names(side)
        for seg in segments:
            for key in keep[seg]:
                n = names[key]
                spec = p["bones"][n]
                e = eb.new(n)
                e.head = local(spec["head"]).tolist()
                e.tail = local(spec["tail"]).tolist()
                e.parent = eb[spec["parent"]]
                e.use_connect = False
                e.use_deform = bool(spec["deform"])
                e.align_roll(eb[spec["parent"]].z_axis)
                added.append(n)
        # chain nodes: children of the elbow helper, created after it
        for n in TW.chain_names(side, k):
            spec = p["bones"][n]
            e = eb.new(n)
            e.head = local(spec["head"]).tolist()
            e.tail = local(spec["tail"]).tolist()
            e.parent = eb[spec["parent"]]
            e.use_connect = False
            e.use_deform = bool(spec["deform"])
            e.align_roll(eb[spec["parent"]].z_axis)
            added.append(n)
    bpy.ops.object.mode_set(mode="OBJECT")
    bones_after = _bones(arm)
    moved = [n for n in bones_before if np.abs(bones_before[n][0] - bones_after[n][0]).max() > 1e-9
             or np.abs(bones_before[n][1] - bones_after[n][1]).max() > 1e-9]
    if moved:
        rep["refusals"].append("existing bones moved: %s" % moved)
    # --- split the skin ---------------------------------------------------------
    body = bpy.data.objects[mesh_name]
    targets = [(body, None)] + [(bpy.data.objects[g], s) for g, s in garments.items() if g in bpy.data.objects]
    missing = [g for g in garments if g not in bpy.data.objects]
    if missing:
        rep["refusals"].append("garments not in the file: %s" % missing)
    seg_bone = {"forearm": "LowerArm", "upperarm": "UpperArm"}
    rep["weights"] = {}
    for ob, only_side in targets:
        names_, W = _weights(ob)
        Mo = np.array(ob.matrix_world)
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        P = co.reshape(-1, 3) @ Mo[:3, :3].T + Mo[:3, 3]
        total_before = W.sum(axis=1)
        changed = {}
        for side, p in plans.items():
            if only_side is not None and side != only_side:
                continue
            hn = TW.helper_names(side)
            for seg in segments:
                helper = hn[seg]
                bone = side + seg_bone[seg]
                if bone not in names_:
                    continue
                s = p["segments"][helper]
                t = TW.station(P, s["from"], s["to"])
                j = names_.index(bone)
                old = W[:, j].copy()
                # forearm: the chain split (k = 1 is TW.split exactly);
                # [helper, node_1..node_{k-1}, bone] by station
                kk = k if seg == "forearm" else 1
                cols = TW.split_chain(old, t, kk)
                w_h, w_b = cols[0], cols[-1]
                _set_group(ob, bone, w_b, old)
                _set_group(ob, helper, w_h)
                changed[bone] = int((np.abs(w_b - old) > 1e-6).sum())
                changed[helper] = int((w_h > 1e-6).sum())
                for node, col in zip(TW.chain_names(side, kk), cols[1:-1]):
                    _set_group(ob, node, col)
                    changed[node] = int((col > 1e-6).sum())
        names2, W2 = _weights(ob)
        total_after = np.zeros(len(W2))
        total_after[:] = W2.sum(axis=1)
        drift = float(np.abs(total_after - total_before).max()) if len(W2) else 0.0
        allowed = set(changed)
        other = [n for n in names_ if n not in allowed
                 and not np.allclose(W[:, names_.index(n)], W2[:, names2.index(n)], atol=1e-6)]
        if other:
            rep["refusals"].append("%s: groups outside the split changed: %s" % (ob.name, other))
        if drift > 1e-6:
            rep["refusals"].append("%s: a vertex's weight total changed by %.3g" % (ob.name, drift))
        rep["weights"][ob.name] = {"vertices_per_group": changed, "total_drift": drift}
    # --- declarations for the runtime -----------------------------------------------
    decl = [c for p in plans.values() for c in p["constraints"]
            if any(c["bone"] == TW.helper_names(p["side"])[seg] for seg in segments)
            or c["bone"] in TW.chain_names(p["side"], k)]
    # every node created is declared (a bone with no declaration is a dead bone)
    undeclared = [n for p in plans.values() for n in TW.chain_names(p["side"], k)
                  if n not in {c["bone"] for c in decl}]
    if undeclared:
        rep["refusals"].append("chain nodes without a declaration: %s" % undeclared)
    rep["helper_constraints"] = decl
    rep["plans"] = plans
    rep["bones_added"] = added
    # --- proofs ----------------------------------------------------------------------
    bpy.context.view_layer.update()
    rest_after = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_after = {o.name: _mesh_digest(o) for o in meshes}
    worst = {n: float(np.abs(rest_after[n] - rest_before[n]).max()) if len(rest_before[n]) else 0.0
             for n in rest_before}
    rep["proofs"] = {"rest_evaluated_max_delta_m": worst,
                     "coordinates_shapekeys_uvs_materials_unchanged": {n: digest_before[n] == digest_after[n]
                                                                        for n in digest_before},
                     "existing_bones_moved": moved}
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
            path, stage="limb twist_helpers", extra={"bones_added": added,
                                                     "helper_constraints": len(decl),
                                                     "forearm_segments": k}))
    rep["verdict"] = "REFUSED" if rep["refusals"] else "ADDED"
    (out / "twist_helpers.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: rep.get(key) for key in ("verdict", "bones_added", "forearm_chain", "weights", "refusals")},
                     indent=1))
    print(json.dumps(rep["proofs"], indent=1))
    return 1 if rep["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
