"""th3: re-seat the ThumbProximal HEAD at the anatomical CMC (thumb repair 3).

Stage args: --blend <in.blend> --regions <regions.json> --out-blend <new.blend>
            --report <json> --back-mm 45 [--weights none|ramp]
            [--s-lo 0.15 --s-hi 0.85 --cap 0.9] [--no-symmetric]

WHAT MOVES. Only the HEAD of {Left,Right}ThumbProximal, back along the bone's
own head->tail axis by --back-mm (the tail, i.e. the ThumbIntermediate head,
does not move; the roll is re-aligned to the old local Z). With symmetric
placement (default) the two CMC points are the mean of the Left and the
mirrored Right back-projections in each hand's own palm frame, so the pair is
exact mirror images.

WHAT MAY BE RE-AUTHORED. With --weights ramp, PALM and thumb-region vertices
proximal of the old head and within the mesh-measured thumb radius of the new
metacarpal axis get their first-thumb-bone weight RAISED (never lowered) along
a smoothstep of the position on the metacarpal; the other influences scale
proportionally. Spatial support is the independent regions file plus geometry;
no weight-dominance classifier and no gate value is read.

PROOF. Every object in the file is fingerprinted before and after (mesh
coordinates, shape keys, UVs, materials, topology, world matrices, every
vertex's weights, every bone's head/tail/matrix/parent/connect); the report
lists exactly what differs, and the run exits 3 if anything outside the listed
bones and touched vertices changed. The input is opened in memory, never saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.hand import th3_plan as tp  # noqa: E402
from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402


def _h(chunks):
    d = hashlib.sha256()
    for c in chunks:
        d.update(c if isinstance(c, bytes) else str(c).encode())
    return d.hexdigest()


def snapshot():
    """({object: {field: hash-or-value}}, {(object, vertex): weights})."""
    snap, weights = {}, {}
    for o in bpy.data.objects:
        rec = {"type": o.type,
               "matrix_world": _h([str([round(c, 6) for r in o.matrix_world for c in r])]),
               "parent": o.parent.name if o.parent else None,
               "modifiers": [m.name for m in o.modifiers]}
        if o.type == "MESH":
            d = o.data
            names = {g.index: g.name for g in o.vertex_groups}
            rec["coords"] = _h(struct.pack("<3f", *v.co) for v in d.vertices)
            rec["topology"] = _h(struct.pack("<i", i) for p in d.polygons
                                 for i in p.vertices)
            rec["poly_material"] = _h(struct.pack("<i", p.material_index)
                                      for p in d.polygons)
            rec["uv"] = {u.name: _h(struct.pack("<2f", *l.uv) for l in u.data)
                         for u in d.uv_layers}
            rec["shape_keys"] = ({k.name: _h(struct.pack("<3f", *p.co)
                                             for p in k.data)
                                  for k in d.shape_keys.key_blocks}
                                 if d.shape_keys else {})
            rec["vertex_groups"] = sorted(names.values())
            rec["materials"] = [m.name if m else None for m in d.materials]
            for v in d.vertices:
                weights[(o.name, v.index)] = {
                    names[e.group]: float(e.weight) for e in v.groups
                    if e.group in names}
        elif o.type == "ARMATURE":
            rec["bones"] = {
                b.name: {"head": tuple(round(c, 7) for c in b.head_local),
                         "tail": tuple(round(c, 7) for c in b.tail_local),
                         "matrix_local": tuple(round(c, 6) for r in b.matrix_local for c in r),
                         "parent": b.parent.name if b.parent else None,
                         "connect": b.use_connect, "deform": b.use_deform}
                for b in o.data.bones}
            rec["pose"] = _h(
                f"{pb.name}{tuple(round(c, 6) for c in pb.location)}"
                f"{tuple(round(c, 6) for c in pb.rotation_quaternion)}"
                f"{tuple(round(c, 6) for c in pb.rotation_euler)}"
                f"{tuple(round(c, 6) for c in pb.scale)}"
                for pb in o.pose.bones)
        snap[o.name] = rec
    return snap, weights


#: an edit-mode round trip re-derives every bone's matrix from head/tail/roll;
#: that is float noise, not a move. Real moves are millimetres.
HEAD_TAIL_TOL_M = 2e-6
MATRIX_TOL = 2e-5


def bone_drift(x, y):
    """(max head/tail coordinate difference in metres, max matrix difference)."""
    if x is None or y is None:
        return (float("inf"), float("inf"))
    ht = max(abs(p - q) for k in ("head", "tail") for p, q in zip(x[k], y[k]))
    mm = max(abs(p - q) for p, q in zip(x["matrix_local"], y["matrix_local"]))
    return ht, mm


def _bone_moved(x, y):
    if x is None or y is None:
        return True
    if any(x[k] != y[k] for k in ("parent", "connect", "deform")):
        return True
    ht, mm = bone_drift(x, y)
    return ht > HEAD_TAIL_TOL_M or mm > MATRIX_TOL


def diff_snapshots(a, b):
    out = {"objects_added": sorted(set(b) - set(a)),
           "objects_removed": sorted(set(a) - set(b)), "changed": {}}
    for name in sorted(set(a) & set(b)):
        ch = {}
        for k in set(a[name]) | set(b[name]):
            if k == "bones":
                bones = sorted(n for n in set(a[name][k]) | set(b[name][k])
                               if _bone_moved(a[name][k].get(n), b[name][k].get(n)))
                if bones:
                    ch["bones"] = bones
            elif a[name].get(k) != b[name].get(k):
                ch[k] = "differs"
        if ch:
            out["changed"][name] = ch
    return out


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--back-mm", type=float, required=True)
    ap.add_argument("--weights", default="none", choices=("none", "ramp", "ramp-set"))
    ap.add_argument("--s-lo", type=float, default=0.15)
    ap.add_argument("--s-hi", type=float, default=0.85)
    ap.add_argument("--cap", type=float, default=0.9)
    ap.add_argument("--no-symmetric", action="store_true")
    ap.add_argument("--symmetric-source", default="mean", choices=("mean", "left", "right"),
                    help="the palm-frame CMC of the mirrored pair: the mean of the "
                         "two back-projections, or one side's placed mirrored on the other")
    ap.add_argument("--roll", default="keep", choices=("keep", "opposition", "declared", "mirror"),
                    help="keep: align to the old local Z; opposition: roll the "
                         "bone so local -X is the opposition hinge (see "
                         "th3_plan.best_opposition_hinge)")
    ap.add_argument("--min-along-mm", type=float, default=None,
                    help="opposition roll: the 45 degree probe must not move the tip "
                         "backward along the hand by more than this (negative = allowed)")
    ap.add_argument("--roll-chain", default="prox", choices=("prox", "all"),
                    help="all: also roll ThumbIntermediate/ThumbDistal (ROLL ONLY, "
                         "head/tail untouched) so all three share the hinge")
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    regions = json.load(open(a.regions, encoding="utf-8"))
    labels = {int(v): l for v, l in regions["labels"].items()}
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    snap0, w0 = snapshot()
    w_sha0 = weights_digest(mesh)
    to_arm = armature.matrix_world.inverted() @ mesh.matrix_world
    co = np.array([list(to_arm @ v.co) for v in mesh.data.vertices])

    sides = ("Left", "Right")
    frames, heads, tails, cmc = {}, {}, {}, {}
    for s in sides:
        frames[s] = hand_mod.palm_frame(records(armature, s))
        b = armature.data.bones[f"{s}ThumbProximal"]
        heads[s], tails[s] = np.array(b.head_local), np.array(b.tail_local)
        cmc[s] = tp.back_project(heads[s], tails[s], a.back_mm)
    if not a.no_symmetric:
        cl = tp.to_frame(cmc["Left"], frames["Left"])
        cr = tp.to_frame(cmc["Right"], frames["Right"])
        ml, mr = tp.symmetric_pair(cl, cr)
        if a.symmetric_source == "left":
            ml, mr = cl, tp.mirrored(cl)
        elif a.symmetric_source == "right":
            mr = cr
            ml = tp.mirrored(cr)
        cmc["Left"] = tp.from_frame(ml, frames["Left"])
        cmc["Right"] = tp.from_frame(mr, frames["Right"])

    plan = {}
    for s in sides:
        old_dir = tp.unit(tails[s] - heads[s])
        new_dir = tp.unit(tails[s] - cmc[s])
        ang = float(np.degrees(np.arccos(np.clip(old_dir @ new_dir, -1, 1))))
        tv = [v for v, l in labels.items() if l == f"FINGER:{s}:Thumb"]
        rel = co[tv] - heads[s]
        al = rel @ old_dir
        pe = np.linalg.norm(rel - np.outer(al, old_dir), axis=1)
        slab = np.abs(al) <= 0.004
        if slab.sum() < 8:
            raise RuntimeError(f"{s}: {int(slab.sum())} thumb slab vertices")
        r0 = float(np.median(pe[slab]))
        plan[s] = {
            "old_head_mm": [round(float(x) * 1000, 3) for x in heads[s]],
            "new_head_mm": [round(float(x) * 1000, 3) for x in cmc[s]],
            "tail_mm": [round(float(x) * 1000, 3) for x in tails[s]],
            "head_move_mm": round(float(np.linalg.norm(cmc[s] - heads[s])) * 1000, 3),
            "bone_length_before_mm": round(float(np.linalg.norm(tails[s] - heads[s])) * 1000, 3),
            "bone_length_after_mm": round(float(np.linalg.norm(tails[s] - cmc[s])) * 1000, 3),
            "axis_rotation_deg": round(ang, 3),
            "thumb_radius_r0_mm": round(r0 * 1000, 3),
            "new_head_palmframe_FSN_mm": [round(float(x) * 1000, 2) for x in
                                          tp.to_frame(cmc[s], frames[s])]}
    old_z = {s: Vector([float(x) for x in np.array(
        armature.data.bones[f"{s}ThumbProximal"].matrix_local)[:3, 2]])
        for s in sides}

    # ---- roll -----------------------------------------------------------
    new_z, roll_info, hinge_vec = dict(old_z), {}, {}
    if a.roll == "opposition":
        for s in sides:
            fingers = [(tuple(armature.data.bones[f"{s}{d}Proximal"].head_local),
                        tuple(armature.data.bones[f"{s}{d}Proximal"].tail_local
                              - armature.data.bones[f"{s}{d}Proximal"].head_local))
                       for d in ("Index", "Middle", "Ring", "Little")]
            frame, _m = hs.palm_frame_from_bones(
                fingers, tuple(armature.data.bones[f"{s}Hand"].head_local))
            fdir = hs.finger_side_direction(
                tuple(cmc[s]), [f[0] for f in fingers], frame)
            tip = np.array(armature.data.bones[f"{s}ThumbDistal"].tail_local)
            u = tp.unit(tails[s] - cmc[s])
            H, st = tp.best_opposition_hinge(
                cmc[s], tip, u, frame["N"], fdir,
                probe_deg=hs.PROBE_DEG,
                min_palmar=hs.MIN_THUMB_PALMAR_FRACTION,
                min_side=hs.MIN_THUMB_FINGER_SIDE_FRACTION,
                ref=np.array(armature.data.bones[f"{s}ThumbProximal"].matrix_local)[:3, 0],
                F=np.array(frame["F"]), min_along_mm=a.min_along_mm)
            if H is None:
                raise RuntimeError(f"{s}: {st}")
            xloc = -H                                  # election X, sign -1
            zloc = np.cross(xloc, u)
            new_z[s] = Vector([float(c) for c in zloc])
            hinge_vec[s] = H
            roll_info[s] = dict(st, hinge_armature=[round(float(c), 4) for c in H],
                                hinge_palmframe_FSN=[round(float(H @ np.array(frame[k])), 4)
                                                     for k in ("F", "S", "N")])
    if a.roll == "declared":
        for s in sides:
            tip = np.array(armature.data.bones[f"{s}ThumbDistal"].tail_local)
            target = np.array(armature.data.bones[f"{s}IndexDistal"].tail_local)
            u = tp.unit(tails[s] - cmc[s])
            H, lost = tp.declared_hinge(cmc[s], tip, target, bone_dir=u)
            zloc = np.cross(-H, u)
            new_z[s] = Vector([float(c) for c in zloc])
            hinge_vec[s] = H
            fr_ = frames[s]
            roll_info[s] = {"convention": "digit_axis.elect_closing_axis tip-to-target, target=IndexDistal.tail (rest)",
                            "perpendicular_projection_cost_deg": round(lost, 3),
                            "hinge_armature": [round(float(c), 4) for c in H],
                            "hinge_palmframe_FSN": [round(float(H @ np.array(fr_[k])), 4)
                                                    for k in ("F", "S", "N")]}
    # ---- weights --------------------------------------------------------
    touched, log = [], []
    if a.weights in ("ramp", "ramp-set"):
        r0m = float(np.mean([plan[s]["thumb_radius_r0_mm"] for s in sides])) / 1000.0
        groups = {g.name: g for g in mesh.vertex_groups}
        for s in sides:
            bone = f"{s}ThumbProximal"
            ids = [v for v, l in labels.items()
                   if l == f"PALM:{s}" or l == f"FINGER:{s}:Thumb"]
            sv, pv, sraw = tp.segment_param(co[ids], cmc[s], heads[s])
            for v, s_, p_, sr in zip(ids, sv, pv, sraw):
                if sr > 1.0:          # distal of the old head: the free thumb
                    continue
                if p_ >= 2.0 * r0m:   # outside the spatial support
                    continue
                t = tp.support_target(float(s_), float(p_), r0m, a.s_lo,
                                      a.s_hi, a.cap)
                if t <= 0.0 and a.weights == "ramp":
                    continue
                old = w0[(mesh.name, v)]
                new = (tp.raise_bone_weight if a.weights == "ramp"
                       else tp.set_bone_weight)(old, bone, t)
                if new is None:
                    continue
                for b_ in list(old):
                    if b_ not in new:
                        groups[b_].remove([v])
                for b_, w in new.items():
                    groups[b_].add([v], w, "REPLACE")
                touched.append(v)
                log.append({"vertex": v, "side": s, "s": round(float(s_), 3),
                            "p_mm": round(float(p_) * 1000, 2),
                            "target": round(t, 3),
                            "prox_before": round(old.get(bone, 0.0), 4),
                            "prox_after": round(new.get(bone, 0.0), 4)})
        mesh.data.update()

    # ---- bones ----------------------------------------------------------
    chain_roll = {}
    if a.roll == "mirror":
        # symmetrise the local frames of all three thumb bones: each bone's Z
        # axis becomes the mean of the Left one and the mirrored Right one in
        # the palm frame. Head/tail untouched (Proximal: new head).
        for j in ("Proximal", "Intermediate", "Distal"):
            zs = {}
            for s in sides:
                nm = f"{s}Thumb{j}"
                zc = np.array(armature.data.bones[nm].matrix_local)[:3, 2]
                zs[s] = np.array([zc @ np.array(frames[s][k]) for k in ("F", "S", "N")])
            zr_m = np.array([zs["Right"][0], -zs["Right"][1], zs["Right"][2]])
            if zs["Left"] @ zr_m < 0:
                zr_m = -zr_m
            mv = tp.unit(zs["Left"] + zr_m)
            roll_info[j] = {"Left_Z_before_FSN": [round(float(x), 3) for x in zs["Left"]],
                            "Right_Z_before_mirrored_FSN": [round(float(x), 3) for x in zr_m],
                            "mirror_Z_FSN": [round(float(x), 3) for x in mv],
                            "L_R_disagreement_before_deg": round(float(np.degrees(np.arccos(
                                np.clip(zs["Left"] @ zr_m, -1, 1)))), 2)}
            for s in sides:
                t_ = mv if s == "Left" else np.array([mv[0], -mv[1], mv[2]])
                arm = (t_[0] * np.array(frames[s]["F"]) + t_[1] * np.array(frames[s]["S"])
                       + t_[2] * np.array(frames[s]["N"]))
                cur = np.array(armature.data.bones[f"{s}Thumb{j}"].matrix_local)[:3, 2]
                if arm @ cur < 0:
                    arm = -arm
                if j == "Proximal":
                    new_z[s] = Vector([float(c) for c in arm])
                else:
                    chain_roll[f"{s}Thumb{j}"] = Vector([float(c) for c in arm])
    if a.roll in ("opposition", "declared") and a.roll_chain == "all":
        for s in sides:
            for j in ("Intermediate", "Distal"):
                b = armature.data.bones[f"{s}Thumb{j}"]
                ui = tp.unit(np.array(b.tail_local) - np.array(b.head_local))
                Hp = tp.unit(hinge_vec[s] - (hinge_vec[s] @ ui) * ui)
                chain_roll[f"{s}Thumb{j}"] = Vector([float(c) for c in np.cross(-Hp, ui)])
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for s in sides:
        e = armature.data.edit_bones[f"{s}ThumbProximal"]
        e.head = Vector(cmc[s])
        e.align_roll(new_z[s])
    for n, zv in chain_roll.items():
        armature.data.edit_bones[n].align_roll(zv)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    snap1, w1 = snapshot()
    d = diff_snapshots(snap0, snap1)
    allowed_bones = {f"{s}ThumbProximal" for s in sides} | set(chain_roll)
    bad = []
    if d["objects_added"] or d["objects_removed"]:
        bad.append("objects added/removed")
    for name, ch in d["changed"].items():
        for k, v in ch.items():
            if name == armature.name and k == "bones":
                extra = set(v) - allowed_bones
                if extra:
                    bad.append(f"bones outside the listed: {sorted(extra)}")
            elif name == mesh.name and k == "vertex_groups":
                bad.append("vertex group set changed")
            else:
                bad.append(f"{name}.{k}")
    tset = {(mesh.name, v) for v in touched}
    wchanged = sorted(k for k in w0 if w0[k] != w1[k])
    outside = [k for k in wchanged if k not in tset]
    if outside:
        bad.append(f"weights changed outside the touched set: {len(outside)}")
    fh0 = _h(f"{k}:{sorted(w0[k].items())}" for k in sorted(w0) if k not in tset)
    fh1 = _h(f"{k}:{sorted(w1[k].items())}" for k in sorted(w1) if k not in tset)
    drift = max([abs(sum(w0[k].values()) - sum(w1[k].values())) for k in tset] or [0.0])
    unchanged_bones = [n for n in snap1[armature.name]["bones"]
                       if n not in allowed_bones and
                       snap0[armature.name]["bones"][n] == snap1[armature.name]["bones"][n]]
    other = [bone_drift(snap0[armature.name]["bones"][n], snap1[armature.name]["bones"][n])
             for n in snap1[armature.name]["bones"] if n not in allowed_bones]
    other_drift = {"max_head_tail_m": max(x[0] for x in other),
                   "max_matrix": max(x[1] for x in other),
                   "bitwise_identical": len(unchanged_bones), "bones": len(other)}
    tp_diff = {}
    for s in sides:
        b0 = snap0[armature.name]["bones"][f"{s}ThumbProximal"]
        b1 = snap1[armature.name]["bones"][f"{s}ThumbProximal"]
        rot = [abs(x - y) for i, (x, y) in enumerate(zip(b0["matrix_local"], b1["matrix_local"]))
               if i % 4 != 3 and i < 12]
        tp_diff[s] = {"tail_identical": b0["tail"] == b1["tail"],
                      "parent_identical": b0["parent"] == b1["parent"],
                      "connect_identical": b0["connect"] == b1["connect"],
                      "matrix_rotation_max_abs_diff": round(max(rot), 6)}
    ang_after = {}
    for s in sides:
        fr = hand_mod.palm_frame(records(armature, s))
        b = armature.data.bones[f"{s}ThumbProximal"]
        dd = np.array(b.tail_local) - np.array(b.head_local)
        dd /= np.linalg.norm(dd)
        ang_after[s] = float(np.degrees(np.arcsin(np.dot(dd, fr["N"]))))
    Path(a.out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out_blend), copy=True)
    report = {
        "schema": "af-thumb-cmc-reseat/1", "input": a.blend, "output": a.out_blend,
        "params": {"back_mm": a.back_mm, "weights": a.weights, "s_lo": a.s_lo,
                   "s_hi": a.s_hi, "cap": a.cap, "symmetric": not a.no_symmetric, "symmetric_source": a.symmetric_source, "roll": a.roll, "roll_chain": a.roll_chain,
                   "min_along_mm": a.min_along_mm},
        "regions_sha256": regions["content_sha256"], "plan": plan,
        "proximal_bone_out_of_palm_deg_after": ang_after, "roll_solution": roll_info,
        "thumbproximal_other_fields": tp_diff,
        "diff": d, "violations": bad,
        "touched_vertices": len(touched),
        "touched_weight_log_sample": log[:40],
        "prox_weight_delta_max": round(max([l["prox_after"] - l["prox_before"] for l in log] or [0.0]), 4),
        "weights_changed_total": len(wchanged),
        "frozen_weight_rows_hash_before": fh0, "frozen_weight_rows_hash_after": fh1,
        "frozen_weights_identical": fh0 == fh1,
        "max_row_sum_drift": round(drift, 9),
        "weights_sha256_before": w_sha0, "weights_sha256_after": weights_digest(mesh),
        "other_bones_drift": other_drift,
        "bones_unchanged_count": len(unchanged_bones),
        "bones_total": len(snap1[armature.name]["bones"]),
        "shape_keys_identical": all(snap0[n].get("shape_keys") == snap1[n].get("shape_keys")
                                    for n in snap0 if snap0[n]["type"] == "MESH"),
    }
    with open(a.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    if not bad:  # a run that exits 3 on violations must not vouch for its output
        from blender_scripts.authoring import stage_report as _stage_report
        _extra = json.loads(json.dumps(report, default=str))
        if not isinstance(_extra.get("output"), dict):
            _extra["output_path"] = _extra.pop("output", None)
        _extra.update({
            "script": "blender_scripts/authoring/hand/th3_reseat.py",
            "kind": "hand_rig_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
            "purpose": "thumb CMC reseat; freeze proof = frozen weight rows hash before/after",
            "source": {"path": str(a.blend),
                       "sha256": _stage_report.sha256_of(a.blend)}})
        _stage_report.write_stage_report(a.out_blend, stage="hand th3_reseat", extra=_extra)
    print("<<<TH3RESEAT>>>" + json.dumps({
        "plan": {s: {k: v for k, v in plan[s].items() if k in (
            "head_move_mm", "bone_length_after_mm", "axis_rotation_deg",
            "new_head_palmframe_FSN_mm", "thumb_radius_r0_mm")} for s in sides},
        "violations": bad, "touched": len(touched),
        "o1_after": ang_after, "frozen_weights_identical": fh0 == fh1}) + "<<<END>>>")
    if bad:
        sys.exit(3)


if __name__ == "__main__":
    main()
