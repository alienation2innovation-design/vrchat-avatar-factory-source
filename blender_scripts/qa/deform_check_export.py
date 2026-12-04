"""EXPERIMENT INPUT for `factory.qa.deformcheck`: pose a Blender candidate with Unity's
own bone transforms and write the skinned surface to an npz. READ ONLY; saves nothing.

EXPERIMENTAL. This stage feeds an instrument whose caps are not an acceptance gate.

Why it exists: `deformcheck` measures posed/neutral geometry. For the Unity-evaluated
candidate the HingeState probe supplies the posed vertices; for a Blender-only variant
(a weights-only elbow ramp, or the generic bone-heat baseline on the same surface) this
stage supplies them by replaying the SAME Unity bone transforms. The mapping and the bone
posing are `blender_scripts/qa/unity_pose_replay.py`'s (fit over the 48 signed axis
permutations, refuse above 1 mm, then bone by bone parents first, every posed head compared
with Unity's); `apply_pose` there is nested in `main`, so the ~20 lines are restated here
rather than the shipped instrument being edited.

The mesh is evaluated with the ARMATURE modifier only: other modifiers are switched off and
shape keys muted, because Unity's HingeState skin is linear blend skinning from bones x
bindposes and ignores blendshapes. What was switched off is written to the report.

VARIANTS (`--variants as_is,auto`):
  as_is   the candidate body with the weights it has
  auto    a copy of the body whose vertex groups are replaced by Blender's own
          `ARMATURE_AUTO` bone-heat weights on the candidate's armature -- the generic
          baseline the project allows before a region-specific override.

    blender -b --factory-startup --python blender_scripts/qa/deform_check_export.py -- \
        --blend <candidate.blend> --transforms <pose-transforms.json> --out <dir> \
        [--mesh Beeruz_Body] [--variants as_is,auto] [--tag cand]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from blender_scripts.qa.unity_pose_replay import FIT_LIMIT_MM, fit_mapping, quat_to_mat  # noqa: E402


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import bpy
    from mathutils import Matrix

    argv = sys.argv[sys.argv.index("--") + 1:]
    a = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    blend, tfile, out = Path(a["blend"]).resolve(), Path(a["transforms"]).resolve(), Path(a["out"]).resolve()
    tag = a.get("tag", "cand")
    variants = a.get("variants", "as_is").split(",")
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads(tfile.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    A = np.array(arm.matrix_world)
    Ainv = np.linalg.inv(A)
    names = [b["name"] for b in doc["bones"]]
    poses = {}
    for p in doc["poses"]:
        poses[p.get("sweep") or p.get("source")] = np.asarray(p["transforms"], dtype=np.float64)
    rest_rows = poses["rest"]
    present = [i for i, n in enumerate(names) if n in arm.data.bones]
    b_rest = np.array([(A @ np.append(np.array(arm.data.bones[names[i]].head_local), 1.0))[:3] for i in present])
    P, s, t, res = fit_mapping(rest_rows[present, :3], b_rest)
    report = {"schema": "af-deformcheck-export/1", "experimental": True,
              "blend": {"path": blend.as_posix(), "sha256": _sha(blend)},
              "transforms": {"path": tfile.as_posix(), "sha256": _sha(tfile)},
              "mapping": {"scale": s, "rest_residual_mm_max": float(res.max()), "handedness_flip": bool(np.linalg.det(P) < 0)},
              "bones_mapped": len(present), "bones_in_dump": len(names), "variants": {}, "refusals": []}
    if res.max() > FIT_LIMIT_MM:
        report["refusals"].append("rest mapping residual %.3f mm > %.1f" % (res.max(), FIT_LIMIT_MM))
        (out / (tag + ".report.json")).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("REFUSED", report["refusals"])
        return 1
    rest_rot = {names[i]: quat_to_mat(rest_rows[i, 3:]) for i in present}
    b_rest_rot = {names[i]: (A[:3, :3] @ np.array(arm.data.bones[names[i]].matrix_local)[:3, :3]) for i in present}
    order = []

    def visit(b):
        order.append(b.name)
        for c in b.children:
            visit(c)
    for b in arm.data.bones:
        if b.parent is None:
            visit(b)
    idx = {n: i for i, n in enumerate(names)}

    def apply_pose(rows):
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for name in order:
            i = idx.get(name)
            if i is None or name not in arm.pose.bones:
                continue
            D = P @ (quat_to_mat(rows[i, 3:]) @ rest_rot[name].T) @ P.T
            Rw = D @ b_rest_rot[name]
            Rw = Rw / np.linalg.norm(Rw, axis=0)
            Wm = np.eye(4)
            Wm[:3, :3] = Rw
            Wm[:3, 3] = s * (P @ rows[i, :3]) + t
            arm.pose.bones[name].matrix = Matrix((Ainv @ Wm).tolist())
            bpy.context.view_layer.update()
        heads = np.array([np.array(arm.matrix_world @ arm.pose.bones[names[i]].head) for i in present])
        want = np.array([s * (P @ rows[i, :3]) + t for i in present])
        return float(np.linalg.norm(heads - want, axis=1).max() * 1000.0)

    def strip_to_armature_only(obj):
        off = []
        for m in obj.modifiers:
            if m.type != "ARMATURE":
                off.append(m.name)
                m.show_viewport = False
                m.show_render = False
        muted = []
        if obj.data.shape_keys:
            for kb in obj.data.shape_keys.key_blocks:
                kb.mute = True
                muted.append(kb.name)
        return {"modifiers_off": off, "shape_keys_muted": len(muted)}

    def make_auto(src):
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        me = src.data.copy()
        obj = bpy.data.objects.new(src.name + ".auto", me)
        for c in src.users_collection:
            c.objects.link(obj)
        obj.matrix_world = src.matrix_world
        obj.vertex_groups.clear()
        for m in list(obj.modifiers):
            obj.modifiers.remove(m)
        if me.shape_keys:
            obj.shape_key_clear()
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        return obj

    def dump(obj, label):
        me = obj.data
        nv = len(me.vertices)
        gname = {g.index: g.name for g in obj.vertex_groups}
        rows, cols, vals = [], [], []
        for v in me.vertices:
            for g in v.groups:
                if g.weight > 1e-6:
                    rows.append(v.index)
                    cols.append(g.group)
                    vals.append(g.weight)
        groups = [gname[k] for k in sorted(gname)]
        remap = {k: i for i, k in enumerate(sorted(gname))}
        cols = [remap[c] for c in cols]
        Mw = np.array(obj.matrix_world)
        co = np.empty(nv * 3)
        me.vertices.foreach_get("co", co)
        rest_pts = co.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
        me.calc_loop_triangles()
        tris = np.array([tr.vertices[:] for tr in me.loop_triangles], dtype=np.int32)
        joints_rest = {n: (A @ np.append(np.array(b.head_local), 1.0))[:3] for n, b in arm.data.bones.items()}
        info = strip_to_armature_only(obj)
        residual = {}
        arrays = {"rest_pts": rest_pts, "tris": tris, "w_rows": np.array(rows, dtype=np.int32),
                  "w_cols": np.array(cols, dtype=np.int32), "w_vals": np.array(vals, dtype=np.float32),
                  "groups": np.array(groups), "joint_names": np.array(list(joints_rest)),
                  "joint_rest": np.array(list(joints_rest.values())), "pose_ids": np.array(list(poses))}
        for pid, rows_ in poses.items():
            residual[pid] = apply_pose(rows_)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = obj.evaluated_get(dg)
            m2 = ev.to_mesh()
            assert len(m2.vertices) == nv
            c2 = np.empty(nv * 3)
            m2.vertices.foreach_get("co", c2)
            ev.to_mesh_clear()
            arrays["pose__" + pid] = c2.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]
            arrays["joints__" + pid] = np.array([np.array(arm.matrix_world @ arm.pose.bones[n].head) for n in joints_rest])
        target = out / ("%s.%s.npz" % (tag, label))
        np.savez_compressed(target, **arrays)
        report["variants"][label] = {"npz": target.as_posix(), "npz_sha256": _sha(target), "vertices": nv,
                                     "triangles": int(len(tris)), "groups": len(groups),
                                     "evaluated_with": info, "head_residual_mm_max_per_pose": residual}
        print(label, nv, "verts", len(groups), "groups", info, "max head residual", max(residual.values()))

    for v in variants:
        if v == "as_is":
            dump(body, "as_is")
        elif v == "auto":
            dump(make_auto(body), "auto")
        else:
            raise SystemExit("unknown variant " + v)
    (out / (tag + ".report.json")).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
