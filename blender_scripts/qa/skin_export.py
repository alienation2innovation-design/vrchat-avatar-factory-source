"""READ-ONLY skin export for host-side deformation analysis (B10 step 2).

    blender -b --factory-startup --python blender_scripts/qa/skin_export.py -- \\
        --blend <candidate.blend> --out <file.npz> [--meshes Beeruz_Body,LeftForearmCuff,RightForearmCuff]
        [--bones-like UpperArm,LowerArm,Hand,Twist]

Writes, for each listed mesh, its REST vertex positions, its triangles
(loop triangles of the evaluated rest mesh), (world, Blender
metres, armature modifier disabled for the read), its per-vertex weights on
every vertex group whose name matches one of `--bones-like` (normalised
exactly as Blender's armature modifier would: over ALL deforming groups of
the vertex, so the exported arm weights are the true skinning fractions), and
for every bone of the armature its rest world matrix. Nothing is saved to the
.blend; the file is opened, read and closed. A sidecar JSON records the input
sha256, the names and the normalisation rule.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv), 2):
        out[argv[i].lstrip("-")] = argv[i + 1]
    return out


def main() -> int:
    import bpy
    import numpy as np
    a = _args()
    blend = Path(a["blend"]).resolve()
    sha = hashlib.sha256(blend.read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    meshes = (a.get("meshes") or "Beeruz_Body,LeftForearmCuff,RightForearmCuff").split(",")
    like = (a.get("bones-like") or "UpperArm,LowerArm,Hand,Twist").split(",")
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        print("SKIN_EXPORT_REFUSED: no armature")
        return 1
    deform = {b.name for b in arm.data.bones if b.use_deform}
    data, meta = {}, {"schema": "af-skin-export/1", "blend": {"path": blend.as_posix(), "sha256": sha},
                      "armature": arm.name, "meshes": {}, "bones_like": like,
                      "normalisation": "each vertex's weights divided by the sum over ALL its deforming groups",
                      "space": "Blender world, metres, rest (armature modifiers disabled for the read)"}
    for name in meshes:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != "MESH":
            meta["meshes"][name] = "MISSING"
            continue
        mods = [m for m in ob.modifiers if m.type == "ARMATURE"]
        states = [(m, m.show_viewport) for m in mods]
        for m in mods:
            m.show_viewport = False
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = np.array(ob.matrix_world)
        co = np.array([mw[:3, :3] @ np.array(v.co) + mw[:3, 3] for v in me.vertices])
        me.calc_loop_triangles()
        tris = np.array([tuple(lt.vertices) for lt in me.loop_triangles], dtype=np.int64)
        ev.to_mesh_clear()
        for m, s in states:
            m.show_viewport = s
        groups = {g.index: g.name for g in ob.vertex_groups}
        keep = sorted({n for n in groups.values() if any(k in n for k in like) and n in deform})
        W = np.zeros((len(ob.data.vertices), len(keep)))
        col = {n: i for i, n in enumerate(keep)}
        for v in ob.data.vertices:
            tot = sum(g.weight for g in v.groups if groups.get(g.group) in deform)
            if tot <= 0:
                continue
            for g in v.groups:
                n = groups.get(g.group)
                if n in col:
                    W[v.index, col[n]] = g.weight / tot
        data[name + "__co"] = co
        data[name + "__w"] = W
        data[name + "__tris"] = tris
        meta["meshes"][name] = {"vertices": len(co), "triangles": int(len(tris)), "groups": keep}
    bones = sorted(b.name for b in arm.data.bones)
    amw = np.array(arm.matrix_world)
    data["bone_rest_world"] = np.array([amw @ np.array(arm.data.bones[n].matrix_local) for n in bones])
    meta["bones"] = bones
    out = Path(a["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("SKIN_EXPORT_OK", out, {k: (v if isinstance(v, str) else v["vertices"]) for k, v in meta["meshes"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
