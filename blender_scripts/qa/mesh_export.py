"""READ-ONLY mesh export: world-space vertices and triangles of named meshes to an npz.

    blender -b --factory-startup --python blender_scripts/qa/mesh_export.py -- \
        --blend <file.blend> --meshes Mesh_0 --out <file.npz>

No weights, no armature: a surface only (used for landmark work that must not depend on
any bone or weight). World matrices are applied, evaluated with modifiers DISABLED so the
rest surface is exported. Writes <out>.json with the input sha256 and the units note.
The blend is opened, read and closed; nothing is saved.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    import bpy
    import numpy as np
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv), 2)}
    blend = Path(a["blend"]).resolve()
    sha = hashlib.sha256(blend.read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    data, meta = {}, {"schema": "af-mesh-export/1", "blend": {"path": blend.as_posix(), "sha256": sha},
                      "space": "Blender world of that file, its own units (scene unit scale %s)" % bpy.context.scene.unit_settings.scale_length,
                      "meshes": {}}
    for name in a["meshes"].split(","):
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != "MESH":
            meta["meshes"][name] = "MISSING"
            continue
        states = [(m, m.show_viewport) for m in ob.modifiers]
        for m, _ in states:
            m.show_viewport = False
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        mw = np.array(ob.matrix_world)
        co = np.array([mw[:3, :3] @ np.array(v.co) + mw[:3, 3] for v in me.vertices])
        me.calc_loop_triangles()
        tris = np.array([tuple(t.vertices) for t in me.loop_triangles], dtype=np.int64)
        ev.to_mesh_clear()
        for m, s in states:
            m.show_viewport = s
        data[name + "__co"] = co
        data[name + "__tris"] = tris
        meta["meshes"][name] = {"vertices": int(len(co)), "triangles": int(len(tris)),
                                "bbox_min": [round(float(x), 5) for x in co.min(axis=0)],
                                "bbox_max": [round(float(x), 5) for x in co.max(axis=0)]}
    out = Path(a["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("MESH_EXPORT_OK", out, {k: (v if isinstance(v, str) else v["vertices"]) for k, v in meta["meshes"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
