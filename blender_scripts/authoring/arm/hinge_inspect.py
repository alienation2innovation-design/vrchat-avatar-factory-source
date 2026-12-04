"""Read-only census for the hinge-fix lane: bones, meshes, arm triangle vs authored hinge. Writes --out json."""
import json, sys
from pathlib import Path
import numpy as np
import bpy
argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
bpy.ops.wm.open_mainfile(filepath=A["blend"], load_ui=False)
chain = json.loads(Path(A["chain"]).read_text())
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
Aw = np.array(arm.matrix_world)
out = {"armature_matrix_world": Aw.tolist(), "bones": {}, "meshes": {}, "sides": {}}
for b in arm.data.bones:
    out["bones"][b.name] = {"parent": b.parent.name if b.parent else None,
        "head": (Aw @ np.append(np.array(b.head_local), 1))[:3].tolist(), "tail": (Aw @ np.append(np.array(b.tail_local), 1))[:3].tolist(),
        "connect": b.use_connect}
for o in bpy.data.objects:
    if o.type == "MESH":
        me = o.data
        out["meshes"][o.name] = {"nv": len(me.vertices), "groups": len(o.vertex_groups), "shape_keys": [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else [],
            "mods": [m.type for m in o.modifiers], "parent": o.parent.name if o.parent else None, "matrix_is_identity": bool(np.allclose(np.array(o.matrix_world), np.eye(4)))}
    elif o.type != "ARMATURE":
        out.setdefault("other", []).append([o.name, o.type])
def unit(v): return v / np.linalg.norm(v)
for side in ("Left", "Right"):
    S = np.array(out["bones"][side + "UpperArm"]["head"]); E = np.array(out["bones"][side + "LowerArm"]["head"]); W = np.array(out["bones"][side + "Hand"]["head"])
    h = np.array(chain["sides"][side]["hinge_world"])
    n = unit(np.cross(E - S, W - E))
    if n @ h < 0: n = -n
    u = unit(E - S)
    Wr = W - E
    perp = Wr - u * (Wr @ u)             # component of E->W perpendicular to upper-arm axis
    out["sides"][side] = {"S": S.tolist(), "E": E.tolist(), "W": W.tolist(), "hinge": h.tolist(),
        "triangle_normal_vs_hinge_deg": float(np.degrees(np.arccos(np.clip(n @ h, -1, 1)))),
        "wrist_out_of_hinge_plane_mm": float((W - E) @ h * 1000), "perp_len_mm": float(np.linalg.norm(perp) * 1000),
        "upper_len_mm": float(np.linalg.norm(E - S) * 1000), "lower_len_mm": float(np.linalg.norm(W - E) * 1000)}
Path(A["out"]).parent.mkdir(parents=True, exist_ok=True)
Path(A["out"]).write_text(json.dumps(out, indent=1))
print(json.dumps(out["sides"], indent=1))
