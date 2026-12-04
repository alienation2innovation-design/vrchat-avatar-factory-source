"""READ: finger-bone orientation of the candidate armature against the original (angle between the bones' full 3x3 rest matrices and between their z axes).  Writes candidate/finger_rolls.json."""
import numpy as np
a, b = bpy.data.objects["Armature"].data.bones, bpy.data.objects["ARM_A_Armature"].data.bones
out = {}
for n in [x.name for x in a if any(k in x.name for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]:
    Ra, Rb = np.array(a[n].matrix_local)[:3, :3], np.array(b[n].matrix_local)[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))
    out[n] = {"rest_orientation_change_deg": round(ang, 3), "parent": a[n].parent.name, "use_inherit_rotation": bool(a[n].use_inherit_rotation), "head_change_mm": round(float(np.linalg.norm(np.array(a[n].head_local) - np.array(b[n].head_local))) * 1000, 4)}
(D / "candidate" / "finger_rolls.json").write_text(json.dumps(out, indent=1))
