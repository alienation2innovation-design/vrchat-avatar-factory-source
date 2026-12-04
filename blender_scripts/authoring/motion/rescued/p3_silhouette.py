"""z-blender-1: the arm spec's SECTION 6 silhouette acceptance test.

Why this instrument and not the station probe. The station probe
attributes a vertex to the arm by its dominant skin weight, which is
right for the humerus and WRONG at the deltoid: the cap's outer surface
is shared with Shoulder/Chest, so a weight-attributed probe cannot see
the very mass the spec is asking for. Section 6 defines the test as a
SILHOUETTE in a posed render instead -- every surface counts, whatever
drives it.

    "The single number that decides PASS: half-width at 0.7647 stature
     minus half the joint separation = the deltoid cap depth, and it
     must be >= 1.35x the arm's radius at s = 0.25."

Measured here on the POSED, DEPSGRAPH-EVALUATED mesh (arms in the
sheet's relaxed hang), not on the rest pose -- section 6 says so
explicitly: "do not try to hit the wrist height in the T-pose".
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Quaternion

SRC = Path(sys.argv[sys.argv.index("--src") + 1])
OUT = Path(sys.argv[sys.argv.index("--out") + 1])
POSE = sys.argv[sys.argv.index("--pose") + 1] if "--pose" in sys.argv else "hang"

bpy.ops.wm.open_mainfile(filepath=str(SRC))
arm_ob = next(o for o in bpy.data.objects if o.type == "ARMATURE")
bones = arm_ob.data.bones

joint_sep = (Vector(bones["LeftUpperArm"].head_local)
             - Vector(bones["RightUpperArm"].head_local)).length * 1000

if POSE == "hang":
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="POSE")
    # A pose bone's rotation is expressed in its OWN rest frame, where
    # local Y runs ALONG the bone -- so rotating about local Y twists
    # the arm instead of lowering it, which is what the first run did
    # (the silhouette was identical to the T-pose). The armature-space
    # axis is converted into each bone's rest frame instead.
    def local_axis(bone_name, world_axis):
        m = bones[bone_name].matrix_local.to_3x3().inverted()
        return (m @ world_axis).normalized()

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        for bone_name, deg in ((side + "UpperArm", 75.0),
                               (side + "LowerArm", 6.0)):
            pb = arm_ob.pose.bones[bone_name]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion(
                local_axis(bone_name, Vector((0.0, 1.0, 0.0))),
                math.radians(deg) * sign)
    bpy.ops.object.mode_set(mode="OBJECT")

dg = bpy.context.evaluated_depsgraph_get()
dg.update()

pts = []
for ob in bpy.data.objects:
    if ob.type != "MESH":
        continue
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    mw = ob.matrix_world
    for v in me.vertices:
        pts.append(mw @ v.co)
    ev.to_mesh_clear()

sole = min(p.z for p in pts)
top = max(p.z for p in pts)

# stature datum is the CROWN, ears excluded -- contracts/anatomy says
# crown 1741.38mm against a 1900.31mm mesh top, so the mesh top is NOT
# the datum and is not used as one.
STATURE_MM = 1741.38

ROWS = [
    (0.8267, "acromion", 199.0),
    (0.8000, "deltoid rising", 247.0),
    (0.7647, "deltoid crest", 267.0),
    (0.7025, "mid humerus", 275.0),
    (0.6411, "elbow", 282.0),
    (0.6135, "forearm belly", 296.0),
    (0.4908, "wrist", 337.0),
    (0.4202, "knuckles", 337.0),
    (0.3635, "fingertip", 275.0),
]

BAND_MM = 6.0
out_rows = []
for frac, name, target in ROWS:
    z = sole + (frac * STATURE_MM) / 1000.0
    half = 0.0
    n = 0
    for p in pts:
        if abs((p.z - z) * 1000.0) <= BAND_MM:
            half = max(half, abs(p.x))
            n += 1
    out_rows.append({
        "height_over_stature": frac, "station": name,
        "z_m": round(z, 5), "samples": n,
        "half_width_mm": round(half * 1000, 3),
        "spec_half_width_mm": target,
        "ratio_to_spec": round((half * 1000) / target, 4) if target else None,
    })

crest = next(r for r in out_rows if r["station"] == "deltoid crest")
cap_depth = crest["half_width_mm"] - joint_sep / 2.0

rec = {
    "source": str(SRC), "pose": POSE,
    "sole_z_m": round(sole, 5), "mesh_top_z_m": round(top, 5),
    "stature_datum_mm": STATURE_MM,
    "joint_separation_mm": round(joint_sep, 4),
    "bideltoid_mm": round(crest["half_width_mm"] * 2, 3),
    "deltoid_cap_depth_mm": round(cap_depth, 3),
    "spec_cap_depth_mm": 97.0,
    "spec_bideltoid_mm": 534.0,
    "rows": out_rows,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print("WROTE", OUT)
