"""z-blender-1: final invariants on the delivered candidate.

Checks the brief's "must survive" list that is checkable without a pose:
four digits and no fifth, bilateral bone symmetry, and the arm/hand
headline numbers. The posed invariants (digit interpenetration, Little's
elected axis) are measured by integrity_probe.py instead, because those
need the real gate library and the real sweeps.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

SRC = Path(sys.argv[sys.argv.index("--src") + 1])
OUT = Path(sys.argv[sys.argv.index("--out") + 1])

bpy.ops.wm.open_mainfile(filepath=str(SRC))
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
body = bpy.data.objects["Beeruz_Body"]
bd = arm.data.bones

JOINTS = ("Proximal", "Intermediate", "Distal")
DIGITS = ("Thumb", "Index", "Middle", "Little")

rec = {"source": str(SRC), "bone_count": len(bd)}

# --- four digits, no fifth ------------------------------------------
rec["ring_bones"] = [b.name for b in bd if "Ring" in b.name]
rec["ring_vertex_groups"] = [g.name for g in body.vertex_groups
                             if "Ring" in g.name]
rec["digits_present"] = sorted(
    {d for d in DIGITS for s in ("Left", "Right")
     if f"{s}{d}Proximal" in bd})

# --- bilateral symmetry ---------------------------------------------
worst_name, worst = None, 0.0
pairs = {}
for b in bd:
    if not b.name.startswith("Left"):
        continue
    mate = "Right" + b.name[4:]
    if mate not in bd:
        continue
    d = abs(b.length - bd[mate].length) * 1000
    pairs[b.name] = round(d, 6)
    if d > worst:
        worst, worst_name = d, b.name
rec["bilateral"] = {"pairs_compared": len(pairs),
                    "worst_length_delta_mm": round(worst, 6),
                    "worst_bone": worst_name,
                    "threshold_mm": 0.01,
                    "status": "PASS" if worst <= 0.01 else "FAIL"}

# --- headline geometry ----------------------------------------------
sides = {}
for s in ("Left", "Right"):
    root = Vector(bd[s + "UpperArm"].head_local)
    hand = Vector(bd[s + "Hand"].head_local)
    dg = {}
    for d in DIGITS:
        segs = [f"{s}{d}{j}" for j in JOINTS]
        tot = sum(bd[n].length for n in segs) * 1000
        straight = (Vector(bd[segs[-1]].tail_local)
                    - Vector(bd[segs[0]].head_local)).length * 1000
        dg[d] = {"bone_total_mm": round(tot, 4),
                 "straight_mm": round(straight, 4),
                 "straightness": round(straight / tot, 5) if tot else None}
    sides[s] = {
        "shoulder_to_wrist_mm": round((hand - root).length * 1000, 4),
        "upper_arm_mm": round(bd[s + "UpperArm"].length * 1000, 4),
        "lower_arm_mm": round(bd[s + "LowerArm"].length * 1000, 4),
        "hand_bone_mm": round(bd[s + "Hand"].length * 1000, 4),
        "mcp_spread_mm": round(
            (Vector(bd[s + "IndexProximal"].head_local)
             - Vector(bd[s + "LittleProximal"].head_local)).length * 1000, 4),
        "digits": dg,
    }
    sides[s]["elbow_fraction"] = round(
        sides[s]["upper_arm_mm"]
        / (sides[s]["upper_arm_mm"] + sides[s]["lower_arm_mm"]), 5)
    sides[s]["digit_over_palm"] = round(
        dg["Middle"]["bone_total_mm"] / sides[s]["hand_bone_mm"], 4)

rec["sides"] = sides
rec["joint_separation_mm"] = round(
    (Vector(bd["LeftUpperArm"].head_local)
     - Vector(bd["RightUpperArm"].head_local)).length * 1000, 4)
rec["mesh"] = {"vertices": len(body.data.vertices),
               "polygons": len(body.data.polygons),
               "shape_keys": (len(body.data.shape_keys.key_blocks)
                              if body.data.shape_keys else 0)}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print("WROTE", OUT)
