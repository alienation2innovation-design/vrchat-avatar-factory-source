"""z-blender-1 STEP 3a: hand scale -- digit bone lengths and MCP spread.

Targets are the hand spec section 4.1 / 5.2 ABSOLUTE millimetres:

    Index 77.2   Middle 104.6   Little 89.2      Hand bone 122.998 (fixed)
    Index<->Little MCP spread 57.0

A CORRECTION THIS LANE MEASURED. Both specs state the "now" column as
Index 42.7 / Middle 57.9 / Little 49.34. That is NOT this rig: those are
the PRE-1.16x figures, and the shipped master already carries the c13
hand scale, so the measured lengths are 49.533 / 67.167 / 57.233. The
common factor is therefore ~1.558, not the 1.807 the specs quote. The
TARGETS are absolute and unaffected; only the factor changes. Applying
1.807 to the current rig would have overshot every digit by 16%.

FRAMES ARE NOT DISTURBED. Each bone is re-laid along its OWN existing
direction, so no bone direction and no roll changes. That matters more
than it looks: the digit-frame repair (Little elects Z on both hands) is
an invariant of the bone frames, and `hand_sweep` re-elects a closing
axis from the local frame. Lengthening along the existing direction
leaves the election untouched by construction.

THE THUMB IS NOT TOUCHED. It is step 4 and it is solved LAST, against
the digits this stage creates.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Matrix

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
sys.path.insert(0, str(REPO))

OUT_BLEND = Path(sys.argv[sys.argv.index("--out-blend") + 1])
OUT_JSON = Path(sys.argv[sys.argv.index("--out-json") + 1])
SRC = Path(sys.argv[sys.argv.index("--src") + 1])

from blender_scripts.authoring.lb_correct import c12_arm_structure as c12
from blender_scripts.authoring.lb_correct import c1_tpose

TARGET_TOTAL_MM = {"Index": 77.2, "Middle": 104.6, "Little": 89.2}
TARGET_SPREAD_MM = 57.0
# ABLATION SWITCH. `--spread keep` leaves the MCP row where it is, so
# the cost of the spec's 57.0mm narrowing can be ATTRIBUTED separately
# from the cost of the 4.1 digit lengths. Both land on the same two
# gates and only a run with one of them held can say which.
if "--spread" in sys.argv:
    _v = sys.argv[sys.argv.index("--spread") + 1]
    TARGET_SPREAD_MM = None if _v == "keep" else float(_v)
JOINTS = ("Proximal", "Intermediate", "Distal")

bpy.ops.wm.open_mainfile(filepath=str(SRC))
armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")

report = {"source": str(SRC), "targets_mm": TARGET_TOTAL_MM,
          "target_spread_mm": TARGET_SPREAD_MM, "sides": {}}

before_matrices = {b.name: b.matrix_local.copy() for b in armature.data.bones}

# ---- measure before -------------------------------------------------
bd = armature.data.bones
for side in ("Left", "Right"):
    rec = {"before": {}, "after": {}}
    for d in ("Index", "Middle", "Little", "Thumb"):
        rec["before"][d] = round(
            sum(bd[f"{side}{d}{j}"].length for j in JOINTS) * 1000, 4)
    rec["before"]["mcp_spread_mm"] = round(
        (Vector(bd[side + "IndexProximal"].head_local)
         - Vector(bd[side + "LittleProximal"].head_local)).length * 1000, 4)
    rec["before"]["hand_bone_mm"] = round(bd[side + "Hand"].length * 1000, 4)
    report["sides"][side] = rec

# ---- edit ------------------------------------------------------------
bpy.context.view_layer.objects.active = armature
bpy.ops.object.mode_set(mode="EDIT")
eb = armature.data.edit_bones

for side in ("Left", "Right"):
    rec = report["sides"][side]

    # --- 1. MCP spread. Index and Little roots move along the spread
    #        axis so the row narrows to 57.0mm about the Middle knuckle.
    idx = eb[side + "IndexProximal"]
    lit = eb[side + "LittleProximal"]
    mid = eb[side + "MiddleProximal"]
    spread_vec = Vector(lit.head) - Vector(idx.head)
    cur_spread = spread_vec.length
    delta = 0.0
    if TARGET_SPREAD_MM is not None and cur_spread > 1e-9:
        s_hat = spread_vec / cur_spread
        delta = (TARGET_SPREAD_MM / 1000.0 - cur_spread) / 2.0
        for bone, sign in ((idx, -1.0), (lit, +1.0)):
            shift = s_hat * (delta * sign)
            # SNAPSHOT FIRST. These bones are CONNECTED, so assigning a
            # parent's tail drags its child's head; mutating while
            # walking reads positions that have already moved.
            stack, seen, subtree = [bone], set(), []
            while stack:
                b = stack.pop()
                if b.name in seen:
                    continue
                seen.add(b.name)
                subtree.append((b, Vector(b.head), Vector(b.tail)))
                stack.extend(b.children)
            for b, h, t in subtree:
                b.head = h + shift
                b.tail = t + shift
    rec["mcp_shift_per_side_mm"] = round(abs(delta) * 1000, 4)

    # --- 2. digit lengths, laid along each bone's OWN direction -------
    for d, total_mm in TARGET_TOTAL_MM.items():
        names = [f"{side}{d}{j}" for j in JOINTS]
        # SNAPSHOT EVERY HEAD/TAIL BEFORE MUTATING ANYTHING. The digit
        # bones are CONNECTED: assigning Proximal.tail immediately moves
        # Intermediate.head. Reading each bone's direction inside the
        # write loop therefore read a head that had already been dragged
        # and a tail that had not, which skewed the direction and CURLED
        # the finger. Measured: every digit was straight (root-to-tip /
        # bone-sum = 1.000) and the first version left Middle at 0.500
        # -- folded almost in half. The renders did not make that
        # obvious; the measurement did.
        snap = [(n, Vector(eb[n].head), Vector(eb[n].tail)) for n in names]
        cur = [(t - h).length for _, h, t in snap]
        cur_total = sum(cur)
        if cur_total <= 1e-9:
            continue
        fracs = [c / cur_total for c in cur]
        dirs = [(t - h).normalized() for _, h, t in snap]
        head = snap[0][1]
        for (n, _, _), f, direction in zip(snap, fracs, dirs):
            b = eb[n]
            b.head = head
            b.tail = head + direction * (total_mm / 1000.0 * f)
            head = Vector(b.tail)
        rec.setdefault("segment_fractions", {})[d] = [round(f, 4)
                                                      for f in fracs]

bpy.ops.object.mode_set(mode="OBJECT")

# ---- carry the mesh and every shape key -----------------------------
skin = c12._skin_matrices(armature, before_matrices)
deformed = {}
for obj in bpy.data.objects:
    if obj.type != "MESH":
        continue
    deformed[obj.name] = c1_tpose._deform(obj, armature, skin)
report["deformed"] = deformed

# ---- measure after ---------------------------------------------------
bd = armature.data.bones
for side in ("Left", "Right"):
    rec = report["sides"][side]["after"]
    for d in ("Index", "Middle", "Little", "Thumb"):
        rec[d] = round(sum(bd[f"{side}{d}{j}"].length
                           for j in JOINTS) * 1000, 4)
    rec["mcp_spread_mm"] = round(
        (Vector(bd[side + "IndexProximal"].head_local)
         - Vector(bd[side + "LittleProximal"].head_local)).length * 1000, 4)
    rec["hand_bone_mm"] = round(bd[side + "Hand"].length * 1000, 4)
    rec["digit_over_palm"] = round(rec["Middle"] / rec["hand_bone_mm"], 4)

OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
report["out_blend"] = str(OUT_BLEND)
OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("WROTE", OUT_BLEND)
