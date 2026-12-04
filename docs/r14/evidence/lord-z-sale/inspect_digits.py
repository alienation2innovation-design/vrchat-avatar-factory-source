import bpy, json, sys, bmesh, math
from collections import defaultdict
from mathutils import Vector
out = sys.argv[sys.argv.index("--") + 1]
body = bpy.data.objects["Beeruz_Body"]; arm = bpy.data.objects["Beeruz_Armature"]
me = body.data; names = {g.index: g.name for g in body.vertex_groups}
R = {}
for side in ("Left", "Right"):
    digits = {}
    for dg in ("Thumb", "Index", "Middle", "Ring", "Little"):
        bones = [f"{side}{dg}{p}" for p in ("Proximal", "Intermediate", "Distal")]
        vs = [v for v in me.vertices if v.groups and max(v.groups, key=lambda g: g.weight).group in [i for i, n in names.items() if n in bones]]
        pts = [v.co for v in vs]
        b0, b2 = arm.data.bones[bones[0]], arm.data.bones[bones[2]]
        axis = (b2.tail_local - b0.head_local)
        L = axis.length
        proj = [ (p - b0.head_local).dot(axis.normalized()) for p in pts] if pts else [0]
        digits[dg] = {"dominant_verts": len(vs), "bone_chain_len_mm": round(L * 1000, 1), "surface_extent_along_axis_mm": [round(min(proj) * 1000, 1), round(max(proj) * 1000, 1)],
                      "chain_head": [round(c, 4) for c in b0.head_local], "chain_tip": [round(c, 4) for c in b2.tail_local]}
    hand = arm.data.bones[f"{side}Hand"]
    # hand region verts: dominant group among Hand + digit groups
    hg = [i for i, n in names.items() if n.startswith(side) and any(t in n for t in ("Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
    hv = [v for v in me.vertices if v.groups and max(v.groups, key=lambda g: g.weight).group in hg]
    hs = {v.index for v in hv}
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    hf = [f for f in bm.faces if all(v.index in hs for v in f.verts)]
    # connected components of the hand-region faces after removing the Hand-bone-dominant (palm) verts -> finger lobes
    palm_g = [i for i, n in names.items() if n == f"{side}Hand"]
    fing = {v.index for v in hv if max(v.groups, key=lambda g: g.weight).group not in palm_g}
    seen = set(); lobes = []
    ff = [f for f in bm.faces if all(v.index in fing for v in f.verts)]
    fi = {f.index for f in ff}
    for f in ff:
        if f.index in seen: continue
        st = [f]; seen.add(f.index); vs = set(); n = 0
        while st:
            x = st.pop(); n += 1
            vs |= {v.index for v in x.verts}
            for e in x.edges:
                for g in e.link_faces:
                    if g.index in fi and g.index not in seen: seen.add(g.index); st.append(g)
        pts = [me.vertices[i].co for i in vs]
        far = max(pts, key=lambda p: (p - hand.head_local).length)
        lobes.append({"faces": n, "far_tip_from_wrist_mm": round((far - hand.head_local).length * 1000, 1)})
    bm.free()
    R[side] = {"hand_bone_head": [round(c, 4) for c in hand.head_local], "digits_by_weight": digits, "hand_region_verts": len(hv), "hand_region_faces": len(hf), "finger_lobes_after_removing_palm_dominant": sorted(lobes, key=lambda a: -a["faces"]), "lobe_count": len(lobes)}
# shape keys that touch hand/wrist
sk = me.shape_keys.key_blocks if me.shape_keys else []
R["body_shape_keys"] = [k.name for k in sk]
open(out, "w", encoding="utf-8").write(json.dumps(R, indent=1))
print("DONE2")
