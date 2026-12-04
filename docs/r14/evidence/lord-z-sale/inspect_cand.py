import bpy, json, sys, hashlib, bmesh
from collections import Counter, defaultdict
out = sys.argv[sys.argv.index("--") + 1]
R = {"objects": [], "armatures": []}
for ob in bpy.data.objects:
    d = {"name": ob.name, "type": ob.type, "parent": ob.parent.name if ob.parent else None, "hide": ob.hide_get() if hasattr(ob, "hide_get") else None}
    if ob.type == "MESH":
        me = ob.data
        d.update(verts=len(me.vertices), faces=len(me.polygons), tris=sum(len(p.vertices) - 2 for p in me.polygons), materials=[m.name if m else None for m in me.materials],
                 modifiers=[(m.type, m.name) for m in ob.modifiers], vgroups=len(ob.vertex_groups),
                 shape_keys=[k.name for k in me.shape_keys.key_blocks] if me.shape_keys else [])
        bm = bmesh.new(); bm.from_mesh(me)
        seen = set(); isl = []
        for f in bm.faces:
            if f.index in seen: continue
            st = [f]; seen.add(f.index); n = 0; vs = set()
            while st:
                x = st.pop(); n += 1
                for v in x.verts: vs.add(v.index)
                for e in x.edges:
                    for g in e.link_faces:
                        if g.index not in seen: seen.add(g.index); st.append(g)
            xs = [me.vertices[i].co for i in vs]
            isl.append({"faces": n, "bbox_min": [round(min(c[k] for c in xs), 4) for k in range(3)], "bbox_max": [round(max(c[k] for c in xs), 4) for k in range(3)]})
        bm.free()
        d["islands"] = len(isl); d["island_list"] = sorted(isl, key=lambda a: -a["faces"])[:12]
        bm2 = bmesh.new(); bm2.from_mesh(me)
        d["boundary_edges"] = sum(1 for e in bm2.edges if len(e.link_faces) == 1); d["nonmanifold_edges"] = sum(1 for e in bm2.edges if len(e.link_faces) > 2); bm2.free()
        if ob.vertex_groups:
            names = {g.index: g.name for g in ob.vertex_groups}
            cnt = Counter(); mx = Counter(); unw = 0
            for v in me.vertices:
                if not v.groups: unw += 1
                for g in v.groups:
                    if g.weight > 0.01: cnt[names[g.group]] += 1
            d["unweighted_verts"] = unw
            d["group_vertex_counts"] = {k: v for k, v in cnt.items() if any(t in k.lower() for t in ("hand", "thumb", "index", "middle", "ring", "little", "pinky", "wrist", "forearm", "lowerarm", "finger"))}
    if ob.type == "ARMATURE":
        a = ob.data
        d["bones"] = len(a.bones)
        R["armatures"].append({"name": ob.name, "bones": {b.name: {"parent": b.parent.name if b.parent else None, "head": [round(c, 4) for c in b.head_local], "tail": [round(c, 4) for c in b.tail_local]} for b in a.bones}})
    R["objects"].append(d)
R["images"] = [(i.name, i.size[:], i.packed_file is not None) for i in bpy.data.images]
R["materials"] = [m.name for m in bpy.data.materials]
R["scene_frame"] = [bpy.context.scene.frame_start, bpy.context.scene.frame_end]
open(out, "w", encoding="utf-8").write(json.dumps(R, indent=1, default=str))
print("INSPECT_DONE", len(R["objects"]))
