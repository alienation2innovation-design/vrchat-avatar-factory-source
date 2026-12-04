"""Z-SHOULDER p0 -- inventory + separator candidates.

    blender --background --python p0_inventory.py -- <in.blend> <out.json>

Answers, on THIS mesh, before anything is authored:
  * objects, vertex groups, materials, shape keys, bone list
  * rig landmarks around the shoulder (clavicle, UpperArm, Chest, Neck/Head)
  * SEPARATOR CANDIDATES for garment-vs-skin:
      - materials            (r12 says there is exactly one -- verify)
      - connected components (loose parts: is the armour its own shell?)
      - UV islands
      - vertex-group signature
      - layer depth (a vertex whose inward ray re-enters the mesh is OUTER)
Nothing is mutated. This is a read-only probe.
"""
import json
import sys
from collections import defaultdict

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _argv():
    rest = sys.argv[sys.argv.index("--") + 1:]
    return rest[0], rest[1]


def main():
    src, out_path = _argv()
    bpy.ops.wm.open_mainfile(filepath=src)

    rep = {"source": src, "objects": {}, "armatures": {}}

    for ob in bpy.data.objects:
        if ob.type == "ARMATURE":
            arm = ob.data
            bones = {}
            for b in arm.bones:
                bones[b.name] = {
                    "head": [round(c, 6) for c in b.head_local],
                    "tail": [round(c, 6) for c in b.tail_local],
                    "length_mm": round(b.length * 1000.0, 4),
                    "parent": b.parent.name if b.parent else None,
                    "use_connect": b.use_connect,
                }
            rep["armatures"][ob.name] = {"bone_count": len(bones), "bones": bones}

    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        me = ob.data
        entry = {
            "vertices": len(me.vertices),
            "polygons": len(me.polygons),
            "materials": [m.name if m else None for m in me.materials],
            "vertex_groups": [g.name for g in ob.vertex_groups],
            "shape_keys": ([k.name for k in me.shape_keys.key_blocks]
                           if me.shape_keys else []),
            "uv_layers": [l.name for l in me.uv_layers],
        }

        # --- material assignment histogram (is one material a lie?) ---
        mat_hist = defaultdict(int)
        for p in me.polygons:
            mat_hist[p.material_index] += 1
        entry["polys_per_material_index"] = dict(sorted(mat_hist.items()))

        # --- connected components (loose parts) ---
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        seen = [-1] * len(bm.verts)
        comps = []
        for i, v in enumerate(bm.verts):
            if seen[i] != -1:
                continue
            cid = len(comps)
            stack, n = [v], 0
            seen[i] = cid
            zs, xs = [], []
            while stack:
                cur = stack.pop()
                n += 1
                zs.append(cur.co.z)
                xs.append(cur.co.x)
                for e in cur.link_edges:
                    o = e.other_vert(cur)
                    if seen[o.index] == -1:
                        seen[o.index] = cid
                        stack.append(o)
            comps.append({"id": cid, "verts": n,
                          "z_min": round(min(zs), 5), "z_max": round(max(zs), 5),
                          "x_min": round(min(xs), 5), "x_max": round(max(xs), 5)})
        comps.sort(key=lambda c: -c["verts"])
        entry["connected_components"] = len(comps)
        entry["components_top20"] = comps[:20]
        entry["component_of_vertex_sample"] = None

        # --- UV islands ---
        if me.uv_layers:
            uv = bm.loops.layers.uv.active
            # union-find over loops sharing a uv coordinate within a face corner
            parent = list(range(len(bm.faces)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            bm.faces.ensure_lookup_table()
            for e in bm.edges:
                if len(e.link_faces) != 2:
                    continue
                f1, f2 = e.link_faces
                # same uv on both sides of the edge => same island
                uvs1 = {tuple(round(c, 6) for c in l[uv].uv)
                        for l in f1.loops if l.vert in e.verts}
                uvs2 = {tuple(round(c, 6) for c in l[uv].uv)
                        for l in f2.loops if l.vert in e.verts}
                if uvs1 == uvs2:
                    union(f1.index, f2.index)
            isl = defaultdict(int)
            for f in bm.faces:
                isl[find(f.index)] += 1
            entry["uv_islands"] = len(isl)
            entry["uv_island_sizes_top20"] = sorted(isl.values(), reverse=True)[:20]

        # --- layer depth: cast each vertex inward along -normal, count hits ---
        # A vertex on an OUTER shell (armour over skin) will hit another
        # surface almost immediately; a lone skin vertex will not.
        try:
            bvh = BVHTree.FromBMesh(bm)
            me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
            depth_hist = defaultdict(int)
            near_hits = 0
            probed = 0
            step = max(1, len(me.vertices) // 6000)  # sample for speed
            for vi in range(0, len(me.vertices), step):
                v = me.vertices[vi]
                n = Vector(v.normal)
                if n.length < 1e-9:
                    continue
                n.normalize()
                origin = Vector(v.co) - n * 1e-4
                hit = bvh.ray_cast(origin, -n, 0.25)
                probed += 1
                if hit[0] is not None:
                    d_mm = hit[3] * 1000.0
                    depth_hist[int(min(d_mm, 99) // 5) * 5] += 1
                    if d_mm < 30.0:
                        near_hits += 1
                else:
                    depth_hist[-1] += 1
            entry["inward_ray_probed"] = probed
            entry["inward_ray_hit_within_30mm"] = near_hits
            entry["inward_ray_depth_hist_mm_bucket5"] = dict(sorted(depth_hist.items()))
        except Exception as exc:  # pragma: no cover
            entry["inward_ray_error"] = repr(exc)

        bm.free()
        rep["objects"][ob.name] = entry

    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=2)
    print("P0_OK", out_path)


if __name__ == "__main__":
    main()
