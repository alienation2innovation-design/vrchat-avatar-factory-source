"""What the two wrist sockets cost, and what is left for two new hands.

READ-ONLY. Opens each 0.2.1 socket and the pinned hand4-a GLB and reports
triangle counts, so the retopology target is a MEASURED number rather than
an inherited constant.

The PC budget that matters is `PC_BUDGETS["triangles"] = 70000` for the
WHOLE avatar. The sockets already have the old four-digit hands removed,
so the headroom for two new hands is 70000 - (socket triangles), and that
is the number the retopology target has to fit inside -- not the P-8k
constant 7999, which was chosen against a different body.

A GLB's topology numbers are UV ISLANDS until you weld, so the hand is
welded at 1e-5 of its own extent before anything is counted.

    blender -b --factory-startup --python blender_scripts/qa/hand_budget_probe.py -- \
        --socket_left <blend> --socket_right <blend> --glb <hand4a.glb> --out <dir>

Prints BUDGET_PROBE_OK. Blender exits 0 on an uncaught exception, so grep
for the sentinel and never for the exit code.
"""
import json
import os
import sys

import bmesh
import bpy
from mathutils import Matrix


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def tri_count(obj):
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def probe_blend(path, label):
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rows = []
    for o in sorted(meshes, key=lambda x: x.name):
        rows.append({"name": o.name,
                     "vertices": len(o.data.vertices),
                     "triangles": tri_count(o)})
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    return {
        "label": label,
        "path": path,
        "meshes": rows,
        "total_vertices": sum(r["vertices"] for r in rows),
        "total_triangles": sum(r["triangles"] for r in rows),
        "materials": sorted({m.name for o in meshes for m in o.data.materials if m}),
        "bones": (len(arm[0].data.bones) if arm else 0),
        "shape_keys": sum(len(o.data.shape_keys.key_blocks)
                          for o in meshes if o.data.shape_keys),
    }


def probe_glb(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    parts = [o for o in bpy.data.objects if o.type == "MESH"]
    raw_v = sum(len(o.data.vertices) for o in parts)
    raw_t = sum(tri_count(o) for o in parts)
    # ONE SPACE. glTF import leaves a Y-up -> Z-up rotation on the OBJECT,
    # so obj.data.vertices and matrix_world @ co are two different spaces.
    for o in parts:
        o.data.transform(o.matrix_world)
        o.matrix_world = Matrix.Identity(4)
    welded_v, welded_t, boundary, shells = 0, 0, 0, 0
    for o in parts:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                 dist=float(max(o.dimensions)) * 1e-5)
        bm.to_mesh(o.data)
        boundary += sum(1 for e in bm.edges if len(e.link_faces) < 2)
        bm.free()
        welded_v += len(o.data.vertices)
        welded_t += tri_count(o)
    return {
        "path": path,
        "objects": len(parts),
        "raw_vertices": raw_v,
        "raw_triangles": raw_t,
        "welded_vertices": welded_v,
        "welded_triangles": welded_t,
        "welded_boundary_edges": boundary,
        "note": ("raw counts are UV ISLANDS: a glTF cannot share a vertex "
                 "between islands, so the import is split along every seam"),
    }


def main():
    a = args()
    out_dir = a["out"]
    os.makedirs(out_dir, exist_ok=True)
    report = {
        "schema": "af-hand-budget-probe/1",
        "pc_triangle_budget": 70000,
        "sockets": [probe_blend(a["socket_left"], "socket_left"),
                    probe_blend(a["socket_right"], "socket_right")],
    }
    report["hand4a"] = probe_glb(a["glb"])

    # The left socket is the body with the LEFT hand removed; the right
    # socket is the body with the RIGHT hand removed. Neither is the
    # both-off body, so the both-off triangle count is derived:
    # body - (left hand) - (right hand).
    left, right = report["sockets"]
    body_tris = None
    for s in report["sockets"]:
        pass
    # each socket = body_total - that side's hand
    # so both_off = left_socket + right_socket - body_total, and body_total
    # is recovered from either socket plus its own removed hand. Instead of
    # assuming, record the two socket totals and let the caller supply the
    # intact body total if it wants the derived figure.
    report["headroom"] = {
        "socket_left_triangles": left["total_triangles"],
        "socket_right_triangles": right["total_triangles"],
        "rule": ("a socket still carries the OTHER side's old hand, so "
                 "neither socket total is the both-hands-off total"),
    }
    path = os.path.join(out_dir, "budget.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(json.dumps(report["headroom"], indent=2))
    print("hand4a:", json.dumps(report["hand4a"], indent=2))
    print("BUDGET_PROBE_OK", path)


main()
