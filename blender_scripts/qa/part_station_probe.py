"""Where along a generated part does a cut open exactly ONE ring?

WHY. Assembling hand4-a cut the part at the station its own scale fit
called the wrist, and that cut opened THREE contours of 230, 225 and
198 vertices. The previous bridging writer had cut at the same place
and reported `boundary_edges: 1533` -- one number, summed over rings it
never counted -- and bridged into them anyway.

A cut station that opens more than one contour is not a wrist. It is
the plane catching the thumb, or a finger, or a fold, and a connector
derived from it would send the replacement to the wrong opening.

So this sweeps the part's own principal axis and reports, per station,
how many closed contours the cut makes and how big each one is.
Read-only: the geometry is bisected in memory and nothing is saved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _rings(bm):
    border = [e for e in bm.edges if len(e.link_faces) == 1]
    adjacency = {}
    for edge in border:
        for vert in edge.verts:
            adjacency.setdefault(vert.index, []).append(edge)
    rings, seen = [], set()
    for start in border:
        if start.index in seen:
            continue
        vert = start.verts[0]
        ring, edge, cursor = [vert.index], start, vert
        seen.add(start.index)
        while True:
            cursor = edge.other_vert(cursor)
            nxt = [e for e in adjacency.get(cursor.index, [])
                   if e.index not in seen]
            if not nxt:
                break
            ring.append(cursor.index)
            edge = nxt[0]
            seen.add(edge.index)
        rings.append(ring)
    return rings


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Vector

    args = _args()
    glb = Path(args["glb"])
    out_path = Path(args["out"])
    ratio = float(args.get("decimate", 0.15))
    steps = int(args.get("steps", 41))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("the GLB carried no mesh")

    # glTF import leaves a Y-up -> Z-up rotation on the OBJECT. Without
    # baking it in, the point cloud below is world space while the
    # bisect operates on local `obj.data`, and the sweep cuts at an
    # angle to the axis it thinks it is using. The first run of this
    # probe did exactly that and reported four contours mid-palm.
    from mathutils import Matrix
    for obj in meshes:
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                 dist=float(max(obj.dimensions)) * 1e-5)
        bm.to_mesh(obj.data)
        bm.free()
        if ratio < 1.0:
            bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new("probe_decimate", "DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod.name)

    pts = []
    for obj in meshes:
        m = np.asarray(obj.matrix_world)
        v = np.array([tuple(x.co) for x in obj.data.vertices],
                     dtype=np.float64)
        pts.append(v @ m[:3, :3].T + m[:3, 3])
    cloud = np.vstack(pts)
    centre = cloud.mean(axis=0)
    _u, _s, vt = np.linalg.svd(cloud - centre, full_matrices=False)
    axis = vt[0]
    proj = (cloud - centre) @ axis
    rest = vt[1:]
    low = float(np.abs((cloud[proj <= np.percentile(proj, 10)] - centre)
                       @ rest.T).max())
    high = float(np.abs((cloud[proj >= np.percentile(proj, 90)] - centre)
                        @ rest.T).max())
    if low > high:
        axis, proj = -axis, -proj
    lo, hi = float(proj.min()), float(proj.max())

    report = {
        "schema": "af-part-station/1",
        "glb": glb.as_posix(),
        "decimate": ratio,
        "verts": int(len(cloud)),
        "axis_convention": ("+t runs toward the WIDER end, so the "
                            "fingers sit at LOW t and the wrist stump "
                            "at HIGH t"),
        "extent_units": hi - lo,
        "stations": [],
    }

    for step in range(steps):
        t = step / (steps - 1)
        plane = centre + axis * (lo + (hi - lo) * t)
        sizes = []
        for obj in meshes:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7,
                                   plane_co=Vector(plane),
                                   plane_no=Vector(axis),
                                   clear_outer=False, clear_inner=True)
            bm.verts.ensure_lookup_table()
            for ring in _rings(bm):
                verts = [np.asarray(bm.verts[i].co) for i in ring]
                length = sum(
                    float(np.linalg.norm(verts[(k + 1) % len(verts)] - v))
                    for k, v in enumerate(verts))
                sizes.append({"verts": len(ring), "perimeter_units": length})
            bm.free()
        sizes.sort(key=lambda r: r["perimeter_units"], reverse=True)
        report["stations"].append({
            "t": round(t, 4),
            "contours": len(sizes),
            "rings": sizes[:6],
        })
        print("t=%.3f contours=%d %s" % (
            t, len(sizes), [r["verts"] for r in sizes[:6]]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print("<<<PART_STATION_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
