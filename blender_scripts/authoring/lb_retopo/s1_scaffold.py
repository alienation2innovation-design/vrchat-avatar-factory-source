"""S1 / checkpoint R1 -- the body scaffold.

New topology over the approved surface, built by QuadriFlow through a
DENSITY WARP.

Why a warp. QuadriFlow's only density control is a global face count, so
its quads come out the same size everywhere. On a 1.90 m figure at the
PC budget that is about 11 mm per quad: fine on a thigh, useless on an
eyelid, and actively destructive on a finger 15 mm across. Painting a
density mask is not available to a headless operator.

So the surface is pushed through a smooth bijection of R^3 that INFLATES
the regions that need topology -- face, hands, feet, ears, tail -- is
remeshed while inflated, and is pushed back through the exact inverse.
Each bump is a strictly monotone radial map, so the composition is a
bijection and cannot fold the surface through itself; the quads it
leaves behind are small exactly where the map was stretched. See
``common.RadialBump``.

The remesh runs on a decimated copy because QuadriFlow's field solve
does not need two million triangles to find the flow, but the SHRINKWRAP
at the end runs against the full-resolution proxy, so the finished
scaffold's accuracy is set by the approved surface and not by the
decimation.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import common  # noqa: E402

#: Chosen backwards from the PC budget. S2 adds roughly 6,000 triangles
#: of local density, aperture rims, sockets and cavity, and the eyes,
#: teeth and tongue add about 1,850 more as separate objects; 29,000
#: quads here lands the finished avatar near the 62,000 nominal rather
#: than at the 70,000 ceiling.
DEFAULT_TARGET_QUADS = 29000
DEFAULT_DECIMATE_TRIS = 320000


def heal(obj):
    """Close QuadriFlow's stray holes and weld its stray doubles.

    QuadriFlow is not guaranteed watertight: on this figure it left four
    boundary loops totalling twelve edges (at the collar and in one
    palm) and two coincident vertices. Both are disqualifying for a
    VRChat body -- "no unintended holes", "no duplicate geometry" -- and
    both are trivially closable at this size, so they are closed HERE
    and the count of what was closed is reported rather than the mesh
    quietly arriving clean.
    """
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    boundary = [e for e in bm.edges if e.is_boundary]
    filled = 0
    if boundary:
        result = bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
        filled = len(result.get("faces", []))
    # remove_doubles returns None, so the count comes from find_doubles
    # first -- counting after the repair would count the repair.
    welded = len(bmesh.ops.find_doubles(
        bm, verts=bm.verts[:], dist=1e-5)["targetmap"])
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    still_open = sum(1 for e in bm.edges if e.is_boundary)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return {"boundary_edges_found": len(boundary),
            "faces_created_to_fill": filled,
            "vertices_welded": welded,
            "boundary_edges_remaining": still_open,
            "non_manifold_edges_remaining": non_manifold}


def region_centroid(points, region, name):
    sel = region == common.REGION_ID[name]
    if not sel.any():
        return None
    return points[sel].mean(axis=0)


def build_bumps(points, region, landmarks, job):
    """Where the topology has to go, and how much of it.

    Every centre is a MEASURED region centroid or a measured landmark;
    the gains are the only free parameters and they are reported with
    their consequences (the anisotropy each bump asks the quads to
    absorb) rather than buried.
    """
    # Radii are tighter than the first pass. With radius 0.115 the face
    # bump's tail still doubled the NECK, which came back at a 5.0 mm
    # median edge -- finer than the face needs to be and paid for by a
    # 14.1 mm torso that lost the vest and the belt.
    gains = {
        "face": float(job.get("gain_face", 3.4)),
        "ear": float(job.get("gain_ear", 1.8)),
        "hand": float(job.get("gain_hand", 3.0)),
        "foot": float(job.get("gain_foot", 1.8)),
        "tail": float(job.get("gain_tail", 1.7)),
    }
    bumps, described = [], []

    eye_l = np.array(landmarks["eye_left"]["centre"])
    eye_r = np.array(landmarks["eye_right"]["centre"])
    face_centre = (eye_l + eye_r) / 2.0
    face_centre[1] += 0.030          # a little back from the eye plane
    face_centre[2] -= 0.030          # halfway to the mouth
    bumps.append(common.RadialBump(face_centre, radius=0.085,
                                   gain=gains["face"], support=4.5))
    described.append(("face", bumps[-1]))

    for name in ("ear_left", "ear_right"):
        centre = region_centroid(points, region, name)
        if centre is not None:
            bumps.append(common.RadialBump(centre, radius=0.075,
                                           gain=gains["ear"], support=4.5))
            described.append((name, bumps[-1]))

    for name in ("hand_left", "hand_right"):
        centre = region_centroid(points, region, name)
        if centre is not None:
            bumps.append(common.RadialBump(centre, radius=0.070,
                                           gain=gains["hand"], support=4.5))
            described.append((name, bumps[-1]))

    for name in ("foot_left", "foot_right"):
        centre = region_centroid(points, region, name)
        if centre is not None:
            bumps.append(common.RadialBump(centre, radius=0.085,
                                           gain=gains["foot"], support=4.5))
            described.append((name, bumps[-1]))

    # The tail is a metre long and 30 mm thick; one sphere cannot cover
    # it, so it gets a chain of bumps along its own measured z extent.
    tail = region == common.REGION_ID["tail"]
    if tail.any():
        tz = points[tail][:, 2]
        for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
            level = float(np.quantile(tz, frac))
            near = tail & (np.abs(points[:, 2] - level) < 0.05)
            if near.sum() < 30:
                continue
            bumps.append(common.RadialBump(points[near].mean(axis=0),
                                           radius=0.055, gain=gains["tail"],
                                           support=4.5))
            described.append((f"tail_{int(frac * 100)}", bumps[-1]))

    resolved = common.resolve_bumps(bumps)
    report = {
        "gains": gains,
        "note": "centres are RESOLVED through the bumps applied before "
                "them; see common.resolve_bumps",
        "bumps": [{"name": name, "requested_centre":
                   [round(float(v), 5) for v in raw.centre],
                   **eff.describe()}
                  for (name, raw), eff in zip(described, resolved)],
    }
    return resolved, report


def region_areas(obj, region):
    """Surface area per anatomy region -- the warp's actual effect."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    out = {}
    for face in bm.faces:
        ids = [int(region[v.index]) for v in face.verts]
        key = max(set(ids), key=ids.count)
        out[key] = out.get(key, 0.0) + face.calc_area()
    bm.free()
    return {common.REGIONS[k]: round(v, 6) for k, v in sorted(out.items())}


def decimated_copy(proxy, target_tris):
    mesh = proxy.data.copy()
    mesh.name = "lb_quadriflow_input"
    obj = bpy.data.objects.new("lb_quadriflow_input", mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = proxy.matrix_world.copy()

    current = len(mesh.polygons)
    ratio = min(1.0, target_tris / max(1, current))
    mod = obj.modifiers.new("decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    common.activate(obj)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj, {"input_tris": current, "ratio": round(ratio, 6),
                 "decimated_tris": len(obj.data.polygons)}


def shrinkwrap_onto(obj, target, offset=0.0):
    mod = obj.modifiers.new("shrinkwrap", "SHRINKWRAP")
    mod.target = target
    mod.wrap_method = "NEAREST_SURFACEPOINT"
    mod.offset = offset
    common.activate(obj)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def relax(obj, factor=0.5, iterations=2):
    mod = obj.modifiers.new("smooth", "SMOOTH")
    mod.factor = factor
    mod.iterations = iterations
    common.activate(obj)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def transfer_regions(shell, proxy):
    """Copy the proxy's anatomy tags onto the scaffold by nearest vertex."""
    import mathutils

    src = common.verts_array(proxy)
    region = common.get_int_attribute(proxy, "lb_region")
    matclass = common.get_int_attribute(proxy, "lb_matclass")
    colour = common.get_colour_attribute(proxy, "lb_basecolour")

    tree = mathutils.kdtree.KDTree(len(src))
    for index, point in enumerate(src):
        tree.insert(mathutils.Vector(point), index)
    tree.balance()

    dst = common.verts_array(shell)
    out_region = np.zeros(len(dst), dtype=np.int32)
    out_matclass = np.zeros(len(dst), dtype=np.int32)
    out_colour = np.zeros((len(dst), 3), dtype=np.float64)
    for index, point in enumerate(dst):
        _, near, _ = tree.find(mathutils.Vector(point))
        out_region[index] = region[near]
        out_matclass[index] = matclass[near]
        out_colour[index] = colour[near]
    common.set_int_attribute(shell, "lb_region", out_region)
    common.set_int_attribute(shell, "lb_matclass", out_matclass)
    common.set_colour_attribute(shell, "lb_basecolour", out_colour)
    return out_region


def mesh_health(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    out = {
        "vertices": len(bm.verts),
        "faces": len(bm.faces),
        "quads": quads, "tris": tris, "ngons": ngons,
        "triangles": sum(max(0, len(f.verts) - 2) for f in bm.faces),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        "loose_vertices": sum(1 for v in bm.verts if not v.link_edges),
        "poles_over_5": sum(1 for v in bm.verts if len(v.link_edges) > 5),
        "area_m2": round(sum(f.calc_area() for f in bm.faces), 6),
    }
    edges = [e.calc_length() for e in bm.edges]
    if edges:
        arr = np.array(edges)
        out["edge_length_mm"] = {
            "min": round(float(arr.min() * 1000), 3),
            "p05": round(float(np.percentile(arr, 5) * 1000), 3),
            "median": round(float(np.median(arr) * 1000), 3),
            "p95": round(float(np.percentile(arr, 95) * 1000), 3),
            "max": round(float(arr.max() * 1000), 3),
        }
    bm.free()
    return out


def region_edge_lengths(obj, region):
    """Median quad edge per anatomy region -- did the warp actually land?"""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    buckets = {}
    for edge in bm.edges:
        a, b = edge.verts[0].index, edge.verts[1].index
        if region[a] != region[b]:
            continue
        buckets.setdefault(int(region[a]), []).append(edge.calc_length())
    bm.free()
    return {common.REGIONS[k]: {
        "edges": len(v),
        "median_mm": round(float(np.median(v) * 1000), 3),
        "p95_mm": round(float(np.percentile(v, 95) * 1000), 3),
    } for k, v in sorted(buckets.items()) if v}


def main():
    import json

    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()
    s0 = json.loads((out_dir / "s0_proxy.json").read_text(encoding="utf-8"))

    common.open_stage(out_dir / "proxy" / "proxy.blend")
    proxy = bpy.data.objects[common.PROXY_OBJECT]
    points = common.verts_array(proxy)
    region = common.get_int_attribute(proxy, "lb_region")

    bumps, bump_report = build_bumps(points, region, s0["landmarks"], job)
    report = {"stage": "s1_scaffold", "warp": bump_report}

    target_tris = int(job.get("decimate_tris", DEFAULT_DECIMATE_TRIS))
    work, decimate_report = decimated_copy(proxy, target_tris)
    report["decimate"] = decimate_report

    # The decimated copy carries its own region tags so the warp can be
    # audited region by region: a bump that fires into empty space shows
    # up here as an expansion ratio of 1.
    work_region = transfer_regions(work, proxy)
    before = region_areas(work, work_region)
    common.set_verts(work, common.warp_forward(common.verts_array(work),
                                               bumps))
    after = region_areas(work, work_region)
    report["warp_effect"] = {
        "what": "surface area per region, before and after the warp. The "
                "areal expansion is the square of the linear density the "
                "region will get out of QuadriFlow, relative to the "
                "whole-figure mean.",
        "regions": {
            name: {"before_m2": before[name], "after_m2": after[name],
                   "expansion": round(after[name] / max(before[name], 1e-9), 3)}
            for name in sorted(before) if name in after},
        "total_before_m2": round(sum(before.values()), 6),
        "total_after_m2": round(sum(after.values()), 6),
    }
    report["warped_bounds"] = common.world_bounds([work])

    target_quads = int(job.get("target_quads", DEFAULT_TARGET_QUADS))
    common.activate(work)
    t0 = time.time()
    bpy.ops.object.quadriflow_remesh(
        mode="FACES", target_faces=target_quads,
        use_mesh_symmetry=True, use_preserve_sharp=False,
        use_preserve_boundary=False, preserve_attributes=False,
        smooth_normals=False, seed=int(job.get("seed", 0)))
    report["quadriflow"] = {
        "target_faces": target_quads,
        "seconds": round(time.time() - t0, 1),
        "result": mesh_health(work),
    }

    # inverse warp, then wrap onto the FULL-resolution approved surface
    common.set_verts(work, common.warp_inverse(common.verts_array(work),
                                               bumps))
    report["unwarped"] = mesh_health(work)

    # Wrap, relax LIGHTLY, wrap again. The first pass relaxed at 0.4 for
    # two iterations, which is enough to push a vertex sitting on the
    # vest through to the body underneath -- and NEAREST_SURFACEPOINT
    # then re-snaps it to the body, not back to the vest.
    shrinkwrap_onto(work, proxy)
    relax(work, factor=0.25, iterations=1)
    shrinkwrap_onto(work, proxy)
    report["heal"] = heal(work)

    work.name = common.SHELL_OBJECT
    work.data.name = common.SHELL_OBJECT
    shell_region = transfer_regions(work, proxy)

    report["scaffold"] = mesh_health(work)
    report["scaffold_bounds"] = common.world_bounds([work])
    report["region_edge_lengths"] = region_edge_lengths(work, shell_region)
    report["region_counts"] = {
        common.REGIONS[r]: int((shell_region == r).sum())
        for r in sorted(common.REGIONS) if (shell_region == r).any()
    }

    proxy.hide_render = True
    blend = out_dir / "stages" / "r1_scaffold.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "s1_scaffold.json", report)
    common.announce({"stage": "s1_scaffold", "ok": True,
                     "blend": blend.as_posix(),
                     "triangles": report["scaffold"]["triangles"]})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
