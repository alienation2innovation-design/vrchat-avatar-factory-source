"""WHERE are the 383 shells? Anatomy, or shredding?

The raw audit reported 383 connected components in one mesh object,
77,212 boundary edges and 39,013 coincident-but-unwelded vertices. Those
numbers have two completely different readings and the difference
decides the rigging plan:

  SEPARABLE PARTS  a figure whose body, robe, jewellery, eyes and teeth
                   are distinct closed shells is NORMAL and useful --
                   each part can be weighted, hidden or swapped.

  SHREDDED SURFACE a single visual surface split into hundreds of
                   unwelded patches is a rigging problem: weights do not
                   interpolate across a seam, so the skin cracks open
                   wherever two patches meet.

You cannot tell them apart from a count. You can tell them apart by
asking where each shell IS and how big it is, so that is what this does:
it measures every component's bounding box, volume-ish extent and
position in the figure, and reports the large ones anatomically.

Read-only. It opens the working copy, measures, and writes JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

MAP_VERSION = "lb-vr1-component-map-0.1.0"


def _weld_probe(obj, distance: float = 1e-6) -> dict:
    """Would merging coincident vertices heal the shell count?

    Runs on a THROWAWAY bmesh. Nothing saved, nothing modified.
    """
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=distance)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    seen, sizes = set(), []
    for vert in bm.verts:
        if vert.index in seen:
            continue
        stack, size = [vert], 0
        seen.add(vert.index)
        while stack:
            current = stack.pop()
            size += 1
            for edge in current.link_edges:
                other = edge.other_vert(current)
                if other is not None and other.index not in seen:
                    seen.add(other.index)
                    stack.append(other)
        sizes.append(size)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    result = {
        "merge_distance_m": distance,
        "vertices_before": before,
        "vertices_after": len(bm.verts),
        "vertices_removed": before - len(bm.verts),
        "components_after": len(sizes),
        "boundary_edges_after": boundary,
        "one_closed_shell_at_1um": len(sizes) == 1 and boundary == 0,
        "note": "a THROWAWAY copy; the saved mesh is untouched",
    }
    bm.free()
    return result


def _seam_probe(obj, distance: float = 1e-6) -> dict:
    """Are the coincident vertices UV seams, or free duplicates?

    This is what decides whether a weld is safe. glTF splits a vertex
    wherever two UVs meet; merging such a split keeps one UV and drags a
    triangle across the atlas.
    """
    from collections import defaultdict

    import numpy as np

    mesh = obj.data
    count = len(mesh.vertices)
    coords = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(count, 3)

    keys = np.round(coords / distance).astype(np.int64)
    groups = defaultdict(list)
    for index in range(count):
        groups[(keys[index, 0], keys[index, 1], keys[index, 2])].append(index)
    multi = {k: v for k, v in groups.items() if len(v) > 1}

    uv_data = mesh.uv_layers.active.data if mesh.uv_layers.active else None
    if uv_data is None:
        return {"measured": False, "why": "no active UV layer"}
    per_vertex = defaultdict(set)
    for loop_index, loop in enumerate(mesh.loops):
        uv = uv_data[loop_index].uv
        per_vertex[loop.vertex_index].add((round(uv.x, 5), round(uv.y, 5)))

    seam_groups = pure_groups = 0
    for members in multi.values():
        uvsets = [frozenset(per_vertex.get(m, ())) for m in members]
        if all(s == uvsets[0] for s in uvsets):
            pure_groups += 1
        else:
            seam_groups += 1
    return {
        "measured": True,
        "coincident_groups": len(multi),
        "uv_seam_groups": seam_groups,
        "pure_duplicate_groups": pure_groups,
        "uv_seam_share_of_groups": round(
            seam_groups / max(1, len(multi)), 5),
    }


def _in_blender(job_path: Path) -> None:
    import bmesh
    import bpy
    import numpy as np

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    work_dir = Path(job["work_dir"])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["glb"])
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    obj = max(meshes, key=lambda o: len(o.data.vertices))
    mesh = obj.data

    count = len(mesh.vertices)
    coords = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(count, 3)
    model = np.array(obj.matrix_world, dtype=np.float64)
    world = coords @ model[:3, :3].T + model[:3, 3]

    lo_z, hi_z = float(world[:, 2].min()), float(world[:, 2].max())
    height = hi_z - lo_z

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()

    # --- walk the shells -------------------------------------------
    label = np.full(count, -1, dtype=np.int32)
    components = []
    for seed in range(count):
        if label[seed] != -1:
            continue
        index = len(components)
        stack = [seed]
        label[seed] = index
        members = []
        while stack:
            current = stack.pop()
            members.append(current)
            for edge in bm.verts[current].link_edges:
                other = edge.other_vert(bm.verts[current]).index
                if label[other] == -1:
                    label[other] = index
                    stack.append(other)
        members = np.array(members, dtype=np.int64)
        pts = world[members]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        components.append({
            "id": index,
            "vertices": int(len(members)),
            "bbox_min": [round(float(v), 5) for v in lo],
            "bbox_max": [round(float(v), 5) for v in hi],
            "size": [round(float(v), 5) for v in (hi - lo)],
            "centre": [round(float(v), 5) for v in (lo + hi) / 2.0],
            "z_frac_lo": round((float(lo[2]) - lo_z) / height, 4),
            "z_frac_hi": round((float(hi[2]) - lo_z) / height, 4),
            "z_frac_centre": round(
                ((float(lo[2]) + float(hi[2])) / 2.0 - lo_z) / height, 4),
            "spans_x_midline": bool(lo[0] < 0.0 < hi[0]),
            "max_extent_m": round(float((hi - lo).max()), 5),
        })

    # --- per-component boundary edges ------------------------------
    boundary_by_component = {}
    for edge in bm.edges:
        if edge.is_boundary:
            index = int(label[edge.verts[0].index])
            boundary_by_component[index] = \
                boundary_by_component.get(index, 0) + 1
    for entry in components:
        entry["boundary_edges"] = boundary_by_component.get(entry["id"], 0)
        entry["closed"] = entry["boundary_edges"] == 0
    bm.free()

    components.sort(key=lambda c: -c["vertices"])

    # --- the question, answered ------------------------------------
    total = sum(c["vertices"] for c in components)
    closed = [c for c in components if c["closed"]]
    tall = [c for c in components
            if (c["z_frac_hi"] - c["z_frac_lo"]) > 0.25]
    summary = {
        "component_count": len(components),
        "total_vertices": total,
        "largest_share": round(components[0]["vertices"] / total, 5),
        "top10_share": round(
            sum(c["vertices"] for c in components[:10]) / total, 5),
        "closed_shells": len(closed),
        "open_shells": len(components) - len(closed),
        "components_spanning_over_quarter_height": len(tall),
        "components_crossing_the_midline": sum(
            1 for c in components if c["spans_x_midline"]),
        "median_max_extent_m": round(float(np.median(
            [c["max_extent_m"] for c in components])), 5),
    }
    # --- the third reading, which the count alone cannot give -------
    #
    # A first pass concluded SHREDDED SURFACE from these numbers alone
    # and was WRONG. Two further measurements settle it, and both are
    # done here so the artifact can never again carry a conclusion its
    # own evidence does not support:
    #
    #   WELD  merge coincident vertices on a throwaway copy and see
    #         whether the shells become one closed shell;
    #   SEAM  ask whether those coincident vertices differ in UV, which
    #         decides whether welding is free or destructive.
    weld = _weld_probe(obj)
    seam = _seam_probe(obj)
    summary["weld_probe"] = weld
    summary["uv_seam_probe"] = seam

    healed = weld.get("one_closed_shell_at_1um")
    all_seams = seam.get("uv_seam_share_of_groups", 0.0) > 0.99
    if healed and all_seams:
        summary["reading"] = (
            "ONE CLOSED MANIFOLD, SPLIT ONLY BY ITS UV ATLAS. The shell "
            "count is an EXPORT ARTEFACT, not a defect: glTF splits a "
            "vertex wherever two UVs meet, and every coincident group "
            "here differs in UV. Merging at one micron yields a single "
            "closed shell with zero boundary edges. DO NOT MERGE: it "
            "would collapse every UV seam and tear the texture. For "
            "skinning, the rule is that coincident seam vertices must "
            "receive IDENTICAL weights -- automatic weights from "
            "position do this naturally; per-vertex manual edits must "
            "be applied to both halves of a seam pair.")
    elif healed:
        summary["reading"] = (
            "ONE CLOSED MANIFOLD once coincident vertices are merged, and "
            "not all of the splits are UV seams -- check the seam probe "
            "before deciding whether a merge is safe.")
    else:
        summary["reading"] = (
            "GENUINELY TORN: merging coincident vertices does NOT produce "
            "a single closed shell, so this is not an export artefact.")

    report = {
        "map_version": MAP_VERSION,
        "what": "where every connected shell of the approved mesh is",
        "object": obj.name,
        "height_m": round(height, 5),
        "summary": summary,
        "largest_40": components[:40],
        "approves": "NOTHING.",
    }
    (work_dir / "component_map.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(glb: Path | str, work_dir: Path | str, *, timeout: int = 1800) -> dict:
    import subprocess
    import tomllib

    config = tomllib.loads(
        (REPO_ROOT / "config" / "factory.toml").read_text(encoding="utf-8"))
    work_dir = Path(work_dir)
    job = {"glb": Path(glb).as_posix(), "work_dir": work_dir.as_posix()}
    job_path = work_dir / "component_map_job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    proc = subprocess.run(
        [config["blender"]["exe"], "--background", "--factory-startup",
         "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
         "--in-blender", "--job", str(job_path)],
        capture_output=True, text=True, timeout=timeout)
    out = work_dir / "component_map.json"
    if proc.returncode or not out.is_file():
        raise RuntimeError(f"component map failed (rc={proc.returncode})\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    argv = (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv
            else sys.argv[1:])
    parser = argparse.ArgumentParser(prog="beeruz_component_map")
    parser.add_argument("--in-blender", action="store_true")
    parser.add_argument("--job")
    parser.add_argument("--glb")
    parser.add_argument("--work")
    args = parser.parse_args(argv)
    if args.in_blender:
        _in_blender(Path(args.job))
        return 0
    print(json.dumps(run(args.glb, args.work)["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
