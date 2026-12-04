"""What separates the arm's skin from the thing sitting proud of it.

Productionised from `rescued/p2_materials.py`, extended with the two
separators that script could not see.

    blender --background <file.blend> --python limb_material_probe.py -- \
        --avatar-id lord-beeruz --out materials.json

THE QUESTION THIS EXISTS TO ANSWER. The s = 0.10-0.15 arm stations read
123-133 mm, which the arm spec attributes to an ARMBAND standing off
the skin -- `docs/r14/evidence/z-blender-1/p2_materials.json` records
`r_max = 134.243 mm` against `r_mean = 56.744` in the one material
bucket. If the band is separable, the skin profile can be measured
without it. If it is not, the reference profile has to be built another
way and that limitation has to be STATED rather than hidden.

THREE CANDIDATE SEPARATORS, AND THEIR STATUS.

  material   DEAD. `Beeruz_Body` has exactly one material,
             `LB_Beeruz_Body`, so bucketing by material puts every arm
             vertex in one bucket. That is what the rescued script
             proved and it is why it could go no further.

  connected  Enumerated here for the first time. If the band is a
  component  separate shell it is its own component; if it is welded
             into the skin it is not. `mesh_components()` answers this
             and the driver reports the census either way.

  UV island  Enumerated here for the first time. `Beeruz_Body` has one
             UV layer (`UVMap`), so UV-island connectivity is the most
             promising surviving separator and nothing in this
             repository could see it. `uv_islands()` reports the island
             count, per-island vertex count, per-island bounding box and
             per-island mean radius from the nearest arm bone axis.

**This probe does not classify skin versus armour.** That is Z2's job,
with a classifier. This produces the evidence that says whether an
island-based separator is VIABLE AT ALL. If the arm turns out to be one
island, that is a finding and it kills the option -- it is not a
failure of this probe, and the probe says so rather than straining for
a separation that is not in the data.

Read-only, `bpy`-free maths, framed JSON on stdout, and an exit code
that only ever means "the probe crashed" -- the same four rules as
`limb_shell_probe`, for the same reasons.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion.limb_shell_probe import (  # noqa: E402
    add, dominant_group, dot, framed_json, length, normalized, scale, sub)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

JSON_BEGIN = "LIMB_MATERIAL_JSON_BEGIN"
JSON_END = "LIMB_MATERIAL_JSON_END"

#: UV coordinates are compared at this many decimal places. A UV seam
#: is an EXACT duplication of a coordinate in practice, so this only
#: has to absorb float32 -> float64 widening, not real tolerance.
UV_DECIMALS = 6

#: The recorded outlier this instrument was built to explain, carried
#: so the arithmetic is checkable in the output rather than only in a
#: document. Source: docs/r14/evidence/z-blender-1/p2_materials.json.
RECORDED_ARMBAND_R_MAX_MM = 134.243
RECORDED_ARMBAND_R_MEAN_MM = 56.744


# ---------------------------------------------------------------------
# Union-find, used by both connectivity censuses
# ---------------------------------------------------------------------

class _DisjointSet:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:            # path compression
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        out = {}
        for key in self.parent:
            out.setdefault(self.find(key), []).append(key)
        return out


def _edges(face):
    n = len(face)
    return [(face[i], face[(i + 1) % n]) for i in range(n)]


# ---------------------------------------------------------------------
# Connected components in 3D
# ---------------------------------------------------------------------

def mesh_components(faces, vertex_count=None):
    """Vertex-connectivity components, largest first.

    `faces` is a sequence of tuples of vertex indices. If
    `vertex_count` is given, vertices touched by no face are reported
    as their own singleton components -- loose vertices are part of the
    census, not something to quietly drop.
    """
    ds = _DisjointSet()
    for face in faces:
        first = face[0]
        for v in face:
            ds.union(first, v)
    if vertex_count is not None:
        for v in range(vertex_count):
            ds.find(v)
    groups = [sorted(members) for members in ds.groups().values()]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


# ---------------------------------------------------------------------
# UV islands
# ---------------------------------------------------------------------

def uv_islands(faces, face_uvs, decimals=UV_DECIMALS):
    """Faces grouped into UV islands, largest first.

    `faces[i]` is a tuple of vertex indices; `face_uvs[i]` is the
    parallel tuple of that face's per-corner `(u, v)`.

    TWO FACES ARE IN THE SAME ISLAND when they share a mesh edge AND
    both of that edge's endpoints carry the SAME UV in both faces. That
    is the definition of a UV seam: geometry that is joined in 3D and
    split in the layout. Sharing an edge is not enough -- if it were,
    every seam would be invisible and this function would return the
    connected components it already has from `mesh_components`.

    Returns a list of `{"faces": [...], "vertices": [...]}`.
    """
    if len(faces) != len(face_uvs):
        raise ValueError("faces and face_uvs must be the same length")

    def uv_at(fi, vi):
        face = faces[fi]
        return tuple(round(c, decimals) for c in face_uvs[fi][face.index(vi)])

    by_edge = {}
    for fi, face in enumerate(faces):
        for a, b in _edges(face):
            by_edge.setdefault((min(a, b), max(a, b)), []).append(fi)

    ds = _DisjointSet()
    for fi in range(len(faces)):
        ds.find(fi)
    for (a, b), users in by_edge.items():
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                fi, fj = users[i], users[j]
                if (uv_at(fi, a) == uv_at(fj, a)
                        and uv_at(fi, b) == uv_at(fj, b)):
                    ds.union(fi, fj)

    islands = []
    for members in ds.groups().values():
        member_faces = sorted(members)
        verts = sorted({v for fi in member_faces for v in faces[fi]})
        islands.append({"faces": member_faces, "vertices": verts})
    islands.sort(key=lambda isl: (-len(isl["vertices"]),
                                  isl["vertices"][0] if isl["vertices"]
                                  else -1))
    return islands


def bbox(points, indices):
    """`{min, max, size_mm}` over the named points, in metres and mm."""
    if not indices:
        return None
    xs = [points[i] for i in indices]
    lo = tuple(min(p[k] for p in xs) for k in range(3))
    hi = tuple(max(p[k] for p in xs) for k in range(3))
    return {"min": [round(c, 6) for c in lo],
            "max": [round(c, 6) for c in hi],
            "size_mm": [round((hi[k] - lo[k]) * 1000, 4) for k in range(3)]}


def point_segment_distance(p, a, b):
    """Perpendicular distance from `p` to the SEGMENT `a -> b`.

    Segment, not infinite line: a bone axis stops at its tail, and a
    hand vertex measured against an infinite upper-arm axis reports a
    radius that no part of the arm has.
    """
    ab = sub(b, a)
    denom = dot(ab, ab)
    if denom == 0.0:
        return length(sub(p, a))
    t = max(0.0, min(1.0, dot(sub(p, a), ab) / denom))
    return length(sub(p, add(a, scale(ab, t))))


def nearest_axis_radius(point, axes):
    """`(axis_name, distance_m)` for the closest of `axes`.

    `axes` is a sequence of `(name, head, tail)`.
    """
    best_name, best_d = None, None
    for name, head, tail in axes:
        d = point_segment_distance(point, head, tail)
        if best_d is None or d < best_d:
            best_name, best_d = name, d
    return best_name, best_d


def island_radius_stats(points, indices, axes):
    """Mean/max radius from the nearest bone axis, over one island."""
    if not indices or not axes:
        return None
    radii, owners = [], {}
    for i in indices:
        name, d = nearest_axis_radius(points[i], axes)
        radii.append(d)
        owners[name] = owners.get(name, 0) + 1
    return {"n": len(radii),
            "r_mean_mm": round(sum(radii) / len(radii) * 1000, 3),
            "r_max_mm": round(max(radii) * 1000, 3),
            "r_min_mm": round(min(radii) * 1000, 3),
            "nearest_axis_counts": dict(sorted(owners.items()))}


# ---------------------------------------------------------------------
# The material census, as the rescued script computed it
# ---------------------------------------------------------------------

def material_buckets(points, indices, vertex_materials, material_names,
                     root, tip):
    """Per-material radius statistics over an arm population.

    Shape-compatible with `p2_materials.json`'s `left_arm_by_material`:
    `{n, s_min, s_max, r_max, r_mean}` per material name. `s` is the
    fraction along `root -> tip`; `r` is the perpendicular distance from
    that axis, in mm.

    `vertex_materials[i]` is the set of material indices of the
    polygons using vertex `i` -- a vertex on a material boundary is
    counted in BOTH buckets, exactly as the rescued script did, so the
    bucket totals can legitimately exceed the vertex count.
    """
    u = normalized(sub(tip, root))
    chain = length(sub(tip, root))
    buckets = {}
    for i in indices:
        dv = sub(points[i], root)
        s = dot(dv, u) / chain
        perp = length(sub(dv, scale(u, dot(dv, u)))) * 1000
        for mi in (vertex_materials.get(i) or {-1}):
            key = (material_names[mi] if 0 <= mi < len(material_names)
                   else f"idx{mi}")
            b = buckets.setdefault(key, {"n": 0, "s_min": 9, "s_max": -9,
                                         "r_max": 0, "_r_sum": 0.0})
            b["n"] += 1
            b["s_min"] = min(b["s_min"], round(s, 3))
            b["s_max"] = max(b["s_max"], round(s, 3))
            b["r_max"] = max(b["r_max"], round(perp, 3))
            b["_r_sum"] += perp
    for b in buckets.values():
        b["r_mean"] = round(b.pop("_r_sum") / b["n"], 3)
    return buckets


def separator_verdict(material_count, component_count, island_count):
    """Which separators are viable, as a FACT not a judgement.

    Each is `"dead"` when it produces one bucket -- one bucket cannot
    separate anything -- and `"candidate"` when it produces more than
    one. `"candidate"` says a separation EXISTS, never that it is the
    skin/armour separation; deciding that is Z2's classifier.
    """
    def status(n):
        return "dead" if n <= 1 else "candidate"

    return {
        "material": {"buckets": material_count,
                     "status": status(material_count)},
        "connected_component": {"buckets": component_count,
                                "status": status(component_count)},
        "uv_island": {"buckets": island_count,
                      "status": status(island_count)},
    }


# ---------------------------------------------------------------------
# Blender driver
# ---------------------------------------------------------------------

def _mesh_faces(mesh):                            # pragma: no cover
    return [tuple(p.vertices) for p in mesh.data.polygons]


def _face_uvs(mesh, layer_name=None):             # pragma: no cover
    """Per-corner UVs for every polygon, from ONE named layer."""
    layers = mesh.data.uv_layers
    if not layers:
        return None, None
    layer = layers.get(layer_name) if layer_name else layers.active
    if layer is None:
        raise SystemExit(f"REFUSED: no UV layer named {layer_name!r}")
    out = []
    for poly in mesh.data.polygons:
        out.append(tuple(tuple(layer.data[li].uv)
                         for li in poly.loop_indices))
    return layer.name, out


def measure(mesh, armature, side="Left"):         # pragma: no cover
    bones = armature.data.bones
    points = [tuple(v.co) for v in mesh.data.vertices]
    names = {g.index: g.name for g in mesh.vertex_groups}
    weights = [{names[e.group]: e.weight for e in v.groups
                if e.group in names} for v in mesh.data.vertices]
    materials = [m.name if m else None for m in mesh.data.materials]

    vmat = {}
    for poly in mesh.data.polygons:
        for vi in poly.vertices:
            vmat.setdefault(vi, set()).add(poly.material_index)

    chain_groups = {f"{side}UpperArm", f"{side}LowerArm"}
    arm_idx = [i for i, w in enumerate(weights)
               if dominant_group(w) in chain_groups]
    root = tuple(bones[f"{side}UpperArm"].head_local)
    tip = tuple(bones[f"{side}Hand"].head_local)

    axes = [(name, tuple(bones[name].head_local), tuple(bones[name].tail_local))
            for name in (f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand")
            if name in bones]

    faces = _mesh_faces(mesh)
    uv_layer, face_uvs = _face_uvs(mesh)
    components = mesh_components(faces, len(points))
    islands = uv_islands(faces, face_uvs) if face_uvs else []

    arm_set = set(arm_idx)
    island_rows = []
    for n, island in enumerate(islands):
        verts = island["vertices"]
        on_arm = sorted(arm_set.intersection(verts))
        island_rows.append({
            "island": n,
            "vertices": len(verts),
            "faces": len(island["faces"]),
            "bbox": bbox(points, verts),
            "arm_vertices": len(on_arm),
            "arm_radius": island_radius_stats(points, on_arm, axes),
        })

    return {
        "side_measured": side,
        "materials": materials,
        "uv_layers": [layer.name for layer in mesh.data.uv_layers],
        "uv_layer_used": uv_layer,
        f"{side.lower()}_arm_by_material": material_buckets(
            points, arm_idx, vmat, materials, root, tip),
        "arm_shell_verts": len(arm_idx),
        "connected_components": {
            "count": len(components),
            "sizes": [len(c) for c in components[:32]],
            "arm_vertices_per_component": [
                len(arm_set.intersection(c)) for c in components[:32]],
        },
        "uv_islands": {"count": len(islands), "islands": island_rows[:64]},
        "separators": separator_verdict(
            len([m for m in materials if m is not None]),
            len(components), len(islands)),
        "recorded_reference": {
            "armband_r_max_mm": RECORDED_ARMBAND_R_MAX_MM,
            "armband_r_mean_mm": RECORDED_ARMBAND_R_MEAN_MM,
            "source": "docs/r14/evidence/z-blender-1/p2_materials.json"},
        "body_vertex_groups": sorted(set(names.values())),
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar-id", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--mesh-object", default=None)
    ap.add_argument("--armature", default=None)
    ap.add_argument("--side", default="Left", choices=("Left", "Right"))
    args = ap.parse_args(_probe_argv(argv))

    if bpy is None:
        raise SystemExit("REFUSED: this driver needs Blender; the "
                         "measurement functions import without it")
    if args.src:
        bpy.ops.wm.open_mainfile(filepath=str(args.src), load_ui=False)

    from blender_scripts.authoring.motion.limb_shell_probe import (
        _resolve_armature, _resolve_mesh)
    mesh, how_mesh = _resolve_mesh(args.mesh_object)
    arm, how_arm = _resolve_armature(args.armature)
    rec = measure(mesh, arm, args.side)
    rec.update({
        "probe": "limb_material_probe",
        "avatar_id": args.avatar_id,
        "source": bpy.data.filepath or (str(args.src) if args.src else ""),
        "read": {
            "mesh_object": mesh.name, "mesh_resolved_by": how_mesh,
            "mesh_vertices": len(mesh.data.vertices),
            "mesh_polygons": len(mesh.data.polygons),
            "armature_object": arm.name, "armature_resolved_by": how_arm,
            "bones": len(arm.data.bones)},
    })
    print(framed_json(JSON_BEGIN, JSON_END, rec))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")


def _probe_argv(argv):                            # pragma: no cover
    if argv is not None:
        return argv
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


if __name__ == "__main__":                        # pragma: no cover
    main()
