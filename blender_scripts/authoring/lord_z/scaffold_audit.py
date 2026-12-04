"""Is the candidate head usable as a TOPOLOGY scaffold? Measure, then say.

AUDITS. AUTHORS NOTHING. The candidate is opened read-only, a disposable
head is cut from a copy at the contracted neck seam, everything below is
measured, and the file is never saved.

THE DISTINCTION THIS MODULE EXISTS TO HOLD. Gary's ruling splits the
candidate head in two, and the split has to survive contact with code or
it will quietly collapse back into "we reused the old head":

  THE CANDIDATE OWNS CONNECTIVITY -- facial edge-loop flow, the eye
  aperture/eyelid/socket topology, the lip separation, the internal oral
  cavity interface, the neck and rig landmarks, and the five separate
  functional objects.

  THE CANDIDATE OWNS NO APPEARANCE -- not one exterior vertex position,
  not the facial proportions, not the muzzle silhouette, not the
  neutral-rest expression, not the ear shape, not the ornament geometry,
  not the surface relief, not the textures, not the 62 shape-key values.

  THE APPROVED GLB OWNS EVERY VISIBLE NEUTRAL-REST SURFACE.

So this module reports `derived_topology_from` and `appearance_authority`
as SEPARATE fields, and nothing here ever writes the first into the
second. `MESH_VISUAL_REUSE: REFUSED` is about appearance, and topology
reuse is not appearance reuse -- but only if the two are never conflated,
which is a thing a record can do and a habit cannot.

TWO REFUSALS, both Gary's, both measured rather than judged: refuse if
the facial scaffold lacks coherent deformation loops, and refuse if the
broken ear ornament cannot be removed without damaging the ear base.
Neither refusal falls back to anything -- no decimation, no voxel remesh,
no generic rings.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import quadriflow_diagnosis as diag
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head

RECEIPT_SCHEMA = "af-lord-z-scaffold-audit/1"
INSTRUMENT = "scaffold_audit"
INSTRUMENT_VERSION = "1"

#: The five objects the candidate owns outright and the rebuild carries.
PRESERVED_OBJECTS = retopo_head.PRESERVED_OBJECTS

#: A component smaller than this share of the head is a SHARD, not a
#: region. The ear ornaments were described as loose disconnected chunks;
#: this is what turns that description into a count.
SHARD_FACE_SHARE = 0.02

#: A vertex of valence 4 sits in a quad grid. Deformation wants those;
#: poles are unavoidable and a FIELD of them is not a loop structure.
GRID_VALENCE = 4

#: Coherent enough to deform. Below this the scaffold is refused, because
#: re-authoring positions on top of a triangle soup would produce a face
#: that cannot be weighted afterwards.
MIN_GRID_VALENCE_SHARE = 0.35
MIN_QUAD_SHARE = 0.25

#: Aperture loops are located by PROXIMITY TO THE FUNCTIONAL OBJECT they
#: serve, not by a fraction of a bounding box. The box version filed the
#: real 19-vertex oral opening as "unclassified" and then refused the
#: scaffold for not having one.
APERTURE_MIN_VERTS = 8

#: THE EYES ARE SCULPTED RECESSES, NOT CUT APERTURES. This repository
#: already corrected me on that once -- "head body mesh has zero boundary
#: edges; eyes, teeth and tongue are separate objects in sculpted
#: recesses" -- and I then wrote a gate demanding an eye BOUNDARY LOOP
#: against the premise I had retracted. It duly refused a scaffold whose
#: eye topology is fine.
#:
#: So an eye socket is measured as a RECESS: the head vertices within a
#: radius of the eyeball, and whether they form rings around it.
SOCKET_RADIUS_MULTIPLE = 2.2
MIN_SOCKET_VERTS = 40

#: THE BROKEN ORNAMENT IS NOT SHARDS. The shard measure returned "0
#: shards, nothing to remove, removable_without_damage: true" -- a
#: vacuous pass -- while the wireframe plainly shows ragged frill along
#: both ear perimeters. The ornament is FUSED into the ear and carries no
#: boundary of its own; the head has exactly two boundary loops, the neck
#: cut and the oral opening.
#:
#: What it does carry is self-intersection: 502 pairs in a mesh with zero
#: non-manifold edges and zero degenerate faces. Frill that passes
#: through itself is the measurable signature, and a face that
#: participates in one is ornament rather than ear.
ORNAMENT_MIN_ASPECT = 4.0

#: Below this the LOCATOR is what failed, not the ear. The clay close-up
#: shows flat angular slabs beside the ear; a locator returning single
#: digits across both ears has not found them, and must say so rather
#: than certify a removal it never measured.
ORNAMENT_MIN_EXPECTED = 20
EAR_LATERAL_FRACTION = 0.30


def _bm(obj):
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    mesh.edges.ensure_lookup_table()
    mesh.faces.ensure_lookup_table()
    return mesh


def components(mesh) -> list:
    """Connected face components, largest first, each with its extent."""
    seen, out = set(), []
    for face in mesh.faces:
        if face.index in seen:
            continue
        stack, group = [face], []
        while stack:
            f = stack.pop()
            if f.index in seen:
                continue
            seen.add(f.index)
            group.append(f)
            for edge in f.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        stack.append(other)
        points = np.array([[v.co.x, v.co.y, v.co.z]
                           for f in group for v in f.verts])
        out.append({
            "faces": len(group),
            "face_indices": sorted(f.index for f in group),
            "centroid_m": [round(float(v), 6) for v in points.mean(axis=0)],
            "bounds_min_m": [round(float(v), 6) for v in points.min(axis=0)],
            "bounds_max_m": [round(float(v), 6) for v in points.max(axis=0)],
            "extent_m": [round(float(v), 6)
                         for v in (points.max(axis=0) - points.min(axis=0))],
        })
    out.sort(key=lambda row: -row["faces"])
    return out


def boundary_loops(mesh) -> list:
    """Every ordered boundary loop: an aperture, or a cut edge."""
    edges = [e for e in mesh.edges if len(e.link_faces) < 2]
    adjacency = {}
    for edge in edges:
        a, b = edge.verts
        adjacency.setdefault(a.index, []).append(b.index)
        adjacency.setdefault(b.index, []).append(a.index)
    coords = {v.index: (v.co.x, v.co.y, v.co.z) for v in mesh.verts}
    seen, loops = set(), []
    for start in sorted(adjacency):
        if start in seen:
            continue
        order, cursor, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = next((n for n in adjacency.get(cursor, ())
                        if n != prev and n not in seen), None)
            if nxt is None:
                break
            seen.add(nxt)
            order.append(nxt)
            prev, cursor = cursor, nxt
        if len(order) < 3:
            continue
        points = np.array([coords[i] for i in order])
        closed = start in adjacency.get(order[-1], ())
        perimeter = float(sum(
            np.linalg.norm(points[(i + 1) % len(points)] - points[i])
            for i in range(len(points) if closed else len(points) - 1)))
        loops.append({
            "vertices": len(order),
            "closed": bool(closed),
            "perimeter_mm": round(perimeter * 1000.0, 4),
            "centroid_m": [round(float(v), 6) for v in points.mean(axis=0)],
            "bounds_min_m": [round(float(v), 6) for v in points.min(axis=0)],
            "bounds_max_m": [round(float(v), 6) for v in points.max(axis=0)],
            "vertex_indices": order,
        })
    loops.sort(key=lambda row: -row["perimeter_mm"])
    return loops


def classify_apertures(loops, neck_point, anchors) -> dict:
    """Which boundary loop serves which functional object.

    `anchors` is {name: centroid} for the preserved objects, measured
    from the objects themselves. A loop is named for the anchor it is
    nearest, and the neck cut is named by being nearest the contracted
    seam. Nothing here reads a fraction of a bounding box, because that
    version filed the real oral opening as "unclassified" and then
    refused the scaffold for not having one.
    """
    named = {"neck": None, "mouth": None, "other": []}
    for loop in loops:
        centre = np.array(loop["centroid_m"], dtype=np.float64)
        to_neck = float(np.linalg.norm(centre - np.asarray(neck_point)))
        ranked = sorted(
            ((float(np.linalg.norm(centre - np.asarray(point))), name)
             for name, point in anchors.items()),
            key=lambda row: row[0])
        best = ranked[0] if ranked else (float("inf"), None)
        loop = dict(loop, nearest_object=best[1],
                    nearest_object_mm=round(best[0] * 1000.0, 3),
                    to_neck_seam_mm=round(to_neck * 1000.0, 3))
        if loop["vertices"] < APERTURE_MIN_VERTS:
            named["other"].append(loop)
            continue
        if to_neck < best[0]:
            key = "neck"
        elif best[1] in ("Beeruz_Tongue", "Beeruz_TeethUpper",
                         "Beeruz_TeethLower"):
            key = "mouth"
        else:
            named["other"].append(loop)
            continue
        if named[key] is None or loop["perimeter_mm"] > \
                named[key]["perimeter_mm"]:
            if named[key] is not None:
                named["other"].append(named[key])
            named[key] = loop
        else:
            named["other"].append(loop)
    return named


def eye_sockets(mesh, anchors, radii) -> dict:
    """The eye RECESS, measured as a recess rather than as an aperture.

    Head vertices within `SOCKET_RADIUS_MULTIPLE` of the eyeball radius,
    their valence structure, and how deep the surface sits relative to
    the eyeball centre. A socket that is a coherent ring field around the
    ball is the topology worth keeping; a scatter of triangles is not.
    """
    out = {}
    for name in ("LeftEye", "RightEye"):
        centre = anchors.get(name)
        radius = radii.get(name)
        if centre is None or not radius:
            out[name] = {"status": "ABSENT",
                         "why": "the eyeball object is not in the file"}
            continue
        centre = np.asarray(centre, dtype=np.float64)
        reach = float(radius) * SOCKET_RADIUS_MULTIPLE
        near = [v for v in mesh.verts
                if float(np.linalg.norm(
                    np.array([v.co.x, v.co.y, v.co.z]) - centre)) <= reach]
        valences = [len(v.link_edges) for v in near]
        total = max(1, len(valences))
        points = np.array([[v.co.x, v.co.y, v.co.z] for v in near]) \
            if near else np.zeros((0, 3))
        distances = (np.linalg.norm(points - centre, axis=1)
                     if len(points) else np.zeros(0))
        out[name] = {
            "status": "MEASURED" if len(near) >= MIN_SOCKET_VERTS
                      else "TOO_FEW_VERTICES",
            "eyeball_radius_mm": round(float(radius) * 1000.0, 4),
            "search_radius_mm": round(reach * 1000.0, 4),
            "vertices": len(near),
            "valence_4": sum(1 for v in valences if v == GRID_VALENCE),
            "grid_valence_share": round(
                sum(1 for v in valences if v == GRID_VALENCE) / total, 6),
            "surface_distance_mm": {
                "min": round(float(distances.min()) * 1000.0, 4),
                "mean": round(float(distances.mean()) * 1000.0, 4),
                "max": round(float(distances.max()) * 1000.0, 4),
            } if len(distances) else {},
            "is_a_recess": bool(len(distances)
                                and float(distances.min()) < float(radius)
                                * 1.25),
            "why": ("a socket surface that comes within 1.25 eyeball radii "
                    "is wrapped around the ball rather than passing in "
                    "front of it"),
        }
    return out


def loop_flow(mesh) -> dict:
    """Is this a quad grid a face can deform on, or a triangle soup?"""
    valences = [len(v.link_edges) for v in mesh.verts]
    grid = sum(1 for v in valences if v == GRID_VALENCE)
    quads = sum(1 for f in mesh.faces if len(f.verts) == 4)
    tris = sum(1 for f in mesh.faces if len(f.verts) == 3)
    total_f = max(1, len(mesh.faces))
    total_v = max(1, len(valences))
    return {
        "vertices": len(valences),
        "faces": len(mesh.faces),
        "quads": quads, "triangles": tris,
        "quad_share": round(quads / total_f, 6),
        "valence_4_vertices": grid,
        "grid_valence_share": round(grid / total_v, 6),
        "poles_3": sum(1 for v in valences if v == 3),
        "poles_5_plus": sum(1 for v in valences if v >= 5),
        "max_valence": max(valences) if valences else 0,
    }


def regional_flow(mesh, bounds) -> dict:
    """Loop coherence per facial region, because a mean hides a hole."""
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    span = np.maximum(hi - lo, 1e-9)
    regions = {"brow": [], "cheeks": [], "muzzle": [], "ear-left": [],
               "ear-right": [], "skull": []}
    for vert in mesh.verts:
        t = (np.array([vert.co.x, vert.co.y, vert.co.z]) - lo) / span
        x, y, z = float(t[0]), float(t[1]), float(t[2])
        lateral = abs(x - 0.5)
        if lateral > 0.34 and z > 0.45:
            key = "ear-left" if x > 0.5 else "ear-right"
        elif y < 0.35 and 0.25 < z < 0.62:
            key = "muzzle"
        elif z > 0.62 and y < 0.55:
            key = "brow"
        elif y < 0.55:
            key = "cheeks"
        else:
            key = "skull"
        regions[key].append(len(vert.link_edges))
    out = {}
    for key, valences in sorted(regions.items()):
        total = max(1, len(valences))
        out[key] = {
            "vertices": len(valences),
            "valence_4": sum(1 for v in valences if v == GRID_VALENCE),
            "grid_valence_share": round(
                sum(1 for v in valences if v == GRID_VALENCE) / total, 6),
        }
    return out


def self_intersecting_faces(mesh) -> set:
    """EVERY face in a self-intersecting pair, not a sample of them.

    `census` keeps 20 pairs for the report, which is right for a report
    and starved the ornament measure to 0 and 2 faces against 502 pairs.
    A gate reading a truncated sample reports a reassuring number.
    """
    from mathutils.bvhtree import BVHTree

    try:
        tree = BVHTree.FromBMesh(mesh)
        out = set()
        for a, b in tree.overlap(tree):
            if a != b:
                out.add(a)
                out.add(b)
        return out
    except Exception:
        return set()


def ornament_faces(mesh, bounds, intersecting) -> dict:
    """The broken ornament, as the FUSED FRILL it actually is.

    The first version of this asked whether the ornament was made of
    detached SHARDS, found none, and answered "removable without damage:
    true, there are no shards to remove". A vacuous pass, while the
    wireframe showed ragged frill along both ear perimeters.

    The ornament carries no boundary of its own -- the head has exactly
    two boundary loops, the neck cut and the oral opening -- so it is
    identified by what it does have: faces in the ear region that either
    self-intersect or are long thin slivers. Then the question Gary
    actually asked is answered: if those faces were deleted, does the ear
    BASE stay connected to the skull?
    """
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    span = np.maximum(hi - lo, 1e-9)
    out = {}
    for side, test in (("ear-left", lambda x: x > 0.5 + EAR_LATERAL_FRACTION),
                       ("ear-right", lambda x: x < 0.5 - EAR_LATERAL_FRACTION)):
        region, ornament = [], []
        for face in mesh.faces:
            centre = np.array([face.calc_center_median().x,
                               face.calc_center_median().y,
                               face.calc_center_median().z])
            t = (centre - lo) / span
            if not (test(float(t[0])) and float(t[2]) > 0.45):
                continue
            region.append(face.index)
            verts = [v.co for v in face.verts]
            sides = []
            for i in range(len(verts)):
                sides.append((verts[(i + 1) % len(verts)] - verts[i]).length)
            aspect = (max(sides) / min(sides)) if min(sides) > 0 else 1e9
            if face.index in intersecting or aspect >= ORNAMENT_MIN_ASPECT:
                ornament.append(face.index)
        base = set(region) - set(ornament)
        by_intersection = [i for i in ornament if i in intersecting]
        out[side] = {
            "region_faces": len(region),
            "ornament_faces": len(ornament),
            "ornament_by_self_intersection": len(by_intersection),
            "ornament_by_sliver_aspect": len(ornament) - len(by_intersection),
            "base_faces": len(base),
            "ornament_share": round(len(ornament) / max(1, len(region)), 6),
            "base_stays_connected": _connected(mesh, base),
            "ornament_face_indices": sorted(ornament)[:400],
        }
    fused = [k for k, v in out.items() if not v["base_stays_connected"]]
    found = sum(v["ornament_faces"] for v in out.values()
                if isinstance(v, dict))

    # THE LOCATOR HAS TO ADMIT WHEN IT FOUND NOTHING. Three signatures
    # have been tried against this ear -- detached shards, fused
    # self-intersecting frill, sliver aspect ratio -- and all three
    # returned about zero while the clay close-up shows flat angular
    # slabs beside the ear plainly. They are not shards (one connected
    # component), not self-intersecting (179 such faces in the head and
    # none in the ear region), and not slivers (they are large flat
    # quads).
    #
    # So the honest answer to "can the broken ornament be removed without
    # damaging the ear base" is that this instrument cannot say, because
    # it cannot yet LOCATE the ornament. Reporting
    # removable_without_damage: true off a locator that found nothing
    # would be the third vacuous pass in a row.
    if found < ORNAMENT_MIN_EXPECTED:
        out["removable_without_damage"] = "UNMEASURED"
        out["status"] = "LOCATOR_FOUND_NOTHING"
        out["why"] = (
            f"the locator found {found} ornament faces across both ears. "
            f"Three signatures have been tried -- detached shards, fused "
            f"self-intersecting frill, sliver aspect ratio -- and the clay "
            f"close-up shows flat angular slabs the locator did not find. "
            f"An unlocatable ornament cannot be certified removable.")
    else:
        out["removable_without_damage"] = not fused
        out["status"] = "MEASURED"
        out["why"] = ("the ornament is identified by self-intersection and "
                      "sliver aspect ratio; the test is whether the "
                      "remaining ear base is still one connected surface")
    return out


def _connected(mesh, indices) -> bool:
    """Is this face set one connected piece?"""
    keep = set(indices)
    if not keep:
        return False
    start = next(iter(keep))
    seen, stack = set(), [start]
    while stack:
        index = stack.pop()
        if index in seen:
            continue
        seen.add(index)
        for edge in mesh.faces[index].edges:
            for other in edge.link_faces:
                if other.index in keep and other.index not in seen:
                    stack.append(other.index)
    return len(seen) == len(keep)


def _aperture_row(value):
    """A named aperture, a count of unnamed ones, or None when absent.

    None is a real answer here -- "no mouth aperture was found" is the
    scaffold's most important possible finding, so it must survive the
    report rather than crash it.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if k != "vertex_indices"}
    return {"unclassified_loops": len(value),
            "largest": [{k: v for k, v in row.items()
                         if k != "vertex_indices"} for row in value[:6]]}


def audit_head(obj, *, neck_point, anchors, radii, label="scaffold") -> dict:
    """Everything the scaffold decision rests on."""
    mesh = _bm(obj)
    points = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.verts])
    bounds = (points.min(axis=0).tolist(), points.max(axis=0).tolist())

    comps = components(mesh)
    total_faces = max(1, sum(c["faces"] for c in comps))
    shards = [c for c in comps[1:]
              if c["faces"] / total_faces < SHARD_FACE_SHARE]
    for shard in shards:
        shard["main_face_indices"] = comps[0]["face_indices"]

    loops = boundary_loops(mesh)
    apertures = classify_apertures(loops, neck_point, anchors)
    sockets = eye_sockets(mesh, anchors, radii)
    flow = loop_flow(mesh)
    regions = regional_flow(mesh, bounds)
    census = diag.census(obj, label=label, self_intersect=True)
    intersecting = self_intersecting_faces(mesh)
    ears = ornament_faces(mesh, bounds, intersecting)
    ears["self_intersecting_faces_total"] = len(intersecting)
    mesh.free()
    for shard in shards:
        shard.pop("main_face_indices", None)
    return {
        "label": label,
        "bounds_min_m": [round(float(v), 6) for v in bounds[0]],
        "bounds_max_m": [round(float(v), 6) for v in bounds[1]],
        "components": [{k: v for k, v in c.items()
                        if k != "face_indices"} for c in comps[:12]],
        "component_count": len(comps),
        "shards": [{k: v for k, v in s.items() if k != "face_indices"}
                   for s in shards],
        "shard_face_indices": {str(i): s["face_indices"]
                               for i, s in enumerate(shards)},
        "boundary_loops": [{k: v for k, v in row.items()
                            if k != "vertex_indices"} for row in loops[:16]],
        "boundary_loop_count": len(loops),
        "apertures": {k: _aperture_row(v) for k, v in apertures.items()},
        "eye_sockets": sockets,
        "loop_flow": flow,
        "regional_flow": regions,
        "ear_base": ears,
        "census": census,
    }


def refusals(audit) -> list:
    """Gary's two refusals, measured. Neither falls back to anything."""
    problems = []
    flow = audit["loop_flow"]
    if flow["grid_valence_share"] < MIN_GRID_VALENCE_SHARE:
        problems.append(
            f"the facial scaffold has {flow['grid_valence_share']:.3f} of "
            f"its vertices at valence 4, below {MIN_GRID_VALENCE_SHARE}. "
            f"That is not a loop structure, and re-authoring positions on "
            f"top of it would produce a face nothing can weight")
    if flow["quad_share"] < MIN_QUAD_SHARE:
        problems.append(
            f"the facial scaffold is {flow['quad_share']:.3f} quads, below "
            f"{MIN_QUAD_SHARE}; there are no deformation loops to reuse")
    for name in ("brow", "cheeks", "muzzle"):
        region = audit["regional_flow"].get(name) or {}
        if region.get("vertices", 0) and \
                region["grid_valence_share"] < MIN_GRID_VALENCE_SHARE:
            problems.append(
                f"{name}: {region['grid_valence_share']:.3f} grid valence, "
                f"below {MIN_GRID_VALENCE_SHARE}; the loops do not carry "
                f"across it")
    ears = audit["ear_base"]
    if ears.get("removable_without_damage") == "UNMEASURED":
        problems.append(
            f"the ear-ornament removal question is UNMEASURED: "
            f"{ears.get('why')} This is a refusal because Gary's condition "
            f"is that the ornament must be removable without damaging the "
            f"ear base, and an unlocatable ornament cannot be certified "
            f"either way")
    elif not ears.get("removable_without_damage"):
        broken = [k for k in ("ear-left", "ear-right")
                  if not (ears.get(k) or {}).get("base_stays_connected")]
        problems.append(
            f"the broken ornament cannot be removed without damaging the "
            f"ear base on {broken}: deleting the ornament faces leaves the "
            f"base in more than one piece")
    for side in ("ear-left", "ear-right"):
        row = ears.get(side) or {}
        if row.get("region_faces", 0) == 0:
            problems.append(
                f"{side}: the ear region resolved to no faces, so nothing "
                f"about the ornament was measured")
    if audit["apertures"].get("mouth") is None:
        problems.append(
            "no oral opening loop was found near the tongue or teeth; the "
            "scaffold is being kept for exactly this topology")
    for name, socket in sorted(audit.get("eye_sockets", {}).items()):
        if socket.get("status") != "MEASURED":
            problems.append(
                f"{name}: the eye socket could not be measured "
                f"({socket.get('status')})")
        elif not socket.get("is_a_recess"):
            problems.append(
                f"{name}: the head surface never comes within 1.25 eyeball "
                f"radii, so there is no recess wrapped around the ball -- "
                f"the socket topology this scaffold is being kept for is "
                f"not there")
        elif socket["grid_valence_share"] < MIN_GRID_VALENCE_SHARE:
            problems.append(
                f"{name}: the socket is {socket['grid_valence_share']:.3f} "
                f"grid valence, below {MIN_GRID_VALENCE_SHARE}")
    return problems


# --- diagnostic renders --------------------------------------------------

VIEWS = (
    ("face-front", (0.0, -1.0, 0.0)),
    ("face-three-quarter", (-0.7, -0.72, 0.0)),
    ("profile-left", (1.0, 0.0, 0.0)),
    ("profile-right", (-1.0, 0.0, 0.0)),
)
EAR_VIEWS = (("ear-left", (0.82, -0.4, 0.28)),
             ("ear-right", (-0.82, -0.4, 0.28)))


def render_scaffold(out_dir, obj, *, subject="candidate") -> dict:
    """Close CLAY and WIREFRAME of the scaffold. A wireframe board needs
    a Wireframe MODIFIER; a viewport overlay never reaches an F12 render,
    and this repository has a page of blank boards that learned it."""
    import bpy
    from mathutils import Vector

    points = retopo_head.world_points(obj)
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = Vector([float(v) for v in (lo + hi) / 2.0])
    span = float((hi - lo).max())
    allow, owners = [obj.name], {obj.name: subject}

    rows = {}
    for treatment in ("clay", "wireframe"):
        wire = (render_common.wireframe_modifier(0.0006)
                if treatment == "wireframe" else [])
        render_common.configure_scene(treatment="clay")
        for name, direction in VIEWS + EAR_VIEWS:
            aim = centre
            distance = span * 1.6
            if name.startswith("ear"):
                # The ear tips are the TOP of the head box and well
                # lateral. Aiming at a fraction of the WORLD z put the
                # first pass on the skull side instead.
                left = name.endswith("left")
                aim = Vector((
                    float(hi[0] if left else lo[0]) * 0.72
                    + float(centre.x) * 0.28,
                    float(centre.y),
                    float(lo[2]) + float(hi[2] - lo[2]) * 0.78))
                distance = span * 0.75
            view = Vector([float(v) for v in direction]).normalized()
            camera = render_common.place_camera(
                f"{treatment}-{name}",
                {"position_m": list(aim + view * distance),
                 "look_at_m": list(aim), "focal_mm": 70.0})
            path = Path(out_dir) / f"scaffold-{treatment}-{name}.png"
            rows[f"{name}|{treatment}"] = {
                "path": str(path),
                "camera": render_common.render_to(
                    path, camera, treatment="clay", allow_list=allow,
                    subject=subject, tile="head", subject_of=owners)}
        render_common.drop_modifiers(wire)
    return rows


# --- the stage -----------------------------------------------------------

def run(job: dict) -> dict:
    """The registered `audit-scaffold` action. Authors nothing."""
    import bmesh
    import bpy
    from mathutils import Vector
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z scaffold_audit")
    contract = retopo_head.load_contract(job["repo_root"])
    neck = contract["interfaces"]["neck"]
    reconciled = neck["reconciled_into_candidate_frame"]
    point = np.array(reconciled["centroid_m"], dtype=np.float64)
    normal = np.array(reconciled["normal"], dtype=np.float64)

    candidate_path = Path(job["candidate"]["path"])
    cand_sha, cand_bytes = common.sha256_file(candidate_path)
    if cand_sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {cand_sha}; the job binds "
            f"{job['candidate']['sha256']}")

    started = time.time()
    out_dir = Path(job["staging"]) / "scaffold"
    bpy.ops.wm.open_mainfile(filepath=str(candidate_path), load_ui=False)

    body = next((o for o in bpy.data.objects
                 if o.type == "MESH" and o.name not in PRESERVED_OBJECTS),
                None)
    if body is None:
        raise common.JobError("the candidate has no body mesh")

    preserved = {}
    for name in PRESERVED_OBJECTS:
        obj = bpy.data.objects.get(name)
        if obj is None:
            preserved[name] = {"status": "ABSENT"}
            continue
        pts = retopo_head.world_points(obj)
        preserved[name] = {
            "status": "PRESENT",
            "triangles": retopo_head.triangle_count(obj),
            "vertices": len(obj.data.vertices),
            "centroid_m": [round(float(v), 9) for v in pts.mean(axis=0)],
            "bounds_min_m": [round(float(v), 9) for v in pts.min(axis=0)],
            "bounds_max_m": [round(float(v), 9) for v in pts.max(axis=0)],
            "coordinate_digest": common.hashlib.sha256(
                np.ascontiguousarray(np.round(pts, 9)).tobytes()).hexdigest(),
        }

    # A DISPOSABLE head, cut from a COPY at the contracted seam.
    head = body.copy()
    head.data = body.data.copy()
    head.name = "af_scaffold_head"
    head.data.name = "af_scaffold_head"
    bpy.context.scene.collection.objects.link(head)
    mesh = bmesh.new()
    mesh.from_mesh(head.data)
    bmesh.ops.bisect_plane(
        mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
        plane_co=Vector([float(v) for v in point]),
        plane_no=Vector([float(v) for v in normal]),
        clear_inner=True, clear_outer=False)
    mesh.to_mesh(head.data)
    mesh.free()
    head.data.update()
    body.hide_render = True
    body.hide_viewport = True

    anchors = {name: row["centroid_m"] for name, row in preserved.items()
               if row.get("status") == "PRESENT"}
    radii = {}
    for name in ("LeftEye", "RightEye"):
        row = preserved.get(name) or {}
        if row.get("status") == "PRESENT":
            extent = (np.array(row["bounds_max_m"])
                      - np.array(row["bounds_min_m"]))
            radii[name] = float(extent.max()) / 2.0
    audit = audit_head(head, neck_point=point, anchors=anchors, radii=radii,
                       label="candidate-head-scaffold")
    problems = refusals(audit)
    boards = render_scaffold(out_dir, head)

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        # THE TWO FIELDS THAT MUST NEVER MERGE.
        "derived_topology_from": {
            "path": str(candidate_path), "sha256": cand_sha,
            "bytes": cand_bytes,
            "owns": ("facial edge-loop connectivity, eye aperture / eyelid "
                     "/ socket topology, lip separation topology, the "
                     "internal oral-cavity interface, neck and rig "
                     "landmarks, and the five separate functional objects"),
            "owns_nothing_visible": (
                "not one exterior vertex position, not the facial "
                "proportions, muzzle silhouette, neutral-rest expression, "
                "ear shape, ornament geometry, surface relief, textures or "
                "the 62 shape-key values"),
        },
        "appearance_authority": {
            "note": ("the approved GLB owns every visible neutral-rest "
                     "surface and silhouette; this audit does not open it, "
                     "because it is auditing topology"),
            "gate": "GATE-LB-VR1-VISUAL",
        },
        "contracted_neck_seam": {
            "digest": neck["loop"]["digest"],
            "reconciled_digest": reconciled["digest"],
            "vertex_count": neck["loop"]["vertex_count"],
            "note": ("the seam the REBUILT head must match exactly; the "
                     "scaffold's own cut boundary is not that loop and is "
                     "reported separately below"),
        },
        "preserved_objects": preserved,
        "audit": audit,
        "refusals": problems,
        "verdict": "REFUSED" if problems else "USABLE_AS_TOPOLOGY_SCAFFOLD",
        "boards": boards,
        "authored_geometry": False,
        "wrote_blend": False,
        "mutated_sources": False,
        "seconds": round(time.time() - started, 3),
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
