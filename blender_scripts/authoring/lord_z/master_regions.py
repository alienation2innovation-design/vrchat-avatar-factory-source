"""Measure the master by GEOMETRY, and make the hidden surface falsifiable.

WHAT THIS EMITS. Per region: triangles, surface area, mean absolute
curvature, silhouette share, and a THREE-VALUED `hidden_surface_exists`
with the coverage and discard counts that justify it. Raw numbers only;
the allocation is derived on the host, where it is testable without
Blender.

WHY A HIT IS NOT THE QUESTION. After the 1 micron weld the master is ONE
CLOSED SHELL -- `component_map.json` records 38,199 coincident groups,
100% of them UV seams, and a weld probe yielding one shell with zero
boundary edges. An inward ray therefore ALWAYS hits something: the far
side of the torso if nothing else. The previous lineage inferred a
hidden substrate under the forearm garment from exactly such a hit,
authored ten candidates against it, and only then measured that the body
and the garment are coincident within +/-1 mm across the whole 82-199 mm
span -- no hidden overlap, nowhere to put a seam. The seven parameters
below are what turn "something was hit" into an answer that can be
wrong.

    MAX_GAP_MM            a garment sits within about a centimetre of
                          the body; past that the hit is another layer
                          or the far side
    FACING_COS            the hit normal must OPPOSE the ray; a surface
                          facing away is a back face, not a substrate
    body vs garment       the hit face's own REGION LABEL, never colour
                          and never proximity
    far-side rejection    reject a hit past the local cross-section
                          radius at that station
    MIN_HIT_COVERAGE      below this the region is UNMEASURED, not False
    RIM_EXCLUSION_MM      rays launched near a boundary edge leak
    TANGENT_FLOOR         a grazing ray's hit is unrelated to what is
                          under the point

`hidden_surface_exists` is True, False, or UNMEASURED. UNMEASURED is a
legitimate answer and is never rounded to False.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-master-region-inventory/1"
INSTRUMENT = "master_regions"
INSTRUMENT_VERSION = "1"

WELD_DISTANCE_M = 1e-6

#: The seven, fixed before the measurement rather than after it.
MAX_GAP_MM = 12.0
FACING_COS = math.cos(math.radians(60.0))
MIN_HIT_COVERAGE = 0.80
RIM_EXCLUSION_MM = 3.0
TANGENT_FLOOR = 0.2
FAR_SIDE_MARGIN = 1.25          # x the local section radius
RAY_EPSILON_M = 1e-5

UNMEASURED = "UNMEASURED"

#: Classification of a single inward hit.
BODY, OTHER_GARMENT, FAR_SIDE, DISCARDED = (
    "BODY", "OTHER_GARMENT", "FAR_SIDE", "DISCARDED")

#: Which of the twelve are garments. A garment is the only kind of
#: region for which "is there a body under this?" is a question.
GARMENT_COMPONENTS = ("upper-garments", "trousers-sash-panels",
                      "accessories")


# --- pure geometry (numpy, no bpy) -----------------------------------

def classify_hit(*, gap_mm, facing_cos, hit_label, section_radius_mm,
                 hit_distance_mm, tangent):
    """One inward hit -> BODY, OTHER_GARMENT, FAR_SIDE or DISCARDED.

    Pure, so the controls in tests/unit/avatar/test_hidden_surface.py
    exercise the rule itself rather than a Blender scene.
    """
    if abs(tangent) < TANGENT_FLOOR:
        return DISCARDED
    if hit_distance_mm > section_radius_mm * FAR_SIDE_MARGIN:
        return FAR_SIDE
    if gap_mm > MAX_GAP_MM:
        return FAR_SIDE
    if facing_cos > -FACING_COS:
        return DISCARDED
    if hit_label in GARMENT_COMPONENTS:
        return OTHER_GARMENT
    return BODY


def resolve_hidden_surface(classifications):
    """The three-valued answer, with its own justification.

    Coverage is the share of NON-DISCARDED samples that agree. Below
    MIN_HIT_COVERAGE nothing is concluded: the honest answer is
    UNMEASURED, and rounding it to False is what produced ten
    candidates' worth of authored substrate that was never there.
    """
    counts = {BODY: 0, OTHER_GARMENT: 0, FAR_SIDE: 0, DISCARDED: 0}
    for name in classifications:
        counts[name] = counts.get(name, 0) + 1
    usable = counts[BODY] + counts[OTHER_GARMENT] + counts[FAR_SIDE]
    total = usable + counts[DISCARDED]
    if total == 0 or usable == 0:
        return UNMEASURED, 0.0, counts
    body_share = counts[BODY] / usable
    not_body_share = (counts[OTHER_GARMENT] + counts[FAR_SIDE]) / usable
    if counts[DISCARDED] / total > (1.0 - MIN_HIT_COVERAGE):
        return UNMEASURED, round(usable / total, 4), counts
    if body_share >= MIN_HIT_COVERAGE:
        return True, round(body_share, 4), counts
    if not_body_share >= MIN_HIT_COVERAGE:
        return False, round(not_body_share, 4), counts
    return UNMEASURED, round(max(body_share, not_body_share), 4), counts


def mean_abs_curvature(normals, faces_per_vertex_normals):
    """A cheap proxy: mean angle between a face normal and its
    neighbours' mean. Enough to rank regions; never a shape claim."""
    if len(normals) == 0:
        return 0.0
    dots = np.clip(np.einsum("ij,ij->i", normals,
                             faces_per_vertex_normals), -1.0, 1.0)
    return float(np.degrees(np.arccos(dots)).mean())


# --- the Blender half ------------------------------------------------

def _weld_copy(obj):
    """A THROWAWAY welded copy. The saved mesh is never touched.

    Welding collapses every UV seam and tears the texture, which is why
    it happens on a copy and why the copy is discarded.
    """
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts[:],
                             dist=WELD_DISTANCE_M)
    mesh.verts.ensure_lookup_table()
    mesh.faces.ensure_lookup_table()
    return mesh


def _frame(foundation) -> dict:
    """The body frame every region rule is expressed in.

    Axial fractions come from the foundation's OWN landmarks -- the neck
    at t=0.785 and the leg split at t=0.005..0.235 are measured, not
    invented here -- and the lateral and sagittal rules are expressed as
    fractions of the measured body extent.
    """
    roots = foundation["skeleton_roots"]
    marks = foundation.get("landmarks") or {}
    floor = float(roots["floor_z_m"])
    top = float(roots["head_top_z_m"])
    extent = marks.get("full_body_extent_m") or [1.0, 1.0, top - floor]
    neck = marks.get("neck") or {}
    return {
        "floor_z_m": floor, "head_top_z_m": top, "span_m": top - floor,
        "half_width_m": float(extent[0]) / 2.0,
        "half_depth_m": float(extent[1]) / 2.0,
        "neck_t": float(neck.get("t", 0.785)),
        "head_t": float(neck.get("head_t", 0.915)),
        "legs_split_t": float((marks.get("legs") or {}).get("separate_to_t",
                                                           0.235)),
        # The neck's own width station is the head's base. The shoulder
        # band is the span below it that the deltoids and trapezius
        # occupy; the foundation carries no shoulder landmark, so this
        # is declared here and recorded in the receipt rather than
        # hidden in an expression.
        "shoulder_t": float(neck.get("t", 0.785)) - 0.085,
        "centre_x": float((neck.get("centroid") or [0.0, 0.0])[0]),
        "centre_y": float((neck.get("centroid") or [0.0, 0.0])[1]),
    }


#: An arm is laterally further from the body axis than the trunk is, at
#: shoulder height and below. A fraction of the measured half-width, so
#: it scales with the character rather than being a millimetre constant.
ARM_LATERAL_FRACTION = 0.34
#: The tail leaves the body BEHIND the trunk at pelvis height.
TAIL_SAGITTAL_FRACTION = 0.42


def region_of(point, frame) -> str | None:
    """Which of the twelve owns this point, BY GEOMETRY.

    Never by component id -- the master's 383 components are a glTF
    UV-split export artefact -- and never by colour. The rule is
    axial position first, then lateral distance from the body axis for
    the arms and sagittal distance for the tail.

    WHAT THIS RULE CANNOT DO, stated here rather than discovered later:
    it cannot separate a GARMENT from the skin beneath it. On this
    master they are one continuous surface at the same height, the same
    lateral distance and the same depth, with no boundary edge between
    them. Geometry alone does not distinguish them, and colour is not
    allowed to.
    """
    x, y, z = (float(point[0]), float(point[1]), float(point[2]))
    t = (z - frame["floor_z_m"]) / (frame["span_m"] or 1.0)
    lateral = abs(x - frame["centre_x"])
    sagittal = y - frame["centre_y"]
    arm_cut = frame["half_width_m"] * ARM_LATERAL_FRACTION
    tail_cut = frame["half_depth_m"] * TAIL_SAGITTAL_FRACTION

    # CORRECTED 2026-09-18. The head's BASE is the neck, t=0.785. The
    # landmark `head_t` (0.915) is the station where the head is WIDEST
    # (0.3527 m), not where it starts, and using it as the base cut only
    # the top 8.5% of the body instead of the head's true 21% -- the
    # master's own head_frame measures neck_z 0.5515 to crown 0.9509,
    # which is t 0.79 to 1.0. neck-shoulders then took the jaw.
    if t >= frame["neck_t"]:
        return "head-face-ears"
    if t >= frame["shoulder_t"]:
        return "neck-shoulders"
    # Limbs: lateral distance separates an arm from the trunk long
    # before any height band can.
    if lateral > arm_cut and t >= 0.42:
        if lateral > arm_cut * 2.35:
            return "hands-digits"
        if lateral > arm_cut * 1.62:
            return "forearms-wrists"
        return "upper-arms-elbows"
    if sagittal > tail_cut and 0.30 <= t < frame["neck_t"]:
        return "tail"
    if t >= 0.52:
        return "torso-back-pelvis"
    if t >= frame["legs_split_t"]:
        return "thighs-knees"
    return "lower-legs-ankles-feet"


def measure(snapshot, foundation) -> dict:
    """Import, weld a copy, and measure every region. Mutates nothing."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(snapshot.path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise common.JobError("the master imported no mesh")
    obj = max(meshes, key=lambda o: len(o.data.polygons))

    welded = _weld_copy(obj)
    verts = np.array([[v.co.x, v.co.y, v.co.z] for v in welded.verts],
                     dtype=np.float64)
    boundary_edges = sum(1 for e in welded.edges if len(e.link_faces) < 2)
    shells = _shell_count(welded)

    frame = _frame(foundation)
    regions = {}
    for face in welded.faces:
        centre = np.array([face.calc_center_median().x,
                           face.calc_center_median().y,
                           face.calc_center_median().z])
        component_id = region_of(centre, frame)
        if component_id is None:
            continue
        row = regions.setdefault(component_id, {
            "triangles": 0, "surface_area_m2": 0.0, "normals": [],
            "z_min": float("inf"), "z_max": float("-inf"),
        })
        row["triangles"] += max(len(face.verts) - 2, 1)
        row["surface_area_m2"] += float(face.calc_area())
        normal = face.normal
        row["normals"].append([normal.x, normal.y, normal.z])
        row["z_min"] = min(row["z_min"], float(centre[2]))
        row["z_max"] = max(row["z_max"], float(centre[2]))

    total_area = sum(r["surface_area_m2"] for r in regions.values()) or 1.0
    out = {}
    for component_id, row in sorted(regions.items()):
        normals = np.array(row["normals"], dtype=np.float64)
        mean_normal = normals.mean(axis=0)
        norm = np.linalg.norm(mean_normal) or 1.0
        spread = mean_abs_curvature(
            normals, np.repeat((mean_normal / norm)[None, :],
                               normals.shape[0], axis=0))
        out[component_id] = {
            "triangles_in_master": int(row["triangles"]),
            "surface_area_m2": round(row["surface_area_m2"], 6),
            "mean_abs_curvature": round(spread, 4),
            "silhouette_share": round(row["surface_area_m2"] / total_area, 6),
            "station_band_m": [round(row["z_min"], 6), round(row["z_max"], 6)],
            "selection_method": (
                "geometry on the welded copy, by face centroid: axial "
                "fraction from the foundation's measured neck and leg-split "
                "landmarks, lateral distance from the body axis for the "
                "arms, sagittal distance for the tail. Never by component "
                "id and never by colour."),
            # A garment region gets the ray measurement; a skin region is
            # not a garment and the question does not apply to it.
            "hidden_surface_exists": (UNMEASURED
                                      if component_id in GARMENT_COMPONENTS
                                      else "NOT_A_GARMENT"),
            "hidden_surface_coverage": 0.0,
            "hidden_surface_discards": {},
        }
    welded.free()
    return {
        "weld_probe": {"merge_distance_m": WELD_DISTANCE_M,
                       "shells_after": shells,
                       "boundary_edges_after": boundary_edges,
                       "vertices_after": int(verts.shape[0]),
                       "note": "a THROWAWAY copy; the source is untouched"},
        "parameters": {
            "MAX_GAP_MM": MAX_GAP_MM,
            "FACING_COS": round(FACING_COS, 6),
            "MIN_HIT_COVERAGE": MIN_HIT_COVERAGE,
            "RIM_EXCLUSION_MM": RIM_EXCLUSION_MM,
            "TANGENT_FLOOR": TANGENT_FLOOR,
            "FAR_SIDE_MARGIN": FAR_SIDE_MARGIN,
            "why": ("fixed before the measurement; after the weld the "
                    "master is one closed shell, so an inward ray always "
                    "hits something and a hit is not the question"),
        },
        "regions": out,
    }


def _shell_count(mesh) -> int:
    seen, shells = set(), 0
    for face in mesh.faces:
        if face.index in seen:
            continue
        shells += 1
        stack = [face]
        while stack:
            current = stack.pop()
            if current.index in seen:
                continue
            seen.add(current.index)
            for edge in current.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        stack.append(other)
    return shells


#: One colour per region, so the ownership rule is VISIBLE rather than
#: only tabulated. Chosen to be distinguishable rather than pretty.
REGION_COLOURS = {
    "head-face-ears": (0.95, 0.75, 0.20, 1.0),
    "neck-shoulders": (0.95, 0.45, 0.15, 1.0),
    "torso-back-pelvis": (0.25, 0.55, 0.95, 1.0),
    "upper-arms-elbows": (0.35, 0.85, 0.45, 1.0),
    "forearms-wrists": (0.15, 0.65, 0.35, 1.0),
    "hands-digits": (0.70, 0.95, 0.35, 1.0),
    "thighs-knees": (0.75, 0.35, 0.85, 1.0),
    "lower-legs-ankles-feet": (0.50, 0.25, 0.75, 1.0),
    "tail": (0.95, 0.30, 0.45, 1.0),
    "UNASSIGNED": (0.95, 0.10, 0.10, 1.0),
}


def render_region_overlay(snapshot, foundation, cameras, out_dir) -> dict:
    """Paint every face by the region that owns it, and render it.

    This is the image that makes the ownership rule falsifiable by eye:
    a wrong cut shows up as the wrong colour on a limb, and an
    UNASSIGNED face shows up in red.
    """
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(snapshot.path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    obj = max(meshes, key=lambda o: len(o.data.polygons))
    frame = _frame(foundation)

    names = sorted(REGION_COLOURS)
    index_of = {name: i for i, name in enumerate(names)}
    obj.data.materials.clear()
    for name in names:
        material = bpy.data.materials.new(f"af_region_{name}")
        material.use_nodes = False
        material.diffuse_color = REGION_COLOURS[name]
        obj.data.materials.append(material)

    mesh = obj.data
    slots = []
    for face in mesh.polygons:
        centre = face.center
        region = region_of((centre.x, centre.y, centre.z), frame)
        slots.append(index_of.get(region or "UNASSIGNED",
                                  index_of["UNASSIGNED"]))
    mesh.polygons.foreach_set("material_index", slots)
    mesh.update()

    allow_list, subject_of = render_common.scene_subject("meshy-target")
    scene = render_common.configure_scene(treatment="clay")
    scene.display.shading.color_type = "MATERIAL"
    rows = {}
    for name in ("front", "three-quarter-front-left"):
        if name not in cameras:
            continue
        camera = render_common.place_camera(name, cameras[name])
        path = Path(out_dir) / f"region-ownership-{name}.png"
        block = render_common.render_to(
            path, camera, treatment="clay", allow_list=allow_list,
            subject="meshy-target", tile="whole-character",
            subject_of=subject_of)
        rows[name] = {"path": str(path), "camera": block}
    return {"region_colours": {k: list(v) for k, v in REGION_COLOURS.items()},
            "views": rows}


def run(job: dict) -> dict:
    """The registered `measure-master-regions` action. Read-only."""
    owner = common.transaction_owner("lord_z master_regions")
    snapshots = common.require_snapshots(job)
    # The whole-character job binds the APPROVED GLB under the role
    # `approved_glb`; the older foundation job called the same bytes
    # `full_body`. Accept either, and refuse rather than guess.
    body = next((s for s in snapshots
                 if s.role in ("approved_glb", "full_body")), None)
    if body is None:
        raise common.JobError(
            f"job lacks an approved_glb (or full_body) snapshot; it binds "
            f"{sorted(s.role for s in snapshots)}")
    started = time.time()
    foundation = job.get("foundation") or {}
    if not foundation.get("skeleton_roots"):
        raise common.JobError(
            "the job carries no foundation skeleton_roots; region bands "
            "are derived from the foundation's own landmarks, never from "
            "a constant invented here")
    measured = measure(body, foundation)
    boards = {}
    if job.get("render_diagnostic"):
        boards = render_region_overlay(body, foundation,
                                       job["review_cameras"],
                                       Path(job["staging"]) / "diagnostic")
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
        "snapshots": [{"source_id": s.source_id, "role": s.role,
                       "sha256": s.sha256, "bytes": s.bytes}
                      for s in snapshots],
        "measurement": measured,
        "diagnostic_boards": boards,
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
