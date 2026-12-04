"""U0 -- the Unity-ready FBX, and proof of what survived the trip.

Exporting is the easy half. The half that matters is the ROUND TRIP:
the FBX is imported back into an empty scene and measured, so every
claim in the report -- 61 blendshapes, 59 bones, three materials, the
eye bones, the teeth and the tongue -- is read off the artefact Unity
will actually read, not off the file it was made from.

Three export settings are load-bearing for a VRChat humanoid and are
not defaults:

  add_leaf_bones=False        Blender otherwise appends an extra bone
                              at the end of every chain. Unity's
                              humanoid mapper then sees 59 real bones
                              plus a crowd of "_end" bones, and a
                              rigger has to guess which are which.
  bake_space_transform=False  Baking the axis conversion into the mesh
                              rotates the armature's rest pose relative
                              to the skin. The avatar imports looking
                              fine and deforms wrong.
  use_armature_deform_only    False. Pruning bones with no vertex
                              group would drop anything Unity still
                              needs to map or aim.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import mathutils  # noqa: E402

from blender_scripts.authoring.lb_face import shapelib  # noqa: E402
from blender_scripts.authoring.lb_unity import common  # noqa: E402

DELIVERABLE = "lord-beeruz-0.5.0-unity.fbx"

#: See where this is used -- float32 storage, not slack.
EYE_AIM_TOLERANCE_DEG = 0.1

#: Passed to ``export_scene.fbx``. Filtered against the operator's real
#: properties before use, so a Blender that renames one of these fails
#: loudly here instead of silently exporting on a default.
EXPORT_SETTINGS = {
    "use_selection": True,
    "use_visible": False,
    "use_active_collection": False,
    "global_scale": 1.0,
    "apply_unit_scale": True,
    "apply_scale_options": "FBX_SCALE_NONE",
    "use_space_transform": True,
    "bake_space_transform": False,
    "object_types": {"ARMATURE", "MESH"},
    "use_mesh_modifiers": False,
    "mesh_smooth_type": "FACE",
    "use_subsurf": False,
    "use_mesh_edges": False,
    "use_tspace": False,
    "use_triangles": False,
    "use_custom_props": False,
    "add_leaf_bones": False,
    "primary_bone_axis": "Y",
    "secondary_bone_axis": "X",
    "use_armature_deform_only": False,
    "armature_nodetype": "NULL",
    "bake_anim": False,
    "path_mode": "COPY",
    "embed_textures": False,
    "batch_mode": "OFF",
    "axis_forward": "-Z",
    "axis_up": "Y",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extra_rigged_meshes(rig) -> dict:
    """Mesh objects parented to the rig with an Armature modifier that
    the frozen MESH_ORDER does not list: the arm garments."""
    out = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.name in common.MESH_ORDER:
            continue
        if obj.parent is not rig or not any(m.type == "ARMATURE" for m in obj.modifiers):
            continue
        if not obj.name.startswith("Beeruz_Arm"):
            continue
        out[obj.name] = obj
    return out


def survey(objects, rig) -> dict:
    """Everything the round trip has to preserve, as numbers."""
    meshes = {}
    for name, obj in sorted(objects.items()):
        keys = obj.data.shape_keys
        meshes[name] = {
            "vertices": len(obj.data.vertices),
            "triangles": common.triangle_count(obj),
            "materials": [m.name for m in obj.data.materials if m],
            "uv_layers": [uv.name for uv in obj.data.uv_layers],
            "vertex_groups": len(obj.vertex_groups),
            "shape_keys": [b.name for b in keys.key_blocks[1:]]
            if keys else [],
        }
    bones = [b.name for b in rig.data.bones]
    return {
        "meshes": meshes,
        "mesh_count": len(meshes),
        "armature": rig.name,
        "bones": bones,
        "bone_count": len(bones),
        "total_vertices": sum(m["vertices"] for m in meshes.values()),
        "total_triangles": sum(m["triangles"] for m in meshes.values()),
        "materials": sorted({m for x in meshes.values()
                             for m in x["materials"]}),
    }


#: WHAT `content_fingerprint` COVERS, AND WHAT IT DOES NOT. `survey`
#: collects counts, object names, material names, UV LAYER NAMES, shape
#: key NAMES and bone NAMES. There is not one coordinate in it. Two
#: exports with identical content fingerprints can therefore differ in
#: every vertex position, every shape key delta and every bone rest
#: transform, and the determinism check that compares fingerprints would
#: still report `content_identical: true`.
FINGERPRINT_SCOPE = {
    "name": "content_fingerprint",
    "covers": ["mesh and bone COUNTS", "object names", "material names",
               "UV layer NAMES", "shape key NAMES", "bone NAMES",
               "vertex group counts", "triangle and vertex totals"],
    "excludes": ["vertex positions", "shape key deltas",
                 "bone rest transforms", "UV coordinates",
                 "vertex weights", "normals"],
    "is_an_inventory_only": True,
    "warning": "two exports with equal content_fingerprints can differ in "
               "every coordinate; equality here is NOT geometric identity",
    "geometry_is_covered_by": "geometry_digest",
}

#: Coordinates are quantised before they are digested. Two runs that
#: agree to within a nanometre must agree in the digest, or the digest
#: reports float noise as a geometry change and gets ignored. A micron
#: is far below anything this avatar cares about and far above float32
#: FBX storage noise.
GEOMETRY_QUANTUM_M = 1e-6

#: WHAT `geometry_digest` COVERS. Kept SEPARATE from the fingerprint and
#: separately named: collapsing them into one number would lose exactly
#: the distinction these two digests exist to draw.
GEOMETRY_SCOPE = {
    "name": "geometry_digest",
    "covers": ["vertex positions", "shape key deltas",
               "bone rest head, tail and roll"],
    "excludes": ["object names", "material names", "counts alone"],
    "quantum_m": GEOMETRY_QUANTUM_M,
    "is_an_inventory_only": False,
    "warning": "this digest says nothing about NAMES or COUNTS; "
               "content_fingerprint is what covers those",
}


def fingerprint(survey_data: dict) -> str:
    """A digest of the INVENTORY, because an FBX byte hash is not stable.

    Blender stamps a creation time and a document id into every FBX, so
    exporting the same scene twice gives two different files. The byte
    hash is still recorded -- it is what pins the artefact once it
    exists -- but reproducibility is checked against this instead.

    SCOPE: this covers names and counts and NO coordinate at all. See
    `FINGERPRINT_SCOPE`, and use `geometry_digest` for the coordinates.
    """
    canonical = json.dumps(survey_data, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _quantised(values):
    """Coordinates as integers, so float noise cannot move the digest."""
    return [int(round(float(v) / GEOMETRY_QUANTUM_M)) for v in values]


def geometry_digest(geometry_data: dict) -> str:
    """A digest of the COORDINATES the inventory fingerprint cannot see.

    Deliberately a SECOND number rather than a wider first one: a caller
    that compares fingerprints is asking "is this the same inventory?",
    and a caller that compares geometry digests is asking "is this the
    same shape?". Those are different questions and one number cannot
    answer both without hiding which one it answered.

    `sort_keys` is not enough on its own -- a dict that differs only in
    INSERTION ORDER digests identically while the values it carries are
    ordered differently, so every sequence here is ordered by the mesh
    or bone name it belongs to before it is serialised.
    """
    canonical = json.dumps(geometry_data, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit_export_report(report) -> list:
    """Complaints about a report whose digests overstate their reach.

    Empty means each digest declares its own scope in the artifact. A
    report that carries a `content_fingerprint` with no scope beside it
    is the exact document this stage used to write, and it fails here.
    """
    problems = []
    if "content_fingerprint" in report:
        scope = report.get("content_fingerprint_scope")
        if not isinstance(scope, dict):
            problems.append(
                "content_fingerprint is reported with no scope beside it, "
                "so an inventory hash reads as a content hash")
        elif not scope.get("is_an_inventory_only"):
            problems.append(
                "content_fingerprint_scope does not say the fingerprint is "
                "an inventory only")
        elif "vertex positions" not in scope.get("excludes", []):
            problems.append(
                "content_fingerprint_scope does not exclude vertex "
                "positions, which the survey it hashes does not contain")
        if "geometry_digest" not in report:
            problems.append(
                "the report carries an inventory fingerprint and no "
                "geometry digest, so nothing in it covers a coordinate")
    if "geometry_digest" in report:
        scope = report.get("geometry_digest_scope")
        if not isinstance(scope, dict):
            problems.append("geometry_digest is reported with no scope")
        elif scope.get("name") == report.get("content_fingerprint_scope",
                                             {}).get("name"):
            problems.append(
                "the two digests report the same scope name, so the "
                "distinction between them is lost")
    return problems


def geometry_survey(objects, rig) -> dict:
    """Positions, shape deltas and bone rest transforms, quantised.

    Read in a fixed order -- meshes by name, shape keys by name, bones
    by name -- because the digest must not depend on the order Blender
    happens to hand these back.
    """
    meshes = {}
    for name, obj in sorted(objects.items()):
        mesh = obj.data
        points = []
        for vertex in mesh.vertices:
            points.extend(_quantised(vertex.co))
        row = {"points": points}
        keys = mesh.shape_keys
        if keys:
            basis = keys.key_blocks[0]
            deltas = {}
            for block in keys.key_blocks[1:]:
                offsets = []
                for index, point in enumerate(block.data):
                    offsets.extend(_quantised(
                        point.co - basis.data[index].co))
                deltas[block.name] = offsets
            row["shape_deltas"] = {k: deltas[k] for k in sorted(deltas)}
        meshes[name] = row
    bones = {}
    for bone in sorted(rig.data.bones, key=lambda b: b.name):
        # `matrix_local` is the full rest transform: it carries the
        # bone's ORIENTATION, so a rig whose bones sit in the same
        # places but are rolled differently digests differently. A
        # `Bone` has no `.roll` -- that lives on `EditBone`, which only
        # exists in edit mode -- so reading the matrix is both the
        # correct and the only available way to cover roll here.
        flat = [value for row in bone.matrix_local for value in row]
        bones[bone.name] = {
            "head": _quantised(bone.head_local),
            "tail": _quantised(bone.tail_local),
            "matrix_local": _quantised(flat),
            "parent": bone.parent.name if bone.parent else None,
        }
    return {"meshes": meshes, "bones": bones,
            "quantum_m": GEOMETRY_QUANTUM_M}


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    objects = common.open_face()
    rig = bpy.data.objects[common.ARMATURE]
    report = {"stage": "u0_export", "frozen": common.frozen_manifests()}
    # GARMENTS THAT ARE THEIR OWN OBJECTS. The rebuilt arms (2026-09-15)
    # carry the armband and the cuff as separate rigged meshes,
    # parented to the armature and named Beeruz_Arm*; MESH_ORDER is
    # the six-mesh set the head lineage froze and does not know them.
    # They are exported with the rest and named in the report, so an
    # FBX that lost them would say so here rather than in Unity.
    extras = extra_rigged_meshes(rig)
    objects.update(extras)
    report["additional_rigged_meshes"] = sorted(extras)

    source_eye_aim = {}
    for name in ("LeftEye", "RightEye"):
        bone = rig.data.bones.get(name)
        if bone is not None:
            head = mathutils.Vector(rig.matrix_world @ bone.head_local)
            tail = mathutils.Vector(rig.matrix_world @ bone.tail_local)
            source_eye_aim[name] = (tail - head).normalized()

    before = survey(objects, rig)
    report["source"] = before
    report["source_blend"] = common.FACE_BLEND.as_posix()
    report["source_sha256"] = sha256_file(common.FACE_BLEND)

    # --- where the textures actually live ------------------------------
    images = {}
    for image in bpy.data.images:
        if not image.filepath_raw:
            continue
        resolved = Path(bpy.path.abspath(image.filepath_raw))
        images[image.name] = {
            "packed": bool(image.packed_file),
            "path": resolved.as_posix(),
            "exists": resolved.is_file(),
            "sha256": sha256_file(resolved) if resolved.is_file() else None,
        }
    report["source_images"] = images

    # --- the export ------------------------------------------------------
    target = common.refuse_frozen(out_dir / DELIVERABLE)
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in list(objects.values()) + [rig]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rig

    supported = set(
        bpy.ops.export_scene.fbx.get_rna_type().properties.keys())
    unknown = sorted(set(EXPORT_SETTINGS) - supported)
    if unknown:
        raise SystemExit(
            f"this Blender does not accept these FBX export settings, so "
            f"they would have silently fallen back to defaults: {unknown}")
    bpy.ops.export_scene.fbx(filepath=str(target), **EXPORT_SETTINGS)

    if not target.is_file():
        raise SystemExit(f"the exporter wrote nothing to {target}")
    report["export"] = {
        "path": target.as_posix(),
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "settings": {k: (sorted(v) if isinstance(v, set) else v)
                     for k, v in EXPORT_SETTINGS.items()},
        "blender": bpy.app.version_string,
    }

    # --- textures ---------------------------------------------------
    # path_mode="COPY" already puts them in the FBX's own .fbm sidecar,
    # which is where Unity looks. Copying them a SECOND time into a
    # textures/ folder beside it -- which this used to do -- ships 36 MB
    # of duplicates into the project and invites Unity to import two
    # copies of every map. So verify the sidecar instead of adding to
    # it, and check the bytes against the frozen originals rather than
    # trusting the exporter to have copied them faithfully.
    sidecar = target.with_suffix(".fbm")
    frozen_textures = common.source_textures()
    shipped = {}
    for name, origin in sorted(frozen_textures.items()):
        copy = sidecar / name
        shipped[name] = {
            "in_fbm": copy.is_file(),
            "frozen_source": origin.as_posix(),
            "sha256": sha256_file(copy) if copy.is_file() else None,
            "identical_to_frozen": (copy.is_file()
                                    and sha256_file(copy)
                                    == sha256_file(origin)),
        }
    strays = sorted(x.name for x in sidecar.iterdir()
                    if x.name not in frozen_textures) \
        if sidecar.is_dir() else []
    report["textures"] = {
        "sidecar": sidecar.as_posix(),
        "files": shipped,
        "unexpected_files_in_sidecar": strays,
        "all_present_and_identical": bool(shipped) and all(
            v["identical_to_frozen"] for v in shipped.values()),
    }
    if strays:
        report.setdefault("warnings", []).append(
            f"the FBX sidecar carries files that are not approved "
            f"textures: {strays}")

    # --- THE ROUND TRIP -------------------------------------------------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # ignore_leaf_bones MUST be False here. Exporting with
    # add_leaf_bones=False leaves every chain ending on a real bone
    # with no child, and an importer told to ignore leaf bones then
    # deletes exactly those. Read back with it True this reported 46
    # bones instead of 59, and the thirteen it had quietly dropped were
    # both Toes and all eight finger Distals -- the bones Unity's
    # humanoid mapper needs most. The FBX was fine; the measurement was
    # lying.
    bpy.ops.import_scene.fbx(filepath=str(target),
                             automatic_bone_orientation=False,
                             ignore_leaf_bones=False)
    imported_meshes = {o.name: o for o in bpy.data.objects
                       if o.type == "MESH"}
    imported_rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(imported_rigs) != 1:
        raise SystemExit(
            f"expected one armature in the FBX, found {len(imported_rigs)}")
    after = survey(imported_meshes, imported_rigs[0])
    report["round_trip"] = after
    after_geometry = geometry_survey(imported_meshes, imported_rigs[0])

    # --- what changed, if anything ---------------------------------------
    def names(data):
        return {k: set(v["shape_keys"]) for k, v in data["meshes"].items()}

    source_shapes, trip_shapes = names(before), names(after)
    differences = []
    if before["mesh_count"] != after["mesh_count"]:
        differences.append(
            f"mesh count {before['mesh_count']} -> {after['mesh_count']}")
    if before["total_vertices"] != after["total_vertices"]:
        differences.append(f"vertices {before['total_vertices']} -> "
                           f"{after['total_vertices']}")
    if before["total_triangles"] != after["total_triangles"]:
        differences.append(f"triangles {before['total_triangles']} -> "
                           f"{after['total_triangles']}")
    if before["bone_count"] != after["bone_count"]:
        differences.append(
            f"bones {before['bone_count']} -> {after['bone_count']}")
    for mesh, wanted in source_shapes.items():
        got = trip_shapes.get(mesh)
        if got is None:
            differences.append(f"mesh {mesh} did not survive")
            continue
        lost = sorted(wanted - got)
        gained = sorted(got - wanted)
        if lost:
            differences.append(f"{mesh} lost shape keys {lost}")
        if gained:
            differences.append(f"{mesh} gained shape keys {gained}")
    report["round_trip_differences"] = differences
    report["round_trip_clean"] = not differences

    # --- the fifteen visemes, by the name VRChat looks for ---------------
    # Across every imported mesh: VRChat looks for the viseme names on
    # the face mesh, but a name that landed on the wrong object is a
    # finding, not something to hide by only looking at one of them.
    shell_shapes = set()
    for data in after["meshes"].values():
        shell_shapes.update(data["shape_keys"])
    wanted_visemes = [f"vrc.v_{v}" for v in shapelib.VISEME_ORDER]
    report["visemes_in_fbx"] = {
        "expected": wanted_visemes,
        "present": [v for v in wanted_visemes if v in shell_shapes],
        "missing": [v for v in wanted_visemes if v not in shell_shapes],
    }
    report["eye_look_shapes_in_fbx"] = {
        name: name in shell_shapes for name in ("Blink", "LookUp",
                                                "LookDown")}

    # --- scale and reach, in the units Unity will read -------------------
    bounds = common.world_bounds(list(imported_meshes.values()))
    report["imported_bounds"] = bounds
    report["height_m"] = round(float(bounds["height_z_m"]), 6)
    # The eye bones decide where VRChat's Eye Look points, so their
    # AIM has to survive, not just their position. Length does not:
    # exported with add_leaf_bones=False a childless bone has no way to
    # say where its tail is, so the importer picks one and the eye bones
    # come back 171 mm long instead of 22 mm. That is harmless if and
    # only if the direction is unchanged, which is what is measured
    # here rather than assumed.
    def aim(rig_object, bone):
        head = mathutils.Vector(rig_object.matrix_world @ bone.head_local)
        tail = mathutils.Vector(rig_object.matrix_world @ bone.tail_local)
        return (tail - head).normalized()

    eyes = [b for b in imported_rigs[0].data.bones
            if b.name in ("LeftEye", "RightEye")]
    report["eye_bones_in_fbx"] = {}
    for bone in eyes:
        source_bone = source_eye_aim.get(bone.name)
        got = aim(imported_rigs[0], bone)
        drift = None
        if source_bone is not None:
            dot = max(-1.0, min(1.0, float(got.dot(source_bone))))
            drift = round(math.degrees(math.acos(dot)), 4)
        report["eye_bones_in_fbx"][bone.name] = {
            "head": [round(float(v), 6)
                     for v in imported_rigs[0].matrix_world @ bone.head_local],
            "parent": bone.parent.name if bone.parent else None,
            "length_mm": round(float(bone.length) * 1000, 3),
            "aim_world": [round(float(v), 6) for v in got],
            "aim_drift_degrees_vs_frozen": drift,
        }
    # An FBX stores positions as float32, so a direction rebuilt from a
    # head and a tail comes back a fraction of a thousandth of a degree
    # off no matter what. Measured here: 0.0121 and 0.0198 degrees, with
    # the vectors identical to six decimal places. A tenth of a degree
    # is the meaningful bound -- two hundredths of a degree of eye aim
    # is not a thing anyone can see, and a tolerance the container
    # cannot meet would just teach the next reader to ignore this check.
    report["eye_aim_tolerance_degrees"] = EYE_AIM_TOLERANCE_DEG
    report["eye_aim_preserved"] = all(
        (v["aim_drift_degrees_vs_frozen"] or 0.0) < EYE_AIM_TOLERANCE_DEG
        for v in report["eye_bones_in_fbx"].values())
    if not report["eye_aim_preserved"]:
        report["round_trip_differences"].append(
            "an eye bone changed aim through the export")
        report["round_trip_clean"] = False
    if len(eyes) != 2:
        report["round_trip_differences"].append(
            f"expected LeftEye and RightEye in the FBX, found {len(eyes)}")
        report["round_trip_clean"] = False

    # Export a second time and compare, because "deterministic" is a
    # claim that has to be checked rather than asserted.
    second = common.refuse_frozen(out_dir / "_determinism" / DELIVERABLE)
    bpy.ops.wm.open_mainfile(filepath=str(common.FACE_BLEND), load_ui=False)
    again = {name: bpy.data.objects[name] for name in common.MESH_ORDER}
    again_rig = bpy.data.objects[common.ARMATURE]
    again.update(extra_rigged_meshes(again_rig))
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in list(again.values()) + [again_rig]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = again_rig
    bpy.ops.export_scene.fbx(filepath=str(second), **EXPORT_SETTINGS)
    second_hash = sha256_file(second)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(second),
                             automatic_bone_orientation=False,
                             ignore_leaf_bones=False)
    second_meshes = {o.name: o for o in bpy.data.objects
                     if o.type == "MESH"}
    second_rig = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    second_survey = survey(second_meshes, second_rig)
    second_geometry = geometry_survey(second_meshes, second_rig)
    report["determinism"] = {
        "byte_identical": second_hash == report["export"]["sha256"],
        "second_sha256": second_hash,
        "content_identical": fingerprint(second_survey)
        == fingerprint(after),
        # THE INVENTORY MATCHING IS NOT THE GEOMETRY MATCHING. Before
        # this line existed, `content_identical: true` was the whole
        # determinism claim, and it would have stayed true across two
        # exports whose every coordinate differed.
        "geometry_identical": geometry_digest(second_geometry)
        == geometry_digest(after_geometry),
        "second_geometry_digest": geometry_digest(second_geometry),
        "content_identical_covers": FINGERPRINT_SCOPE,
        "geometry_identical_covers": GEOMETRY_SCOPE,
        "note": "an FBX carries a creation timestamp and a document id, "
                "so two exports of one unchanged scene are NOT byte "
                "identical and never will be. What is reproducible is "
                "the content, which is what the fingerprint covers. The "
                "file hash pins THIS artefact once it exists.",
    }
    shutil.rmtree(second.parent, ignore_errors=True)

    report["content_fingerprint"] = fingerprint(after)
    # THE SCOPE TRAVELS WITH THE NUMBER, in the artifact itself, because
    # the fingerprint is what gets quoted and it is an INVENTORY hash.
    report["content_fingerprint_scope"] = FINGERPRINT_SCOPE
    report["geometry_digest"] = geometry_digest(after_geometry)
    report["geometry_digest_scope"] = GEOMETRY_SCOPE
    report["digest_scopes"] = {
        "content_fingerprint": FINGERPRINT_SCOPE,
        "geometry_digest": GEOMETRY_SCOPE,
        "why_two": "they answer different questions. Equal fingerprints "
                   "mean the same inventory of names and counts; equal "
                   "geometry digests mean the same coordinates. One "
                   "number cannot answer both without hiding which one "
                   "it answered.",
    }
    report["why_a_fingerprint"] = (
        "an FBX carries a creation timestamp and a document id, so two "
        "exports of one scene differ byte for byte. The file hash pins "
        "THIS artefact; the fingerprint is what a later export can be "
        "compared against. It covers NAMES AND COUNTS ONLY -- see "
        "content_fingerprint_scope -- and geometry_digest is what covers "
        "the coordinates.")

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "u0_export.json", report)
    common.announce({"stage": "u0_export", "ok": True,
                     "fbx": target.as_posix(),
                     "sha256": report["export"]["sha256"],
                     "content_fingerprint_is_inventory_only": True,
                     "geometry_digest": report["geometry_digest"],
                     "round_trip_clean": report["round_trip_clean"],
                     "differences": report["round_trip_differences"],
                     "bones": after["bone_count"],
                     "triangles": after["total_triangles"]})


if __name__ == "__main__":
    main()
