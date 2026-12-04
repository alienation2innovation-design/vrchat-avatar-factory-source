"""LB-2R2 WIP RECONSTRUCTION BASELINE — stabilization evidence (bpy).

This is NOT a visual gate and NOT a promotion pack. It exists to prove
one thing: the uncommitted LB-2R2 work-in-progress recovered from the
previous session is ONE COHERENT DETERMINISTIC BASELINE that builds,
welds exactly, passes the structural mesh battery, and renders — so
that AF-RC1 has a fixed, measurable starting candidate.

The head it renders is explicitly NOT approved. `feline-head-2.0.0`
remains a candidate architecture; the last visual read was "still too
flat / box-like". Nothing here changes that.

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_lb2r2_baseline.py [-- --out <dir>]

Produces, in `builds/_review/lb2r2-wip-recovery/baseline/`:

  10_front.png / 10_threequarter.png / 10_profile.png   head views
  11_body_front.png                                     whole avatar
  baseline.json   geometry hash, structural battery, weld proof,
                  determinism replay, anatomy self-checks, Blender build
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from builder.v2 import (  # noqa: E402
    beeruz_assembly,
    feline_anatomy,
    feline_head2,
    mesh_checks,
)

DEFAULT_OUT = (REPO_ROOT / "builds" / "_review" / "lb2r2-wip-recovery"
               / "baseline")
RESOLUTION = 1024
BODY_COLOR = (0.62, 0.62, 0.62, 1.0)


def parse_args() -> Path:
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    out = (Path(extra[extra.index("--out") + 1]).resolve()
           if "--out" in extra else DEFAULT_OUT)
    canonical = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
                 / "data" / "production_base").resolve()
    if canonical == out or canonical in out.parents:
        raise SystemExit("refusing to write into canonical data")
    return out


def geometry_hash(avatar: dict) -> str:
    """Canonical-JSON fingerprint of the geometry only (AF-A0C rule:
    no bpy primitive ordering may enter this)."""
    payload = json.dumps(
        {"verts": [[round(c, 9) for c in v] for v in avatar["verts"]],
         "faces": [list(f) for f in avatar["faces"]]},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def structural_battery(avatar: dict) -> dict:
    verts, faces = avatar["verts"], avatar["faces"]
    weights = avatar["weights"]
    return {
        "verts": len(verts),
        "faces": len(faces),
        "triangles": sum(len(f) - 2 for f in faces),
        "boundary_edges": len(mesh_checks.boundary_edges(faces)),
        "non_manifold_edges": len(mesh_checks.non_manifold_edges(faces)),
        "inconsistent_winding_edges":
            len(mesh_checks.inconsistent_winding_edges(faces)),
        "connected_components":
            mesh_checks.connected_components(len(verts), faces),
        "duplicate_vertex_pairs":
            len(mesh_checks.duplicate_vertex_pairs(verts)),
        "signed_volume": mesh_checks.signed_volume(verts, faces),
        "min_face_area": mesh_checks.min_face_area(verts, faces),
        "topology_hash": mesh_checks.topology_hash(faces),
        "max_weight_influences": max(len(w) for w in weights),
        "max_normalization_error":
            max(abs(sum(w.values()) - 1.0) for w in weights),
    }


def weld_proof(avatar: dict) -> dict:
    """The head's row 0 must BE the frozen interface ring: exactly 54
    vertices SHARED (welded, not stitched), each sitting on the
    interface's own coordinate. The assembly's own `weld_report` is
    the authored proof; this re-derives it independently from the
    final mesh so the driver does not merely echo the builder."""
    interface = avatar["interface"]
    report = beeruz_assembly.weld_report(avatar)
    positions = interface["positions"]
    # the final mesh must contain every interface position exactly
    # once — a stitch would leave a duplicated coincident vertex
    final = {}
    for point in avatar["verts"]:
        final[point] = final.get(point, 0) + 1
    hits, worst_multiplicity = 0, 0
    for point in positions:
        key = tuple(round(c, 6) for c in point)
        count = final.get(key, 0)
        if count:
            hits += 1
        worst_multiplicity = max(worst_multiplicity, count)
    return {
        "interface_ring_vertices": len(interface["ring_ordered"]),
        "expected": feline_head2.MERIDIANS,
        "shared_vertices": report["shared_vertices"],
        "worst_ring_delta_m": report["worst_ring_delta_m"],
        "ring_positions_found_in_final_mesh": hits,
        "worst_ring_position_multiplicity": worst_multiplicity,
        "exact": (report["shared_vertices"] == feline_head2.MERIDIANS
                  and report["worst_ring_delta_m"] == 0.0
                  and hits == feline_head2.MERIDIANS
                  and worst_multiplicity == 1),
    }


def symmetry_proof(avatar: dict) -> dict:
    """Bilateral exactness of the whole assembly. Exactness, not a
    tolerance: the mirror set must be empty."""
    bad = beeruz_assembly.symmetry_violations(avatar)
    return {"asymmetric_vertices": len(bad), "exact": not bad,
            "first": bad[:5]}


# ---- rendering -------------------------------------------------------


def configure_render(scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    # RGBA over a transparent film. Workbench paints a vertical
    # GRADIENT behind the subject, not a flat colour, so a luma
    # threshold cannot separate silhouette from backdrop reliably —
    # measured on the first pack, whose "background" ran from 0.377 at
    # the top of the frame to 0.427 at the bottom. Alpha is exact,
    # needs no assumption about the backdrop, and is unaffected by
    # shading or theme.
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True


def build_object(avatar: dict):
    mesh = bpy.data.meshes.new("lb2r2_baseline")
    mesh.from_pydata([tuple(v) for v in avatar["verts"]], [],
                     [tuple(f) for f in avatar["faces"]])
    mesh.update()
    material = bpy.data.materials.new("baseline")
    material.diffuse_color = BODY_COLOR
    mesh.materials.append(material)
    obj = bpy.data.objects.new("lb2r2_baseline", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def look_at(camera_obj, target: Vector) -> None:
    direction = target - camera_obj.location
    camera_obj.rotation_euler = \
        direction.to_track_quat("-Z", "Y").to_euler()


def orbit(target, direction, distance):
    length = math.sqrt(sum(c * c for c in direction))
    unit = tuple(c / length for c in direction)
    return tuple(target[a] + unit[a] * distance for a in range(3))


# name -> (direction from the subject, distance m, lens mm)
HEAD_VIEWS = {
    "10_front": ((0.0, -1.0, 0.0), 1.05, 60.0),
    "10_threequarter": ((0.72, -0.72, 0.10), 1.05, 60.0),
    "10_profile": ((1.0, 0.0, 0.0), 1.05, 60.0),
}

# the ears dominate this architecture's bounding box; aiming at them
# frames the skull out of shot, so the head views aim at the SKULL
EAR_REGIONS = {"ear_outer", "ear_inner"}
BODY_VIEWS = {
    "11_body_front": ((0.0, -1.0, 0.0), 3.4, 50.0),
}


def render_all(avatar: dict, out: Path) -> list[str]:
    scene = bpy.context.scene
    configure_render(scene)
    scene.world = bpy.data.worlds.new("qa_world")
    scene.world.color = (0.12, 0.12, 0.13)
    build_object(avatar)

    camera_data = bpy.data.cameras.new("BaselineCamera")
    camera_obj = bpy.data.objects.new("BaselineCamera", camera_data)
    bpy.context.collection.objects.link(camera_obj)
    scene.camera = camera_obj

    verts = avatar["verts"]
    regions = avatar["regions"]
    skull = [i for i, name in enumerate(regions)
             if name not in EAR_REGIONS and name != "body"]
    if skull:
        z_lo = min(verts[i][2] for i in skull)
        z_hi = max(verts[i][2] for i in skull)
        head_target = (0.0, 0.0, (z_lo + z_hi) / 2.0)
    else:
        top = max(v[2] for v in verts)
        head_target = (0.0, 0.0, top - 0.14)
    body_target = (0.0, 0.0,
                   (max(v[2] for v in verts)
                    + min(v[2] for v in verts)) / 2.0)

    rendered = []
    for group, target in ((HEAD_VIEWS, head_target),
                          (BODY_VIEWS, body_target)):
        for name, (direction, distance, lens) in group.items():
            camera_data.lens = lens
            camera_obj.location = orbit(target, direction, distance)
            look_at(camera_obj, Vector(target))
            scene.render.filepath = str(out / f"{name}.png")
            bpy.ops.render.render(write_still=True)
            rendered.append(f"{name}.png")
    return rendered


def main() -> None:
    out = parse_args()
    out.mkdir(parents=True, exist_ok=True)

    anatomy_checks = feline_anatomy.validate()
    anatomy_failed = [c for c in anatomy_checks if not c["ok"]]

    avatar = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2)
    replay = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2)
    first, second = geometry_hash(avatar), geometry_hash(replay)

    record = {
        "milestone": "LB-2R2",
        "status": "WIP RECONSTRUCTION BASELINE — NOT VISUALLY APPROVED",
        "not_a_gate": "feline-head-2.0.0 is a CANDIDATE architecture. "
                      "The last human read was 'still too flat / "
                      "box-like'. This pack proves reproducibility "
                      "only; it grants no aesthetic approval and does "
                      "not promote anything.",
        "versions": {
            "anatomy": feline_anatomy.ANATOMY_VERSION,
            "head": feline_head2.FELINE_HEAD2_VERSION,
            "assembly": avatar["version"],
        },
        "blender": bpy.app.version_string,
        "anatomy_self_checks": {
            "total": len(anatomy_checks),
            "failed": len(anatomy_failed),
            "failures": anatomy_failed,
        },
        "geometry_hash": first,
        "determinism": {
            "replay_hash": second,
            "reproducible": first == second,
        },
        "structural": structural_battery(avatar),
        "weld": weld_proof(avatar),
        "counts": avatar["counts"],
        "body_vector_source": "APPROVED body preset (unchanged)",
    }
    record["renders"] = render_all(avatar, out)

    ok = (record["determinism"]["reproducible"]
          and record["anatomy_self_checks"]["failed"] == 0
          and record["structural"]["boundary_edges"] == 0
          and record["structural"]["non_manifold_edges"] == 0
          and record["structural"]["inconsistent_winding_edges"] == 0
          and record["structural"]["connected_components"] == 1
          and record["structural"]["duplicate_vertex_pairs"] == 0
          and record["structural"]["signed_volume"] > 0.0
          and record["structural"]["max_weight_influences"] <= 4
          and record["weld"]["exact"])
    record["baseline_stable"] = bool(ok)

    (out / "baseline.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"baseline_stable": record["baseline_stable"],
                      "geometry_hash": first,
                      "out": str(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
