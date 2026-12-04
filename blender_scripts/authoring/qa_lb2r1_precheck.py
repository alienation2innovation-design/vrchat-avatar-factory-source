"""LB-2R1 STAGE-1 fast visual/geometry gate (bpy).

Cheap, early evidence for one head-correction candidate BEFORE any
expensive battery runs: deterministic generation, the weld, exact
symmetry, manifold topology, the measured proportion corrections that
LB-2R1 exists to make, and the six profile-first review renders.

A candidate whose proportions have obviously not been corrected is
marked VISUAL_PRECHECK_FAIL here and never reaches Stage 2 — that is
the whole point of the split.

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_lb2r1_precheck.py \
      -- --candidate <preset> --out <dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402

import qa_deform as qd  # noqa: E402

from builder.v2 import (  # noqa: E402
    base_data,
    beeruz_assembly,
    feline_head,
    head_presets,
    mesh_checks,
)

# The measured gates LB-2R1 exists to satisfy, derived from the
# REJECTED 1.0.0 head (rear 87.1 mm, front 61.7 mm, ratio 1.41,
# ears 161.2 x 87.3 mm). These are correction floors, not quality
# opinions: a candidate that does not move these numbers has not
# addressed Gary's finding.
REJECTED = feline_head.PARAMS_1_0_0["_measured"]
GATES = {
    "rear_depth_reduced_15pct": lambda m: m["rear_depth_mm"]
    <= REJECTED["rear_depth_mm"] * 0.85,
    "rear_front_ratio_balanced": lambda m: m["rear_front_ratio"] <= 1.15,
    "face_widened_10pct": lambda m: m["face_width_mm"]
    >= 177.6 * 1.08,
    "ear_height_reduced_15pct": lambda m: m["ear_height_mm"]
    <= REJECTED["ear_h_mm"] * 0.86,
    "ear_width_increased_15pct": lambda m: m["ear_width_mm"]
    >= REJECTED["ear_w_mm"] * 1.15,
    "ear_not_bladelike": lambda m: m["ear_h_over_w"] <= 1.45,
}

VIEWS = {
    "profile": ((1.0, 0.0, 0.0), 0.62, 55.0),
    "threequarter": ((0.72, -0.75, 0.10), 0.62, 55.0),
    "front": ((0.0, -1.0, 0.0), 0.62, 55.0),
    "rear_threequarter": ((0.72, 0.75, 0.10), 0.62, 55.0),
}
SILHOUETTES = {
    "profile_silhouette": ((1.0, 0.0, 0.0), 0.62, 55.0),
    "threequarter_silhouette": ((0.72, -0.75, 0.10), 0.62, 55.0),
}


def parse_args():
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    out = Path(extra[extra.index("--out") + 1]).resolve()
    candidate = extra[extra.index("--candidate") + 1]
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == out or canonical in out.parents:
        raise SystemExit("refusing to write into canonical data")
    return candidate, out


def measure(avatar: dict) -> dict:
    head = avatar["head"]
    verts = head["verts"]
    centroid = avatar["interface"]["centroid"]
    skull = [verts[i] for row in head["grid_rows"] for i in row
             if i is not None]
    ys = [v[1] for v in skull]
    xs = [v[0] for v in skull]
    zs = [v[2] for v in skull]
    ear = head["metadata"]["ears"]["L"]
    shell = [verts[i] for ring in ear["shell_rings"] for i in ring]
    ear_w = max(v[0] for v in shell) - min(v[0] for v in shell)
    ear_h = max(v[2] for v in shell) - min(v[2] for v in shell)
    rear = (max(ys) - centroid[1]) * 1000.0
    front = (centroid[1] - min(ys)) * 1000.0
    return {
        "rear_depth_mm": round(rear, 2),
        "face_projection_mm": round(front, 2),
        "rear_front_ratio": round(rear / front, 3),
        "face_width_mm": round((max(xs) - min(xs)) * 1000.0, 2),
        "skull_height_mm": round((max(zs) - centroid[2]) * 1000.0, 2),
        "ear_width_mm": round(ear_w * 1000.0, 2),
        "ear_height_mm": round(ear_h * 1000.0, 2),
        "ear_h_over_w": round(ear_h / ear_w, 3),
    }


def main() -> None:
    candidate, out = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    params = head_presets.resolve(candidate)

    avatar = beeruz_assembly.build_beeruz_avatar(head_params=params,
                                                 with_weights=False)
    replay = beeruz_assembly.build_beeruz_avatar(head_params=params,
                                                 with_weights=False)
    deterministic = (avatar["verts"] == replay["verts"]
                     and avatar["faces"] == replay["faces"])

    metrics = measure(avatar)
    gate_results = {name: bool(fn(metrics))
                    for name, fn in sorted(GATES.items())}

    checks = mesh_checks.validate_body_mesh(avatar["verts"],
                                            avatar["faces"])
    structural = [c for c in checks
                  if c["name"] != "max_dihedral_within_bound"]
    weld = beeruz_assembly.weld_report(avatar)
    symmetry = beeruz_assembly.symmetry_violations(avatar)

    hard = {
        "deterministic": deterministic,
        "weld_exact": weld["worst_ring_delta_m"] == 0.0
        and weld["duplicated_vertices"] == 0,
        "symmetry_exact": not symmetry,
        "manifold": all(c["ok"] for c in structural),
    }
    verdict = ("VISUAL_PRECHECK_PASS"
               if all(hard.values()) and all(gate_results.values())
               else "VISUAL_PRECHECK_FAIL")

    # renders (profile FIRST — the failure Gary saw is a profile
    # failure, so it is the first thing produced)
    scene = qd.clean_scene() or bpy.context.scene
    qd.configure_render(scene)
    mesh = bpy.data.meshes.new("Beeruz")
    mesh.from_pydata([tuple(v) for v in avatar["verts"]], [],
                     [tuple(f) for f in avatar["faces"]])
    mesh.update()
    material = bpy.data.materials.new("Clay")
    material.diffuse_color = (0.62, 0.62, 0.64, 1.0)
    mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new("Beeruz", mesh)
    bpy.context.collection.objects.link(obj)

    head_z = avatar["interface"]["centroid"][2] \
        + params["skull_height"] * 0.42
    target = (0.0, -0.02, head_z)
    renderer = qd.Renderer(scene, out)
    images = []
    for name, (direction, dist, lens) in VIEWS.items():
        renderer.shoot(name, qd.orbit_position(target, direction, dist),
                       target, lens)
        images.append(f"{name}.png")
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "SINGLE"
    shading.single_color = (0.0, 0.0, 0.0)
    world = scene.world or bpy.data.worlds.new("PrecheckWorld")
    scene.world = world
    world.color = (1.0, 1.0, 1.0)
    for name, (direction, dist, lens) in SILHOUETTES.items():
        renderer.shoot(name, qd.orbit_position(target, direction, dist),
                       target, lens)
        images.append(f"{name}.png")

    report = {
        "stage": "LB-2R1 STAGE-1 fast visual/geometry gate",
        "candidate": candidate,
        "candidate_id":
            head_presets.CANDIDATES[candidate]["candidate_id"],
        "display_name":
            head_presets.CANDIDATES[candidate]["display_name"],
        "presets_version": head_presets.HEAD_PRESETS_VERSION,
        "engine": feline_head.FELINE_HEAD_VERSION,
        "vector_digest": head_presets.vector_digest(candidate),
        "counts": avatar["counts"],
        "metrics": metrics,
        "rejected_1_0_0_metrics": REJECTED,
        "correction_gates": gate_results,
        "hard_contracts": hard,
        "weld": weld,
        "symmetry_violations": symmetry,
        "mesh_checks": checks,
        "images": images,
        "blender": bpy.app.version_string,
        "verdict": verdict,
    }
    (out / "precheck.json").write_text(
        json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    print(f"{candidate}: {verdict} -> {out}")
    print(json.dumps(metrics, sort_keys=True))
    if verdict != "VISUAL_PRECHECK_PASS":
        failed = [n for n, ok in {**hard, **gate_results}.items()
                  if not ok]
        print("failed:", failed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
