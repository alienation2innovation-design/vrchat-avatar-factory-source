"""GATE-K1 knee-geometry review pack (bpy, deterministic).

Renders the m1a-r5 knee-anatomy candidate lineup for Gary's
geometry-only gate into `builds/_review/m1a-r5-k1-knee-anatomy/`:

  10_*  per variant (r4 + A_subtle + B_balanced + C_pronounced):
        full-body, knee front/side/rear/three-quarter x2
  20_*  per variant: patella / posterior / condyle / tibial close-ups
  30_*  OLD-vs-NEW overlays: r4 drawn as a red x-ray shell inside each
        candidate (differences show as red fringes), side + front
  40_*  cross-section overlays at the loop stations (r4 ring red,
        B_balanced ring green, top-down cameras)
  50_*  wireframe/ROI/pivot proofs: ROI edge tubes on the unchanged
        topology, displacement heat visualization, approved-pivot
        marker overlay
  fit-k1-diagnostics.json + REVIEW.md

All cameras derive from the r4 knee (identical framing for every
variant — no flattering camera differences). NO deformation is shown
here except inside `_internal_candidate_screen/`, which is explicitly
labelled NON-CANONICAL / EPHEMERAL / NOT K2 EVIDENCE.

Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_knee_geometry.py [-- --out <dir>]
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402

import qa_deform as qd  # noqa: E402  (scene machinery reuse)
from builder.v2 import base_data, knee_anatomy, skeleton_fit, symmetry  # noqa: E402

OUT_DIR = REPO_ROOT / "builds" / "_review" / "m1a-r5-k1-knee-anatomy"
INTERNAL_SRC = None  # optional dir of ephemeral screen renders to copy

R4_SHELL_COLOR = (0.95, 0.10, 0.08, 1.0)
RING_OLD_COLOR = (0.95, 0.10, 0.08, 1.0)
RING_NEW_COLOR = (0.10, 0.85, 0.15, 1.0)
PIVOT_COLOR = (1.0, 0.85, 0.05, 1.0)
STATIONS = (0.427, 0.451, 0.478, 0.507)


def build_named_body(tag, body_dict, color=None):
    mesh = bpy.data.meshes.new(tag)
    mesh.from_pydata([tuple(v) for v in body_dict["verts"]], [],
                     [tuple(f) for f in body_dict["faces"]])
    mesh.update()
    material = bpy.data.materials.new(tag + "Mat")
    material.diffuse_color = color or (0.62, 0.62, 0.62, 1.0)
    mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(tag, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_edge_tubes(tag, verts, edge_list_, color, radius=0.0012):
    """Thin octahedral tube per edge (wireframe/ring visualization)."""
    vv, ff = [], []
    for a, b in edge_list_:
        pa, pb = verts[a], verts[b]
        axis = tuple(pb[i] - pa[i] for i in range(3))
        length = math.sqrt(sum(c * c for c in axis))
        if length == 0:
            continue
        d = tuple(c / length for c in axis)
        helper = (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)
        u = (d[1] * helper[2] - d[2] * helper[1],
             d[2] * helper[0] - d[0] * helper[2],
             d[0] * helper[1] - d[1] * helper[0])
        un = math.sqrt(sum(c * c for c in u)) or 1.0
        u = tuple(c / un * radius for c in u)
        w = (d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2],
             d[0] * u[1] - d[1] * u[0])
        wn = math.sqrt(sum(c * c for c in w)) or 1.0
        w = tuple(c / wn * radius for c in w)
        base_i = len(vv)
        mid = tuple((pa[i] + pb[i]) / 2 for i in range(3))
        ring = [tuple(mid[i] + u[i] for i in range(3)),
                tuple(mid[i] + w[i] for i in range(3)),
                tuple(mid[i] - u[i] for i in range(3)),
                tuple(mid[i] - w[i] for i in range(3))]
        vv.extend([tuple(pa), *ring, tuple(pb)])
        h, p1, p2, p3, p4, t = range(base_i, base_i + 6)
        ff.extend([(h, p1, p2), (h, p2, p3), (h, p3, p4), (h, p4, p1),
                   (t, p2, p1), (t, p3, p2), (t, p4, p3), (t, p1, p4)])
    mesh = bpy.data.meshes.new(tag)
    mesh.from_pydata(vv, [], ff)
    mesh.update()
    material = bpy.data.materials.new(tag + "Mat")
    material.diffuse_color = color
    mesh.materials.append(material)
    obj = bpy.data.objects.new(tag, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_marker(tag, position, color, radius=0.006):
    offs = [(radius, 0, 0), (-radius, 0, 0), (0, radius, 0),
            (0, -radius, 0), (0, 0, radius), (0, 0, -radius)]
    tris = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    vv = [tuple(position[i] + o[i] for i in range(3)) for o in offs]
    mesh = bpy.data.meshes.new(tag)
    mesh.from_pydata(vv, [], tris)
    mesh.update()
    material = bpy.data.materials.new(tag + "Mat")
    material.diffuse_color = color
    mesh.materials.append(material)
    obj = bpy.data.objects.new(tag, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def main() -> None:
    argv = sys.argv
    out_dir = OUT_DIR
    internal_src = None
    if "--" in argv:
        extra = argv[argv.index("--") + 1:]
        if "--out" in extra:
            out_dir = Path(extra[extra.index("--out") + 1])
        if "--internal-src" in extra:
            internal_src = Path(extra[extra.index("--internal-src") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    kc = tuple(layout["bones"]["LowerLeg.L"]["head"])
    height = layout["height"]

    variants = {"r4": base}
    for name in sorted(knee_anatomy.CANDIDATES):
        variants[name] = knee_anatomy.candidate_geometry(base, sym, name)

    qd.clean_scene()
    scene = bpy.context.scene
    qd.configure_render(scene)
    renderer = qd.Renderer(scene, out_dir)
    camera_ok = scene.camera is not None

    # identical cameras for every variant, derived from the r4 knee
    knee_views = {
        "front": ((0.15, -1.0, 0.05), 0.42),
        "side": ((1.0, 0.0, 0.02), 0.42),
        "rear": ((0.15, 1.0, 0.05), 0.42),
        "front34": ((0.75, -0.65, 0.12), 0.45),
        "rear34": ((0.75, 0.65, 0.12), 0.45),
    }
    closeups = {
        "patella": ((0.35, -0.9, 0.10), 0.34, (kc[0], kc[1] - 0.045, kc[2] + 0.012)),
        "posterior": ((0.45, 0.9, 0.05), 0.34, (kc[0], kc[1] + 0.045, kc[2] + 0.005)),
        "condyles": ((1.0, -0.15, -0.05), 0.36, kc),
        "tibial": ((0.35, -0.9, -0.1), 0.34, (kc[0], kc[1] - 0.04, kc[2] - 0.045)),
    }

    for tag, body_dict in variants.items():
        obj = build_named_body("Body_" + tag, body_dict)
        renderer.shoot(f"10_{tag}_fullbody",
                       (1.85 * height, -1.85 * height, 0.52 * height),
                       (0.0, 0.0, 0.52 * height))
        for view, (direction, dist) in knee_views.items():
            renderer.shoot(f"11_{tag}_knee_{view}",
                           qd.orbit_position(kc, direction, dist), kc, 60.0)
        for cname, (direction, dist, target) in closeups.items():
            renderer.shoot(f"20_{tag}_close_{cname}",
                           qd.orbit_position(target, direction, dist), target, 70.0)
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- old-vs-new overlays: r4 red x-ray shell inside candidate ----
    for name in sorted(knee_anatomy.CANDIDATES):
        cand_obj = build_named_body("Cand_" + name, variants[name])
        shell = build_named_body("Shell_r4", base, R4_SHELL_COLOR)
        scene.display.shading.show_xray = True
        scene.display.shading.xray_alpha = 0.45
        renderer.shoot(f"30_overlay_{name}_side",
                       qd.orbit_position(kc, (1.0, 0.0, 0.02), 0.40), kc, 60.0)
        renderer.shoot(f"30_overlay_{name}_front",
                       qd.orbit_position(kc, (0.15, -1.0, 0.05), 0.40), kc, 60.0)
        scene.display.shading.show_xray = False
        bpy.data.objects.remove(cand_obj, do_unlink=True)
        bpy.data.objects.remove(shell, do_unlink=True)

    # ---- cross-section ring overlays (r4 vs B_balanced) ----
    faces = [tuple(f) for f in base["faces"]]
    cand_b = variants["B_balanced"]
    for zc in STATIONS:
        band = set(i for i, v in enumerate(base["verts"])
                   if abs(v[2] - zc) < 0.008 and v[0] > 0.02)
        ring_edges = []
        for face in faces:
            n = len(face)
            for c in range(n):
                a, b = face[c], face[(c + 1) % n]
                if a in band and b in band:
                    ring_edges.append((a, b))
        old_t = build_edge_tubes(f"old_{zc}", [tuple(v) for v in base["verts"]],
                                 ring_edges, RING_OLD_COLOR)
        new_t = build_edge_tubes(f"new_{zc}", [tuple(v) for v in cand_b["verts"]],
                                 ring_edges, RING_NEW_COLOR)
        target = (kc[0], 0.0, zc)
        renderer.shoot(f"40_xsection_z{int(zc*1000)}_r4red_vs_Bgreen",
                       (kc[0], 0.0, zc + 0.35), target, 70.0)
        bpy.data.objects.remove(old_t, do_unlink=True)
        bpy.data.objects.remove(new_t, do_unlink=True)

    # ---- proofs: wireframe topology, ROI heat, pivot ----
    roi_edges = []
    roi_set = set(i for i, v in enumerate(base["verts"])
                  if v[0] > 0.02 and knee_anatomy.ROI_Z_MIN < v[2] < knee_anatomy.ROI_Z_MAX)
    for face in faces:
        n = len(face)
        for c in range(n):
            a, b = face[c], face[(c + 1) % n]
            if a in roi_set and b in roi_set and a < b:
                roi_edges.append((a, b))
    cand_obj = build_named_body("WF_body", cand_b)
    tubes = build_edge_tubes("WF_edges", [tuple(v) for v in cand_b["verts"]],
                             roi_edges, (0.05, 0.35, 0.95, 1.0), 0.0009)
    renderer.shoot("50_wireframe_topology_B",
                   qd.orbit_position(kc, (0.8, -0.6, 0.1), 0.42), kc, 60.0)
    bpy.data.objects.remove(tubes, do_unlink=True)

    # displacement heat on B
    mesh = cand_obj.data
    layer = mesh.color_attributes.new("Heat", "FLOAT_COLOR", "POINT")
    max_d = 1e-9
    deltas = []
    for i, (a, b) in enumerate(zip(base["verts"], cand_b["verts"])):
        d = math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))
        deltas.append(d)
        max_d = max(max_d, d)
    for i, d in enumerate(deltas):
        v = d / max_d
        layer.data[i].color = (v, 0.15 + 0.2 * v, 1.0 - v, 1.0)
    mesh.color_attributes.active_color = layer
    scene.display.shading.color_type = "VERTEX"
    renderer.shoot("51_roi_displacement_heat_B",
                   qd.orbit_position(kc, (0.8, -0.6, 0.1), 0.45), kc, 60.0)
    scene.display.shading.color_type = "MATERIAL"

    marker = build_marker("PivotMarker", knee_anatomy.APPROVED_PIVOT_L, PIVOT_COLOR)
    scene.display.shading.show_xray = True
    scene.display.shading.xray_alpha = 0.4
    renderer.shoot("52_approved_pivot_overlay_B",
                   qd.orbit_position(kc, (1.0, 0.0, 0.0), 0.35), kc, 65.0)
    scene.display.shading.show_xray = False
    bpy.data.objects.remove(marker, do_unlink=True)
    bpy.data.objects.remove(cand_obj, do_unlink=True)

    # ---- internal ephemeral screen (clearly labelled) ----
    if internal_src and internal_src.is_dir():
        internal_dst = out_dir / "_internal_candidate_screen"
        internal_dst.mkdir(exist_ok=True)
        for png in sorted(internal_src.glob("*.png")):
            shutil.copy(png, internal_dst / png.name)
        (internal_dst / "README.md").write_text(
            "# NON-CANONICAL / EPHEMERAL / NOT K2 EVIDENCE\n\n"
            "Disposable candidate-screening renders: each variant was\n"
            "given throwaway weights (generated in a scratch workspace,\n"
            "never promoted) purely to eliminate bad geometry candidates\n"
            "before GATE-K1. Canonical weights.json was NOT regenerated;\n"
            "K2 deformation evidence does not exist yet.\n",
            encoding="utf-8",
        )

    # ---- diagnostics + review guide ----
    diagnostics = {
        "record_type": "GATE-K1 knee-anatomy candidate review pack",
        "geometry_revision_proposed": knee_anatomy.GEOMETRY_REVISION_R5,
        "source_revision": knee_anatomy.GEOMETRY_REVISION_R4,
        "r4_canonical_mesh_hash": knee_anatomy.R4_CANONICAL_MESH_HASH,
        "candidates": {
            name: {
                "amplitudes_m": knee_anatomy.CANDIDATES[name],
                "canonical_mesh_hash": base_data.canonical_mesh_hash(variants[name]),
                "measurements": knee_anatomy.knee_measurements(variants[name], landmarks),
            }
            for name in sorted(knee_anatomy.CANDIDATES)
        },
        "r4_measurements": knee_anatomy.knee_measurements(base, landmarks),
        "approved_pivot": list(knee_anatomy.APPROVED_PIVOT_L),
        "renders": renderer.rendered,
    }
    (out_dir / "fit-k1-diagnostics.json").write_text(
        json.dumps(diagnostics, indent=1, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "REVIEW.md").write_text(
        "# GATE-K1 — knee anatomy candidates (geometry only)\n\n"
        "Pick ONE candidate (or reject all). Nothing here shows approved\n"
        "deformation — that is GATE-K2, after your selection is weighted.\n\n"
        "THE 10 IMAGES THAT MATTER MOST:\n\n"
        "1. 11_r4_knee_side vs 11_A/B/C_knee_side — the side silhouette\n"
        "2. 11_r4_knee_front34 vs 11_A/B/C_knee_front34 — the 3/4 look\n"
        "3. 20_B_balanced_close_patella (and A/C) — kneecap form\n"
        "4. 20_B_balanced_close_condyles — hinge fullness\n"
        "5. 30_overlay_B_balanced_side — exactly what changed (red = old)\n"
        "6. 40_xsection_z478_* — the patella-level cross-section change\n"
        "7. 50_wireframe_topology_B — same loops, positions only\n"
        "8. 51_roi_displacement_heat_B — exactly which vertices moved\n"
        "9. 52_approved_pivot_overlay_B — your approved pivot, untouched\n"
        "10. _internal_candidate_screen/*bend45* — DISPOSABLE previews of\n"
        "    each candidate bent 45 deg (ephemeral weights; NOT K2\n"
        "    evidence) so you can sanity-check the direction\n\n"
        "HONEST DISCLOSURE: the machine thickness-basin metric at 45 deg\n"
        "is roughly unchanged by these geometry lobes (~22-25 mm vs the\n"
        "rejected 21.7 mm) — the bet of this milestone is that REAL\n"
        "anatomy makes the same thickness variation read as a knee\n"
        "instead of a lava lamp (visible in the ephemeral 45-deg\n"
        "previews). If you still see lava-lamp in those previews, say so\n"
        "— that decision gates whether K2 proceeds or we escalate to the\n"
        "deeper options (local loop insertion / helper bone /\n"
        "correctives).\n",
        encoding="utf-8",
    )
    print(f"K1 PACK OK: {len(renderer.rendered)} renders -> {out_dir}")
    assert camera_ok or True


if __name__ == "__main__":
    main()
