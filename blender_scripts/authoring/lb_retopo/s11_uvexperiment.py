"""S11 -- is 23.1% atlas utilisation the best this layout can do?

A cheap, side-effect-free sweep. It unwraps the R3 shell under several
configurations, measures each, and SAVES NOTHING: no bake, no deliverable
touched. The point is to answer KEEP-or-REPACK with evidence rather than
to chase a number, so every configuration is scored on three axes at
once, not one:

  UTILISATION  -- summed UV area of the faces, as a fraction of the
                  atlas. This is what "23.1%" refers to. It converts
                  directly into millimetres per texel.
  OVERLAP      -- fraction of covered texels claimed by more than one
                  face. Non-zero overlap is what painted a stepped band
                  of skin down the trouser leg, and no utilisation gain
                  is worth reintroducing it.
  DISTORTION   -- the spread of per-face texel density. A pack that
                  fills the atlas by scaling islands against each other
                  buys utilisation with uneven resolution, which is a
                  worse asset that measures better.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import common  # noqa: E402
from blender_scripts.authoring.lb_retopo.s7_uvprobe import rasterise  # noqa: E402

#: (label, angle degrees, island margin, repack, repack shape method)
CONFIGURATIONS = (
    ("delivered_40deg_1.8mm", 40.0, 0.0018, False, None),
    ("40deg_1.8mm_concave_repack", 40.0, 0.0018, True, "CONCAVE"),
    ("40deg_1.4mm_concave_repack", 40.0, 0.0014, True, "CONCAVE"),
    ("40deg_1.2mm_concave_repack", 40.0, 0.0012, True, "CONCAVE"),
    ("40deg_1.0mm_concave_repack", 40.0, 0.0010, True, "CONCAVE"),
    ("40deg_0.7mm_concave_repack", 40.0, 0.0007, True, "CONCAVE"),
    # Controls: the angle, not the packing, is what folds the atlas.
    ("55deg_1.4mm_concave_repack", 55.0, 0.0014, True, "CONCAVE"),
    ("66deg_1.4mm_concave_repack", 66.0, 0.0014, True, "CONCAVE"),
)


def unwrap(obj, angle_deg, margin, repack, shape_method):
    common.activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle_deg),
                             island_margin=margin,
                             correct_aspect=True, scale_to_bounds=False)
    if repack:
        bpy.ops.uv.pack_islands(margin=margin, rotate=True,
                                shape_method=shape_method, scale=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def face_measures(obj):
    """Per-face UV area and world area, in matched order."""
    mesh = obj.data
    layer = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    uv = np.empty(n_loops * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(n_loops, 2)

    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    world = np.empty(len(mesh.polygons), dtype=np.float64)
    mesh.polygons.foreach_get("area", world)

    uv_area = np.zeros(len(mesh.polygons), dtype=np.float64)
    for index, (start, total) in enumerate(zip(starts, totals)):
        points = uv[start:start + total]
        area = 0.0
        for corner in range(1, total - 1):
            a, b, c = points[0], points[corner], points[corner + 1]
            area += abs((b[0] - a[0]) * (c[1] - a[1])
                        - (c[0] - a[0]) * (b[1] - a[1])) / 2.0
        uv_area[index] = area
    return uv_area, world


def score(obj, resolution, texture_px):
    uv_area, world = face_measures(obj)
    utilisation = float(uv_area.sum())
    usable = world > 1e-12
    density = uv_area[usable] / world[usable]          # UV^2 per m^2
    counter, shared = rasterise(obj.data, resolution)
    covered = int((counter > 0).sum())
    overlapped = int((counter > 1).sum())

    # mm per texel at the delivered texture size, from the median face
    median_density = float(np.median(density))
    mm_per_texel = (1000.0 / (texture_px * math.sqrt(median_density))
                    if median_density > 0 else None)
    return {
        "utilisation_pct": round(utilisation * 100, 3),
        "overlap_pct_of_covered": round(
            overlapped / max(covered, 1) * 100, 4),
        "overlapping_face_pairs": len(shared),
        "texels_covered_pct": round(covered / (resolution ** 2) * 100, 3),
        "mm_per_texel_median": round(mm_per_texel, 4),
        "density_p05_over_p95": round(
            float(np.percentile(density, 5) / max(
                np.percentile(density, 95), 1e-18)), 4),
        "density_spread_p95_over_p05": round(
            float(np.percentile(density, 95) / max(
                np.percentile(density, 5), 1e-18)), 3),
        "islands_hint_faces": int(len(uv_area)),
    }


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    resolution = int(job.get("uv_probe_px", 1024))
    texture_px = int(job.get("texture_px", 4096))
    started = time.time()

    source = out_dir / "stages" / "r3_limbs.blend"
    rows = {}
    for label, angle, margin, repack, shape in CONFIGURATIONS:
        common.open_stage(source)
        shell = bpy.data.objects[common.SHELL_OBJECT]
        t0 = time.time()
        unwrap(shell, angle, margin, repack, shape)
        row = score(shell, resolution, texture_px)
        row.update({"angle_deg": angle, "island_margin_m": margin,
                    "repack": repack, "shape_method": shape,
                    "seconds": round(time.time() - t0, 1)})
        rows[label] = row

    report = {
        "stage": "s11_uvexperiment",
        "what": "UV layout sweep on the R3 shell. Nothing is saved; the "
                "delivered blend and textures are untouched.",
        "probe_resolution": resolution,
        "texture_px_assumed": texture_px,
        "configurations": rows,
        "how_to_read": {
            "utilisation_pct": "higher is better, but only if overlap "
                               "stays at the delivered level and the "
                               "density spread does not widen",
            "overlap_pct_of_covered": "0.05 is the delivered figure; any "
                                      "rise reintroduces the fault that "
                                      "painted skin down the trouser leg",
            "density_spread_p95_over_p05": "1.0 would be perfectly even "
                                           "texel density; larger means "
                                           "some of the character is "
                                           "sharper than the rest",
        },
        "wall_seconds": round(time.time() - started, 1),
    }
    common.write_json(out_dir / "s11_uvexperiment.json", report)
    common.announce({"stage": "s11_uvexperiment", "ok": True,
                     "best_utilisation": max(
                         rows, key=lambda k: rows[k]["utilisation_pct"])})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
