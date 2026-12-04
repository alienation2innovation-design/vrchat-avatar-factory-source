"""S7 -- does the atlas overlap itself, and where does it land in 3-D?

A stepped band of skin colour appeared down the back of the trouser leg
beside the tail. It survived a bake-margin change and a four-fold cut in
ray distance, and the clay render shows no geometry there, so it is the
LAYOUT. This rasterises every face's UV triangle into a coverage counter
and then reports the 3-D positions of the faces that share texels with
somebody else -- which turns "the texture looks wrong" into a list of
places to look.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import common  # noqa: E402


def rasterise(mesh, resolution):
    """Per-texel face count, and the face index that last wrote it."""
    mesh.calc_loop_triangles()
    layer = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    uv = np.empty(n_loops * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(n_loops, 2)

    count = len(mesh.loop_triangles)
    loops = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    loops = loops.reshape(count, 3)
    polys = np.empty(count, dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", polys)

    counter = np.zeros((resolution, resolution), dtype=np.int32)
    owner = np.full((resolution, resolution), -1, dtype=np.int32)
    shared = {}
    for index in range(count):
        tri = uv[loops[index]] * resolution
        lo = np.floor(tri.min(axis=0)).astype(np.int32)
        hi = np.ceil(tri.max(axis=0)).astype(np.int32)
        lo = np.clip(lo, 0, resolution - 1)
        hi = np.clip(hi, 1, resolution)
        if hi[0] <= lo[0] or hi[1] <= lo[1]:
            continue
        ys, xs = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
        px = xs + 0.5
        py = ys + 0.5
        (ax, ay), (bx, by), (cx, cy) = tri
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-12:
            continue
        w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / area
        w1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        yy = ys[inside]
        xx = xs[inside]
        clash = owner[yy, xx]
        hit = clash >= 0
        if hit.any():
            for other in np.unique(clash[hit]):
                key = (int(min(other, polys[index])),
                       int(max(other, polys[index])))
                shared[key] = shared.get(key, 0) + int((clash == other).sum())
        counter[yy, xx] += 1
        owner[yy, xx] = polys[index]
    return counter, shared


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    resolution = int(job.get("uv_probe_px", 1024))

    common.open_stage(out_dir / job.get(
        "source", "lord-beeruz-0.2.0-pc-retopo.blend"))
    shell = bpy.data.objects[common.SHELL_OBJECT]
    mesh = shell.data

    counter, shared = rasterise(mesh, resolution)
    overlapped = counter > 1
    report = {
        "stage": "s7_uvprobe",
        "resolution": resolution,
        "texels_covered": int((counter > 0).sum()),
        "texels_overlapped": int(overlapped.sum()),
        "overlap_pct_of_covered": round(
            float(overlapped.sum() / max((counter > 0).sum(), 1) * 100), 4),
        "max_faces_per_texel": int(counter.max()),
        "overlapping_face_pairs": len(shared),
    }

    matrix = np.array(shell.matrix_world, dtype=np.float64)
    worst = sorted(shared.items(), key=lambda kv: -kv[1])[:20]
    rows = []
    for (a, b), texels in worst:
        centres = []
        for index in (a, b):
            poly = mesh.polygons[index]
            centre = np.array(poly.center) @ matrix[:3, :3].T + matrix[:3, 3]
            centres.append([round(float(v), 4) for v in centre])
        rows.append({"faces": [int(a), int(b)], "shared_texels": texels,
                     "world_centres": centres,
                     "separation_m": round(float(np.linalg.norm(
                         np.array(centres[0]) - np.array(centres[1]))), 4)})
    report["worst_overlaps"] = rows

    common.write_json(out_dir / "s7_uvprobe.json", report)
    common.announce({"stage": "s7_uvprobe", "ok": True,
                     "overlap_pct": report["overlap_pct_of_covered"],
                     "pairs": report["overlapping_face_pairs"]})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
