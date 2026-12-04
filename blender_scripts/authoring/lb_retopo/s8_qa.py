"""S8 -- measure a candidate against the approved master.

    python tools/lb_retopo.py s8_qa --set label=R1 \
        --set source=stages/r1_scaffold.blend

Runs against the PROXY, which is the approved surface welded and nothing
else, and re-proves that substitution every time by measuring the proxy
against the master itself.
"""
from __future__ import annotations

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

from blender_scripts.authoring.lb_retopo import boards, common, qa  # noqa: E402


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    label = str(job.get("label", "R"))
    source = Path(job["source"])
    if not source.is_absolute():
        source = out_dir / source
    samples = int(job.get("samples", 120000))
    px = int(job.get("silhouette_px", 1400))
    started = time.time()

    common.open_stage(out_dir / "proxy" / "proxy.blend")
    proxy = bpy.data.objects[common.PROXY_OBJECT]
    proxy_points = common.verts_array(proxy)
    proxy_region = common.get_int_attribute(proxy, "lb_region")

    names = [n for n in str(job.get("objects", "")).split(",") if n]
    if not names:
        names = [common.SHELL_OBJECT]
    candidate = boards.append_objects(source, names)
    meshes = [o for o in candidate if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"no mesh appended from {source}")

    offset = job.get("offset")
    applied_offset = None
    if offset:
        applied_offset = boards.unnormalise(
            candidate, [float(v) for v in str(offset).split(",")])
        bpy.context.view_layer.update()

    report = {"stage": "s8_qa", "label": label,
              "source": source.as_posix(),
              "objects": [o.name for o in candidate],
              "offset_undone_for_measurement": applied_offset,
              "measured_against": {
                  "surface": "builds/.../0.2.0-pc-retopo/proxy/proxy.blend",
                  "why": "the approved master welded at 2e-5 m and nothing "
                         "else; remove_doubles snaps to a survivor inside "
                         "that radius, so no point of the approved surface "
                         "can have moved further than 0.02 mm",
                  "master_sha256": common.MASTER_SHA256,
              }}

    report["meshes"] = {o.name: qa.mesh_report(o) for o in meshes}
    report["uv"] = {o.name: qa.uv_report(o) for o in meshes}
    report["counts"] = {
        "objects": len(candidate),
        "mesh_objects": len(meshes),
        "materials": sorted({m.name for o in meshes for m in o.data.materials
                             if m}),
        "triangles_total": sum(report["meshes"][o.name]["triangles"]
                               for o in meshes),
        "vertices_total": sum(report["meshes"][o.name]["vertices"]
                              for o in meshes),
    }
    report["bounds"] = {
        "candidate": common.world_bounds(meshes),
        "proxy": common.world_bounds([proxy]),
    }

    # --- deviation, both directions, per region ----------------------
    proxy_bvh = qa.build_bvh(proxy)
    primary = meshes[0]
    cand_bvh = qa.build_bvh(primary)

    src_pts, _, _ = qa.surface_samples(proxy, samples, seed=11)
    src_region = qa.region_of_points(src_pts, proxy_points, proxy_region)
    src_to_retopo = qa.nearest_distances(cand_bvh, src_pts)

    cand_pts, _, _ = qa.surface_samples(primary, samples, seed=13)
    cand_region = qa.region_of_points(cand_pts, proxy_points, proxy_region)
    retopo_to_src = qa.nearest_distances(proxy_bvh, cand_pts)

    report["deviation"] = {
        "method": "area-weighted surface samples, signed by the target's "
                  "own normal (+ = the sample lies outside the target)",
        "scope": "the WHOLE delivered body mesh, eye sockets and mouth "
                 "bag included. Those pockets are new interior surface "
                 "with nothing on the master to be near, so they "
                 "legitimately read tens of millimetres deep here; see "
                 "deviation_exterior for the surface match.",
        "samples_each_way": samples,
        "source_to_retopo": qa.summarise(src_to_retopo, "source->retopo"),
        "retopo_to_source": qa.summarise(retopo_to_src, "retopo->source"),
        "source_to_retopo_by_region": qa.regional(
            src_to_retopo, src_region, common.REGIONS),
        "retopo_to_source_by_region": qa.regional(
            retopo_to_src, cand_region, common.REGIONS),
    }

    # --- the same measurement with the interior pockets removed -------
    probe, probe_info = qa.exterior_copy(primary)
    ext_bvh = qa.build_bvh(probe)
    ext_pts, _, _ = qa.surface_samples(probe, samples, seed=17)
    ext_region = qa.region_of_points(ext_pts, proxy_points, proxy_region)
    ext_to_src = qa.nearest_distances(proxy_bvh, ext_pts)
    src_to_ext = qa.nearest_distances(ext_bvh, src_pts)
    report["deviation_exterior"] = {
        "scope": "the delivered body mesh with the flagged interior "
                 "faces removed on a throwaway copy; the delivered mesh "
                 "itself is untouched",
        "probe": probe_info,
        "source_to_retopo": qa.summarise(src_to_ext, "source->exterior"),
        "retopo_to_source": qa.summarise(ext_to_src, "exterior->source"),
        "source_to_retopo_by_region": qa.regional(
            src_to_ext, src_region, common.REGIONS),
        "retopo_to_source_by_region": qa.regional(
            ext_to_src, ext_region, common.REGIONS),
    }
    bpy.data.objects.remove(probe, do_unlink=True)

    # --- what the misses ARE ------------------------------------------
    # "p95 is 4 mm" says how much was missed, not what. Every master
    # sample carries its palette class, so the tail of the distribution
    # can be attributed instead of guessed at.
    proxy_matclass = common.get_int_attribute(proxy, "lb_matclass")
    src_matclass = qa.region_of_points(src_pts, proxy_points,
                                       proxy_matclass)
    absolute = np.abs(src_to_ext)
    attribution = {}
    for cutoff in (0.005, 0.010, 0.020):
        sel = absolute > cutoff
        rows = {}
        for code in np.unique(proxy_matclass):
            name = common.MAT_CLASSES[int(code)]
            total = int((src_matclass == code).sum())
            hits = int((sel & (src_matclass == code)).sum())
            if not total:
                continue
            rows[name] = {
                "samples": total,
                "over_cutoff": hits,
                "rate_pct": round(hits / total * 100, 3),
                "share_of_misses_pct": round(
                    hits / max(int(sel.sum()), 1) * 100, 3),
            }
        attribution[f"over_{int(cutoff * 1000)}mm"] = {
            "misses": int(sel.sum()), "by_palette_class": rows}
    report["miss_attribution"] = {
        "what": "source->exterior samples beyond a cutoff, split by the "
                "palette class of the master surface they came from",
        "cutoffs": attribution,
    }

    report["symmetry"] = {
        "candidate": qa.symmetry(primary, samples=40000),
        "proxy_for_reference": qa.symmetry(proxy, samples=20000),
    }

    # --- silhouettes --------------------------------------------------
    bounds = report["bounds"]["proxy"]
    common.setup_world()
    sil_dir = out_dir / "qa" / label / "silhouette"
    silhouettes = {}
    for view, direction in common.STANDARD_VIEWS:
        cam, _ = common.make_camera(bounds, direction, name=f"sil_{view}")
        for obj in meshes:
            obj.hide_render = True
        proxy.hide_render = False
        a_path = common.render_to(sil_dir / f"master_{view}.png", cam, px=px,
                                  transparent=True, samples=8)
        proxy.hide_render = True
        for obj in meshes:
            obj.hide_render = False
        b_path = common.render_to(sil_dir / f"retopo_{view}.png", cam, px=px,
                                  transparent=True, samples=8)
        proxy.hide_render = False
        silhouettes[view] = qa.silhouette_difference(
            common.alpha_mask(a_path), common.alpha_mask(b_path))
        silhouettes[view]["master_png"] = a_path
        silhouettes[view]["retopo_png"] = b_path
        bpy.data.objects.remove(cam, do_unlink=True)
    report["silhouette"] = silhouettes

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / f"qa_{label}.json", report)

    dev = report["deviation"]
    common.announce({
        "stage": "s8_qa", "ok": True, "label": label,
        "triangles": report["counts"]["triangles_total"],
        "src_to_retopo_p95_mm": dev["source_to_retopo"]["p95_abs_mm"],
        "retopo_to_src_p95_mm": dev["retopo_to_source"]["p95_abs_mm"],
        "silhouette_iou_front": silhouettes["front"][
            "intersection_over_union"],
    })


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
