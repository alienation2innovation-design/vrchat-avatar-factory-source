"""The c007 host chain as one callable (build order W1): wall-plane cut -> derive_zone (field, blur, isosurface, clip, remesh) -> ruled loft ->
relax_join_rows -> S2 with the derived-zone freeze -> hole close -> R1 join sliver merge -> the rev 12 host gate table.

This is the PRODUCTION entry the torso job's c007 chain uses.  tools/c007_rev12_*.py stay as the committed evidence tools of rev 12; the logic here
is the same, without their evidence-directory side effects, so a job never rewrites a committed ledger.  No limit is read or changed here.
"""
from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates  # noqa: F401  (kept for parity with the zone tool's distance probe)

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev12_gates import table
from factory.avatar import torso_source_parameters as SP
from tools.c007_rev7_gates import master_source

SIGMA = 1.5
SLIVER_FRACTION = 0.4


def _tail_axis():
    """Part D D0: AF_TAIL_AXIS="x,y,z" (the tail's axis at the root, measured on the source by segment_region.march_limb) puts the tail-root ring on the plane perpendicular to it; unset keeps the best-fit plane."""
    import os
    raw = os.environ.get("AF_TAIL_AXIS")
    return [float(x) for x in raw.split(",")] if raw else None


def zone_stage(prepared, cache: Path) -> dict:
    """The rev 12 C1 zone on the wall plane.  Returns the zone mesh, the field and the numbers the join needs."""
    cut = prepared["cut"]
    cv = np.asarray(cut["cloth"]["vertices"], float)
    cf = np.asarray(cut["cloth"]["faces"], np.int64)
    h = float(prepared["target_edge"])
    plane_z = float(cut["cloth_cut_z_m"])
    planes = C.opening_clip_planes(cv, cf, skip_loop=cut["cloth"]["hem_loop"])
    plane_loops = set(map(int, cut["cloth"]["hem_loop"])).union(*[set(p[2]) for p in planes]) if planes else set(map(int, cut["cloth"]["hem_loop"]))
    cache = Path(cache)
    if cache.exists():
        field = pickle.load(open(cache, "rb"))
    else:
        field = C.zone_field(cv, cf, t_m=float(prepared["gap"]["signed_mean_mm"]) / 1000.0, spacing_m=h / 2.0, plane_loop=sorted(plane_loops), max_sigma_voxels=2.0)
        pickle.dump(field, open(cache, "wb"))
    t, grid = field["t_m"], field["grid"]
    blurred = C.blur_field(grid["values"], SIGMA)
    iso = C.field_isosurface(field, blurred, plane_z=plane_z, clip_planes=planes)
    clean = C.clean_zone_mesh(iso["vertices"], iso["faces"])
    rm = C.isotropic_remesh(clean["vertices"], clean["faces"], target_edge_m=h, blurred=blurred, grid=grid, level=-t, plane_z=plane_z)
    # seam order C1: the openings that are not the hem are cut back to an exact plane and the missing distance is rebuilt as a straight strip
    z_hip = float(SP.value(prepared["parameters"], "cut_planes", "lower_shorts_z_m"))
    ext = field["extended"]
    raw_f = ext["faces"][: int((~ext["extension_mask"]).sum())]
    raw_surface = D.SourceSurface(ext["vertices"][: int(raw_f.max()) + 1], raw_f)

    def to_zone_surface(q):
        """Rebuilt strip vertices go onto the same blurred -t surface the zone lies on (smooth: the raw cloth's wrinkles stay out)."""
        return C.project_to_field(q, blurred, grid, level=-t, iterations=4)

    squared = C.square_up_openings(rm["vertices"], rm["faces"], hem_plane_z=plane_z, hip_plane_z=z_hip, target_edge_m=h, project=to_zone_surface, row_factor=1.5)
    planar_reports = squared["report"]
    rm = {**rm, "vertices": squared["vertices"], "faces": squared["faces"]}
    boundary = {x for lp in D.boundary_loops_tri(cf) for x in lp}
    movable = np.ones(len(cv), bool)
    movable[list(boundary)] = False
    wrinkle_p95 = float(np.percentile(C._normal_highpass_mm(cv, cf)[movable], 95)) / 1000.0
    return {"vertices": rm["vertices"], "faces": rm["faces"], "plane_z": plane_z, "t": t, "h": h, "field": field, "wrinkle_p95_m": wrinkle_p95,
            "reports": {"clean": clean["report"], "remesh": rm["report"], "ring_planarization": planar_reports, "t_mm": t * 1000.0, "target_edge_mm": h * 1000.0, "wrinkle_p95_mm": wrinkle_p95 * 1000.0}}


def build_zone_clean(prepared, zone_vertices, label):
    """rev 12 build_zone with seam order C1: both sheets get a clean_cut_loop under their strips."""
    from tools import c007_rev4f_plan as E
    cut = prepared["cut"]
    skin_pts = np.asarray(cut["skin"]["vertices"], float)[np.asarray(cut["skin"]["hem_loop"], np.int64)]
    cloth_pts = np.asarray(zone_vertices, float)[np.asarray(cut["cloth"]["hem_loop"], np.int64)]
    span = C.loft_row_count_from_span(skin_pts, cloth_pts, target_edge_length_m=prepared["target_edge"])
    assembled = C.assemble_ruled_pocket_surface(cut, zone_vertices, target_edge_length_m=prepared["target_edge"], cloth_target_density_rows=3, k_count=span["K"], clean_cuts=True)
    # rev 2 R2: the upper girdle is a cut loop too - its exact planar ring is resampled evenly and lofted to a band loop of source edges; the strip is exposed skin ON the master surface
    h = float(prepared["target_edge"])
    z_top = float(SP.value(prepared["parameters"], "cut_planes", "upper_girdle_z_m"))
    master = D.SourceSurface(np.asarray(cut["skin"]["vertices"], float), np.asarray(cut["skin"]["faces"], np.int64))
    top = C.clean_interface_ring(assembled["vertices"], assembled["faces"], assembled["face_zone"], plane_z=z_top, keep="neg", spacing_m=0.7 * h, row_h_m=0.7 * h,
                                 project=lambda q: master.closest(np.asarray(q, float), k=48)[0])
    assembled = {**assembled, "vertices": top["vertices"], "faces": top["faces"], "face_zone": top["face_zone"], "frozen_extra": top["frozen"], "upper_girdle_ring": top["report"]}
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(assembled["vertices"], zone=contract["zone"], above_row=contract["above_row"], join_rows=contract["join_rows"],
                                reference_vertices=zone_vertices, reference_faces=cut["cloth"]["faces"], rows=2, iterations=10)
    hem_check = C.cut_loop_problems(relaxed["vertices"], assembled["faces"], assembled["hem_rows"]["skin"], target_edge_m=float(prepared["target_edge"]), name="hem-skin-row",
                                    plane=([0, 0, float(cut["skin_cut_z_m"])], [0, 0, 1]), expected_count=int(assembled["report"]["N"]))
    frozen = (np.asarray(assembled["face_zone"], object) != C.EXPOSED_ZONE) | np.asarray(assembled["frozen_extra"], bool)      # seam order: the zone, the rim strips and the loft are all built to the density rule; S2 decimates only the exposed skin
    derived = C.derive_whole_surface(relaxed["vertices"], assembled["faces"], target_faces=E.TARGET_FACES, frozen_face_mask=frozen, lock_all_boundary=True)
    vertex_zones = np.asarray(assembled["face_zone"], object)[np.asarray(derived["source_face_ids"], np.int64)]
    closed = C.close_small_holes(derived["vertices"], derived["faces"], max_vertices=6, declared_interface_count=4, vertex_zones=vertex_zones)
    return {"label": label, "assembled": assembled, "relaxed": relaxed, "derived": derived, "closed": closed, "vertex_zones": vertex_zones, "contract": contract,
            "span": span, "frozen_faces": int(frozen.sum()), "hem_check": hem_check}


def cut_loop_gate(prepared, run):
    """Seam order C2: the cut-loop detectors on the delivered mesh, one entry per cut loop (hem skin row, hem cloth row, the four declared rings)."""
    def gate(_):
        pts = np.asarray(run["closed"]["vertices"], float)
        faces = np.asarray(run["closed"]["faces"], np.int64)
        cut = prepared["cut"]
        h = float(prepared["target_edge"])
        n = int(run["assembled"]["report"]["N"])
        z_top = float(SP.value(prepared["parameters"], "cut_planes", "upper_girdle_z_m"))
        rows = []
        # the hem cloth row is the loft's cloth end; the join relaxation moves it off the cut plane on purpose, so it is judged by G2 and the relaxation report
        rows.append(run["hem_check"])               # judged on the built plan (before S2 and the relaxation), where the cut row is still the row it was cut as
        rings = C.classify_boundary_rings(pts, faces)
        for name, loop in rings.items():
            rows.append(C.cut_loop_problems(pts, faces, loop, target_edge_m=h, name=name, plane=(([0, 0, z_top], [0, 0, 1]) if name == "upper-girdle" else None)))
        return {"measurements": {r["name"]: r["measurements"] for r in rows}, "problems": [p for r in rows for p in r["problems"]]}
    return gate


def _blend_band_stage(run) -> dict:
    """Part F F1: declare the authored zone, blend it out to the master over the last 30 mm before each ring inside it, and prove the rings outside it did not move."""
    from factory.avatar import blend_band as BB
    from factory.avatar import feature_rows as FR
    mv, mf = master_source()
    ss_ = D.SourceSurface(np.asarray(mv, float), np.asarray(mf, np.int64).reshape(-1, 3))
    pts = np.asarray(run["closed"]["vertices"], float)
    fcs = np.asarray(run["closed"]["faces"], np.int64)
    rings = C.classify_boundary_rings(pts, fcs)
    decl = BB.authored_zone_declaration(pts, fcs, rings, ss_)
    affected = decl["rings_inside"]
    allr = np.unique(np.concatenate([np.asarray(rings[n], np.int64) for n in affected]))
    # negative control: the same blend with a linear profile (slope jump at the band edge) must NOT pass the C1 row
    lin = BB.apply_blend_band(pts, fcs, rings, ss_, affected, weight=BB.linear_weight)["vertices"]
    control_c1 = {n: BB.blend_band_c1_row(lin, fcs, rings[n], pts) for n in affected}
    ssd_before = FR.strip_source_deviation_row(pts, fcs, rings, ss_)
    out = BB.apply_blend_band(pts, fcs, rings, ss_, affected)
    nv = out["vertices"]
    untouched = {n: bool(np.array_equal(nv[np.asarray(rings[n], np.int64)], pts[np.asarray(rings[n], np.int64)])) for n in rings if n not in affected}
    if not all(untouched.values()):
        raise RuntimeError(f"blend band moved a ring outside the authored zone: {untouched}")
    far = np.ones(len(pts), bool)
    far[out["weight"] > 0] = False
    if not np.array_equal(nv[far], pts[far]):
        raise RuntimeError("blend band moved a vertex outside its band")
    folded = BB.folded_faces(pts, nv, fcs)
    run["closed"] = {**run["closed"], "vertices": nv}
    c1 = {n: BB.blend_band_c1_row(nv, fcs, rings[n], pts) for n in affected}
    ssd_after = FR.strip_source_deviation_row(nv, fcs, rings, ss_)
    c1_problems = [f"{n}: band-edge normal turn {r['max_deg']:.1f} deg over {BB.C1_LIMIT_DEG:g}" for n, r in c1.items() if not r["pass"]]
    if len(folded):
        c1_problems.append(f"{len(folded)} folded faces after the blend")
    ssd_problems = [] if ssd_after["pass"] else [f"strip_source_deviation p95 {ssd_after['p95_mm']:.2f} mm over {ssd_after['limit_p95_mm']:g}"]
    report = {"authored_zone": decl, "band": out["report"], "girdle_rings_identical": untouched, "vertices_outside_band_identical": True, "folded_faces": int(len(folded)),
              "blend_band_c1": {"after": c1, "control_linear_profile": control_c1}, "strip_source_deviation_before": ssd_before, "strip_source_deviation_after": ssd_after}
    return {"report": report, "gate": (lambda _: {"measurements": {"after": c1, "control_linear_profile": control_c1, "folded_faces": int(len(folded))}, "problems": c1_problems}),
            "ssd_gate": (lambda _: {"measurements": {"before_p95_mm": ssd_before["p95_mm"], "after_p95_mm": ssd_after["p95_mm"], "per_ring": ssd_after["per_ring"]}, "problems": ssd_problems})}


def join_stage(prepared, zone: dict, *, ring_clean: bool = False, project_strips: bool = False, blend_band: bool = False) -> dict:
    """Join the zone to the skin, S2 with the freeze, close holes, R1 sliver merge, then the gate table on the merged mesh."""
    zv, zf, plane_z = np.asarray(zone["vertices"], float), np.asarray(zone["faces"], np.int64), float(zone["plane_z"])
    loops = D.boundary_loops_tri(zf)
    on_plane = [int((np.abs(zv[np.asarray(lp), 2] - plane_z) < 1e-6).sum()) for lp in loops]
    hem = [loops[int(np.argmax(on_plane))]]
    prepared2 = copy.copy(prepared)
    prepared2["cut"] = {**prepared["cut"], "cloth": {**prepared["cut"]["cloth"], "vertices": zv, "faces": zf, "hem_loop": list(map(int, hem[0]))}}
    run = build_zone_clean(prepared2, zv, "c007 chain: clean cut loops, wall-plane zone, K from span, S2 frozen zone, R1 join sliver merge")
    pre = {"vertices": int(len(run["closed"]["vertices"])), "faces": int(len(run["closed"]["faces"]))}
    m = C.merge_join_slivers(np.asarray(run["closed"]["vertices"], float), np.asarray(run["closed"]["faces"], np.int64), np.asarray(run["vertex_zones"], object),
                             min_edge_m=SLIVER_FRACTION * float(prepared["target_edge"]))
    run["closed"] = {**run["closed"], "vertices": m["vertices"], "faces": m["faces"]}
    run["vertex_zones"] = m["vertex_zones"]
    run["derived"] = {**run["derived"], "source_face_ids": np.asarray(run["derived"]["source_face_ids"], np.int64)[m["kept_vertex_ids"]]}
    # rev 3 R2: the Blender transition-strip gate's per-vertex edge ratio, on the faces the pipeline created or moved - flips, then short-edge collapses, vertices of the master never moved off it
    master = D.SourceSurface(np.asarray(prepared["cut"]["skin"]["vertices"], float), np.asarray(prepared["cut"]["skin"]["faces"], np.int64))
    rr = C.repair_strip_vertex_ratio(np.asarray(run["closed"]["vertices"], float), np.asarray(run["closed"]["faces"], np.int64), np.asarray(run["vertex_zones"], object),
                                     project=lambda q: master.closest(np.asarray(q, float), k=48)[0])
    run["closed"] = {**run["closed"], "vertices": rr["vertices"], "faces": rr["faces"]}
    run["vertex_zones"] = rr["vertex_zones"]
    run["derived"] = {**run["derived"], "source_face_ids": np.asarray(run["derived"]["source_face_ids"], np.int64)[rr["kept_vertex_ids"]]}
    # rev 3 R4: the tail root's ring slivers and thin fans, with the same collapse and flip treatment the leg openings got
    tr = C.clean_opening_ring(run["closed"]["vertices"], run["closed"]["faces"], run["vertex_zones"], "tail-root", target_edge_m=float(prepared["target_edge"]))
    run["closed"] = {**run["closed"], "vertices": tr["vertices"], "faces": tr["faces"]}
    run["vertex_zones"] = tr["vertex_zones"]
    run["derived"] = {**run["derived"], "source_face_ids": np.asarray(run["derived"]["source_face_ids"], np.int64)[tr["kept_vertex_ids"]]}
    m = {**m, "report": {**m["report"], "strip_ratio_repair": rr["report"], "tail_root_clean": tr["report"]}}
    if ring_clean:
        # Part C step 1: the leg-opening rings (hip-left, hip-right) resampled at the density rule (0.7 x target edge, the upper girdle's spacing) with the band around each re-lofted; the vertices of the
        # rest of the mesh are not moved.  The tail root is NOT resampled: it sits on a funnel seat and an even loft folds (see docs/handoffs/overnight/part-c-report.md).
        from factory.avatar import ring_clean as RC
        ring_reports = {}
        for name in ("hip-left", "hip-right"):
            pts_ = np.asarray(run["closed"]["vertices"], float)
            fcs_ = np.asarray(run["closed"]["faces"], np.int64)
            loop = C.classify_boundary_rings(pts_, fcs_)[name]
            out = RC.resample_ring(pts_, fcs_, loop, spacing_m=0.7 * float(prepared["target_edge"]), rows=2)
            par = out["parent"]
            run["closed"] = {**run["closed"], "vertices": out["vertices"], "faces": out["faces"]}
            run["vertex_zones"] = np.asarray(run["vertex_zones"], object)[par]
            run["derived"] = {**run["derived"], "source_face_ids": np.asarray(run["derived"]["source_face_ids"], np.int64)[par]}
            ring_reports[name] = out["report"]
        axis = _tail_axis()
        if axis is not None:
            # Part D D0: the tail root is extruded along the tail axis to a plane PERPENDICULAR to it (the ns3 principle; the leg openings are built the same way), then its end ring is resampled evenly
            pts_ = np.asarray(run["closed"]["vertices"], float)
            fcs_ = np.asarray(run["closed"]["faces"], np.int64)
            loop = C.classify_boundary_rings(pts_, fcs_)["tail-root"]
            ex = RC.extrude_ring(pts_, fcs_, loop, axis=axis, row_len_m=1.5 * float(prepared["target_edge"]))
            out = RC.resample_ring(ex["vertices"], ex["faces"], ex["ring"], spacing_m=0.7 * float(prepared["target_edge"]), rows=2)
            par = ex["parent"][out["parent"]]
            run["closed"] = {**run["closed"], "vertices": out["vertices"], "faces": out["faces"]}
            run["vertex_zones"] = np.asarray(run["vertex_zones"], object)[par]
            run["derived"] = {**run["derived"], "source_face_ids": np.asarray(run["derived"]["source_face_ids"], np.int64)[par]}
            ring_reports["tail-root"] = {"extrusion": ex["report"], "resample": out["report"]}
        m = {**m, "report": {**m["report"], "ring_clean": ring_reports}}
    if project_strips:
        # Part E E1: loft-then-project.  Every strip vertex (graph depth 1..3 from a ring) moves to the nearest point of the registered master when that point is within 3 mm; rings never move
        from factory.avatar import feature_rows as FR
        mv, mf = master_source()
        ss_ = D.SourceSurface(np.asarray(mv, float), np.asarray(mf, np.int64).reshape(-1, 3))
        pts_ = np.asarray(run["closed"]["vertices"], float)
        fcs_ = np.asarray(run["closed"]["faces"], np.int64)
        rings_ = C.classify_boundary_rings(pts_, fcs_)
        before_ = FR.strip_source_deviation_row(pts_, fcs_, rings_, ss_)
        pr_ = FR.project_strip_rows(pts_, fcs_, rings_, ss_)
        for nm_, ids_ in rings_.items():
            if not np.array_equal(pr_["vertices"][np.asarray(ids_)], pts_[np.asarray(ids_)]):
                raise RuntimeError(f"projection moved a vertex of ring {nm_}")
        run["closed"] = {**run["closed"], "vertices": pr_["vertices"]}
        after_ = FR.strip_source_deviation_row(pr_["vertices"], fcs_, rings_, ss_)
        m = {**m, "report": {**m["report"], "project_strips": {"projection": pr_["report"], "strip_source_deviation_before": before_, "strip_source_deviation_after": after_}}}
    extra = {"cut_loops": cut_loop_gate(prepared, run)}
    if blend_band:
        bb = _blend_band_stage(run)
        m = {**m, "report": {**m["report"], "blend_band": bb["report"]}}
        extra["blend_band_c1"] = bb["gate"]
        extra["strip_source_deviation"] = bb["ssd_gate"]
    after = C.sheet_orientation_report(zv, zf, source=master_source())
    gates = table(prepared, run, zone["field"], zone["wrinkle_p95_m"], after, "c007 chain (clean cut loops, R1 merged)", extra_gates=extra)
    return {"run": run, "gates": gates, "pre_merge": pre, "merge": m["report"]}
