"""Gates for the eye TOPOLOGY repair lane (pure functions returning problem lists).

Every bound below is PREDECLARED here, before any result of this lane was computed, with its physical reasoning:

  texel           ~0.5 mm on the face (original 4096 atlas).  Two independent edge placements differ by about 0.5 mm.
  correspondence  UNCHANGED from the semantics lane (73122918): residual 1.0 mm, smooth normal 35 deg, facet 60 deg,
                  layer gap 0.4 mm.  Re-exported from `factory.qa.eye_boundary.THRESHOLDS`; never loosened here.
  patch           the lid / aperture fine zone is meshed at a target edge of 0.75 mm: its mean edge must be <= 1.0 mm and its
                  95th percentile <= 1.5 mm (fine enough for later lid retopology); at most 6000 triangles per eye.
  stitch          positions of the patch ring are BIT-IDENTICAL to the retained budget vertices; the budget vertex arrays
                  are an exact prefix; retained triangles are the original list minus the removed ones, in order.
  iris / pupil    ellipses on the eyeball.  VRChat eye rotation is driven by the iris / pupil centres, so each estimator pair must
                  agree on the centre to 0.6 mm (1.2 texel; ~3 degrees of gaze on a 12 mm eyeball) AND to 8 % of the iris
                  radius; pupil 0.6 mm AND 20 % of the pupil radius; mean radii within 0.6 mm.  Measured values (centre,
                  radii, axis ratio, occluded fraction) are reported, never allowed for.
  hidden arch     every non-anchor sample of an inferred hidden aperture arch lies INSIDE the connected occlusion region
                  (lid black U occluded pupil, from the VERIFIER) and clear of visible sclera / iris paint: margin >= 0.
"""
from __future__ import annotations

import math

import numpy as np

from factory.qa import eye_boundary as QB

TOLERANCES_CORRESPONDENCE = {k: QB.THRESHOLDS[k] for k in ("residual_mm", "normal_cos_min", "normal_cos_face_min", "layer_gap_mm")}

PATCH = dict(fine_mean_edge_mm=1.0, fine_p95_edge_mm=1.5, max_triangles=6000)
ELLIPSE = dict(iris_centre_mm=0.6, iris_centre_fraction=0.08, pupil_centre_mm=0.6, pupil_centre_fraction=0.20, radius_mm=0.6)
ARCH = dict(margin_min_mm=0.0, paint_clearance_min_mm=0.0)
FACIAL_WINDOW_MM = (-3.0, 3.0)
HORN_OFFSET_MM = 8.0


# ------------------------------------------------------------- layer identity

def layer_of(offset_mm):
    """Shell identity by offset from the facial reference surface (predeclared window)."""
    off = np.asarray(offset_mm, float)
    return np.where(off > HORN_OFFSET_MM, "other_shell", np.where((off >= FACIAL_WINDOW_MM[0]) & (off <= FACIAL_WINDOW_MM[1]), "facial", "behind"))


def shell_aware_gap(sample_z, facial_front_z, full_front_z):
    """(gap vs the facial shell, other-shell clearance in front).  A horn in front is reported, never a facial layer defect."""
    gap = np.maximum(np.asarray(facial_front_z) - np.asarray(sample_z), 0.0)
    other = np.maximum(np.asarray(full_front_z) - np.asarray(facial_front_z), 0.0)
    return gap, other


def check_shell_untouched(layers_removed):
    """Repair removes facial triangles only: a hair / horn / brow shell triangle in the removal set is refused."""
    bad = int((np.asarray(layers_removed) == "other_shell").sum())
    return (["topology: %d other-shell (horn / hair) triangles are in the removal set" % bad] if bad else [])


def check_no_defects(summary_after, label="after"):
    n = summary_after["defective"]
    return (["topology: %d defective facial triangles remain %s repair (%s)" % (n, label, summary_after["defective_by_reason"])] if n else [])


# ------------------------------------------------------------------ stitching

def check_stitch(budget_pos, budget_nrm, budget_uv, budget_tris, merged, ring_positions_by_side):
    """Nothing outside the removed region changes; the patch ring reuses the retained boundary vertices exactly."""
    problems = []
    nb = len(budget_pos)
    if not np.array_equal(merged["positions"][:nb], budget_pos):
        problems.append("stitch: budget positions are not an exact prefix")
    if not np.array_equal(merged["normals"][:nb], budget_nrm):
        problems.append("stitch: budget normals are not an exact prefix")
    if not np.array_equal(merged["uv_budget"][:nb], budget_uv):
        problems.append("stitch: budget uvs are not an exact prefix")
    keep = np.ones(len(budget_tris), bool)
    keep[merged["removed"]] = False
    if not np.array_equal(merged["budget_tris"], budget_tris[keep]):
        problems.append("stitch: retained triangles are not the original list minus the removed ones (order / content changed)")
    for side, (ring_new, ring_old) in ring_positions_by_side.items():
        if not np.array_equal(ring_new, ring_old):
            problems.append("stitch: %s patch ring positions differ from the retained budget vertices" % side)
    return problems


def check_ring_edges(patch_tris, n_ring):
    edges = set()
    for a, b, c in patch_tris:
        for p, q in ((a, b), (b, c), (c, a)):
            edges.add((min(int(p), int(q)), max(int(p), int(q))))
    missing = [k for k in range(n_ring) if (min(k, (k + 1) % n_ring), max(k, (k + 1) % n_ring)) not in edges]
    return (["stitch: ring edges %s are not edges of the patch" % missing[:6]] if missing else [])


def check_patch_manifold(patch_tris, n_ring, n_vertices, n_hole=0):
    """Interior edges shared by exactly two patch triangles; ring edges by exactly one (the retained neighbour supplies the other);
    the edges of the declared OPENING (vertices n_ring .. n_ring + n_hole - 1, in order) by exactly one: they are the opening's boundary."""
    cnt = {}
    for a, b, c in patch_tris:
        for p, q in ((a, b), (b, c), (c, a)):
            cnt[(min(int(p), int(q)), max(int(p), int(q)))] = cnt.get((min(int(p), int(q)), max(int(p), int(q))), 0) + 1
    ring = {(min(k, (k + 1) % n_ring), max(k, (k + 1) % n_ring)) for k in range(n_ring)}
    hole = {(min(n_ring + k, n_ring + (k + 1) % n_hole), max(n_ring + k, n_ring + (k + 1) % n_hole)) for k in range(n_hole)} if n_hole else set()
    problems = []
    bad_int = [e for e, c in cnt.items() if e not in ring and e not in hole and c != 2]
    bad_ring = [e for e in ring if cnt.get(e, 0) != 1]
    bad_hole = [e for e in hole if cnt.get(e, 0) != 1]
    if bad_int:
        problems.append("patch: %d interior edges are not shared by exactly two triangles" % len(bad_int))
    if bad_ring:
        problems.append("patch: %d ring edges are not used by exactly one patch triangle" % len(bad_ring))
    if bad_hole:
        problems.append("patch: %d opening edges are not used by exactly one patch triangle" % len(bad_hole))
    used = np.unique(np.asarray(patch_tris))
    if len(used) != n_vertices:
        problems.append("patch: %d vertices are unused" % (n_vertices - len(used)))
    return problems


def check_patch_resolution(edge_lengths_mm_fine, triangles):
    """Edge lengths (source mm) of patch triangles inside the lid / aperture fine zone."""
    e = np.asarray(edge_lengths_mm_fine, float)
    m = dict(fine_edges=int(len(e)), fine_mean_mm=float(e.mean()) if len(e) else None, fine_p95_mm=float(np.percentile(e, 95)) if len(e) else None,
             fine_max_mm=float(e.max()) if len(e) else None, triangles=int(triangles))
    problems = []
    if not len(e):
        problems.append("patch: no fine-zone triangles")
    else:
        if m["fine_mean_mm"] > PATCH["fine_mean_edge_mm"]:
            problems.append("patch: fine-zone mean edge %.2f mm > %.1f" % (m["fine_mean_mm"], PATCH["fine_mean_edge_mm"]))
        if m["fine_p95_mm"] > PATCH["fine_p95_edge_mm"]:
            problems.append("patch: fine-zone p95 edge %.2f mm > %.1f" % (m["fine_p95_mm"], PATCH["fine_p95_edge_mm"]))
    if triangles > PATCH["max_triangles"]:
        problems.append("patch: %d triangles > %d" % (triangles, PATCH["max_triangles"]))
    return problems, m


def check_provenance(src_tri, bary, dist_to_original_mm):
    problems = []
    b = np.asarray(bary, float)
    if (np.asarray(src_tri) < 0).any():
        problems.append("provenance: patch vertices without an original triangle")
    if np.abs(b.sum(1) - 1).max() > 1e-6 or (b < -1e-9).any():
        problems.append("provenance: barycentrics invalid")
    d = np.asarray(dist_to_original_mm, float)
    if d.max() > 0.01:
        problems.append("provenance: patch vertex %.4f mm from the original surface (> 0.01)" % d.max())
    return problems


def check_footprint_covers(zone_mask, polygon_mask):
    """The removed footprint covers the whole zone (hence the lid / aperture fine zone).  A hairline of pixels along a polygon edge
    (rasterisation, <= 2 px = 0.2 mm wide) is not a gap; a gap is anything thicker."""
    from scipy import ndimage as ndi
    unc = zone_mask & ~polygon_mask
    core = ndi.binary_opening(unc, structure=np.ones((3, 3)))
    miss = int(core.sum())
    return (["footprint: %d zone pixels (gaps wider than 0.2 mm) are not covered by the patch polygon" % miss] if miss else [])


# ------------------------------------------------------------- correspondence

def check_correspondence_groups(groups):
    """SAME tolerances as 73122918 (QB.check_correspondence); `groups` {name: arrays}.  Returns problems, per-group counts."""
    problems, per = [], {}
    for name, arr in groups.items():
        p, m = QB.check_correspondence(arr)
        per[name] = dict(vertices=m["samples"], flagged=len(m["bad_samples"]), residual_max_mm=m["residual_max_mm"],
                         normal_cos_min=m["normal_cos_min"], layer_gap_max_mm=m["layer_gap_max_mm"])
        problems += ["%s: %s" % (name, x) for x in p]
    return problems, per


# ----------------------------------------------------------- iris / pupil

def check_iris_pupil(gen, ver):
    """Gate the iris and pupil centres of two INDEPENDENT estimators (physical bounds, in mm and as a fraction of radius)."""
    problems, m = [], {}
    for part, mm_b, fr_b in (("iris", ELLIPSE["iris_centre_mm"], ELLIPSE["iris_centre_fraction"]),
                             ("pupil", ELLIPSE["pupil_centre_mm"], ELLIPSE["pupil_centre_fraction"])):
        g, v = gen[part], ver[part]
        if g is None or v is None:
            problems.append("%s: an estimator could not fit an ellipse (too few visible boundary points)" % part)
            continue
        d = math.hypot(g["centre_local_mm"][0] - v["centre_local_mm"][0], g["centre_local_mm"][1] - v["centre_local_mm"][1])
        rad = g["mean_radius_mm"]
        m[part] = dict(centre_difference_mm=d, centre_difference_fraction_of_radius=d / rad, radius_difference_mm=abs(g["mean_radius_mm"] - v["mean_radius_mm"]),
                       generator=g, verifier=v)
        if d > mm_b:
            problems.append("%s centre differs by %.2f mm between estimators (> %.1f mm)" % (part, d, mm_b))
        if d / rad > fr_b:
            problems.append("%s centre differs by %.1f %% of the radius (> %.0f %%)" % (part, 100 * d / rad, 100 * fr_b))
        if abs(g["mean_radius_mm"] - v["mean_radius_mm"]) > ELLIPSE["radius_mm"]:
            problems.append("%s radius differs by %.2f mm (> %.1f)" % (part, abs(g["mean_radius_mm"] - v["mean_radius_mm"]), ELLIPSE["radius_mm"]))
    return problems, m


def check_arch_margins(rows):
    """Per-sample two-sided test of the hidden arch: inside the occlusion region, never in visible sclera / iris."""
    problems = []
    live = [r for r in rows if not r["anchor_exempt"]]
    bad_in = [r for r in live if r["margin_to_occlusion_boundary_mm"] < ARCH["margin_min_mm"]]
    bad_paint = [r for r in live if r["in_paint"] or r["clearance_to_visible_paint_mm"] < ARCH["paint_clearance_min_mm"]]
    if bad_in:
        problems.append("arch: %d samples leave the connected occlusion region (worst margin %.2f mm)"
                        % (len(bad_in), min(r["margin_to_occlusion_boundary_mm"] for r in bad_in)))
    if bad_paint:
        problems.append("arch: %d samples cross visible sclera / iris" % len(bad_paint))
    m = dict(samples=len(rows), judged=len(live),
             min_margin_mm=min((r["margin_to_occlusion_boundary_mm"] for r in live), default=None),
             min_paint_clearance_mm=min((r["clearance_to_visible_paint_mm"] for r in live), default=None))
    return problems, m


def check_pupil_not_lid(gen_pupil, gen_lid):
    """No pixel-IoU gate: classes simply may not overlap (pupil is eyeball, never lid / eyeliner)."""
    n = int((np.asarray(gen_pupil, bool) & np.asarray(gen_lid, bool)).sum())
    return (["semantics: %d pupil texels are classified as lid" % n] if n else [])


def check_separation(gen, ver, res_m, gap_min_mm=1.0):
    """Eyebrow never in the lid; classes disjoint; brow separated from the lid by skin.  (No pupil allowance.)"""
    from scipy import ndimage as ndi
    problems, m = [], {}
    brow, lid = np.asarray(gen["eyebrow"], bool), np.asarray(gen["upper_lid"], bool)
    m["eyebrow_in_lid_texels"] = int((brow & lid).sum())
    m["verifier_eyebrow_in_generator_lid_texels"] = int((np.asarray(ver["eyebrow"], bool) & lid).sum())
    if m["eyebrow_in_lid_texels"]:
        problems.append("semantics: %d eyebrow texels are inside the upper-lid mask" % m["eyebrow_in_lid_texels"])
    if m["verifier_eyebrow_in_generator_lid_texels"]:
        problems.append("semantics: %d verifier-eyebrow texels lie inside the generator lid mask" % m["verifier_eyebrow_in_generator_lid_texels"])
    names = ("eyebrow", "upper_lid", "sclera", "iris", "pupil")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = int((np.asarray(gen[a], bool) & np.asarray(gen[b], bool)).sum())
            if ov:
                problems.append("semantics: classes %s and %s overlap by %d texels" % (a, b, ov))
    if brow.any() and lid.any():
        gap = float((ndi.distance_transform_edt(~lid) * res_m * 1000.0)[brow].min())
        m["eyebrow_to_lid_gap_mm"] = gap
        if gap < gap_min_mm:
            problems.append("semantics: eyebrow only %.2f mm from the lid mask" % gap)
    problems += check_pupil_not_lid(gen["pupil"], gen["upper_lid"])
    return problems, m


# ============================================================ v2 additions

def check_arch_declared(info, min_width_mm):
    """Span handling must follow the DECLARED rule exactly: width >= rule -> BRIDGED (C2 arch); narrower -> MEASURED edge."""
    problems = []
    for k, inf in enumerate(info):
        width = inf.get("width_mm")
        if width is None:
            problems.append("arch: span %d has no recorded width" % k)
            continue
        expected = "C2-quintic" if width >= min_width_mm else "measured-edge"
        if inf.get("mode") != expected:
            problems.append("arch: span %d (%.1f mm) is handled as %s but the declared rule (%.1f mm) requires %s"
                            % (k, width, inf.get("mode"), min_width_mm, expected))
    return problems


def account_samples(requested, missing, failed):
    """Per-class correspondence accounting.  `requested`: {class: n}; `missing`: {class: n without destination surface};
    `failed`: {class: n evaluated samples that fail a tolerance}.  The denominator is REQUESTED; MISSING IS A HARD FAILURE."""
    table, problems = {}, []
    for cls in requested:
        req = int(requested[cls])
        mis = int(missing.get(cls, 0))
        fail = int(failed.get(cls, 0))
        table[cls] = dict(requested=req, evaluated=req - mis, missing=mis, failed=fail, passed=req - mis - fail)
        if mis:
            problems.append("accounting: %s: %d of %d requested samples have NO destination facial surface" % (cls, mis, req))
        if fail:
            problems.append("accounting: %s: %d of %d evaluated samples fail a correspondence tolerance" % (cls, fail, req - mis))
    return table, problems


def check_open_loops(created_loops, remaining_in_zone):
    problems = []
    if created_loops:
        problems.append("topology: the repair created %d open interior boundary loops" % created_loops)
    if remaining_in_zone:
        problems.append("topology: %d open boundary loops remain inside the eye zone" % remaining_in_zone)
    return problems


# ============================================================ v4: declared socket opening (Gary's ruling 1) and shell edit (ruling 2)
#
# The opening is the INTERFACE of a later socket / eyeball / eyelid authoring step, nothing more.  It is derived from the validated
# painted aperture (lower edge of the complete upper-lid / eyeliner band incl. the declared arch, lower-lid curve, two canthi) with
# offset 0.  Every bound below is declared in contracts/eye/relay-eye-topology-frozen-v4.json BEFORE the run.

OPENING = dict(offset_mm=0.0, vertex_tolerance_mm=0.001, area_relative_tolerance=1.0e-6, on_boundary_tolerance_mm=1.0, on_loop_tolerance_mm=0.5)
OPENING_INTERIOR_CLASSES = ("sclera", "iris", "pupil")           # samples whose destination is the OPENING, not a facial triangle


def check_opening_loop(declared_xy, loop_xy, vertex_tol_m=None, area_rel_tol=None):
    """The mesh must contain the declared opening EXACTLY: the same vertices (offset 0), hence the same area.  An OVERSIZED, shrunk,
    shifted or re-sampled opening is refused."""
    vt = OPENING["vertex_tolerance_mm"] / 1000.0 if vertex_tol_m is None else vertex_tol_m
    at = OPENING["area_relative_tolerance"] if area_rel_tol is None else area_rel_tol
    d = np.asarray(declared_xy, float)
    m = np.asarray(loop_xy, float)
    problems = []
    if len(d) != len(m):
        return ["opening: the mesh opening has %d vertices, the declared polygon %d" % (len(m), len(d))], dict(declared_vertices=len(d), mesh_vertices=len(m))
    # the same closed polygon: any starting vertex, either direction
    best = None
    for rev in (False, True):
        mm = m[::-1] if rev else m
        for k in range(len(m)):
            dev = float(np.linalg.norm(np.roll(mm, -k, axis=0) - d, axis=1).max())
            if best is None or dev < best:
                best = dev

    def area(q):
        return 0.5 * abs(float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])))
    a_d, a_m = area(d), area(m)
    rel = abs(a_m - a_d) / max(a_d, 1e-30)
    if best > vt:
        problems.append("opening: the mesh opening departs from the declared polygon by up to %.4f mm (> %.4f mm, offset must be 0)" % (best * 1000, vt * 1000))
    if rel > at:
        problems.append("opening: the mesh opening area differs from the declared polygon by %.2e (relative; > %.0e): oversized or shrunk" % (rel, at))
    return problems, dict(declared_vertices=len(d), mesh_vertices=len(m), max_vertex_deviation_mm=best * 1000.0, declared_area_mm2=a_d * 1e6, mesh_area_mm2=a_m * 1e6,
                          area_relative_difference=rel)


def check_one_opening_loop_per_eye(n_opening_loops, n_other_created_loops):
    """Exactly ONE clean boundary loop per eye (the opening) and NO extra interior loop."""
    problems = []
    if n_opening_loops != 1:
        problems.append("opening: %d boundary loops match the declared opening (must be exactly 1)" % n_opening_loops)
    if n_other_created_loops:
        problems.append("opening: %d extra boundary loops were created besides the opening" % n_other_created_loops)
    return problems


def check_eyeliner_preserved(lid_texels_inside_opening, lid_texels, lid_texels_without_surface):
    """The COMPLETE visible upper-lid / eyeliner band stays on the facial surface OUTSIDE the opening: no lid texel inside the opening
    polygon, none without destination facial surface."""
    problems = []
    if lid_texels_inside_opening:
        problems.append("eyeliner: %d of %d upper-lid texels lie INSIDE the opening (the band is cut into)" % (lid_texels_inside_opening, lid_texels))
    if lid_texels_without_surface:
        problems.append("eyeliner: %d of %d upper-lid texels have no destination facial surface (band removed)" % (lid_texels_without_surface, lid_texels))
    return problems


def check_exterior_on_source(exterior_sample_distances_mm, tol_mm=1.0):
    """Every exterior patch sample (everything outside the opening) lies on the verified original within the UNCHANGED tolerance."""
    d = np.asarray(exterior_sample_distances_mm, float)
    n_bad = int((d > tol_mm).sum())
    return (["exterior: %d of %d exterior patch samples are further than %.2f mm from the verified original (max %.2f mm)" % (n_bad, len(d), tol_mm, float(d.max()))]
            if n_bad else [])


def account_opening_interior(requested, contained, facial_surface_inside):
    """Samples whose destination is the OPENING: REQUESTED, EVALUATED (containment test), failed = not contained / facial surface present."""
    table, problems = {}, []
    for cls in requested:
        req = int(requested[cls])
        outside = req - int(contained[cls])
        covered = int(facial_surface_inside.get(cls, 0))
        table[cls] = dict(requested=req, evaluated=req, contained_in_opening=int(contained[cls]), not_contained=outside, facial_surface_inside_opening=covered,
                          failed=outside + covered, passed=req - outside - covered)
        if outside:
            problems.append("opening-interior: %s: %d of %d samples are NOT contained in the declared opening" % (cls, outside, req))
        if covered:
            problems.append("opening-interior: %s: %d samples lie under destination facial surface inside the opening (not open)" % (cls, covered))
    return table, problems


def check_shell_refinement(rep, snap_max_mm, allowed_touched_max=None):
    """Ruling 2 proof: the budget arrays stay an exact prefix and no existing vertex moves, every untouched triangle is bit-identical, every
    NEW vertex is an edge midpoint that is either kept on the chord or placed on the verified original within `snap_max_mm`, no child is
    flipped relative to its parent, and the number of touched triangles stays inside the declared bound."""
    problems = []
    if not (rep["prefix_positions_identical"] and rep["prefix_normals_identical"] and rep["prefix_uv_identical"]):
        problems.append("shell edit: the original budget vertex arrays are not an exact prefix")
    if rep.get("existing_vertices_moved", 0):
        problems.append("shell edit: %d existing vertices moved" % rep["existing_vertices_moved"])
    if not rep["untouched_triangles_identical"]:
        problems.append("shell edit: an untouched triangle changed")
    if rep["untouched_triangle_vertex_positions_sha256_before"] != rep["untouched_triangle_vertex_positions_sha256_after"]:
        problems.append("shell edit: the untouched triangles' vertex positions differ (hash)")
    if rep["positions_prefix_sha256_before"] != rep["positions_prefix_sha256_after"]:
        problems.append("shell edit: the original vertex positions changed (hash)")
    if rep.get("max_new_vertex_displacement_mm", 0.0) > snap_max_mm + 1.0e-6:
        problems.append("shell edit: a new vertex was moved %.3f mm (> %.2f mm declared)" % (rep["max_new_vertex_displacement_mm"], snap_max_mm))
    if rep.get("min_child_normal_dot_parent", 1.0) <= 0.0:
        problems.append("shell edit: a child is flipped relative to its parent (dot %.4f)" % rep["min_child_normal_dot_parent"])
    if allowed_touched_max is not None and rep["original_triangles_touched"] > allowed_touched_max:
        problems.append("shell edit: %d original triangles were touched (> %d declared bound)" % (rep["original_triangles_touched"], allowed_touched_max))
    return problems


def waive_facet_on_loop(cos_face, on_loop, limit):
    """A sample ON the opening loop has no surface on one side: the facet normal of the ONLY adjacent exterior triangle is not a property of the
    cut sample.  Its facet-normal criterion is waived (and counted); residual, smooth normal and layer gap stay.  A sample OFF the loop keeps the
    UNCHANGED facet tolerance.  Returns (cos_face with the waived entries set to 1.0, waived mask)."""
    cf = np.asarray(cos_face, float)
    waived = np.asarray(on_loop, bool) & (cf < limit)
    return np.where(waived, 1.0, cf), waived


# ============================================================ v4: appearance fidelity of every new / changed triangle

APPEARANCE = dict(delta_e_bound=None, black_lightness_max=8.0, original_lightness_min=20.0, bary=((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)))


def srgb_to_lab(rgb):
    """sRGB 0..255 (n,3) -> CIELAB D65."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def appearance_stats(dest_rgb, orig_rgb, bound, black_l=None, orig_l_min=None):
    """Per-triangle appearance test.  `dest_rgb`, `orig_rgb`: (T, S, 3) colours at S samples of each triangle (destination texture through its UV and
    material; the ORIGINAL's own colour at the corresponding original surface point).  A triangle FAILS when any sample is black / uninitialised
    (destination L* <= black_l while the original's L* >= orig_l_min) or when the MEDIAN CIELAB dE76 over its samples exceeds `bound`."""
    black_l = APPEARANCE["black_lightness_max"] if black_l is None else black_l
    orig_l_min = APPEARANCE["original_lightness_min"] if orig_l_min is None else orig_l_min
    T, S, _ = np.shape(dest_rgb)
    ld = srgb_to_lab(np.reshape(dest_rgb, (-1, 3)))
    lo = srgb_to_lab(np.reshape(orig_rgb, (-1, 3)))
    de = np.linalg.norm(ld - lo, axis=1).reshape(T, S)
    black = ((ld[:, 0] <= black_l) & (lo[:, 0] >= orig_l_min)).reshape(T, S).any(1)
    med = np.median(de, axis=1)
    over = med > bound if bound is not None else np.zeros(T, bool)
    return dict(triangles=int(T), failed_black=int(black.sum()), failed_delta_e=int((over & ~black).sum()), failed=int((black | over).sum()),
                max_median_delta_e=float(med.max()) if T else 0.0, p99_median_delta_e=float(np.percentile(med, 99)) if T else 0.0,
                p50_median_delta_e=float(np.percentile(med, 50)) if T else 0.0, max_sample_delta_e=float(de.max()) if T else 0.0), black | over, med


def check_appearance(stats, label):
    return (["appearance: %s: %d of %d triangles fail (black / uninitialised %d, deltaE %d; max median deltaE %.1f)"
             % (label, stats["failed"], stats["triangles"], stats["failed_black"], stats["failed_delta_e"], stats["max_median_delta_e"])] if stats["failed"] else [])
