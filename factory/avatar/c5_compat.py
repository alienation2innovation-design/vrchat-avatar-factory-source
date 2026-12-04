"""Pre-writer COMPATIBILITY GATE for the unified body (director, 2026-10-14).

Runs on a template + retarget BEFORE any sub-candidate is generated.  A failure stops the lane; no sub-candidate is spent.  Pure functions: metrics in, problem list out.

Region profiles (shoulder_problems, head_problems) measure only what their writer touches; compat_problems is the whole-body profile (hands and tail included).
Chirality is implemented for the shoulder profile (chirality_ok); per-digit chirality is NOT checked here. Stretch is the MAX edge stretch only: no p99 claim is made.

Measures (each independent of the wrap, because after a projection wrap the production->reference distance is ~0 by construction):
  semantic anatomy  - digits per hand == 5, every digit has its own bone chain
  reverse coverage  - reference->retargeted-template distance BEFORE wrapping, p90 per region (body, hands, shoulders), tail excluded or modelled
  shoulder offset   - distance from the retargeted shoulder/deltoid surface to the reference deltoid mass (max over the region)
  stretch           - worst (max) edge stretch of the retargeted template vs the template rest
  triangle budget   - predicted triangles after the planned subdivision, inside the handoff budget
"""
from __future__ import annotations

import numpy as np

LIMITS = {
    "digits_per_hand": 5,
    "reverse_p90_body_mm": 2.0,
    "reverse_p90_hands_mm": 1.5,
    "shoulder_offset_max_mm": 15.0,
    "stretch_max": 2.5,
    "tri_budget": (30000, 40000),
}


def predicted_tris(n_quads: int, n_tris: int, subdivisions: int = 1) -> int:
    q, t = n_quads, n_tris
    for _ in range(subdivisions):
        q, t = q * 4 + t * 3, 0
    return q * 2 + t


def reverse_distance_mm(ref_pts, surf_pts, q=90):
    """percentile of nearest distance from each reference point to the candidate surface samples"""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(surf_pts).query(ref_pts)
    return float(np.percentile(d, q) * 1000.0), float(d.max() * 1000.0)


def compat_problems(m: dict, limits: dict = LIMITS) -> list:
    p = []
    for side in ("Left", "Right"):
        if m.get("digits", {}).get(side) != limits["digits_per_hand"]:
            p.append(f"semantic anatomy: {side} hand has {m.get('digits', {}).get(side)!r} separately weighted digit chains, need {limits['digits_per_hand']}")
    if m.get("missing_digit_bones"):
        p.append(f"semantic anatomy: template lacks digit bones {sorted(m['missing_digit_bones'])}")
    if m.get("tail_modelled") is not True:
        p.append("reverse coverage: the tail is not modelled, so reference coverage near the tail root is unmeasurable")
    for k, lim, lab in (("reverse_p90_body_mm", limits["reverse_p90_body_mm"], "body"), ("reverse_p90_hands_mm", limits["reverse_p90_hands_mm"], "hands")):
        v = m.get(k)
        if v is None:
            p.append(f"reverse coverage: {lab} not measured")
        elif v > lim:
            p.append(f"reverse coverage: {lab} p90 {v:.1f} mm > {lim} mm")
    so = m.get("shoulder_offset_max_mm")
    if so is None or so > limits["shoulder_offset_max_mm"]:
        p.append(f"shoulder offset: {so} mm > {limits['shoulder_offset_max_mm']} mm")
    if m.get("stretch_max") is None or m["stretch_max"] > limits["stretch_max"]:
        p.append(f"stretch: max {m.get('stretch_max')} > {limits['stretch_max']}")
    lo, hi = limits["tri_budget"]
    t = m.get("predicted_tris")
    if t is None or not (lo <= t <= hi):
        p.append(f"triangle budget: predicted {t} outside {lo}-{hi}")
    return p


def chirality_ok(left_pts, right_pts, left_sign=1.0) -> bool:
    """Left-side geometry sits on the +X side (character convention `left_sign`), Right on the other, and the two centroids are more than 10 cm apart."""
    lx, rx = float(np.mean(np.asarray(left_pts)[:, 0])), float(np.mean(np.asarray(right_pts)[:, 0]))
    return lx * left_sign > 0 > rx * left_sign and abs(lx - rx) > 0.10


def shoulder_problems(m: dict, limits: dict = LIMITS) -> list:
    """Shoulder/deltoid profile: source coverage, offset, topology/stretch, chirality, budget.  Hands and tail are not required."""
    p = []
    v = m.get("reverse_p90_shoulder_mm")
    if v is None or v > limits["reverse_p90_body_mm"]:
        p.append(f"shoulder source coverage: reverse p90 {v} mm > {limits['reverse_p90_body_mm']} mm")
    so = m.get("shoulder_offset_max_mm")
    if so is None or so > limits["shoulder_offset_max_mm"]:
        p.append(f"shoulder offset: {so} mm > {limits['shoulder_offset_max_mm']} mm")
    if m.get("stretch_max") is None or m["stretch_max"] > limits["stretch_max"]:
        p.append(f"stretch: max {m.get('stretch_max')} > {limits['stretch_max']}")
    if m.get("non_manifold_edges") != 0:
        p.append(f"topology: non-manifold edges {m.get('non_manifold_edges')!r}, need 0")
    if m.get("chirality_ok") is not True:
        p.append("chirality: Left/Right shoulder geometry not verified on the correct sides")
    t = m.get("predicted_tris")
    lo, hi = limits["tri_budget"]
    if t is None or not (lo <= t <= hi):
        p.append(f"triangle budget: predicted {t} outside {lo}-{hi}")
    return p


def head_problems(m: dict) -> list:
    """Head profile: interface compatibility and identity preservation (the source hash is checked by writer_gate)."""
    p = []
    if m.get("ring_vertex_count_match") is not True:
        p.append("interface: head cut ring and body neck ring vertex counts not verified equal")
    g = m.get("ring_gap_max_mm")
    if g is None or g > 0.01:
        p.append(f"interface: neck ring snap gap {g} mm > 0.01 mm")
    if m.get("shape_keys_preserved") is not True:
        p.append("identity: LB-FACE1 shape keys not verified preserved")
    return p


# Amended 2026-10-14 (torso lane, evidence docs/r14/evidence/base-v1/candidate5/torso): the foundation's neck-torso (0.5 m neck ring) + shoulder-left/right rings do not partition the surface (deltoid/trapezius/clavicle belong to
# neck-shoulders and the template cannot carry that shoulder girdle).  The torso patch's upper boundary is ONE closed loop - the clavicle-level plane section joined to the two shoulder-joint plane sections ("upper-girdle") -
# where neck-shoulders begins; hips and tail root as in the foundation.
TORSO_INTERFACES = ("upper-girdle", "hip-left", "hip-right", "tail-root")
TORSO_LIMITS = {"reverse_p90_skin_mm": 2.0, "silhouette_p95_mm": 5.0, "stretch_max": 2.5, "tri_alloc": (20000, 35000), "iface_planar_mm": 1.0, "ring_snap_max_mm": 10.0, "min_skin_targets": 10000, "boundary_edges_per_ring_tol": 0,
                "invalid_normal_fraction": 0.002,
                "wrap_bound_reached_fraction": 0.98,
                "derived_source_normal_mean_dot": 0.9,
                "relief_rms_ratio": (0.75, 1.35), "relief_corr_front": 0.88, "relief_corr_back": 0.75, "relief_fold_max": 0.02,
                # Reused from the frozen region-retopology interface standard:
                # accepted technical loft 18/37 deg; guard limits 30/60 deg.
                "authored_seam_dihedral_p95_deg": 30.0, "authored_seam_dihedral_max_deg": 60.0}


def torso_problems(m: dict, limits: dict = TORSO_LIMITS, bake_gates: bool = True) -> list:
    """Torso/back/pelvis profile: source coverage on EXPOSED-SKIN faces, silhouette deviation, topology (boundary edges only on the declared interface rings), non-manifold, max stretch, triangle allocation,
    chirality, and every outgoing interface (neck-torso, shoulders, hips, tail root).  Hands and head geometry are not required."""
    p = []
    v = m.get("reverse_p90_skin_mm")
    if v is None or v > limits["reverse_p90_skin_mm"]:
        p.append(f"source coverage (exposed skin): reverse p90 {v} mm > {limits['reverse_p90_skin_mm']} mm")
    if (m.get("skin_targets_measured") or 0) < limits["min_skin_targets"]:
        p.append(f"source coverage: only {m.get('skin_targets_measured')!r} clean exposed-skin source points measured, need >= {limits['min_skin_targets']} (about 0.06 m2 at 2.5 mm spacing)")
    invalid_fraction = m.get("invalid_normal_fraction")
    if not bake_gates:                             # bake-at-assembly (2026-10-19): bake validity and reach are assembly gates (build_order.ASSEMBLY_GATE_ROWS), not region gates
        pass
    elif (invalid_fraction is None or
            invalid_fraction > limits["invalid_normal_fraction"]):
        p.append(
            "bake: invalid normal texels "
            f"{m.get('invalid_normal_texels')!r}, fraction "
            f"{invalid_fraction!r} > {limits['invalid_normal_fraction']}")
    reached = m.get("wrap_bound_reached_fraction")
    if bake_gates and (reached is None or reached < limits["wrap_bound_reached_fraction"]):
        p.append(
            f"bake: wrap-bound bake reach {reached!r} < "
            f"{limits['wrap_bound_reached_fraction']}")
    strip = m.get("transition_strip")
    if not strip or strip.get("rings") != 4 or not strip.get("faces"):
        p.append("transition strip: four-ring derived/authored boundary was not measured")
    else:
        p95 = strip.get("dihedral_p95_deg")
        mx = strip.get("dihedral_max_deg")
        ratio = strip.get("vertex_edge_ratio_max")
        tiny = strip.get("tiny_face_count")
        if p95 is None or p95 > limits["authored_seam_dihedral_p95_deg"]:
            p.append(f"transition strip dihedral p95 {p95!r} > {limits['authored_seam_dihedral_p95_deg']} deg")
        if mx is None or mx > limits["authored_seam_dihedral_max_deg"]:
            p.append(f"transition strip dihedral max {mx!r} > {limits['authored_seam_dihedral_max_deg']} deg")
        if ratio is None or ratio > 4.0:
            p.append(f"transition strip local edge ratio {ratio!r} > 4.0")
        if tiny is None or tiny != 0:
            p.append(f"transition strip tiny faces {tiny!r}, need 0 below 1e-7 m2")
    socket = m.get("authored_socket")
    declared_sockets = m.get("authored_socket_regions")
    if declared_sockets is not None and not declared_sockets:
        pass        # the derivation contract declares NO authored socket (the tail root is an open ring): there is nothing to measure
    elif not socket:
        p.append("authored tail socket: measurements missing")
    else:
        if socket.get("status") != "AUTHORED_SOCKET":
            p.append(f"authored tail socket: status {socket.get('status')!r}, need AUTHORED_SOCKET")
        planar = socket.get("ring_planarity_mm")
        if planar is None or planar > 1.0:
            p.append(f"authored tail socket ring planarity {planar!r} mm > 1.0 mm")
        collar = socket.get("collar_dihedral_p95_deg")
        if collar is None or collar > 30.0:
            p.append(f"authored tail socket collar dihedral p95 {collar!r} > 30 deg")
        boundary = socket.get("non_ring_boundary_edges")
        if boundary is None or boundary != 0:
            p.append(f"authored tail socket non-ring boundary edges {boundary!r}, need 0")
        clearance = socket.get("pelvis_clearance_mm")
        if clearance is None or clearance < 2.0:
            p.append(f"authored tail socket pelvis clearance {clearance!r} mm < 2.0 mm")
    stray = m.get("stray_geometry")
    if not stray:
        p.append("stray geometry: component and cut-plane fragment checks missing")
    else:
        components = stray.get("connected_components")
        if components != 1:
            p.append(f"stray geometry: connected components {components!r}, need exactly 1")
        cut_faces = stray.get("cut_plane_stray_faces")
        if cut_faces != 0:
            p.append(f"stray geometry: cut-plane stray faces {cut_faces!r}, need 0")
    sv = m.get("silhouette_p95_mm")
    if sv is None or sv > limits["silhouette_p95_mm"]:
        p.append(f"silhouette/form: front+side silhouette p95 deviation {sv} mm > {limits['silhouette_p95_mm']} mm")
    if m.get("non_manifold_edges") != 0:
        p.append(f"topology: non-manifold edges {m.get('non_manifold_edges')!r}, need 0")
    if m.get("winding_same_direction_edges") != 0:
        p.append(f"topology: {m.get('winding_same_direction_edges')!r} edges are used twice in the same direction (inconsistent face winding: flipped normals, a crease the counts never see), need 0")
    disagreeing = m.get("winding_disagreeing_faces")
    if disagreeing is not None and disagreeing != 0:
        p.append(f"orientation: {disagreeing!r} faces in {m.get('winding_disagreeing_patches')!r} patches disagree with their edge neighbours "
                 "(a flipped patch the whole-mesh normal agreement below cannot see), need 0")
    normal_dot = m.get("derived_source_normal_mean_dot")
    if normal_dot is None or normal_dot < limits["derived_source_normal_mean_dot"]:
        p.append(
            "orientation: derived-face mean normal agreement with the bound "
            f"source is {normal_dot!r}, need >= {limits['derived_source_normal_mean_dot']}")
    volume = m.get("ring_closed_signed_volume_m3")
    if volume is None or volume <= 0:
        p.append(
            f"orientation: ring-closed signed volume is {volume!r} m3, need > 0")
    ifs = m.get("interfaces") or {}
    ring_edges = 0
    for name in TORSO_INTERFACES:
        r = ifs.get(name)
        if not r:
            p.append(f"interface {name}: missing")
            continue
        ring_edges += int(r.get("vertex_count", 0))
        if r.get("closed") is not True or r.get("planar_dev_mm") is None or r["planar_dev_mm"] > limits["iface_planar_mm"] or not r.get("vertex_count"):
            p.append(f"interface {name}: not a closed, planar, populated ring (closed={r.get('closed')!r}, planar_dev_mm={r.get('planar_dev_mm')!r}, n={r.get('vertex_count')!r})")
    sn = m.get("ring_snap_max_mm")
    if sn is None or sn > limits["ring_snap_max_mm"]:
        p.append(f"interface: planarising the rings moved a vertex {sn} mm > {limits['ring_snap_max_mm']} mm (the cut is not a clean section)")
    if m.get("boundary_edges") != ring_edges:
        p.append(f"topology: {m.get('boundary_edges')!r} boundary edges, expected exactly the {ring_edges} interface-ring edges")
    if m.get("stretch_measured_on") != "extracted_source_surface_rest_edges":
        p.append(f"stretch: measured on {m.get('stretch_measured_on')!r}, not against the extracted source surface's own rest edges")
    if not m.get("stretch_source_sha256"):
        p.append("stretch: source-surface reference sha256 is missing")
    if m.get("stretch_max") is None or m["stretch_max"] > limits["stretch_max"]:
        p.append(f"stretch: max {m.get('stretch_max')} > {limits['stretch_max']}")
    lo, hi = limits["tri_alloc"]
    t = m.get("tris")
    if t is None or not (lo <= t <= hi):
        p.append(f"triangle allocation: {t} outside the torso allocation {lo}-{hi}")
    p += relief_problems(m.get("relief"), limits)
    if m.get("chirality_ok") is not True:
        p.append("chirality: Left/Right interfaces not verified on the correct sides")
    return p


def relief_problems(rel, limits: dict = TORSO_LIMITS) -> list:
    """Preserved anatomical relief (rectus blocks, linea alba, transverse separations, oblique transitions) against the bound source.  Point-to-surface distance cannot see a flattened abdomen, so the high-pass relief of the
    candidate must keep the source's amplitude (RMS ratio) AND pattern (correlation) in every anatomical band, and the surface must not be crumpled (fold fraction).  An unmeasured band is a failure, never a pass."""
    if not rel:
        return ["relief: preserved anatomical relief was not measured (a flattened abdomen would pass every other check)"]
    if rel.get("authority_partition_version") != 1:
        return ["relief: construction authority was not partitioned; derived skin, the two-edge authored boundary and authored skin must be measured separately"]
    p = []
    lo, hi = limits["relief_rms_ratio"]
    for name in ("abdomen_front", "midline_abdomen", "chest_front", "obliques_front", "back"):
        r = rel.get(name)
        scored = (r or {}).get("scored")
        if not scored or scored.get("rms_ratio") is None or scored.get("corr") is None:
            p.append(f"relief {name}: derived interior is unmeasurable - cannot be passed unmeasured")
            continue
        cmin = limits["relief_corr_back"] if name == "back" else limits["relief_corr_front"]
        if not (lo <= scored["rms_ratio"] <= hi):
            p.append(f"relief {name}: derived-interior RMS ratio {scored['rms_ratio']} outside {lo}-{hi} (1.0 = the source's relief amplitude preserved)")
        if scored["corr"] < cmin:
            p.append(f"relief {name}: derived-interior pattern correlation {scored['corr']} < {cmin} (the source's blocks and separations are not where the source has them)")
        ff = scored.get("fold_fraction")
        if ff is None or ff > limits["relief_fold_max"]:
            p.append(f"relief {name}: derived-interior fold fraction {ff} > {limits['relief_fold_max']} (crumpled or layered source-derived surface)")
        transition = r.get("authored_transition") or {}
        if transition.get("transition_band_edges", 0):
            p95 = transition.get("transition_band_dihedral_p95_deg")
            mx = transition.get("transition_band_dihedral_max_deg")
            if p95 is None or p95 > limits["authored_seam_dihedral_p95_deg"]:
                p.append(f"relief {name}: authored transition-band dihedral p95 {p95} deg > {limits['authored_seam_dihedral_p95_deg']} deg")
            if mx is None or mx > limits["authored_seam_dihedral_max_deg"]:
                p.append(f"relief {name}: authored transition-band dihedral max {mx} deg > {limits['authored_seam_dihedral_max_deg']} deg")
            continue
        if transition.get("shared_seam_edges", 0):
            if transition.get("open_authored_boundary_edges") != 0:
                p.append(f"relief {name}: authored transition has {transition.get('open_authored_boundary_edges')!r} open boundary edges, need 0")
            p95 = transition.get("seam_dihedral_p95_deg")
            mx = transition.get("seam_dihedral_max_deg")
            if p95 is None or p95 > limits["authored_seam_dihedral_p95_deg"]:
                p.append(f"relief {name}: authored-to-derived seam dihedral p95 {p95} deg > {limits['authored_seam_dihedral_p95_deg']} deg")
            if mx is None or mx > limits["authored_seam_dihedral_max_deg"]:
                p.append(f"relief {name}: authored-to-derived seam dihedral max {mx} deg > {limits['authored_seam_dihedral_max_deg']} deg")
    return p


RENDER_RELIEF_LIMITS = {"rms_ratio": (0.75, 1.35), "corr": 0.88, "bands": ("abdomen_front", "midline_navel", "chest_front", "obliques_front")}


def render_relief_problems(rel, limits: dict = RENDER_RELIEF_LIMITS) -> list:
    """The RENDERED relief gate (torso spec directive rev 3): source clay vs candidate clay-with-baked-normal, same camera and lighting, high-pass luminance inside the declared anatomical rectangles.  An unmeasured band fails."""
    if not rel:
        return ["rendered relief: not measured"]
    p = []
    lo, hi = limits["rms_ratio"]
    for b in limits["bands"]:
        r = rel.get(b)
        if not r or r.get("rms_ratio") is None or r.get("corr") is None:
            p.append(f"rendered relief {b}: unmeasurable (too few opaque pixels)")
            continue
        if not (lo <= r["rms_ratio"] <= hi):
            p.append(f"rendered relief {b}: RMS ratio {r['rms_ratio']} outside {lo}-{hi}")
        if r["corr"] < limits["corr"]:
            p.append(f"rendered relief {b}: correlation {r['corr']} < {limits['corr']}")
    return p
