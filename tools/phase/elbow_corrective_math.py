"""Pure-numpy geometry shared by elbow_corrective_key_z4a.py and its
regression tests. Split out of the writer (2026-11-02, Codex review of
commit 7b37c135) specifically so the test suite can import and call the
REAL production function instead of maintaining its own reimplementation
-- a duplicate copy cannot catch a regression introduced only in the
writer's own version. This module has no bpy and no
factory.supervisor.lease dependency, so it is importable unconditionally
(the writer script itself still asserts an inherited Blender-lease
transaction at its own module scope; that assertion stays there, not here).

RETRACTED MECHANISM (2026-11-02, never shipped, never committed): an
`unfold_displacement` function once lived here, nudging vertices toward a
locally-smoothed UpperArm/LowerArm weight-split blend to counteract the
inner-elbow self-intersection found this session. Two things invalidated
it in the same session: (1) Codex found the fold detector it was tuned
against compared a posed normal to a FIXED rest normal, which flags a
plain rigidly-rotated (not folded) triangle near 90-180 degrees of
rotation -- reproduced in scratchpad/repro_fold_detector_bug.py; (2) once
detect_fold_faces was corrected to the edge-adjacent comparison below
(immune to that false positive by construction), re-running the causal
test showed weight-split smoothing INCREASES the measured count (13 -> 21
-> 25 across increasing smoothing strength), the opposite of the original
claim. The weight-gradient-causes-the-fold hypothesis is REFUTED, not
merely unproven.

detect_fold_faces IS NOT AN INTERSECTION TEST (Codex, 2026-11-03, same
session): it measures local dihedral disagreement between edge-adjacent
faces -- a SHARP-ANGLE warning, nothing more. Reproduced three ground-
truth gaps (tests/unit/limbs/test_fold_detection.py): a non-intersecting
170-degree hinge (a real crease, never touching) scores severity 0.9848;
an ordinary closed convex TETRAHEDRON, which has zero folds and zero
intersections by construction, has all four of its faces flagged
(severity 0.333, from nothing more than its normal 109-degree dihedral
corners); and two triangles that ACTUALLY cross while sharing no vertex
are invisible to it, because it only ever looks at edge-adjacent pairs.
Keep it as a cheap sharp-angle indicator if useful; never again report
its counts as confirmed self-intersections.

The REAL, exact, already-existing self-intersection instrument for this
codebase is factory.qa.crossings.find_crossings (Gary's 2026-09-20 ruling:
a self-intersection is a deduplicated crossing between two NON-ADJACENT
faces; an adjacent-pair overlap is a separate "folded-neighbour"
diagnostic). Applying it to the elbow region (scratchpad/
validate_pinch_with_crossings.py) confirms the pinch IS a genuine,
non-adjacent, pose-time-only self-intersection (20-34 true crossings per
side/pose, zero at rest, zero regardless of which corrective state) --
this time with ground truth, not a proxy. No new intersection code was
written here; factory.qa.crossings already existed and is reused as-is.
"""
from __future__ import annotations

import numpy as np


def face_normal_newell(poly_verts, V):
    """Newell's-method face normal (robust for quads/ngons, not just tris)."""
    n = np.zeros(3)
    m = len(poly_verts)
    for k in range(m):
        v0 = V[poly_verts[k]]
        v1 = V[poly_verts[(k + 1) % m]]
        n += np.cross(v0, v1)
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-12 else n


def build_face_adjacency(faces):
    """face_index -> set of face_indices sharing at least one EDGE (two
    consecutive vertices of the polygon, in winding order)."""
    edge_owner = {}
    adjacency = {fi: set() for fi in range(len(faces))}
    for fi, verts in enumerate(faces):
        m = len(verts)
        for k in range(m):
            a, b = verts[k], verts[(k + 1) % m]
            key = (a, b) if a < b else (b, a)
            for other in edge_owner.get(key, ()):
                adjacency[fi].add(other)
                adjacency[other].add(fi)
            edge_owner.setdefault(key, []).append(fi)
    return adjacency


def detect_fold_faces(X, faces, face_adjacency, region_face_idx):
    """NOT AN INTERSECTION TEST -- a SHARP LOCAL DIHEDRAL ANGLE warning
    only. Faces among region_face_idx whose posed normal is nearly
    OPPOSITE an EDGE-ADJACENT neighbour face's own posed normal. Flags a
    local region that turned sharply relative to its own immediate
    neighbours -- which a real self-intersecting fold always does, but so
    does a perfectly ordinary sharp convex corner or a tight-but-clear
    crease that never touches itself. Do not report its counts as
    "confirmed self-intersections" (see the module docstring for the
    tetrahedron/170-degree-hinge/non-adjacent-crossing ground-truth gaps
    this was found to have). For an actual intersection verdict use
    factory.qa.crossings.find_crossings instead.

    Deliberately does NOT compare against any fixed rest/global reference
    frame. Codex found (2026-11-02) that the earlier version did exactly
    that (posed normal vs. a fixed rest normal) and flagged a single
    undeformed triangle, rigidly rotated 120 degrees with unchanged edges
    and no intersection, as "folded" at severity ~0.5 -- reproduced in
    scratchpad/repro_fold_detector_bug.py and in
    test_negative_control_rigid_rotation_120deg_is_not_flagged below.
    Comparing two EDGE-ADJACENT faces' posed normals to EACH OTHER is
    immune to THAT specific false positive by construction: a rigid
    rotation, however large, applied to the whole local neighbourhood
    preserves the angle between any two vectors it transforms together (an
    isometry preserves all dot products), so two adjacent faces that were
    aligned at rest stay aligned under any shared rigid rotation. It is
    NOT immune to ordinary sharp curvature (a tetrahedron corner) or to a
    sharp-but-non-touching crease, which is exactly why it is a warning,
    not a verdict.

    Returns {face_index: severity}, severity = max(0, -dot) over that
    face's adjacent neighbours, in (0, 1], larger = sharper local angle.
    """
    normals = {fi: face_normal_newell(faces[fi], X) for fi in region_face_idx}
    flips = {}
    for fi in region_face_idx:
        worst = 0.0
        for nb in face_adjacency.get(fi, ()):
            nb_normal = normals.get(nb)
            if nb_normal is None:
                nb_normal = face_normal_newell(faces[nb], X)
            d = float(normals[fi] @ nb_normal)
            if d < 0.0 and -d > worst:
                worst = -d
        if worst > 0.0:
            flips[fi] = worst
    return flips


def resolve_crossings_displacement(X, faces, region_face_idx, step_m=0.0004,
                                    iterations=15, max_disp_m=0.004,
                                    candidate_pairs_fn=None):
    """Reduce GENUINE non-adjacent self-intersections (factory.qa.crossings.
    find_crossings -- the real, exact, already-existing instrument, Gary's
    2026-09-20 ruling: a self-intersection is a deduplicated crossing
    between two NON-ADJACENT faces) by pushing each crossing pair's own
    faces apart along the line between their centroids, a small bounded
    step at a time, re-measuring TRUE crossings fresh every iteration
    (a pair resolving can bring a different pair into contact) and keeping
    the best iterate seen -- never a fixed iteration budget trusted blind.

    This exists because detect_fold_faces above is NOT an intersection
    test (see its docstring) and a correction mechanism built on it
    (the retracted unfold_displacement) was tuned against the wrong
    signal entirely. This function is gated and accepted ONLY by the real
    crossing count, never by sharp-angle severity or edge-stretch alone
    (edge-stretch is still checked by the caller as an invariant, same as
    every other term in this module, but is not what decides success
    here).

    CANDIDATE PAIRS MATTER (found 2026-11-03, the SAME session, after
    first shipping this with candidate_pairs=None): find_crossings's own
    brute-force all-pairs path has a latent false-positive bug in
    triangles_cross for widely-separated, non-touching pairs -- on this
    exact elbow region it inflated 28 genuine crossings into 286. Feeding
    it only BROAD-PHASE-OVERLAPPING candidate pairs (what
    scratchpad/validate_pinch_with_crossings.py did, and what the module's
    own docstring recommends: "a BVH, or None for the brute-force
    all-pairs test used by the FIXTURES" -- fixtures, not real meshes)
    avoids the bug by never handing it a pair that could trigger it. A
    pure-numpy AABB pre-filter was tried and measured STILL letting
    95 of 286 through (looser than Blender's own BVH, which gives the
    correct 28) -- not good enough. `candidate_pairs_fn(V, F)` is
    therefore INJECTABLE: the caller (the writer, which has bpy) supplies
    a BVHTree-based filter; the default here (plain brute-force) is only
    safe for the tiny, synthetic, 1-2-triangle cases this module's own
    tests use, where there is only one possible pair regardless of
    filtering and the bug cannot manifest.

    faces: list of per-polygon vertex-index lists (GLOBAL indexing, same
    convention as detect_fold_faces/build_face_adjacency).
    region_face_idx: candidate face indices to resolve crossings within
    (should be a TIGHT region around the joint, not the whole arm, for
    the same reason detect_fold_faces needs one -- see the writer's own
    region-scoping note).

    Returns (displacement array shaped like X, detail dict).
    """
    from factory.qa.crossings import find_crossings

    region_faces = [faces[fi] for fi in region_face_idx]
    local_vid = sorted(set(v for f in region_faces for v in f))
    remap = {v: k for k, v in enumerate(local_vid)}
    local_F = [[remap[v] for v in f] for f in region_faces]

    def crossing_count(Xlocal):
        pairs = candidate_pairs_fn(Xlocal, local_F) if candidate_pairs_fn else None
        return find_crossings(Xlocal, local_F, candidate_pairs=pairs)

    cur_local = X[local_vid].copy()
    baseline = crossing_count(cur_local)
    detail = {"baseline_crossings": baseline.unique_nonadjacent,
              "final_crossings": baseline.unique_nonadjacent, "iterations_used": 0}
    if baseline.unique_nonadjacent == 0:
        return np.zeros_like(X), detail

    best_local = cur_local.copy()
    best_count = baseline.unique_nonadjacent
    for it in range(iterations):
        cur = crossing_count(cur_local)
        if cur.unique_nonadjacent == 0:
            break
        disp = np.zeros_like(cur_local)
        cnt = np.zeros(len(cur_local))
        for fa, fb in cur.crossings:
            ca = cur_local[local_F[fa]].mean(axis=0)
            cb = cur_local[local_F[fb]].mean(axis=0)
            axis_vec = ca - cb
            n = np.linalg.norm(axis_vec)
            if n < 1e-9:
                # Degenerate: the two crossing faces' centroids coincide
                # (can happen when the crossing point sits near both
                # triangles' own centres) -- fall back to face A's own
                # normal as a reasonable separating direction rather than
                # silently skipping the pair.
                axis_vec = face_normal_newell(local_F[fa], cur_local)
                n = np.linalg.norm(axis_vec)
                if n < 1e-9:
                    continue
            axis_vec = axis_vec / n
            for v in local_F[fa]:
                disp[v] += axis_vec
                cnt[v] += 1
            for v in local_F[fb]:
                disp[v] -= axis_vec
                cnt[v] += 1
        mask = cnt > 0
        if not np.any(mask):
            break
        disp[mask] = disp[mask] / cnt[mask, None]
        norms = np.linalg.norm(disp, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1.0
        cur_local = cur_local + (disp / norms) * step_m
        new_count = crossing_count(cur_local).unique_nonadjacent
        detail["iterations_used"] = it + 1
        if new_count < best_count:
            best_count = new_count
            best_local = cur_local.copy()
            detail["final_crossings"] = best_count

    disp_full = np.zeros_like(X)
    for k, v in enumerate(local_vid):
        disp_full[v] = best_local[k] - X[v]
    norms = np.linalg.norm(disp_full, axis=1, keepdims=True)
    too_big = norms[:, 0] > max_disp_m
    if np.any(too_big):
        disp_full[too_big] = disp_full[too_big] / norms[too_big] * max_disp_m
    detail["max_disp_mm"] = float(np.linalg.norm(disp_full, axis=1).max() * 1000.0) if len(disp_full) else 0.0

    # Codex found (2026-11-03) that final_crossings up to this point is
    # measured against best_local -- the UNCAPPED iterate -- while the
    # displacement actually being returned is disp_full AFTER the
    # max_disp_m cap above, which can be a materially smaller move. The
    # caller (the writer's own acceptance gate) trusted this count
    # directly, so a capped case could report success on geometry it
    # never checked. Re-measure on the real, final, capped local
    # positions -- the geometry this function actually hands back.
    final_local = X[local_vid] + disp_full[local_vid]
    detail["final_crossings"] = crossing_count(final_local).unique_nonadjacent
    return disp_full, detail


def radial_taper_displacement(X, region_idx, up_w, lo_w, pose, side, bend_deg,
                               taper_m, feather_m):
    """A full-circumference radial pull-in (a "waist") at the joint,
    posed/bend-driven and zero at rest -- unlike sculpt_displacement's
    one-sided flexor-crease/extensor-bump push, this acts the SAME amount
    all the way around the limb's cross-section, so it reads from ANY
    camera angle instead of depending on which side of the bend happens
    to face a particular camera.

    Motivation (2026-11-02): matched renders of the existing one-sided
    sculpt from the camera angle matching Gary's own reviewed evidence
    showed no visible difference with the corrective ON vs OFF, even after
    more than doubling its magnitude -- traced to the pose itself (the
    forearm crosses in front of the torso) putting the crease on the far/
    occluded side and leaving the bump not usefully facing the camera
    either. A full-circumference taper is not subject to that: it
    disturbs the OUTLINE/shading at every point of the cross-section, so
    it cannot be rendered invisible by which side a given camera happens
    to see. This is the originally-named "untried alternative" from the
    anatomical diagnostic (docs/r14/evidence/ship-unity/
    z4a-arm-and-clothing-residuals.json), which separately found no
    natural waist in the REST surface at all.

    pose: dict of 4x4 pose matrices keyed by bone name (lbs_sim.pose_bones
    convention); must contain side+"UpperArm"/"LowerArm"/"Hand".
    region_idx: indices into X/up_w/lo_w to displace (others left at 0).
    up_w/lo_w: per-vertex UpperArm/LowerArm skin weight, used only to pick
    which segment's own axis defines the axial (feather) direction.
    taper_m: maximum radial pull-in at full bend, in metres (applied at
    EVERY point of the circumference, not gated by direction).
    feather_m: Gaussian feather half-width along the limb axis, in metres.
    """
    J = np.array(pose[side + "LowerArm"])[:3, 3]
    Ua = np.array(pose[side + "UpperArm"])[:3, 3]
    Ha = np.array(pose[side + "Hand"])[:3, 3]
    taper = taper_m * np.sin(np.radians(bend_deg) / 2.0)
    disp = np.zeros_like(X)
    if taper <= 0.0:
        return disp
    for i in region_idx:
        axial_hat = (Ua - J) if up_w[i] >= lo_w[i] else (Ha - J)
        axial_hat = axial_hat / np.linalg.norm(axial_hat)
        v = X[i] - J
        s = v @ axial_hat
        perp = v - s * axial_hat
        r = np.linalg.norm(perp)
        if r < 1e-6:
            continue
        feather = np.exp(-0.5 * (s / feather_m) ** 2)
        pull = min(taper * feather, 0.5 * r)  # never pull past the axis
        disp[i] = -pull * (perp / r)
    return disp


def sculpt_displacement(X, region_idx, up_w, lo_w, pose, side, bend_deg,
                         crease_m, bump_m, feather_m):
    """Deliberate flexor-crease / extensor-bump displacement on top of the
    relaxed posed surface X, defined from the REAL posed bone transforms so
    the inside/outside of the bend is correct under twist by construction.

    pose: dict of 4x4 pose matrices keyed by bone name (lbs_sim.pose_bones
    convention); must contain side+"UpperArm"/"LowerArm"/"Hand".
    region_idx: indices into X/up_w/lo_w to displace (others left at 0).
    up_w/lo_w: per-vertex UpperArm/LowerArm skin weight, used only to pick
    which segment's own axis defines the axial (feather) direction for that
    vertex.
    """
    J = np.array(pose[side + "LowerArm"])[:3, 3]
    Ua = np.array(pose[side + "UpperArm"])[:3, 3]
    Ha = np.array(pose[side + "Hand"])[:3, 3]
    a = (Ua - J) / np.linalg.norm(Ua - J)
    b = (Ha - J) / np.linalg.norm(Ha - J)
    m = a + b
    mn = np.linalg.norm(m)
    if mn < 1e-6:
        return np.zeros_like(X)
    m_hat = m / mn
    crease = crease_m * np.sin(np.radians(bend_deg) / 2.0)
    bump = bump_m * np.sin(np.radians(bend_deg) / 2.0)
    disp = np.zeros_like(X)
    for i in region_idx:
        axial_hat = (Ua - J) if up_w[i] >= lo_w[i] else (Ha - J)
        axial_hat = axial_hat / np.linalg.norm(axial_hat)
        v = X[i] - J
        s = v @ axial_hat
        perp = v - s * axial_hat
        r = np.linalg.norm(perp)
        if r < 1e-6:
            continue
        cosphi = float((perp @ m_hat) / r)
        feather = np.exp(-0.5 * (s / feather_m) ** 2)
        f, g = max(cosphi, 0.0), max(-cosphi, 0.0)
        disp[i] = -feather * (crease * f + bump * g) * m_hat
    return disp
