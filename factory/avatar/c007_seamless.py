"""Host-plan construction and frozen gates for the seamless c007 torso.

The c007 profile derives one surface and leaves the tail root open.  It does
not reinterpret historical socket candidates; callers must opt in with the
``C007_SEAMLESS_TORSO`` construction profile.
"""
from __future__ import annotations

import numpy as np
import hashlib

from factory.avatar import region_derive as R


PROFILE = "C007_SEAMLESS_TORSO"
UNDER_GARMENT_ZONE = "DERIVED_UNDER_GARMENT_OFFSET"
EXPOSED_ZONE = "DERIVED_EXPOSED_SKIN"
RIM_ZONE = "SOURCE_RIM_RESAMPLED"
HEM_BRIDGE_ZONE = "HEM_BRIDGE"
AUTHORED_UNDER_GARMENT_LOFT = "AUTHORED_UNDER_GARMENT_LOFT"
HEM_POCKET_DETECTOR_VERSION = "hem-pocket/1"


def detect_hem_pocket(source, garment_zone, *,
                      presence_depth_threshold_mm=15.0) -> dict:
    """Measure a tucked garment/skin interface from the resolved source.

    ``garment_zone`` is a face mask.  Only edges shared by one garment face
    and one skin face contribute, so unrelated colour boundaries and detached
    components cannot manufacture a pocket depth.
    """
    points = np.asarray(source["vertices"], float)
    triangles = np.asarray(source["faces"], np.int64)
    garment = np.asarray(garment_zone, bool)
    if len(garment) != len(triangles):
        raise ValueError("garment_zone must contain one value per face")
    edge_faces = {}
    for face_index, face in enumerate(triangles):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                int(face_index))
    interface_edges = []
    edge_gap = {}
    centroids = points[triangles].mean(axis=1)
    for edge, linked in edge_faces.items():
        if len(linked) != 2 or garment[linked[0]] == garment[linked[1]]:
            continue
        interface_edges.append(edge)
        edge_gap[edge] = float(np.linalg.norm(
            centroids[linked[0]] - centroids[linked[1]]))
    if not interface_edges:
        return {
            "detector_version": HEM_POCKET_DETECTOR_VERSION,
            "present": False, "hem_z_m": None, "depth_mm": 0.0,
            "two_sheet_gap_mm": 0.0, "interface_edge_count": 0,
            "presence_depth_threshold_mm":
                float(presence_depth_threshold_mm),
        }
    adjacency = {}
    for a, b in interface_edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    components, seen = [], set()
    for seed in adjacency:
        if seed in seen:
            continue
        stack, vertices = [seed], []
        seen.add(seed)
        while stack:
            vertex = stack.pop()
            vertices.append(vertex)
            for other in adjacency[vertex]:
                if other not in seen:
                    seen.add(other); stack.append(other)
        components.append(vertices)
    # The visible waistband is the highest substantial garment/skin boundary.
    # Robust 95/25 percentiles discard isolated rim spikes and sparse lower
    # continuations without carrying a source-specific millimetre literal.
    substantial = [row for row in components if len(row) >= 4] or components
    chosen = max(substantial, key=lambda row: (
        float(np.percentile(points[row, 2], 95)), len(row)))
    chosen_set = set(chosen)
    selected_edges = [edge for edge in interface_edges
                      if edge[0] in chosen_set and edge[1] in chosen_set]
    interface_vertices = np.asarray(sorted(chosen_set), np.int64)
    z = points[interface_vertices, 2]
    hem_z = float(np.percentile(z, 95))
    pocket_floor = float(np.percentile(z, 25))
    depth_mm = float((hem_z - pocket_floor) * 1000.0)
    gaps = [edge_gap[edge] for edge in selected_edges]
    gap_mm = float(np.median(gaps) * 1000.0) if gaps else 0.0
    return {
        "detector_version": HEM_POCKET_DETECTOR_VERSION,
        "present": bool(depth_mm >= float(presence_depth_threshold_mm)),
        "hem_z_m": hem_z,
        "depth_mm": depth_mm,
        "two_sheet_gap_mm": gap_mm,
        "interface_edge_count": int(len(selected_edges)),
        "interface_vertex_count": int(len(interface_vertices)),
        "z_min_m": float(z.min()), "z_max_m": float(z.max()),
        "pocket_floor_z_m": pocket_floor,
        "component_count": int(len(components)),
        "presence_depth_threshold_mm": float(presence_depth_threshold_mm),
    }


def _plane_loop(vertices, faces, z, *, tolerance_m=1e-9):
    """Return the one ordered boundary loop made by a horizontal cut."""
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    candidates = []
    for loop in D.boundary_loops_tri(np.asarray(faces, np.int64)):
        ids = np.asarray(loop, np.int64)
        deviation = float(np.max(np.abs(points[ids, 2] - float(z))))
        if deviation <= float(tolerance_m):
            candidates.append(list(map(int, loop)))
    if len(candidates) != 1:
        raise RuntimeError(
            f"pocket cut at z={z:.9f} produced {len(candidates)} planar loops")
    return candidates[0]


def cut_hem_pocket(vertices, faces, face_ids, *, z_hem,
                   half_gap_m=0.0015, skin_offset_m=None,
                   cloth_depth_m=None, snap_epsilon_m=0.0005) -> dict:
    """P2/P3: remove the hem pocket with two exact snap-then-split cuts."""
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    parents = np.asarray(face_ids, np.int64)
    if len(triangles) != len(parents):
        raise ValueError("face_ids must match faces")
    skin_offset = (float(half_gap_m) if skin_offset_m is None
                   else float(skin_offset_m))
    cloth_depth = (float(half_gap_m) if cloth_depth_m is None
                   else float(cloth_depth_m))
    upper = float(z_hem) + skin_offset
    lower = float(z_hem) - cloth_depth
    pieces = {}
    for name, z, keep in (("skin", upper, "pos"),
                          ("cloth", lower, "neg")):
        v2, f2, ids2, _ring, report = R.snap_then_split_plane_tri(
            points, triangles, parents, centre=[0.0, 0.0, z],
            normal=[0.0, 0.0, 1.0], keep=keep,
            snap_epsilon_m=float(snap_epsilon_m),
            discard_short_edge_m=0.0002)
        loop = _plane_loop(v2, f2, z)
        loop_points = v2[np.asarray(loop, np.int64)]
        pieces[name] = {
            "vertices": v2, "faces": f2, "face_ids": ids2,
            "hem_loop": loop,
            "hem_loop_vertex_count": int(len(loop)),
            "hem_planarity_mm": float(
                np.max(np.abs(loop_points[:, 2] - z)) * 1000.0),
            "cut_report": report,
        }

    tri_z = points[triangles, 2]
    touches_removed_slab = ((tri_z.min(axis=1) < upper) &
                            (tri_z.max(axis=1) > lower))
    removed = sorted(set(map(int, parents[touches_removed_slab])))
    return {
        **pieces,
        "z_hem_m": float(z_hem),
        "skin_cut_z_m": upper,
        "cloth_cut_z_m": lower,
        "vertical_gap_mm": round(float((upper - lower) * 1000.0), 12),
        "skin_offset_mm": float(skin_offset * 1000.0),
        "cloth_depth_mm": float(cloth_depth * 1000.0),
        "pocket_removed_face_ids": removed,
        "pocket_removed_face_ids_sha256": _ids_hash(removed),
    }


#: |dot(radial, vertex normal)| below this carries no inward/outward information (rev 5 D1).
OFFSET_SENSE_MIN_ALIGNMENT = 0.1


def stable_offset_sense(alignment, graph=None, *, min_alignment=OFFSET_SENSE_MIN_ALIGNMENT) -> np.ndarray:
    """Boolean flip mask: True where the radial direction must be reversed to follow the surface normal.

    Only a normal with a CLEAR inward sense (alignment < -min_alignment) reverses the direction.  Where the normal is
    (near) tangent to the radial direction the sign of the alignment is noise -- rev 5 D1 found two hem vertices at
    exactly 0.0 on the raw sheet that became -0.0001 / -0.0094 once their neighbours were smoothed -- so such a vertex
    keeps the radial direction as given (an inward inset) and can never be flipped by the noise."""
    return np.asarray(alignment, float) < -float(min_alignment)


#: an interface vertex may not move outward by more than this (metres).
OFFSET_INTERFACE_OUTWARD_TOLERANCE_M = 5e-5


def offset_radial_change_m(before, after) -> np.ndarray:
    """Per-vertex change of the radius about the z axis through the centroid (metres; negative = inward)."""
    before = np.asarray(before, float)
    after = np.asarray(after, float)
    centre = before.mean(axis=0)
    return (np.linalg.norm(after[:, :2] - centre[:2], axis=1) -
            np.linalg.norm(before[:, :2] - centre[:2], axis=1))


#: faces whose normal is within this |cosine| of tangent to the local radial carry no outward/inward information.
SHEET_AXIS_MIN_ALIGNMENT = 0.1
#: a component whose outward-facing share (faces with a clear sense) is below this is globally inverted;
#: between this and its complement the sign is ambiguous and the step refuses to guess.
SHEET_OUTWARD_MAJORITY = 0.5
SHEET_OUTWARD_AMBIGUITY_BAND = 0.05
#: horizontal link distance joining face centroids of one z-slab into one body tube (a torso, or one leg).
SHEET_AXIS_SLAB_M = 0.01
SHEET_AXIS_LINK_M = 0.03


def sheet_face_centroids(vertices, faces) -> np.ndarray:
    return np.asarray(vertices, float)[np.asarray(faces, np.int64)].mean(axis=1)


def _sheet_face_normals(vertices, faces) -> np.ndarray:
    tri = np.asarray(vertices, float)[np.asarray(faces, np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-18)[:, None]


def _sheet_edge_pairs(faces):
    """Manifold edges as (face_a, face_b, same_direction): same_direction True means the two faces traverse the shared
    edge the SAME way, i.e. their windings disagree across it."""
    tri = np.asarray(faces, np.int64)
    a = tri.ravel()
    b = np.roll(tri, -1, axis=1).ravel()
    owner = np.repeat(np.arange(len(tri)), 3)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * (int(tri.max()) + 1) + hi
    order = np.argsort(key, kind="stable")
    key_s, owner_s, fwd_s = key[order], owner[order], (a < b)[order]
    # edges used by exactly two faces
    count = np.bincount(np.unique(key_s, return_inverse=True)[1])
    inverse = np.unique(key_s, return_inverse=True)[1]
    start = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    two = count[inverse[start]] == 2
    first = start[two]
    return (owner_s[first], owner_s[first + 1], fwd_s[first] == fwd_s[first + 1])


def sheet_winding_classes(faces):
    """BFS two-colouring of the face adjacency by winding.

    Returns (component id per face, flip class per face, same-direction edge count, non-orientable conflicts).
    Within a component the flip class partitions the faces into the two mutually consistent groups; the smaller group
    is the set of faces that disagree with the rest."""
    from collections import deque
    tri = np.asarray(faces, np.int64)
    fa, fb, same = _sheet_edge_pairs(tri)
    nbr = [[] for _ in range(len(tri))]
    for x, y, s in zip(fa.tolist(), fb.tolist(), same.tolist()):
        nbr[x].append((y, s)); nbr[y].append((x, s))
    comp = np.full(len(tri), -1, np.int64)
    flip = np.zeros(len(tri), np.int8)
    conflicts = 0
    count = 0
    for root in range(len(tri)):
        if comp[root] != -1:
            continue
        comp[root] = count
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, s in nbr[u]:
                want = flip[u] ^ (1 if s else 0)
                if comp[v] == -1:
                    comp[v] = count; flip[v] = want; queue.append(v)
                elif flip[v] != want:
                    conflicts += 1
        count += 1
    return comp, flip, int(same.sum()), conflicts


def winding_disagreeing_faces(faces) -> np.ndarray:
    """Boolean mask of the faces whose winding disagrees with their edge neighbours: in each connected component, the
    smaller of the two mutually consistent winding classes (BFS two-colouring)."""
    tri = np.asarray(faces, np.int64)
    comp, flip, _same, _conflicts = sheet_winding_classes(tri)
    mask = np.zeros(len(tri), bool)
    for k in range(int(comp.max()) + 1 if len(comp) else 0):
        member = comp == k
        ones = member & (flip == 1)
        mask |= ones if ones.sum() <= (member.sum() - ones.sum()) else (member & (flip == 0))
    return mask


def sheet_axis_reference(vertices, faces, *, slab_m=SHEET_AXIS_SLAB_M, link_m=SHEET_AXIS_LINK_M) -> np.ndarray:
    """Per-face horizontal reference point of the body tube the face belongs to.

    The sheet covers a torso that splits into two leg tubes, so one global axis is wrong below the crotch (rev 6: the
    global radial envelope read inner-thigh points as outside).  Within each z-slab, face centroids closer than
    `link_m` form one tube; the reference of a face is the mean horizontal position of its tube in that slab."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    c = sheet_face_centroids(vertices, faces)
    ref = np.zeros((len(c), 2))
    slab = np.floor((c[:, 2] - c[:, 2].min()) / float(slab_m)).astype(np.int64)
    for s in np.unique(slab):
        idx = np.flatnonzero(slab == s)
        xy = c[idx, :2]
        if len(idx) == 1:
            ref[idx] = xy
            continue
        pairs = cKDTree(xy).query_pairs(float(link_m), output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx))) if len(pairs) \
            else coo_matrix((len(idx), len(idx)))
        n, label = connected_components(graph, directed=False)
        sums = np.zeros((n, 2)); np.add.at(sums, label, xy)
        ref[idx] = (sums / np.bincount(label, minlength=n)[:, None])[label]
    return ref


def _outward_alignment(vertices, faces, normals=None) -> np.ndarray:
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    n = _sheet_face_normals(v, f) if normals is None else normals
    c = sheet_face_centroids(v, f)
    radial = c[:, :2] - sheet_axis_reference(v, f)
    radial /= np.maximum(np.linalg.norm(radial, axis=1), 1e-12)[:, None]
    return (n[:, :2] * radial).sum(axis=1)


def _outward_fraction(alignment, member) -> float:
    clear = member & (np.abs(alignment) > SHEET_AXIS_MIN_ALIGNMENT)
    return float((alignment[clear] > 0).mean()) if clear.any() else 0.5


def _patches(mask, faces) -> list:
    """Sizes of the connected patches (over face adjacency) of the masked faces, largest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    fa, fb, _same = _sheet_edge_pairs(faces)
    keep = mask[fa] & mask[fb]
    pos = np.full(len(mask), -1, np.int64); pos[idx] = np.arange(len(idx))
    g = coo_matrix((np.ones(int(keep.sum())), (pos[fa[keep]], pos[fb[keep]])), shape=(len(idx), len(idx)))
    _n, label = connected_components(g, directed=False)
    return sorted(np.bincount(label).tolist(), reverse=True)


def fold_back_edge_count(vertices, faces) -> int:
    """Edges whose two (consistently wound) faces have opposing normals: a fold, not a winding fault."""
    n = _sheet_face_normals(vertices, faces)
    fa, fb, same = _sheet_edge_pairs(faces)
    return int(((~same) & ((n[fa] * n[fb]).sum(axis=1) < 0.0)).sum())


def inward_facing_patches(vertices, faces) -> dict:
    """INFORMATION: faces that face against the local body axis.  An overhang, a saddle or a fold faces that way
    legitimately; this is not an orientation fault."""
    v = np.asarray(vertices, float); f = np.asarray(faces, np.int64)
    inward = _outward_alignment(v, f) < -SHEET_AXIS_MIN_ALIGNMENT
    sizes = _patches(inward, f)
    c = sheet_face_centroids(v, f)
    box = None
    if inward.any():
        # bounding box of the largest patch
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        idx = np.flatnonzero(inward)
        fa, fb, _s = _sheet_edge_pairs(f)
        keep = inward[fa] & inward[fb]
        pos = np.full(len(inward), -1, np.int64); pos[idx] = np.arange(len(idx))
        g = coo_matrix((np.ones(int(keep.sum())), (pos[fa[keep]], pos[fb[keep]])), shape=(len(idx), len(idx)))
        _n, label = connected_components(g, directed=False)
        big = idx[label == int(np.argmax(np.bincount(label)))]
        box = {"min": [round(float(x), 4) for x in c[big].min(0)], "max": [round(float(x), 4) for x in c[big].max(0)]}
    return {"faces": int(inward.sum()), "fraction": round(float(inward.mean()), 4), "patches": len(sizes),
            "largest_patches": sizes[:6], "largest_patch_bbox_m": box}


def sheet_orientation_report(vertices, faces, *, source=None) -> dict:
    """The generalised orientation gate: winding consistency PER PATCH and the global sign, side by side.

    c003's `source_orientation_metrics` reads one number for the whole mesh (mean dot with the nearest source triangle).
    A whole-mesh mean cannot see a patch.  This reports that whole-mesh dot (when a source is given) AND the patch count:
    faces whose winding disagrees with their edge neighbours (smaller flip class of each component), the connected patches
    they form, same-direction edges, components, and per component the outward-facing share."""
    v = np.asarray(vertices, float); f = np.asarray(faces, np.int64)
    comp, flip, same_edges, conflicts = sheet_winding_classes(f)
    n_comp = int(comp.max()) + 1 if len(comp) else 0
    disagree = winding_disagreeing_faces(f)
    align = _outward_alignment(v, f)
    per_comp = [{"component": k, "faces": int((comp == k).sum()), "outward_fraction": round(_outward_fraction(align, comp == k), 4)}
                for k in range(n_comp)]
    out = {"faces": int(len(f)), "components": n_comp, "same_direction_edges": same_edges, "non_orientable_conflicts": int(conflicts),
           "faces_disagreeing": int(disagree.sum()), "disagreeing_patches": len(_patches(disagree, f)),
           "per_component": per_comp,
           "outward_majority_fraction": min((p["outward_fraction"] for p in per_comp), default=None),
           "whole_mesh_axis_dot_mean": round(float(align[np.abs(align) > SHEET_AXIS_MIN_ALIGNMENT].mean()), 4)
           if (np.abs(align) > SHEET_AXIS_MIN_ALIGNMENT).any() else None,
           "fold_back_edges": fold_back_edge_count(v, f)}
    if source is not None:
        from factory.avatar import c5_derive as D
        sv, sf = (np.asarray(source[0], float), np.asarray(source[1], np.int64))
        surface = D.SourceSurface(sv, sf)
        tri = np.asarray(f, np.int64)
        _q, _d, idx = surface.closest(v[tri].mean(axis=1), k=48)
        dots = (_sheet_face_normals(v, f) * surface.N[idx]).sum(axis=1)
        out["whole_mesh_source_normal_dot_mean"] = round(float(dots.mean()), 4)
        out["source_normal_fraction_dot_lt_0"] = round(float((dots < 0).mean()), 4)
    return out


def sheet_orientation_problems(report) -> list:
    """Plan-refusing reads of `sheet_orientation_report`.  Non-zero after `orient_sheet` refuses the plan."""
    p = []
    if report["faces_disagreeing"]:
        p.append(f"sheet orientation: {report['faces_disagreeing']} faces in {report['disagreeing_patches']} patches disagree "
                 f"with their edge neighbours ({report['same_direction_edges']} same-direction edges)")
    elif report["same_direction_edges"]:
        p.append(f"sheet orientation: {report['same_direction_edges']} same-direction edges")
    if report["non_orientable_conflicts"]:
        p.append(f"sheet orientation: {report['non_orientable_conflicts']} non-orientable conflicts")
    for comp in report["per_component"]:
        if comp["outward_fraction"] < SHEET_OUTWARD_MAJORITY:
            p.append(f"sheet orientation: component {comp['component']} faces mostly INWARD ({comp['outward_fraction']:.3f} outward): globally inverted")
    dot = report.get("whole_mesh_source_normal_dot_mean")
    if dot is not None and dot < 0.0:
        p.append(f"sheet orientation: whole-mesh dot with the bound source normals is {dot:.3f} < 0")
    return p


def orient_sheet(vertices, faces, *, source=None) -> dict:
    """O2: make the sheet's face orientation consistent and point it away from the body.

    1. BFS over edge adjacency: within each connected component, faces in the minority winding class are reversed so the
       component is consistently wound (a per-patch repair; c003's whole-mesh dot cannot see a patch).
    2. The global sign of each component is decided by a robust majority, not one dot: the share of faces with a clear
       sense whose normal points away from their local body tube (`sheet_axis_reference`), AND, when a bound source is
       given, agreement with the c003 whole-mesh result (mean dot with the nearest source triangle).  A component whose
       two tests disagree, or whose majority sits inside the ambiguity band, raises: the step never guesses.
    Returns the oriented faces (same row order, vertex order inside a face may change) and a report."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64).copy()
    before = sheet_orientation_report(v, f, source=source)
    comp, flip, _same, conflicts = sheet_winding_classes(f)
    if conflicts:
        raise RuntimeError(f"sheet is not orientable ({conflicts} conflicting adjacencies): cannot orient")
    n_comp = int(comp.max()) + 1 if len(comp) else 0
    reversed_consistency = winding_disagreeing_faces(f)
    f[reversed_consistency] = f[reversed_consistency][:, ::-1]
    align = _outward_alignment(v, f)
    n_f = _sheet_face_normals(v, f)
    reversed_global = np.zeros(len(f), bool)
    components = []
    for k in range(n_comp):
        member = comp == k
        share = _outward_fraction(align, member)
        decision = "keep"
        if abs(share - 0.5) < SHEET_OUTWARD_AMBIGUITY_BAND:
            raise RuntimeError(f"component {k}: outward share {share:.3f} is inside the ambiguity band; the global sign is undecided")
        flip_it = share < 0.5
        agreement = None
        if source is not None:
            from factory.avatar import c5_derive as D
            surface = D.SourceSurface(np.asarray(source[0], float), np.asarray(source[1], np.int64))
            _q, _d, idx = surface.closest(sheet_face_centroids(v, f)[member], k=48)
            src_dot = float((n_f[member] * surface.N[idx]).sum(axis=1).mean())
            # the source is wound outward (c003's premise): the component must end with a positive dot
            agreement = {"source_dot_before_global_sign": round(src_dot, 4), "source_says_flip": src_dot < 0.0}
            if agreement["source_says_flip"] != flip_it:
                raise RuntimeError(f"component {k}: the body-axis majority ({share:.3f} outward) and the c003 whole-mesh dot "
                                   f"({src_dot:.3f}) disagree about the global sign; refusing to guess")
        if flip_it:
            reversed_global |= member
            decision = "reverse_component"
        components.append({"component": k, "faces": int(member.sum()), "outward_share_before_global_sign": round(share, 4),
                           "decision": decision, "c003": agreement})
    f[reversed_global] = f[reversed_global][:, ::-1]
    after = sheet_orientation_report(v, f, source=source)
    changed = reversed_consistency ^ reversed_global
    return {"faces": f, "components": components,
            "report": {"faces_reversed_for_consistent_winding": int(reversed_consistency.sum()),
                       "components_reversed_for_global_sign": int(sum(c["decision"] != "keep" for c in components)),
                       "faces_changed_total": int(changed.sum()), "before": before, "after": after,
                       "problems_after": sheet_orientation_problems(after)}}


#: rev 8: the offset magnitude never exceeds this fraction of the local radius of curvature on the offset side.  Fixed, recorded.
OFFSET_CURVATURE_BETA = 0.8


def offset_side_curvature(vertices, faces, direction, *, spacing_m, radius_factor=2.0, min_neighbours=8, normals=None) -> dict:
    """Per-vertex curvature of the surface TOWARD the side it is about to be offset to.

    A quadric height field is fitted in each vertex's tangent frame to the area-uniform samples within
    `radius_factor * spacing_m` (the neighbourhoods X2 v2 uses).  With the Hessian eigenvalues k_i taken along the vertex
    normal n, the centre of curvature of principal direction i lies on the +n side when k_i > 0.  An offset along the unit
    direction e folds the surface where that centre is on the offset side and nearer than the step, so the relevant curvature
    is max_i (e.n) k_i, floored at 0; R_c = 1 / that (inf where flat or bending away).  For the standard inward offset
    (e = -n) this is the concave-from-the-offset-side curvature the rev 8 directive names.
    Returns kappa [1/m], radius R_c [m], known (enough neighbours) per vertex."""
    from scipy.spatial import cKDTree
    from factory.avatar import c5_derive as D

    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    e = np.asarray(direction, float)
    n = D.tri_vertex_normals(v, f) if normals is None else np.asarray(normals, float)
    samples, _owner = uniform_surface_samples(v, f, float(spacing_m))
    tree = cKDTree(samples)
    radius = float(radius_factor) * float(spacing_m)
    kappa = np.zeros(len(v))
    known = np.zeros(len(v), bool)
    for i, nb in enumerate(tree.query_ball_point(v, radius)):
        if len(nb) < int(min_neighbours):
            continue
        ni = n[i]
        helper = np.array([1.0, 0.0, 0.0]) if abs(ni[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(ni, helper); t1 /= np.linalg.norm(t1)
        t2 = np.cross(ni, t1)
        q = samples[nb] - v[i]
        x, y, h = q @ t1, q @ t2, q @ ni
        a = np.column_stack([x * x, x * y, y * y, x, y, np.ones(len(x))])
        coef = np.linalg.lstsq(a, h, rcond=None)[0]
        hess = np.array([[2.0 * coef[0], coef[1]], [coef[1], 2.0 * coef[2]]])
        s = float(e[i] @ ni)
        kappa[i] = max(0.0, float(max(s * np.linalg.eigvalsh(hess))))
        known[i] = True
    with np.errstate(divide="ignore"):
        radius_c = np.where(kappa > 0.0, 1.0 / np.maximum(kappa, 1e-12), np.inf)
    return {"kappa": kappa, "radius_m": radius_c, "known": known}


def smoothed_offset_direction(vertices, directions, *, radius_m) -> np.ndarray:
    """Offset directions averaged over a ball of `radius_m` (NOT renormalised): where neighbouring directions disagree the
    mean is short, so the step shrinks there instead of crossing.  Unit-length inputs; |result| in [0, 1]."""
    from scipy.spatial import cKDTree
    v = np.asarray(vertices, float)
    d = np.asarray(directions, float)
    out = np.zeros_like(d)
    for i, nb in enumerate(cKDTree(v).query_ball_point(v, float(radius_m))):
        out[i] = d[nb].mean(axis=0)
    return out


def sheet_signed_distance_grid(vertices, faces, *, spacing_m, band_m, pad_m=None) -> dict:
    """Signed distance (negative inside, positive outside; sign from the nearest face's outward normal, which needs an
    ORIENTED sheet, rev 7) of an open sheet, sampled on a regular grid.

    Exact point-to-triangle distance inside a band of `band_m` around the sheet; outside the band only the sign is meaningful
    and the magnitude is clamped to `band_m + 2 spacing`.  Returns the grid origin, shape, spacing and values."""
    from scipy.spatial import cKDTree
    from factory.avatar import c5_derive as D

    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    pad = float(band_m + 2.0 * spacing_m) if pad_m is None else float(pad_m)
    lo = v.min(axis=0) - pad
    shape = np.ceil((v.max(axis=0) + pad - lo) / spacing_m).astype(int) + 1
    axes = [lo[a] + spacing_m * np.arange(shape[a]) for a in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    samples, owner = uniform_surface_samples(v, f, spacing_m * 0.5)
    normals = _sheet_face_normals(v, f)
    tree = cKDTree(samples)
    d0, i0 = tree.query(grid)
    far_sign = np.where(((grid - samples[i0]) * normals[owner[i0]]).sum(axis=1) >= 0.0, 1.0, -1.0)
    clamp = float(band_m + 2.0 * spacing_m)
    value = far_sign * clamp
    near = np.flatnonzero(d0 <= band_m + spacing_m)
    surface = D.SourceSurface(v, f)
    closest, distance, face = surface.closest(grid[near], k=48)
    sign = np.where(((grid[near] - closest) * surface.N[face]).sum(axis=1) >= 0.0, 1.0, -1.0)
    value[near] = sign * np.minimum(np.asarray(distance, float), clamp)
    return {"origin": lo, "shape": shape, "spacing": float(spacing_m), "values": value.reshape(shape), "near_points": int(len(near)),
            "grid_points": int(len(grid))}


def surface_nets(values, origin, spacing) -> tuple:
    """Isosurface (value = 0) of a regular grid as a triangle mesh: one vertex per sign-changing cell (mean of its edge
    crossings), one quad per sign-changing grid edge.  Winding: normals point toward INCREASING value.
    No lookup tables, deterministic; returns (vertices, faces)."""
    g = np.asarray(values, float)
    nx, ny, nz = g.shape
    corner = np.stack([g[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], axis=-1)
    offsets = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    mixed = (corner.min(axis=-1) < 0.0) & (corner.max(axis=-1) >= 0.0)
    cell_id = -np.ones(mixed.shape, np.int64)
    cells = np.argwhere(mixed)
    cell_id[mixed] = np.arange(len(cells))
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(offsets[a] - offsets[b]).sum() == 1]
    acc = np.zeros((len(cells), 3)); cnt = np.zeros(len(cells))
    cv = corner[mixed]
    for a, b in edges:
        fa, fb = cv[:, a], cv[:, b]
        cross = (fa < 0.0) != (fb < 0.0)
        t = np.where(cross, fa / np.where(cross, fa - fb, 1.0), 0.0)
        point = offsets[a][None, :] + (offsets[b] - offsets[a])[None, :] * t[:, None]
        acc[cross] += point[cross]; cnt[cross] += 1
    vertices = np.asarray(origin, float) + (cells + acc / cnt[:, None]) * float(spacing)
    faces = []
    for axis in range(3):
        a1, a2 = (axis + 1) % 3, (axis + 2) % 3
        lo_ = [slice(None)] * 3; hi_ = [slice(None)] * 3
        lo_[axis] = slice(0, g.shape[axis] - 1); hi_[axis] = slice(1, g.shape[axis])
        f0, f1 = g[tuple(lo_)], g[tuple(hi_)]
        change = (f0 < 0.0) != (f1 < 0.0)
        idx = np.argwhere(change)
        if not len(idx):
            continue
        idx = idx[(idx[:, a1] >= 1) & (idx[:, a2] >= 1) & (idx[:, a1] <= g.shape[a1] - 2) & (idx[:, a2] <= g.shape[a2] - 2)]
        def cid(d1, d2):
            c = idx.copy(); c[:, a1] += d1; c[:, a2] += d2
            return cell_id[c[:, 0], c[:, 1], c[:, 2]]
        q = np.stack([cid(-1, -1), cid(0, -1), cid(0, 0), cid(-1, 0)], axis=1)
        up = (f1[tuple(idx.T)] >= 0.0)               # value rises along +axis: normal +axis
        q[~up] = q[~up][:, ::-1]
        q = q[(q >= 0).all(axis=1)]
        faces.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
    return vertices, (np.concatenate(faces) if faces else np.zeros((0, 3), np.int64))


def gaussian_lowpass_vertices(vertices, *, sigma_m, fixed=None) -> np.ndarray:
    """Gaussian-weighted position average over a ball of 3 sigma (half-power wavelength = sigma / 0.1874); vertices
    in `fixed` keep their position.  Meant for the near-uniform surface-nets mesh."""
    from scipy.spatial import cKDTree
    v = np.asarray(vertices, float)
    tree = cKDTree(v)
    out = v.copy()
    pinned = np.zeros(len(v), bool)
    if fixed is not None:
        pinned[np.asarray(fixed, np.int64)] = True
    for i, nb in enumerate(tree.query_ball_point(v, 3.0 * float(sigma_m))):
        if pinned[i]:
            continue
        d2 = ((v[nb] - v[i]) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2.0 * float(sigma_m) ** 2))
        out[i] = (v[nb] * w[:, None]).sum(axis=0) / w.sum()
    return out


def offset_cloth_sheet(vertices, faces, *, hem_loop, hip_loops, t_mm,
                       iterations=20, feather_rings=3,
                       radial_only=False, curvature_aware_spacing_m=None,
                       curvature_beta=OFFSET_CURVATURE_BETA,
                       enforce_fold_detectors=True, allow_irregular_taubin=False) -> dict:
    """P4: inset the cloth sheet, feathering only toward the two hip cuts."""
    from factory.avatar import c5_derive as D

    if int(iterations) > 0 and not allow_irregular_taubin:
        problems = taubin_mesh_problems(vertices, faces)
        if problems:
            raise RuntimeError("; ".join(problems))

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    graph = [set() for _ in points]
    for face in triangles:
        for a, b in zip(face, np.roll(face, -1)):
            graph[int(a)].add(int(b)); graph[int(b)].add(int(a))
    if radial_only:
        # rev 7 O3: the offset follows the sense of the surface normal, so it is only meaningful on an oriented sheet.
        problems = sheet_orientation_problems(sheet_orientation_report(points, triangles))
        if problems:
            raise RuntimeError("offset refused, the sheet is not oriented (run orient_sheet first): " + "; ".join(problems))
    hip = set(int(vertex) for loop in hip_loops for vertex in loop)
    hem = set(map(int, hem_loop))
    distance = np.full(len(points), int(feather_rings) + 1, np.int32)
    frontier = set(hip)
    if frontier:
        distance[list(frontier)] = 0
    for ring in range(1, int(feather_rings) + 1):
        frontier = {other for vertex in frontier for other in graph[vertex]
                    if distance[other] > ring}
        if not frontier:
            break
        distance[list(frontier)] = ring
    weight = np.minimum(
        distance.astype(float) / max(float(feather_rings), 1.0), 1.0)
    if hem:
        weight[list(hem)] = 1.0
    normals = D.tri_vertex_normals(points, triangles)
    directions = normals
    direction_name = "surface-normal"
    if radial_only:
        directions = points.copy()
        directions[:, 2] = 0.0
        lengths = np.linalg.norm(directions, axis=1)
        valid = lengths > 1e-12
        directions[valid] /= lengths[valid, None]
        directions[~valid] = normals[~valid]
        # Preserve the inward/outward sense of the measured surface normal -- but only where the normal HAS a
        # sense.  Where it is (near) tangent to the radial direction the sign of dot(radial, normal) is noise:
        # rev 5 D1 found two hem vertices at exactly 0.0 on the raw sheet that became -0.0001 / -0.0094 after the
        # neighbours were smoothed, flipped, and moved OUTWARD by t (a 2t = 10.67 mm spike that broke G2).
        alignment = np.einsum("ij,ij->i", directions, normals)
        flip = stable_offset_sense(alignment, graph, min_alignment=OFFSET_SENSE_MIN_ALIGNMENT)
        directions[flip] *= -1.0
        direction_name = "radial-xy-cut-plane-preserving"
    t_local = None
    if curvature_aware_spacing_m is not None:
        if not radial_only:
            raise ValueError("the curvature-aware offset is defined on the radial (cut-plane preserving) direction field")
        # rev 8 C1: directions smoothed over a radius ~ t (the mean is NOT renormalised, so it shrinks where neighbours
        # disagree instead of crossing), magnitude capped at beta times the local radius of curvature on the offset side.
        directions = smoothed_offset_direction(points, directions, radius_m=float(t_mm) / 1000.0)
        length = np.linalg.norm(directions, axis=1)
        unit = np.where(length[:, None] > 1e-9, directions / np.maximum(length, 1e-12)[:, None], 0.0)
        curvature = offset_side_curvature(points, triangles, -unit, spacing_m=float(curvature_aware_spacing_m), normals=normals)
        cap = float(curvature_beta) * curvature["radius_m"]
        t_local = np.minimum(float(t_mm) / 1000.0, cap)
        direction_name = "radial-xy-smoothed-curvature-capped"
        displaced = points - directions * t_local[:, None] * weight[:, None]
    else:
        displaced = points - directions * (float(t_mm) / 1000.0) * weight[:, None]
    if radial_only:
        # Detector.  The offset follows the surface normal, so a patch that faces inward legitimately moves the
        # other way.  The EXACT INTERFACES do not: a hem or hip loop vertex is where the loft and the cut attach, and
        # one that moves outward of the shell is rev 5 D1 (two hem vertices, 2t = 10.67 mm).
        interface = np.asarray(sorted(hem | hip), np.int64)
        outward = interface[offset_radial_change_m(points, displaced)[interface] > OFFSET_INTERFACE_OUTWARD_TOLERANCE_M]
        if len(outward):
            raise RuntimeError(
                f"offset moved {len(outward)} interface (hem/hip loop) vertices OUTWARD of the cloth sheet "
                f"(first {outward[:5].tolist()}): the inward sense is not stable there")
    detectors = None
    if curvature_aware_spacing_m is not None:
        before_n = _sheet_face_normals(points, triangles)
        after_n = _sheet_face_normals(displaced, triangles)
        detectors = {"fold_back_edges_introduced": fold_back_edge_count(displaced, triangles) - fold_back_edge_count(points, triangles),
                     "faces_flipped": int(((before_n * after_n).sum(axis=1) <= 0.0).sum())}
        if enforce_fold_detectors and (detectors["fold_back_edges_introduced"] > 0 or detectors["faces_flipped"]):
            raise RuntimeError(f"offset refused: it folded the sheet ({detectors}); the step must be bounded by the local radius of curvature")
    before_filter = displaced.copy()
    boundary = {vertex for loop in D.boundary_loops_tri(triangles)
                for vertex in loop}
    free = np.ones(len(points), bool)
    if boundary:
        free[list(boundary)] = False
    if int(iterations) > 0 and free.any():
        displaced = D.taubin_tri(
            displaced, triangles, free, iters=int(iterations))
    movement = np.linalg.norm(displaced - points, axis=1) * 1000.0
    return {
        "vertices": displaced,
        "weights": weight,
        "report": {
            "undecided_sense_vertices": (int((np.abs(alignment) < OFFSET_SENSE_MIN_ALIGNMENT).sum()) if radial_only else None),
            "t_local_mm": (None if t_local is None else {"min": float(t_local.min() * 1000), "p05": float(np.percentile(t_local, 5) * 1000),
                                                          "p50": float(np.percentile(t_local, 50) * 1000),
                                                          "fraction_below_t": float((t_local < float(t_mm) / 1000.0 - 1e-12).mean()), "beta": float(curvature_beta)}),
            "fold_detectors": detectors,
            "fold_back_edges_before": fold_back_edge_count(points, triangles),
            "fold_back_edges_after": fold_back_edge_count(displaced, triangles),
            "t_mm": float(t_mm),
            "direction": direction_name,
            "feather_rings": int(feather_rings),
            "filter": "Taubin",
            "filter_iterations": int(iterations),
            "hem_weight_min": float(weight[list(hem)].min()) if hem else None,
            "hip_weight_max": float(weight[list(hip)].max()) if hip else None,
            "displacement_max_mm": float(movement.max(initial=0.0)),
            "displacement_p99_mm": float(np.percentile(movement, 99)),
            "filter_move_max_mm": float(np.linalg.norm(
                displaced - before_filter, axis=1).max(initial=0.0) * 1000.0),
        },
    }


def parameterize_contour(points, *, axis_xy=(0.0, 0.0)) -> dict:
    """C1: orient a closed loop and measure arc length from back midline."""
    from factory.avatar import region_retopo

    source = np.asarray(points, float)
    if len(source) < 3:
        raise ValueError("contour needs at least three points")
    xy = source[:, :2]
    area = float(0.5 * np.sum(
        xy[:, 0] * np.roll(xy[:, 1], -1) -
        xy[:, 1] * np.roll(xy[:, 0], -1)))
    indices = np.arange(len(source), dtype=np.int64)
    if area < 0.0:
        source = source[::-1].copy()
        indices = indices[::-1].copy()
    # The registered Lord Z frame has +Y at the back.  A noisy side sample may
    # sit slightly farther back, so sagittal proximity is primary within the
    # back half instead of absolute Y being primary.
    back = region_retopo.back_midline_index(source, axis_xy=axis_xy)
    source = np.roll(source, -int(back), axis=0)
    indices = np.roll(indices, -int(back))
    edge = np.roll(source, -1, axis=0) - source
    lengths = np.linalg.norm(edge, axis=1)
    perimeter = float(lengths.sum())
    if perimeter <= 0.0:
        raise ValueError("contour perimeter is zero")
    cumulative = np.r_[0.0, np.cumsum(lengths[:-1])]
    radial = source[:, :2] - np.asarray(axis_xy, float)
    return {
        "points": source,
        "source_indices": indices,
        "s": cumulative / perimeter,
        "radius": np.linalg.norm(radial, axis=1),
        "perimeter_m": perimeter,
        "back_source_index": int(indices[0]),
        "reversed": bool(area < 0.0),
        "axis_xy": list(map(float, axis_xy)),
    }


def _periodic_interp(s, source_s, values):
    source_s = np.asarray(source_s, float)
    values = np.asarray(values, float)
    return np.interp(
        np.mod(np.asarray(s, float), 1.0),
        np.r_[source_s, 1.0], np.r_[values, values[0]])


def contour_radial_gap(skin_loop_points, cloth_loop_points, *,
                       axis_xy=(0.0, 0.0)) -> dict:
    """Measure aligned cloth-minus-skin radius on the shared C1 coordinate."""
    skin = parameterize_contour(skin_loop_points, axis_xy=axis_xy)
    cloth = parameterize_contour(cloth_loop_points, axis_xy=axis_xy)
    target = _periodic_interp(cloth["s"], skin["s"], skin["radius"])
    values = (cloth["radius"] - target) * 1000.0
    return {
        "signed_mean_mm": float(values.mean()),
        "signed_median_mm": float(np.median(values)),
        "absolute_mean_mm": float(np.abs(values).mean()),
        "absolute_max_mm": float(np.abs(values).max(initial=0.0)),
        "p05_mm": float(np.percentile(values, 5)),
        "p95_mm": float(np.percentile(values, 95)),
    }


def contour_s_offset(skin_loop_points, cloth_loop_points, *,
                     axis_xy=(0.0, 0.0), samples=2048) -> dict:
    """C4 diagnostic: phase shift that best aligns the two radial profiles."""
    count = int(samples)
    if count < 32:
        raise ValueError("contour phase search needs at least 32 samples")
    skin = parameterize_contour(skin_loop_points, axis_xy=axis_xy)
    cloth = parameterize_contour(cloth_loop_points, axis_xy=axis_xy)
    grid = np.arange(count, dtype=float) / count
    skin_radius = _periodic_interp(grid, skin["s"], skin["radius"])
    cloth_radius = _periodic_interp(grid, cloth["s"], cloth["radius"])
    scores = np.asarray([
        np.mean(np.abs(cloth_radius - np.roll(skin_radius, -shift)))
        for shift in range(count)
    ])
    best = int(np.argmin(scores))
    offset = best / count
    if offset >= 0.5:
        offset -= 1.0
    return {
        "s_offset": float(offset),
        "s_offset_degrees": float(offset * 360.0),
        "samples": count,
        "unshifted_absolute_mean_mm": float(scores[0] * 1000.0),
        "best_absolute_mean_mm": float(scores[best] * 1000.0),
    }


def contour_following_offset(vertices, faces, *, hem_loop,
                             skin_loop_points, feather_height_m=0.040,
                             axis_xy=(0.0, 0.0)) -> dict:
    """C1-C3: inset a cloth sheet by its local skin-contour thickness."""
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    hem_ids = np.asarray(hem_loop, np.int64)
    skin = parameterize_contour(skin_loop_points, axis_xy=axis_xy)
    cloth = parameterize_contour(points[hem_ids], axis_xy=axis_xy)
    target = _periodic_interp(cloth["s"], skin["s"], skin["radius"])
    t_loop = cloth["radius"] - target
    t_mean = float(t_loop.mean())

    # Map the ordered loop samples back to mesh ids, then give every cloth
    # vertex the s of its nearest hem vertex as required by C3.
    ordered_ids = hem_ids[cloth["source_indices"]]
    hem_points = points[ordered_ids]
    nearest = np.empty(len(points), np.int64)
    chunk = 4096
    for start in range(0, len(points), chunk):
        stop = min(len(points), start + chunk)
        delta = points[start:stop, None, :] - hem_points[None, :, :]
        nearest[start:stop] = np.argmin(
            np.einsum("ijk,ijk->ij", delta, delta), axis=1)
    local_t = t_loop[nearest]
    hem_z = float(np.mean(hem_points[:, 2]))
    height = max(float(feather_height_m), 1e-12)
    feather = np.clip((points[:, 2] - (hem_z - height)) / height,
                      0.0, 1.0)
    field = t_mean + feather * (local_t - t_mean)

    normals = D.tri_vertex_normals(points, triangles)
    radial = np.c_[points[:, 0] - float(axis_xy[0]),
                   points[:, 1] - float(axis_xy[1]),
                   np.zeros(len(points))]
    hem_dot = np.einsum("ij,ij->i", normals[ordered_ids],
                        radial[ordered_ids])
    if float(np.median(hem_dot)) < 0.0:
        normals = -normals
    displaced = points - normals * field[:, None]
    movement = np.linalg.norm(displaced - points, axis=1) * 1000.0
    samples = [
        {"s": float(s), "t_mm": float(t * 1000.0)}
        for s, t in zip(cloth["s"], t_loop)
    ]
    return {
        "vertices": displaced,
        "field_m": field,
        "nearest_hem_sample": nearest,
        "ordered_hem_loop": ordered_ids.tolist(),
        "report": {
            "method": "CONTOUR_FOLLOWING_OFFSET",
            "t_of_s": samples,
            "t_of_s_stats_mm": {
                "min": float(t_loop.min() * 1000.0),
                "mean": float(t_mean * 1000.0),
                "max": float(t_loop.max() * 1000.0),
            },
            "feather_height_mm": float(height * 1000.0),
            "held_below_feather_at_t_mean_mm": float(t_mean * 1000.0),
            "displacement_max_mm": float(movement.max(initial=0.0)),
            "displacement_p99_mm": float(np.percentile(movement, 99)),
            "skin_displacement_mm": 0.0,
            "axis_xy": list(map(float, axis_xy)),
        },
    }


def _align_closed(reference, moving):
    from factory.avatar import region_retopo

    reference = np.asarray(reference, float)
    moving = np.asarray(moving, float)
    ref_before = region_retopo.loop_winding_z(reference)
    mov_before = region_retopo.loop_winding_z(moving)
    ref = parameterize_contour(reference)
    mov = parameterize_contour(moving)
    aligned_reference = ref["points"]
    aligned_moving = mov["points"]
    contract = R.scheduled_rim_bridge(
        aligned_reference, aligned_moving)
    dense_count = max(2048, 8 * max(
        len(aligned_reference), len(aligned_moving)))
    count = dense_count
    ref_shape = _even_closed(aligned_reference, count)
    mov_shape = _even_closed(aligned_moving, count)
    ref_shape = ref_shape[:, :2] - ref_shape[:, :2].mean(axis=0)
    mov_shape = mov_shape[:, :2] - mov_shape[:, :2].mean(axis=0)
    score = float(np.mean(np.linalg.norm(ref_shape - mov_shape, axis=1)))
    report = {
        "before": {
            "same_direction": ref_before["sign"] == mov_before["sign"],
            "skin_winding": ref_before,
            "cloth_winding": mov_before,
            "skin_s0": reference[0].tolist(),
            "cloth_s0": moving[0].tolist(),
        },
        "after": {
            "same_direction": contract["same_direction"],
            "skin_winding": contract["upper_winding"],
            "cloth_winding": contract["lower_winding"],
            "skin_s0": contract["upper_s0"],
            "cloth_s0": contract["lower_s0"],
        },
        "skin_reversed": bool(ref["reversed"]),
        "cloth_reversed": bool(mov["reversed"]),
        "skin_back_source_index": int(ref["back_source_index"]),
        "cloth_back_source_index": int(mov["back_source_index"]),
        "alignment_mean_xy_mm": float(score * 1000.0),
    }
    return (aligned_reference, aligned_moving, report,
            np.asarray(ref["source_indices"], np.int64),
            np.asarray(mov["source_indices"], np.int64))


def bridge_hem_loops(skin_loop_points, cloth_loop_points, *,
                     max_step_ratio=1.10, target_density_rows=1) -> dict:
    """P5: construct a locked, unprojected strip between the pocket cuts."""
    from factory.avatar import region_retopo

    skin, cloth, alignment, _skin_order, _cloth_order = _align_closed(
        skin_loop_points, cloth_loop_points)
    schedule = region_retopo.count_schedule(
        len(skin), len(cloth), max_step_ratio=float(max_step_ratio), hold=0)
    density_rows = int(target_density_rows)
    if density_rows < 1:
        raise ValueError("target_density_rows must be positive")
    schedule.extend([schedule[-1]] * (density_rows - 1))
    rows = []
    for index, count in enumerate(schedule):
        alpha = index / max(len(schedule) - 1, 1)
        if index == 0:
            rows.append(skin.copy())
        elif index == len(schedule) - 1:
            rows.append(cloth.copy())
        else:
            a = _even_closed(skin, count)
            b = _even_closed(cloth, count)
            rows.append((1.0 - alpha) * a + alpha * b)
    vertices = np.vstack(rows)
    starts = np.cumsum([0] + [len(row) for row in rows[:-1]])
    faces = []
    avoid = []
    for step, (a, b) in enumerate(zip(rows, rows[1:])):
        if len(a) >= len(b):
            local, merged = region_retopo.strip_faces(
                len(a), len(b), step_index=step, avoid=avoid)
            mapped = []
            for face in local:
                mapped.append([
                    int(starts[step] + item[1]) if item[0] == "a"
                    else int(starts[step + 1] + item[1]) for item in face])
        else:
            local, merged = region_retopo.strip_faces(
                len(b), len(a), step_index=step, avoid=avoid)
            mapped = []
            for face in local:
                mapped.append(list(reversed([
                    int(starts[step + 1] + item[1]) if item[0] == "a"
                    else int(starts[step] + item[1]) for item in face])))
        faces.extend(mapped)
        avoid.append([value / max(len(a), len(b))
                      for values in merged if len(values) == 2
                      for value in values[:1]])
    return {
        "vertices": vertices,
        "faces": faces,
        "row_vertex_counts": list(map(int, schedule)),
        "report": {
            "zone": HEM_BRIDGE_ZONE,
            "schedule": list(map(int, schedule)),
            "strip_count": int(len(schedule) - 1),
            "locked": True,
            "projection": "none",
            "alignment": alignment,
            "target_density_rows": density_rows,
        },
    }


def _loop_sha256(points) -> str:
    values = np.asarray(points, dtype="<f8")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _loop_circumference(points) -> float:
    row = np.asarray(points, float)
    if len(row) < 3:
        raise ValueError("density-matched loft loops need at least three points")
    return float(np.linalg.norm(row - np.roll(row, -1, axis=0), axis=1).sum())


def loft_count_from_density(loops, target_edge_length_m) -> int:
    """D1: choose the shared ruled-loft count from local surface density.

    Input sampling is evidence acquisition, not a topology instruction.  Both
    loop circumferences contribute equally so neither raw cut-loop count can
    silently make the authored loft several times denser than its neighbours.
    """
    target = float(target_edge_length_m)
    if target <= 0.0:
        raise ValueError("target_edge_length_m must be positive")
    rows = tuple(loops)
    if len(rows) != 2:
        raise ValueError("density-matched loft needs exactly two loops")
    circumferences = [_loop_circumference(row) for row in rows]
    return max(3, int(round(float(np.mean(circumferences)) / target)))


def loft_tangents_from_neighbours(skin_points, cloth_points,
                                  skin_neighbour_points,
                                  cloth_neighbour_points, *,
                                  band_height_m) -> dict:
    """E1: endpoint derivatives from the adjoining surface rows.

    The curve travels from the upper skin loop to the lower cloth loop.  Its
    endpoint directions therefore continue away from the upper neighbour and
    toward the lower neighbour.  Only direction comes from the measured row;
    Hermite's parameter-space derivative is scaled by the physical band height.
    """
    skin = np.asarray(skin_points, float)
    cloth = np.asarray(cloth_points, float)
    skin_neighbour = np.asarray(skin_neighbour_points, float)
    cloth_neighbour = np.asarray(cloth_neighbour_points, float)
    if not (skin.shape == cloth.shape == skin_neighbour.shape ==
            cloth_neighbour.shape):
        raise ValueError("loft endpoints and neighbour rows must have one shape")
    height = float(band_height_m)
    if height <= 0.0:
        raise ValueError("band_height_m must be positive")
    upper = skin - skin_neighbour
    lower = cloth_neighbour - cloth
    upper_length = np.linalg.norm(upper, axis=1)
    lower_length = np.linalg.norm(lower, axis=1)
    if np.any(upper_length <= 1e-12) or np.any(lower_length <= 1e-12):
        raise ValueError("neighbour rows must differ from their endpoint loops")
    upper = upper * (height / upper_length)[:, None]
    lower = lower * (height / lower_length)[:, None]
    return {
        "skin": upper,
        "cloth": lower,
        "report": {
            "scale": "unit-direction-times-band-height",
            "band_height_mm": height * 1000.0,
            "skin_neighbour_distance_mm": {
                "min": float(upper_length.min() * 1000.0),
                "max": float(upper_length.max() * 1000.0),
            },
            "cloth_neighbour_distance_mm": {
                "min": float(lower_length.min() * 1000.0),
                "max": float(lower_length.max() * 1000.0),
            },
            "skin_tangent_mean": upper.mean(axis=0).tolist(),
            "skin_tangent_z_range": [
                float(upper[:, 2].min()), float(upper[:, 2].max())],
            "cloth_tangent_mean": lower.mean(axis=0).tolist(),
            "cloth_tangent_z_range": [
                float(lower[:, 2].min()), float(lower[:, 2].max())],
        },
    }


def loft_hem_pocket(skin_loop_points, cloth_loop_points, *,
                    target_edge_length_m, max_step_ratio=1.10) -> dict:
    """T3: an unprojected cosine loft through the authored garment pocket."""
    from factory.avatar import region_retopo

    skin, cloth, alignment, _skin_order, _cloth_order = _align_closed(
        skin_loop_points, cloth_loop_points)
    height = abs(float(np.mean(skin[:, 2]) - np.mean(cloth[:, 2])))
    wanted_rows = max(2, int(np.ceil(
        height / max(float(target_edge_length_m), 1e-12))) + 1)
    # Ask count_schedule for the finest distinct-count progression that fits
    # the vertical row budget, then distribute equal-count holds across every
    # span.  Clustering all reductions at one end creates a zipper/fan even
    # when each individual count ratio is legal.
    candidates = []
    for ratio in np.linspace(1.0001, float(max_step_ratio), 256):
        try:
            row = region_retopo.count_schedule(
                len(skin), len(cloth), max_step_ratio=float(ratio), hold=0)
        except ValueError:
            continue
        if len(row) <= wanted_rows:
            candidates.append(row)
    base = max(candidates, key=len) if candidates else region_retopo.count_schedule(
        len(skin), len(cloth), max_step_ratio=float(max_step_ratio), hold=0)
    extra = wanted_rows - len(base)
    span_extra = [extra // (len(base) - 1)] * (len(base) - 1)
    for index in range(extra % (len(base) - 1)):
        span_extra[index] += 1
    schedule = [base[0]]
    for index, next_count in enumerate(base[1:]):
        schedule.extend([schedule[-1]] * span_extra[index])
        schedule.append(next_count)

    rows = []
    for index, count in enumerate(schedule):
        alpha = index / max(len(schedule) - 1, 1)
        cosine = 0.5 - 0.5 * np.cos(np.pi * alpha)
        if index == 0:
            rows.append(skin.copy())
        elif index == len(schedule) - 1:
            rows.append(cloth.copy())
        else:
            upper = _even_closed(skin, count)
            lower = _even_closed(cloth, count)
            rows.append((1.0 - cosine) * upper + cosine * lower)
    vertices = np.vstack(rows)
    starts = np.cumsum([0] + [len(row) for row in rows[:-1]])
    faces, avoid = [], []
    for step, (a, b) in enumerate(zip(rows, rows[1:])):
        if len(a) >= len(b):
            local, merged = region_retopo.strip_faces(
                len(a), len(b), step_index=step, avoid=avoid)
            mapped = [[int(starts[step] + item[1]) if item[0] == "a"
                       else int(starts[step + 1] + item[1]) for item in face]
                      for face in local]
        else:
            local, merged = region_retopo.strip_faces(
                len(b), len(a), step_index=step, avoid=avoid)
            mapped = [list(reversed([
                int(starts[step + 1] + item[1]) if item[0] == "a"
                else int(starts[step] + item[1]) for item in face]))
                      for face in local]
        faces.extend(mapped)
        avoid.append([value / max(len(a), len(b))
                      for values in merged if len(values) == 2
                      for value in values[:1]])
    return {
        "vertices": vertices, "faces": faces,
        "row_vertex_counts": list(map(int, schedule)),
        "report": {
            "zone": AUTHORED_UNDER_GARMENT_LOFT,
            "profile": "cosine-z-and-radius",
            "schedule": list(map(int, schedule)),
            "strip_count": int(len(schedule) - 1),
            "row_count": int(len(schedule)),
            "height_mm": round(height * 1000.0, 12),
            "target_edge_length_mm": float(target_edge_length_m * 1000.0),
            "locked": True, "projection": "none",
            "alignment": alignment,
            "skin_loop_sha256": _loop_sha256(skin),
            "cloth_loop_sha256": _loop_sha256(cloth),
        },
    }


def ruled_loft_hem_pocket(skin_loop_points, cloth_loop_points, *,
                          target_edge_length_m, _legacy_count=None,
                          skin_neighbour_points=None,
                          cloth_neighbour_points=None, k_count=None) -> dict:
    """Rev-4d density-matched ruled loft with corresponding rows.

    The only interpolation is the specified cosine-weighted straight segment
    from the resampled skin loop to the resampled cloth loop.  The diagnostic
    table is produced from the same vertices and triangle split returned to
    the caller, before any downstream simplification or scoring.
    """
    skin, cloth, alignment, _skin_order, _cloth_order = _align_closed(
        skin_loop_points, cloth_loop_points)
    target = float(target_edge_length_m)
    if target <= 0.0:
        raise ValueError("target_edge_length_m must be positive")
    circumferences = [_loop_circumference(skin), _loop_circumference(cloth)]
    n = (loft_count_from_density((skin, cloth), target)
         if _legacy_count is None else int(_legacy_count))
    if n < 3:
        raise ValueError("ruled loft count must be at least three")
    k_count = (max(3, int(round(0.0315 / target))) if k_count is None else int(k_count))   # rev 12 W2: explicit K derived from the span
    if k_count < 3:
        raise ValueError("ruled loft row count K must be at least three")

    a = _even_closed(skin, n)
    b = _even_closed(cloth, n)
    neighbour_pair = (skin_neighbour_points is not None,
                      cloth_neighbour_points is not None)
    if neighbour_pair[0] != neighbour_pair[1]:
        raise ValueError("both loft neighbour rows are required for C1")
    tangents = None
    if neighbour_pair[0]:
        _skin_ref, skin_neighbour, _skin_alignment, _so, _sno = _align_closed(
            a, skin_neighbour_points)
        _cloth_ref, cloth_neighbour, _cloth_alignment, _co, _cno = _align_closed(
            b, cloth_neighbour_points)
        skin_neighbour = _even_closed(skin_neighbour, n)
        cloth_neighbour = _even_closed(cloth_neighbour, n)
        height = abs(float(np.mean(a[:, 2]) - np.mean(b[:, 2])))
        tangents = loft_tangents_from_neighbours(
            a, b, skin_neighbour, cloth_neighbour,
            band_height_m=height)
        tangents["report"]["skin_alignment"] = _skin_alignment
        tangents["report"]["cloth_alignment"] = _cloth_alignment
        u = np.arange(k_count + 1, dtype=float) / k_count
        h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0
        h10 = u ** 3 - 2.0 * u ** 2 + u
        h01 = -2.0 * u ** 3 + 3.0 * u ** 2
        h11 = u ** 3 - u ** 2
        rows = (h00[:, None, None] * a[None, :, :] +
                h10[:, None, None] * tangents["skin"][None, :, :] +
                h01[:, None, None] * b[None, :, :] +
                h11[:, None, None] * tangents["cloth"][None, :, :])
        profile = "hermite-equal-count-c1"
    else:
        weights = (1.0 - np.cos(
            np.pi * np.arange(k_count + 1, dtype=float) / k_count)) / 2.0
        rows = ((1.0 - weights[:, None, None]) * a[None, :, :] +
                weights[:, None, None] * b[None, :, :])
        profile = "ruled-equal-count-cosine"
    vertices = rows.reshape((-1, 3))

    faces = []
    quad_angles = np.zeros((k_count, n), float)
    for k in range(k_count):
        for i in range(n):
            j = (i + 1) % n
            a0, a1 = k * n + i, k * n + j
            b0, b1 = (k + 1) * n + i, (k + 1) * n + j
            if (np.linalg.norm(vertices[a0] - vertices[b1]) <=
                    np.linalg.norm(vertices[a1] - vertices[b0])):
                pair = ((a0, a1, b1), (a0, b1, b0))
            else:
                pair = ((a0, a1, b0), (a1, b1, b0))
            faces.extend(pair)
            tri = vertices[np.asarray(pair, np.int64)]
            normals = np.cross(tri[:, 1] - tri[:, 0],
                               tri[:, 2] - tri[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            if np.any(lengths <= 1e-18):
                quad_angles[k, i] = 180.0
            else:
                normals /= lengths[:, None]
                quad_angles[k, i] = float(np.degrees(np.arccos(np.clip(
                    normals[0] @ normals[1], -1.0, 1.0))))

    radial = np.linalg.norm(rows[:, :, :2], axis=2)
    per_row = []
    first_crossing = None
    for k, row in enumerate(rows):
        along = np.linalg.norm(row - np.roll(row, -1, axis=0), axis=1)
        next_edges = (np.linalg.norm(rows[k + 1] - row, axis=1)
                      if k < k_count else None)
        folded = (int(np.count_nonzero(quad_angles[k] > 60.0))
                  if k < k_count else 0)
        record = {
            "row": int(k),
            "z_mean_m": float(row[:, 2].mean()),
            "radius_mean_m": float(radial[k].mean()),
            "radius_min_m": float(radial[k].min()),
            "radius_max_m": float(radial[k].max()),
            "mean_edge_along_row_mm": float(along.mean() * 1000.0),
            "mean_edge_to_next_mm": (float(next_edges.mean() * 1000.0)
                                      if next_edges is not None else None),
            "quad_dihedral_gt_60": folded,
        }
        per_row.append(record)
        if first_crossing is None and folded:
            first_crossing = {
                "row": int(k),
                "reason": "quad_dihedral_gt_60",
                "count": folded,
            }
        if k and first_crossing is None:
            local_step = per_row[k - 1]["mean_edge_to_next_mm"] / 1000.0
            radial_drop = per_row[k - 1]["radius_min_m"] - record["radius_min_m"]
            if radial_drop > local_step + 1e-12:
                first_crossing = {
                    "row": int(k),
                    "reason": "radius_min_drop_exceeds_local_step",
                    "radial_drop_mm": float(radial_drop * 1000.0),
                    "local_step_mm": float(local_step * 1000.0),
                }

    return {
        "vertices": vertices,
        "faces": np.asarray(faces, np.int64),
        "row_vertex_counts": [n] * (k_count + 1),
        "report": {
            "zone": AUTHORED_UNDER_GARMENT_LOFT,
            "profile": profile,
            "N": n,
            "K": k_count,
            "count_rule": (
                "round(mean_loop_circumference/target_edge_length)"
                if _legacy_count is None else
                "historical_explicit_count_nonproduction"),
            "loop_circumferences_mm": [
                float(value * 1000.0) for value in circumferences],
            "mean_loop_circumference_mm": float(
                np.mean(circumferences) * 1000.0),
            "schedule": [n] * (k_count + 1),
            "strip_count": k_count,
            "row_count": k_count + 1,
            "height_mm": round(abs(float(
                np.mean(a[:, 2]) - np.mean(b[:, 2]))) * 1000.0, 12),
            "target_edge_length_mm": target * 1000.0,
            "locked": True,
            "projection": "none",
            "alignment": alignment,
            "skin_loop_sha256": _loop_sha256(a),
            "cloth_loop_sha256": _loop_sha256(b),
            "face_split": "shorter-diagonal",
            "face_winding": "skin-loop-direction",
            "per_row": per_row,
            "first_crossing": first_crossing,
            "tangents": tangents["report"] if tangents is not None else None,
        },
    }


def _retopologize_sheet_boundary(vertices, faces, boundary_loop,
                                  target_points, *, target_density_rows=1, clean_row=None) -> dict:
    """Replace one cut sheet's boundary row with an exact target loop.

    The boundary-adjacent face ring is removed, exposing its surviving inner
    loop.  A single explicit transition strip then connects that loop to the
    supplied equal-count target.  This keeps the L1-L5 loft itself free of
    count changes while producing shared endpoint vertices for a manifold
    whole surface.
    """
    from factory.avatar import c5_derive as D
    from factory.avatar import region_retopo

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    old_boundary = set(map(int, boundary_loop))
    clean_report = None
    if clean_row is not None:
        # Seam order C1: the raw cut row is a sawtooth (the plane sliced source triangles mid-face).  A SECOND exact planar cut `offset_m` inside the kept
        # side gives a planar ring on the surface; its short edges are merged (H1); nothing of the raw row survives, so the strip below starts from a clean loop.
        cleaned = clean_cut_loop(points, triangles, plane_z=clean_row["plane_z"], keep=clean_row["keep"], offset_m=clean_row["offset_m"],
                                 min_edge_m=clean_row["min_edge_m"])
        points, triangles = cleaned["vertices"], cleaned["faces"]
        old_boundary = set()
        clean_report = cleaned["report"]
        keep = np.ones(len(triangles), bool)
    else:
        keep = np.asarray([
            not any(int(vertex) in old_boundary for vertex in face)
            for face in triangles
        ], bool)
    retained = triangles[keep]
    if not len(retained):
        raise RuntimeError("boundary retopology removed the complete sheet")
    loops = D.boundary_loops_tri(retained)
    target = np.asarray(target_points, float)
    if not loops:
        raise RuntimeError("boundary retopology exposed no surviving loop")
    # The new inner loop is the retained boundary geometrically nearest the
    # removed cut row.  Other component interfaces remain much farther away.
    def loop_distance(loop):
        row = points[np.asarray(loop, np.int64)]
        delta = row[:, None, :] - target[None, :, :]
        return float(np.sqrt(np.einsum("ijk,ijk->ij", delta, delta)).min(axis=1).mean())

    inner_loop = (cleaned["loop"] if clean_row is not None else min(loops, key=loop_distance))
    inner_points = points[np.asarray(inner_loop, np.int64)]
    aligned_inner, aligned_target, alignment, inner_order, target_order = (
        _align_closed(inner_points, target))
    ordered_inner = np.asarray(inner_loop, np.int64)[inner_order]
    if not np.array_equal(target_order, np.arange(len(target), dtype=np.int64)):
        raise RuntimeError("equal-count target lost its fixed back-midline order")
    np.testing.assert_allclose(aligned_target, target, atol=1e-12)

    target_ids = np.arange(len(points), len(points) + len(target), dtype=np.int64)
    output_points = [*points.tolist(), *target.tolist()]
    transition = bridge_hem_loops(
        aligned_inner, target,
        max_step_ratio=(float(clean_row.get("max_step_ratio", 1.10)) if clean_row is not None else 1.10),
        target_density_rows=target_density_rows)
    schedule = transition["row_vertex_counts"]
    density_rows = int(target_density_rows)
    starts = np.cumsum([0] + schedule[:-1])
    mapping = {}
    for index, vertex in enumerate(ordered_inner):
        mapping[int(starts[0] + index)] = int(vertex)
    for index, vertex in enumerate(target_ids):
        mapping[int(starts[-1] + index)] = int(vertex)
    for local_vertex in range(schedule[0], sum(schedule) - schedule[-1]):
        mapping[local_vertex] = len(output_points)
        output_points.append(transition["vertices"][local_vertex].tolist())
    output_points = np.asarray(output_points, float)
    polygons = [[mapping[int(vertex)] for vertex in face]
                for face in transition["faces"]]
    neighbour_start = int(starts[-2])
    target_neighbour_loop = [
        int(mapping[neighbour_start + index])
        for index in range(int(schedule[-2]))
    ]
    transition_rows = [[
        int(mapping[int(start + index)]) for index in range(int(count))
    ] for start, count in zip(starts, schedule)]
    adapter = []
    for polygon in polygons:
        if len(polygon) == 3:
            adapter.append(polygon)
            continue
        p = output_points[np.asarray(polygon, np.int64)]
        if np.linalg.norm(p[0] - p[2]) <= np.linalg.norm(p[1] - p[3]):
            adapter.extend(([polygon[0], polygon[1], polygon[2]],
                            [polygon[0], polygon[2], polygon[3]]))
        else:
            adapter.extend(([polygon[0], polygon[1], polygon[3]],
                            [polygon[1], polygon[2], polygon[3]]))
    adapter, winding = D.copy_component_winding_from_boundary(
        retained, ordered_inner.tolist(), np.asarray(adapter, np.int64))
    return {
        "vertices": output_points,
        "faces": np.vstack([retained, adapter]),
        "retained_face_count": int(len(retained)),
        "adapter_face_count": int(len(adapter)),
        "clean_cut_loop": clean_report,
        "target_loop": target_ids.tolist(),
        "target_neighbour_loop": target_neighbour_loop,
        "target_side_rows": list(reversed(transition_rows)),
        "report": {
            "old_boundary_count": int(len(old_boundary)),
            "inner_boundary_count": int(len(ordered_inner)),
            "target_count": int(len(target_ids)),
            "removed_face_count": int(np.count_nonzero(~keep)),
            "adapter_schedule": list(map(int, schedule)),
            "target_density_rows": density_rows,
            "alignment": alignment,
            "winding": winding,
        },
    }


def relax_join_rows(vertices, *, zone, above_row, join_rows,
                    reference_vertices, reference_faces,
                    rows=2, iterations=10) -> dict:
    """Rev-4f E1: distribute one join bend down authored cloth rows.

    Row zero is the shared loft/cloth endpoint B.  ``above_row`` is loft
    K-1, and ``join_rows[rows + 1]`` is the fixed cloth-side anchor.  Each
    Jacobi step moves B and the requested rows only in the local band-normal
    plane; contour-tangent motion is removed.  Authored rows 1..N are then
    returned to the offset-cloth reference while B remains on the loft.
    """
    from factory.avatar import c5_derive as D

    if zone != UNDER_GARMENT_ZONE:
        raise ValueError(
            f"join relaxation requires {UNDER_GARMENT_ZONE}, got {zone!r}")
    row_count = int(rows)
    iteration_count = int(iterations)
    if row_count < 1 or iteration_count < 1:
        raise ValueError("rows and iterations must be positive")
    if len(join_rows) < row_count + 2:
        raise ValueError("join_rows must include B, relaxed rows, and an anchor")
    points = np.asarray(vertices, float).copy()
    original = points.copy()
    chain = [np.asarray(above_row, np.int64)] + [
        np.asarray(row, np.int64) for row in join_rows[:row_count + 2]]
    for ids in chain:
        if len(ids) < 3 or np.any(ids < 0) or np.any(ids >= len(points)):
            raise ValueError("every relaxation row must be a valid closed loop")

    circumferential_removed = []
    for _iteration in range(iteration_count):
        before = points.copy()
        removed_this_iteration = 0.0
        # chain[1] is B; chain[rows+1] is the final relaxed cloth row.
        for index in range(1, row_count + 2):
            ids = chain[index]
            current = before[ids]
            above = _even_closed(before[chain[index - 1]], len(ids))
            below = _even_closed(before[chain[index + 1]], len(ids))
            delta = 0.5 * (above + below) - current
            tangent = np.roll(current, -1, axis=0) - np.roll(
                current, 1, axis=0)
            tangent /= np.maximum(
                np.linalg.norm(tangent, axis=1)[:, None], 1e-18)
            circumferential = np.einsum(
                "ij,ij->i", delta, tangent)[:, None] * tangent
            delta -= circumferential
            removed_this_iteration = max(
                removed_this_iteration,
                float(np.linalg.norm(circumferential, axis=1).max(initial=0.0)))
            points[ids] = current + delta
        circumferential_removed.append(removed_this_iteration * 1000.0)

    # The per-iteration projection prevents a circumferential *step*, but
    # changing tangents across ten Jacobi iterations can otherwise accumulate
    # a small contour drift.  Remove that accumulated component against the
    # original row tangent before the required source reprojection.
    for ids in chain[1:row_count + 2]:
        base = original[ids]
        tangent = np.roll(base, -1, axis=0) - np.roll(base, 1, axis=0)
        tangent /= np.maximum(
            np.linalg.norm(tangent, axis=1)[:, None], 1e-18)
        component = np.einsum(
            "ij,ij->i", points[ids] - base, tangent)[:, None]
        points[ids] -= component * tangent

    pre_projection = points.copy()
    net_circumferential = 0.0
    for ids in chain[1:row_count + 2]:
        base = original[ids]
        tangent = np.roll(base, -1, axis=0) - np.roll(base, 1, axis=0)
        tangent /= np.maximum(
            np.linalg.norm(tangent, axis=1)[:, None], 1e-18)
        component = np.abs(np.einsum(
            "ij,ij->i", pre_projection[ids] - base, tangent))
        net_circumferential = max(
            net_circumferential, float(component.max(initial=0.0)))

    reference = D.SourceSurface(
        np.asarray(reference_vertices, float),
        np.asarray(reference_faces, np.int64))
    projection_rows = chain[2:row_count + 2]
    projection_seed = []
    projection_residual = []
    for ids in projection_rows:
        projected, distance, _face = reference.closest(points[ids], k=96)
        points[ids] = projected
        projection_seed.extend(map(float, distance))
        _check, residual, _check_face = reference.closest(points[ids], k=96)
        projection_residual.extend(map(float, residual))

    moved_rows = []
    reported = chain[1:row_count + 3]
    for index, ids in enumerate(reported):
        movement = np.linalg.norm(points[ids] - original[ids], axis=1)
        next_step = None
        if index + 1 < len(reported):
            below = _even_closed(points[reported[index + 1]], len(ids))
            next_step = np.linalg.norm(below - points[ids], axis=1)
        moved_rows.append({
            "row": int(index),
            "vertex_count": int(len(ids)),
            "fixed": bool(index == row_count + 1),
            "movement_mean_mm": float(movement.mean() * 1000.0),
            "movement_max_mm": float(movement.max(initial=0.0) * 1000.0),
            "z_mean_m": float(points[ids, 2].mean()),
            "step_to_next_mean_mm": (None if next_step is None else
                                      float(next_step.mean() * 1000.0)),
            "step_to_next_max_mm": (None if next_step is None else
                                     float(next_step.max(initial=0.0) * 1000.0)),
        })
    return {
        "vertices": points,
        "report": {
            "zone": zone,
            "relaxed_rows": row_count,
            "relaxed_row_indices": list(range(row_count + 1)),
            "fixed_rows": ["loft_K_minus_1", int(row_count + 1)],
            "iterations": iteration_count,
            "motion": "laplacian-band-direction-only",
            "circumferential_component_removed_max_mm": float(max(
                circumferential_removed, default=0.0)),
            "preprojection_circumferential_displacement_max_mm": float(
                net_circumferential * 1000.0),
            "reprojected_rows": list(range(1, row_count + 1)),
            "reprojection_seed_distance_max_mm": float(
                max(projection_seed, default=0.0) * 1000.0),
            "reprojection_residual_max_mm": float(
                max(projection_residual, default=0.0) * 1000.0),
            "per_row": moved_rows,
        },
    }


def assemble_ruled_pocket_surface(cut, offset_cloth_vertices, *,
                                  target_edge_length_m, _legacy_count=None,
                                  c1_endpoint_tangents=False,
                                  cloth_target_density_rows=None, k_count=None, clean_cuts=False) -> dict:
    """Assemble the rev-4d density-matched loft into sheet rims.  `clean_cuts` (seam order C1) puts a clean_cut_loop under both sheets' strips."""
    from factory.avatar import c5_derive as D

    skin = cut["skin"]
    cloth = cut["cloth"]
    cloth_points = np.asarray(offset_cloth_vertices, float)
    if len(cloth_points) != len(cloth["vertices"]):
        raise ValueError("offset cloth vertices must match the P3 cloth sheet")
    skin_points = np.asarray(skin["vertices"], float)
    skin_loop = np.asarray(skin["hem_loop"], np.int64)
    cloth_loop = np.asarray(cloth["hem_loop"], np.int64)
    skin_ring = skin_points[skin_loop]
    if clean_cuts:
        skin_ring = fair_closed_loop(skin_ring, iterations=12)      # C1: the cut ring follows the source's waistband lip; the loft starts from its fair curve
    loft = ruled_loft_hem_pocket(
        skin_ring, cloth_points[cloth_loop],
        target_edge_length_m=target_edge_length_m,
        _legacy_count=_legacy_count, k_count=k_count)
    n = int(loft["report"]["N"])
    rows = loft["vertices"].reshape((-1, n, 3))
    skin_clean = cloth_clean = None
    skin_rows_n, cloth_rows_n = 3, (int(cloth_target_density_rows) if cloth_target_density_rows is not None
                                    else (2 if c1_endpoint_tangents else 1))
    if clean_cuts:
        h = float(target_edge_length_m)
        ratio = 1.45                      # region_retopo.strip_faces reduces at most a third of a row per strip
        skin_rows_n, cloth_rows_n = 1, max(3, int(cloth_target_density_rows or 3))
        skin_clean = None
        cloth_clean = _clean_row_for(cloth_points, cloth["faces"], cut["cloth_cut_z_m"], "neg", n, h, ratio, min_edge_factor=0.4, extra_strips=cloth_rows_n - 1)
    if clean_cuts:
        # rev 2 R1: the skin side is a LOFT from a loop of source edges to the planar hem ring; the plane-slice sawtooth is not part of it
        skin_sheet = retopologize_sheet_band(skin_points, skin["faces"], plane_z=cut["skin_cut_z_m"], keep="pos", target_points=rows[0],
                                             row_h_m=0.7 * float(target_edge_length_m), max_step_ratio=ratio, min_strips=2)
    else:
        skin_sheet = _retopologize_sheet_boundary(
            skin_points, skin["faces"], skin_loop, rows[0],
            target_density_rows=skin_rows_n, clean_row=skin_clean)
    cloth_sheet = _retopologize_sheet_boundary(
        cloth_points, cloth["faces"], cloth_loop, rows[-1],
        target_density_rows=cloth_rows_n, clean_row=cloth_clean)

    if c1_endpoint_tangents:
        # E1: the endpoint loops are fixed.  Rebuild only the loft interior
        # with derivatives measured from each adapter's adjoining row.  The
        # explicit switch preserves reproducible rev-4d fixture reconstruction.
        loft = ruled_loft_hem_pocket(
            skin_points[skin_loop], cloth_points[cloth_loop],
            target_edge_length_m=target_edge_length_m,
            _legacy_count=_legacy_count, k_count=k_count,
            skin_neighbour_points=skin_sheet["vertices"][np.asarray(
                skin_sheet["target_neighbour_loop"], np.int64)],
            cloth_neighbour_points=cloth_sheet["vertices"][np.asarray(
                cloth_sheet["target_neighbour_loop"], np.int64)])
        rows = loft["vertices"].reshape((-1, n, 3))

    skin_v = skin_sheet["vertices"]
    cloth_v = cloth_sheet["vertices"]
    cloth_base = len(skin_v)
    points = [*skin_v.tolist(), *cloth_v.tolist()]
    base_faces = np.vstack([
        skin_sheet["faces"],
        np.asarray(cloth_sheet["faces"], np.int64) + cloth_base,
    ])
    skin_target = np.asarray(skin_sheet["target_loop"], np.int64)
    cloth_target = (np.asarray(cloth_sheet["target_loop"], np.int64) +
                    cloth_base)
    mapping = {}
    for index in range(n):
        mapping[index] = int(skin_target[index])
        mapping[loft["report"]["K"] * n + index] = int(cloth_target[index])
    for local in range(n, loft["report"]["K"] * n):
        mapping[local] = len(points)
        points.append(loft["vertices"][local].tolist())
    loft_faces = np.asarray([
        [mapping[int(vertex)] for vertex in face] for face in loft["faces"]
    ], np.int64)
    loft_faces, winding = D.copy_component_winding_from_boundary(
        base_faces, skin_target.tolist(), loft_faces)
    faces = np.vstack([base_faces, loft_faces])
    points = np.asarray(points, float)
    faults = D.directed_edge_faults(faces)
    component_count, _labels = D.components(faces)
    loops = D.boundary_loops_tri(faces)

    skin_retained = skin_sheet["retained_face_count"]
    skin_adapter = skin_sheet["adapter_face_count"]
    cloth_retained = cloth_sheet["retained_face_count"]
    cloth_adapter = cloth_sheet["adapter_face_count"]
    face_zone = np.asarray(
        [EXPOSED_ZONE] * skin_retained + [RIM_ZONE] * skin_adapter +
        [UNDER_GARMENT_ZONE] * cloth_retained + [RIM_ZONE] * cloth_adapter +
        [AUTHORED_UNDER_GARMENT_LOFT] * len(loft_faces), object)
    bridge_start = len(base_faces)
    loft_above_row = [
        int(mapping[(int(loft["report"]["K"]) - 1) * n + index])
        for index in range(n)
    ]
    cloth_join_rows = [[
        int(vertex) + cloth_base for vertex in row
    ] for row in cloth_sheet["target_side_rows"]]
    return {
        "vertices": points,
        "faces": faces,
        "face_zone": face_zone,
        "bridge_face_ids": np.arange(
            bridge_start, len(faces), dtype=np.int64),
        "hem_rows": {"skin": [int(x) for x in skin_target], "cloth": [int(x) for x in cloth_target]},
        "skin_face_count": skin_retained,
        "cloth_face_count": cloth_retained,
        "join_relaxation_contract": {
            "zone": UNDER_GARMENT_ZONE,
            "above_row": loft_above_row,
            "join_rows": cloth_join_rows,
        },
        "report": {
            **loft["report"],
            "skin_boundary_retopology": skin_sheet["report"],
            "cloth_boundary_retopology": cloth_sheet["report"],
            "winding": winding,
            "hem_bridge_faces": int(len(loft_faces)),
            "connected_components": int(component_count),
            "boundary_loop_count": int(len(loops)),
            "boundary_loop_vertex_counts": sorted(map(len, loops), reverse=True),
            **faults,
        },
    }


def assemble_pocket_surface(cut, offset_cloth_vertices, *, loft_kwargs=None) -> dict:
    """Merge P2/P3 pieces through P5 while preserving both exact cut loops."""
    from factory.avatar import c5_derive as D

    skin = cut["skin"]
    cloth = cut["cloth"]
    skin_vertices = np.asarray(skin["vertices"], float)
    cloth_vertices = np.asarray(offset_cloth_vertices, float)
    if len(cloth_vertices) != len(cloth["vertices"]):
        raise ValueError("offset cloth vertices must match the P3 cloth sheet")
    skin_faces = np.asarray(skin["faces"], np.int64)
    cloth_faces = np.asarray(cloth["faces"], np.int64)
    skin_loop = np.asarray(skin["hem_loop"], np.int64)
    cloth_loop = np.asarray(cloth["hem_loop"], np.int64)
    bridge = (loft_hem_pocket(
        skin_vertices[skin_loop], cloth_vertices[cloth_loop], **loft_kwargs)
        if loft_kwargs is not None else bridge_hem_loops(
            skin_vertices[skin_loop], cloth_vertices[cloth_loop]))

    base_count = len(skin_vertices)
    points = [*skin_vertices.tolist(), *cloth_vertices.tolist()]
    base_faces = np.vstack([skin_faces, cloth_faces + base_count])
    schedule = bridge["row_vertex_counts"]
    starts = np.cumsum([0] + schedule[:-1])
    mapping = {}
    _aligned_skin, _aligned_cloth, _alignment_check, skin_order, cloth_order = (
        _align_closed(skin_vertices[skin_loop], cloth_vertices[cloth_loop]))
    aligned_skin = skin_loop[skin_order]
    aligned_cloth = cloth_loop[cloth_order]
    for index, vertex in enumerate(aligned_skin):
        mapping[int(starts[0] + index)] = int(vertex)
    for index, vertex in enumerate(aligned_cloth):
        mapping[int(starts[-1] + index)] = int(base_count + vertex)
    first_interior = int(schedule[0])
    last_interior = int(sum(schedule) - schedule[-1])
    for local in range(first_interior, last_interior):
        mapping[local] = len(points)
        points.append(bridge["vertices"][local].tolist())

    bridge_triangles = []
    for face in bridge["faces"]:
        mapped = [mapping[int(vertex)] for vertex in face]
        if len(mapped) == 3:
            bridge_triangles.append(mapped)
        elif len(mapped) == 4:
            bridge_triangles.extend((
                [mapped[0], mapped[1], mapped[2]],
                [mapped[0], mapped[2], mapped[3]],
            ))
        else:
            raise RuntimeError("region_retopo returned a non triangle/quad face")
    bridge_triangles, winding = D.copy_component_winding_from_boundary(
        base_faces, skin_loop.tolist(), np.asarray(bridge_triangles, np.int64))
    faces = np.vstack([base_faces, bridge_triangles])
    points = np.asarray(points, float)
    faults = D.directed_edge_faults(faces)
    component_count, _labels = D.components(faces)
    loops = D.boundary_loops_tri(faces)
    face_zone = np.asarray(
        [EXPOSED_ZONE] * len(skin_faces) +
        [UNDER_GARMENT_ZONE] * len(cloth_faces) +
        [bridge["report"]["zone"]] * len(bridge_triangles), object)
    return {
        "vertices": points,
        "faces": faces,
        "face_zone": face_zone,
        "bridge_face_ids": np.arange(
            len(base_faces), len(faces), dtype=np.int64),
        "skin_face_count": int(len(skin_faces)),
        "cloth_face_count": int(len(cloth_faces)),
        "report": {
            **bridge["report"],
            "winding": winding,
            "hem_bridge_faces": int(len(bridge_triangles)),
            "connected_components": int(component_count),
            "boundary_loop_count": int(len(loops)),
            "boundary_loop_vertex_counts": sorted(map(len, loops), reverse=True),
            **faults,
        },
    }


def band_quality(vertices, faces, face_ids, *, tiny_area_m2=1e-7) -> dict:
    """Measure the frozen G2 quantities on one named source-bound band."""
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    selected = set(map(int, np.asarray(face_ids, np.int64)))
    tri = points[triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(double_area[:, None], 1e-18)
    edge_faces = {}
    for face_index, face in enumerate(triangles):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                int(face_index))
    angles = []
    for linked in edge_faces.values():
        if len(linked) != 2 or not selected.intersection(linked):
            continue
        angles.append(float(np.degrees(np.arccos(np.clip(
            normal[linked[0]] @ normal[linked[1]], -1.0, 1.0)))))
    ratios = []
    for face_index in sorted(selected):
        face = triangles[face_index]
        lengths = np.linalg.norm(
            points[face] - points[np.roll(face, -1)], axis=1)
        ratios.append(float(lengths.max() / max(lengths.min(), 1e-18)))
    values = np.asarray(angles, float)
    selected_array = np.asarray(sorted(selected), np.int64)
    return {
        "face_count": int(len(selected)),
        "dihedral_edge_count": int(len(values)),
        "dihedral_p95_deg": float(np.percentile(values, 95)) if len(values) else 0.0,
        "dihedral_max_deg": float(values.max(initial=0.0)),
        "vertex_edge_ratio_max": float(max(ratios, default=0.0)),
        "tiny_face_count": int(np.count_nonzero(
            double_area[selected_array] * 0.5 < float(tiny_area_m2))),
    }


def extraction_problems(report: dict) -> list[str]:
    """Refuse S2 when S1 did not produce the declared seamless surface."""
    problems = []
    loops = report.get("boundary_loop_count")
    if loops not in (4, 6):
        problems.append(
            f"S1 boundary loop count {loops!r} is not four interfaces "
            "(4 loops, or 6 with a composite upper-girdle)")
    if report.get("under_sheet_status") != "EXCLUDED_SEAMLESSLY":
        problems.append(
            "S1 tucked-under sheet was not excluded without opening a waist boundary")
    if report.get("unexpected_waist_boundary_edges", 0) != 0:
        problems.append(
            "S1 has %d unexpected waist boundary edges" %
            int(report["unexpected_waist_boundary_edges"]))
    return problems


def _ids_hash(values) -> str:
    rows = np.asarray(sorted(set(map(int, values))), dtype="<i8")
    return hashlib.sha256(rows.tobytes()).hexdigest()


def extract_whole_surface(vertices, faces, skin_vertex, *, z_min, z_max,
                          x_max, waistband_z, hem_band_m=0.006,
                          normal_min_dot=0.5) -> dict:
    """S1: select torso skin and shorts, excluding the tucked-under sheet."""
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    skin_vertex = np.asarray(skin_vertex, bool)
    tri = points[triangles]
    centroids = tri.mean(axis=1)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-18)
    radial = centroids.copy()
    radial[:, 2] = 0.0
    radial[:, 1] -= float(np.median(centroids[:, 1]))
    radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-18)
    dots = np.einsum("ij,ij->i", normals, radial)
    if float(np.median(dots[np.isfinite(dots)])) < 0.0:
        dots *= -1.0
    face_skin = skin_vertex[triangles].sum(axis=1) >= 2
    spatial = ((centroids[:, 2] >= float(z_min)) &
               (centroids[:, 2] <= float(z_max)) &
               (np.abs(centroids[:, 0]) <= float(x_max)))
    face_shorts = spatial & ~face_skin & (centroids[:, 2] <= float(waistband_z))
    face_exposed = spatial & face_skin
    selected = face_exposed | face_shorts
    hem = np.abs(centroids[:, 2] - float(waistband_z)) <= float(hem_band_m)
    dropped = selected & hem & (dots < float(normal_min_dot))
    selected &= ~dropped
    ids = np.flatnonzero(selected)
    return {
        "face_ids": ids,
        "faces": triangles[ids],
        "skin_face_ids": np.flatnonzero(face_exposed & ~dropped),
        "shorts_face_ids": np.flatnonzero(face_shorts & ~dropped),
        "hem_undersheet_faces_dropped": np.flatnonzero(dropped),
        "skin_face_ids_sha256": _ids_hash(np.flatnonzero(face_exposed & ~dropped)),
        "shorts_face_ids_sha256": _ids_hash(np.flatnonzero(face_shorts & ~dropped)),
        "normal_min_dot": float(normal_min_dot),
    }


def derive_whole_surface(vertices, faces, *, relief_vertex_mask=None,
                         target_faces=20000, frozen_face_mask=None, lock_all_boundary=False) -> dict:
    """S2: lock boundaries/relief, collapse decimate, then exact shrinkwrap.

    Rev 12 W3: `frozen_face_mask` (one bool per input face) names faces derived at the density rule by construction.  Every vertex
    of a frozen face is locked, so no collapse touches the face; the result reports the frozen count before and after (tolerance 0),
    and the step REFUSES when the frozen faces alone exceed the budget (the fix is upstream, in the density schedule)."""
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    used = np.unique(triangles.ravel())
    remap = np.full(len(points), -1, np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    local_points = points[used]
    local_faces = remap[triangles]
    lock, raw_rim_vertices = R.rim_lock(local_points, local_faces, 0.0004)
    if lock_all_boundary:
        # seam order C1: a cut ring was built on its plane at the density rule; S2 may not drop its non-surviving vertices (that pulled the ring off its plane)
        lock[np.unique(np.concatenate([np.asarray(lp, np.int64) for lp in D.boundary_loops_tri(local_faces)]))] = True
    if relief_vertex_mask is not None:
        supplied = np.asarray(relief_vertex_mask, bool)
        if len(supplied) != len(points):
            raise ValueError("relief_vertex_mask must match source vertices")
        lock |= supplied[used]
    target = min(35000, max(20000, int(target_faces)))
    frozen_ids = np.zeros(0, np.int64)
    if frozen_face_mask is not None:
        mask = np.asarray(frozen_face_mask, bool)
        if len(mask) != len(triangles):
            raise ValueError("frozen_face_mask must match faces")
        frozen_ids = np.flatnonzero(mask)
        if len(frozen_ids) >= target:
            raise RuntimeError(
                f"S2 refuses: {len(frozen_ids)} derived faces are frozen and the budget is {target}; "
                "the fix is the density schedule's share for the zone, not a collapse")
        lock[np.unique(local_faces[frozen_ids].ravel())] = True
    dec_v, dec_f, _dec_lock, stats = R.collapse_decimate(
        local_points, local_faces, lock, target)
    source = D.SourceSurface(local_points, local_faces)
    pinned, distance, face_ids = source.closest(dec_v, k=96)
    stats = dict(stats)
    if frozen_face_mask is not None:
        check = frozen_faces_untouched(local_points, local_faces, frozen_ids, pinned, dec_f)
        stats["frozen_faces"] = check
        if not check["ok"]:
            raise RuntimeError(f"S2 touched {check['frozen_faces_missing']} frozen derived faces (tolerance 0)")
    stats.update({
        "allocation_floor": 20000,
        "allocation_ceiling": 35000,
        "target_faces": target,
        "raw_rim_vertices": int(raw_rim_vertices),
        "locked_vertices": int(lock.sum()),
        "exact_shrinkwrap_max_mm": float(distance.max(initial=0.0) * 1000.0),
    })
    return {"vertices": pinned, "faces": dec_f,
            "source_face_ids": face_ids, "report": stats}


def _boundary_loop_census(vertices, faces, *, vertex_zones=None,
                          declared_interface_count=4) -> list[dict]:
    """Describe every open loop, marking only the largest declared interfaces."""
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    zones = None if vertex_zones is None else np.asarray(vertex_zones, object)
    loops = D.boundary_loops_tri(triangles)
    declared = set(sorted(range(len(loops)), key=lambda i: len(loops[i]),
                          reverse=True)[:int(declared_interface_count)])
    rows = []
    for index, loop in enumerate(loops):
        ids = np.asarray(loop, np.int64)
        zone = "UNMEASURED"
        if zones is not None and len(ids):
            values, counts = np.unique(zones[ids], return_counts=True)
            zone = str(values[int(np.argmax(counts))])
        rows.append({
            "loop_index": int(index),
            "vertex_ids": list(map(int, loop)),
            "size": int(len(loop)),
            "zone": zone,
            "centroid_m": points[ids].mean(axis=0).tolist() if len(ids) else None,
            "declared_interface": bool(index in declared),
        })
    return rows


def _ear_clip_loop(vertices, loop):
    """Triangulate a small 3-D boundary polygon using only its own vertices."""
    ids = list(reversed(list(map(int, loop))))
    points = np.asarray(vertices, float)[ids]
    centre = points.mean(axis=0)
    _u, _s, vh = np.linalg.svd(points - centre, full_matrices=False)
    plane = (points - centre) @ vh[:2].T
    area = 0.5 * float(np.sum(
        plane[:, 0] * np.roll(plane[:, 1], -1) -
        plane[:, 1] * np.roll(plane[:, 0], -1)))
    if area < 0.0:
        ids.reverse(); plane = plane[::-1].copy()

    work = list(range(len(ids)))
    result = []

    def cross2(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1]) -
                (b[1] - a[1]) * (c[0] - a[0]))

    def inside(p, a, b, c):
        values = (cross2(a, b, p), cross2(b, c, p), cross2(c, a, p))
        return min(values) >= -1e-14

    while len(work) > 3:
        clipped = False
        for slot, current in enumerate(work):
            prev = work[(slot - 1) % len(work)]
            nxt = work[(slot + 1) % len(work)]
            if cross2(plane[prev], plane[current], plane[nxt]) <= 1e-14:
                continue
            if any(inside(plane[other], plane[prev], plane[current], plane[nxt])
                   for other in work if other not in (prev, current, nxt)):
                continue
            result.append([ids[prev], ids[current], ids[nxt]])
            work.pop(slot); clipped = True; break
        if not clipped:
            raise RuntimeError(
                f"small boundary loop {sorted(ids)} could not be ear-clipped")
    result.append([ids[work[0]], ids[work[1]], ids[work[2]]])
    return result


def close_small_holes(vertices, faces, *, max_vertices=6,
                      declared_interface_count=4,
                      vertex_zones=None) -> dict:
    """H2: close bounded holes and refuse any undeclared larger opening.

    The largest ``declared_interface_count`` loops are component interfaces.
    Every other loop must fit the explicit small-hole bound; it is ear-clipped
    with its existing vertices, so no source correspondence can move.
    """
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    census = _boundary_loop_census(
        points, triangles, vertex_zones=vertex_zones,
        declared_interface_count=declared_interface_count)
    holes = [row for row in census if not row["declared_interface"]]
    oversized = [row for row in holes if row["size"] > int(max_vertices)]
    if oversized:
        row = oversized[0]
        raise RuntimeError(
            f"undeclared boundary loop has {row['size']} vertices; "
            f"maximum automatic closure is {int(max_vertices)}")
    added = []
    closed = []
    for row in holes:
        new_faces = _ear_clip_loop(points, row["vertex_ids"])
        added.extend(new_faces)
        closed.append({
            "event": "HOLE_CLOSED",
            "vertex_ids": sorted(row["vertex_ids"]),
            "size": row["size"],
            "zone": row["zone"],
            "triangles_added": int(len(new_faces)),
        })
    output_faces = (np.vstack([triangles, np.asarray(added, np.int64)])
                    if added else triangles.copy())
    faults = D.directed_edge_faults(output_faces)
    if faults["same_direction_twice"] or faults["non_manifold_edges"]:
        raise RuntimeError("small-hole closure produced invalid topology")
    return {
        "vertices": points.copy(), "faces": output_faces,
        "report": {
            "method": "ear-clip existing loop vertices",
            "max_vertices": int(max_vertices),
            "declared_interface_count": int(declared_interface_count),
            "before": census,
            "closed": closed,
            "closed_count": int(len(closed)),
            "after": _boundary_loop_census(
                points, output_faces, vertex_zones=vertex_zones,
                declared_interface_count=declared_interface_count),
        },
    }


def _even_closed(points, count, phase=0.0):
    points = np.asarray(points, float)
    edge = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edge, axis=1)
    perimeter = float(lengths.sum())
    if len(points) < 3 or perimeter <= 0.0:
        raise ValueError("ring needs at least three noncoincident points")
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    samples = (np.arange(int(count), dtype=float) + float(phase)) * perimeter / int(count)
    out = []
    for sample in samples:
        index = min(int(np.searchsorted(cumulative, sample, side="right") - 1),
                    len(points) - 1)
        fraction = (sample - cumulative[index]) / max(lengths[index], 1e-18)
        out.append(points[index] + edge[index] * fraction)
    return np.asarray(out, float)


def classify_boundary_rings(vertices, faces) -> dict[str, list[int]]:
    """S3: identify the four component interfaces by spatial identity.

    The upper-girdle is a composite interface: its neck/torso and two arm
    openings are three disjoint loops owned by one downstream
    neck-and-shoulders component.  Older fixtures contain one already-joined
    upper loop, so both representations are accepted explicitly.
    """
    from factory.avatar import c5_derive as D
    points = np.asarray(vertices, float)
    loops = D.boundary_loops_tri(np.asarray(faces, np.int64))
    if len(loops) not in (4, 6):
        raise RuntimeError(
            "c007 requires four interfaces (four loops, or six when the "
            f"upper-girdle is three-loop composite), found {len(loops)}")
    rows = [(loop, points[np.asarray(loop)].mean(axis=0)) for loop in loops]
    upper_rows = sorted(rows, key=lambda row: float(row[1][2]), reverse=True)[
        : (3 if len(rows) == 6 else 1)]
    remaining = [row for row in rows if all(row is not upper for upper in upper_rows)]
    tail = max(remaining, key=lambda row: float(row[1][1]))
    hips = [row for row in remaining if row is not tail]
    left = max(hips, key=lambda row: float(row[1][0]))
    right = min(hips, key=lambda row: float(row[1][0]))
    upper_value = ([list(map(int, row[0])) for row in upper_rows]
                   if len(upper_rows) > 1 else list(map(int, upper_rows[0][0])))
    return {"upper-girdle": upper_value,
            "hip-left": list(map(int, left[0])),
            "hip-right": list(map(int, right[0])),
            "tail-root": list(map(int, tail[0]))}


def resample_rings(vertices, rings) -> dict:
    """Evenly redistribute each exact cut loop without leaving its cut plane."""
    points = np.asarray(vertices, float).copy()
    report = {}
    for name, loop in rings.items():
        subloops = loop if loop and isinstance(loop[0], (list, tuple, np.ndarray)) else [loop]
        rows, all_edges, deviations, centres, normals = [], [], [], [], []
        for subloop in subloops:
            ids = np.asarray(subloop, np.int64)
            before = points[ids]
            centre = before.mean(axis=0)
            _u, _s, vh = np.linalg.svd(before - centre, full_matrices=False)
            normal = vh[-1]
            sampled = _even_closed(before, len(ids))
            sampled -= ((sampled - centre) @ normal)[:, None] * normal
            points[ids] = sampled
            edge = np.linalg.norm(np.roll(sampled, -1, axis=0) - sampled, axis=1)
            rows.append(ids.tolist()); all_edges.extend(edge.tolist())
            deviations.extend(np.abs((sampled - centre) @ normal).tolist())
            centres.append(centre); normals.append(normal)
        flat = [vertex for row in rows for vertex in row]
        report[name] = {"zone": RIM_ZONE, "loop": rows[0] if len(rows) == 1 else rows,
                        "loop_count": len(rows),
                        "vertex_count": int(len(flat)), "closed": True,
                        "center": np.mean(centres, axis=0).tolist(),
                        "normal": np.mean(normals, axis=0).tolist(),
                        "planar_dev_mm": float(max(deviations, default=0.0) * 1000.0),
                        "edge_min_mm": float(min(all_edges, default=0.0) * 1000.0),
                        "edge_max_mm": float(max(all_edges, default=0.0) * 1000.0),
                        "source_bound_rows": 3}
    return {"vertices": points, "rings": report}


def offset_garment_zone(vertices, faces, garment_vertices, *, t_mm,
                        iterations=20, feather_rings=3) -> dict:
    """S4: inset shorts-derived vertices and feather to zero at exposed skin."""
    from factory.avatar import c5_derive as D
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    garment = np.asarray(garment_vertices, bool)
    if len(garment) != len(points):
        raise ValueError("garment_vertices must match vertices")
    graph = [set() for _ in points]
    for face in triangles:
        for a, b in zip(face, np.roll(face, -1)):
            graph[int(a)].add(int(b)); graph[int(b)].add(int(a))
    boundary = np.asarray([
        garment[index] and any(not garment[other] for other in graph[index])
        for index in range(len(points))], bool)
    distance = np.full(len(points), feather_rings + 1, np.int32)
    frontier = set(map(int, np.flatnonzero(boundary)))
    distance[list(frontier)] = 0
    for ring in range(1, int(feather_rings) + 1):
        frontier = {other for vertex in frontier for other in graph[vertex]
                    if garment[other] and distance[other] > ring}
        if not frontier:
            break
        distance[list(frontier)] = ring
    normals = D.tri_vertex_normals(points, triangles)
    weight = np.zeros(len(points), float)
    weight[garment] = np.minimum(
        distance[garment] / max(float(feather_rings), 1.0), 1.0)
    displaced = points.copy()
    displaced -= normals * (float(t_mm) / 1000.0) * weight[:, None]
    before_filter = displaced.copy()
    free = garment & (distance > int(feather_rings))
    if free.any() and int(iterations) > 0:
        displaced = D.taubin_tri(displaced, triangles, free,
                                 iters=int(iterations))
    displacement = np.linalg.norm(displaced - points, axis=1) * 1000.0
    exposed = ~garment
    return {"vertices": displaced, "garment_vertices": garment,
            "zone_boundary_vertices": np.flatnonzero(boundary),
            "report": {
                "t_mm": float(t_mm), "filter": "Taubin",
                "filter_iterations": int(iterations),
                "feather_rings": int(feather_rings),
                "zone_displacement_max_mm": float(displacement[garment].max(initial=0.0)),
                "zone_displacement_p99_mm": float(np.percentile(
                    displacement[garment], 99)) if garment.any() else 0.0,
                "exposed_skin_max_displacement_mm": float(
                    displacement[exposed].max(initial=0.0)),
                "filter_move_max_mm": float(np.linalg.norm(
                    displaced - before_filter, axis=1).max(initial=0.0) * 1000.0),
            }}


def _normal_highpass_mm(vertices, faces) -> np.ndarray:
    """Return intrinsic one-ring normal displacement for every vertex."""
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    graph = [set() for _ in points]
    for face in triangles:
        for a, b in zip(face, np.roll(face, -1)):
            graph[int(a)].add(int(b)); graph[int(b)].add(int(a))
    normals = D.tri_vertex_normals(points, triangles)
    values = np.zeros(len(points), float)
    for index, neighbours in enumerate(graph):
        if neighbours:
            local_mean = points[np.asarray(sorted(neighbours), np.int64)].mean(0)
            values[index] = abs(float(
                np.dot(points[index] - local_mean, normals[index]))) * 1000.0
    return values


def smooth_then_offset_cloth_sheet(vertices, faces, *, hem_loop, hip_loops,
                                   t_mean_mm, iterations=200,
                                   feather_rings=3, margin_mm=1.0,
                                   radial_only=False, curvature_aware_spacing_m=None,
                                   enforce_fold_detectors=True, allow_irregular_taubin=False) -> dict:
    """M8: smooth raw cloth, then inset it by its measured wrinkle envelope.

    Boundary loops remain exact construction interfaces.  The wrinkle
    amplitude is measured on the raw cloth before smoothing and determines
    ``t_zone = max(t_mean, amplitude_p95 + margin)``.  Offset is deliberately
    last, so smoothing cannot refill wrinkle troughs through the cloth shell.
    """
    from factory.avatar import c5_derive as D

    raw = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    if int(iterations) > 0 and not allow_irregular_taubin:
        problems = taubin_mesh_problems(raw, triangles)
        if problems:
            raise RuntimeError("; ".join(problems))
    boundary = {vertex for loop in D.boundary_loops_tri(triangles)
                for vertex in loop}
    movable = np.ones(len(raw), bool)
    if boundary:
        movable[list(boundary)] = False
    highpass = _normal_highpass_mm(raw, triangles)
    subject = highpass[movable] if movable.any() else highpass
    amplitude = float(np.percentile(subject, 95)) if len(subject) else 0.0
    t_zone = max(float(t_mean_mm), amplitude + float(margin_mm))
    smoothed = raw.copy()
    if movable.any() and int(iterations) > 0:
        smoothed = D.taubin_tri(
            raw, triangles, movable, iters=int(iterations),
            lam=0.5, mu=-0.53)
        smoothed[~movable] = raw[~movable]
    offset = offset_cloth_sheet(
        smoothed, triangles, hem_loop=hem_loop, hip_loops=hip_loops,
        t_mm=t_zone, iterations=0, feather_rings=feather_rings,
        radial_only=radial_only, curvature_aware_spacing_m=curvature_aware_spacing_m,
        enforce_fold_detectors=enforce_fold_detectors, allow_irregular_taubin=allow_irregular_taubin)
    movement = np.linalg.norm(smoothed - raw, axis=1) * 1000.0
    report = dict(offset["report"])
    report.update({
        "method": "M8_SMOOTH_RAW_CLOTH_THEN_OFFSET_INWARD",
        "stage_order": [
            "measure_raw_cloth_highpass",
            "smooth_raw_cloth",
            "offset_smoothed_cloth_inward",
        ],
        "raw_wrinkle_amplitude_p95_mm": amplitude,
        "t_mean_mm": float(t_mean_mm),
        "margin_mm": float(margin_mm),
        "t_zone_mm": t_zone,
        "smoothing_iterations": int(iterations),
        "smoothing_move_max_mm": float(movement.max(initial=0.0)),
        "smoothing_move_p99_mm": (float(np.percentile(movement, 99))
                                    if len(movement) else 0.0),
        "protected_boundary_vertices": int(len(boundary)),
    })
    return {
        "vertices": offset["vertices"],
        "smoothed_reference": smoothed,
        "weights": offset["weights"],
        "report": report,
    }


def zone_report(vertices, faces, garment_vertices, rings, offset_report) -> dict:
    """S5: enumerate source-derived authority without authored seam/socket."""
    triangles = np.asarray(faces, np.int64)
    garment = np.asarray(garment_vertices, bool)
    face_garment = garment[triangles].sum(axis=1) >= 2
    rim_rows = []
    for name, row in rings.items():
        rim_rows.append({"zone": RIM_ZONE, "ring_name": name,
                         "vertices": int(row["vertex_count"]),
                         "source_bound_rows": int(row["source_bound_rows"]),
                         "status": "OPEN_COMPONENT_INTERFACE"})
    return {
        "schema": "af-c007-zone-report/1",
        "construction_profile": PROFILE,
        "zones": [
            {"zone": EXPOSED_ZONE, "status": "SOURCE_DERIVED",
             "faces": int((~face_garment).sum())},
            {"zone": UNDER_GARMENT_ZONE,
             "status": "SOURCE_DERIVED_DETERMINISTIC_OFFSET",
             "faces": int(face_garment.sum()), **dict(offset_report)},
            *rim_rows,
        ],
        "authored_faces": 0,
        "authored_socket": None,
    }


def garment_zone_smoothness_metrics_v1(vertices, faces, face_zones, *,
                                        exposed_zone=EXPOSED_ZONE,
                                        boundary_rings=3) -> dict:
    """X2 v1 (SUPERSEDED 2026-10-18, rev 6): one-ring high-pass on the mesh's OWN triangulation.

    It conflated triangulation regularity with surface relief (rev 5 D2: the same sheet reads 0.200 mm raw, 0.190 mm
    smoothed and 0.403 mm after decimation).  Kept only as the lesson's evidence and for the rev 4h smoother.

    Measure high-pass normal displacement inside and beside a garment zone.

    The metric implements X2's already-frozen subject.  It does not change the
    0.5 acceptance ratio: it supplies the two measurements that gate compares.
    Mixed-authority vertices form the boundary; the skin comparator is the
    exposed-only band within ``boundary_rings`` graph steps of that boundary.
    """
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    zones = np.asarray(face_zones, object)
    if len(zones) != len(triangles):
        raise ValueError("face_zones must match faces")
    garment_face = zones != exposed_zone
    incident = [[] for _ in points]
    graph = [set() for _ in points]
    for face_index, face in enumerate(triangles):
        for vertex in face:
            incident[int(vertex)].append(int(face_index))
        for a, b in zip(face, np.roll(face, -1)):
            graph[int(a)].add(int(b)); graph[int(b)].add(int(a))
    garment = np.asarray([
        bool(rows) and all(garment_face[row] for row in rows)
        for rows in incident], bool)
    exposed = np.asarray([
        bool(rows) and all(not garment_face[row] for row in rows)
        for rows in incident], bool)
    mixed = ~(garment | exposed)
    near = mixed.copy()
    frontier = set(map(int, np.flatnonzero(mixed)))
    for _ in range(int(boundary_rings)):
        frontier = {other for vertex in frontier for other in graph[vertex]
                    if not near[other]}
        if not frontier:
            break
        near[list(frontier)] = True
    skin_band = exposed & near
    if not garment.any() or not skin_band.any():
        raise RuntimeError("garment-zone smoothness has no measurable zone or skin band")
    normals = D.tri_vertex_normals(points, triangles)
    highpass = np.zeros(len(points), float)
    for index, neighbours in enumerate(graph):
        if not neighbours:
            continue
        local_mean = points[np.asarray(sorted(neighbours), np.int64)].mean(axis=0)
        highpass[index] = abs(float(
            np.dot(points[index] - local_mean, normals[index]))) * 1000.0

    def rms(mask):
        return float(np.sqrt(np.mean(np.square(highpass[mask]))))

    zone_rms = rms(garment)
    skin_rms = rms(skin_band)
    return {
        "method": "one-ring normal high-pass RMS",
        "boundary_rings": int(boundary_rings),
        "zone_vertices": int(garment.sum()),
        "hem_adjacent_exposed_vertices": int(skin_band.sum()),
        "zone_highpass_rms_mm": zone_rms,
        "hem_adjacent_exposed_rms_mm": skin_rms,
        "ratio": float(zone_rms / skin_rms),
    }


X2_FIT_RADIUS_FACTOR = 2.0       # quadric fit radius, in units of the sampling spacing
X2_BAND_WIDTH_FACTOR = 3.0       # skin comparison band width beyond the exclusion margin, in spacings
X2_MIN_NEIGHBOURS = 8
X2_SUPPORT_OFFSET_FACTOR = 0.35   # the neighbours must surround the sample: centroid within this x radius of it


def uniform_surface_samples(vertices, faces, spacing_m: float, face_mask=None, *, oversample: int = 3):
    """Deterministic, area-uniform samples of a piecewise-linear surface at ~`spacing_m`.

    Every triangle gets a barycentric lattice of sub-triangle side ~spacing/oversample; the dense set is then thinned
    to ONE sample per spacing-sized voxel (the one nearest the voxel's mean).  The result does not depend on how the
    surface happens to be triangulated: long thin and tiny triangles contribute by AREA.
    Returns (points[n,3], face_index[n])."""
    pts = np.asarray(vertices, float)
    tri = np.asarray(faces, np.int64)
    ids = np.arange(len(tri)) if face_mask is None else np.flatnonzero(np.asarray(face_mask, bool))
    if not len(ids):
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    corner = pts[tri[ids]]
    longest = np.maximum.reduce([np.linalg.norm(corner[:, 0] - corner[:, 1], axis=1),
                                 np.linalg.norm(corner[:, 1] - corner[:, 2], axis=1),
                                 np.linalg.norm(corner[:, 2] - corner[:, 0], axis=1)])
    divisions = np.maximum(1, np.ceil(longest / (float(spacing_m) / oversample)).astype(np.int64))
    dense, owner = [], []
    for m in np.unique(divisions):
        sel = np.flatnonzero(divisions == m)
        # centroids of the m*m sub-triangles of an m-division of the triangle (area-uniform)
        bary = []
        for i in range(int(m)):
            for j in range(int(m) - i):
                bary.append(((i + 1.0 / 3.0) / m, (j + 1.0 / 3.0) / m))
                if i + j < int(m) - 1:
                    bary.append(((i + 2.0 / 3.0) / m, (j + 2.0 / 3.0) / m))
        bary = np.asarray(bary)
        w0 = 1.0 - bary[:, 0] - bary[:, 1]
        c = corner[sel]
        dense.append((w0[None, :, None] * c[:, 0:1, :] + bary[None, :, 0:1] * c[:, 1:2, :] +
                      bary[None, :, 1:2] * c[:, 2:3, :]).reshape(-1, 3))
        owner.append(np.repeat(ids[sel], len(bary)))
    dense = np.vstack(dense)
    owner = np.concatenate(owner)
    keys = np.floor(dense / float(spacing_m)).astype(np.int64)
    _unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = np.bincount(inverse)
    mean = np.stack([np.bincount(inverse, weights=dense[:, k]) for k in range(3)], axis=1) / count[:, None]
    distance = np.linalg.norm(dense - mean[inverse], axis=1)
    order = np.lexsort((distance, inverse))                      # nearest to the voxel mean first, ties by index
    first = np.ones(len(order), bool)
    first[1:] = inverse[order][1:] != inverse[order][:-1]
    keep = order[first]
    return dense[keep], owner[keep]


def _quadric_residuals_mm(points, targets, radius_m, *, min_neighbours=X2_MIN_NEIGHBOURS, return_indices=False):
    """|height of each target above the least-squares quadric of its neighbours (excluding itself)|, millimetres."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    out, used = [], []
    for index in targets:
        near = [j for j in tree.query_ball_point(points[index], radius_m) if j != index]
        if len(near) < int(min_neighbours):
            continue
        local = points[near] - points[index]
        centre = local.mean(axis=0)
        if float(np.linalg.norm(centre)) > X2_SUPPORT_OFFSET_FACTOR * float(radius_m):
            continue                       # one-sided support (a free mesh edge): a quadric would extrapolate, not fit
        _u, _s, vt = np.linalg.svd(local - centre, full_matrices=False)
        axes = vt                                                # rows: two tangents then the normal
        x, y, z = (local - centre) @ axes[0], (local - centre) @ axes[1], (local - centre) @ axes[2]
        design = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
        coeff, *_ = np.linalg.lstsq(design, z, rcond=None)
        px, py, pz = (-centre) @ axes[0], (-centre) @ axes[1], (-centre) @ axes[2]
        fit = coeff @ np.array([1.0, px, py, px * px, px * py, py * py])
        out.append(abs(float(pz - fit)) * 1000.0)
        used.append(int(index))
    return (np.asarray(out, float), np.asarray(used, np.int64)) if return_indices else np.asarray(out, float)


def garment_zone_smoothness_metrics(vertices, faces, face_zones, *, spacing_m: float,
                                     exposed_zone=EXPOSED_ZONE,
                                     fit_radius_factor=X2_FIT_RADIUS_FACTOR,
                                     band_width_factor=X2_BAND_WIDTH_FACTOR, zone_names=None) -> dict:
    """X2 v2 (rev 6; rev 12 W5: `zone_names` restricts the measured zone samples to faces of those zones -- the derived zone only;
    loft and rim rows are transition rows governed by G2.  The boundary exclusion still uses the whole garment/skin boundary): triangulation-invariant zone-vs-skin smoothness.  Limit unchanged: ratio <= 0.5.

    PURPOSE (c005): the under-garment zone carries no baked wrinkle relief; it is as smooth as exposed skin.
    v1 measured a one-ring high-pass on the mesh's own triangulation and so also measured how regular that
    triangulation was.  v2 resamples the surface uniformly (`uniform_surface_samples`, spacing = the loft density rule's
    `target_edge`, passed in by the plan), measures every sample's height above the least-squares quadric of its
    neighbours within `fit_radius_factor` x spacing, and compares the zone with the exposed skin band on IDENTICAL
    sampling.  Samples within the fit radius of the zone/skin boundary are excluded from both (the join is not relief);
    the band is the exposed samples in the next `band_width_factor` x spacing, a width in METRES rather than graph rings.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(vertices, float)
    tri = np.asarray(faces, np.int64)
    zones = np.asarray(face_zones, object)
    if len(zones) != len(tri):
        raise ValueError("face_zones must match faces")
    h = float(spacing_m)
    if not h > 0.0:
        raise ValueError("spacing_m must be positive (the loft target_edge)")
    garment_face = zones != exposed_zone
    radius = float(fit_radius_factor) * h
    # boundary: vertices shared by garment and exposed faces, densified along the mixed edges
    seen: dict = {}
    for fi, f in enumerate(tri):
        for a, b in zip(f, np.roll(f, -1)):
            seen.setdefault((min(int(a), int(b)), max(int(a), int(b))), set()).add(bool(garment_face[fi]))
    edges = [e for e, kinds in seen.items() if len(kinds) == 2]
    if not edges:
        raise RuntimeError("garment-zone smoothness has no zone/skin boundary")
    e = np.asarray(edges, np.int64)
    length = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
    steps = np.maximum(2, np.ceil(length / (h / 2.0)).astype(np.int64) + 1)
    boundary = np.vstack([pts[a] + (pts[b] - pts[a]) * np.linspace(0, 1, n)[:, None]
                          for (a, b), n in zip(e, steps)])
    tree = cKDTree(boundary)
    # sample only where it can matter: the whole garment zone, and exposed faces near the boundary
    near_vertex = tree.query(pts, k=1)[0] <= (radius + float(band_width_factor) * h + 2.0 * h)
    exposed_near = (~garment_face) & near_vertex[tri].any(axis=1)
    mask = garment_face | exposed_near
    samples, owner = uniform_surface_samples(pts, tri, h, mask)
    boundary_distance = tree.query(samples, k=1)[0]
    in_zone = garment_face[owner] & (boundary_distance >= radius)
    if zone_names is not None:
        in_zone &= np.isin(zones[owner], list(zone_names))
    in_band = (~garment_face[owner]) & (boundary_distance >= radius) & (boundary_distance <= radius + float(band_width_factor) * h)
    if not in_zone.any() or not in_band.any():
        raise RuntimeError("garment-zone smoothness has no measurable zone or skin band")
    zone_r = _quadric_residuals_mm(samples, np.flatnonzero(in_zone), radius)
    band_r = _quadric_residuals_mm(samples, np.flatnonzero(in_band), radius)
    if not len(zone_r) or not len(band_r):
        raise RuntimeError("garment-zone smoothness: too few neighbours to fit")
    zone_rms = float(np.sqrt(np.mean(np.square(zone_r))))
    skin_rms = float(np.sqrt(np.mean(np.square(band_r))))
    return {
        "method": "uniform-resample quadric residual (X2 v2)",
        "definition_version": 2,
        "spacing_m": h, "fit_radius_m": radius,
        "boundary_exclusion_m": radius, "band_width_m": float(band_width_factor) * h,
        "zone_vertices": int(len(zone_r)),                      # kept under the v1 key names: these are samples
        "hem_adjacent_exposed_vertices": int(len(band_r)),
        "zone_highpass_rms_mm": zone_rms,
        "hem_adjacent_exposed_rms_mm": skin_rms,
        "ratio": float(zone_rms / skin_rms) if skin_rms > 0.0 else float("inf"),
    }


def smooth_authored_zone(vertices, faces, zone_vertices, *, face_zones,
                         protected_vertices=None, target_ratio=0.5,
                         max_iters=200, block_iters=20) -> dict:
    """Smooth only under-garment interior vertices until X2 is green.

    Rev 4h deliberately protects every supplied interface/join/rim vertex and
    all vertices outside the under-garment zone.  Taubin blocks use the frozen
    lambda/mu pair and are measured after each block; no unmeasured iteration
    is accepted.
    """
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float).copy()
    original = points.copy()
    triangles = np.asarray(faces, np.int64)
    zone = np.asarray(zone_vertices, bool)
    protected = (np.zeros(len(points), bool) if protected_vertices is None
                 else np.asarray(protected_vertices, bool))
    if len(zone) != len(points) or len(protected) != len(points):
        raise ValueError("zone and protected masks must match vertices")
    block = int(block_iters)
    maximum = int(max_iters)
    if block <= 0 or maximum < block or maximum % block:
        raise ValueError("max_iters must be a positive multiple of block_iters")
    movable = zone & ~protected
    before = garment_zone_smoothness_metrics_v1(
        points, triangles, face_zones)
    history = [{"iterations": 0, **before}]
    used = 0
    while history[-1]["ratio"] > float(target_ratio) and used < maximum:
        points = D.taubin_tri(
            points, triangles, movable, iters=block, lam=0.5, mu=-0.53)
        # Make the preservation contract byte-exact even if the smoothing
        # implementation changes its internal update scheme later.
        points[~movable] = original[~movable]
        used += block
        history.append({
            "iterations": used,
            **garment_zone_smoothness_metrics_v1(points, triangles, face_zones),
        })
    displacement = np.linalg.norm(points - original, axis=1) * 1000.0
    moved = displacement[movable]
    return {
        "vertices": points,
        "report": {
            "method": "Taubin interior-only lambda=0.5 mu=-0.53",
            "target_ratio": float(target_ratio),
            "max_iterations": maximum,
            "block_iterations": block,
            "iterations_used": used,
            "before_ratio": float(before["ratio"]),
            "after_ratio": float(history[-1]["ratio"]),
            "target_reached": bool(history[-1]["ratio"] <= float(target_ratio)),
            "movable_vertices": int(movable.sum()),
            "protected_vertices": int(protected.sum()),
            "max_displacement_mm": float(moved.max(initial=0.0)),
            "p99_displacement_mm": (float(np.percentile(moved, 99))
                                      if len(moved) else 0.0),
            "history": history,
        },
    }


def tail_ring_problems(metrics: dict, *, planarity_limit_mm: float = 1.0) -> list[str]:
    """Gate an open tail interface ring without inventing a socket collar."""
    row = (metrics.get("interfaces") or {}).get("tail-root") or {}
    problems = []
    planar = row.get("planar_dev_mm")
    if planar is None or float(planar) > float(planarity_limit_mm):
        problems.append(
            f"tail-root ring planarity {planar!r} mm > {planarity_limit_mm} mm")
    if row.get("closed") is not True:
        problems.append("tail-root interface ring is not closed")
    if metrics.get("chirality_ok") is not True:
        problems.append("tail-root interface chirality is not proven")
    ring_edges = row.get("vertex_count")
    boundary_edges = row.get("boundary_edges")
    if ring_edges is None or boundary_edges is None or int(boundary_edges) != int(ring_edges):
        problems.append(
            f"tail-root boundary edges {boundary_edges!r} != ring edges {ring_edges!r}")
    return problems


def garment_zone_smoothness_problems(metrics: dict, *, max_ratio: float = 0.5) -> list[str]:
    """Require the offset shorts zone to be smoother than adjoining skin."""
    row = metrics.get("garment_zone_smoothness") or {}
    zone_rms = row.get("zone_highpass_rms_mm")
    skin_rms = row.get("hem_adjacent_exposed_rms_mm")
    if zone_rms is None or skin_rms is None or float(skin_rms) <= 0.0:
        return ["garment-zone smoothness was not measured"]
    ratio = float(zone_rms) / float(skin_rms)
    if ratio > float(max_ratio):
        return [
            f"garment-zone high-pass RMS ratio {ratio:.6f} > {max_ratio} "
            "(hem ridge or cloth relief remains)"
        ]
    return []


def under_garment_zone_bounds_problems(metrics: dict, *,
                                       inward_margin_mm: float = 1.0) -> list[str]:
    """Gate rev-4h's smoothed skin against the original cloth envelope.

    The raw offset is diagnostic rather than a correspondence target: its
    wrinkles are the defect being removed.  The accepted surface must stay on
    the inside of the source cloth and may move inward only by the measured
    wrinkle depth plus the fixed one-millimetre construction margin.
    """
    row = metrics.get("under_garment_zone_bounds") or {}
    outside = row.get("max_signed_outside_mm")
    inward = row.get("max_inward_deviation_from_raw_offset_mm")
    wrinkle = row.get("measured_wrinkle_depth_mm")
    if outside is None or inward is None or wrinkle is None:
        return ["under-garment zone bounds were not measured"]
    problems = []
    if float(outside) > 0.0:
        problems.append(
            f"under-garment skin protrudes {float(outside):.6f} mm outside "
            "source cloth")
    limit = float(wrinkle) + float(inward_margin_mm)
    if float(inward) > limit:
        problems.append(
            f"under-garment inward deviation {float(inward):.6f} mm > "
            f"measured wrinkle depth {float(wrinkle):.6f} mm + "
            f"{float(inward_margin_mm):.1f} mm")
    return problems


G2_BANDS = ("upper-girdle", "hip-left", "hip-right", "tail-root",
            "hem-bridge")


def source_band_row_problems(name: str, row: dict, *,
                             p95_limit_deg: float = 30.0,
                             max_limit_deg: float = 60.0,
                             edge_ratio_limit: float = 4.0) -> list[str]:
    """Evaluate one measured G2 band without inventing sibling rows."""
    if not isinstance(row, dict):
        return [f"G2 band {name}: unmeasured"]
    problems = []
    p95 = row.get("dihedral_p95_deg")
    maximum = row.get("dihedral_max_deg")
    ratio = row.get("vertex_edge_ratio_max")
    tiny = row.get("tiny_face_count")
    if p95 is None or float(p95) > p95_limit_deg:
        problems.append(f"G2 band {name}: dihedral p95 {p95!r} > {p95_limit_deg}")
    if maximum is None or float(maximum) > max_limit_deg:
        problems.append(f"G2 band {name}: dihedral max {maximum!r} > {max_limit_deg}")
    if ratio is None or float(ratio) > edge_ratio_limit:
        problems.append(f"G2 band {name}: edge ratio {ratio!r} > {edge_ratio_limit}")
    if tiny is None or int(tiny) != 0:
        problems.append(f"G2 band {name}: tiny faces {tiny!r} != 0")
    return problems


def source_band_problems(metrics: dict, *, p95_limit_deg: float = 30.0,
                         max_limit_deg: float = 60.0,
                         edge_ratio_limit: float = 4.0) -> list[str]:
    """Gate source-bound rim and zone bands with the frozen G2 limits."""
    rows = metrics.get("source_bound_bands") or {}
    problems = []
    names = list(G2_BANDS)
    # Historical c006 evidence named this band before the pocket-cut method
    # replaced it with HEM_BRIDGE.  Score it when present so the frozen
    # eighty-degree negative control remains a negative control.
    if "waistband-zone-boundary" in rows:
        names.append("waistband-zone-boundary")
    for name in names:
        row = rows.get(name)
        problems.extend(source_band_row_problems(
            name, row,
            p95_limit_deg=p95_limit_deg,
            max_limit_deg=max_limit_deg,
            edge_ratio_limit=edge_ratio_limit,
        ))
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# rev 10: derive_zone.  The under-garment zone is the -t isosurface of a BLURRED signed-distance field of the cloth sheet
# EXTENDED past its cut boundaries, clipped at the contract planes, re-meshed at the density rule.  No vertex smoother.
# ---------------------------------------------------------------------------------------------------------------------
DERIVE_ZONE_STEP = "derive_zone"
#: the zone is a derived offset, not a source-backed region: the vertex-correspondence gate does not apply to it (rev 9 D7)
CORRESPONDENCE_EXEMPT_ZONES = (UNDER_GARMENT_ZONE,)
ZONE_EXTENSION_FACTOR = 3.0
MEMBRANE_TOLERANCE_FRACTION = 0.5
ZONE_EDGE_RATIO_LIMIT = 1.6
ZONE_SHALLOW_LIMIT_M = 0.001
ZONE_DEEP_P95_LIMIT_M = 0.001
#: the Taubin umbrella smoother amplifies on irregular meshes (rev 9 S0: 4.66x -> 5.95x on a 13x edge-length ratio)
TAUBIN_EDGE_RATIO_LIMIT = 3.0
TAUBIN_STATUS = "NOT_FOR_PRODUCTION_ON_IRREGULAR_MESHES"


def correspondence_zones(zones) -> np.ndarray:
    """Boolean mask of the faces the vertex-correspondence gate applies to (everything except the exempt derived zones)."""
    return ~np.isin(np.asarray(zones, object), list(CORRESPONDENCE_EXEMPT_ZONES))


def edge_length_ratio(vertices, faces, *, low=5.0, high=95.0) -> dict:
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    lo, hi = float(np.percentile(length, low)), float(np.percentile(length, high))
    return {"p05_mm": lo * 1000.0, "p95_mm": hi * 1000.0, "ratio": hi / max(lo, 1e-12), "edges": int(len(e))}


def taubin_mesh_problems(vertices, faces, *, limit=TAUBIN_EDGE_RATIO_LIMIT) -> list:
    """D6: the Taubin umbrella smoother is refused on a mesh whose edge-length ratio (p95 / p05) exceeds `limit`."""
    r = edge_length_ratio(vertices, faces)
    if r["ratio"] > float(limit):
        return [f"Taubin smoothing is {TAUBIN_STATUS}: the mesh edge-length ratio p95/p05 is {r['ratio']:.2f} (> {limit}); "
                "filter the signed-distance field instead (derive_zone)"]
    return []


def extend_sheet_boundaries(vertices, faces, *, length_m, step_m, plane_loop=None, smooth_passes=3) -> dict:
    """Z1: extrude every open boundary outward along the sheet's local tangent by `length_m` in rows of `step_m`.

    Returns the extended mesh, the extension face mask and the mask of the extension faces that belong to `plane_loop`
    (the loop whose cut plane is clipped exactly later; every other extension is clipped by footprint).  Winding follows
    the sheet: the new quad across a boundary edge a->b is (b, a, a', b')."""
    from factory.avatar import c5_derive as D

    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    normals = D.tri_vertex_normals(v, f)
    directed = {(int(a), int(b)) for a, b in np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])}
    boundary_edges = sorted((a, b) for a, b in directed if (b, a) not in directed)
    neighbours = [set() for _ in range(len(v))]
    for a, b in directed:
        neighbours[a].add(b); neighbours[b].add(a)
    bverts = sorted({x for e in boundary_edges for x in e})
    bset = set(bverts)
    rank = {x: i for i, x in enumerate(bverts)}
    along = [set() for _ in bverts]
    for a, b in boundary_edges:
        along[rank[a]].add(rank[b]); along[rank[b]].add(rank[a])
    direction = np.zeros((len(bverts), 3))
    for i, x in enumerate(bverts):
        inner = [j for j in neighbours[x] if j not in bset] or list(neighbours[x])
        d = v[x] - v[inner].mean(axis=0)
        d -= normals[x] * float(d @ normals[x])
        direction[i] = d / max(float(np.linalg.norm(d)), 1e-12)
    for _ in range(int(smooth_passes)):
        direction = np.array([(direction[i] + sum(direction[j] for j in along[i])) / (1 + len(along[i])) for i in range(len(bverts))])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    rows = max(1, int(np.ceil(float(length_m) / float(step_m))))
    base = len(v)
    count = len(bverts)
    added = np.concatenate([v[bverts] + direction * float(step_m) * (k + 1) for k in range(rows)])
    new_faces, in_plane = [], []
    plane = set(map(int, plane_loop)) if plane_loop is not None else set()

    def vid(vertex, row):          # row 0 is the original boundary
        return int(vertex) if row == 0 else base + (row - 1) * count + rank[int(vertex)]

    for a, b in boundary_edges:
        for k in range(1, rows + 1):
            pa, pb, qa, qb = vid(a, k - 1), vid(b, k - 1), vid(a, k), vid(b, k)
            new_faces += [[pb, pa, qa], [pb, qa, qb]]
            in_plane += [a in plane] * 2
    return {"vertices": np.vstack([v, added]), "faces": np.vstack([f, np.asarray(new_faces, np.int64)]),
            "extension_mask": np.concatenate([np.zeros(len(f), bool), np.ones(len(new_faces), bool)]),
            "plane_extension_mask": np.concatenate([np.zeros(len(f), bool), np.asarray(in_plane, bool)]),
            "rows": rows, "boundary_vertices": count, "length_mm": rows * float(step_m) * 1000.0}


def zone_field(vertices, faces, *, t_m, spacing_m, plane_loop=None, extension_factor=ZONE_EXTENSION_FACTOR, max_sigma_voxels=2.0) -> dict:
    """Z1 + Z2: the extended sheet and its signed-distance grid.  The exact band covers the isosurface plus the blur support."""
    ext = extend_sheet_boundaries(vertices, faces, length_m=float(extension_factor) * float(t_m), step_m=float(spacing_m), plane_loop=plane_loop)
    band = float(t_m) + (3.0 * float(max_sigma_voxels) + 2.0) * float(spacing_m)
    grid = sheet_signed_distance_grid(ext["vertices"], ext["faces"], spacing_m=spacing_m, band_m=band)
    return {"extended": ext, "grid": grid, "t_m": float(t_m), "spacing_m": float(spacing_m)}


def blur_field(values, sigma_voxels) -> np.ndarray:
    """Z3: Gaussian blur of the signed-distance grid (the only smoothing: the field, never a mesh)."""
    from scipy.ndimage import gaussian_filter
    if float(sigma_voxels) <= 0.0:
        return np.asarray(values, float)
    return gaussian_filter(np.asarray(values, float), sigma=float(sigma_voxels), mode="nearest", truncate=3.0)


def _edge_component(vertices, faces, *, seed_z=None, tolerance_m=1e-6):
    """Keep one EDGE-connected component (a vertex-only pinch does not join two pieces): the one with the most vertices on the
    plane `seed_z` (the hem-side seed), else the largest.  Returns (vertices, faces, component count)."""
    from factory.avatar import c5_derive as D
    count, label = D.components(faces)
    label = np.asarray(label)
    if seed_z is not None:
        on_plane = np.abs(vertices[:, 2] - float(seed_z)) <= tolerance_m
        votes = np.zeros(count)
        for k in range(3):
            np.add.at(votes, label, on_plane[faces[:, k]].astype(float))
        pick = int(np.argmax(votes)) if votes.max() > 0 else int(np.argmax(np.bincount(label, minlength=count)))
    else:
        pick = int(np.argmax(np.bincount(label, minlength=count)))
    keep = faces[label == pick]
    used = np.unique(keep)
    remap = -np.ones(len(vertices), np.int64); remap[used] = np.arange(len(used))
    return vertices[used], remap[keep], int(count)


def opening_clip_planes(vertices, faces, *, skip_loop, radius_factor=3.0, one_sided=0.95) -> list:
    """Rev 11 Z12: one clip plane per END opening of the raw sheet other than `skip_loop` (the hem, clipped at its cut plane): the
    best-fit plane of the loop with its normal pointing away from the sheet, as (centre, normal, loop).  An opening is an end only
    if at least `one_sided` of the sheet vertices around it lie on the inner side; a hole in the middle of the sheet (the tail root)
    has the sheet on both sides and keeps the footprint rule.  The leg openings are not planar (13-16 mm) and a footprint clip left
    their zone boundary jagged and pinched; a plane makes a clean closed ring."""
    from scipy.spatial import cKDTree
    from factory.avatar import c5_derive as D
    v = np.asarray(vertices, float)
    tree = cKDTree(v)
    skip = set(map(int, skip_loop))
    out = []
    for loop in D.boundary_loops_tri(np.asarray(faces, np.int64)):
        if set(map(int, loop)) == skip:
            continue
        pts = v[np.asarray(loop, np.int64)]
        centre = pts.mean(axis=0)
        normal = np.linalg.svd(pts - centre, full_matrices=False)[2][-1]
        radius = float(np.linalg.norm(pts - centre, axis=1).mean())
        near = [i for i in tree.query_ball_point(centre, float(radius_factor) * radius) if i not in set(map(int, loop))]
        if not near:
            continue
        side = (v[near] - centre) @ normal
        if float((side < 0).mean()) < float(one_sided):
            normal = -normal
            side = -side
        if float((side < 0).mean()) < float(one_sided):
            continue
        out.append((centre, normal, list(map(int, loop))))
    return out


def field_isosurface(field, blurred, *, plane_z=None, clip_planes=(), footprint=True) -> dict:
    """Z3 + Z4: the -t isosurface of the blurred field, footprint-clipped (everything nearer to an extension than to the sheet,
    except the exactly planar one) and plane-clipped at `plane_z` (keep below).  Largest component."""
    from factory.avatar import c5_derive as D

    ext, grid, t = field["extended"], field["grid"], field["t_m"]
    v, f = surface_nets(blurred + t, grid["origin"], grid["spacing"])
    surface = D.SourceSurface(ext["vertices"], ext["faces"])
    centre = v[f].mean(axis=1)
    _q, distance, face = surface.closest(centre, k=48)
    face = np.asarray(face)
    footprint_rule = ext["extension_mask"][face] & ~ext["plane_extension_mask"][face]
    footprint_on = bool(footprint)
    # Membranes: the far-field sign of an open sheet flips between regions, and a blurred step has a -t crossing right at the
    # flip.  A real t-offset lies at distance ~t from the sheet; anything farther than t/2 off that is not the zone.
    qv, dv, fv = surface.closest(v, k=48)
    vertex_depth = -np.sign(((v - qv) * surface.N[fv]).sum(axis=1)) * np.asarray(dv, float)
    membrane = (np.abs(vertex_depth - t) > MEMBRANE_TOLERANCE_FRACTION * t)[f].any(axis=1)
    footprint_drop = footprint_rule & footprint_on
    drop = footprint_drop | membrane
    f = f[~drop]
    stats = {"isosurface_faces": int(len(drop)), "dropped_by_footprint": int(footprint_drop.sum()), "dropped_as_membrane": int((membrane & ~footprint_drop).sum())}
    for centre, normal, *_loop in clip_planes:
        used = np.unique(f)
        remap = -np.ones(len(v), np.int64); remap[used] = np.arange(len(used))
        v, f = v[used], remap[f]
        v2, f2, _ids, _ring, _rep = R.snap_then_split_plane_tri(
            v, f, np.arange(len(f), dtype=np.int64), centre=list(map(float, centre)), normal=list(map(float, normal)), keep="neg",
            snap_epsilon_m=float(grid["spacing"]) * 0.02, discard_short_edge_m=float(grid["spacing"]) * 0.05)
        v, f = np.asarray(v2, float), np.asarray(f2, np.int64)
        stats.setdefault("clip_planes", []).append({"centre": [round(float(x), 5) for x in centre], "normal": [round(float(x), 4) for x in normal], "faces_after": int(len(f))})
    if plane_z is not None:
        used = np.unique(f)
        remap = -np.ones(len(v), np.int64); remap[used] = np.arange(len(used))
        v, f = v[used], remap[f]
        v2, f2, _ids, _ring, rep = R.snap_then_split_plane_tri(
            v, f, np.arange(len(f), dtype=np.int64), centre=[0.0, 0.0, float(plane_z)], normal=[0.0, 0.0, 1.0], keep="neg",
            snap_epsilon_m=float(grid["spacing"]) * 0.02, discard_short_edge_m=float(grid["spacing"]) * 0.05)
        v, f = np.asarray(v2, float), np.asarray(f2, np.int64)
        stats["plane_clip"] = {"z_m": float(plane_z), "faces_after": int(len(f))}
    v, f, components = _edge_component(v, f, seed_z=plane_z)
    stats["components_before_seed_pick"] = components
    return {"vertices": v, "faces": f, "stats": stats}


def zone_depth(zone_vertices, field):
    """Signed depth of the zone below the (extended) sheet, positive = inside the cloth.  D4: one-sided."""
    from factory.avatar import c5_derive as D
    ext = field["extended"]
    surface = D.SourceSurface(ext["vertices"], ext["faces"])
    q, d, fi = surface.closest(zone_vertices, k=48)
    depth = -np.sign(((zone_vertices - q) * surface.N[fi]).sum(axis=1)) * np.asarray(d, float)
    t = field["t_m"]
    return {"mean_mm": float(depth.mean() * 1000), "shallowest_mm": float(depth.min() * 1000), "deepest_mm": float(depth.max() * 1000),
            "deep_p95_mm": float(np.percentile(depth, 95) * 1000), "shallow_p05_mm": float(np.percentile(depth, 5) * 1000),
            "shallow_margin_mm": float((depth.min() - (t - ZONE_SHALLOW_LIMIT_M)) * 1000),
            "deep_p95_margin_mm": float(((t + ZONE_DEEP_P95_LIMIT_M) - np.percentile(depth, 95)) * 1000)}, depth


def self_intersection_vertices(vertices, faces, spacing_m) -> int:
    """Vertices whose nearest face (within spacing/2) is not incident to them or to one of their one-ring neighbours."""
    from factory.avatar import c5_derive as D
    v = np.asarray(vertices, float); f = np.asarray(faces, np.int64)
    q, d, fi = D.SourceSurface(v, f).closest(v, k=48)
    inc = [set() for _ in range(len(v))]
    for k, face in enumerate(f):
        for x in face:
            inc[int(x)].add(k)
    nbr = [set() for _ in range(len(v))]
    for face in f:
        for a in face:
            nbr[int(a)].update(int(b) for b in face)
    bad = 0
    for i in range(len(v)):
        near = set()
        for j in nbr[i]:
            near |= inc[j]
        if fi[i] not in near and d[i] < float(spacing_m) / 2.0:
            bad += 1
    return bad


def zone_raw_depth(points, raw_vertices, raw_faces, values, grid) -> np.ndarray:
    """Depth of `points` below the raw sheet, positive inside: exact point-to-triangle distance with the SIGN read from the
    signed-distance field.  A face-normal sign is 0 for a point in the plane of a coplanar ledge triangle (the hem plane), which
    turned a real distance of several mm into a depth of 0 in the first rev 11 run."""
    from scipy.ndimage import map_coordinates
    from factory.avatar import c5_derive as D
    p = np.asarray(points, float)
    _q, d, _f = D.SourceSurface(np.asarray(raw_vertices, float), np.asarray(raw_faces, np.int64)).closest(p, k=48)
    c = ((p - np.asarray(grid["origin"], float)) / float(grid["spacing"])).T
    inside = map_coordinates(np.asarray(values, float), c, order=1, mode="nearest") < 0.0
    return np.where(inside, 1.0, -1.0) * np.asarray(d, float)


def project_to_field(points, blurred, grid, *, level, iterations=3) -> np.ndarray:
    """Newton projection of points onto the `level` isosurface of the blurred grid (trilinear value, central-difference gradient)."""
    from scipy.ndimage import map_coordinates
    p = np.asarray(points, float).copy()
    s = float(grid["spacing"]); o = np.asarray(grid["origin"], float)
    gx, gy, gz = np.gradient(blurred, s)
    for _ in range(int(iterations)):
        c = ((p - o) / s).T
        val = map_coordinates(blurred, c, order=1, mode="nearest") - level
        g = np.stack([map_coordinates(a, c, order=1, mode="nearest") for a in (gx, gy, gz)], axis=1)
        gg = np.maximum((g * g).sum(axis=1), 1e-12)
        p -= g * (val / gg)[:, None]
    return p


def remesh_zone(vertices, faces, blurred, grid, *, level, target_edge_m, relax_passes=30) -> dict:
    """Z5: isotropic re-mesh at the density rule.  Short-edge collapse to the target face count (rim vertices on the
    simplified boundary locked), then tangential relaxation with every step projected back onto the field isosurface:
    vertices only slide ON the isosurface, so no smoother touches the shape."""
    import scipy.sparse as sp
    from factory.avatar import c5_derive as D
    v = np.asarray(vertices, float); f = np.asarray(faces, np.int64)
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    target_faces = int(area / (np.sqrt(3.0) / 4.0 * float(target_edge_m) ** 2))
    lock, _n = R.rim_lock(v, f, tol=0.0004)
    dv, df, dlock, dec = R.collapse_decimate(v, f, lock, target_faces)
    boundary = np.zeros(len(dv), bool)
    for loop in D.boundary_loops_tri(df):
        boundary[list(loop)] = True
    free = ~boundary
    n = len(dv)
    e = np.unique(np.sort(np.vstack([df[:, [0, 1]], df[:, [1, 2]], df[:, [2, 0]]]), axis=1), axis=0)
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a = a + a.T
    deg = np.asarray(a.sum(axis=1)).ravel()
    norm = D.tri_vertex_normals(dv, df)
    p = np.where(free[:, None], project_to_field(dv, blurred, grid, level=level), dv)
    for _ in range(int(relax_passes)):
        mean = (a @ p) / np.maximum(deg, 1)[:, None]
        step = mean - p
        step -= norm * (step * norm).sum(axis=1)[:, None]          # tangential only
        p = np.where(free[:, None], p + 0.5 * step, p)
        p = np.where(free[:, None], project_to_field(p, blurred, grid, level=level, iterations=2), p)
        norm = D.tri_vertex_normals(p, df)
    keep_v, keep_f, comps = _edge_component(p, df, seed_z=None)
    return {"vertices": keep_v, "faces": keep_f, "report": {**dec, "components_after_collapse": comps, "target_edge_mm": float(target_edge_m) * 1000.0, "target_faces": target_faces,
                                                   "relax_passes": int(relax_passes), "boundary_vertices_fixed": int(boundary.sum())}}


def zone_detectors(vertices, faces, field, *, spacing_m) -> dict:
    """Z7 detectors on the re-meshed zone (X2 is measured by the caller)."""
    from factory.avatar import c5_derive as D
    depth, _arr = zone_depth(vertices, field)
    return {"fold_back_edges": fold_back_edge_count(vertices, faces),
            "winding_disagreeing_faces": int(winding_disagreeing_faces(faces).sum()),
            "self_intersection_vertices": self_intersection_vertices(vertices, faces, spacing_m),
            "components": int(D.components(faces)[0]), "depth": depth, "edge_length": edge_length_ratio(vertices, faces),
            "faces": int(len(faces)), "vertices": int(len(vertices))}


def zone_detector_problems(d: dict) -> list:
    out = []
    if d["fold_back_edges"]:
        out.append(f"{d['fold_back_edges']} fold-back edges")
    if d["winding_disagreeing_faces"]:
        out.append(f"{d['winding_disagreeing_faces']} faces disagree in winding")
    if d["self_intersection_vertices"]:
        out.append(f"{d['self_intersection_vertices']} self-intersection vertices")
    if d["components"] != 1:
        out.append(f"{d['components']} components")
    if d["depth"]["shallow_margin_mm"] < 0:
        out.append(f"zone is shallower than t - 1 mm by {-d['depth']['shallow_margin_mm']:.3f} mm")
    if d["depth"]["deep_p95_margin_mm"] < 0:
        out.append(f"zone deep side p95 exceeds t + 1 mm by {-d['depth']['deep_p95_margin_mm']:.3f} mm")
    if d["edge_length"]["ratio"] >= ZONE_EDGE_RATIO_LIMIT:
        out.append(f"edge-length ratio {d['edge_length']['ratio']:.2f} >= {ZONE_EDGE_RATIO_LIMIT}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# rev 11: isotropic remesher (pymeshlab, pinned) with field reprojection
# ---------------------------------------------------------------------------------------------------------------------
REMESHER = "pymeshlab==2023.12.post3 meshing_isotropic_explicit_remeshing"
REMESH_RATIO_LIMIT = 1.6
#: rev 11 R2: shallow-side depth is bounded by the source's measured wrinkle envelope, not by a window around t
ZONE_WRINKLE_MARGIN_M = 0.001
ZONE_HOLE_FILL_MAX_EDGES = 48


def clean_zone_mesh(vertices, faces, *, max_hole_edges=ZONE_HOLE_FILL_MAX_EDGES) -> dict:
    """Make the clipped zone a manifold surface before re-meshing: faces removed until every edge has <= 2 faces and no
    boundary vertex is a bow-tie, then interior holes of at most `max_hole_edges` edges (the faces the membrane filter took out
    of a real surface) are filled.  The real openings (hem plane, leg openings, tail hole) are far larger."""
    import pymeshlab
    from factory.avatar import c5_derive as D
    v = np.asarray(vertices, float); f = np.asarray(faces, np.int64)
    before = len(f)
    f = D.make_manifold(f)
    v, f, _ids = D.compact(v, f)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(v, f))
    ms.apply_filter("meshing_close_holes", maxholesize=int(max_hole_edges), selected=False, newfaceselected=False, selfintersection=False)
    m = ms.current_mesh()
    v2, f2 = m.vertex_matrix(), m.face_matrix()
    return {"vertices": np.asarray(v2, float), "faces": np.asarray(f2, np.int64),
            "report": {"faces_before": int(before), "faces_after_manifold": int(len(f)), "faces_after_hole_fill": int(len(f2)),
                       "boundary_loops": sorted((len(lp) for lp in D.boundary_loops_tri(f2)), reverse=True)}}


def pin_boundary_to_curve(vertices, faces, source_vertices, source_faces, *, step_m=0.0002) -> dict:
    """Pin every boundary vertex of the re-meshed zone back onto the boundary CURVE of the mesh it came from (nearest point of
    the source boundary edges sampled every `step_m`).  The remesher relaxes and collapses along the boundary and cuts the
    corners of a concave outline; the contract boundary must not move."""
    from scipy.spatial import cKDTree
    v = np.asarray(vertices, float).copy()
    f = np.asarray(faces, np.int64)

    def boundary_edges(ff):
        e = np.vstack([ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]])
        key = np.sort(e, axis=1)
        _u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return e[cnt[inv.ravel()] == 1]

    se = boundary_edges(np.asarray(source_faces, np.int64))
    sv = np.asarray(source_vertices, float)
    if not len(se):                                           # a closed surface has no boundary to pin
        return {"vertices": v, "on_boundary": np.zeros(len(v), bool), "report": {"boundary_vertices": 0}}
    samples = []
    for a, b in se:
        n = max(2, int(np.ceil(np.linalg.norm(sv[b] - sv[a]) / float(step_m))) + 1)
        samples.append(sv[a] + (sv[b] - sv[a]) * np.linspace(0.0, 1.0, n)[:, None])
    tree = cKDTree(np.vstack(samples))
    bid = np.unique(boundary_edges(f))
    dist, idx = tree.query(v[bid])
    moved = np.vstack(samples)[idx]
    before = v[bid].copy()
    v[bid] = moved
    on_boundary = np.zeros(len(v), bool); on_boundary[bid] = True
    shift = np.linalg.norm(moved - before, axis=1) * 1000.0
    return {"vertices": v, "on_boundary": on_boundary,
            "report": {"boundary_vertices": int(len(bid)), "shift_mm": {"p50": float(np.percentile(shift, 50)), "p99": float(np.percentile(shift, 99)), "max": float(shift.max())}}}


def isotropic_remesh(vertices, faces, *, target_edge_m, blurred, grid, level, iterations=20, ratio_limit=REMESH_RATIO_LIMIT,
                     plane_z=None, max_reproject_m=None) -> dict:
    """Z10: isotropic explicit remeshing (pymeshlab), repeated in blocks of 10 iterations until the edge-length ratio p95/p05
    is below `ratio_limit`, then every vertex is moved onto the `level` isosurface of the blurred field by a field lookup
    (Newton steps on the trilinear value and gradient, never a nearest-face snap).  Vertices on the clip plane keep their z."""
    import pymeshlab
    v = np.asarray(vertices, float); f = np.asarray(faces, np.int64)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(v, f))
    done, ratios = 0, []
    while True:
        ms.apply_filter("meshing_isotropic_explicit_remeshing", targetlen=pymeshlab.PureValue(float(target_edge_m)), iterations=10,
                        adaptive=False, checksurfdist=False, reprojectflag=True)
        done += 10
        m = ms.current_mesh()
        ov, of = np.asarray(m.vertex_matrix(), float), np.asarray(m.face_matrix(), np.int64)
        ratios.append(edge_length_ratio(ov, of)["ratio"])
        if ratios[-1] < float(ratio_limit) or done >= int(iterations):
            break
    limit = float(max_reproject_m) if max_reproject_m is not None else float(grid["spacing"])
    moved = project_to_field(ov, blurred, grid, level=level, iterations=4)
    shift = np.linalg.norm(moved - ov, axis=1)
    keep = shift <= limit                                     # a vertex the field cannot place within a voxel stays (reported)
    out = np.where(keep[:, None], moved, ov)
    pinned = pin_boundary_to_curve(out, of, v, f, step_m=0.0002)
    out = pinned["vertices"]
    if plane_z is not None:
        on_plane = np.abs(ov[:, 2] - float(plane_z)) <= 1e-6
        out[on_plane & pinned["on_boundary"], 2] = float(plane_z)
    return {"vertices": out, "faces": of,
            "report": {"remesher": REMESHER, "iterations": done, "ratio_per_block": [round(r, 3) for r in ratios],
                       "target_edge_mm": float(target_edge_m) * 1000.0, "reproject_shift_mm": {"p50": float(np.percentile(shift, 50) * 1000),
                                                                                                 "p99": float(np.percentile(shift, 99) * 1000), "max": float(shift.max() * 1000)},
                       "vertices_left_unprojected": int((~keep).sum()), "faces": int(len(of)), "vertices": int(len(out)),
                       "boundary_pinned": pinned["report"]}}


def zone_depth_problems_v2(raw_depth_m, *, wrinkle_p95_m, deep_limit_m=ZONE_DEEP_P95_LIMIT_M, t_m) -> list:
    """R2 (rev 11): shallow side = no raw-cloth wrinkle pokes through: min raw depth >= wrinkle_p95 + 1 mm.  Deep side
    unchanged (p95 <= t + 1 mm).  The fraction shallower than t - 1 mm is reported by the caller, never gated."""
    d = np.asarray(raw_depth_m, float)
    out = []
    floor = float(wrinkle_p95_m) + ZONE_WRINKLE_MARGIN_M
    if float(d.min()) < floor:
        out.append(f"raw-cloth depth minimum {d.min() * 1000:.3f} mm is below the wrinkle envelope floor {floor * 1000:.3f} mm")
    if float(np.percentile(d, 95)) > float(t_m) + float(deep_limit_m):
        out.append(f"deep side p95 {np.percentile(d, 95) * 1000:.3f} mm exceeds t + 1 mm")
    return out


def hem_loop_planarity_problems(vertices, hem_loop, plane_z, *, tolerance_m=0.5 * 0.003155) -> list:
    """Rev 11 Z12: the cloth hem loop the loft attaches to must lie on the cut plane (rev 4c: planarity 0.0 mm).  A true offset of a
    sheet that is coplanar with the cut plane (the hem shelf) drops straight down and never reaches it."""
    z = np.asarray(vertices, float)[np.asarray(hem_loop, np.int64), 2]
    off = np.abs(z - float(plane_z))
    bad = int((off > float(tolerance_m)).sum())
    if bad:
        return [f"derived hem loop leaves the cut plane: {bad} of {len(z)} vertices are more than {tolerance_m * 1000:.2f} mm off it (max {off.max() * 1000:.2f} mm)"]
    return []


# ---------------------------------------------------------------------------------------------------------------------
# Rev 12: cut where the cloth is a wall; loft rows from span; S2 leaves derived faces alone; bounds v2; X2 sample set.
# ---------------------------------------------------------------------------------------------------------------------

#: W1: the cut plane is the highest plane at or below the hem cut where every azimuth sector is wall-like.
WALL_CUT_SECTORS = 24
WALL_CUT_WINDOW_M = 0.003
WALL_CUT_MAX_ABS_NZ = 0.5
WALL_CUT_STEP_M = 0.001
WALL_CUT_MAX_DROP_M = 0.040


def wall_cut_sector_table(vertices, faces, z, centre_xy, *, sectors=WALL_CUT_SECTORS, window_m=WALL_CUT_WINDOW_M) -> list:
    """Per azimuth sector: number of faces within +-window of plane z and their median |n.z| (None for an empty sector)."""
    points = np.asarray(vertices, float)
    tri = points[np.asarray(faces, np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-18)[:, None]
    c = tri.mean(axis=1)
    angle = np.degrees(np.arctan2(c[:, 1] - centre_xy[1], c[:, 0] - centre_xy[0]))
    sector = np.floor((angle + 180.0) / (360.0 / sectors)).astype(np.int64) % sectors
    near = (tri[:, :, 2].max(axis=1) >= z - window_m) & (tri[:, :, 2].min(axis=1) <= z + window_m)
    rows = []
    for s in range(sectors):
        m = near & (sector == s)
        rows.append({"sector": int(s), "azimuth_from_deg": float(-180.0 + s * 360.0 / sectors), "faces": int(m.sum()),
                     "median_abs_nz": (float(np.median(np.abs(n[m, 2]))) if m.any() else None)})
    return rows


def wall_cut_plane(vertices, faces, *, start_z, centre_xy, sectors=WALL_CUT_SECTORS, window_m=WALL_CUT_WINDOW_M,
                   max_abs_nz=WALL_CUT_MAX_ABS_NZ, step_m=WALL_CUT_STEP_M, max_drop_m=WALL_CUT_MAX_DROP_M) -> dict:
    """W1 (rev 12): the cloth cut plane is where the cloth is a WALL in every azimuth sector, found by detector, never at the hem literal.

    Scan downward from `start_z` in `step_m` steps; a plane qualifies when, in every one of `sectors` sectors, the faces within
    +-`window_m` of it have median |n.z| <= `max_abs_nz` (>= 60 deg from horizontal).  An empty sector is no evidence and
    disqualifies.  The first qualifying plane is the cut.  No plane within `max_drop_m` -> found False (the caller stops and reports)."""
    scan = []
    steps = int(round(float(max_drop_m) / float(step_m)))
    found = None
    for k in range(steps + 1):
        z = float(start_z) - k * float(step_m)
        table = wall_cut_sector_table(vertices, faces, z, centre_xy, sectors=sectors, window_m=window_m)
        bad = [r["sector"] for r in table if r["median_abs_nz"] is None or r["median_abs_nz"] > float(max_abs_nz)]
        worst = max((r["median_abs_nz"] for r in table if r["median_abs_nz"] is not None), default=None)
        scan.append({"step": k, "z_m": z, "bad_sectors": bad, "max_median_abs_nz": worst})
        if not bad:
            found = {"step": k, "z_m": z, "sector_table": table}
            break
    failing = [row["step"] for row in scan if row["bad_sectors"]]
    return {"found": found is not None, "start_z_m": float(start_z), "plane_z_m": (found["z_m"] if found else None),
            "moved_mm": (found["step"] * float(step_m) * 1000.0 if found else None),
            "shelf_first_failing_step_mm": (failing[0] * float(step_m) * 1000.0 if failing else None),
            "shelf_last_failing_step_mm": (failing[-1] * float(step_m) * 1000.0 if failing else None),
            "shelf_height_mm": ((failing[-1] - failing[0] + 1) * float(step_m) * 1000.0 if failing else 0.0),
            "sector_table": (found["sector_table"] if found else None), "scan": scan,
            "rule": {"sectors": int(sectors), "window_mm": float(window_m) * 1000.0, "median_abs_nz_max": float(max_abs_nz),
                     "step_mm": float(step_m) * 1000.0, "max_drop_mm": float(max_drop_m) * 1000.0}}


def wall_cut_problems(result) -> list:
    if not result.get("found"):
        return [f"no wall-like cut plane within {result['rule']['max_drop_mm']:.0f} mm below z={result['start_z_m']:.6f}"]
    return []


def loft_row_count_from_span(skin_loop_points, cloth_loop_points, *, target_edge_length_m, sectors=WALL_CUT_SECTORS) -> dict:
    """W2 (rev 12): K = max(5, round(span / target_edge)), the span being the actual distance from the skin ring to the zone rim.

    The rows of the equal-count loft are uniform, so one K serves the whole ring: it is derived from the LARGEST of the per-sector
    mean spans (so no sector is coarser than the density rule); the per-sector K is reported."""
    skin, cloth, _alignment, _a, _b = _align_closed(skin_loop_points, cloth_loop_points)
    n = max(3, min(len(skin), len(cloth)))
    a = _even_closed(skin, n)
    b = _even_closed(cloth, n)
    span = np.linalg.norm(a - b, axis=1)
    edges = np.linspace(0, n, sectors + 1).astype(np.int64)
    per_sector = [float(span[edges[s]:edges[s + 1]].mean()) for s in range(sectors) if edges[s + 1] > edges[s]]
    h = float(target_edge_length_m)
    k_sector = [max(5, int(round(s / h))) for s in per_sector]
    return {"K": int(max(k_sector)), "K_per_sector": k_sector, "span_mm_per_sector": [round(s * 1000.0, 3) for s in per_sector],
            "span_mm_max": float(max(per_sector) * 1000.0), "span_mm_min": float(min(per_sector) * 1000.0), "target_edge_mm": h * 1000.0,
            "rule": "K = max(5, round(span / target_edge)), span per sector, K of the largest"}


def _face_keys(vertices, faces, face_ids, quantum_m=1e-7) -> set:
    q = np.round(np.asarray(vertices, float) / quantum_m).astype(np.int64)
    return {tuple(sorted(map(tuple, q[np.asarray(faces, np.int64)[i]].tolist()))) for i in face_ids}


def frozen_faces_untouched(before_vertices, before_faces, frozen_face_ids, after_vertices, after_faces) -> dict:
    """W3 detector (tolerance 0): every face S2 was told to leave alone is still present, vertex for vertex, and no other face
    shares a frozen face's three corners.  Compares faces by their quantised corner coordinates (identity survives a re-index)."""
    want = _face_keys(before_vertices, before_faces, frozen_face_ids)
    have = _face_keys(after_vertices, after_faces, range(len(after_faces)))
    missing = len(want - have)
    return {"frozen_faces_before": int(len(want)), "frozen_faces_found_after": int(len(want & have)), "frozen_faces_missing": int(missing),
            "ok": bool(missing == 0)}


def zone_bounds_v2(raw_depth_m, *, wrinkle_p95_m, t_m) -> dict:
    """W4 (rev 12) bounds v2: (a) every zone vertex inside the RAW cloth (0 outside, frozen); (b) shallow floor: min raw depth >=
    wrinkle_p95 + 1 mm (R2); (c) deep side: p95 <= t + 1 mm.  The v1 "inward deviation from the radial offset" is retired with the
    offset.  `raw_depth_m` is positive inside the raw cloth (`zone_raw_depth`)."""
    d = np.asarray(raw_depth_m, float)
    outside = int((d < 0.0).sum())
    problems = []
    if outside:
        problems.append(f"{outside} zone vertices lie outside the raw cloth (deepest {-d.min() * 1000:.3f} mm outside)")
    problems.extend(zone_depth_problems_v2(d, wrinkle_p95_m=wrinkle_p95_m, t_m=t_m))
    return {"measurements": {"definition_version": 2, "vertices": int(len(d)), "vertices_outside_raw_cloth": outside,
                             "raw_depth_min_mm": float(d.min() * 1000.0), "raw_depth_p95_mm": float(np.percentile(d, 95) * 1000.0),
                             "raw_depth_max_mm": float(d.max() * 1000.0), "shallow_floor_mm": (float(wrinkle_p95_m) + ZONE_WRINKLE_MARGIN_M) * 1000.0,
                             "deep_p95_limit_mm": (float(t_m) + ZONE_DEEP_P95_LIMIT_M) * 1000.0,
                             "fraction_shallower_than_t_minus_1mm_reported": float((d < float(t_m) - 0.001).mean())},
            "problems": problems}


def consistent_depth_sign(vertices, faces, signed_depth_m, *, max_rounds=10) -> dict:
    """Rev 12: repair an impossible depth SIGN.  The magnitude is an exact point-to-triangle distance; the sign comes from a field that
    is chaotic where the raw cloth folds onto itself (the inner-thigh crotch: +-10 mm alternating over 1 mm steps).  Two neighbours of
    opposite sign lie on opposite sides of the raw surface, so the surface crosses the edge between them and |d_a| + |d_b| <= edge
    length.  An edge that breaks that inequality has a wrong sign at one end; the vertex with the most such edges is flipped, round by
    round.  A genuine poke is untouched: moving a vertex outward lengthens its edges by the same amount, so its edges stay consistent."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    d = np.asarray(signed_depth_m, float).copy()
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    flipped = []
    for _ in range(int(max_rounds)):
        opposite = (d[e[:, 0]] < 0) != (d[e[:, 1]] < 0)
        impossible = opposite & ((np.abs(d[e[:, 0]]) + np.abs(d[e[:, 1]])) > length + 1e-9)
        if not impossible.any():
            break
        count = np.bincount(e[impossible].ravel(), minlength=len(v))
        worst = np.flatnonzero(count == count.max())
        d[worst] = -d[worst]
        flipped.extend(map(int, worst))
    opposite = (d[e[:, 0]] < 0) != (d[e[:, 1]] < 0)
    remaining = int((opposite & ((np.abs(d[e[:, 0]]) + np.abs(d[e[:, 1]])) > length + 1e-9)).sum())
    return {"depth": d, "report": {"signs_repaired": int(len(flipped)), "vertices": sorted(set(flipped)), "impossible_edges_remaining": remaining}}


def merge_join_slivers(vertices, faces, vertex_zones, *, min_edge_m, loft_zone=AUTHORED_UNDER_GARMENT_LOFT, max_collapses=100000) -> dict:
    """Build order R1 (rev 4g H1 applied to the join rows): collapse edges shorter than ``min_edge_m`` that touch a loft vertex.

    Vertices are merged, faces are never deleted by hand (a face dies only when two of its corners become one).  The loft vertex moves
    onto its non-loft neighbour, so the rim, the derived zone and the skin keep their positions exactly.  A collapse is skipped when it
    would move a boundary vertex, break the link condition (non-manifold result), or flip an incident face.  Two loft vertices merge
    onto the one that is not on the boundary."""
    v = np.asarray(vertices, float).copy()
    f = np.asarray(faces, np.int64).copy()
    zones = np.asarray(vertex_zones, object)
    alive = np.ones(len(f), bool)
    vfaces = [set() for _ in range(len(v))]
    for i, tri in enumerate(f):
        for a in tri:
            vfaces[int(a)].add(i)
    edge_count: dict = {}

    def edges_of(tri):
        a, b, c = map(int, tri)
        return ((a, b), (b, c), (c, a))

    for tri in f:
        for a, b in edges_of(tri):
            key = (min(a, b), max(a, b))
            edge_count[key] = edge_count.get(key, 0) + 1
    boundary = {x for k, n in edge_count.items() if n == 1 for x in k}

    def neighbours(x):
        out = set()
        for i in vfaces[x]:
            out.update(map(int, f[i]))
        out.discard(x)
        return out

    def normal(tri):
        n = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
        return n, float(np.linalg.norm(n))

    done = 0
    skipped = {"boundary": 0, "link": 0, "flip": 0}
    for _ in range(int(max_collapses)):
        cand = []
        for key in edge_count:
            a, b = key
            if min(edge_count[key], 2) == 0:
                continue
            if zones[a] != loft_zone and zones[b] != loft_zone:
                continue
            length = float(np.linalg.norm(v[a] - v[b]))
            if length < min_edge_m:
                cand.append((length, a, b))
        cand.sort()
        applied = False
        for _length, a, b in cand:
            la, lb = zones[a] == loft_zone, zones[b] == loft_zone
            if la and not lb:
                remove, keep = a, b
            elif lb and not la:
                remove, keep = b, a
            else:
                remove, keep = (a, b) if a not in boundary else (b, a)
            if remove in boundary:
                skipped["boundary"] += 1
                continue
            shared = vfaces[remove] & vfaces[keep]
            opposite = {int(x) for i in shared for x in f[i] if x not in (remove, keep)}
            if (neighbours(remove) & neighbours(keep)) != opposite or len(shared) != 2:
                skipped["link"] += 1
                continue
            flips = False
            for i in vfaces[remove] - shared:
                tri = f[i].copy()
                old_n, old_len = normal(tri)
                tri[tri == remove] = keep
                new_n, new_len = normal(tri)
                if new_len < 1e-18 or float(old_n @ new_n) <= 0.0:
                    flips = True
                    break
            if flips:
                skipped["flip"] += 1
                continue
            for i in shared:
                alive[i] = False
                for x in f[i]:
                    vfaces[int(x)].discard(i)
                for p, q in edges_of(f[i]):
                    key = (min(p, q), max(p, q))
                    edge_count[key] -= 1
                    if edge_count[key] == 0:
                        del edge_count[key]
            for i in list(vfaces[remove]):
                for p, q in edges_of(f[i]):
                    key = (min(p, q), max(p, q))
                    edge_count[key] -= 1
                    if edge_count[key] == 0:
                        del edge_count[key]
                f[i][f[i] == remove] = keep
                for p, q in edges_of(f[i]):
                    key = (min(p, q), max(p, q))
                    edge_count[key] = edge_count.get(key, 0) + 1
                vfaces[keep].add(i)
            vfaces[remove] = set()
            done += 1
            applied = True
            break
        if not applied:
            break
    f2 = f[alive]
    used = np.unique(f2.ravel())
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return {"vertices": v[used], "faces": remap[f2], "vertex_zones": zones[used], "kept_vertex_ids": used,
            "report": {"collapses": done, "skipped": skipped, "faces_before": int(len(faces)), "faces_after": int(len(f2)),
                       "min_edge_m": float(min_edge_m)}}


# ---- seam order C1/C2: clean_cut_loop and the cut-loop detectors ----------------------------------------------------------------------------------
def merge_boundary_slivers(vertices, faces, loop, *, min_edge_m, min_ring=8, max_deviation_m=None) -> dict:
    """H1 on a cut loop: collapse the shortest boundary edge below `min_edge_m` onto one of its endpoints (both lie on the cut plane, and an endpoint that came from the source surface stays exactly on it).
    A collapse is skipped when it breaks the link condition or would flip an incident face.  Vertices are merged, faces never deleted by hand."""
    v = np.asarray(vertices, float).copy()
    f = np.asarray(faces, np.int64).copy()
    alive = np.ones(len(f), bool)
    vfaces = [set() for _ in range(len(v))]
    for i, tri in enumerate(f):
        for a in tri:
            vfaces[int(a)].add(i)
    ring = [int(x) for x in loop]
    tried = set()
    done = 0

    def neighbours(x):
        out = set()
        for i in vfaces[x]:
            out.update(map(int, f[i]))
        out.discard(x)
        return out

    def normal(tri):
        return np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])

    while len(ring) > min_ring:
        best = None
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            if (a, b) in tried:
                continue
            length = float(np.linalg.norm(v[a] - v[b]))
            if length < min_edge_m and (best is None or length < best[0]):
                best = (length, i)
        if best is None:
            break
        i = best[1]
        a, b = ring[i], ring[(i + 1) % len(ring)]
        shared = vfaces[a] & vfaces[b]
        opposite = {int(x) for k in shared for x in f[k] if x not in (a, b)}
        if len(shared) != 1 or (neighbours(a) & neighbours(b)) != opposite:
            tried.add((a, b))
            continue
        mid = v[a].copy()          # keep one endpoint where it is: a ring vertex that came from the source surface stays ON it
        if max_deviation_m is not None:
            # the collapse flattens the removed vertex into the faces now around `a`: refuse it when the surface moves more than allowed
            reach = min(_point_triangle_distance(v[b], mid if x == a else v[x], mid if y == a else v[y], mid if z == a else v[z])
                        for k in vfaces[a] - shared for x, y, z in [tuple(int(q) for q in f[k])])
            if reach > float(max_deviation_m):
                tried.add((a, b))
                continue
        flips = False
        for k in (vfaces[a] | vfaces[b]) - shared:
            tri = f[k].copy()
            old_n = normal(tri)
            saved = (v[a].copy(), v[b].copy())
            v[a] = mid
            tri[tri == b] = a
            new_n = normal(tri)
            v[a], v[b] = saved
            if float(np.linalg.norm(new_n)) < 1e-18 or float(old_n @ new_n) <= 0.0:
                flips = True
                break
        if flips:
            tried.add((a, b))
            continue
        v[a] = mid
        for k in shared:
            alive[k] = False
            for x in f[k]:
                vfaces[int(x)].discard(k)
        for k in list(vfaces[b]):
            f[k][f[k] == b] = a
            vfaces[a].add(k)
        vfaces[b] = set()
        ring.pop((i + 1) % len(ring))
        done += 1
    f2 = f[alive]
    used = np.unique(f2.ravel())
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return {"vertices": v[used], "faces": remap[f2], "loop": [int(remap[x]) for x in ring], "alive_faces": alive, "kept_vertex_ids": used,
            "report": {"collapses": done, "ring_before": int(len(loop)), "ring_after": int(len(ring)), "min_edge_m": float(min_edge_m)}}


def clean_cut_loop(vertices, faces, *, plane_z, keep, offset_m, min_edge_m, snap_epsilon_m=0.0, max_deviation_m=2e-5) -> dict:
    """C1: a plane cut is not a boundary until its loop is resampled and the adjacent row re-stitched.  Cut the sheet again, `offset_m` inside its kept
    side, with the same snap-then-split plane cut (a planar ring that lies on the surface), then H1-merge the short edges of that ring.  The raw cut row
    (whose mid-face slices make the sawtooth) is not part of the result."""
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    # the inner ring's height is free within a couple of millimetres: take the one the cut passes FURTHEST from any source vertex, so the
    # slice leaves the fewest slivers (a vertex within a fraction of a millimetre of the plane is what makes a sliver)
    sign = 1.0 if keep == "pos" else -1.0
    z_all = points[:, 2]
    best = None
    for extra in np.linspace(0.0, 0.002, 41):
        z_try = float(plane_z) + sign * (float(offset_m) + float(extra))
        near = np.abs(z_all - z_try)
        clearance = float(near[near < 0.004].min(initial=0.004))
        if best is None or clearance > best[0] + 1e-9:
            best = (clearance, z_try)
    z2 = best[1]
    v2, f2, _ids, _ring, cut_report = R.snap_then_split_plane_tri(
        points, triangles, np.arange(len(triangles)), centre=[0.0, 0.0, z2], normal=[0.0, 0.0, 1.0], keep=keep,
        snap_epsilon_m=float(snap_epsilon_m), discard_short_edge_m=0.0002)
    loop = _plane_loop(v2, f2, z2)
    merged = merge_boundary_slivers(v2, f2, loop, min_edge_m=min_edge_m, max_deviation_m=max_deviation_m)
    return {"vertices": merged["vertices"], "faces": merged["faces"], "loop": merged["loop"], "plane_z": z2,
            "report": {"plane_z": z2, "offset_mm": float(offset_m) * 1000.0, "cut": {k: v for k, v in cut_report.items() if not isinstance(v, (list, dict))},
                       "raw_ring": int(len(loop)), **merged["report"]}}


def _clean_row_for(points, faces, plane_z, keep, n_target, h, ratio, *, min_edge_factor, extra_strips=0) -> dict:
    """Choose the clean row's offset from the strip it must carry: merge the ring first, take the number of strips the count schedule needs, and
    give each strip 0.85 target edges of height (rows about as tall as they are wide are what keeps the strip free of slivers)."""
    from factory.avatar import region_retopo

    offset = 0.85 * h
    for _ in range(3):
        probe = clean_cut_loop(points, faces, plane_z=plane_z, keep=keep, offset_m=offset, min_edge_m=min_edge_factor * h)
        m = len(probe["loop"])
        strips = max(1, len(region_retopo.count_schedule(m, int(n_target), max_step_ratio=ratio, hold=0)) - 1) + int(extra_strips)
        wanted = 0.85 * h * strips
        if abs(wanted - offset) < 1e-6:
            break
        offset = wanted
    return {"plane_z": float(plane_z), "keep": keep, "offset_m": float(offset), "min_edge_m": float(min_edge_factor * h), "max_step_ratio": float(ratio)}


def strip_by_arclength(ta, tb) -> list:
    """Triangulate the band between two closed rows by their arclength fractions (both rows start at the same phase, t=0).  The row whose NEXT vertex is nearer in t advances,
    so uneven spacing in either row (a source sheet's own edges are 1-25 mm) never pairs vertices that are far apart.  Returns triangles of ('a', i) / ('b', j).  Orientation is
    consistent along the strip; the caller copies the winding from the adjoining sheet."""
    n, m = len(ta), len(tb)
    i = j = 0
    out = []
    while i < n or j < m:
        na = ta[i + 1] if i + 1 < n else 1.0
        nb = tb[j + 1] if j + 1 < m else 1.0
        if i < n and (j >= m or na <= nb):
            out.append((("a", i), ("a", (i + 1) % n), ("b", j % m)))
            i += 1
        else:
            out.append((("a", i % n), ("b", (j + 1) % m), ("b", j)))
            j += 1
    return out


def flip_edges_to_reduce_dihedral(points, tris, flippable, *, start_deg=25.0, passes=8, ratio_cap=4.0) -> dict:
    """Edge flips inside a constructed strip.  A shared edge between two flippable faces is flipped when the worst dihedral over the quad (the new diagonal and the four rim edges against
    their outer neighbours) falls by at least a degree and neither new triangle is worse than `ratio_cap` (or than the pair it replaces).  Vertices never move, so the source
    correspondence is untouched; only strip faces are flippable, so the exposed sheet and the loft keep their triangulation."""
    P = np.asarray(points, float)
    T = np.asarray(tris, np.int64).copy()
    ok = np.asarray(flippable, bool)

    def unit(t):
        c = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
        n = float(np.linalg.norm(c))
        return (c / n if n > 1e-18 else None), n

    def ratio(t):
        e = [float(np.linalg.norm(P[t[i]] - P[t[(i + 1) % 3]])) for i in range(3)]
        return max(e) / max(min(e), 1e-12)

    def ang(n1, n2):
        return float(np.degrees(np.arccos(np.clip(n1 @ n2, -1.0, 1.0)))) if n1 is not None and n2 is not None else 180.0

    flips = 0
    for _ in range(int(passes)):
        edge_faces = {}
        for k, t in enumerate(T):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edge_faces.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
        changed = 0
        touched = set()
        for (u, v), fl in list(edge_faces.items()):
            if len(fl) != 2 or not (ok[fl[0]] and ok[fl[1]]) or fl[0] in touched or fl[1] in touched:
                continue
            f1, f2 = fl
            t1, t2 = T[f1], T[f2]
            # orient: face1 = (u, v, p) in its own winding, face2 = (v, u, q)
            def rot(t, a, b):
                for i in range(3):
                    if t[i] == a and t[(i + 1) % 3] == b:
                        return [int(t[i]), int(t[(i + 1) % 3]), int(t[(i + 2) % 3])]
                return None
            r1 = rot(t1, u, v) or rot(t1, v, u)
            if r1 is None:
                continue
            a, b, p = r1
            r2 = rot(t2, b, a)
            if r2 is None:
                continue
            q = r2[2]
            if p == q:
                continue
            n1, _ = unit(T[f1]); n2, _ = unit(T[f2])
            if ang(n1, n2) < start_deg:
                continue
            new1, new2 = [a, q, p], [q, b, p]
            m1, a1 = unit(new1); m2, a2 = unit(new2)
            if m1 is None or m2 is None or min(a1, a2) < 1e-9:
                continue
            if max(ratio(new1), ratio(new2)) > max(ratio_cap, max(ratio(t1), ratio(t2))):
                continue
            def outer(e):
                return [g for g in edge_faces[(min(e), max(e))] if g not in (f1, f2)]
            def cost(na, nb, pairs):
                worst = ang(na, nb)
                for n_in, e in pairs:
                    for g in outer(e):
                        ng, _ = unit(T[g])
                        worst = max(worst, ang(n_in, ng))
                return worst
            before = cost(n1, n2, [(n1, (a, p)), (n1, (b, p)), (n2, (a, q)), (n2, (b, q))])
            after = cost(m1, m2, [(m1, (a, p)), (m1, (a, q)), (m2, (b, p)), (m2, (b, q))])
            if after < before - 1.0:
                T[f1], T[f2] = new1, new2
                touched.update((f1, f2))
                changed += 1
        flips += changed
        if not changed:
            break
    return {"faces": T, "flips": int(flips)}


def flip_edges_to_reduce_face_ratio(points, tris, flippable, *, ratio_limit=4.0, passes=8, max_dihedral_deg=45.0) -> dict:
    """Rev 3 R4: edge flips that take a face's longest/shortest edge ratio under `ratio_limit`.  A face over the limit swaps the diagonal it shares with a flippable neighbour when both new
    triangles are sound, the worse of the two is better than the worse of the pair it replaces, neither folds against the other or against their neighbours by more than `max_dihedral_deg`
    and no new triangle is itself over the limit.  Vertices never move; boundary edges are not shared, so never flip."""
    P = np.asarray(points, float)
    T = np.asarray(tris, np.int64).copy()
    ok = np.asarray(flippable, bool)

    def ratio(t):
        e = [float(np.linalg.norm(P[t[i]] - P[t[(i + 1) % 3]])) for i in range(3)]
        return max(e) / max(min(e), 1e-12)

    def unit(t):
        c = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
        n = float(np.linalg.norm(c))
        return (c / n if n > 1e-18 else None), n

    def ang(a, b):
        return 180.0 if a is None or b is None else float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))

    flips = 0
    for _ in range(int(passes)):
        edge_faces = {}
        for k, t in enumerate(T):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edge_faces.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
        changed = 0
        touched = set()
        for k in range(len(T)):
            if not ok[k] or k in touched or ratio(T[k]) <= ratio_limit:
                continue
            for a, b in ((T[k][0], T[k][1]), (T[k][1], T[k][2]), (T[k][2], T[k][0])):
                fl = edge_faces[(min(int(a), int(b)), max(int(a), int(b)))]
                if len(fl) != 2 or not all(ok[g] for g in fl) or any(g in touched for g in fl):
                    continue
                f1, f2 = fl
                t1, t2 = T[f1], T[f2]
                k1 = [(int(t1[i]), int(t1[(i + 1) % 3])) for i in range(3)]
                u, w = (int(a), int(b)) if (int(a), int(b)) in k1 else (int(b), int(a))
                p = [int(x) for x in t1 if x not in (u, w)]
                q = [int(x) for x in t2 if x not in (u, w)]
                if len(p) != 1 or len(q) != 1 or p[0] == q[0]:
                    continue
                p, q = p[0], q[0]
                new1, new2 = [u, q, p], [q, w, p]
                m1, a1 = unit(new1); m2, a2 = unit(new2)
                n_old, _ = unit(t1)
                if m1 is None or m2 is None or min(a1, a2) < 1e-9 or n_old is None or float(m1 @ n_old) <= 0 or float(m2 @ n_old) <= 0:
                    continue
                if max(ratio(new1), ratio(new2)) >= max(ratio(t1), ratio(t2)) - 1e-9 or max(ratio(new1), ratio(new2)) > ratio_limit:
                    continue
                if ang(m1, m2) > max_dihedral_deg:
                    continue
                bad = False
                for nn, e in ((m1, (u, q)), (m1, (p, u)), (m2, (q, w)), (m2, (w, p))):
                    for g in edge_faces.get((min(e), max(e)), []):
                        if g not in (f1, f2) and ang(nn, unit(T[g])[0]) > max_dihedral_deg:
                            bad = True
                if bad:
                    continue
                T[f1], T[f2] = new1, new2
                touched.update((f1, f2))
                changed += 1
                break
        flips += changed
        if not changed:
            break
    return {"faces": T, "flips": int(flips)}


def _regularize_band_selection(triangles, keep, *, can_add, rounds=8) -> np.ndarray:
    """Open and close the kept face set by whole faces so its boundary has no one-face spikes (a kept face hanging by one edge, with two edges on the boundary) and no one-face
    notches (a dropped face with two edges against the kept set): the loop left behind then turns monotonically around the torso and the strip below it cannot fold over itself.
    Faces are only ever dropped or added back whole; nothing is moved."""
    tri = np.asarray(triangles, np.int64)
    keep = np.asarray(keep, bool).copy()
    edge_faces = {}
    for k, f in enumerate(tri):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edge_faces.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
    face_edges = [[(min(int(a), int(b)), max(int(a), int(b))) for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))] for f in tri]
    for _ in range(int(rounds)):
        changed = False
        for k in np.flatnonzero(keep):                                   # spikes: a kept face whose neighbours across two or more edges are dropped
            against = sum(1 for e in face_edges[k] if not any(keep[g] for g in edge_faces[e] if g != k))
            if against >= 2:
                keep[k] = False
                changed = True
        for k in np.flatnonzero(~keep & np.asarray(can_add, bool)):       # notches: a dropped face with two or more edges against kept faces
            against = sum(1 for e in face_edges[k] if any(keep[g] for g in edge_faces[e] if g != k))
            if against >= 2:
                keep[k] = True
                changed = True
        if not changed:
            break
    return keep


def fair_closed_loop_3d(points, *, iterations=30, lam=0.5, mu=-0.53) -> np.ndarray:
    """Taubin fairing of a closed 3D polyline (vertex indexing kept)."""
    p = np.asarray(points, float).copy()
    for _ in range(int(iterations)):
        for w in (lam, mu):
            p += w * (0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) - p)
    return p


def _sample_closed(points, t_points, t_query) -> np.ndarray:
    """Points of a closed polyline (vertex i at fraction t_points[i]) at the fractions t_query, linearly interpolated."""
    p = np.asarray(points, float)
    t = np.r_[np.asarray(t_points, float), 1.0]
    q = np.asarray(t_query, float)
    ext = np.vstack([p, p[:1]])
    return np.stack([np.interp(q, t, ext[:, k]) for k in range(3)], axis=1)


def _row_fractions(points) -> np.ndarray:
    p = np.asarray(points, float)
    lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    return np.r_[0.0, np.cumsum(lengths[:-1])] / max(float(lengths.sum()), 1e-18)


def retopologize_sheet_band(vertices, faces, *, plane_z, keep, target_points, row_h_m, max_step_ratio=1.45, min_strips=2, fold_limit_deg=60.0, max_rounds=6, relax_iterations=20, ratio_limit=4.0, project=None) -> dict:
    """Seam order rev 2 R1 + R2: a strip between two loops is a LOFT, never a bridge, and both loops are clean.
    The sheet is cut back to a band of whole source faces (every face with a vertex inside the band is dropped, so the band is a number of rows deep, not a plane cut): the loop it
    leaves is made of SOURCE edges - no vertex of a mid-face plane slice, no 0.05 mm sliver edge.  That loop and the target loop (the exact planar hem or interface ring, evenly
    spaced) are then lofted: rows follow the density-rule count schedule (ratio <= `max_step_ratio` per strip), each row lies on the fair curve of the loop's lower envelope blended
    into the target, and every strip is triangulated by arclength fraction so the uneven source loop pairs with its neighbours in t, never by index.  A source face that still
    folds the strip (dihedral above `fold_limit_deg` against a strip face) is dropped whole and the loft rebuilt, so the loop retreats past the notch instead of the strip folding."""
    from factory.avatar import c5_derive as D
    from factory.avatar import region_retopo

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    target = np.asarray(target_points, float)
    sign = 1.0 if keep == "pos" else -1.0
    z_faces = points[triangles, 2]
    extreme = z_faces.min(axis=1) if keep == "pos" else z_faces.max(axis=1)
    strips = int(min_strips)
    banned = np.zeros(len(triangles), bool)             # source faces dropped because they folded the strip
    result = best = None
    for round_ in range(int(max_rounds)):
        for _ in range(5):
            band = strips * float(row_h_m)
            inside = sign * (extreme - float(plane_z)) >= band - 1e-12
            inside = _regularize_band_selection(triangles, inside & ~banned, can_add=(sign * (extreme - float(plane_z)) >= 0.5 * band) & ~banned)
            kept = triangles[inside]
            count, labels = D.components(kept)
            if count > 1:
                keep_label = np.bincount(labels).argmax()
                full = np.flatnonzero(inside)
                inside[full[labels != keep_label]] = False
                kept = triangles[inside]
            loops = D.boundary_loops_tri(kept)
            if not loops:
                raise RuntimeError("band cut exposed no loop")
            loop = min(loops, key=lambda lp: abs(abs(float(points[np.asarray(lp), 2].mean()) - float(plane_z)) - band))
            needed = max(int(min_strips), len(region_retopo.count_schedule(len(loop), len(target), max_step_ratio=float(max_step_ratio), hold=0)) - 1)
            if needed == strips:
                break
            strips = needed
        retained = kept
        inner_points = points[np.asarray(loop, np.int64)]
        aligned_inner, aligned_target, alignment, inner_order, target_order = _align_closed(inner_points, target)
        ordered_inner = np.asarray(loop, np.int64)[inner_order]
        if not np.array_equal(target_order, np.arange(len(target), dtype=np.int64)):
            raise RuntimeError("equal-count target lost its fixed back-midline order")
        schedule = region_retopo.count_schedule(len(aligned_inner), len(aligned_target), max_step_ratio=float(max_step_ratio), hold=0)
        schedule = schedule + [schedule[-1]] * max(0, strips - (len(schedule) - 1))
        # rows must lie BELOW every notch of the source loop (a row above a notch crosses the loop and folds the strip): lay them on the fair curve of the loop's lower envelope
        n_in = len(aligned_inner)
        z_in = aligned_inner[:, 2]
        low = aligned_inner.copy()
        window = 5
        idx = (np.arange(n_in)[:, None] + np.arange(-window, window + 1)[None, :]) % n_in
        low[:, 2] = z_in[idx].min(axis=1) if keep == "pos" else z_in[idx].max(axis=1)
        fair_a = fair_closed_loop_3d(low, iterations=40)
        a_t, b_t = _row_fractions(fair_a), _row_fractions(aligned_target)      # the source loop's own arclength counts every zigzag; its fair curve's arclength is what the rows are laid out on
        rows = []
        for index, cnt in enumerate(schedule):
            alpha = index / max(len(schedule) - 1, 1)
            if index == 0:
                rows.append(aligned_inner.copy())
            elif index == len(schedule) - 1:
                rows.append(aligned_target.copy())
            else:
                tq = np.arange(int(cnt), dtype=float) / int(cnt)
                rows.append((1.0 - alpha) * _sample_closed(fair_a, a_t, tq) + alpha * _sample_closed(aligned_target, b_t, tq))
        target_ids = np.arange(len(points), len(points) + len(target), dtype=np.int64)
        output_points = [*points.tolist(), *target.tolist()]
        ids_by_row = [ordered_inner]
        for r in range(1, len(rows) - 1):
            ids = np.arange(len(output_points), len(output_points) + len(rows[r]), dtype=np.int64)
            output_points.extend(rows[r].tolist())
            ids_by_row.append(ids)
        ids_by_row.append(target_ids)
        adapter = []
        for r in range(len(rows) - 1):
            ta, tb = (a_t if r == 0 else _row_fractions(rows[r])), _row_fractions(rows[r + 1])
            for tri in strip_by_arclength(ta, tb):
                adapter.append([int(ids_by_row[r][k] if which == "a" else ids_by_row[r + 1][k]) for which, k in tri])
        adapter, winding = D.copy_component_winding_from_boundary(retained, ordered_inner.tolist(), np.asarray(adapter, np.int64))      # oriented before any dihedral is read
        all_tris = np.vstack([retained, adapter])
        flippable = np.r_[np.zeros(len(retained), bool), np.ones(len(adapter), bool)]
        # the intermediate rows are the only free vertices of the strip (the source loop and the planar target are fixed): Taubin-relax them so no row crosses its neighbours
        free = np.zeros(len(output_points), bool)
        for ids in ids_by_row[1:-1]:
            free[ids] = True
        if project is not None and free.any():
            # a strip that belongs to the exposed skin lies ON the source surface: the rows are projected onto it (and not relaxed off it again)
            output_points = np.asarray(output_points, float)
            output_points[free] = np.asarray(project(output_points[free]), float)
            output_points = output_points.tolist()
        elif free.any():
            relaxed = D.taubin_tri(np.asarray(output_points, float), adapter, free, iters=int(relax_iterations))
            output_points = relaxed.tolist()
        flipped = flip_edges_to_reduce_dihedral(np.asarray(output_points, float), all_tris, flippable)
        adapter = flipped["faces"][len(retained):]
        # folds: a strip face against a face it shares an edge with, above the limit; the retained (source) faces touching them are the ones to drop
        P_out = np.asarray(output_points, float)
        full = np.vstack([retained, adapter])
        cr = np.cross(P_out[full[:, 1]] - P_out[full[:, 0]], P_out[full[:, 2]] - P_out[full[:, 0]])
        unit = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-18)[:, None]
        edge_faces = {}
        for k, t in enumerate(full):
            for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edge_faces.setdefault((min(int(u), int(v)), max(int(u), int(v))), []).append(k)
        bad_vertices = set()
        nret = len(retained)
        for (u, v), fl in edge_faces.items():
            if len(fl) == 2 and max(fl) >= nret:
                if float(np.degrees(np.arccos(np.clip(unit[fl[0]] @ unit[fl[1]], -1.0, 1.0)))) > float(fold_limit_deg):
                    bad_vertices.update((u, v))
        # edge ratio at every vertex the strip touches (the gate measures max/min incident edge, limit 4): the loop's source vertices that fail it are dropped with their faces too
        incident = {}
        for t in full[nret:]:
            for a_, b_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                incident.setdefault(int(a_), set()).add(int(b_))
                incident.setdefault(int(b_), set()).add(int(a_))
        for t in retained:
            for a_, b_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                if int(a_) in incident and int(b_) in incident:
                    incident[int(a_)].add(int(b_))
                    incident[int(b_)].add(int(a_))
        ratio_bad = set()
        for v_, nb_ in incident.items():
            lens = [float(np.linalg.norm(P_out[v_] - P_out[u_])) for u_ in nb_]
            if len(lens) > 1 and min(lens) > 0 and max(lens) / min(lens) > float(ratio_limit):
                ratio_bad.add(v_)
        fold_vertices = len(bad_vertices)
        bad_vertices |= ratio_bad
        result = {"fold_vertices": fold_vertices, "retained": retained, "adapter": adapter, "output_points": output_points, "ordered_inner": ordered_inner, "target_ids": target_ids, "ids_by_row": ids_by_row,
                  "schedule": schedule, "aligned_inner": aligned_inner, "alignment": alignment, "winding": winding, "strips": strips, "retained_face_ids": np.flatnonzero(inside), "loop": loop, "flipped": flipped, "inside": inside, "rounds": round_ + 1,
                  "unresolved_fold_vertices": len(bad_vertices), "ratio_bad_vertices": len(ratio_bad)}
        if best is None or (result["fold_vertices"], result["ratio_bad_vertices"]) < (best["fold_vertices"], best["ratio_bad_vertices"]):
            best = {**result, "banned": banned.copy()}
        if not bad_vertices:
            break
        # only the loop's own faces are dropped (the loop retreats one face at the notch); the next round re-measures
        on_loop = np.isin(triangles, list(map(int, loop))).any(axis=1)
        touching = np.flatnonzero(inside & on_loop & np.isin(triangles, list(bad_vertices)).any(axis=1))
        if not len(touching):
            break
        banned[touching] = True
    r = best
    banned = r["banned"]
    retained, adapter = r["retained"], r["adapter"]
    winding = r["winding"]
    ring_a = r["aligned_inner"]
    ring_len = np.linalg.norm(np.roll(ring_a, -1, axis=0) - ring_a, axis=1) * 1000.0
    return {
        "vertices": np.asarray(r["output_points"], float),
        "faces": np.vstack([retained, adapter]),
        "retained_face_count": int(len(retained)),
        "retained_face_ids": r["retained_face_ids"],
        "adapter_face_count": int(len(adapter)),
        "clean_cut_loop": {"band_strips": int(r["strips"]), "band_m": float(r["strips"] * float(row_h_m)), "source_loop": int(len(r["loop"])),
                           "source_loop_edge_mm": [float(ring_len.min()), float(np.median(ring_len)), float(ring_len.max())],
                           "dropped_faces": int(len(triangles) - len(retained)), "edge_flips": int(r["flipped"]["flips"]), "fold_rounds": int(r["rounds"]),
                           "folds_dropped_faces": int(banned.sum()), "unresolved_fold_vertices": int(r["unresolved_fold_vertices"]),
                           "ratio_bad_vertices": int(r["ratio_bad_vertices"])},
        "target_loop": r["target_ids"].tolist(),
        "target_neighbour_loop": [int(x) for x in r["ids_by_row"][-2]],
        "target_side_rows": [[int(x) for x in ids] for ids in reversed(r["ids_by_row"])],
        "report": {"old_boundary_count": 0, "inner_boundary_count": int(len(r["ordered_inner"])), "target_count": int(len(r["target_ids"])),
                   "removed_face_count": int(len(triangles) - len(retained)), "adapter_schedule": list(map(int, r["schedule"])), "target_density_rows": 1,
                   "alignment": r["alignment"], "winding": winding},
    }


def clean_interface_ring(vertices, faces, face_zone, *, plane_z, keep, spacing_m, row_h_m, project, label=EXPOSED_ZONE, phase=None, target_edge_m=None, phases=tuple(i / 10.0 for i in range(10))) -> dict:
    """Seam order rev 2 R2 for an interface ring that is cut on a plane (the upper girdle): the exact planar ring is resampled evenly (its new vertices lie on the ring polyline, which lies on
    the source surface), the sheet is cut back to a band of whole source faces, and the two loops are lofted (retopologize_sheet_band).  Rows are projected onto the source surface and
    the strip carries the sheet's own zone `label`; `frozen` marks the strip faces so S2 leaves the loft alone.

    Rev 3 R3: where the cut crosses a narrow groove of the sculpt, an even resampling that puts a vertex on the groove's bottom turns the whole groove across one edge.  `phase` (a fraction of
    the spacing) slides the sample points along the ring; with `phase=None` each phase in `phases` is built and the one with the smallest dihedral across the stitched row (and no ratio or sliver
    fault) is kept - a phase whose bridge fails is skipped."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    ring = _plane_loop(v, f, float(plane_z))
    pts = v[np.asarray(ring, np.int64)]
    perimeter = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
    count = max(8, int(round(perimeter / float(spacing_m))))
    h = float(target_edge_m) if target_edge_m else float(spacing_m) / 0.7

    def build(ph):
        target = parameterize_contour(_even_closed(pts, count, phase=ph))["points"]
        out = retopologize_sheet_band(v, f, plane_z=float(plane_z), keep=keep, target_points=target, row_h_m=float(row_h_m), max_step_ratio=1.45, min_strips=2, project=project)
        loop = _plane_loop(out["vertices"], out["faces"], float(plane_z))
        m = cut_loop_problems(out["vertices"], out["faces"], loop, target_edge_m=h, name="interface", plane=([0, 0, float(plane_z)], [0, 0, 1]))["measurements"]
        return out, m

    tried = []
    best = None
    for ph in ([float(phase)] if phase is not None else [float(x) for x in phases]):
        try:
            out, m = build(ph)
        except ValueError as e:                                           # the rim bridge refuses some phases (loop_direction_mismatch); another phase is as good a sampling
            tried.append({"phase": ph, "error": str(e)})
            continue
        clean = m["bad_ratio_faces"] == 0 and m["tiny_faces"] == 0
        tried.append({"phase": ph, "dihedral_max_deg": m["dihedral_max_deg"], "clean": bool(clean)})
        key = (0 if clean else 1, m["dihedral_max_deg"])
        if best is None or key < best[0]:
            best = (key, ph, out)
    if best is None:
        raise ValueError("no ring phase could be bridged: " + str(tried))
    _key, chosen, out = best
    kept_ids = np.asarray(out["retained_face_ids"], np.int64)
    n_adapter = int(out["adapter_face_count"])
    zone = np.concatenate([np.asarray(face_zone, object)[kept_ids], np.asarray([label] * n_adapter, object)])
    frozen = np.r_[np.zeros(len(kept_ids), bool), np.ones(n_adapter, bool)]
    return {"vertices": out["vertices"], "faces": out["faces"], "face_zone": zone, "frozen": frozen, "ring_count": int(count), "perimeter_m": perimeter,
            "report": {"plane_z": float(plane_z), "ring_before": int(len(ring)), "ring_after": int(count), "band": out["clean_cut_loop"], "schedule": out["report"]["adapter_schedule"],
                       "phase": float(chosen), "phases_tried": tried}}


def clean_opening_ring(vertices, faces, vertex_zones, ring_name, *, target_edge_m, sliver_fraction=0.4, rows=3) -> dict:
    """Rev 3 R4: the tail root (or any named opening) after the join: boundary edges shorter than `sliver_fraction` of the target edge are collapsed (merge_boundary_slivers), then the faces
    within `rows` of the ring swap diagonals where that takes a face under the ratio limit.  Returns the compacted mesh, its zones and the input vertex each output vertex descends from."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    zones = np.asarray(vertex_zones, object)
    ring = classify_boundary_rings(v, f)[ring_name]
    m = merge_boundary_slivers(v, f, [int(x) for x in ring], min_edge_m=float(sliver_fraction) * float(target_edge_m))
    v2, f2, kept = m["vertices"], m["faces"], np.asarray(m["kept_vertex_ids"], np.int64)
    ring2 = classify_boundary_rings(v2, f2)[ring_name]
    near = _rows_within(f2, len(v2), [int(x) for x in ring2], rows=int(rows))
    fl = flip_edges_to_reduce_face_ratio(v2, f2, near[f2].any(axis=1))
    return {"vertices": v2, "faces": fl["faces"], "vertex_zones": zones[kept], "kept_vertex_ids": kept,
            "report": {"ring": ring_name, "ring_before": int(len(ring)), "ring_after": int(len(ring2)), "sliver_collapses": int(m["report"]["collapses"]) if "report" in m else None, "ratio_flips": int(fl["flips"])}}


def planarize_ring_with_decay(vertices, faces, loop, *, centre, normal, rows=6) -> dict:
    """Put a boundary loop exactly on its cut plane: each loop vertex moves along the plane normal onto the plane, and the displacement fades
    linearly to zero over `rows` graph rings so the surface next to the loop stays smooth.  Used for loops whose plane was already chosen (leg
    openings, tail footprint); the hem ring is cut exactly and is not touched."""
    v = np.asarray(vertices, float).copy()
    f = np.asarray(faces, np.int64)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    c = np.asarray(centre, float)
    adjacency = [set() for _ in range(len(v))]
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            adjacency[int(a)].add(int(b))
            adjacency[int(b)].add(int(a))
    ring = [int(x) for x in loop]
    depth = {x: 0 for x in ring}
    frontier = list(ring)
    for d in range(1, int(rows) + 1):
        nxt = []
        for x in frontier:
            for y in adjacency[x]:
                if y not in depth:
                    depth[y] = d
                    nxt.append(y)
        frontier = nxt
    offset = ((v[ring] - c) @ n)
    shift = {}
    for x in ring:
        shift[x] = -float((v[x] - c) @ n)
    # nearest ring vertex's displacement spreads inward
    owner = {x: x for x in ring}
    frontier = list(ring)
    seen = set(ring)
    while frontier:
        nxt = []
        for x in frontier:
            for y in adjacency[x]:
                if y not in seen and depth.get(y, 99) <= int(rows):
                    seen.add(y)
                    owner[y] = owner[x]
                    nxt.append(y)
        frontier = nxt
    for x, d in depth.items():
        if d == 0:
            v[x] += shift[x] * n
        else:
            w = max(0.0, 1.0 - d / (int(rows) + 1.0))
            v[x] += w * shift[owner[x]] * n
    after = ((v[ring] - c) @ n)
    return {"vertices": v, "report": {"ring": int(len(ring)), "rows": int(rows), "max_move_mm": float(np.abs(offset).max() * 1000.0),
                                       "planarity_after_mm": float(np.abs(after).max() * 1000.0)}}


def cut_loop_problems(vertices, faces, loop, *, target_edge_m, name, plane=None, expected_count=None,
                      planarity_mm=0.5, ratio_limit=4.0, area_factor=0.1, dihedral_limit_deg=60.0) -> dict:
    """C2: the detectors every cut loop must pass on the host: loop planarity <= 0.5 mm (against `plane` = (centre, normal), else its own best-fit plane),
    no face touching the loop with an edge ratio above 4 or an area below (0.1 target)^2, no dihedral above 60 deg across the row next to the loop, and
    the density-rule vertex count when one is given."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    ids = np.asarray(loop, np.int64)
    pts = v[ids]
    if plane is None:
        centre = pts.mean(axis=0)
        normal = np.linalg.svd(pts - centre, full_matrices=False)[2][-1]
    else:
        centre, normal = np.asarray(plane[0], float), np.asarray(plane[1], float)
        normal = normal / np.linalg.norm(normal)
    planar = float(np.abs((pts - centre) @ normal).max() * 1000.0)
    on_loop = np.isin(f, ids).any(axis=1)
    tri = v[f]
    lengths = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=1)
    ratio = lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1e-12)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    unit = cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-18)[:, None]
    # faces of the stitched row: those touching the loop and those one face further in
    ef = {}
    for k, tr in enumerate(f):
        for a, b in ((tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])):
            ef.setdefault((min(a, b), max(a, b)), []).append(k)
    row = set(np.flatnonzero(on_loop).tolist())
    ring2 = {g for k in row for e in ((f[k][0], f[k][1]), (f[k][1], f[k][2]), (f[k][2], f[k][0])) for g in ef[(min(e), max(e))]}
    row |= ring2
    worst_dihedral = 0.0
    for e, fl in ef.items():
        if len(fl) == 2 and fl[0] in row and fl[1] in row:
            worst_dihedral = max(worst_dihedral, float(np.degrees(np.arccos(np.clip(unit[fl[0]] @ unit[fl[1]], -1, 1)))))
    bad_ratio = int((on_loop & (ratio > ratio_limit)).sum())
    tiny = int((on_loop & (area < (area_factor * target_edge_m) ** 2)).sum())
    problems = []
    if planar > planarity_mm:
        problems.append(f"cut loop {name}: planarity {planar:.3f} mm > {planarity_mm} mm")
    if bad_ratio:
        problems.append(f"cut loop {name}: {bad_ratio} adjacent faces with edge ratio > {ratio_limit}")
    if tiny:
        problems.append(f"cut loop {name}: {tiny} adjacent faces with area < (0.1 target edge)^2")
    if worst_dihedral > dihedral_limit_deg:
        problems.append(f"cut loop {name}: dihedral {worst_dihedral:.1f} deg > {dihedral_limit_deg} across the stitched row")
    if expected_count is not None and len(ids) != int(expected_count):
        problems.append(f"cut loop {name}: {len(ids)} vertices, the density rule gives {int(expected_count)}")
    return {"name": name, "measurements": {"vertices": int(len(ids)), "planarity_mm": planar, "adjacent_faces": int(on_loop.sum()), "edge_ratio_max": float(ratio[on_loop].max()) if on_loop.any() else None,
                                           "bad_ratio_faces": bad_ratio, "tiny_faces": tiny, "dihedral_max_deg": worst_dihedral}, "problems": problems}


def square_up_openings(vertices, faces, *, hem_plane_z, hip_plane_z, target_edge_m, hip_tolerance_m=0.01, project=None, row_factor=0.85, tail_axis=None) -> dict:
    """C1 for the openings that are not the hem.  A ragged opening is never moved onto its plane (that drags the zone out of the cloth); it is CUT back to
    an exact plane that lies inside the sheet, and the missing distance is rebuilt as a short straight strip:
      * leg openings: one exact cut at the highest ring vertex, then the cut ring is extruded straight down to the declared hip plane in rows about as tall
        as they are wide, so the interface ring lies exactly on the hip plane;
      * the tail footprint (a hole, not an end): its ring is moved onto its own best-fit plane, the move fading over six rings."""
    from factory.avatar import c5_derive as D
    from factory.avatar import region_derive as RD

    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    report = {"legs": None, "tail": None}
    loops = [list(map(int, lp)) for lp in D.boundary_loops_tri(f)
             if float(np.abs(v[np.asarray(lp), 2] - float(hem_plane_z)).max()) >= 1e-6]
    legs = [lp for lp in loops if abs(float(v[lp, 2].mean()) - float(hip_plane_z)) < float(hip_tolerance_m)]
    others = [lp for lp in loops if lp not in legs]
    if legs:
        z_c = max(float(v[lp, 2].max()) for lp in legs)
        if z_c > float(hip_plane_z) + 1e-6:
            v2, f2, _i, _r, rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0.0, 0.0, z_c], normal=[0.0, 0.0, 1.0], keep="pos",
                                                               snap_epsilon_m=0.0005, discard_short_edge_m=0.0002)
            v, f = np.asarray(v2, float), np.asarray(f2, np.int64)
        else:
            z_c = float(hip_plane_z)
        def at_plane():
            return [lp for lp in D.boundary_loops_tri(f) if float(np.abs(v[np.asarray(lp), 2] - z_c).max()) < 1e-6]

        centres = sorted(float(v[np.asarray(lp), 0].mean()) for lp in at_plane())
        for cx in centres:                        # H1 on each cut ring (edges below 0.8 target merged); rings are re-found by centroid because ids are compacted
            lp = min(at_plane(), key=lambda q: abs(float(v[np.asarray(q), 0].mean()) - cx))
            m = merge_boundary_slivers(v, f, lp, min_edge_m=0.8 * float(target_edge_m))
            v, f = m["vertices"], m["faces"]
        new_loops = [lp for lp in D.boundary_loops_tri(f) if float(np.abs(v[np.asarray(lp), 2] - z_c).max()) < 1e-6]
        rows = max(1, int(np.ceil((z_c - float(hip_plane_z)) / (float(row_factor) * float(target_edge_m)) - 1e-9))) if z_c > float(hip_plane_z) + 1e-6 else 0
        points, added = v.tolist(), []
        for lp in new_loops:
            if rows == 0:
                continue
            prev = list(map(int, lp))
            strips = []
            for k in range(1, rows + 1):
                z = z_c - (z_c - float(hip_plane_z)) * k / rows
                ids = []
                for x in lp:
                    q = np.array(points[int(x)], float)
                    if project is not None:
                        q = np.asarray(project(q[None, :]), float)[0]       # onto the same -t surface the zone lies on, so the strip continues it
                    q[2] = z
                    points.append(q.tolist())
                    ids.append(len(points) - 1)
                for i in range(len(prev)):
                    a, b = prev[i], prev[(i + 1) % len(prev)]
                    c, d = ids[(i + 1) % len(ids)], ids[i]
                    strips.extend(([a, b, c], [a, c, d]))
                prev = ids
            strip, _w = D.copy_component_winding_from_boundary(f, list(map(int, lp)), np.asarray(strips, np.int64))
            f = np.vstack([f, strip])
            added.append({"ring": int(len(lp)), "rows": rows, "strip_faces": int(len(strip))})
        v = np.asarray(points, float)
        if added:
            bottoms = np.flatnonzero(np.abs(v[:, 2] - float(hip_plane_z)) < 1e-9)
            bottoms = np.intersect1d(bottoms, np.unique(f.ravel()))
            free = _rows_within(f, len(v), [int(x) for lp in new_loops for x in lp], rows=5) & ~np.isin(np.arange(len(v)), bottoms)
            v = D.taubin_tri(v, f, free, iters=60)
        report["legs"] = {"cut_z": z_c, "hip_plane_z": float(hip_plane_z), "extruded_mm": (z_c - float(hip_plane_z)) * 1000.0, "rings": added}
    others = [list(map(int, lp)) for lp in D.boundary_loops_tri(f)
              if float(np.abs(v[np.asarray(lp), 2] - float(hem_plane_z)).max()) >= 1e-6 and abs(float(v[np.asarray(lp), 2].mean()) - float(hip_plane_z)) >= float(hip_tolerance_m)]
    if others:
        lp = others[0]
        m = merge_boundary_slivers(v, f, lp, min_edge_m=0.8 * float(target_edge_m))
        v, f = m["vertices"], m["faces"]
        others = [list(map(int, q)) for q in D.boundary_loops_tri(f)
                  if float(np.abs(v[np.asarray(q), 2] - float(hem_plane_z)).max()) >= 1e-6 and abs(float(v[np.asarray(q), 2].mean()) - float(hip_plane_z)) >= float(hip_tolerance_m)]
    for lp in others:
        # the tail footprint is a hole in the middle of the sheet: a plane cut would take the body with it, so its ring is put on its own best-fit plane
        # and the move fades over six rings (the zone is hidden under the tail root)
        pts = v[np.asarray(lp, np.int64)]
        centre = pts.mean(axis=0)
        normal = np.linalg.svd(pts - centre, full_matrices=False)[2][-1]
        if tail_axis is not None:
            # Part D D0: the tail-root ring is cut on the plane PERPENDICULAR to the tail axis at the root (the ns3 principle), not on its own best-fit plane (which sat 54 deg off the axis: the funnel seat)
            ax = np.asarray(tail_axis, float)
            ax = ax / np.linalg.norm(ax)
            normal = ax if float(ax @ normal) >= 0.0 else -ax
        done = planarize_ring_with_decay(v, f, lp, centre=centre, normal=normal, rows=6)
        v = done["vertices"]
        free = _rows_within(f, len(v), lp, rows=8) & ~np.isin(np.arange(len(v)), lp)
        v = D.taubin_tri(v, f, free, iters=40)           # the linear fade leaves a crease at its last row; relax it, the ring itself stays on its plane
        # a ring on a flat patch leaves faces lying IN its plane (the stray-cut-plane gate counts every face whose vertices are all within 1 mm of it): the rows just outside the ring are
        # set back into the body by 1.3 / 0.8 / 0.4 mm, a shallow seat the tail root closes over; the ring itself does not move
        v, seat = seat_ring_neighbours(v, f, lp, centre=centre, normal=normal, depth_m=0.00115)
        done["report"]["seat"] = seat
        report["tail"] = done["report"]
    # rev 2 R2: the faces within three rings of an opening may swap diagonals to take the sharpest dihedral out of the cut row (vertices never move; the boundary edges are not shared, so never flip)
    seeds = [int(x) for lp in D.boundary_loops_tri(f) if float(np.abs(v[np.asarray(lp), 2] - float(hem_plane_z)).max()) >= 1e-6 for x in lp]
    near = _rows_within(f, len(v), seeds, rows=3)
    flipped = flip_edges_to_reduce_dihedral(v, f, near[f].any(axis=1), start_deg=20.0, passes=12)
    f = flipped["faces"]
    report["opening_edge_flips"] = int(flipped["flips"])
    sliver = flip_edges_to_reduce_face_ratio(v, f, near[f].any(axis=1))
    f = sliver["faces"]
    report["opening_ratio_flips"] = int(sliver["flips"])
    used = np.unique(f.ravel())
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return {"vertices": v[used], "faces": remap[f], "report": report}


def bake_patch_boundary_problems(vertices, faces, *, plane_z, limit_mm=0.5, window_m=0.06) -> dict:
    """Seam order rev 2 R4 detector: the lower boundary of the baked-normal patch (the boundary loop nearest the hem plane) has no vertex further than `limit_mm` from the plane."""
    from factory.avatar import c5_derive as D

    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    loops = D.boundary_loops_tri(f)
    lower = [lp for lp in loops if float(v[np.asarray(lp), 2].mean()) < float(plane_z) + float(window_m)]
    if not lower:
        return {"measurements": {"lower_loops": 0}, "problems": ["bake patch: no boundary loop near the hem plane"]}
    worst = max(float(np.abs(v[np.asarray(lp), 2] - float(plane_z)).max()) for lp in lower) * 1000.0
    problems = [f"bake patch: lower boundary vertex {worst:.2f} mm from the hem plane, limit {limit_mm} mm"] if worst > float(limit_mm) else []
    return {"measurements": {"lower_loops": int(len(lower)), "max_distance_from_plane_mm": worst, "limit_mm": float(limit_mm)}, "problems": problems}


def seat_ring_neighbours(vertices, faces, loop, *, centre, normal, depth_m, flat_m=0.001, rounds=4) -> tuple:
    """A ring cut on a flat patch leaves faces lying IN its plane (the stray-cut-plane gate counts every face, not made only of ring vertices, whose vertices are all within `flat_m` of
    it).  Each such face's free vertices are set `depth_m` off the plane toward the inside of the body (against the outward face normals around the loop), in-plane position kept;
    a few rounds, because a moved vertex can leave its other faces flat.  The loop itself does not move."""
    v = np.asarray(vertices, float).copy()
    f = np.asarray(faces, np.int64)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    c = np.asarray(centre, float)
    ring = {int(x) for x in loop}
    tri_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    around = np.isin(f, list(ring)).any(axis=1)
    outward = float(np.sign((tri_n[around].sum(axis=0)) @ n)) or 1.0
    moved = set()
    for _ in range(int(rounds)):
        dist = np.abs((v[f] - c) @ n)
        flat = (dist.max(axis=1) <= float(flat_m)) & ~np.asarray([all(int(x) in ring for x in tri) for tri in f])
        free = {int(x) for tri in f[flat] for x in tri if int(x) not in ring}
        if not free:
            break
        for x in free:
            v[x] = v[x] - n * float((v[x] - c) @ n) - outward * float(depth_m) * n
        moved |= free
    return v, {"moved_vertices": int(len(moved)), "depth_mm": float(depth_m * 1000.0), "inward_sign": -outward}


def _rows_within(faces, n_vertices, seeds, *, rows) -> np.ndarray:
    """Boolean mask of the vertices within `rows` edge steps of `seeds`."""
    adjacency = [set() for _ in range(int(n_vertices))]
    for tri in np.asarray(faces, np.int64):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            adjacency[int(a)].add(int(b))
            adjacency[int(b)].add(int(a))
    seen = set(int(x) for x in seeds)
    frontier = list(seen)
    for _ in range(int(rows)):
        nxt = []
        for x in frontier:
            for y in adjacency[x]:
                if y not in seen:
                    seen.add(y)
                    nxt.append(y)
        frontier = nxt
    mask = np.zeros(int(n_vertices), bool)
    mask[list(seen)] = True
    return mask


def fair_closed_loop(points, *, iterations=12, lam=0.5, mu=-0.53) -> np.ndarray:
    """Taubin fairing of a closed planar polyline in its plane (z is kept)."""
    p = np.asarray(points, float).copy()
    z = p[:, 2].copy()
    for _ in range(int(iterations)):
        for w in (lam, mu):
            mean = 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
            p += w * (mean - p)
            p[:, 2] = z
    return p


def _point_triangle_distance(p, a, b, c) -> float:
    """Distance from point p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5)."""
    p, a, b, c = (np.asarray(x, float) for x in (p, a, b, c))
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return float(np.linalg.norm(ap))
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return float(np.linalg.norm(bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return float(np.linalg.norm(p - (a + ab * (d1 / (d1 - d3)))))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return float(np.linalg.norm(cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return float(np.linalg.norm(p - (a + ac * (d2 / (d2 - d6)))))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return float(np.linalg.norm(p - (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))))))
    denom = 1.0 / (va + vb + vc)
    return float(np.linalg.norm(p - (a + ab * (vb * denom) + ac * (vc * denom))))


def strip_vertex_ratios(points, tris, authored_face, *, rings=4) -> dict:
    """The Blender transition-strip gate's per-vertex edge ratio, reproduced: the faces within `rings` face-rings of an authored/exposed boundary, every edge touching one of them."""
    P = np.asarray(points, float)
    T = np.asarray(tris, np.int64)
    au = np.asarray(authored_face, bool)
    edge_faces = {}
    for k, t in enumerate(T):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_faces.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
    adj = [set() for _ in T]
    boundary = set()
    for fl in edge_faces.values():
        if len(fl) == 2:
            adj[fl[0]].add(fl[1]); adj[fl[1]].add(fl[0])
            if au[fl[0]] != au[fl[1]]:
                boundary.update(fl)
    selected = set(boundary)
    frontier = set(boundary)
    for _ in range(int(rings) - 1):
        frontier = {n for f in frontier for n in adj[f]} - selected
        selected |= frontier
    lengths = {}
    for e, fl in edge_faces.items():
        if any(k in selected for k in fl):
            d = float(np.linalg.norm(P[e[0]] - P[e[1]]))
            if d > 0:
                lengths.setdefault(e[0], []).append(d); lengths.setdefault(e[1], []).append(d)
    ratio = {v: max(x) / min(x) for v, x in lengths.items() if len(x) > 1 and min(x) > 0}
    return {"ratio": ratio, "selected": selected, "edge_faces": edge_faces, "max": max(ratio.values()) if ratio else None}


def reduce_strip_vertex_ratio(points, tris, authored_face, *, rings=4, ratio_limit=4.0, passes=16, max_dihedral_deg=40.0, project=None, source_tol_m=2e-5, on_source_m=1e-7) -> dict:
    """Seam order rev 3 R2: edge flips (vertices never move) that bring the strip's per-vertex edge ratio under `ratio_limit`.  A flip is taken when the worst ratio over the four
    corners falls, the new triangles are sound and no sharper than `max_dihedral_deg` against each other or their neighbours, and, where `project` (the master surface) is given and all
    four corners sit on it, the new diagonal's midpoint stays within `source_tol_m` of the master (the receipt tolerance is 0.05 mm; this is 0.02 mm)."""
    P = np.asarray(points, float)
    T = np.asarray(tris, np.int64).copy()
    au = np.asarray(authored_face, bool)
    on_src = None
    if project is not None:
        on_src = np.linalg.norm(project(P) - P, axis=1) <= on_source_m
    flips = 0
    before = strip_vertex_ratios(P, T, au, rings=rings)
    for _ in range(int(passes)):
        info = strip_vertex_ratios(P, T, au, rings=rings)
        ef, ratio = info["edge_faces"], info["ratio"]
        bad = {v for v, r in ratio.items() if r > ratio_limit}
        if not bad:
            break

        def local(vs, Tn):
            """worst per-vertex ratio over vs, edges taken from the faces around each vertex in Tn (the gate's edge set within the strip is a superset; this is the incident-edge set)"""
            worst = 0.0
            for v in vs:
                ls = set()
                for t in Tn[(Tn == v).any(axis=1)]:
                    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                        if v in (a, b):
                            ls.add(int(b) if a == v else int(a))
                L = [float(np.linalg.norm(P[v] - P[u])) for u in ls]
                if len(L) > 1 and min(L) > 0:
                    worst = max(worst, max(L) / min(L))
            return worst

        def nrm(t):
            c = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
            n = float(np.linalg.norm(c))
            return (c / n if n > 1e-18 else None), n

        def ang(a, b):
            return 180.0 if a is None or b is None else float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))

        changed = 0
        touched = set()
        order = sorted(bad, key=lambda v: -ratio[v])
        for v in order:
            done = False
            for e, fl in list(ef.items()):
                if done or v not in e or len(fl) != 2 or fl[0] in touched or fl[1] in touched or not (fl[0] in info["selected"] or fl[1] in info["selected"]):
                    continue
                f1, f2 = fl
                t1, t2 = T[f1], T[f2]
                u, w = e
                p = [int(x) for x in t1 if x not in e]
                q = [int(x) for x in t2 if x not in e]
                if len(p) != 1 or len(q) != 1 or p[0] == q[0]:
                    continue
                p, q = p[0], q[0]
                # keep each face's own winding: t1 runs u->w or w->u
                k1 = [(int(t1[i]), int(t1[(i + 1) % 3])) for i in range(3)]
                a, b = (u, w) if (u, w) in k1 else (w, u)
                new1, new2 = [a, q, p], [q, b, p]
                n_old1, _ = nrm(t1)
                m1, a1 = nrm(new1); m2, a2 = nrm(new2)
                if m1 is None or m2 is None or min(a1, a2) < 1e-9 or n_old1 is None or float(m1 @ n_old1) <= 0 or float(m2 @ n_old1) <= 0:
                    continue
                if ang(m1, m2) > max_dihedral_deg:
                    continue
                if on_src is not None and on_src[[a, b, p, q]].all():
                    mid = (P[p] + P[q]) * 0.5
                    if float(np.linalg.norm(project(mid[None, :])[0] - mid)) > source_tol_m:
                        continue
                Tn = T.copy(); Tn[f1], Tn[f2] = new1, new2
                corners = (a, b, p, q)
                if local(corners, Tn) >= local(corners, T) - 1e-6:
                    continue
                outer_ok = True
                for nn, edge in ((m1, (a, q)), (m1, (p, a)), (m2, (q, b)), (m2, (b, p))):
                    for g in ef.get((min(edge), max(edge)), []):
                        if g not in (f1, f2) and ang(nn, nrm(T[g])[0]) > max_dihedral_deg:
                            outer_ok = False
                if not outer_ok:
                    continue
                T = Tn
                touched.update((f1, f2))
                changed += 1
                done = True
        flips += changed
        if not changed:
            break
    after = strip_vertex_ratios(P, T, au, rings=rings)
    return {"faces": T, "flips": int(flips), "ratio_before": before["max"], "ratio_after": after["max"], "offenders_before": int(sum(r > ratio_limit for r in before["ratio"].values())),
            "offenders_after": int(sum(r > ratio_limit for r in after["ratio"].values())), "offender_vertices": sorted(int(v) for v, r in after["ratio"].items() if r > ratio_limit)}


def repair_strip_vertex_ratio(vertices, faces, vertex_zones, *, rings=4, ratio_limit=4.0, rounds=6, project=None, source_tol_m=5e-5, on_source_m=1e-7, max_dihedral_deg=40.0, split_factor=2.5) -> dict:
    """Seam order rev 3 R2 (mesh branch): bring every vertex of the transition strip under `ratio_limit` by edge flips and, where a flip cannot, by collapsing the short edge at the
    offender.  A collapse keeps the surviving vertex exactly where it was, is skipped when it breaks the link condition, flips an incident face, touches the boundary, or moves a surface that
    lies on the master by more than `source_tol_m` (the removed vertex's distance to the faces that replace it).  The strip is the gate's: four face-rings around the exposed/authored boundary."""
    P = np.asarray(vertices, float)
    T = np.asarray(faces, np.int64).copy()
    zones = np.asarray(vertex_zones, object)
    on_src = None if project is None else (np.linalg.norm(project(P) - P, axis=1) <= on_source_m)
    first = None
    flips = collapses = n_split = 0
    origin = np.arange(len(P))                                      # the input vertex each vertex descends from (a split vertex inherits the endpoint it was cut from)
    skipped = {"boundary": 0, "link": 0, "flip": 0, "deviation": 0, "no_gain": 0}
    alive = np.ones(len(T), bool)
    removed = set()

    def au_of(Tc):
        out = np.zeros(len(Tc), bool)
        for k, t in enumerate(Tc):
            vals, counts = np.unique(zones[t], return_counts=True)
            out[k] = vals[int(np.argmax(counts))] != EXPOSED_ZONE
        return out

    for _ in range(int(rounds)):
        live = np.flatnonzero(alive)
        Tl = T[live]
        au = au_of(Tl)
        if first is None:
            first = strip_vertex_ratios(P, Tl, au, rings=rings)
        fr = reduce_strip_vertex_ratio(P, Tl, au, rings=rings, ratio_limit=ratio_limit, project=project, source_tol_m=source_tol_m, on_source_m=on_source_m, max_dihedral_deg=max_dihedral_deg)
        T[live] = fr["faces"]
        flips += fr["flips"]
        Tl = T[live]
        info = strip_vertex_ratios(P, Tl, au, rings=rings)
        bad = sorted((v for v, r in info["ratio"].items() if r > ratio_limit), key=lambda v: -info["ratio"][v])
        if not bad:
            break
        vfaces = {}
        for k in live:
            for a in T[k]:
                vfaces.setdefault(int(a), set()).add(int(k))
        edge_count = {}
        for k in live:
            t = T[k]
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                key = (min(int(a), int(b)), max(int(a), int(b)))
                edge_count[key] = edge_count.get(key, 0) + 1
        boundary = {x for key, n in edge_count.items() if n == 1 for x in key}

        def nb(x):
            return {int(y) for k in vfaces.get(x, ()) for y in T[k] if y != x}

        def local_worst(vs):
            w = 0.0
            for x in vs:
                L = [float(np.linalg.norm(P[x] - P[y])) for y in nb(x)]
                if len(L) > 1 and min(L) > 0:
                    w = max(w, max(L) / min(L))
            return w

        busy = set()
        did = 0
        for v in bad:
            if v in busy or v in removed:
                continue
            cands = sorted(((float(np.linalg.norm(P[v] - P[u])), u) for u in nb(v)))[:3]
            hit = False
            for _len, u in cands:
                for remove, keep in ((v, u), (u, v)):
                    if hit or remove in boundary or remove in busy or keep in busy:
                        if remove in boundary:
                            skipped["boundary"] += 1
                        continue
                    shared = vfaces[remove] & vfaces[keep]
                    opposite = {int(x) for k in shared for x in T[k] if x not in (remove, keep)}
                    if len(shared) != 2 or (nb(remove) & nb(keep)) != opposite:
                        skipped["link"] += 1
                        continue
                    around = (nb(remove) | nb(keep) | {keep}) - {remove}
                    flipped = False
                    new_tris = []
                    for k in vfaces[remove] - shared:
                        tri = T[k].copy()
                        n_old = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]])
                        tri[tri == remove] = keep
                        n_new = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]])
                        if float(np.linalg.norm(n_new)) < 1e-18 or float(n_old @ n_new) <= 0.0:
                            flipped = True
                            break
                        new_tris.append(tri)
                    if flipped:
                        skipped["flip"] += 1
                        continue
                    if on_src is not None and on_src[[remove, keep, *around]].all():
                        dev = min(_point_triangle_distance(P[remove], P[t[0]], P[t[1]], P[t[2]]) for t in new_tris + [T[k] for k in vfaces[keep] - shared])
                        if dev > source_tol_m:
                            skipped["deviation"] += 1
                            continue
                    before = local_worst(around | {remove})
                    snap_t = {k: T[k].copy() for k in vfaces[remove] | vfaces[keep]}
                    snap_v = {x: set(vfaces.get(x, ())) for x in around | {remove, keep}}
                    for k in shared:
                        alive[k] = False
                    for k in vfaces[remove] - shared:
                        T[k][T[k] == remove] = keep
                    vfaces[keep] = (vfaces[keep] | vfaces[remove]) - shared
                    vfaces[remove] = set()
                    for x in around:
                        vfaces[x] = {k for k in vfaces[x] if alive[k]}
                    if local_worst(around) >= before - 1e-6:
                        for k, t in snap_t.items():
                            T[k] = t
                        for k in shared:
                            alive[k] = True
                        for x, fs in snap_v.items():
                            vfaces[x] = fs
                        skipped["no_gain"] += 1
                        continue
                    removed.add(remove)
                    busy |= around | {remove}
                    collapses += 1
                    did += 1
                    hit = True
                if hit:
                    break
        # an offender left with one long edge among short ones (a flat stretch S2 decimated to a long triangle): split the long edge at its midpoint, put on the master where both ends lie on it
        live = np.flatnonzero(alive)
        Tl = T[live]
        au = au_of(Tl)
        info = strip_vertex_ratios(P, Tl, au, rings=rings)
        bad2 = sorted((v for v, r in info["ratio"].items() if r > ratio_limit), key=lambda v: -info["ratio"][v])
        used_faces = set()
        splits = []
        for v in bad2:
            nbs = {int(y) for k in live[(Tl == v).any(axis=1)] for y in T[k] if y != v}
            best = None
            Ls = {u: float(np.linalg.norm(P[v] - P[u])) for u in nbs}
            if len(Ls) < 2:
                continue
            lo = min(Ls.values())
            for u, L in sorted(Ls.items(), key=lambda kv: -kv[1]):
                if L < split_factor * lo:
                    break
                if on_src is not None and not (on_src[v] and on_src[u]) and zones[v] == EXPOSED_ZONE and zones[u] == EXPOSED_ZONE:
                    continue                                                 # an exposed midpoint that cannot be put back on the master would leave the surface: no split
                fl = [int(k) for k in live[((Tl == v).any(axis=1)) & ((Tl == u).any(axis=1))]]
                if len(fl) == 2 and not (set(fl) & used_faces):
                    mid = (P[v] + P[u]) * 0.5
                    if on_src is not None and on_src[v] and on_src[u]:
                        mid = project(mid[None, :])[0]
                    opp = [int(x) for k in fl for x in T[k] if x not in (v, u)]
                    around = [np.linalg.norm(mid - P[v]), np.linalg.norm(mid - P[u])] + [np.linalg.norm(mid - P[o]) for o in opp]
                    if max(around) / max(min(around), 1e-12) > 0.9 * ratio_limit or np.linalg.norm(mid - P[v]) / max(lo, 1e-12) > ratio_limit * 0.9:
                        continue                                             # the new vertex would be an offender itself
                    best = (u, fl)
                    break
            if best:
                splits.append((v, best[0], best[1]))
                used_faces.update(best[1])
        if splits:
            add_p, add_z, add_on, add_o, new_t = [], [], [], [], []
            base = len(P)
            for v, u, (k1, k2) in splits:
                mid = (P[v] + P[u]) * 0.5
                both = on_src is not None and bool(on_src[v] and on_src[u])
                if both:
                    mid = project(mid[None, :])[0]
                m = base + len(add_p)
                zone_new = zones[v] if both or zones[v] != EXPOSED_ZONE else zones[u]          # an edge into the authored zone gives an authored vertex: it needs no master correspondence
                add_p.append(mid); add_z.append(zone_new); add_on.append(both); add_o.append(int(origin[v] if zone_new == zones[v] else origin[u]))
                for k in (k1, k2):
                    t = T[k]
                    i = [j for j in range(3) if {int(t[j]), int(t[(j + 1) % 3])} == {v, u}][0]
                    a, b, c = int(t[i]), int(t[(i + 1) % 3]), int(t[(i + 2) % 3])      # the face runs a -> b along the edge, c opposite
                    T[k] = [a, m, c]
                    new_t.append([m, b, c])
            P = np.vstack([P, np.asarray(add_p)])
            zones = np.concatenate([zones, np.asarray(add_z, object)])
            origin = np.concatenate([origin, np.asarray(add_o, np.int64)])
            if on_src is not None:
                on_src = np.concatenate([on_src, np.asarray(add_on, bool)])
            T = np.vstack([T, np.asarray(new_t, np.int64)])
            alive = np.concatenate([alive, np.ones(len(new_t), bool)])
            n_split += len(splits)
        if not did and not splits:
            break
    live = np.flatnonzero(alive)
    Tl = T[live]
    au = au_of(Tl)
    last = strip_vertex_ratios(P, Tl, au, rings=rings)
    used = np.unique(Tl.ravel())
    remap = np.full(len(P), -1, np.int64)
    remap[used] = np.arange(len(used))
    return {"vertices": P[used], "faces": remap[Tl], "vertex_zones": zones[used], "kept_vertex_ids": origin[used],
            "report": {"flips": int(flips), "collapses": int(collapses), "splits": int(n_split), "skipped": skipped, "ratio_before": first["max"] if first else None, "ratio_after": last["max"],
                       "offenders_before": int(sum(r > ratio_limit for r in first["ratio"].values())) if first else 0,
                       "offenders_after": int(sum(r > ratio_limit for r in last["ratio"].values())), "faces_before": int(len(faces)), "faces_after": int(len(Tl))}}


def normal_map_discontinuity(vertices, faces, uv_loops, normal_rgb, *, crease_deg=30.0, step_limit_deg=10.0, samples=(0.25, 0.5, 0.75), texels=1.0) -> dict:
    """Seam order rev 3 R1 detector: no normal-map discontinuity above `step_limit_deg` across any edge that is not a geometry crease of `crease_deg` or more.

    For every manifold edge whose two faces share one UV island there, the baked tangent-space normal is read a texel to either side of the edge at the bake resolution
    (`normal_rgb` is the baked map, rows top-down, v up), and the two decoded vectors are compared.  Edges on a UV seam (different UVs on the two sides) are skipped, and so are
    creases, whose two sides legitimately differ.  `uv_loops` is the per-loop UV array in face order (three loops per triangle)."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    uv = np.asarray(uv_loops, float).reshape(-1, 3, 2)
    img = np.asarray(normal_rgb, float)
    if img.max() > 1.5:
        img = img / 255.0
    res = img.shape[0]
    vec = img[..., :3] * 2.0 - 1.0
    vec = vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-9)
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    unit = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-18)[:, None]
    edge_loops = {}
    for k in range(len(f)):
        for i in range(3):
            a, b = int(f[k][i]), int(f[k][(i + 1) % 3])
            edge_loops.setdefault((min(a, b), max(a, b)), []).append((k, i))
    rows = []
    for (a, b), loops in edge_loops.items():
        if len(loops) != 2:
            continue
        (k1, i1), (k2, i2) = loops
        # the UV of vertex a and b on each side
        def uv_of(k, vid):
            return uv[k][int(np.flatnonzero(f[k] == vid)[0])]
        ua1, ub1, ua2, ub2 = uv_of(k1, a), uv_of(k1, b), uv_of(k2, a), uv_of(k2, b)
        if np.abs(ua1 - ua2).max() > 1e-6 or np.abs(ub1 - ub2).max() > 1e-6:
            continue                                                    # a UV seam: the two sides live in different places on the map
        if float(np.degrees(np.arccos(np.clip(unit[k1] @ unit[k2], -1, 1)))) >= crease_deg:
            continue
        third1 = uv[k1][[j for j in range(3) if int(f[k1][j]) not in (a, b)][0]]
        d = ub1 - ua1
        q = np.array([-d[1], d[0]])
        q = q / max(np.linalg.norm(q), 1e-18)
        s = 1.0 if float(q @ (third1 - ua1)) >= 0 else -1.0
        worst = 0.0
        for t in samples:
            p = ua1 + (ub1 - ua1) * t
            sides = []
            for sign in (s, -s):
                pp = p + sign * q * (float(texels) / res)
                x = int(np.clip(round(pp[0] * (res - 1)), 0, res - 1))
                y = int(np.clip(round((1.0 - pp[1]) * (res - 1)), 0, res - 1))
                sides.append(vec[y, x])
            worst = max(worst, float(np.degrees(np.arccos(np.clip(sides[0] @ sides[1], -1, 1)))))
        rows.append((worst, a, b))
    ang = np.array([r[0] for r in rows]) if rows else np.zeros(0)
    over = [r for r in rows if r[0] > step_limit_deg]
    mids = np.array([(v[r[1]] + v[r[2]]) / 2 for r in over]) if over else np.zeros((0, 3))
    return {"edges_evaluated": int(len(rows)), "edges_over_limit": int(len(over)), "max_step_deg": float(ang.max()) if len(ang) else 0.0, "p99_step_deg": float(np.percentile(ang, 99)) if len(ang) else 0.0,
            "limit_deg": float(step_limit_deg), "crease_deg": float(crease_deg), "over_limit_edge_midpoints": mids, "over_limit_z_mm_pct": (np.round(np.percentile(mids[:, 2] * 1000.0, [0, 50, 100]), 1).tolist() if len(mids) else None),
            "problems": ([f"normal map: {len(over)} edges step by more than {step_limit_deg} deg (max {float(ang.max()):.1f})"] if over else [])}
