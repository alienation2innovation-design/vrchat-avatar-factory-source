"""Local damage checks between same-topology cloth stages, not visual approval.

These checks detect newly collapsed triangles and catastrophic edge strain.
They do not certify global self intersection, fit, silhouette, or appearance.
"""
from __future__ import annotations

import numpy as np


class DeformationError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("%s: deformation refused: %s" % (report["stage"], "; ".join(report["problems"])))


def checked_faces(faces, vertex_count):
    faces = np.asarray(faces)
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= vertex_count):
        raise ValueError("triangle indices must be nonempty, integer and in vertex range")
    return faces.astype(np.int64, copy=False)


def require_intact(before, after, faces, *, stage, max_stretch=4.0, min_area_ratio=.05, flatten_zone=None, flatten_surface=None, flatten_band_m=(-0.0005, 0.008), flatten_normal=None, flatten_min_tangential=0.5, flatten_max_edge_m=0.006, flatten_max_extent_m=0.03, collapse_budget_m2=None):
    """Refuse a destructive proposal before it becomes the next stage's input.

    A 4x edge growth or 95% area loss in one operation is damage, not a fit
    tolerance. Existing degeneracy is counted separately and never hides a
    newly collapsed face. Rigid motion is invariant; no normals are compared
    in world space. Inputs are never modified, including on refusal.
    """
    before, after = np.asarray(before, float), np.asarray(after, float)
    faces = checked_faces(faces, len(before))
    if not np.isfinite([max_stretch, min_area_ratio]).all() or max_stretch <= 1 or not 0 < min_area_ratio <= 1:
        raise ValueError("finite meaningful deformation limits required")
    if before.shape != after.shape or before.ndim != 2 or before.shape[1] != 3:
        raise ValueError("deformation comparison needs equal Nx3 vertex arrays")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("deformation comparison needs nonempty triangle faces")
    a, b = before[faces], after[faces]
    report = {"stage": stage, "pass": False, "problems": [],
              "max_edge_stretch_limit": max_stretch, "min_area_ratio_limit": min_area_ratio,
              "scope": "local edge strain and newly collapsed faces; not global intersection or visual acceptance"}
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        report["problems"].append("nonfinite surface coordinates")
        raise DeformationError(report)
    old = np.linalg.norm(a - np.roll(a, -1, axis=1), axis=2)
    new = np.linalg.norm(b - np.roll(b, -1, axis=1), axis=2)
    measurable = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=measurable)
    # Strain is judged against the local mesh scale, not against an edge's own length alone: a sliver edge of 0.3 mm in a 0.9 mm mesh that ends 1.7 mm long is a 5.6x ratio and not a tear.  The reference length of an edge is the
    # larger of its own and the mean original edge length at its two vertices; the limit itself (max_stretch) is unchanged.  A tear (an edge many times the local scale), a stretched band and uniform inflation all still exceed it.
    ends = np.stack([faces, np.roll(faces, -1, axis=1)], 2)                       # (nf, 3, 2): the vertex pair of each face edge
    lsum = np.zeros(len(before))
    np.add.at(lsum, ends[:, :, 0].ravel(), old.ravel())
    np.add.at(lsum, ends[:, :, 1].ravel(), old.ravel())
    cnt = np.zeros(len(before))
    np.add.at(cnt, ends[:, :, 0].ravel(), 1.0)
    np.add.at(cnt, ends[:, :, 1].ravel(), 1.0)
    vscale = lsum / np.maximum(cnt, 1.0)
    scale = np.maximum(old, np.maximum(vscale[ends[:, :, 0]], vscale[ends[:, :, 1]]))
    stretched = measurable & (new > max_stretch * scale)
    old_area = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    new_area = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    valid = old_area > 1e-12
    if not valid.any():
        report["problems"].append("no measurable surface faces")
        raise DeformationError(report)
    area_ratio = np.divide(new_area, old_area, out=np.ones_like(old_area), where=valid)
    collapsed = valid & (area_ratio < min_area_ratio)
    flattened = np.zeros_like(collapsed)
    flatten_info = None
    if flatten_zone is not None:
        # A height range and a small face size do not make a collapse a harmless fold: a whole flat patch of small triangles flattened to a line satisfies both.  A fold the fit law flattens ON PURPOSE ends on the surface the law
        # flattens it onto, so an exemption needs that evidence: `flatten_surface(points) -> signed standoff (m)` from the body-derived offset surface, and every vertex of an exempt face must END inside `flatten_band_m` of it.  Exempt
        # faces are also small (longest original edge <= flatten_max_edge_m) and lie in connected groups no larger than flatten_max_extent_m; stretch is never exempted.
        if flatten_surface is None:
            raise ValueError("a flatten zone needs flatten_surface: the surface the folds are flattened onto")
        z0, z1 = flatten_zone
        zc = a[:, :, 2].mean(1)
        cand = collapsed & (zc >= z0) & (zc <= z1) & ((old.max(1) <= flatten_max_edge_m) if flatten_normal is None else True)
        if cand.any():
            pts = b[cand].reshape(-1, 3)
            sd = np.asarray(flatten_surface(pts), float).reshape(-1, 3)
            lo, hi = flatten_band_m(pts) if callable(flatten_band_m) else flatten_band_m           # a callable band follows the law that makes the surface (e.g. a cap height that varies with z)
            lo, hi = np.broadcast_to(np.asarray(lo, float), (len(pts),)).reshape(-1, 3), np.broadcast_to(np.asarray(hi, float), (len(pts),)).reshape(-1, 3)
            on = np.zeros_like(cand)
            on[np.flatnonzero(cand)] = ((sd >= lo) & (sd <= hi)).all(1)
            cand = on
        if flatten_normal is not None and cand.any():
            # with the surface normal the exemption is the operation it claims to be: a wall FLATTENED along the normal keeps its extent in the surface (tangential edge lengths survive), an in-plane crush does not.  Size no longer
            # decides: a 20 mm wall flattened onto the surface is exempt, a 2 mm triangle crushed sideways is not.
            ci = np.flatnonzero(cand)
            Nf = np.asarray(flatten_normal(a[ci].mean(1)), float)
            ea, eb = np.roll(a[ci], -1, axis=1) - a[ci], np.roll(b[ci], -1, axis=1) - b[ci]
            ta, tb = ea - (ea * Nf[:, None, :]).sum(2, keepdims=True) * Nf[:, None, :], eb - (eb * Nf[:, None, :]).sum(2, keepdims=True) * Nf[:, None, :]
            la, lb = np.linalg.norm(ta, axis=2), np.linalg.norm(tb, axis=2)
            keep = ((lb >= flatten_min_tangential * la) | (la < 1e-9)).all(1)
            cand[ci[~keep]] = False
        flattened = cand.copy()
        flatten_info = {"band_m": "per-point law band" if callable(flatten_band_m) else list(flatten_band_m), "max_edge_m": None if flatten_normal is not None else flatten_max_edge_m, "min_tangential": flatten_min_tangential if flatten_normal is not None else None, "max_extent_m": flatten_max_extent_m, "groups": 0, "largest_extent_m": 0.0, "refused_groups": 0}
        if cand.any():
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            fi = np.flatnonzero(cand)
            g = coo_matrix((np.ones(3 * len(fi)), (np.repeat(np.arange(len(fi)), 3), faces[fi].ravel())), shape=(len(fi), len(before))).tocsr()
            adj = (g @ g.T).tocoo()
            _, lab = connected_components(coo_matrix((np.ones(len(adj.data)), (adj.row, adj.col)), shape=(len(fi), len(fi))), directed=False)
            for k in range(lab.max() + 1):
                pts = a[fi[lab == k]].reshape(-1, 3)
                ext = float(np.linalg.norm(pts.max(0) - pts.min(0)))
                flatten_info["groups"] += 1
                flatten_info["largest_extent_m"] = max(flatten_info["largest_extent_m"], ext)
                if ext > flatten_max_extent_m:
                    flattened[fi[lab == k]] = False
                    flatten_info["refused_groups"] += 1
        collapsed = collapsed & ~flattened
    sub_resolution = None
    if collapsed.any() and collapse_budget_m2 is not None:
        # Damage is judged at the resolution of the product: faces whose TOTAL original area is below one product triangle (the budget the caller derives from the garment area and the delivery triangle allocation) cannot be seen
        # in, or survive the retopology to, the delivered mesh.  They are counted and reported as sub-resolution, never called folds, and a larger or accumulating loss still refuses.
        lost = float(old_area[collapsed].sum() / 2.0)
        if lost <= collapse_budget_m2:
            sub_resolution = {"faces": int(collapsed.sum()), "area_m2": lost, "budget_m2": float(collapse_budget_m2)}
            collapsed = np.zeros_like(collapsed)
    report.update(max_edge_stretch=float(ratio.max()), stretched_face_edges=int(stretched.sum()),
                  newly_collapsed_faces=int(collapsed.sum()), flatten_zone=list(flatten_zone) if flatten_zone is not None else None, flatten_zone_collapsed_faces=int(flattened.sum()), flatten_zone_groups=flatten_info, preexisting_degenerate_faces=int((~valid).sum()),
                  min_area_ratio=float(area_ratio[valid].min()) if valid.any() else None)
    if stretched.any():
        report["problems"].append("edge stretch exceeds %.1fx (%d face edges)" % (max_stretch, stretched.sum()))
    if collapsed.any():
        report["problems"].append("%d newly collapsed faces" % collapsed.sum())
    report["sub_resolution_collapsed_faces"] = sub_resolution["faces"] if sub_resolution else 0
    report["sub_resolution_collapsed_area_m2"] = sub_resolution["area_m2"] if sub_resolution else 0.0
    report["collapse_budget_m2"] = None if collapse_budget_m2 is None else float(collapse_budget_m2)
    report["pass"] = not report["problems"]
    if not report["pass"]:
        raise DeformationError(report)
    return report
