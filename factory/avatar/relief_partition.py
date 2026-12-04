"""Read-only diagnostics for separating relief samples by construction authority.

This module does not contain acceptance thresholds.  It explains whether a
whole-band relief result came from source-derived skin, the two-edge transition
band around authored skin, or authored under-garment skin.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar.c5_torso import RELIEF_BANDS

CLASSES = ("derived_interior", "derived_boundary_2", "authored")


def threshold_loss_attribution(full_corr, interior_corr, threshold):
    """Attribute only the correlation loss that makes the frozen gate fail.

    A derived interior that already clears the frozen threshold is not counted
    as defective merely because its correlation is less than a theoretical 1.0.
    """
    full_deficit = max(0.0, threshold - full_corr)
    interior_deficit = max(0.0, threshold - interior_corr)
    if full_deficit == 0:
        return {"full_deficit": 0.0, "interior_deficit": interior_deficit,
                "authored_or_boundary_share": None}
    attributed = max(0.0, full_deficit - interior_deficit)
    return {"full_deficit": full_deficit, "interior_deficit": interior_deficit,
            "authored_or_boundary_share": min(1.0, attributed / full_deficit)}


def face_classes(faces, authored_face, boundary_depth=2):
    """Return one class per face using shared-edge distance from authored faces."""
    faces = [list(map(int, f)) for f in faces]
    authored = np.asarray(authored_face, dtype=bool)
    if len(authored) != len(faces):
        raise ValueError("authored_face length does not match faces")
    edge_faces = {}
    for fi, face in enumerate(faces):
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    neighbours = [set() for _ in faces]
    for incident in edge_faces.values():
        for a in incident:
            neighbours[a].update(b for b in incident if b != a)
    dist = np.full(len(faces), -1, dtype=np.int16)
    q = deque()
    for fi in np.flatnonzero(authored):
        dist[fi] = 0
        q.append(int(fi))
    while q:
        fi = q.popleft()
        if dist[fi] >= boundary_depth:
            continue
        for nb in neighbours[fi]:
            if dist[nb] < 0:
                dist[nb] = dist[fi] + 1
                q.append(nb)
    out = np.full(len(faces), "derived_interior", dtype=object)
    out[authored] = "authored"
    out[(~authored) & (dist >= 1) & (dist <= boundary_depth)] = "derived_boundary_2"
    return out, edge_faces, dist


def triangulated_samples(vertices, faces, n, seed=1):
    """Area-weighted surface samples plus the parent polygon face for each sample."""
    tri = []
    parent = []
    for fi, face in enumerate(faces):
        for i in range(1, len(face) - 1):
            tri.append((face[0], face[i], face[i + 1]))
            parent.append(fi)
    tri = np.asarray(tri, dtype=np.int32)
    parent = np.asarray(parent, dtype=np.int32)
    a, b, c = vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.RandomState(seed)
    chosen = rng.choice(len(tri), n, p=area / area.sum())
    u, v = rng.rand(n), rng.rand(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[chosen] + (b[chosen] - a[chosen]) * u[:, None] + (c[chosen] - a[chosen]) * v[:, None]
    return pts, parent[chosen]


def _band_mask(points, band):
    zlo, zhi, xlo, xhi, side = band
    return ((points[:, 2] >= zlo) & (points[:, 2] < zhi)
            & (np.abs(points[:, 0]) >= xlo) & (np.abs(points[:, 0]) < xhi)
            & ((points[:, 1] < 0.02) if side == "front" else (points[:, 1] >= 0.02)))


def _normals(vertices, faces):
    normals = np.zeros((len(faces), 3), dtype=float)
    for fi, face in enumerate(faces):
        p = vertices[face]
        for i in range(1, len(face) - 1):
            normals[fi] += np.cross(p[i] - p[0], p[i + 1] - p[0])
        normals[fi] /= max(np.linalg.norm(normals[fi]), 1e-18)
    return normals


def fold_classes(vertices, faces, authored_face, bands=None, boundary_depth=2, angle_deg=70.0,
                 declared_open_edges=()):
    """Count evaluated and sharp-fold edges by authority class for each band."""
    bands = bands or {k: RELIEF_BANDS[k] for k in ("chest_front", "obliques_front", "back")}
    fclass, edge_faces, _ = face_classes(faces, authored_face, boundary_depth)
    declared_open_edges = {tuple(sorted(map(int, edge))) for edge in declared_open_edges}
    normals = _normals(vertices, faces)
    out = {}
    for name, band in bands.items():
        counts = {c: {"edges": 0, "folds": 0} for c in CLASSES}
        seam_angles = []
        adjoining_angles = []
        transition_angles = []
        transition_lengths = []
        open_authored_edges = 0
        for (a, b), incident in edge_faces.items():
            if not _band_mask(((vertices[a] + vertices[b]) * 0.5)[None], band)[0]:
                continue
            if len(incident) == 1:
                if (a, b) not in declared_open_edges:
                    open_authored_edges += int(authored_face[incident[0]])
                continue
            if len(incident) != 2:
                continue
            ca, cb = fclass[incident[0]], fclass[incident[1]]
            angle = float(np.degrees(np.arccos(np.clip(normals[incident[0]] @ normals[incident[1]], -1.0, 1.0))))
            if ca == cb == "authored":
                cls = "authored"
            elif ca == cb == "derived_interior":
                cls = "derived_interior"
            else:
                cls = "derived_boundary_2"
            counts[cls]["edges"] += 1
            counts[cls]["folds"] += int(angle > angle_deg)
            is_mixed = (ca == "authored") != (cb == "authored")
            if is_mixed:
                seam_angles.append(angle)
            elif ca != "authored" and cb != "authored" and (ca == "derived_boundary_2" or cb == "derived_boundary_2"):
                adjoining_angles.append(angle)
            # Score the whole measured two-edge transition, not only the
            # single shared edge.  The old mask missed long, visibly jagged
            # triangles immediately beside an otherwise smooth seam.
            if (is_mixed or ca == "derived_boundary_2" or
                    cb == "derived_boundary_2"):
                transition_angles.append(angle)
                transition_lengths.append(float(np.linalg.norm(vertices[a] - vertices[b]) * 1000.0))
        for v in counts.values():
            v["fold_fraction"] = round(v["folds"] / v["edges"], 6) if v["edges"] else None
        total_folds = sum(v["folds"] for v in counts.values())
        non_interior = counts["authored"]["folds"] + counts["derived_boundary_2"]["folds"]
        seam = np.asarray(seam_angles, dtype=float)
        adjoining = np.asarray(adjoining_angles, dtype=float)
        transition = np.asarray(transition_angles, dtype=float)
        lengths = np.asarray(transition_lengths, dtype=float)
        out[name] = {"classes": counts, "total_folds": total_folds,
                     "authored_transition": {
                         "shared_seam_edges": int(len(seam)),
                         "open_authored_boundary_edges": int(open_authored_edges),
                         "seam_dihedral_p95_deg": round(float(np.percentile(seam, 95)), 6) if len(seam) else None,
                         "seam_dihedral_max_deg": round(float(seam.max()), 6) if len(seam) else None,
                         "adjoining_derived_dihedral_p95_deg": round(float(np.percentile(adjoining, 95)), 6) if len(adjoining) else None,
                         "transition_band_edges": int(len(transition)),
                         "transition_band_dihedral_p95_deg": round(float(np.percentile(transition, 95)), 6) if len(transition) else None,
                         "transition_band_dihedral_max_deg": round(float(transition.max()), 6) if len(transition) else None,
                         "transition_band_edge_length_p50_mm": round(float(np.percentile(lengths, 50)), 6) if len(lengths) else None,
                         "transition_band_edge_length_p95_mm": round(float(np.percentile(lengths, 95)), 6) if len(lengths) else None,
                         "transition_band_edge_length_max_mm": round(float(lengths.max()), 6) if len(lengths) else None,
                     },
                     "authored_or_boundary_fold_share": round(non_interior / total_folds, 6) if total_folds else None}
    return out


def correlation_classes(vertices, faces, authored_face, master_vertices, master_normals, source_idx,
                        source_faces=None, bands=None, boundary_depth=2, radius=0.014, n_samples=800000,
                        max_pts=6000, seed=1, thresholds=None):
    """Compute high-pass source/candidate correlation separately for each authority class."""
    bands = bands or {k: RELIEF_BANDS[k] for k in ("chest_front", "obliques_front", "back")}
    fclass, _, _ = face_classes(faces, authored_face, boundary_depth)
    surf, sample_faces = triangulated_samples(vertices, faces, n_samples, seed)
    surf_tree = cKDTree(surf)
    if source_faces is not None:
        # Measure both surfaces with the same area-weighted population.  Meshy
        # vertex density is highly non-uniform, so comparing source vertices to
        # candidate surface samples changes relief amplitude even when both
        # surfaces are identical.
        source_faces = np.asarray(source_faces, dtype=np.int64)
        include = np.zeros(len(master_vertices), dtype=bool)
        include[np.asarray(source_idx, dtype=np.int64)] = True
        source_faces = source_faces[include[source_faces].all(axis=1)]
        if not len(source_faces):
            raise ValueError("source_faces has no triangle wholly inside source_idx")
        src, source_parent = triangulated_samples(
            master_vertices, source_faces, n_samples, seed)
        src_normals = _normals(master_vertices, source_faces)[source_parent]
    else:
        src = master_vertices[source_idx]
        src_normals = master_normals[source_idx]
    src_tree = cKDTree(src)
    rng = np.random.RandomState(seed)
    out = {}
    thresholds = thresholds or {"chest_front": 0.88, "obliques_front": 0.88, "back": 0.75}
    for name, band in bands.items():
        sel = np.flatnonzero(_band_mask(src, band))
        if len(sel) > max_pts:
            sel = rng.choice(sel, max_pts, replace=False)
        p, normal = src[sel], src_normals[sel]
        source_nb = src_tree.query_ball_point(p, radius)
        _, nearest = surf_tree.query(p)
        candidate = surf[nearest]
        candidate_nb = surf_tree.query_ball_point(candidate, radius)
        hs, hc = np.empty(len(sel)), np.empty(len(sel))
        for i in range(len(sel)):
            hs[i] = normal[i] @ (p[i] - src[source_nb[i]].mean(0))
            hc[i] = normal[i] @ (candidate[i] - surf[candidate_nb[i]].mean(0))
        sample_class = fclass[sample_faces[nearest]]
        full_rs = float(np.sqrt(np.mean(hs ** 2))) if len(hs) else 0.0
        full_rc = float(np.sqrt(np.mean(hc ** 2))) if len(hc) else 0.0
        full_corr = float(np.corrcoef(hs, hc)[0, 1]) if full_rs > 0 and full_rc > 0 else 0.0
        classes = {}
        for cls in CLASSES:
            take = sample_class == cls
            n = int(take.sum())
            if n < 3:
                classes[cls] = {"n": n, "corr": None, "source_rms_mm": None,
                                "candidate_rms_mm": None, "rms_ratio": None,
                                "correlation_loss_weight": None}
                continue
            rs = float(np.sqrt(np.mean(hs[take] ** 2)))
            rc = float(np.sqrt(np.mean(hc[take] ** 2)))
            corr = float(np.corrcoef(hs[take], hc[take])[0, 1]) if rs > 0 and rc > 0 else 0.0
            classes[cls] = {"n": n, "corr": round(corr, 6),
                            "source_rms_mm": round(rs * 1000, 6),
                            "candidate_rms_mm": round(rc * 1000, 6),
                            "rms_ratio": round(rc / rs, 6) if rs else None,
                            "correlation_loss_weight": round(n * max(0.0, 1.0 - corr), 6)}
        losses = {k: (v["correlation_loss_weight"] or 0.0) for k, v in classes.items()}
        total_loss = sum(losses.values())
        non_interior = losses["authored"] + losses["derived_boundary_2"]
        interior_corr = classes["derived_interior"]["corr"]
        threshold_loss = threshold_loss_attribution(full_corr, interior_corr or 0.0, thresholds[name])
        out[name] = {"classes": classes,
                     "all_samples": {"n": int(len(sel)), "corr": round(full_corr, 6),
                                     "source_rms_mm": round(full_rs * 1000, 6),
                                     "candidate_rms_mm": round(full_rc * 1000, 6),
                                     "rms_ratio": round(full_rc / full_rs, 6) if full_rs else None},
                     "correlation_loss_definition": "n * max(0, 1 - Pearson correlation)",
                     "authored_or_boundary_correlation_loss_share": round(non_interior / total_loss, 6) if total_loss else None,
                     "frozen_threshold": thresholds[name],
                     "threshold_failure_attribution": {k: (round(float(v), 6) if v is not None else None)
                                                       for k, v in threshold_loss.items()}}
    return out

