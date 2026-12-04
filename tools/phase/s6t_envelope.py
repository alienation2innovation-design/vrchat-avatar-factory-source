"""Cloth envelope proposals with a continuous displacement and local integrity.

Body samples propose wall/thickness compression. The complete vector field is
interpolated per connected cloth surface; a monotone scalar alone cannot prevent
tearing when adjacent vertices select different body normals. Cloth below the
first knot remains fixed. A failed integrity check refuses the operation.
Neither interpolation nor this local check proves fit, global intersections,
layer ordering or appearance: the independent final-candidate gates still apply.
"""
from __future__ import annotations

import numpy as np


def _grid_dims(coord, padding):
    import math
    if not np.isfinite(coord).all() or np.max(coord) > 2_000_000_000:
        raise ValueError("envelope field exceeds bounded grid capacity")
    dims = np.floor(coord.max(0)).astype(np.int64) + padding
    if math.prod(int(x) for x in dims) > 8_000_000:
        raise ValueError("envelope field exceeds bounded grid capacity")
    return dims


def continuous_displacement(P, delta, cell=.01):
    """Interpolate the complete vector field in cloth coordinates.

    Smoothing only a scalar at body voxels still multiplies it by a jumping
    nearest-body normal. Splat all three displacement components with linear
    weights, normalize over occupied cells, then sample them trilinearly.
    A common translation is reproduced exactly, including at grid edges.
    Call separately for disconnected cloth components; never join their fields.
    """
    from scipy import ndimage as ndi
    from itertools import product
    P, delta = np.asarray(P, float), np.asarray(delta, float)
    if P.shape != delta.shape or not np.isfinite(P).all() or not np.isfinite(delta).all() or not np.isfinite(cell) or cell <= 0:
        raise ValueError("finite matching points/displacements and positive cell required")
    if not len(P):
        return delta.copy()
    lo = np.floor(P.min(0) / cell) * cell - 3 * cell
    coord = (P - lo) / cell
    dims = _grid_dims(coord, 5)
    base = np.floor(coord).astype(int)
    frac = coord - base
    density = np.zeros(tuple(dims))
    field = np.zeros((*dims, 3))
    for offset in product((0, 1), repeat=3):
        offset = np.asarray(offset)
        idx = tuple((base + offset).T)
        weight = np.prod(np.where(offset, frac, 1 - frac), axis=1)
        np.add.at(density, idx, weight)
        for k in range(3):
            np.add.at(field[..., k], idx, weight * delta[:, k])
    density = ndi.gaussian_filter(density, 1.0)
    denominator = ndi.map_coordinates(density, coord.T, order=1)
    out = np.empty_like(delta)
    for k in range(3):
        numerator = ndi.gaussian_filter(field[..., k], 1.0)
        out[:, k] = ndi.map_coordinates(numerator, coord.T, order=1) / np.maximum(denominator, 1e-30)
    return out


def cap_height(z, knots):
    kz = np.array([k[0] for k in knots], float)
    ke = np.array([k[1] for k in knots], float)
    t = np.clip(np.interp(z, kz, np.linspace(0.0, 1.0, len(kz))), 0.0, 1.0)      # piecewise-linear parameter, then smoothstep inside each span
    out = np.empty_like(z, dtype=float)
    idx = np.clip(np.searchsorted(kz, z, side="right") - 1, 0, len(kz) - 2)
    u = np.clip((z - kz[idx]) / np.maximum(kz[idx + 1] - kz[idx], 1e-9), 0.0, 1.0)
    u = u * u * (3 - 2 * u)
    out = ke[idx] + (ke[idx + 1] - ke[idx]) * u
    return np.where(z <= kz[0], np.inf, np.where(z >= kz[-1], ke[-1], out))


def cap_outer_standoff(P, bo, knots, cell=0.01, passes=1, layer_cap=None, faces=None, floor_m=None, integrity_kwargs=None, field_cell=None):
    """Apply the whole wall/cap mapping independently per connected surface.

    Full-vector interpolation removes nearest-sample jumps. A local integrity
    refusal stops an incompatible mapping; it never relaxes downstream fit
    or visual requirements. Disconnected layers cannot drive each other's wall.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from tools.phase.deformation_integrity import checked_faces
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[1] != 3 or not np.isfinite(P).all():
        raise ValueError("finite Nx3 cloth coordinates required")
    faces = checked_faces(faces, len(P))
    if not np.isfinite(cell) or cell <= 0 or not isinstance(passes, int) or passes < 1:
        raise ValueError("positive finite cell and pass count required")
    used, inverse = np.unique(faces.ravel(), return_inverse=True)
    compact = inverse.reshape(-1, 3)
    e = np.vstack([compact[:, [0, 1]], compact[:, [1, 2]], compact[:, [2, 0]]])
    graph = coo_matrix((np.ones(len(e), np.uint8), (e[:, 0], e[:, 1])), shape=(len(used), len(used))).tocsr()
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return _cap_component(P, bo, knots, cell, passes, layer_cap, faces, floor_m, integrity_kwargs, field_cell)
    result = P.copy()
    reports = []
    face_labels = labels[compact[:, 0]]
    for label in range(count):
        own_faces = faces[face_labels == label]
        own, remap = np.unique(own_faces.ravel(), return_inverse=True)
        result[own], report = _cap_component(P[own], bo, knots, cell, passes, layer_cap, remap.reshape(-1, 3), floor_m, integrity_kwargs, field_cell)
        reports.append(report)
    info = {"knots": [list(map(float, k)) for k in knots], "cell_m": cell, "components": reports,
            "mapping": "component-local continuous displacement field", "max_shift_mm": max(r["max_shift_mm"] for r in reports),
            "moved_vertices": sum(r["moved_vertices"] for r in reports), "acceptance": "UNVERIFIED: independent fit and appearance checks required"}
    if layer_cap:
        info["layer_cap"] = dict(zip(("T0_m", "z0", "z1"), layer_cap))
    return result, info


def _cap_component(P, bo, knots, cell, passes, layer_cap, faces, floor_m=None, integrity_kwargs=None, field_cell=None):
    """WALL-BASED cap.  The compression is computed from the WALL's standoff (the minimum standoff of the garment over each 1 cm patch of the body, min-filtered over 3x3x3 patches: the innermost layer) and the same
    displacement along the body normal is applied to every layer over that patch (the additive law of the profile fit): a flap or a relief panel keeps its own thickness above the wall instead of being squeezed onto it
    (the first f3 candidate compressed each vertex on its own and the silver-trim panels came out as torn, z-fighting shards)."""
    from scipy import ndimage as ndi
    P = np.asarray(P, float).copy()
    if faces is None:
        raise ValueError("envelope deformation needs cloth faces for component ownership and integrity")
    original = P.copy()
    used, inverse = np.unique(np.asarray(faces).ravel(), return_inverse=True)
    faces = inverse.reshape(-1, 3)
    if not len(used):
        raise ValueError("envelope deformation needs nonempty retained faces")
    P = P[used]
    from tools.phase.deformation_integrity import require_intact
    info = {"knots": [list(map(float, k)) for k in knots], "cell_m": cell}
    initial = P.copy()
    if floor_m is not None:
        # Anchor every pass to the same input sample planes. Re-selecting a
        # sample after interpolation reintroduces a discontinuous lift field.
        _, floor_indices = bo.tree.query(initial)
        floor_samples, floor_normals = bo.S[floor_indices], bo.N[floor_indices]
        floor_initial = ((initial - floor_samples) * floor_normals).sum(1)
        floor_target = np.minimum(floor_initial, floor_m)
    for _ in range(passes):
        before = P.copy()
        _, i = bo.tree.query(P)
        S, N = bo.S[i], bo.N[i]
        sd = ((P - S) * N).sum(1)
        lo = S.min(0) - 2 * cell
        coord = (S - lo) / cell
        dims = _grid_dims(coord, 3)
        ijk = np.floor(coord).astype(int)
        flat = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        wall = np.full(int(np.prod(dims)), np.inf)
        np.minimum.at(wall, flat, sd)
        wall = ndi.minimum_filter(wall.reshape(dims), size=3)
        zc = lo[2] + (np.arange(dims[2]) + 0.5) * cell
        E = cap_height(np.broadcast_to(zc, tuple(dims)).ravel(), knots).reshape(dims)
        fin = np.isfinite(wall) & np.isfinite(E)
        Ef = np.where(fin, E, 1.0)
        wf = np.where(fin, wall, 0.0)
        comp = np.where(wf > 0.7 * Ef, Ef * (0.7 + 0.3 * np.tanh((wf - 0.7 * Ef) / (0.3 * Ef))), wf)
        delta = np.where(fin, comp - wf, 0.0)
        wgt = ndi.gaussian_filter(fin.astype(float), 1.0)
        delta = ndi.gaussian_filter(delta, 1.0) / np.maximum(wgt, 1e-6) * fin                  # smooth the field over occupied patches only
        d = ndi.map_coordinates(delta, [ijk[:, 0], ijk[:, 1], ijk[:, 2]], order=0)
        P += d[:, None] * N
        if layer_cap:                                              # LAYER thickness above the wall: relief up to ~T0 is kept 1:1, a hanging flap/fold thicker than that is compressed (T0*tanh(t/T0), monotone: layer order is kept)
            T0, z0, z1 = layer_cap                                 # (the sheet shows the silver-trim panels as flat printed relief; left as thick layers they stood 20-30 mm off the hip as hanging flaps)
            wall_post = np.where(fin, wall + delta, 0.0)           # wall standoff after the shift, per patch
            wp = ndi.map_coordinates(wall_post, [ijk[:, 0], ijk[:, 1], ijk[:, 2]], order=0)
            sd1 = sd + d
            t = np.maximum(sd1 - wp, 0.0)
            wz = np.clip((P[:, 2] - z0) / max(z1 - z0, 1e-9), 0.0, 1.0)
            wz = wz * wz * (3 - 2 * wz)
            t2 = t + wz * (T0 * np.tanh(t / T0) - t)
            P += (t2 - t)[:, None] * N
            info["layer_cap"] = {"T0_m": T0, "z0": z0, "z1": z1, "layers_compressed": int(((t - t2) > 1e-4).sum()), "max_compress_mm": float((t - t2).max() * 1000.0)}
        proposal = P - before
        if floor_m is not None:
            # This constrains the input sample plane, not exact body clearance.
            plane_before = ((before - floor_samples) * floor_normals).sum(1)
            pn = (proposal * floor_normals).sum(1)
            proposal += np.maximum(0.0, floor_target - plane_before - pn)[:, None] * floor_normals
        weight = np.clip((before[:, 2] - knots[0][0]) / cell, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        P = before + weight[:, None] * continuous_displacement(before, proposal, field_cell or cell)
        if floor_m is not None:
            # Interpolation can borrow an inward displacement from a neighbour.
            # Project against the anchored plane, never a new nearest sample.
            plane_after = ((P - floor_samples) * floor_normals).sum(1)
            lift = np.maximum(0.0, floor_target - plane_after)
            P += lift[:, None] * floor_normals
            plane_final = ((P - floor_samples) * floor_normals).sum(1)
            _, fresh_indices = bo.tree.query(P)
            fresh_sd = ((P - bo.S[fresh_indices]) * bo.N[fresh_indices]).sum(1)
            fresh_residual = np.maximum(0.0, floor_target - fresh_sd) * 1000.0
            info["floor_m"] = floor_m
            info["floor_projection"] = {
                "guarantee": "INPUT_PLANE_DIRECTIONAL_NON_WORSENING",
                "surface_clearance": "UNVERIFIED",
                "input_plane_residual_max_mm": float(np.maximum(0.0, floor_target - plane_final).max() * 1000.0),
                "fresh_sample_residual_max_mm": float(fresh_residual.max()),
                "fresh_sample_residual_over_0p1mm": int((fresh_residual > .1).sum()),
                "fresh_sample_residual_over_0p5mm": int((fresh_residual > .5).sum()),
            }
        if integrity_kwargs is not None or floor_m is None:               # a bounded cap (floor_m) with no integrity_kwargs leaves the check to the caller, which judges the faces it keeps (s6t_run.scoped_faces)
            info["integrity"] = require_intact(before, P, faces, stage="envelope", **(integrity_kwargs or {}))
        info["mapping"] = "component-local continuous displacement field"
        info["proposal_residual_max_mm"] = float(np.linalg.norm(P - before - proposal, axis=1).max() * 1000)
    move = np.linalg.norm(P - initial, axis=1)
    info["moved_vertices"] = int((move > 1e-4).sum())
    info["max_shift_mm"] = float(move.max() * 1000.0)
    info["acceptance"] = "UNVERIFIED: smoothing is not proof of clearance, envelope, fidelity or appearance"
    original[used] = P
    return original, info
