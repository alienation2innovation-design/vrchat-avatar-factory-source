"""Assemble the authored face body (exterior + socket) and the eyeballs on the reviewed interface mesh.  Host side, deterministic."""
from __future__ import annotations

import json

import numpy as np

from factory.dcc import relay_eye_author as A
from factory.dcc import relay_eye_topology as TP
from factory.dcc.relay_eye_author_cut import cut_triangles

OWNER = dict(budget=0, patch=1, collar=2, shell=3)


class State:
    """Growing face-body arrays.  owner: 0 budget, 1 patch, 2 collar, 3 shell.  side: -1 none, else side index."""

    def __init__(self, iface):
        self.P = iface["P"].copy()
        self.N = iface["N"].copy()
        self.UV = iface["uv"].copy()
        self.owner = iface["owner"].astype(np.int8).copy()
        nb = len(self.P)
        self.side = np.full(nb, -1, np.int8)
        self.w_u = np.zeros(nb)
        self.w_l = np.zeros(nb)
        self.m_u = np.zeros(nb)
        self.m_l = np.zeros(nb)
        self.sig = np.zeros(nb)
        self.dcyl = np.zeros((nb, 3))           # cylindrical displacement (x, rho, phi) at full closure of every moving exterior vertex
        self.dsm = np.zeros((nb, 3))            # its smooth part (margin vertices only; equal to dcyl elsewhere)
        self.link = np.full(nb, -1, np.int64)
        self.link_w = np.zeros(nb)
        self.link_c = np.zeros(nb)
        self.budget_tris = np.vstack([iface["tb"], iface["tc"]])
        self.patch_tris = iface["tp"].copy()
        self.collar_tris = np.zeros((0, 3), np.int64)
        self.shell_tris = np.zeros((0, 3), np.int64)
        self.n_interface = nb
        self.cap_tri_count = len(iface["tc"])

    def append(self, P, N, UV, owner, side=-1, w_u=0.0, w_l=0.0, m_u=0.0, m_l=0.0, link=-1, link_w=0.0, link_c=0.0, sig=0.0):
        n = len(P)
        i0 = len(self.P)
        self.P = np.vstack([self.P, P])
        self.N = np.vstack([self.N, N])
        self.UV = np.vstack([self.UV, UV])
        self.owner = np.concatenate([self.owner, np.full(n, owner, np.int8)])
        self.side = np.concatenate([self.side, np.full(n, side, np.int8)])
        self.w_u = np.concatenate([self.w_u, np.broadcast_to(np.asarray(w_u, float), (n,)).copy()])
        self.w_l = np.concatenate([self.w_l, np.broadcast_to(np.asarray(w_l, float), (n,)).copy()])
        self.m_u = np.concatenate([self.m_u, np.broadcast_to(np.asarray(m_u, float), (n,)).copy()])
        self.m_l = np.concatenate([self.m_l, np.broadcast_to(np.asarray(m_l, float), (n,)).copy()])
        self.sig = np.concatenate([self.sig, np.broadcast_to(np.asarray(sig, float), (n,)).copy()])
        self.dcyl = np.vstack([self.dcyl, np.zeros((n, 3))])
        self.dsm = np.vstack([self.dsm, np.zeros((n, 3))])
        self.link = np.concatenate([self.link, np.broadcast_to(np.asarray(link, np.int64), (n,)).copy()])
        self.link_w = np.concatenate([self.link_w, np.broadcast_to(np.asarray(link_w, float), (n,)).copy()])
        self.link_c = np.concatenate([self.link_c, np.broadcast_to(np.asarray(link_c, float), (n,)).copy()])
        return i0


def _loop_after_cut(patch_tris, loop0):
    """The opening loop (CCW order) after the cut inserted vertices on its edges."""
    cnt = {}
    for t in patch_tris:
        for i in range(3):
            a, b = int(t[i]), int(t[(i + 1) % 3])
            cnt.setdefault((min(a, b), max(a, b)), []).append((a, b))
    nxt = {}
    for v in cnt.values():
        if len(v) == 1:
            a, b = v[0]
            nxt[b] = a
    loop = [int(loop0[0])]
    while True:
        v = nxt[loop[-1]]
        if v == loop[0]:
            break
        loop.append(v)
        A.need(len(loop) < 10 * len(loop0), "opening loop walk did not close")
    return np.array(loop)


def vertex_normals_at(P, tris, idx):
    acc = {int(i): np.zeros(3) for i in idx}
    for t in tris:
        for k in range(3):
            v = int(t[k])
            if v in acc:
                acc[v] += np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
    out = np.array([acc[int(i)] for i in idx])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def author_side(S, side_index, side, iface, world, params, rules=A.RULES, authored=True):
    """Mutates `S`; returns the per-side record (frame, sphere, loop, weights summary, collar / shell index ranges, texture panel, ...)."""
    P0 = S.P
    opening = iface["openings"][side]
    loop0 = np.array(opening["mesh_vertex_indices"], np.int64)
    hint = np.array(params["eyes"][side]["axis"], float)
    o, a, u, n = A.eye_frame(P0, loop0, hint, S.patch_tris)
    E = np.stack([a, u, n])
    if not authored:
        # a side that is not being authored is SKIPPED ENTIRELY: no aperture smoothing, band cut, weights, collar, back shell or eyeball, and `S` is not touched.  Only the
        # (read-only) opening frame is returned so a region packet can keep the unauthored side's neighbourhood OUT of its window.
        return dict(side=side, side_index=side_index, o=o, E=E, skipped=True)
    ap_round = None
    if rules.get("eye_method") == "procedural" and authored:
        # authored aperture: smooth outline with rounded canthi (the reviewed opening is angular and jagged); the surface and uv around it follow
        ap_round = A.smooth_aperture(S.P, S.UV, loop0, o, E, S.patch_tris, S.owner == 1, rules)
        P0 = S.P
    # exterior vertices around the eye (front facing, within 25 mm) -> sphere
    T_all = np.vstack([S.budget_tris, S.patch_tris])
    cen = P0[T_all].mean(1)
    near = np.flatnonzero(np.linalg.norm(cen - o, axis=1) < 0.025)
    nf = np.cross(P0[T_all[near, 1]] - P0[T_all[near, 0]], P0[T_all[near, 2]] - P0[T_all[near, 0]])
    nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-30)
    lid_vertices = P0[np.unique(T_all[near[nf @ n > 0.3]])]
    sph = A.solve_sphere(o, E, P0[loop0], lid_vertices, rules)
    c, R = sph["centre"], sph["radius"]
    xy_all = ((S.P - o) @ E.T)[:, :2]
    # ---- cut the patch along the black band boundary
    ov = iface["overlay"]["eyes"][side]
    band = np.array(ov["regions"]["upper_lid"][0])
    brow = [((np.array(p) - o) @ E.T)[:, :2] for p in ov["regions"]["eyebrow"]]
    bxy = ((band - o) @ E.T)[:, :2]
    if ap_round is not None:
        bxy = bxy + ap_round["chart_delta"](bxy)                   # the band polygon follows the surface it was drawn on
    prov = opening["curve_provenance"]
    up = sorted((p[1], k) for k, p in enumerate(prov) if p[0] == "aperture_upper")
    lo = sorted((p[1], k) for k, p in enumerate(prov) if p[0] == "lower_lid")
    # the two margins as ORDERED chains canthus -> canthus along the outline (never sorted by x: a rounded canthus turns back in x), from the cyclic loop order
    xl0 = ((S.P[loop0] - o) @ E.T)[:, 0]
    i_a, i_b = int(np.argmin(xl0)), int(np.argmax(xl0))
    n0_ = len(loop0)
    arc1 = [(i_a + k) % n0_ for k in range((i_b - i_a) % n0_ + 1)]
    arc2 = [(i_a - k) % n0_ for k in range((i_a - i_b) % n0_ + 1)]            # also canthus A -> canthus B, the other way round
    y0 = ((S.P[loop0] - o) @ E.T)[:, 1]
    up_arc, lo_arc = (arc1, arc2) if y0[arc1].mean() > y0[arc2].mean() else (arc2, arc1)
    upper_ids = np.asarray([loop0[k] for k in up_arc])
    lower_ids = np.asarray([loop0[k] for k in lo_arc])
    upper_chain = ((S.P[upper_ids] - o) @ E.T)[:, :2]
    lower_chain = ((S.P[lower_ids] - o) @ E.T)[:, :2]
    reg = A.build_band_region(bxy, upper_chain, rules["band_snap_mm"] / 1000.0)
    n_new = 0
    cut_tris = 0
    for _pass in range(1):
        res = cut_triangles(S.P, S.N, S.UV, S.patch_tris, xy_all, [reg["cut_path"]])
        n_new += len(res["P"]) - len(S.P)
        cut_tris += res["cut_triangles"]
        S.append(res["P"][len(S.P):], res["N"][len(S.N):], res["UV"][len(S.UV):], OWNER["patch"], side_index)
        S.patch_tris = res["tris"]
        xy_all = np.vstack([xy_all, res["xy"][len(xy_all):]])
        if res["new_vertices"] == 0:
            break
    res = dict(res, cut_triangles=cut_tris)
    loop = _loop_after_cut(S.patch_tris, loop0)
    # roles of loop vertices (by nearest original chain)
    lxy = ((S.P[loop] - o) @ E.T)[:, :2]
    du, _, _ = A._dist_to_polyline(lxy, upper_chain)
    dl, _, _ = A._dist_to_polyline(lxy, lower_chain)
    loop_upper = du <= dl
    # ---- weights of the exterior (patch-owned) vertices of this eye
    pv = np.flatnonzero((S.owner == 1) & (np.linalg.norm(S.P - o, axis=1) < 0.05) & (S.side != 1 - side_index))
    wts = A.vertex_weights(xy_all[pv], reg["region"], upper_chain, lower_chain, brow, reg["gamma"], rules)
    S.w_u[pv] = wts["w_u"]
    S.w_l[pv] = wts["w_l"]
    S.m_u[pv] = wts["m_u"]
    S.m_l[pv] = wts["m_l"]
    S.side[pv[(wts["w_u"] > 0) | (wts["w_l"] > 0)]] = side_index
    # closing displacement field: the margin vertices (the opening loop) land exactly on the closed seam (arc-length correspondence); every other moving
    # exterior vertex of the lid follows the harmonic extension of the margin displacement over the mesh, zero outside the lid region
    closure = A.column_functions(E, c, S.P[upper_ids], S.P[lower_ids], R, rules)
    d_ex, d_sm = A.margin_displacements(closure, S.P[loop], loop_upper, c, E, rules)
    S.dcyl[loop] = d_ex
    S.dsm[loop] = d_sm
    is_loop = np.zeros(len(S.P), bool)
    is_loop[loop] = True
    for k, wk in (("u", S.w_u), ("l", S.w_l)):
        xs_ = (S.P - c) @ E.T
        ext = 0.0 if ap_round is None else float(ap_round["tip_move_m"])        # the authored aperture pulled the canthus tips inwards by at most this: the painted wing it uncovered moves with its lid
        inside = (xs_[:, 0] >= ((closure["nodes_" + k] - c) @ E.T)[:, 0].min() - ext) & (xs_[:, 0] <= ((closure["nodes_" + k] - c) @ E.T)[:, 0].max() + ext)
        free = (S.owner == 1) & (S.side == side_index) & (wk > 0) & ~is_loop & inside     # beyond the canthi (the painted wings) nothing moves
        if not free.any():
            continue
        fixed = np.zeros((len(S.P), 3))
        lid_margin = loop[loop_upper] if k == "u" else loop[~loop_upper]
        fixed[lid_margin] = S.dcyl[lid_margin]
        stiff = (S.owner == 1) & (wk >= 1.0 - 1e-9)
        field = A.harmonic_extension(S.P, S.patch_tris, free, fixed, stiff_mask=stiff, stiffness=rules["field_band_stiffness"])
        S.dcyl[free] = field[free]
    # a vertex the band cut ADDED on an edge or inside a triangle takes the displacement its parent triangle's field gives it there (affine interpolation of the parents), so the cut
    # slivers deform exactly like their parent triangles: the harmonic solve on the cut mesh alone turned the nearly degenerate cut triangles along the band boundary into
    # inversions at Blink 37 % / 75 % (the two inverted triangles of 610ff75a)
    n_old = len(S.P) - len(res["vertex_parents"])
    for j, par in enumerate(res["vertex_parents"]):
        v = n_old + j
        if par is None or is_loop[v]:
            continue
        ids, w = par
        S.dcyl[v] = sum(wk * S.dcyl[i] for i, wk in zip(ids, w))
    mvd = (S.dcyl != 0).any(1)
    S.dsm[mvd & ~is_loop] = S.dcyl[mvd & ~is_loop]
    # ---- socket: collar + back shell
    lnorm = vertex_normals_at(S.P, S.patch_tris, loop)
    rings, S_ring, Rs = A.build_collar(S.P[loop], lnorm, o, E, c, R, rules)
    nr1, nl = rings.shape[0], rings.shape[1]
    ring_w = np.clip(1 - (np.arange(nr1) - 1) / max(nr1 - 2, 1), 0.0, 1.0)      # the first two rings (the lid margin's thickness) move rigidly with the margin, then LINEAR decay to the shell
    base = len(S.P)
    # collar vertices: ring-major; UV from the eye texture chart (set later); normals toward c
    cpos = rings.reshape(-1, 3)
    cnrm = c - cpos
    cnrm /= np.maximum(np.linalg.norm(cnrm, axis=1, keepdims=True), 1e-30)
    # collar motion: every collar vertex follows the DISPLACEMENT of the exterior loop vertex of its column, scaled by the ring weight (1 at the margin
    # ring, 0 at the shell ring).  Neighbouring collar vertices then deform exactly like the margin they hang from, so the collar cannot tear or fold
    # at the canthus pocket.  The pose clamps every collar vertex outside the shell sphere.
    rw = np.repeat(ring_w, nl)
    if rules.get("collar_weight_by_arclength", 0.0):
        # the translation of a margin vertex decays in proportion to the distance along ITS OWN collar path, so the relative shift between two rings is
        # the same fraction of the ring spacing everywhere: a strip can neither fold back nor be stretched more than the path as a whole
        dist = np.linalg.norm(rings - rings[0][None], axis=2)
        frac = np.clip(dist / np.maximum(dist[-1][None], 1e-12), 0.0, 1.0)
        rw = (1.0 - frac).reshape(-1)
    link = np.tile(loop, nr1)
    prof = np.array(rules["collar_conform_profile"], float)
    lc = np.repeat(np.concatenate([prof, np.zeros(max(nr1 - len(prof), 0))])[:nr1], nl)
    S.append(cpos, cnrm, np.zeros((len(cpos), 2)), OWNER["collar"], side_index, 0.0, 0.0, 0.0, 0.0, link, rw, lc)
    ctri = A.collar_triangles(nr1, nl, base, True)
    S.collar_tris = np.vstack([S.collar_tris, ctri])
    spos, stri, order = A.build_back_shell(S_ring, c, E, Rs, rules["back_shell_spacing_mm"] / 1000.0)
    sbase = S.append(spos, c - spos, np.zeros((len(spos), 2)), OWNER["shell"], side_index)
    S.N[sbase:sbase + len(spos)] /= np.maximum(np.linalg.norm(S.N[sbase:sbase + len(spos)], axis=1, keepdims=True), 1e-30)
    S.shell_tris = np.vstack([S.shell_tris, stri + sbase])
    # shell ring vertices coincide with the collar's last ring: ring_ccw[i] = S_ring[order[i]]
    # ---- eyeball mesh (own object, vertices relative to the pivot)
    uvs, fs = A.icosphere(rules["sphere_subdivisions"])
    eye_pos = R * uvs
    record = dict(side=side, side_index=side_index, o=o, E=E, centre=c, radius=R, shell_radius=Rs, sphere=sph, loop=loop, loop_upper=loop_upper, upper_ids=upper_ids,
                  lower_ids=lower_ids, upper_chain_xy=upper_chain, lower_chain_xy=lower_chain, band=reg, collar_base=base, collar_shape=(nr1, nl),
                  shell_base=sbase, shell_n=len(spos), ring_w=ring_w, eye_vertices=eye_pos, eye_faces=fs, cut=dict(new_vertices=n_new, cut_triangles=res["cut_triangles"]),
                  weights=dict(band_vertices=int(wts["in_band_region"].sum()), moving_upper=int((wts["w_u"] > 0).sum()), moving_lower=int((wts["w_l"] > 0).sum())),
                  eyebrow_polys=brow, hole_polygon_xy=lxy, band_polygon_xy=bxy, aperture_rounding=(None if ap_round is None else {k_: v_ for k_, v_ in ap_round.items() if k_ not in ('delta', 'chart_delta')}), aperture_moved=(np.flatnonzero(np.linalg.norm(ap_round['delta'], axis=1) > 0) if ap_round is not None else np.zeros(0, np.int64)))
    return record
