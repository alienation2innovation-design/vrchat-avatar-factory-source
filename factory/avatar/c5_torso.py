"""BASE-v1 torso-back-pelvis package builder (pure numpy/scipy; the Blender writer only assembles and saves what this returns).

Source authority is resolved at launch from the latest durable Gary visual
approval: only its EXPOSED-SKIN surface (chest, abdomen, back, arms, neck,
found by sampling the source base-colour texture) is a shape target.
Where the source is covered by vest, sash or trousers it is NOT a body surface, so the covered part of the package (sides, pelvis, buttocks, hidden body) is authored: the retargeted template surface carries the
displacement of the neighbouring skin by harmonic extension.  The template (BEERUZ_BODY_A) supplies loops/topology; nkK1, t1-t3 and the c5 reference are never read here.

Outgoing interfaces (closed planar rings): neck-torso, shoulder-left/right, hip-left/right, tail-root.  Everything is measured by functions below, not asserted.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import c5_body as B

ARM_BONES = ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
LEG_BONES = ("UpperLeg", "LowerLeg", "Foot", "Toe")


def skin_mask(C):
    """Purple body texels across the old and current bound Meshy sources.

    The superseded source used a much darker purple, while the approved body is
    Beerus-bright.  A maximum-blue ceiling therefore was source identity hidden
    inside a colour heuristic.  Purple separation from green plus conservative
    lower bounds keeps both skin ranges and rejects black shorts and gold trim.
    Production derivation additionally records the exact classifier in its
    hash-bound contract.
    """
    C = np.asarray(C, int)
    r, g, b = C[:, 0], C[:, 1], C[:, 2]
    return (b - g >= 18) & (r - g >= 12) & (r >= 55) & (b >= 70)


def clean_skin(Fm, n_verts, mask, min_component=3000, erode_rings=3):
    """Exposed skin as clean patches: keep only large connected components of the colour mask (the dark chest harness leaves speckle) and erode by a few mesh rings so texture bleed at garment edges is not a target."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]])
    ok = mask[e[:, 0]] & mask[e[:, 1]]
    A = sp.coo_matrix((np.ones(ok.sum()), (e[ok, 0], e[ok, 1])), shape=(n_verts, n_verts)).tocsr()
    A = A + A.T
    nc, lab = connected_components(A, directed=False)
    size = np.bincount(lab[mask], minlength=nc)
    keep = mask & (size[lab] >= min_component)
    G = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts)).tocsr()
    G = G + G.T
    for _ in range(erode_rings):
        bad = G @ (~keep).astype(float) > 0
        keep = keep & ~bad
    return keep


def close_mask(Fm, n_verts, keep, rings=5):
    """Morphological closing over the mesh graph (dilate then erode `rings` rings): fills holes of the exposed-skin set that are small relative to the skin around them - the navel's dark pit is source skin that the colour mask loses."""
    import scipy.sparse as sp
    e = np.vstack([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]])
    G = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts)).tocsr()
    G = G + G.T
    k = keep.copy()
    for _ in range(rings):
        k = k | (G @ k.astype(float) > 0)
    for _ in range(rings):
        k = k & ~(G @ (~k).astype(float) > 0)
    return k | keep


MIDLINE_BOX = (1.064, 1.205, 0.10)      # z lo, z hi, |x| max: the central abdominal strip, where nothing but skin exists on the source's front (no garment, harness or belt) - the navel's dark pit and the shaded lower abdomen are skin the colour mask cannot see


def midline_skin_vertices(Vm, box=MIDLINE_BOX):
    """Master vertices of the front central abdominal strip, taken by GEOMETRY (they are exposed skin by the source's construction), so the navel and the lower abdomen are part of the relief source."""
    z0, z1, xm = box
    return np.where((Vm[:, 2] >= z0) & (Vm[:, 2] <= z1) & (np.abs(Vm[:, 0]) <= xm) & (Vm[:, 1] < 0.0))[0]


def vote_filter(P, mask, k=12, passes=2):
    """k-nearest majority vote over vertex positions removes speckle in the colour mask."""
    t = cKDTree(P)
    _, nn = t.query(P, k=k)
    m = mask.copy()
    for _ in range(passes):
        m = m[nn].mean(1) >= 0.5
    return m


def poly_normals_centroids(V, faces):
    C = np.array([V[f].mean(0) for f in faces])
    return C


def boundary_loops(faces):
    """Closed boundary loops of a face set.  Returns (loops as vertex lists, pinched flag)."""
    cnt = {}
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            cnt[(a, b)] = cnt.get((a, b), 0) + 1
    und = {}
    for (a, b) in cnt:
        if (b, a) not in cnt:
            und.setdefault(a, []).append(b)
    pinched = any(len(v) != 1 for v in und.values())
    loops, seen = [], set()
    for s in list(und):
        if s in seen:
            continue
        loop, cur = [s], s
        seen.add(s)
        while True:
            nxt = [n for n in und.get(cur, []) if n not in seen]
            if not nxt:
                break
            cur = nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    return loops, pinched


def fit_plane(P):
    c = P.mean(0)
    u, s, vt = np.linalg.svd(P - c)
    return c, vt[2]


def planar_dev_mm(P):
    c, n = fit_plane(P)
    return float(np.abs((P - c) @ n).max() * 1000.0)


def edge_stretch_max(V0, V, faces):
    """max over mesh edges of |edge now| / |edge in the retargeted-unwrapped mesh|, edges shorter than 1 mm at the start ignored."""
    mx = 0.0
    seen = set()
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (min(a, b), max(a, b))
            if k in seen:
                continue
            seen.add(k)
            l0 = np.linalg.norm(V0[a] - V0[b])
            if l0 > 1e-3:
                mx = max(mx, np.linalg.norm(V[a] - V[b]) / l0)
    return float(mx)


def edge_stretch_stats(V0, V, faces):
    seen, r = set(), []
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (min(a, b), max(a, b))
            if k in seen:
                continue
            seen.add(k)
            l0 = np.linalg.norm(V0[a] - V0[b])
            if l0 > 1e-3:
                r.append((np.linalg.norm(V[a] - V[b]) / l0, a, b))
    r.sort(reverse=True)
    arr = np.array([x[0] for x in r])
    return {"max": float(arr[0]), "p99": float(np.percentile(arr, 99)), "p999": float(np.percentile(arr, 99.9))}, [(round(x[0], 2), V[x[1]].round(3).tolist()) for x in r[:6]]


def surface_samples(V, faces, n=600000, seed=0):
    """Area-weighted uniform samples on the triangulated surface (so reverse distances are point-to-SURFACE, not point-to-vertex)."""
    tris = []
    for f in faces:
        for i in range(1, len(f) - 1):
            tris.append((f[0], f[i], f[i + 1]))
    T = np.array(tris)
    A = V[T[:, 0]]
    Bv = V[T[:, 1]]
    Cv = V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(Bv - A, Cv - A), axis=1)
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(T), n, p=area / area.sum())
    u, v = rng.rand(n), rng.rand(n)
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return A[idx] + (Bv[idx] - A[idx]) * u[:, None] + (Cv[idx] - A[idx]) * v[:, None], len(T)


# --------------------------------------------------------------------------- source loading
REG_OFFSET = np.array([0.0000499, 0.1310181, 0.9529894])   # HISTORICAL 54cde75e fixture frame only; production registration does not use it


def load_master(glb_path, *, legacy_frame=False):
    """Load source bytes in their axis-converted frame plus sampled base colour.

    Production applies the resolved generation's own plate-match registration
    afterward. ``legacy_frame`` exists solely to replay pre-authority fixtures.
    """
    import trimesh
    sc = trimesh.load(glb_path, force="scene", process=False)
    m = list(sc.geometry.values())[0]
    V = np.asarray(m.vertices, float)
    V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
    if legacy_frame:
        V = V + REG_OFFSET
    uv = np.asarray(m.visual.uv)
    im = np.asarray(m.visual.material.baseColorTexture.convert("RGB"))
    H, Wd = im.shape[:2]
    px = np.clip((uv[:, 0] * (Wd - 1)).round().astype(int), 0, Wd - 1)
    py = np.clip(((1 - uv[:, 1]) * (H - 1)).round().astype(int), 0, H - 1)
    return V, np.asarray(m.faces), im[py, px]


def torso_bone_segments(target):
    names = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "LeftShoulder", "RightShoulder")
    return {n: (np.array(target[n]["head"], float), np.array(target[n]["tail"], float)) for n in names}


def nearest_segment_owner(P, target):
    """Name of the nearest bone segment (torso set vs arms/legs/head/tail) for every point: separates master torso skin from arm skin."""
    segs = {}
    for n, b in target.items():
        if n in ("Root",) or not isinstance(b, dict) or "head" not in b:
            continue
        segs[n] = (np.array(b["head"], float), np.array(b["tail"], float))
    names = list(segs)
    D = np.empty((len(P), len(names)))
    for j, n in enumerate(names):
        a, b = segs[n]
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        D[:, j] = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
    return np.array(names)[D.argmin(1)]


TORSO_OWNERS = ("Hips", "Spine", "Chest", "UpperChest", "Neck")


def skin_targets(Vm, Cm, target, zlo=0.86, zhi=1.66, xmax=0.17, owners=TORSO_OWNERS, Fm=None, erode_rings=3, close_rings=0):
    """Master vertices that are CLEAN exposed skin (large connected colour-mask components, eroded) AND belong to the torso (not arm/leg/head/tail): the shape target.  Fixed for a given source, independent of any candidate."""
    m = vote_filter(Vm, skin_mask(Cm))
    if Fm is not None:
        m = clean_skin(Fm, len(Vm), m, erode_rings=erode_rings)
        if close_rings:
            m = close_mask(Fm, len(Vm), m, close_rings)
    zone = (Vm[:, 2] >= zlo) & (Vm[:, 2] <= zhi) & (np.abs(Vm[:, 0]) < xmax)
    idx = np.where(zone & m)[0]
    own = nearest_segment_owner(Vm[idx], target)
    idx = idx[np.isin(own, owners)]
    return idx, float(len(idx)) / max(1, int(zone.sum()))


def cloth_top_targets(Vm, Nm, Cm, Fm, zlo=1.33, zhi=1.60, xmax=0.27, offset=0.004, ntop=0.6):
    """Garment-aware SOFT targets for the shoulder girdle: thin cloth (not gold ornament) on upward-facing surfaces sits a few mm above the body, so its surface moved inward by `offset` is a usable shape target where the skin is
    covered (vest shoulder pads, trapezius).  Thick ornament (gold collar, necklace) is excluded by colour."""
    C = np.asarray(Cm, int)
    gold = (C[:, 0] > C[:, 2] + 25) & (C[:, 0] > C[:, 1] - 10)
    zone = (Vm[:, 2] >= zlo) & (Vm[:, 2] <= zhi) & (np.abs(Vm[:, 0]) < xmax) & (Nm[:, 2] > ntop) & ~gold & ~skin_mask(Cm)
    idx = np.where(zone)[0]
    return Vm[idx] - Nm[idx] * offset, Nm[idx]


def harmonic_wrap(V0, faces, tgt: B.Reference, pulled_fn, passes=40, alpha=0.6, lam=0.25, max_step=0.004, fill_iters=60, normal_dot=0.4, reverse=True, k_nn=8, reverse_w=0.5, stretch_clamp=(0.0, 0.0)):
    """Displacement-space wrap with (1) NORMAL-COMPATIBLE correspondences (the nearest source vertex whose normal agrees with the template vertex normal, so a thin stretched sheet cannot snap onto the opposite layer),
    (2) REVERSE pulls (every source skin vertex attracts the nearest template vertex, which is what the reverse-coverage metric measures and fills uncovered source skin), and (3) harmonic extension of the displacement
    into vertices with no source nearby (covered parts stay a smooth continuation of the skin)."""
    nb = B.adjacency(len(V0), faces)
    D = np.zeros_like(V0)
    pulled = np.zeros(len(V0), bool)
    E = sorted({(min(f[i], f[(i + 1) % len(f)]), max(f[i], f[(i + 1) % len(f)])) for f in faces for i in range(len(f))})
    E = np.array(E)
    l0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
    okE = l0 > 1e-3
    for it in range(passes):
        X = V0 + D
        N = B.vertex_normals(X, faces)
        dd, ii = tgt.tree.query(X, k=k_nn)
        agree = np.einsum("ijk,ik->ij", tgt.N[ii], N) > normal_dot
        first = agree.argmax(1)
        has = agree.any(1)
        sel = ii[np.arange(len(X)), first]
        d = dd[np.arange(len(X)), first]
        pulled = has & (d < pulled_fn(it))
        n = tgt.N[sel]
        P = X - n * np.einsum("ij,ij->i", X - tgt.V[sel], n)[:, None]
        step = (P - X) * alpha
        L = np.linalg.norm(step, axis=1, keepdims=True)
        step = step * np.minimum(1.0, max_step / np.maximum(L, 1e-12))
        D[pulled] += step[pulled]
        if reverse:
            tx = cKDTree(X)
            dr, ir = tx.query(tgt.V)
            ok = (dr < pulled_fn(it)) & (np.einsum("ij,ij->i", tgt.N, N[ir]) > normal_dot)
            acc = np.zeros_like(X)
            cnt = np.zeros(len(X))
            pull = tgt.V[ok] - X[ir[ok]]
            np.add.at(acc, ir[ok], pull)
            np.add.at(cnt, ir[ok], 1.0)
            m = cnt > 0
            rs = acc[m] / cnt[m, None] * reverse_w
            L2 = np.linalg.norm(rs, axis=1, keepdims=True)
            D[m] += rs * np.minimum(1.0, max_step / np.maximum(L2, 1e-12))
            pulled = pulled | m
        for _ in range(fill_iters if it == passes - 1 else 4):
            Dn = np.array([D[a].mean(0) if len(a) else D[i] for i, a in enumerate(nb)])
            D[~pulled] = Dn[~pulled]
            D[pulled] += (Dn - D)[pulled] * lam * (1.0 - it / passes)
        if stretch_clamp[1] > 0:           # edge-length constraint: no edge may leave [lo, hi] x its retargeted length, so a pull cannot stretch the template into a sheet
            lo, hi = stretch_clamp
            for _ in range(6):
                Xc = V0 + D
                d = Xc[E[:, 1]] - Xc[E[:, 0]]
                ln = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
                r = ln / np.maximum(l0, 1e-9)
                rc = np.clip(r, lo, hi)
                bad = okE & (rc != r)
                if not bad.any():
                    break
                corr = ((rc / r - 1.0)[:, None] * d * 0.5 * 0.7)[bad]
                acc = np.zeros_like(Xc)
                np.add.at(acc, E[bad, 0], -corr)
                np.add.at(acc, E[bad, 1], corr)
                cnt = np.zeros(len(Xc))
                np.add.at(cnt, E[bad, 0], 1.0)
                np.add.at(cnt, E[bad, 1], 1.0)
                m = cnt > 0
                D[m] += acc[m] / cnt[m, None]
    return V0 + D, pulled


# --------------------------------------------------------------------------- the package build
# Historical fixture values only. Production callers must supply the current
# source-bound measurements and are refused below when any is absent.
Z_TOP, Z_HIP, TAIL_HOLE_R = 1.26, 0.70, 0.030


def master_vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _dominant(bones, W):
    base = lambda b: b.split(".")[0].rstrip("123")
    return np.array([base(bones[i]) for i in np.argmax(W, axis=1)])


def _loop_class(P, loop, z_hip=Z_HIP):
    c = P[loop].mean(0)
    if c[2] < z_hip + 0.1:
        return "hip-left" if c[0] > 0 else "hip-right"
    return "upper-girdle"


def tail_root_face_mask(centroids, source_center, radius, depth=0.03):
    """Select the carrier's posterior surface at a source-bound tail landmark.

    The source centre's X/Z and radius define the interface location.  Its Y is
    on the source body, while the authored carrier has a different thickness;
    select the carrier's own posterior sheet inside that X/Z footprint instead
    of treating the source Y as a carrier-space cut plane.
    """
    centroids = np.asarray(centroids, float)
    source_center = np.asarray(source_center, float)
    radial = ((centroids[:, 0] - source_center[0]) ** 2 +
              (centroids[:, 2] - source_center[2]) ** 2 < float(radius) ** 2)
    if not radial.any():
        raise RuntimeError("source-bound tail footprint does not intersect the authored carrier")
    posterior_y = float(centroids[radial, 1].max())
    return radial & (centroids[:, 1] > posterior_y - float(depth)), posterior_y


def tail_socket_loft(vertices, faces, loop, *, y_plane, rings=4):
    """Author a smooth attachment socket from a curved body hole to a plane.

    The Meshy source contains the tail exterior but no hidden socket.  A single
    ruled strip made a flat flap with a hard crease.  Several smoothstep-spaced
    rings preserve the body-side tangent, ease into the planar component ring,
    and keep the final interface exact.
    """
    vertices = np.asarray(vertices, float)
    loop = list(map(int, loop))
    out_vertices = [p.copy() for p in vertices]
    out_faces = [list(map(int, f)) for f in faces]
    previous = loop
    base = vertices[loop]
    # Match the outgoing body-surface tangent at the hole.  Merely spacing
    # parallel rings with smoothstep still leaves the first strip pointing
    # along +Y and therefore preserves the original hard flap angle.
    axis = np.tile(np.array([0.0, 1.0, 0.0]), (len(loop), 1))
    loop_set = set(loop)
    neighbours = {v: [] for v in loop}
    for face in faces:
        touched = loop_set.intersection(face)
        if not touched:
            continue
        outside = [int(v) for v in face if int(v) not in loop_set]
        for v in touched:
            neighbours[int(v)].extend(outside)
    tangent = np.empty_like(base)
    for i, v in enumerate(loop):
        if neighbours[v]:
            # Existing faces leave the hole boundary toward these neighbours;
            # continuing in the opposite direction matches their tangent.
            tangent[i] = -(vertices[neighbours[v]].mean(axis=0) - vertices[v])
        else:
            tangent[i] = axis[i]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    chord = float(y_plane) - base[:, 1]
    m0 = tangent * np.maximum(np.abs(chord), 0.012)[:, None]
    m1 = axis * chord[:, None]
    target = base.copy()
    target[:, 1] = float(y_plane)
    for step in range(1, int(rings) + 1):
        t = step / float(rings)
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        row = h00 * base + h10 * m0 + h01 * target + h11 * m1
        current = list(range(len(out_vertices), len(out_vertices) + len(loop)))
        out_vertices.extend(row)
        for k in range(len(loop)):
            a, b = previous[k], previous[(k + 1) % len(loop)]
            qa, qb = current[k], current[(k + 1) % len(loop)]
            out_faces.append([b, a, qa, qb])
        previous = current
    return np.asarray(out_vertices, float), out_faces, previous


def _project_loop(P, loop, plane=None):
    pts = P[loop]
    c, n = plane if plane is not None else fit_plane(pts)
    P[loop] = pts - np.outer((pts - c) @ n, n)
    return c, n


def _remove_faces_in_sphere(P, faces, center, r):
    cen = np.array([P[f].mean(0) for f in faces])
    keep = np.linalg.norm(cen - center, axis=1) > r
    return [f for f, k in zip(faces, keep) if k]


def _reindex(P, faces, aux=None):
    used = np.unique(np.array([v for f in faces for v in f]))
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(len(used))
    return P[used], [[int(remap[v]) for v in f] for f in faces], (None if aux is None else aux[used])


def fold_arm_weights(W, bones):
    """Arm/hand/finger weights ride the SAME-SIDE shoulder bone for the torso retarget, so the arm-side boundary of the package is not dragged outward by the arm's transform (the sheet/flap defect of t1-t3, s1-s3)."""
    W = W.copy()
    base = lambda b: b.split(".")[0].rstrip("123")
    col = {b: i for i, b in enumerate(bones)}
    for j, b in enumerate(bones):
        if base(b) in ARM_BONES and ("." in b):
            side = b.split(".")[-1]
            tgt = col.get(f"Shoulder.{side}")
            if tgt is not None:
                W[:, tgt] += W[:, j]
                W[:, j] = 0.0
    return W


def section_points(X, faces, z):
    pts = []
    for f in faces:
        for i in range(len(f)):
            a, b = X[f[i]], X[f[(i + 1) % len(f)]]
            if (a[2] - z) * (b[2] - z) < 0:
                pts.append((a + (b - a) * ((z - a[2]) / (b[2] - a[2])))[:2])
    return np.array(pts)


def neck_plane_z(X, faces, z_lo=1.476, z_hi=1.58, perimeter_max=0.60, step=0.002):
    """Lowest plane z whose section is neck-sized: convex-hull perimeter of the section <= perimeter_max (foundation neck-torso perimeter 0.501 m, +20 %).  The hull is used because roughness lengthens a raw section and a
    fixed z cut runs through the trapezius, which is not the neck."""
    from scipy.spatial import ConvexHull
    for z in np.arange(z_lo, z_hi, step):
        pts = section_points(X, faces, z)
        if len(pts) >= 8 and ConvexHull(pts).area <= perimeter_max:
            return float(z)
    return float(z_hi)


def clamp_edges(X, V0, faces, lo=0.4, hi=2.0, iters=40, relax=0.35):
    """Final edge-length constraint on the finished surface: no edge outside [lo, hi] x its retargeted length (Jacobi correction, edges shorter than 1 mm at the start ignored)."""
    E = np.array(sorted({(min(f[i], f[(i + 1) % len(f)]), max(f[i], f[(i + 1) % len(f)])) for f in faces for i in range(len(f))}))
    l0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
    ok = l0 > 1e-3
    X = X.copy()
    for _ in range(iters):
        d = X[E[:, 1]] - X[E[:, 0]]
        ln = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        r = ln / np.maximum(l0, 1e-9)
        rc = np.clip(r, lo, hi)
        bad = ok & (np.abs(rc - r) > 1e-6)
        if not bad.any():
            break
        corr = ((rc / r - 1.0)[:, None] * d * 0.5 * relax * 2)[bad]
        acc = np.zeros_like(X)
        cnt = np.zeros(len(X))
        np.add.at(acc, E[bad, 0], -corr)
        np.add.at(acc, E[bad, 1], corr)
        np.add.at(cnt, E[bad, 0], 1.0)
        np.add.at(cnt, E[bad, 1], 1.0)
        m = cnt > 0
        X[m] += acc[m] / cnt[m, None]
    return X


def taubin(X, faces, iters=8, lam=0.4, mu=-0.42, fixed=None):
    """Shrink-free (Taubin) smoothing: removes wrap noise while keeping volume and muscle relief; `fixed` vertices (rings) do not move."""
    import scipy.sparse as sp
    n = len(X)
    r, c = [], []
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            r += [a, b]
            c += [b, a]
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    A = sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)) @ A
    X = X.copy()
    free = np.ones(n, bool) if fixed is None else ~fixed
    for _ in range(iters):
        for w in (lam, mu):
            X[free] += w * (A @ X - X)[free]
    return X


def weld_vertices(P, faces, tol=1e-7):
    """Merge coincident vertices (plane sections performed one after another can create the same point twice at a corner where two cuts meet) and drop faces that collapse; the welded mesh is what the topology gate sees."""
    key = np.round(P[:, :3] / tol).astype(np.int64)
    first, remap = {}, np.zeros(len(P), int)
    for i, k in enumerate(map(tuple, key)):
        remap[i] = first.setdefault(k, i)
    out = []
    for f in faces:
        g = []
        for v in f:
            v = int(remap[v])
            if not g or g[-1] != v:
                g.append(v)
        if len(g) > 1 and g[0] == g[-1]:
            g.pop()
        if len(g) >= 3 and len(set(g)) == len(g):
            out.append(g)
    return P, out


def bisect_plane(P, faces, c, n, keep="neg", eps=0.0005):
    """Snap-then-split section of a polygon mesh.

    Source vertices within 0.5 mm of the plane become the rim before any edge
    is split.  Only remaining strict crossings create a new vertex.  The
    discard-side faces disappear, so a sub-0.2 mm edge there cannot survive as
    a cut fragment.  Extra columns in ``P`` are interpolated but never snapped.
    """
    P = np.asarray(P, float).copy()
    n = np.asarray(n, float) / np.linalg.norm(n)
    c = np.asarray(c, float)
    sd = (P[:, :3] - c) @ n
    near = np.abs(sd) <= eps
    P[near, :3] -= sd[near, None] * n
    sd[near] = 0.0
    if keep == "pos":
        sd = -sd
    newP = [p for p in P]
    cache = {}

    def cross(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            t = sd[a] / (sd[a] - sd[b])
            q = P[a] + (P[b] - P[a]) * t
            newP.append(q)
            cache[k] = len(newP) - 1
        return cache[k]

    out, ring = [], set()
    for f in faces:
        s_ = [sd[v] for v in f]
        if all(x <= 0.0 for x in s_):
            out.append(list(f))
            continue
        if all(x > 0.0 for x in s_):
            continue
        poly = []
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            sa, sb = sd[a], sd[b]
            if sa <= 0.0:
                poly.append(a)
            if (sa < 0.0 < sb) or (sb < 0.0 < sa):
                q = cross(a, b)
                poly.append(q)
                ring.add(q)
        # vertices exactly on the plane belong to the ring
        for v in f:
            if sd[v] == 0.0:
                ring.add(v)
        if len(poly) >= 3:
            out.append(poly)
    P2 = np.array(newP)
    for q in ring:                       # snap new vertices exactly (float round-off) onto the plane
        if q >= len(P):
            P2[q, :3] = P2[q, :3] - n * ((P2[q, :3] - c) @ n)
    return P2, out, sorted(ring)


def refine_zone(P, faces, select, W=None):
    """Local quad refinement: every selected quad is split in four (edge midpoints + face centre, linear positions - the wrap moves them onto the source).  A neighbouring face that is NOT selected receives the shared
    midpoints as extra vertices (a conforming n-gon), so the surface stays watertight with no T-junction crack and the refinement stays where the source relief needs it; the rest of the torso keeps its coarse
    allocation.  `select` is a boolean per face (only 4-gons are split).  Returns (P2, faces2, W2) - W the per-vertex attributes, interpolated linearly."""
    P = [np.asarray(p, float) for p in P]
    Wl = None if W is None else [np.asarray(w, float) for w in W]
    sel = [bool(select[i]) and len(f) == 4 for i, f in enumerate(faces)]
    mid = {}

    def mp(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            P.append((P[a] + P[b]) * 0.5)
            if Wl is not None:
                Wl.append((Wl[a] + Wl[b]) * 0.5)
            mid[k] = len(P) - 1
        return mid[k]

    split_edges = set()
    for f, s_ in zip(faces, sel):
        if s_:
            for i in range(4):
                a, b = f[i], f[(i + 1) % 4]
                split_edges.add((min(a, b), max(a, b)))
    out = []
    for f, s_ in zip(faces, sel):
        if s_:
            m = [mp(f[i], f[(i + 1) % 4]) for i in range(4)]
            P.append(np.mean([P[v] for v in f], axis=0))
            if Wl is not None:
                Wl.append(np.mean([Wl[v] for v in f], axis=0))
            c = len(P) - 1
            for i in range(4):
                out.append([int(f[i]), int(m[i]), int(c), int(m[(i - 1) % 4])])
        else:
            poly = []
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                poly.append(int(a))
                if (min(a, b), max(a, b)) in split_edges:
                    poly.append(int(mp(a, b)))
            out.append(poly)
    return np.array(P), out, (None if Wl is None else np.array(Wl))


def polygon_vertex_normals(X, faces):
    N = np.zeros_like(X)
    for f in faces:
        v = X[f]
        n = np.zeros(3)
        for i in range(1, len(f) - 1):
            n += np.cross(v[i] - v[0], v[i + 1] - v[0])
        for k in f:
            N[k] += n
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def project_relief(X, faces, moving, Vm, Fm, skin_vertex, reach=0.015, iters=2, blend=None):
    """Restore the SOURCE's relief in geometry: every `moving` vertex of the (smooth, wrapped) carrier surface is moved along its carrier normal to where that normal line meets the bound source's exposed skin, within +-`reach`
    (a normal-direction displacement: the grid keeps its connectivity and edge flow, cannot fold into sheets and carries the real rectus blocks, linea alba, transverse separations and oblique transitions - not a normal map).
    `blend` (per vertex 0..1) tapers the displacement to zero where the zone meets the carrier.  Vertices whose normal line meets no skin within reach keep their carrier position.  Returns (X2, hit_fraction)."""
    fm = Fm[skin_vertex[Fm].all(1)]
    tri = Vm[fm]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1) * 0.5
    fn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-18)
    rng = np.random.default_rng(3)
    ns = int(min(600000, max(50000, area.sum() / (0.0007 ** 2))))
    fi = rng.choice(len(fm), ns, p=area / area.sum())
    r1, r2 = rng.random(ns), rng.random(ns)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    S = tri[fi, 0] + (tri[fi, 1] - tri[fi, 0]) * r1[:, None] + (tri[fi, 2] - tri[fi, 0]) * r2[:, None]
    SN = fn[fi]
    tree = cKDTree(S)
    X = X.copy()
    X0 = X.copy()
    mv = np.where(moving)[0]
    w = np.ones(len(X)) if blend is None else blend
    hits = np.zeros(len(X), bool)
    rad = reach * 1.05
    for _ in range(iters):
        N = polygon_vertex_normals(X, faces)
        cand = tree.query_ball_point(X[mv], rad, workers=-1)
        for j, k in enumerate(mv):
            ids = cand[j]
            if not len(ids):
                continue
            q = S[ids] - X[k]
            along = q @ N[k]
            perp = np.linalg.norm(q - along[:, None] * N[k], axis=1)
            ok = (perp < 0.0018) & (np.abs(along) <= reach) & (SN[ids] @ N[k] > 0.3)       # the source skin lying on this normal line, facing the same way (never the layer behind it)
            if ok.any():
                X[k] += N[k] * float(np.median(along[ok][np.argsort(np.abs(along[ok]))[:5]])) * w[k]
                hits[k] = True
    miss = moving & ~hits                    # no source skin on the normal line (belt/vest/harness edge): follow the displacement of the neighbours that have one, so the zone has no step where the source set ends
    if miss.any():
        D = X - X0
        nbr = [[] for _ in range(len(X))]
        for f in faces:
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                nbr[a].append(b)
                nbr[b].append(a)
        ids = np.where(miss)[0]
        for _ in range(60):
            for k in ids:
                D[k] = D[nbr[k]].mean(0)
        X = X0 + D
    return X, float(hits[mv].mean()) if len(mv) else 0.0


def build_plan(tpl_dir, target, Vm, Fm, Cm, passes=60, alpha=0.6, lam=0.4, max_step=0.004, tail_r=None, pull0=0.02, pull1=0.08, xmax=0.37,
               owners=TORSO_OWNERS + ("LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm"), x_sh=None, slack=0.12, wrap_kw=None, smooth_iters=0, cloth_top=True, free_smooth_iters=0, z_top=None, z_hip=None, tail_center=None, midline_box=None, final_clamp=None, support_mm=4.0, subdiv=1, zone=None):
    """Deterministic carrier with interfaces supplied by the bound source.

    Production callers pass ``x_sh``, ``z_top``, ``z_hip``, ``tail_center`` and
    ``tail_r`` from the source-parameter contract.  The legacy defaults exist
    only for historical fixtures and may not authorize a production writer.
    """
    V, W, bones, faces, skel, head = B.load_template(tpl_dir + "body_a.npz", tpl_dir + "body_a_skeleton.json")
    missing = [name for name, val in (("x_sh", x_sh), ("z_top", z_top),
               ("z_hip", z_hip), ("tail_center", tail_center),
               ("tail_r", tail_r), ("midline_box", midline_box)) if val is None]
    if missing:
        raise RuntimeError("source-bound torso parameters missing: " + ", ".join(missing))
    V1 = B.retarget(V, W, bones, skel, target)
    V2, F2, W2 = B.catmull_clark(V1, faces, W)
    cen = np.array([V2[f].mean(0) for f in F2])
    leg_or_hand = np.isin(_dominant(bones, W2)[np.array([f[0] for f in F2])], ("Hand", "Thumb", "Index", "Middle", "Ring", "Little", "LowerArm", "Foot", "Toe", "LowerLeg"))
    keep = (cen[:, 2] >= z_hip - slack) & (cen[:, 2] <= z_top + 0.06) & (np.abs(cen[:, 0]) <= x_sh + slack) & ~leg_or_hand
    P0, Fk, _ = _reindex(V2, [F2[i] for i in np.where(keep)[0]])
    for _ in range(max(0, subdiv - 1)):          # further subdivision of the retargeted patch (open mesh: boundary rules) - the source's grooves are ~3 mm wide, a 12 mm face cannot carry them
        P0, Fk, _ = B.catmull_clark(P0, Fk)
    idx, frac = skin_targets(Vm, Cm, target, xmax=xmax, owners=owners, Fm=Fm)
    ridx, _ = skin_targets(Vm, Cm, target, xmax=xmax, owners=owners, Fm=Fm, erode_rings=1)     # relief uses a 1-ring erosion: the navel and lower abdomen sit at the garment edge and a 3-ring erosion (the wrap's safety margin) removes them from view
    ridx = np.union1d(ridx, midline_skin_vertices(Vm, midline_box))
    Nm = master_vertex_normals(Vm, Fm)
    tgt = B.Reference.__new__(B.Reference)
    tV, tN = Vm[idx], Nm[idx]
    if cloth_top:
        cV, cN = cloth_top_targets(Vm, Nm, Cm, Fm)
        tV, tN = np.vstack([tV, cV]), np.vstack([tN, cN])
    tgt.V, tgt.N, tgt.tree = tV, tN, cKDTree(tV)
    X, pulled = harmonic_wrap(P0, Fk, tgt, lambda it: pull0 + (pull1 - pull0) * min(1.0, it / (0.5 * passes)), passes=passes, alpha=alpha, lam=lam, max_step=max_step, **(wrap_kw or {}))
    if smooth_iters:
        X = taubin(X, Fk, smooth_iters)
    if free_smooth_iters:                # vertices with no SKIN support (covered parts) are only a prior: smooth them harder so they cannot crease or leave a shelf at the garment edge
        sk_tree = cKDTree(Vm[idx])
        supported = sk_tree.query(X)[0] < support_mm * 0.001
        mid = idx[np.abs(Vm[idx, 0]) < float(midline_box[2])]
        z_cov = float(np.percentile(Vm[mid, 2], 1))                    # below the lowest clean skin the torso is covered (belt/sash/trousers): that part is only a prior
        X = taubin(X, Fk, free_smooth_iters, fixed=supported | (X[:, 2] > z_cov + 0.02))
    if final_clamp:
        X = clamp_edges(X, P0, Fk, final_clamp[0], final_clamp[1], final_clamp[2] if len(final_clamp) > 2 else 60)
    relief_hit = None
    relief_zones = [zone] if isinstance(zone, dict) else list(zone or [])
    if relief_zones:                  # relief zones (nested, coarse to fine): refine the smooth carrier locally (n-gon transitions, nothing else is refined), then displace it onto the source's exposed skin along its normals
        P0 = np.asarray(P0, float)
        for zn in relief_zones:
            for lv in range(int(zn.get("levels", 1))):
                cz = np.array([X[f].mean(0) for f in Fk])
                nv = polygon_vertex_normals(X, Fk)
                nf = np.array([nv[f].mean(0) for f in Fk])
                sel = (cz[:, 2] >= zn["z"][0]) & (cz[:, 2] <= zn["z"][1]) & (np.abs(cz[:, 0]) <= zn["xmax"]) & (nf[:, 1] < zn.get("front_ny", -0.2))
                AX, Fk, _ = refine_zone(np.hstack([X, P0]), Fk, sel)
                X, P0 = AX[:, :3], AX[:, 3:]
        skin_vertex = np.zeros(len(Vm), bool)
        skin_vertex[ridx] = True
        used = np.unique(np.array([v for f in Fk for v in f]))
        nv = polygon_vertex_normals(X, Fk)
        z0 = min(zn["z"][0] for zn in relief_zones)
        z1 = max(zn["z"][1] for zn in relief_zones)
        xm = max(zn["xmax"] for zn in relief_zones)
        moving = np.zeros(len(X), bool)
        moving[used] = (X[used, 2] >= z0) & (X[used, 2] <= z1) & (np.abs(X[used, 0]) <= xm) & (nv[used, 1] < relief_zones[0].get("front_ny", -0.2))
        edge = np.minimum.reduce([X[:, 2] - z0, z1 - X[:, 2], xm - np.abs(X[:, 0])])
        blend = np.clip(edge / relief_zones[0].get("taper", 0.02), 0.0, 1.0)
        X, relief_hit = project_relief(X, Fk, moving, Vm, Fm, skin_vertex, reach=relief_zones[0].get("reach", 0.015), iters=relief_zones[0].get("iters", 2), blend=blend)
        if final_clamp:
            X = clamp_edges(X, P0, Fk, final_clamp[0], max(final_clamp[1], 2.3), 40)      # the projected surface keeps the same edge-stretch limit as the wrapped carrier
    # No stretch-gate reference is made here.  Production binds delivered
    # derived edges to the extracted source surface after stitching; an earlier
    # candidate/template plan may never define their rest lengths.
    # --- exact plane sections
    ex = ((np.array([0, 0, z_top]), np.array([0, 0, 1.0]), "neg"), (np.array([0, 0, z_hip]), np.array([0, 0, 1.0]), "pos"),
          (np.array([x_sh, 0, 0]), np.array([1.0, 0, 0]), "neg"), (np.array([-x_sh, 0, 0]), np.array([1.0, 0, 0]), "pos"))
    Pn, Fn = np.hstack([X, P0]), Fk          # columns 0-2 wrapped, 3-5 the unwrapped retarget (interpolated at every new ring vertex, so stretch is measured on the real cut mesh)
    for c, nrm, kp in ex:
        Pn, Fn, _ring = bisect_plane(Pn, Fn, c, nrm, kp)
    Pn, Fn = weld_vertices(Pn, Fn)
    Pn, Fn, _ = _reindex(Pn, Fn)
    Fk2 = Fn
    X, P0b = Pn[:, :3].copy(), Pn[:, 3:].copy()
    tail_c = np.asarray(tail_center, float)
    if tail_c is None:
        raise RuntimeError("no solid midline surface above the tail root: cannot place the tail-root hole")
    cenf = np.array([X[f].mean(0) for f in Fk2])
    inside, carrier_tail_y = tail_root_face_mask(cenf, tail_c, tail_r)
    Fk3 = [f for f, k in zip(Fk2, inside) if not k]
    X, Fk3, aux2 = _reindex(X, Fk3, P0b)
    P0b = aux2
    loops, pinched = boundary_loops(Fk3)
    rings, names = {}, {}
    tail_socket_vertices = []
    for lp in loops:
        if len(lp) < 6:
            continue
        loop_center = X[lp].mean(0)
        is_tail = (np.linalg.norm((loop_center - tail_c)[[0, 2]]) < 0.08 and
                   loop_center[1] > carrier_tail_y - 0.04)
        cls = "tail-root" if is_tail else _loop_class(X, lp, z_hip)
        names.setdefault(cls, []).append(lp)
    for cls, lst in names.items():
        lp = max(lst, key=len)
        for stray in (l for l in lst if l is not lp):          # a shoulder ridge that rises above the neck plane leaves a small closed pit on that plane: cap it with a planar fan (it is not an interface)
            sz = X[stray, 2]
            if cls != "upper-girdle" or np.ptp(sz) > 1e-6 or abs(float(sz.mean()) - z_top) > 1e-6:
                raise RuntimeError(f"unexpected extra boundary loop of {len(stray)} vertices in class {cls}")
            cv = len(X)
            X = np.vstack([X, X[stray].mean(0)[None]])
            P0b = np.vstack([P0b, P0b[stray].mean(0)[None]])
            for k in range(len(stray)):
                Fk3.append([stray[(k + 1) % len(stray)], stray[k], cv])
        c, n = fit_plane(X[lp])
        if cls == "upper-girdle":
            c, n = np.array([0, 0, z_top]), np.array([0, 0, 1.0])
        snap = 0.0
        if cls == "tail-root":
            # TAIL SOCKET: the source has a tail exterior but no hidden socket.
            # Author an eased collar to an exact planar attachment ring.  This
            # remains a declared authored zone and is checked for continuity.
            ypl = float(X[lp, 1].max() + 0.012)
            old_n = len(X)
            base_loop = list(lp)
            X, Fk3, lp = tail_socket_loft(
                X, Fk3, lp, y_plane=ypl, rings=8)
            P0b = np.vstack([P0b, X[old_n:]])
            tail_socket_vertices = base_loop + list(range(old_n, len(X)))
            c, n = np.array([0, ypl, 0.0]), np.array([0.0, 1.0, 0.0])
        rings[cls] = {"loop": lp, "center": c.tolist(), "normal": n.tolist(), "snap_max_mm": snap}
    return {"P0": P0b, "P": X, "faces": Fk3, "rings": rings, "pinched": pinched, "loop_counts": {k: [len(l) for l in v] for k, v in names.items()},
            "skin_idx": idx, "skin_fraction": frac, "pulled_fraction": float(pulled.mean()), "tail_center": tail_c.tolist(), "tail_socket_vertices": tail_socket_vertices, "x_sh": x_sh, "z_top": z_top, "z_hip": z_hip, "relief_hit_fraction": relief_hit, "relief_idx": ridx}


def _edge_counts(faces):
    c = {}
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (min(a, b), max(a, b))
            c[k] = c.get(k, 0) + 1
    return c


def edge_stretch_cut(V0, V, faces, ring_vertices=()):
    """Stretch of the DELIVERED (cut) mesh: |edge| / |edge in the retargeted-unwrapped mesh| over every edge whose rest length is >= 1 mm.  Edges that touch an interface-ring vertex are reported separately (`ring_band`):
    they are created by the exact plane sections, their rest length is an interpolation along a cut and can be a few millimetres, so their ratio is a cut artefact, not wrap distortion.  Returns
    {"masked_max", "unmasked_max", "ring_band_edges", "ring_band_over": [(ratio, rest_mm, position)...], "edges"}."""
    rv = set(int(v) for v in ring_vertices)
    seen, masked, allr, band = set(), 0.0, 0.0, []
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (min(a, b), max(a, b))
            if k in seen:
                continue
            seen.add(k)
            l0 = np.linalg.norm(V0[a] - V0[b])
            if l0 <= 1e-3:
                continue
            r = float(np.linalg.norm(V[a] - V[b]) / l0)
            allr = max(allr, r)
            if a in rv or b in rv:
                band.append((r, l0, V[a]))
            else:
                masked = max(masked, r)
    over = sorted(((round(float(r), 3), round(float(l0) * 1000, 2), [round(float(x), 4) for x in p]) for r, l0, p in band if r > 2.0), reverse=True)[:6]
    return {"masked_max": masked, "unmasked_max": allr, "ring_band_edges": len(band), "ring_band_over": over, "edges": len(seen)}


def authored_zones(P, faces, Vm, skin_idx, support=0.006):
    """The whole-body skin target (torso spec directive rev 3): exposed skin is WRAP-BOUND to the source by hash; where the source has only cloth (belt, trousers, vest, cape, harness, necklace) the skin is AUTHORED - a smooth
    anatomically plausible continuation of the exposed regions - and is recorded per zone with its bounds as AUTHORED_UNDER_GARMENT (a declared reference gap, not invented authority).
    A face is wrap-bound when its centroid lies within `support` of a clean exposed-skin source vertex.  Returns {"zones": [...], "wrap_bound": {...}, "total_area_m2"}."""
    skin = cKDTree(Vm[skin_idx])
    cen = np.array([P[f].mean(0) for f in faces])
    d, _ = skin.query(cen)
    area = np.array([0.5 * np.linalg.norm(sum(np.cross(P[f[i]] - P[f[0]], P[f[i + 1]] - P[f[0]]) for i in range(1, len(f) - 1))) for f in faces])
    unsupported = d >= support
    rules = (("pelvis_hips_under_belt_and_trousers", lambda c: c[2] < 1.06),
             ("back_under_vest_and_cape", lambda c: c[1] >= 0.02),
             ("flanks_under_vest_panels", lambda c: abs(c[0]) > 0.095),
             ("upper_chest_under_harness_and_necklace", lambda c: c[2] >= 1.19),
             ("other_unsupported", lambda c: True))
    zones = {n: [] for n, _ in rules}
    for i in np.where(unsupported)[0]:
        for n, r in rules:
            if r(cen[i]):
                zones[n].append(i)
                break
    out = []
    for n, ids in zones.items():
        if not ids:
            continue
        pts = np.array([P[v] for i in ids for v in faces[i]])
        out.append({"zone": n, "status": "AUTHORED_UNDER_GARMENT", "faces": len(ids), "tris": int(sum(len(faces[i]) - 2 for i in ids)), "area_m2": round(float(area[ids].sum()), 5),
                    "bounds_m": {"min": [round(float(x), 4) for x in pts.min(0)], "max": [round(float(x), 4) for x in pts.max(0)]},
                    "method": "template retarget + harmonic carrier smoothing (free_smooth_iters), continuing the exposed regions; no source skin exists here"})
    wb = np.where(~unsupported)[0]
    pts = np.array([P[v] for i in wb for v in faces[i]])
    return {"wrap_bound_face_ids": [int(i) for i in wb], "zones": out, "wrap_bound": {"status": "WRAP_BOUND_TO_SOURCE", "faces": int(len(wb)), "area_m2": round(float(area[wb].sum()), 5), "tris": int(sum(len(faces[i]) - 2 for i in wb)),
                                         "bounds_m": {"min": [round(float(x), 4) for x in pts.min(0)], "max": [round(float(x), 4) for x in pts.max(0)]}}, "total_area_m2": round(float(area.sum()), 5), "support_mm": support * 1000}


def transition_strip_metrics(P, faces, authored_face, rings=4):
    """Measure the four face-rings on both sides of an authority boundary."""
    P = np.asarray(P, dtype=float)
    authored = np.asarray(authored_face, dtype=bool)
    if len(authored) != len(faces):
        return {"rings": rings, "faces": 0, "error": "authored_face length mismatch"}
    edge_faces = {}
    face_edges = []
    for fi, face in enumerate(faces):
        edges = []
        for a, b in zip(face, np.roll(face, -1)):
            e = tuple(sorted((int(a), int(b))))
            edge_faces.setdefault(e, []).append(fi)
            edges.append(e)
        face_edges.append(edges)
    adjacent = [set() for _ in faces]
    boundary = set()
    for linked in edge_faces.values():
        if len(linked) == 2:
            a, b = linked
            adjacent[a].add(b); adjacent[b].add(a)
            if authored[a] != authored[b]:
                boundary.update((a, b))
    selected = set(boundary)
    frontier = set(boundary)
    for _ in range(rings - 1):
        frontier = {n for f in frontier for n in adjacent[f]} - selected
        selected.update(frontier)
    normals = []
    areas = []
    for face in faces:
        points = P[np.asarray(face, dtype=int)]
        normal = np.zeros(3, dtype=float)
        area = 0.0
        for i in range(1, len(points) - 1):
            cross = np.cross(points[i] - points[0], points[i + 1] - points[0])
            normal += cross
            area += np.linalg.norm(cross) * 0.5
        normals.append(normal / max(np.linalg.norm(normal), 1e-18))
        areas.append(area)
    angles = []
    vertex_lengths = {}
    for edge, linked in edge_faces.items():
        if len(linked) == 2 and linked[0] in selected and linked[1] in selected:
            dot = np.clip(np.dot(normals[linked[0]], normals[linked[1]]), -1.0, 1.0)
            angles.append(float(np.degrees(np.arccos(dot))))
        if any(fi in selected for fi in linked):
            length = float(np.linalg.norm(P[edge[0]] - P[edge[1]]))
            if length > 0:
                vertex_lengths.setdefault(edge[0], []).append(length)
                vertex_lengths.setdefault(edge[1], []).append(length)
    ratios = [max(v) / min(v) for v in vertex_lengths.values() if len(v) > 1 and min(v) > 0]
    strip_areas = [areas[i] for i in selected]
    return {
        "rings": int(rings), "boundary_faces": int(len(boundary)),
        "faces": int(len(selected)), "manifold_edges": int(len(angles)),
        "dihedral_p95_deg": float(np.percentile(angles, 95)) if angles else None,
        "dihedral_max_deg": float(max(angles)) if angles else None,
        "vertex_edge_ratio_max": float(max(ratios)) if ratios else None,
        "tiny_face_count": int(sum(a < 1e-7 for a in strip_areas)),
        "min_face_area_m2": float(min(strip_areas)) if strip_areas else None,
    }


def stray_geometry_metrics(P, faces, rings, x_sh, z_top, z_hip,
                           plane_tolerance_m=0.001):
    """Count disconnected shells and faces stranded on declared cut planes."""
    P = np.asarray(P, dtype=float)
    vertex_faces = {}
    for fi, face in enumerate(faces):
        for vertex in face:
            vertex_faces.setdefault(int(vertex), []).append(fi)
    unseen = set(range(len(faces)))
    components = []
    while unseen:
        seed = unseen.pop()
        stack, size = [seed], 0
        while stack:
            fi = stack.pop(); size += 1
            neighbours = {n for v in faces[fi]
                          for n in vertex_faces[int(v)]}
            new = neighbours & unseen
            unseen.difference_update(new)
            stack.extend(new)
        components.append(size)

    definitions = [
        ("upper-z", set(rings["upper-girdle"]["loop"]),
         lambda q: np.abs(q[:, 2] - z_top)),
        ("shoulder-left", set(rings["upper-girdle"]["loop"]),
         lambda q: np.abs(q[:, 0] - x_sh)),
        ("shoulder-right", set(rings["upper-girdle"]["loop"]),
         lambda q: np.abs(q[:, 0] + x_sh)),
        ("hip", set(rings["hip-left"]["loop"]) |
         set(rings["hip-right"]["loop"]),
         lambda q: np.abs(q[:, 2] - z_hip)),
    ]
    tail_loop = list(map(int, rings["tail-root"]["loop"]))
    tail_points = P[tail_loop]
    tail_center = tail_points.mean(axis=0)
    _u, _s, vh = np.linalg.svd(tail_points - tail_center,
                               full_matrices=False)
    tail_normal = vh[-1]
    definitions.append((
        "tail-root", set(tail_loop),
        lambda q: np.abs((q - tail_center) @ tail_normal)))
    stray = {}
    all_ids = set()
    for name, loop, distance in definitions:
        ids = []
        for fi, face in enumerate(faces):
            points = P[np.asarray(face, dtype=int)]
            if (float(np.max(distance(points))) <= plane_tolerance_m and
                    not set(map(int, face)).issubset(loop)):
                ids.append(fi)
        stray[name] = ids
        all_ids.update(ids)
    return {
        "connected_components": int(len(components)),
        "component_face_counts": sorted(map(int, components), reverse=True),
        "cut_plane_tolerance_mm": float(plane_tolerance_m * 1000.0),
        "cut_plane_stray_faces": int(len(all_ids)),
        "cut_plane_stray_face_ids": sorted(map(int, all_ids)),
        "cut_plane_counts": {name: len(ids) for name, ids in stray.items()},
    }


def torso_metrics(plan, Vm, Fm=None, relief_bands=None):
    """Measurements for the torso compat profile.

    Production comparisons use the exact extracted source surface carried by
    the plan.  The full master contains shorts and other excluded regions; using
    its old colour-selected vertices would silently score authored anatomy as
    source-derived skin.  The master/skin_idx fallback remains for historical
    diagnostic fixtures only.
    """
    from factory.avatar import c5_compat
    P, F, rings = plan["P"], plan["faces"], plan["rings"]
    S, ntri = surface_samples(P, F)
    tree = cKDTree(S)
    exact_source = plan.get("source_surface_V") is not None and plan.get("source_surface_F") is not None
    source_v = np.asarray(plan["source_surface_V"] if exact_source else Vm, float)
    source_f = np.asarray(plan["source_surface_F"], np.int64) if exact_source else Fm
    idx = np.arange(len(source_v), dtype=np.int64) if exact_source else np.asarray(plan["skin_idx"], np.int64)
    z_hip = float(plan["z_hip"])
    idx = idx[(np.abs(source_v[idx, 0]) < plan["x_sh"] - 0.015) & (source_v[idx, 2] > z_hip + 0.015) & (source_v[idx, 2] < plan["z_top"] - 0.015)]   # the package's own extent: inside the source-derived shoulder planes, between source-derived girdle and hip planes
    ring_pts = np.vstack([P[r["loop"]] for r in rings.values()])
    far = cKDTree(ring_pts).query(source_v[idx])[0] > 0.015
    d, _ = tree.query(source_v[idx][far])
    # silhouette (side profile): front and back extreme y per 5 mm z slice near the midline, only where the source skin is present on that profile
    dev = []
    tm = source_v[idx]
    for z0 in np.arange(z_hip + 0.015, plan["z_top"] - 0.015, 0.005):
        ms = tm[(np.abs(tm[:, 2] - z0) < 0.0025) & (np.abs(tm[:, 0]) < 0.05)]
        cs = S[(np.abs(S[:, 2] - z0) < 0.0025) & (np.abs(S[:, 0]) < 0.05)]
        if len(ms) < 3 or len(cs) < 3:
            continue
        for side in ("front", "back"):
            m_prof = ms[:, 1].min() if side == "front" else ms[:, 1].max()
            c_prof = cs[:, 1].min() if side == "front" else cs[:, 1].max()
            on_profile = (np.abs(ms[:, 1] - m_prof) < 0.008).sum()      # real skin must sit ON this profile (a slice whose back is covered by a vest strap has none)
            y_mid = 0.5 * (cs[:, 1].min() + cs[:, 1].max())
            on_this_side = (m_prof < y_mid) if side == "front" else (m_prof > y_mid)   # skin that only exists on the other half of the body is not this side's profile
            if on_profile >= 20 and on_this_side:
                dev.append(abs(m_prof - c_prof))
    ec = _edge_counts(F)
    interfaces = {}
    for name, r in rings.items():
        lp = r["loop"]
        if name == "upper-girdle":     # one closed loop made of three exact plane sections (z=z_top and the two shoulder planes): its deviation is the worst vertex-to-nearest-plane distance
            dz = np.abs(P[lp, 2] - plan["z_top"])
            dxl = np.abs(P[lp, 0] - plan["x_sh"])
            dxr = np.abs(P[lp, 0] + plan["x_sh"])
            gdev = float(np.minimum(np.minimum(dz, dxl), dxr).max() * 1000.0)
        else:
            gdev = planar_dev_mm(P[lp])
        interfaces[name] = {"vertex_count": len(lp), "closed": True, "planar_dev_mm": round(gdev, 4), "perimeter_m": round(float(np.linalg.norm(P[lp] - np.roll(P[lp], 1, axis=0), axis=1).sum()), 4),
                            "center": [round(float(x), 5) for x in P[lp].mean(0)]}
    left = np.vstack([P[rings[n]["loop"]] for n in ("hip-left",) if n in rings] or [np.zeros((1, 3))])
    right = np.vstack([P[rings[n]["loop"]] for n in ("hip-right",) if n in rings] or [np.zeros((1, 3))])
    relief = None
    if source_f is not None:
        declared_open_edges = set()
        for ring in rings.values():
            loop = ring["loop"]
            declared_open_edges.update((loop[i], loop[(i + 1) % len(loop)]) for i in range(len(loop)))
        relief_idx = idx if exact_source else plan.get("relief_idx", plan["skin_idx"])
        relief = relief_metrics(P, F, source_v, master_vertex_normals(source_v, source_f),
                                relief_idx,
                                authored_face=plan.get("authored_face"),
                                declared_open_edges=declared_open_edges,
                                bands=relief_bands,
                                source_faces=source_f if exact_source else None)
    from factory.avatar import torso_source_parameters as SP
    stc = SP.measure_source_rest_stretch(
        P, F, plan["source_rest_reference"], plan["source_sha256"])
    from factory.avatar import c5_derive
    wf = c5_derive.directed_edge_faults(c5_derive.triangulate(F))
    orientation = source_orientation_metrics(
        P, F, plan.get("authored_face"), source_v, source_f, rings)
    ri = idx if exact_source else plan.get("relief_idx", plan["skin_idx"])
    dsk, _ = cKDTree(source_v[ri]).query(np.array([P[f].mean(0) for f in F]))
    exposed_tris = int(sum(len(f) - 2 for f, dd in zip(F, dsk) if dd < 0.012))      # triangles over the source's exposed skin: the part that survives assembly (faces covered by trousers/vest/belt are hidden or removed THERE, reversibly)
    transition = transition_strip_metrics(P, F, plan.get("authored_face"), rings=4)
    stray = stray_geometry_metrics(P, F, rings, plan["x_sh"], plan["z_top"], plan["z_hip"])
    return {"relief": relief, "transition_strip": transition, "stray_geometry": stray, "exposed_tris": exposed_tris, "winding_same_direction_edges": int(wf["same_direction_twice"]), **orientation, "reverse_p90_skin_mm": round(float(np.percentile(d, 90) * 1000), 3), "reverse_p50_skin_mm": round(float(np.percentile(d, 50) * 1000), 3), "reverse_max_skin_mm": round(float(d.max() * 1000), 3),
            "skin_targets_measured": int(far.sum()),
            "silhouette_p95_mm": round(float(np.percentile(dev, 95) * 1000), 3) if dev else None, "silhouette_samples": len(dev),
            "non_manifold_edges": int(sum(1 for v in ec.values() if v > 2)), "boundary_edges": int(sum(1 for v in ec.values() if v == 1)),
            "stretch_max": round(stc["max"], 3), "stretch_measured_on": "extracted_source_surface_rest_edges", "stretch_unmasked_max": round(stc["max"], 3), "stretch_ring_band_edges": 0, "stretch_ring_band_over_2": [], "stretch_precut_max": round(stc["max"], 3), "stretch_p99": round(stc["p99"], 3), "stretch_source_edges": stc["edges"], "stretch_source_sha256": stc["source_sha256"], "tris": int(sum(len(f) - 2 for f in F)),
            "ring_snap_max_mm": round(max(r.get("snap_max_mm", 0.0) for r in rings.values()), 3), "interfaces": interfaces, "chirality_ok": bool(c5_compat.chirality_ok(left, right))}


# Algorithmic controls only.  Spatial bounds come from the resolved source-
# parameter contract; the old i003 zone remains historical evidence only.
PLAN_PARAMS = {"passes": 120, "lam": 0.3, "max_step": 0.006, "smooth_iters": 4, "free_smooth_iters": 60, "final_clamp": [0.4, 2.0, 80],
               "wrap_kw": {"reverse_w": 1.0, "normal_dot": 0.3, "k_nn": 12, "stretch_clamp": [0.4, 2.0]}}


def plan_arrays(plan):
    F = plan["faces"]
    ref = plan["source_rest_reference"]
    return {"V": plan["P"].astype(np.float32), "V0": plan["P0"].astype(np.float32), "F": np.array([v for f in F for v in f], np.int32), "F_len": np.array([len(f) for f in F], np.int32),
            "stretch_source_edges": np.asarray(ref["edges"], np.int32),
            "stretch_source_lengths_m": np.asarray(ref["lengths_m"], np.float64),
            "stretch_source_sha256": np.asarray(ref["source_sha256"]),
            "source_surface_V": np.asarray(plan["source_surface_V"], np.float32),
            "source_surface_F": np.asarray(plan["source_surface_F"], np.int32)}


def source_orientation_metrics(vertices, faces, authored_face, source_vertices,
                               source_faces, rings):
    """Outward-orientation evidence for source-derived faces and the shell.

    Consistent winding alone accepts a completely inside-out mesh.  Compare
    derived triangle normals with their nearest bound-source triangle, then
    close every declared interface ring using the boundary edge direction
    carried by the delivered faces before measuring signed volume.
    """
    from factory.avatar import c5_derive

    vertices = np.asarray(vertices, dtype=float)
    source_vertices = np.asarray(source_vertices, dtype=float)
    source_faces = np.asarray(source_faces, dtype=int).reshape((-1, 3))
    authored_face = np.asarray(authored_face, dtype=bool)
    triangles, owners = [], []
    for owner, face in enumerate(faces):
        for tri in c5_derive.triangulate([face]):
            triangles.append(tri)
            owners.append(owner)
    triangles = np.asarray(triangles, dtype=int)
    owners = np.asarray(owners, dtype=int)
    derived = triangles[~authored_face[owners]]

    def normals(points, tris):
        out = np.cross(points[tris[:, 1]] - points[tris[:, 0]],
                       points[tris[:, 2]] - points[tris[:, 0]])
        return out / np.maximum(np.linalg.norm(out, axis=1)[:, None], 1e-12)

    source_surface = c5_derive.SourceSurface(source_vertices, source_faces)
    _closest, _distance, source_index = source_surface.closest(
        vertices[derived].mean(axis=1), k=48)
    dots = np.einsum("ij,ij->i", normals(vertices, derived),
                     normals(source_vertices, source_faces)[source_index])

    closed = [tuple(map(int, tri)) for tri in triangles]
    directed = {}
    for tri in triangles:
        for a, b in zip(tri, np.roll(tri, -1)):
            directed[tuple(sorted((int(a), int(b))))] = (int(a), int(b))
    points = vertices.tolist()
    for ring in rings.values():
        loop = list(map(int, ring["loop"]))
        centre = len(points)
        points.append(vertices[loop].mean(axis=0).tolist())
        for a, b in zip(loop, loop[1:] + loop[:1]):
            edge = directed.get(tuple(sorted((a, b))))
            if edge == (a, b):
                closed.append((b, a, centre))
            else:
                closed.append((a, b, centre))
    points = np.asarray(points, dtype=float)
    closed = np.asarray(closed, dtype=int)
    # Standard signed volume: positive for outward (right-hand) winding.  A leading minus sign here (A2, 2026-10-15) made every
    # correctly oriented mesh read negative -- c001..c007, all agreeing with the outward Meshy source (dot +0.99), failed it.
    volume = np.einsum(
        "ij,ij->i", points[closed[:, 0]],
        np.cross(points[closed[:, 1]], points[closed[:, 2]])).sum() / 6.0
    # rev 7: the whole-mesh mean above cannot see a patch.  Report the patch count beside it, and the exact per-patch
    # winding check (faces that disagree with their edge neighbours) that a flipped patch cannot hide from.
    from factory.avatar import c007_seamless as _sheet
    negative_patches = _sheet._patches(dots < 0, derived)
    winding_bad = _sheet.winding_disagreeing_faces(triangles)
    return {
        "derived_source_normal_mean_dot": float(dots.mean()),
        "derived_source_normal_fraction_dot_lt_0": float((dots < 0).mean()),
        "derived_source_normal_patches_dot_lt_0": len(negative_patches),
        "derived_source_normal_largest_patch_dot_lt_0": int(negative_patches[0]) if negative_patches else 0,
        "winding_disagreeing_faces": int(winding_bad.sum()),
        "winding_disagreeing_patches": len(_sheet._patches(winding_bad, triangles)),
        "ring_closed_signed_volume_m3": float(volume),
    }


# --------------------------------------------------------------------------- anatomical relief (high-frequency form), measured against the SOURCE
RELIEF_BANDS = {                       # name: (z lo, z hi, |x| lo, |x| hi, side)  side: "front" (y < 0.02), "back" (y >= 0.02)
    "abdomen_front": (1.00, 1.17, 0.00, 0.08, "front"),      # rectus blocks, linea alba, transverse separations (the vest panels hide the skin beyond |x| 0.125)
    "chest_front": (1.17, 1.245, 0.00, 0.17, "front"),
    "midline_abdomen": (1.03, 1.17, 0.00, 0.03, "front"),    # navel + linea alba: the narrow strip where a coarse grid loses the most
    "obliques_front": (1.00, 1.22, 0.08, 0.13, "front"),     # oblique transitions: the only exposed flank skin
    "back": (1.00, 1.245, 0.00, 0.20, "back"),
}


def fold_fraction(P, faces, centre_mask=None, angle_deg=70.0):
    """Fraction of interior edges whose two faces meet at a dihedral turn sharper than `angle_deg` (a crumpled, layered or torn sheet; a muscular surface is smooth at the 5 mm scale).  `centre_mask(c)` restricts it to edges whose midpoint satisfies it."""
    nrm = []
    for f in faces:
        v = P[f]
        n = np.zeros(3)
        for i in range(1, len(f) - 1):
            n += np.cross(v[i] - v[0], v[i + 1] - v[0])
        nrm.append(n / max(np.linalg.norm(n), 1e-18))
    nrm = np.array(nrm)
    ef = {}
    for fi, f in enumerate(faces):
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            ef.setdefault((min(a, b), max(a, b)), []).append(fi)
    tot = bad = 0
    cs = np.cos(np.radians(angle_deg))
    for (a, b), fl in ef.items():
        if len(fl) != 2:
            continue
        if centre_mask is not None and not centre_mask((P[a] + P[b]) * 0.5):
            continue
        tot += 1
        bad += float(nrm[fl[0]] @ nrm[fl[1]]) < cs
    return (bad / tot) if tot else None


def relief_metrics(P, faces, Vm, Nm, idx, radius=0.014, n_samples=800000, max_pts=6000, seed=1,
                   authored_face=None, declared_open_edges=(), bands=None,
                   source_faces=None):
    """Preserved anatomical relief.  The source's relief at a skin point is its signed offset along the surface normal from the local mean of the skin within `radius` (a high-pass of the surface: rectus blocks, linea alba,
    transverse separations, oblique transitions).  The candidate's relief is measured at the same places on its dense surface samples.  Per anatomical band: RMS ratio (candidate / source, 1.0 = fully preserved) and the
    Pearson correlation of the two relief fields.  Point-to-surface coverage cannot see this: a surface that is flattened by a few millimetres still sits within 1-2 mm of 90 % of the skin."""
    if authored_face is None:
        return {"authority_partition_version": None,
                "error": "authored_face authority was not supplied; relief cannot be scored without separating derived and authored construction"}
    from factory.avatar import relief_partition as RP
    bands = RELIEF_BANDS if bands is None else bands
    thresholds = {name: (0.75 if name == "back" else 0.88) for name in bands}
    corr = RP.correlation_classes(P, faces, authored_face, Vm, Nm, idx,
                                  source_faces=source_faces,
                                  bands=bands, radius=radius,
                                  n_samples=n_samples, max_pts=max_pts, seed=seed,
                                  thresholds=thresholds)
    folds = RP.fold_classes(P, faces, authored_face, bands=bands,
                            declared_open_edges=declared_open_edges)
    out = {"authority_partition_version": 1,
           "boundary_policy": "derived faces within two shared-edge hops of authored faces are reported but not scored"}
    for name in bands:
        classes = {}
        for cls in RP.CLASSES:
            classes[cls] = {**corr[name]["classes"][cls], **folds[name]["classes"][cls]}
        out[name] = {
            **corr[name]["all_samples"],
            "fold_fraction": round(sum(v["folds"] for v in folds[name]["classes"].values()) /
                                   max(1, sum(v["edges"] for v in folds[name]["classes"].values())), 6),
            "classes": classes,
            "scored_class": "derived_interior",
            "scored": classes["derived_interior"],
            "boundary_band": {**classes["derived_boundary_2"], "scored": False},
            "authored_transition": folds[name]["authored_transition"],
            "threshold_failure_attribution": corr[name]["threshold_failure_attribution"],
        }
    return out
