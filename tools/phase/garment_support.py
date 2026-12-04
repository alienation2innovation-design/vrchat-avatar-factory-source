"""Explicit anatomical support for the trousers; never mutate body ownership.

The tail passes through an opening. Its existing root exclusion therefore
applies to every body-derived cloth target, not only the first profile fit.
The dimensions below preserve the writer's existing exclusion policy.
"""
from __future__ import annotations

import numpy as np

ROOT_MARGIN_M = 0.04
ROOT_HEIGHT_WINDOW_M = 0.06
ROOT_MIN_Z_M = 0.80
CLOTH_PARTS = ("thighs", "lower-legs", "torso")
NON_LEG_PARTS = ("forearms", "hand-left", "hand-right", "head", "neck-shoulders", "upper-arms", "tail")
CROTCH_SCAN_M = (0.55, 1.05, 0.005)
CROTCH_REFINE_M = 0.001
MERGE_WINDOW_STEPS = 4


def tail_root_xy(BV, parts):
    """Horizontal position of the tail root axis (mean xy of the tail's vertices above ROOT_MIN_Z_M), or None for a body without a tail."""
    BV = np.asarray(BV, float)
    tail = np.asarray(parts.get("tail", np.zeros(len(BV), bool)), bool) & (BV[:, 2] > ROOT_MIN_Z_M)
    return BV[tail][:, :2].mean(0) if tail.any() else None


def trousers_support(BV, parts):
    """Return independent part masks with the owned tail root excluded.

An absent/empty tail denotes a body without that exclusion. A present tail
whose profile cannot be measured refuses instead of silently retaining it.
"""
    BV = np.asarray(BV, float)
    out = {}
    for name, mask in parts.items():
        mask = np.asarray(mask, bool)
        if mask.shape != (len(BV),):
            raise ValueError(f"body support mask {name!r} does not match body vertices")
        out[name] = mask.copy()
    for name in CLOTH_PARTS:
        if name not in out:
            raise ValueError(f"missing body support part {name!r}")
    root = np.zeros(len(BV), bool)
    tail = out.get("tail", root)
    if tail.any():
        from tools.phase.s6_shell import tail_profile
        try:
            profile = tail_profile(BV, tail)
        except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
            raise ValueError("tail-root body support cannot be measured") from exc
        if profile.ndim != 2 or profile.shape[1] != 4 or not np.isfinite(profile).all():
            raise ValueError("tail-root body support cannot be measured")
        for z, x, y, radius in profile:
            root |= ((np.abs(BV[:, 2] - z) < ROOT_HEIGHT_WINDOW_M)
                     & (np.hypot(BV[:, 0] - x, BV[:, 1] - y) < radius + ROOT_MARGIN_M)
                     & (BV[:, 2] > ROOT_MIN_Z_M))
    # Remove the same owned root even if anatomical labels overlap. The old
    # writer applied this policy only to torso/thighs; lower-legs is also a
    # cloth-support consumer and cannot legitimately restore tail ownership.
    for name in CLOTH_PARTS + (("upper-legs",) if "upper-legs" in out else ()):
        out[name] &= ~root
    return out


def trousers_support_mask(BV, parts):
    support = trousers_support(BV, parts)
    return np.logical_or.reduce([support[name] for name in CLOTH_PARTS])


def _section_loops(BV, F, z):
    """Number of closed cross-section loops of the faces F at height z (union-find over the mesh edges the plane cuts)."""
    d = BV[F][:, :, 2] - z
    pos = d > 0
    cut = pos.any(1) & ~pos.all(1)
    if not cut.any():
        return 0
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for tri, p in zip(F[cut], pos[cut]):
        ends = [(min(tri[i], tri[j]), max(tri[i], tri[j])) for i, j in ((0, 1), (1, 2), (2, 0)) if p[i] != p[j]]
        parent[find(ends[0])] = find(ends[1])
    return len({find(a) for a in list(parent)})


def crotch_height(BV, BF, parts):
    """The height where the body's two leg sections first become one: measured from the mesh topology (the lowest section with a single loop above a two-loop section), never from a part label or a fraction.
    Arms, hands, head and the tail are excluded so their sections cannot add loops.  Raises when the legs never separate or never merge in the scan interval."""
    BV, BF = np.asarray(BV, float), np.asarray(BF, np.int64)
    skip = np.zeros(len(BV), bool)
    for name in NON_LEG_PARTS:
        if name in parts:
            skip |= np.asarray(parts[name], bool)
    F = BF[~skip[BF].any(1)]
    lo, hi, step = CROTCH_SCAN_M
    zs = np.arange(lo, hi, step)
    counts = [_section_loops(BV, F, float(z)) for z in zs]
    two = [i for i, c in enumerate(counts) if c == 2]
    if not two:
        raise ValueError("crotch height cannot be measured: the body never shows two separate leg sections")
    last_two = max(i for i in two if all(c == 2 for c in counts[two[0]:i + 1]))
    merge = counts[last_two + 1:last_two + 1 + MERGE_WINDOW_STEPS]                  # the plane crossing the crotch bridge may show a third small loop for one step before the single loop
    if 1 not in merge:
        raise ValueError("crotch height cannot be measured: the two leg sections do not merge into one in the scan interval")
    a, b = float(zs[last_two]), float(zs[last_two + 1])
    while b - a > CROTCH_REFINE_M:
        m = 0.5 * (a + b)
        if _section_loops(BV, F, m) == 2:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def with_upper_legs(BV, BF, parts):
    """Parts plus 'upper-legs': the body vertices below the measured crotch that the part labels give to the torso (or thighs) but that are geometrically leg.  Returns (parts, crotch_z).
    The labels stay untouched; a consumer that needs leg evidence reads this mask, so a ring fit never reaches into the pelvis for a leg row nor extends a lower-leg measurement upward."""
    BV = np.asarray(BV, float)
    crotch = crotch_height(BV, BF, parts)
    skip = np.zeros(len(BV), bool)
    for name in NON_LEG_PARTS:
        if name in parts:
            skip |= np.asarray(parts[name], bool)
    upper = (np.asarray(parts["torso"], bool) | np.asarray(parts["thighs"], bool)) & ~skip & (BV[:, 2] < crotch)
    return {**parts, "upper-legs": upper}, crotch


SURFACE_SPACING_M = 0.004
SURFACE_MAX_SUBDIV = 48


def surface_points(BV, BF, mask, spacing=SURFACE_SPACING_M):
    """Points ON the body surface for the faces whose three vertices all lie in `mask`, at most `spacing` apart.
    The ship body is a low-poly mesh: a face on the thigh spans tens of millimetres, so its vertices alone leave most ring-table cells empty and force the fit to interpolate across the truth.
    The surface itself is the measurement; every returned point lies on a body face (barycentric), none is extrapolated."""
    BV, BF, mask = np.asarray(BV, float), np.asarray(BF, np.int64), np.asarray(mask, bool)
    F = BF[mask[BF].all(1)]
    if not len(F):
        return np.zeros((0, 3))
    tri = BV[F]
    longest = np.max(np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2), axis=1)
    n = np.clip(np.ceil(longest / spacing).astype(int), 1, SURFACE_MAX_SUBDIV)
    out = [BV[np.unique(F)]]
    for k in np.unique(n):
        if k == 1:
            continue
        sel = tri[n == k]
        grid = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
        for a, b in grid:
            out.append(sel[:, 0] * (1 - a - b) + sel[:, 1] * a + sel[:, 2] * b)
    return np.vstack(out)


def garment_fork(W, F, z_lo=0.60, z_hi=0.95, step=0.01, min_extent_m=0.12):
    """The garment's OWN leg fork, from its cross-section topology: (z_two, z_one), the top of the last scanned section with two leg-sized loops and the first scanned section above it with one.  Loops that carry less than
    `min_extent_m` of horizontal extent (a fold clipped by the plane) do not count.  Raises when the garment shows no two-loop section or never merges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    W, F = np.asarray(W, float), np.asarray(F, np.int64)
    zv = W[:, 2]
    counts = []
    zs = np.arange(z_lo, z_hi, step)
    for z in zs:
        zf = zv[F]
        pos = zf > z
        cut = pos.any(1) & ~pos.all(1)
        if not cut.any():
            counts.append(0)
            continue
        Fc, pc = F[cut], pos[cut]
        pairs = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            m = pc[:, i] != pc[:, j]
            pairs.append(np.column_stack((np.where(m, np.minimum(Fc[:, i], Fc[:, j]), -1), np.where(m, np.maximum(Fc[:, i], Fc[:, j]), -1), np.arange(len(Fc)))))
        pairs = np.vstack(pairs)
        pairs = pairs[pairs[:, 0] >= 0]
        key = pairs[:, 0] * (len(W) + 1) + pairs[:, 1]
        uk, eid = np.unique(key, return_inverse=True)
        face_edges = {}
        order = np.argsort(pairs[:, 2], kind="stable")
        fo, eo = pairs[order, 2], eid[order]
        first = np.r_[0, np.flatnonzero(np.diff(fo)) + 1]
        a_idx, b_idx = eo[first], eo[first + 1]
        g = coo_matrix((np.ones(len(a_idx)), (a_idx, b_idx)), shape=(len(uk), len(uk)))
        _, lab = connected_components(g, directed=False)
        v0, v1 = uk // (len(W) + 1), uk % (len(W) + 1)
        mid = 0.5 * (W[v0, :2] + W[v1, :2])
        big = 0
        for k in np.unique(lab):
            m = lab == k
            if np.ptp(mid[m, 0]) > min_extent_m or np.ptp(mid[m, 1]) > min_extent_m:
                big += 1
        counts.append(big)
    two = [z for z, c in zip(zs, counts) if c >= 2]
    if not two:
        raise ValueError("the garment shows no section with two leg-sized loops")
    z_two = float(max(two))
    one = [z for z, c in zip(zs, counts) if z > z_two and c == 1]
    if not one:
        raise ValueError("the garment's legs never merge above z %.3f" % z_two)
    return z_two + step, float(min(one))


def require_windows_fit_fork(leg_fade, pel_fade, z_two, z_one, tol=0.005):
    """The leg ring families need two legs and the pelvis family one tube: refuse fade windows that contradict the garment's measured fork."""
    if leg_fade[1] > z_two + tol:
        raise ValueError("leg fade ends at %.3f but the garment still has two legs only to %.3f" % (leg_fade[1], z_two))
    if pel_fade[0] < z_one - tol:
        raise ValueError("pelvis fade starts at %.3f but the garment is one tube only from %.3f" % (pel_fade[0], z_one))
