"""Move an elbow joint to where the rig contract and the sculpt say it belongs,
and carry the skin-weight rule with it (pure numpy; no Blender).

WHY (Gary, 2026-09-29): the arm has an excessively long unbending upper-arm
section and the elbow bend is crowded against the cuff. Measured, not assumed:
  * the rig's elbow is at 0.622 of the U+L chain (223.1 / 135.6 mm) -- outside the
    contract's own `elbow_fraction` window [0.50, 0.60] and `min_reach`
    (|upper - lower| / (upper + lower) <= 0.15; here 0.244);
  * the skin bends centred on that joint, which is the cuff's proximal rim
    (bend centre 221 mm, cuff rim 222-228 mm, 184 mm straight from the shoulder);
  * the sculpt itself offers NO surface elbow feature on the bare arm; the old
    "elbow waist" is the cuff rim (lane K1), so the placement is bounded by the
    contract and the sculpt's weak evidence, never read off one landmark.

WHAT THIS MODULE DOES, and only this:
  `fraction_window()`        the legal elbow-fraction interval, READ from the gate
                             library (factory.motion.gates), never restated here;
  `solve_elbow(U, L, H, f)`  the new elbow: on the line U->L (so the UpperArm
                             direction, and the bind hinge plane, are unchanged),
                             at the fraction f of the chain U+L, wrist H fixed;
  `shifted_pair_weights`     the UpperArm/LowerArm split re-centred by moving TODAY'S
                             station rule by d mm (K2's delta form: every vertex
                             keeps its own departure from the rule; pair mass and
                             every other group are untouched; d = 0 is the identity).
The mesh, the wrist and every other bone are never touched here.
"""
from __future__ import annotations

import numpy as np

from factory.limbs import bendzone as bz


class ElbowMoveError(ValueError):
    pass


def fraction_window():
    """(low, high) of the legal UpperArm/(UpperArm+LowerArm), from the contract's own
    `elbow_fraction` gate intersected with `min_reach` (|2f - 1| <= limit)."""
    from factory.motion import gates as G
    lib = G.GATE_LIBRARY if "elbow_fraction" in G.GATE_LIBRARY else G._resolvable_library()
    ef, mr = lib["elbow_fraction"], lib["min_reach"]
    lo, hi = float(ef.low), float(ef.high)
    lim = float(mr.limit)
    return max(lo, 0.5 - lim / 2.0), min(hi, 0.5 + lim / 2.0)


def chain_fraction(U, L, H) -> float:
    a = float(np.linalg.norm(np.asarray(L, float) - U))
    b = float(np.linalg.norm(np.asarray(H, float) - L))
    return a / (a + b)


def solve_elbow(U, L, H, fraction, *, window=None):
    """New elbow head on the line U->L with UpperArm/(UpperArm+LowerArm) == fraction.

    Refuses a fraction outside `window` (default: the contract window) and a
    degenerate chain. Returns (L_new, info)."""
    U, L, H = (np.asarray(x, float) for x in (U, L, H))
    lo, hi = window if window is not None else fraction_window()
    if not (lo <= fraction <= hi):
        raise ElbowMoveError("elbow fraction %.4f is outside the contract window [%.4f, %.4f]" % (fraction, lo, hi))
    u = L - U
    lu = float(np.linalg.norm(u))
    if lu < 1e-9:
        raise ElbowMoveError("UpperArm has no length")
    u = u / lu

    def f_of(t):
        Lp = U + u * t
        a = t
        b = float(np.linalg.norm(H - Lp))
        return a / (a + b)

    lo_t, hi_t = 1e-4, float(np.linalg.norm(H - U)) * 1.5
    if not (f_of(lo_t) < fraction < f_of(hi_t)):
        raise ElbowMoveError("no elbow on the UpperArm line reaches fraction %.4f" % fraction)
    for _ in range(80):
        mid = 0.5 * (lo_t + hi_t)
        if f_of(mid) < fraction:
            lo_t = mid
        else:
            hi_t = mid
    t = 0.5 * (lo_t + hi_t)
    Ln = U + u * t
    f0 = (H - L) / max(np.linalg.norm(H - L), 1e-12)
    f1 = (H - Ln) / max(np.linalg.norm(H - Ln), 1e-12)
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))   # noqa: E731
    return Ln, {"fraction_before": chain_fraction(U, L, H), "fraction_after": chain_fraction(U, Ln, H),
                "moved_mm": 1000.0 * float(np.linalg.norm(Ln - L)) if abs(np.linalg.norm(u)) < 10 else None,
                "shift_along_arm_m": float(t - lu), "window": [lo, hi],
                "bind_bend_before_deg": ang(u, f0), "bind_bend_after_deg": ang(u, f1),
                "upper_mm_before": 1000 * lu, "upper_mm_after": 1000 * t,
                "lower_mm_before": 1000 * float(np.linalg.norm(H - L)),
                "lower_mm_after": 1000 * float(np.linalg.norm(H - Ln))}


def share_profile(s_mm, pU, mask, s_hi, half=4.0):
    """Today's UpperArm share of the UpperArm+LowerArm mass as a function of the arc
    station (ring means over `half`-mm windows of the masked vertices; K2's rule)."""
    cen, mem = bz.bin_members(np.asarray(s_mm, float), np.asarray(mask, bool), 0.0, float(s_hi), half=half)
    pu = np.array([pU[m].mean() if len(m) >= 2 else np.nan for m in mem])
    return bz.profile_interp(cen, pu)


def shifted_pair_weights(w_upper, w_lower, s_mm, profile, d_mm, apply_mask=None):
    """UpperArm/LowerArm weights with today's station rule moved PROXIMALLY by d_mm.

    The pair mass M = w_upper + w_lower is kept vertex by vertex; the UpperArm share is
    p' = clip(p + P(s + d) - P(s), 0, 1) (delta form, so a vertex's own departure from
    the rule survives and d = 0 reproduces the input exactly). Vertices outside
    `apply_mask` are returned unchanged. Returns (w_upper', w_lower')."""
    wu = np.asarray(w_upper, float).copy()
    wl = np.asarray(w_lower, float).copy()
    s = np.asarray(s_mm, float)
    M = wu + wl
    p = np.where(M > 1e-9, wu / np.maximum(M, 1e-9), 1.0)
    p2 = np.clip(p + (profile(s + d_mm) - profile(s)), 0.0, 1.0)
    on = (M > 1e-9) if apply_mask is None else ((M > 1e-9) & np.asarray(apply_mask, bool))
    wu[on] = M[on] * p2[on]
    wl[on] = M[on] * (1.0 - p2[on])
    return wu, wl


def arm_station(P, U, L, H):
    """Arc station of each point along the two-segment arm polyline U -> L -> H
    (the UpperArm axis to L, then the forearm axis), and its distance from that
    polyline -- both in the input's units. Points beyond the wrist are clamped."""
    P, U, L, H = (np.asarray(x, float) for x in (P, U, L, H))
    u = L - U
    lu = float(np.linalg.norm(u))
    u = u / lu
    f = H - L
    lf = float(np.linalg.norm(f))
    f = f / lf
    su = (P - U) @ u
    sf = np.clip((P - L) @ f, 0.0, lf * 1.2)
    on_f = su > lu
    s = np.where(on_f, lu + sf, su)
    foot = np.where(on_f[:, None], L + sf[:, None] * f, U + np.clip(su, 0.0, lu)[:, None] * u)
    return s, np.linalg.norm(P - foot, axis=1)
