"""S6-T landmark placement of the trousers (f3): the garment is registered and its waistband placed from LANDMARKS MEASURED ON THE BODY MESH, not from a constant height.

Why (docs/r14/evidence/f2/placement-diagnosis.md): ANCHORS['trousers']['z_top'] = 1.02 registered the generation's sash top at the under-garment seam height; the generation's crotch then landed 9.6 cm below the body's and
the planar cut left the rim 16 cm below the navel.  Here the vertical registration is a TWO-LANDMARK one (cuff bottom and crotch) and the waistband height is a fraction of the body's own cuff-to-crotch length.

Assumptions (state them, they do not transfer silently):
  * CROTCH_FRAC_GEN: the crotch of the GENERATION sits at 0.667 of its cuff-to-top height.  Read from the approved sheet B2 (crotch 1.00, sash top 1.50 in cuff-to-crotch units) and checked on the generation itself
    (with z_top = 1.1655 its crotch lands at 0.829 against the body's 0.832).  A different generation must re-measure it.
  * RIM_R = 1.34 cuff-to-crotch lengths above the cuff is the NAVEL height of THIS stylised body (navel 1.058 m, one board pixel measurement, +-0.01); the rim is NAVEL_OVER above it.  The lod mesh has no navel geometry,
    so the navel is not derivable from the mesh: it is a cross-check recorded in the receipt, never an input.
  * The body is level (z up), symmetric, with a tail part that is excluded from the crotch search.
A new avatar re-measures z_cuff, z_crotch and the navel ratio; nothing here is a verdict about any other body.
"""
from __future__ import annotations

import numpy as np

CROTCH_FRAC_GEN = 0.667          # generation crotch height as a fraction of (z_top - z_bottom)       [measured: sheet B2 + generation front view, +-0.01]
RIM_R = 1.34                     # navel, in cuff-to-crotch lengths above the cuff                    [measured on lod-z2: 1.058 m]
NAVEL_OVER = 0.007               # the trousers rim stands this far above the navel (m)
NAVEL_CROSSCHECK_M = 1.058       # board pixel measurement (placement-diagnosis.md), CROSS-CHECK ONLY
SASH_HEM_R, SASH_TOP_R = 1.31, 1.50


def body_landmarks(BV, parts, z_cuff):
    """z_crotch: the lowest vertex on the midline (|x| < 12 mm) of the thighs/torso, tail excluded.  Returns the landmark dict with the derivation."""
    m = (parts["thighs"] | parts["torso"]) & ~parts["tail"] & (np.abs(BV[:, 0]) < 0.012)
    z_crotch = float(BV[m][:, 2].min())
    leg = z_crotch - z_cuff
    z_navel = z_cuff + RIM_R * leg
    z_rim = z_navel + NAVEL_OVER
    z_top_reg = z_cuff + leg / CROTCH_FRAC_GEN
    return {"z_cuff": float(z_cuff), "z_crotch": z_crotch, "leg_m": float(leg), "z_navel_formula": float(z_navel), "z_rim": float(z_rim), "z_top_reg": float(z_top_reg),
            "sash_hem_expected": float(z_cuff + SASH_HEM_R * leg), "sash_top_expected": float(z_cuff + SASH_TOP_R * leg),
            "navel_crosscheck_m": NAVEL_CROSSCHECK_M, "navel_formula_minus_crosscheck_mm": float((z_navel - NAVEL_CROSSCHECK_M) * 1000.0),
            "constants": {"CROTCH_FRAC_GEN": CROTCH_FRAC_GEN, "RIM_R": RIM_R, "NAVEL_OVER": NAVEL_OVER},
            "derivation": "z_crotch = lowest thighs/torso vertex with |x|<12 mm (tail excluded); z_navel = z_cuff + 1.34*(z_crotch - z_cuff); z_rim = z_navel + 7 mm; z_top_reg = z_cuff + leg/0.667"}


# ---- f4: PIECEWISE registration (Sculpt Master order 2026-10-24, round 2) -----------------------------------------------------------------------------------------------------------------------------------
# The f3 landmark registration scaled the whole generation uniformly (0.5254 vs 0.4493 in D), which stretched the cuff zone ~17 % vertically (left cuff ring 6.9 mm against a 2-6 mm band, depth ratio 1.454 at z 0.25).
# The map below keeps the cuff and the ankle gather at the ORIGINAL scale s0 (as in D) and spends the extra height where the landmarks need it: the slope moves smoothly (smoothstep) from s0 to k in the thigh/hip zone
# and from k to t across the crotch, with k and t SOLVED so that (a) the generation's crotch lands on the body's crotch and (b) its top lands on z_top_reg (the sash top).  The horizontal scale follows the same
# partition of unity (s0 in the cuff zone, the uniform landmark scale above), so the cuff ring keeps its D diameter.
# Assumptions/limits: the generation's crotch is at CROTCH_FRAC_GEN of its height (see above); the cuff zone ends at z_a (registered, D scale) and the blend is as wide as w1/w2 (generation units); a generation with a
# different layout re-measures all four.  The map is monotone iff k, t > 0 (checked: ValueError otherwise).
def piecewise_registration(z_bottom, z_top_anchor, gen_height, z_crotch_body, z_top_reg, z_a=0.30, w1=0.40, w2=0.30, crotch_frac=CROTCH_FRAC_GEN, n=40001):
    """Returns {'u': knots (generation height above its lowest point, native units), 'z': registered heights, 's_xy': horizontal scale at each knot, 'k','t','s0','s_ref', params}.
    z_top_anchor: the height the OLD anchors put the generation's top at (1.02): s0 = (z_top_anchor - z_bottom)/gen_height is the cuff-zone scale of candidate D."""
    U = float(gen_height)
    s0 = (z_top_anchor - z_bottom) / U
    s_ref = (z_top_reg - z_bottom) / U
    uc = crotch_frac * U
    ua = (z_a - z_bottom) / s0
    ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0.0, 1.0))
    u = np.linspace(0.0, U, n)
    S1 = ss((u - ua) / w1)
    A = 1.0 - S1
    S2 = ss((u - (uc - w2 / 2)) / w2)
    B, C = S1 * (1 - S2), S1 * S2
    cum = lambda f: np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(u))])
    IA, IB, IC = cum(A), cum(B), cum(C)
    ic = int(np.searchsorted(u, uc))
    M = np.array([[IB[ic], IC[ic]], [IB[-1], IC[-1]]])
    rhs = np.array([z_crotch_body - z_bottom - s0 * IA[ic], z_top_reg - z_bottom - s0 * IA[-1]])
    k, t = (float(x) for x in np.linalg.solve(M, rhs))
    if k <= 0 or t <= 0:
        raise ValueError("piecewise registration is not monotone (k=%.3f, t=%.3f)" % (k, t))
    z = z_bottom + s0 * IA + k * IB + t * IC
    sxy = s0 + (s_ref - s0) * S1
    return {"u": u[::100].tolist(), "z": z[::100].tolist(), "s_xy": sxy[::100].tolist(), "k": k, "t": t, "s0": float(s0), "s_ref": float(s_ref), "u_crotch": float(uc), "u_a": float(ua),
            "params": {"z_a": z_a, "w1": w1, "w2": w2, "crotch_frac": crotch_frac, "z_top_anchor": z_top_anchor}, "z_crotch_check": float(np.interp(uc, u, z)), "z_top_check": float(z[-1])}


def apply_piecewise(V, zmin, pw, cx, cy, y0):
    """Register generation vertices V with the piecewise map pw (from piecewise_registration): z through the map, x/y about the generation centre scaled by the local horizontal scale."""
    u = V[:, 2] - zmin
    uu, zz, ss_ = np.asarray(pw["u"]), np.asarray(pw["z"]), np.asarray(pw["s_xy"])
    s = np.interp(u, uu, ss_)
    return np.stack([(V[:, 0] - cx) * s, (V[:, 1] - cy) * s + y0, np.interp(u, uu, zz)], axis=1)
