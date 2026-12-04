"""Fixtures for the intent-driven placement checks (tools/phase/intent_checks.py) and the repair bound (tools/phase/repair_bound.py): synthetic variants of Lord Z's OWN body (R5, zero credits), known-good body-offset shells built from the
landmarks the checks re-derive, rigid frame transforms, and the defective variants of the acceptance table.  The trousers_fixtures builders are reused by import; the one builder whose constants are world heights (sheet_following_shell)
is re-stated here with its start height tied to the body's landmarks.  Files outside the repository are located through trousers_fixtures and reported absent (tests skip; they never pass without the file)."""
from __future__ import annotations

import numpy as np

from tests.unit.pipeline import trousers_fixtures as X
from tools.phase import b2_sheet_profile as SHEET
from tools.phase import intent_checks as IC
from tools.phase import s6_hybrid as HY
from tools.phase import silhouette as SIL



def _record_leg_units():
    """The landmark-bound heights the known-good garment is built to, READ FROM THE APPROVED RECORD (contracts/components/lord-z/intent/trousers.json), not restated: the planar rim (leg units), the end of the sheet-governed zone A and the
    start of the fitted zone C.  2026-10-24: these replace the navel-level rim 1.34 leg units + 7 mm and the 0.772 billow end, which encoded the superseded placement."""
    it = IC.load_intent("trousers")
    rim = next(a for a in it["anchors"] if a["id"] == "trousers-rim")["derived_from"]["factor"]["value"]
    reg = {r["id"]: r for r in it["regions"]}
    return rim, reg["billow-legs"]["extent"]["to"]["value"], reg["fitted-waistband"]["extent"]["from"]["value"]


RIM_LEG, ZONE_A_END_LEG, ZONE_C_START_LEG = _record_leg_units()
DESIGNED_OFFSET_M = 0.0                  # the record's rim anchor has no designed offset (the factor IS the planar rim height)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def variant_body(BV, parts, leg=1.0, torso=1.0, xy=1.0):
    """A synthetic variant of the body: heights below the crotch scaled by `leg`, heights above it by `torso`, plan scaled by `xy` (about the origin).  Landmarks are NOT copied: the checks re-derive them from the result."""
    BV = np.asarray(BV, float)
    zc = IC.TI.crotch_z(BV, parts)
    out = BV.copy()
    z = BV[:, 2]
    out[:, 2] = np.where(z <= zc, z * leg, zc * leg + (z - zc) * torso)
    out[:, :2] *= xy
    return out


def world_transform(P, yaw_deg, shift):
    t = np.radians(yaw_deg)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])
    return np.asarray(P, float) @ R.T + np.asarray(shift, float)


def good_shell(BV, BF, parts, lm, sheet_contract=None, rim_extra_m=DESIGNED_OFFSET_M, cuff_shift_leg=0.0):
    """The known-good trousers of a body: the hugging body-offset shell (3.8 mm, tail faces dropped = the tail port) whose OUTER side bulges outward to follow the B2 sheet profile below the billow end (0.772 leg units), clipped at
    the cuff landmark and at the rim landmark + designed offset.  Only the outer half of each leg moves (and only outward), so the cloth stays outside the body (a uniform lateral scale, as trousers_fixtures.sheet_following_shell does,
    pulls the inner thigh into the body).  All heights come from `lm` (re-derived per body); nothing is a lod-z2 height."""
    c = sheet_contract or SHEET.load_contract()
    leg, zc = lm["leg"], lm["z_cuff"]
    z_end = zc + ZONE_A_END_LEG * leg
    z_c0 = zc + ZONE_C_START_LEG * leg
    z_rim = zc + RIM_LEG * leg + rim_extra_m
    V, F = X.subdivide(*X.offset_shell(BV, BF, parts, 0.0038, z0=zc + cuff_shift_leg * leg, z1=z_rim), levels=2)
    zs = np.round(np.arange(zc + 0.10 * leg, z_c0 + 0.02, 0.002), 3)
    ext = SIL.slice_extents(V, F, zs)
    hwb = 0.5 * (ext["xmax"] - ext["xmin"])
    hw, u = SHEET.sheet_at(c, (zs - zc) / leg)
    tol = SHEET.tolerance_leg(c, hw, u)
    target = (hw - 0.3 * tol) * leg                                                   # inside the lower part of the band
    delta = np.where(np.isfinite(target), np.maximum(target - hwb, 0.0), 0.0)
    zq = np.clip(V[:, 2], zs[0], zs[-1])
    d = np.interp(zq, zs, delta) * (1.0 - smoothstep((V[:, 2] - z_end) / (z_c0 - z_end)))                  # the bulge eases out over the record's gather corridor (zone B), reaching the body offset where zone C starts
    h = np.interp(zq, zs, hwb)
    wx = smoothstep((np.abs(V[:, 0]) - 0.5 * h) / (0.4 * h))
    V = V + HY.vertex_normals(V, F) * (wx * d)[:, None]                                  # along the outward normal, never tangentially
    return V, F


class Case:
    """A body (in its natural frame) with its re-derived landmarks and the known-good garment."""

    def __init__(self, name, BV, BF, parts, intent):
        self.name, self.BF, self.parts, self.intent = name, BF, parts, intent
        fr = IC.BodyFrame.from_body(BV, parts)
        self.BV = fr.apply(BV)
        self.lm = IC.body_landmarks(self.BV, BF, parts)
        self.V, self.F = good_shell(self.BV, BF, parts, self.lm)

    def run(self, V=None, F=None, yaw=0.0, shift=(0.0, 0.0, 0.0), include=IC.CHECKS, **kw):
        V = self.V if V is None else V
        F = self.F if F is None else F
        BV = world_transform(self.BV, yaw, shift)
        r = IC.run_checks(self.intent, BV, self.BF, self.parts, world_transform(V, yaw, shift), F, include=include, **kw)
        return r


VARIANTS = (("lod-z2", dict()), ("legs+12%/torso-8%", dict(leg=1.12, torso=0.92)), ("legs-10%/torso+15%/height", dict(leg=0.90, torso=1.15, xy=1.04)))
FRAMES = (("identity", 0.0, (0.0, 0.0, 0.0)), ("yaw37+shift", 37.0, (0.37, -1.2, 0.8)), ("yaw-141+shift", -141.0, (-2.0, 0.6, -0.3)))


def build_cases(intent):
    BV, BF, parts, _ = X.load_body()
    return [Case(n, variant_body(BV, parts, **kw), BF, parts, intent) for n, kw in VARIANTS]


# ---------------------------------------------------------------- defects (each returns (V, F) built from a Case's known-good garment) ----------------------------------------------------------------
def low_waist(case, drop_m=0.05):
    return X.clip_z(case.V, case.F, z1=case.lm["z_cuff"] + RIM_LEG * case.lm["leg"] + DESIGNED_OFFSET_M - drop_m)


def widen_billow(case, extra_m=0.03):
    """A wrong-width garment: the outer side of each leg pushed outward along the vertex normals by up to `extra_m` across 0.2-0.7 leg units (outward only, so the cloth stays outside the body: width is the only fault)."""
    lm = case.lm
    t = (case.V[:, 2] - lm["z_cuff"]) / lm["leg"]
    bump = smoothstep((t - 0.15) / 0.1) * (1 - smoothstep((t - 0.65) / 0.1))
    vn = HY.vertex_normals(case.V, case.F)
    wx = np.clip(np.sign(case.V[:, 0]) * vn[:, 0], 0.0, 1.0) ** 2                      # only surface facing laterally outward moves: the inner thighs never push into each other
    return case.V + vn * (extra_m * bump * wx)[:, None], case.F


def raised_cuff(case, by_leg=0.06):
    return X.clip_z(case.V, case.F, z0=case.lm["z_cuff"] + by_leg * case.lm["leg"])


def lowered_cuff(case, by_leg=0.06):
    return good_shell(case.BV, case.BF, case.parts, case.lm, cuff_shift_leg=-by_leg)


def _welded(V, F):
    W, _, G = IC.TI.weld(V, F)
    return W, G


def seal_loop(case, which):
    """Cap one boundary loop with a fan around its centroid.  `which`: 'tail' | 'hem-left' | 'hem-right' | 'waist'."""
    ctx = IC.Context(case.intent, case.BV, case.BF, case.parts, case.V, case.F)
    W, loops = IC._loops(ctx)
    assign, _, info = IC._match_loops(ctx, W, loops)
    key = {"tail": "tail-opening", "waist": "waist"}.get(which, which)
    loop = loops[assign[key]]
    hub = W[loop].mean(0)
    V = np.vstack([W, hub])
    h = len(V) - 1
    fan = [[loop[i], loop[(i + 1) % len(loop)], h] for i in range(len(loop))]
    return V, np.vstack([ctx.F if False else _weld_faces(case), np.array(fan)])


def _weld_faces(case):
    return _welded(case.V, case.F)[1]


def lens_across_leg(case, side=1.0, at_leg=0.05, frac=1.1):
    """A closed thin lens across the lumen of one leg `at_leg` leg units above the cuff landmark: the boundary loop at the hem stays, the passage is blocked."""
    ctx = IC.Context(case.intent, case.BV, case.BF, case.parts, case.V, case.F)
    W, loops = IC._loops(ctx)
    assign, _, info = IC._match_loops(ctx, W, loops)
    x = info[assign["hem-left" if side > 0 else "hem-right"]]
    c = np.array(x["centroid"])
    r = x["plan_extent"] / 4.0 * frac
    z = case.lm["z_cuff"] + at_leg * case.lm["leg"]
    n = 32
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th), np.full(n, z)]
    top, bot = np.array([c[0], c[1], z + 0.002]), np.array([c[0], c[1], z - 0.002])
    V = np.vstack([case.V, ring, top, bot])
    base = len(case.V)
    F = [[base + i, base + (i + 1) % n, base + n] for i in range(n)] + [[base + (i + 1) % n, base + i, base + n + 1] for i in range(n)]
    return V, np.vstack([case.F, np.array(F)])


def punch_hole(case, z_leg=0.5, radius=0.012):
    """Delete the faces of the garment within `radius` of the front of the left leg at the given height (leg units): a hole in the cloth, an unexpected passage."""
    z = case.lm["z_cuff"] + z_leg * case.lm["leg"]
    pt = case.V[(np.abs(case.V[:, 2] - z) < 0.004) & (case.V[:, 0] > 0.05) & (case.V[:, 0] < 0.2)]
    p = pt[np.argmin(pt[:, 1])]
    cen = case.V[case.F].mean(1)
    return case.V, case.F[np.linalg.norm(cen - p, axis=1) > radius]


def add_rigid_blob(case, z_leg=1.24, radius=0.012):          # 1.24 leg units = 0.99 m on lod-z2: inside zone C (the record puts the gather corridor at 0.78-0.95 m), so the gem is not read as a ledge of the corridor
    """A rigid accessory (a gem): a small closed octahedron-sphere on the hip surface at the given height, appended to the garment.  Returns (V, F, vertex index array of the gem)."""
    z = case.lm["z_cuff"] + z_leg * case.lm["leg"]
    pt = case.V[(np.abs(case.V[:, 2] - z) < 0.004) & (case.V[:, 0] > 0.1)]
    p = pt[np.argmax(pt[:, 0])] + np.array([radius + 0.005, 0, 0])
    gv, gf = _icosphere(radius)
    V = np.vstack([case.V, gv + p])
    idx = np.arange(len(case.V), len(V))
    return V, np.vstack([case.F, gf + len(case.V)]), idx


def _icosphere(r):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return X.subdivide(v * r, f, 1)


def tube_mesh(radius, z0, z1, nz=12, nth=72, outward=True):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    zs = np.linspace(z0, z1, nz)
    V = np.array([[radius * np.cos(t), radius * np.sin(t), z] for z in zs for t in th])
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b = i * nth + j, i * nth + (j + 1) % nth
            c, d = a + nth, b + nth
            F += ([[a, b, c], [b, d, c]] if outward else [[a, c, b], [b, c, d]])
    return V, np.array(F)
