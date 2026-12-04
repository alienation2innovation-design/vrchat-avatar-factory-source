"""Lord Z trousers instruments that see what Gary sees (2026-10-24 correction): the waistband placement, the whole-garment silhouette, the final-bytes tail rim and the raw-source evidence.

Why these exist.  Candidate D passed 9 of 10 gates while Gary saw "big bulges out the sides" and "so far down the waist".  The old gates looked somewhere else (diagnoses: docs/r14/evidence/f2/placement-diagnosis.md,
bulge-diagnosis.md, t8-investigation.md): T7/T8 sampled z 0.79-0.90 only, nothing measured where the rim is, T5 compared the mesh to an intermediate that had already been reshaped, and T3 read the number the
rim hold wrote at stage time, not the final bytes.  Every gate here is measured on the FINAL mesh (V, F of trousers.npz) and bound to body landmarks; none reads a parameter or a stage value as its measurement.

Every gate returns {"pass": bool, "status": "PASS" | "FAIL" | "UNMEASURED", ...}.  UNMEASURED (a needed input is absent, or does not describe these bytes) is NEVER a pass.

  landmarks(BV, parts, z_cuff)             z_cuff, z_crotch, leg, intended rim, rim ceiling, expected sash hem (leg units)
  rim_profile(V, F, ...)                   the waist rim loop of the final mesh, lowest and highest rim height in every one of 36 sectors
  waistband_placement(V, F, lm)            T6: every sector's rim >= intended - 10 mm and <= ceiling (sash absent)
  sash_overlap(rim, lm, sash_V, sash_F)    T13: the trousers' rim lies >= 20 mm above the sash's lower hem in every sector (UNMEASURED without a sash)
  tail_rim_final_bytes(V, F, BV, BF, parts, rec)  T3: the tail-port rim located on the final mesh, its clearance re-measured
  silhouette_gates(V, F, BV, BF, parts, raw, lm, zones)  T10 excess over the larger of (body + hug, raw source) in the declared fitted-waistband zone only, T11 slope of that excess (a ledge)
  declared_zones(receipt, lm)              the fitted-waistband / billow zone split, derived from the receipt's hybrid law and recorded with its derivation (ruling 3)
  billow_sheet_profile(...)                T14 every billow height's lateral half-width within the B2 sheet profile +- tolerance (contracts/pipeline/b2-sheet-profile.json); depth UNMEASURED (no side view)
  crotch_profile(V, F, lm)                 T12 a bridged crotch is the sheet's design; cloth across the thigh gap below the body crotch apex is a web (ruling 2)
  sample_excess(...)                       T10b per-sample standoff minus what the body needs (raw source standoff or the hug), on the repaired outer-envelope ray measure
  raw_source_evidence(V, F, raw)           distance of the final mesh to the RAW height-aligned source (source preservation; evidence, not a fit-correctness gate)
  aligned_raw_source(receipt)              the generation re-aligned exactly as the receipt's registration (height anchors only), sha-checked

LIMITS ARE PROPOSALS: the constants below are new (no earlier gate existed), derived from the landmarks and from the approved sheet and raw source (never from D), and are declared in the report for ratification.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.phase import b2_sheet_profile as SHEET
from tools.phase import crotch_junction as CJ
from tools.phase import s6_hybrid as HY
from tools.phase import s6_shell as SH
from tools.phase import silhouette as SIL

# ---- landmark rule (leg units: 0 = cuff bottom, 1 = crotch) ---------------------------------------------------------------------------------------------------------------------------------------------------
# Measured on Lord Z (lod-z2): cuff 0.164-0.165, crotch 0.832, leg 0.668.  The approved sheet B2 (front view, +-10 px) puts the sash hem at R = 1.31 (centre) / 1.35 (hips), the sash top at 1.50 and the navel at 1.34;
# the generation reproduces the sheet's vertical proportions (raw source: sash hem 1.31, top 1.50).  Uncertainty +-5 % on R, about +-3 cm on every height (placement-diagnosis section 2).
R_RIM = 1.34                    # intended trouser rim = navel level (navel render-read 1.058 = R 1.34 on lod-z2; the board pixel read is a cross-check, never the gate input)
R_SASH_HEM = 1.31
R_SASH_TOP = 1.50
RIM_TOL_BELOW_M = 0.010         # the rim may sit this far below the intended height (the lead's tolerance; tighter than the +-3 cm landmark uncertainty on purpose: the gate pins design intent, Gary judges appearance)
RIM_CEIL_BELOW_SASH_TOP_M = 0.040   # the rim must stay at least this far below the sash top (a rim hidden under the band, never poking out of its top)
SASH_OVERLAP_MIN_M = 0.020      # the rim lies this far above the sash's lower hem
LANDMARK_UNCERTAINTY_M = 0.03
NAVEL_RENDER_READ_M = 1.058     # lod-z2 board pixel read, +-0.01 (the mesh has no navel geometry); recorded as a cross-check only
NSEC = 36

# ---- silhouette limits (PROPOSED) ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
HUG_MM = 3.8                    # garment-production 2.2.0 off_m: what a hugging surface stands off the body
Z_EXCESS_LO = 0.55              # excess / slope / per-sample band start; the hips and the hoop live at 0.55-0.80
Z_SLOPE = (0.55, 0.80)
Z_RATIO_LO = 0.25
EXCESS_CAP_MM = 12.0            # per side: twice the worst disagreement between the raw source and the approved sheet silhouette (1-3 % of a ~0.40 m width = 4-12 mm full width, <= 6 mm per side)
SLOPE_BODY_MARGIN = 0.15        # zone B slope: the garment may be this much steeper than the body's own outline (visual_defects.BODY_SLOPE_MARGIN, restated; a test pins them equal)
SLOPE_LIMIT = 0.62              # mm of half-width per mm of height.  The body's own hugging profile reaches ~0.5 (z 0.71-0.73); 0.62 leaves 0.12 for the smoothing the offset needs; D reads 1.82, the sheet/raw source <= 0.3
RATIO_TOL = 0.06                # full width / depth over the reference max(raw source, body + 2 hug): twice the 3 % sheet-vs-source agreement
SAMPLE_EXCESS_CAP_MM = EXCESS_CAP_MM
KEEP_PARTS = ("thighs", "lower-legs", "torso")      # the body the garment dresses (arms hang clear of it; the tail has its own port)


def _status(ok, measured=True):
    return ("PASS" if ok else "FAIL") if measured else "UNMEASURED"


def unmeasured(why, **extra):
    return {"pass": False, "status": "UNMEASURED", "problem": why, **extra}


# ---- landmarks --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def crotch_z(BV, parts):
    """Lowest midline (|x| < 10 mm) vertex of the thighs/torso, tail left out: the crotch apex (lod-z2: 0.8318).  None when the body has no such vertex."""
    BV = np.asarray(BV, float)
    try:
        m = (parts["thighs"] | parts["torso"]) & ~parts["tail"] & (np.abs(BV[:, 0]) < 0.010)
    except KeyError:
        return None
    return float(BV[m, 2].min()) if m.any() else None


def landmarks(BV, parts, z_cuff, anchors=None):
    """Body landmarks and the rim target of T6 / the expected band of T13.  Without `anchors` (historical candidates) the rim target is the superseded navel formula (R_RIM, floor -10 mm, ceiling sash top - 40 mm), unchanged.
    With `anchors` = the VERIFIED intent record's resolved heights {'rim_intended', 'rim_floor', 'rim_ceiling'[, 'sash_hem', 'sash_top']} (tools/phase/intent_plan.verify_receipt_intent) the rim target, its floor and its ceiling are the record's
    anchors and no navel/landmark constant is read."""
    zc = crotch_z(BV, parts)
    if zc is None or not zc > z_cuff:
        return None
    leg = zc - z_cuff
    sash_top = z_cuff + R_SASH_TOP * leg
    rim = z_cuff + R_RIM * leg
    out = {"z_cuff": float(z_cuff), "z_crotch": zc, "leg": leg, "z_rim_intended": rim, "z_rim_floor": rim - RIM_TOL_BELOW_M, "z_sash_top": sash_top, "z_rim_ceiling": sash_top - RIM_CEIL_BELOW_SASH_TOP_M,
           "z_sash_hem_expected": z_cuff + R_SASH_HEM * leg, "units": {"rim": R_RIM, "sash_hem": R_SASH_HEM, "sash_top": R_SASH_TOP}, "uncertainty_m": LANDMARK_UNCERTAINTY_M,
           "navel_cross_check_m": NAVEL_RENDER_READ_M, "navel_minus_intended_m": NAVEL_RENDER_READ_M - rim, "rim_source": "navel formula (historical, superseded)"}
    if anchors:
        out.update({"z_rim_intended": float(anchors["rim_intended"]), "z_rim_floor": float(anchors["rim_floor"]), "z_rim_ceiling": float(anchors["rim_ceiling"]),
                    "navel_minus_intended_m": NAVEL_RENDER_READ_M - float(anchors["rim_intended"]), "rim_source": "intent record anchors (value + evidence + confidence in the record)"})
        if anchors.get("sash_hem") is not None:
            out["z_sash_hem_expected"] = float(anchors["sash_hem"])
        if anchors.get("sash_top") is not None:
            out["z_sash_top"] = float(anchors["sash_top"])
    return out


# ---- the final mesh's rim -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def weld(V, F, tol=1e-6):
    key = np.round(np.asarray(V, float) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return np.asarray(V, float)[first], inv, inv[np.asarray(F)]


def _dense(P, k=12):
    return np.vstack([P + (np.roll(P, -1, axis=0) - P) * s for s in np.linspace(0, 1, k, endpoint=False)])


def loops_of(V, F, min_len=8):
    W, _, G = weld(V, F)
    return W, [l for l in SH.boundary_loops(G) if len(l) >= min_len]


def rim_profile(V, F, min_z=0.5, nsec=NSEC):
    """The waist rim of the final mesh: of the boundary loops above `min_z` (the cuffs and a tail-port hole are smaller), the one with the widest plan extent.  Per sector of the loop's own plan centre: the lowest and the
    highest rim height (edges densified, not just vertices).  `empty_sectors` > 0 means the loop does not ring the body."""
    W, loops = loops_of(V, F)
    cand = [l for l in loops if W[l][:, 2].mean() > min_z]
    if not cand:
        return None
    loop = max(cand, key=lambda l: float(np.ptp(W[l][:, 0]) + np.ptp(W[l][:, 1])))
    p = _dense(W[loop])
    c = W[loop][:, :2].mean(0)
    sec = ((np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    lo = np.array([p[sec == s, 2].min() if (sec == s).any() else np.nan for s in range(nsec)])
    hi = np.array([p[sec == s, 2].max() if (sec == s).any() else np.nan for s in range(nsec)])
    return {"loop_vertices": int(len(loop)), "plan_centre": [float(c[0]), float(c[1])], "sector_min_z": lo, "sector_max_z": hi, "empty_sectors": int(np.isnan(lo).sum()), "z_min": float(np.nanmin(lo)), "z_max": float(np.nanmax(hi))}


def waistband_placement(V, F, lm):
    """T6.  The trousers alone (sash absent) must reach the intended waist: the rim of the FINAL mesh is >= z_rim_intended - 10 mm in every one of the 36 sectors and <= the ceiling (sash top - 40 mm).  The measurement is the
    rim loop's actual height all round; no parameter, receipt value or band cut height is read."""
    if lm is None:
        return unmeasured("the body landmarks (cuff, crotch) could not be derived")
    rim = rim_profile(V, F, min_z=lm["z_cuff"] + 0.5 * lm["leg"])
    if rim is None:
        return unmeasured("no waist rim loop above the knee on the final mesh")
    short = np.where(rim["sector_min_z"] < lm["z_rim_floor"])[0]
    high = np.where(rim["sector_max_z"] > lm["z_rim_ceiling"])[0]
    ok = bool(rim["empty_sectors"] == 0 and not len(short) and not len(high))
    return {"pass": ok, "status": _status(ok), "rim_z_min_m": rim["z_min"], "rim_z_max_m": rim["z_max"], "rim_z_by_sector_min_m": [round(float(x), 4) for x in rim["sector_min_z"]], "intended_m": lm["z_rim_intended"], "floor_m": lm["z_rim_floor"], "ceiling_m": lm["z_rim_ceiling"],
            "shortfall_m": float(max(0.0, lm["z_rim_floor"] - rim["z_min"])), "sectors_below_floor": int(len(short)), "sectors_above_ceiling": int(len(high)), "empty_sectors": rim["empty_sectors"], "loop_vertices": rim["loop_vertices"], "landmarks": lm}


def sash_overlap(V, F, lm, sash_V=None, sash_F=None, sash_hem_z=None):
    """T13.  The trousers' rim must be hidden under the sash band: in every sector rim_min - sash_hem_max >= 20 mm.  The sash hem is the sash piece's own lower waist boundary loop (the lowest loop that rings the
    waist above 0.9 leg units), or an explicit per-sector array.  A closed-solid sash has no boundary loop: UNMEASURED, never a pass; with no sash at all it is UNMEASURED ('N/A: no sash piece')."""
    if lm is None:
        return unmeasured("no landmarks")
    rim = rim_profile(V, F, min_z=lm["z_cuff"] + 0.5 * lm["leg"])
    if rim is None or rim["empty_sectors"]:
        return unmeasured("the trousers' rim is not a closed ring")
    if sash_hem_z is not None:
        hem = np.asarray(sash_hem_z, float)
        if hem.shape != (NSEC,) or not np.isfinite(hem).all():
            return unmeasured("sash_hem_z must give a finite hem height for each of the %d sectors" % NSEC)
        src = "explicit"
    elif sash_V is None:
        return unmeasured("N/A: no sash piece supplied (never a pass by absence)", expected_hem_m=lm["z_sash_hem_expected"])
    else:
        sw, loops = loops_of(sash_V, sash_F)
        ring = [l for l in loops if sw[l][:, 2].mean() > lm["z_cuff"] + 0.9 * lm["leg"] and np.ptp(sw[l][:, 0]) + np.ptp(sw[l][:, 1]) > 0.3]
        if not ring:
            return unmeasured("the sash has no lower waist boundary loop (a closed solid): pass the hem per sector", expected_hem_m=lm["z_sash_hem_expected"])
        loop = min(ring, key=lambda l: float(sw[l][:, 2].mean()))
        p = _dense(sw[loop])
        sec = ((np.arctan2(p[:, 1] - rim["plan_centre"][1], p[:, 0] - rim["plan_centre"][0]) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
        hem = np.array([p[sec == s, 2].max() if (sec == s).any() else np.nan for s in range(NSEC)])
        if not np.isfinite(hem).all():
            return unmeasured("the sash hem does not ring all %d sectors" % NSEC)
        src = "sash boundary loop"
    ov = rim["sector_min_z"] - hem
    ok = bool(ov.min() >= SASH_OVERLAP_MIN_M)
    return {"pass": ok, "status": _status(ok), "overlap_min_m": float(ov.min()), "overlap_required_m": SASH_OVERLAP_MIN_M, "hem_source": src, "sash_hem_max_m": float(np.max(hem)), "expected_hem_m": lm["z_sash_hem_expected"]}


BAND_CLASS = "band"
RIM_BELOW_BAND_TOP_M = 0.005     # no trouser fabric shows above the band: the rim stays this far under the band's upper edge in every sector


def sash_band_overlap(V, F, lm, sash_V=None, sash_F=None, face_class=None, band_class=BAND_CLASS):
    """T13 on the OWNED sash band (placement-reconciliation.md section 3, 2026-10-24).  `face_class` names the owner class of every sash face; only faces of `band_class` (the wrapped annulus that closes around the
    torso) define the hem and the top.  Tails, banner, knot cord, drape and flaps are other classes and never move either number: the hem the earlier T13 and the hem report measured on B2 was the lower edge of the
    trousers sheet's green swag, a catenary that is lowest at the front centre and rises 47 mm toward the hips and back, not the level black band the sash component owns.
    Per 10-degree sector of the rim's own plan centre: hem_s = the band's lower boundary at its highest point in the sector (the worst case for hiding), top_s = the band's upper boundary at its lowest point.
    PASS needs, in all 36 sectors, rim_min - hem >= 20 mm (hidden under the band) AND rim_max <= top - 5 mm (nothing of the trousers shows above the band: the one-sided T13 could not see a rim standing above the top).
    UNMEASURED, never a pass: no class array of the right length, an unnamed (None/empty) class on any face, no band faces, a band that is not an annulus (two ring loops), or one that does not ring all 36 sectors."""
    if lm is None:
        return unmeasured("no landmarks")
    rim = rim_profile(V, F, min_z=lm["z_cuff"] + 0.5 * lm["leg"])
    if rim is None or rim["empty_sectors"]:
        return unmeasured("the trousers' rim is not a closed ring")
    if sash_V is None or sash_F is None or face_class is None:
        return unmeasured("N/A: no sash piece with a face-class array supplied (never a pass by absence)", expected_hem_m=lm["z_sash_hem_expected"])
    cls = np.asarray(face_class, dtype=object)
    if cls.shape != (len(sash_F),):
        return unmeasured("face_class must name the owner class of each of the %d sash faces (got %s)" % (len(sash_F), cls.shape))
    if any(c is None or str(c).strip() == "" for c in cls):
        return unmeasured("the sash has faces without an owner class: the band cannot be separated from tails, drape and flaps by guessing")
    mask = np.array([str(c) == band_class for c in cls])
    if not mask.any():
        return unmeasured("no face of the sash is classed %r" % band_class)
    sw, loops = loops_of(sash_V, np.asarray(sash_F)[mask])
    ring = [l for l in loops if np.ptp(sw[l][:, 0]) + np.ptp(sw[l][:, 1]) > 0.3]
    if len(ring) != 2:
        return unmeasured("the band faces form %d ring loop(s) above 0.3 m, an annulus has exactly two (lower and upper edge)" % len(ring), band_faces=int(mask.sum()))
    lower, upper = sorted(ring, key=lambda l: float(sw[l][:, 2].mean()))
    cx, cy = rim["plan_centre"]

    def per_sector(loop, red):
        p = _dense(sw[loop])
        sec = ((np.arctan2(p[:, 1] - cy, p[:, 0] - cx) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
        return np.array([red(p[sec == s, 2]) if (sec == s).any() else np.nan for s in range(NSEC)])
    hem = per_sector(lower, np.max)
    top = per_sector(upper, np.min)
    if not (np.isfinite(hem).all() and np.isfinite(top).all()):
        return unmeasured("the band does not ring all %d sectors" % NSEC)
    overlap = rim["sector_min_z"] - hem
    margin = (top - RIM_BELOW_BAND_TOP_M) - rim["sector_max_z"]
    hidden = bool(overlap.min() >= SASH_OVERLAP_MIN_M)
    covered = bool(margin.min() >= 0.0)
    ok = hidden and covered
    other = {str(c): int((cls == c).sum()) for c in sorted(set(cls.tolist()), key=str) if str(c) != band_class}
    return {"pass": ok, "status": _status(ok), "overlap_min_m": float(overlap.min()), "overlap_required_m": SASH_OVERLAP_MIN_M, "sectors_under_overlap": int((overlap < SASH_OVERLAP_MIN_M).sum()),
            "rim_above_band_top_max_m": float(max(0.0, -margin.min())), "sectors_rim_above_band_top": int((margin < 0).sum()), "band_hem_max_m": float(np.max(hem)), "band_hem_min_m": float(np.min(hem)),
            "band_top_min_m": float(np.min(top)), "band_top_max_m": float(np.max(top)), "hem_source": "band-class faces", "faces_by_other_class": other, "band_faces": int(mask.sum())}


# ---- T3 on the final bytes ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def tail_rim_final_bytes(V, F, BV, BF, parts, receipt_tail_rim, lo_mm=2.0, hi_mm=3.5):
    """T3.  The tail-port rim clearance, re-measured on the FINAL bytes.  The rim is LOCATED on the final mesh geometrically, exactly as the rim hold defined it (the boundary loop that reaches the tail root; when the
    receipt says the rim is the notch of the waist rim (`within_m`), its vertices within that plan distance of the root), never by the receipt's vertex indices: those index the mesh BEFORE the UV-seam split and the
    bake, and on a delivered candidate they name unrelated vertices (D: 1 of 20 on a boundary).  Their exact distance to the body must be in [2.0, 3.5] mm.  The hold's own clearance_after_mm (stage time, before the
    floors that follow it) and the receipt's own final-bytes number are carried as information and never gate; a disagreement is flagged (the record is not the live state)."""
    from tools.phase import surface_distance as SD
    t = receipt_tail_rim or {}
    try:
        tail = np.asarray(BV, float)[parts["tail"]]
    except KeyError:
        return unmeasured("the body has no tail part: the tail root is unknown")
    root = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)
    W, loops = loops_of(V, F)
    if not loops:
        return unmeasured("the final mesh has no boundary loop")
    loop = np.asarray(min(loops, key=lambda l: float(np.linalg.norm(W[l] - root, axis=1).min())))
    within = t.get("within_m")
    sel = loop if within is None else loop[np.linalg.norm(W[loop][:, :2] - root[:2], axis=1) <= float(within)]
    if len(sel) < 3:
        return unmeasured("fewer than 3 rim vertices within the root's notch distance", stage_clearance_after_mm=t.get("clearance_after_mm"))
    d = SD.MeshDistance(BV, BF).distance(W[sel]) * 1000.0
    mn, mean, mx = float(d.min()), float(d.mean()), float(d.max())
    ok = bool(mn >= lo_mm and mx <= hi_mm)
    out = {"pass": ok, "status": _status(ok), "clearance_final_bytes_mm": [mn, mean, mx], "limits_mm": [lo_mm, hi_mm], "notch_vertices_found": int(len(sel)), "receipt_notch_vertices": t.get("notch_vertices"), "loop_vertices": int(len(loop)),
           "stage_clearance_after_mm": t.get("clearance_after_mm"), "receipt_clearance_final_bytes_mm": t.get("clearance_final_bytes_mm")}
    rc = t.get("clearance_final_bytes_mm")
    if rc and max(abs(float(a) - float(b)) for a, b in zip(rc, (mn, mean, mx))) > 0.05:
        out["receipt_disagrees_with_final_bytes"] = True
    return out


# ---- raw source -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def aligned_raw_source(receipt):
    """(V, F) of the generation re-aligned exactly as the receipt's registration (height anchors and centring only), or None.  Refused when the file's sha256 is not the receipt's source_sha256."""
    from tools.phase import s6_garment_derive as S6
    from tools.phase import s6t_landmarks as LM
    try:
        glb = Path(receipt["source_path"])
        if not glb.is_file() or hashlib.sha256(glb.read_bytes()).hexdigest() != receipt["source_sha256"]:
            return None
        g = receipt["registration"]
        V, F, _uv, _tex = S6.load_generation(str(glb))
        cx, cy = g["centre_src"]
        pw = g.get("piecewise")
        if pw is not None:
            # Use the same map as the writer; s0 describes neither its interior
            # height mapping nor its varying horizontal scale.
            u, z, s = (np.asarray(pw[k], float) for k in ("u", "z", "s_xy"))
            if (u.ndim != 1 or z.shape != u.shape or s.shape != u.shape or len(u) < 2
                    or not all(np.isfinite(a).all() for a in (u, z, s))
                    or np.any(np.diff(u) <= 0) or np.any(np.diff(z) <= 0) or np.any(s <= 0)):
                return None
            Va = LM.apply_piecewise(V, g["zmin_src"], pw, cx, cy, g["y0"])
        else:
            if ("s_xy" in g) != ("s_z" in g):
                return None
            sx, sz = (g["s_xy"], g["s_z"]) if "s_xy" in g else (g["s0"], g["s0"])
            if not np.isfinite([sx, sz]).all() or sx <= 0 or sz <= 0:
                return None
            Va = np.stack([(V[:, 0] - cx) * sx, (V[:, 1] - cy) * sx + g["y0"], (V[:, 2] - g["zmin_src"]) * sz + g["anchors"]["z_bottom"]], axis=1)
        if not np.isfinite(Va).all():
            return None
        return Va, np.asarray(F, np.int64)
    except (KeyError, OSError, ValueError, TypeError):
        return None


def raw_source_evidence(V, F, raw):
    """Source preservation, distinct from fit correctness: exact distance of the final mesh's surface samples to the RAW height-aligned source.  Reported (p50/p95/max), never a gate: a hugging body-derived fit is
    legitimately far from a billowing source; what matters is that the number is stated beside the fit gates, not hidden behind an intermediate."""
    from tools.phase import s6_refit as RF
    from tools.phase import surface_distance as SD
    if raw is None:
        return {"status": "UNMEASURED", "problem": "the raw height-aligned source could not be rebuilt (file absent or sha256 differs from the receipt)"}
    rec, _P, _d = RF.fidelity(np.asarray(V, float), np.asarray(F), SD.MeshDistance(raw[0], raw[1], per_face=2))
    return {"status": "EVIDENCE", "reference": "raw height-aligned source (not the intermediate fit shell)", **{k: rec[k] for k in ("samples", "p50_mm", "p95_mm", "max_mm")}}


# ---- silhouette -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _ratio_max(a, b):
    ok = np.isfinite(a) & np.isfinite(b) & (b > 1e-6)
    return float(np.max(a[ok] / b[ok])) if ok.any() else None


def _dirs(ext):
    """Outward extent of a section in the four plan directions, in metres: L (+x), R (-x), F (-y), B (+y)."""
    return {"L": ext["xmax"], "R": -ext["xmin"], "F": -ext["ymin"], "B": ext["ymax"]}


def _reference(body, raw, hug_m):
    """Per direction: the extent a garment is entitled to at each height = the larger of (body + hug) and the raw source (the design)."""
    b, r = _dirs(body), (_dirs(raw) if raw is not None else None)
    out = {}
    for k in b:
        bb = b[k] + hug_m
        out[k] = bb if r is None else np.fmax(bb, r[k])
    return out


def silhouette_gates(V, F, BV, BF, parts, raw, lm, zones, hug_mm=HUG_MM):
    """T10 / T11 over the garment (z 0.25 to just under the rim), from exact plane sections of the final mesh, the body (thighs, lower legs, torso) and the raw source.
      T10  excess = garment extent - max(body + hug, raw source), per direction (lateral L/R, front, back): <= 12 mm, ONLY over the declared fitted-waistband zone (z >= zones.fitted_waistband.z_lo, rim - 20 mm).  Below it
           (the billow zones) the source-distance cap does not apply (Sculpt Master ruling 3, 2026-10-24): the B2 sheet profile gates them (billow_sheet_profile).
      T11  slope of that excess over z 0.55-0.80 (per direction, 10 mm steps): <= 0.62 mm/mm (unchanged, whole range: it gates the excess's SLOPE, a ledge).  The half-extent profile's own slope is reported but NOT gated.
    The old T12 width/depth ratio over the raw source is no longer a gate (it is a source-distance cap in the billow zones); its numbers are returned as `_ratio_info` evidence.
    A raw source that could not be rebuilt makes T10/T11 UNMEASURED; a missing declared zone makes T10 UNMEASURED (the zone is the ruling's precondition)."""
    keys = ("T10_silhouette_excess", "T11_profile_slope")
    if raw is None or lm is None:
        why = "the raw height-aligned source could not be rebuilt" if raw is None else "no landmarks"
        return {k: unmeasured(why) for k in keys}
    rim = rim_profile(V, F, min_z=lm["z_cuff"] + 0.5 * lm["leg"])
    if rim is None:
        return {k: unmeasured("no waist rim loop: the garment's height range is unknown") for k in keys}
    z_top = rim["z_min"] - 0.02
    zs = np.round(np.arange(Z_RATIO_LO, z_top + 1e-9, 0.01), 3)
    keep = np.zeros(len(BV), bool)
    for n in KEEP_PARTS:
        keep |= parts[n]
    body = SIL.slice_extents(BV, np.asarray(BF)[keep[BF].all(1)], zs)
    gar = SIL.slice_extents(V, F, zs)
    rw = SIL.slice_extents(raw[0], raw[1], zs)
    hug = hug_mm / 1000.0
    G, REF = _dirs(gar), _reference(body, rw, hug)
    # raw source ends at its own top (the registered sash top); above it the body alone defines the reference
    B = _dirs(body)
    for k in REF:
        REF[k] = np.where(np.isfinite(REF[k]), REF[k], B[k] + hug)
    miss = [float(z) for i, z in enumerate(zs) if not all(np.isfinite(G[k][i]) for k in G)]
    out = {}
    fz = (zones or {}).get("fitted_waistband")
    # T10 (fitted-waistband zone only)
    if fz is None:
        out["T10_silhouette_excess"] = unmeasured("no declared fitted-waistband zone: the cap applies only inside it (Sculpt Master ruling 3)")
    else:
        z_lo10 = max(Z_EXCESS_LO, fz["z_lo"])
        m = zs >= z_lo10 - 1e-9
        below = (zs >= Z_EXCESS_LO) & (zs < z_lo10 - 1e-9)
        exc = {k: (G[k] - REF[k])[m] * 1000.0 for k in G}
        worst = max(((float(np.nanmax(exc[k])), k, float(zs[m][int(np.nanargmax(exc[k]))])) for k in exc))
        gm = [z for z in miss if z >= z_lo10 - 1e-9]
        ok10 = bool(not gm and worst[0] <= EXCESS_CAP_MM)
        out["T10_silhouette_excess"] = {"pass": ok10, "status": _status(ok10, not gm), "cap_mm": EXCESS_CAP_MM, "z_range": [float(zs[m][0]), float(zs[m][-1])], "declared_zone": fz, "max_excess_mm": worst[0], "worst_direction": worst[1], "worst_z": worst[2],
                                        "max_by_direction_mm": {k: float(np.nanmax(exc[k])) for k in exc}, "heights_over_cap": int(sum(int((exc[k] > EXCESS_CAP_MM).sum()) for k in exc)),
                                        "reference": "max(body + %.1f mm hug, raw height-aligned source)" % hug_mm, "unsectioned_heights": gm,
                                        "below_zone_info_max_excess_mm": (float(max(np.nanmax((G[k] - REF[k])[below] * 1000.0) for k in G)) if below.any() else None)}
    # T11: how fast the garment leaves / returns to the reference (a ledge), not how steeply the BODY itself slopes (a hugging garment follows the knee-to-thigh front at 0.9 mm/mm and is correct)
    ms = (zs >= Z_SLOPE[0] - 1e-9) & (zs <= Z_SLOPE[1] + 1e-9)
    ex, sl_half = {}, {}
    for k in G:
        ex[k] = np.fmax(G[k] - REF[k], 0.0)[ms]
        sl_half[k] = np.abs(np.diff(G[k][ms])) / 0.01
    sl = {k: np.abs(np.diff(ex[k])) / 0.01 for k in G}
    smax = max(float(np.nanmax(v)) for v in sl.values())
    sd = max(((float(np.nanmax(sl[k])), k, float(zs[ms][int(np.nanargmax(sl[k]))])) for k in sl))
    gm2 = [z for z in miss if Z_SLOPE[0] <= z <= Z_SLOPE[1]]
    ok11 = bool(not gm2 and smax <= SLOPE_LIMIT)
    out["T11_profile_slope"] = {"pass": ok11, "status": _status(ok11, not gm2), "limit": SLOPE_LIMIT, "z_range": list(Z_SLOPE), "max_slope": smax, "worst_direction": sd[1], "worst_z": sd[2], "max_by_direction": {k: float(np.nanmax(v)) for k, v in sl.items()},
                                "measure": "slope of the garment's outward excess over the reference max(body + hug, raw source), per direction, 10 mm steps", "max_half_extent_slope_info": max(float(np.nanmax(v)) for v in sl_half.values()),
                                "reference_profile_max_slope_info": max(float(np.nanmax(np.abs(np.diff(REF[k][ms])) / 0.01)) for k in REF), "unsectioned_heights": gm2}
    # the former T12: evidence only
    Wg, Dg = gar["xmax"] - gar["xmin"], gar["ymax"] - gar["ymin"]
    Wr, Dr = rw["xmax"] - rw["xmin"], rw["ymax"] - rw["ymin"]
    Wb, Db = body["xmax"] - body["xmin"] + 2 * hug, body["ymax"] - body["ymin"] + 2 * hug
    Wref, Dref = np.where(np.isfinite(Wr), np.fmax(Wr, Wb), Wb), np.where(np.isfinite(Dr), np.fmax(Dr, Db), Db)
    rw_, rd_ = Wg / Wref, Dg / Dref
    out["_ratio_info"] = {"status": "EVIDENCE", "not_a_gate": "source-distance cap retired in the billow zones (ruling 3)", "max_width_ratio": float(np.nanmax(rw_)), "width_ratio_at_z": float(zs[int(np.nanargmax(rw_))]), "max_depth_ratio": float(np.nanmax(rd_)),
                          "depth_ratio_at_z": float(zs[int(np.nanargmax(rd_))]), "reference": "max(raw source, body + 2 hug) full width / depth at identical z", "unsectioned_heights": miss}
    out["_profile"] = {"z": [float(z) for z in zs], "garment_mm": {k: [round(float(x) * 1000, 1) for x in G[k]] for k in G}, "reference_mm": {k: [round(float(x) * 1000, 1) for x in REF[k]] for k in REF}}
    return out


# ---- the declared zone split (Sculpt Master ruling 3) -------------------------------------------------------------------------------------------------------------------------------------------------------
def declared_zones(receipt, lm, z_hi=None):
    """The zone split that decides which cap governs which height, DERIVED from the writer's receipt (never typed here): the fitted-waistband zone runs from the height where the hybrid body-offset law is at full fit up to
    the rim; every height below it down to the cuff (z 0.25) is a billow zone, gated by the B2 sheet profile.
      z_lo = hybrid.z_full  when the law reaches full fit at or below the body's crotch landmark (candidate D: z_full 0.78);
           = hybrid.z_zero  when z_full lies ABOVE the crotch landmark (candidate f3: the hug ramp z_zero 0.80 -> z_full 0.98 is the writer's family switch, its pelvis ring family starts at z_pel_lo 0.795): the zone where the law
             acts at all starts at z_zero, because the receipt's z_full is not a height the fitted waistband begins at.
    Returns None when the receipt carries no hybrid law (the zone cannot be derived; the zone-limited gates are then UNMEASURED, never passed)."""
    if isinstance(receipt, dict) and receipt.get("intent") is not None:            # intent-bound: the zone comes from the approved record, never from the writer's hybrid heights
        ib = intent_binding(receipt, lm)
        return intent_zones(ib["plan"], ib, z_hi) if ib["status"] == "BOUND" else None
    hy = ((receipt or {}).get("registration") or {}).get("hybrid")
    if not hy or hy.get("z_full") is None or lm is None:
        return None
    z_full, z_zero = float(hy["z_full"]), hy.get("z_zero")
    if z_full <= lm["z_crotch"]:
        z_lo, rule = z_full, "hybrid.z_full (the law reaches full fit at or below the body crotch landmark %.4f m)" % lm["z_crotch"]
    elif z_zero is not None:
        z_lo, rule = float(z_zero), "hybrid.z_zero (hybrid.z_full %.3f lies above the body crotch landmark %.4f m, so the law's own starting height bounds the fitted zone)" % (z_full, lm["z_crotch"])
    else:
        return None
    return _zones(z_lo, "receipt", {"hybrid": {k: hy.get(k) for k in ("z_full", "z_zero", "z_pel_lo", "z_leg_hi", "off_m")}, "z_crotch_m": lm["z_crotch"]}, rule, z_hi)


def intent_binding(receipt, lm=None):
    """tools/phase/intent_plan.verify_receipt_intent for this receipt, measured on the caller's landmarks (`lm` from landmarks(), body-derived).  {status: BOUND | UNBOUND | MISMATCH, reasons, plan, anchors}."""
    from tools.phase import intent_plan as IP
    lmx = None if lm is None else {"z_cuff": lm["z_cuff"], "z_crotch": lm["z_crotch"], "leg": lm["leg"]}
    return IP.verify_receipt_intent(receipt, lm=lmx)


def receipt_intent_status(receipt, lm=None):
    """BOUND (the receipt's intent block agrees with the approved record, the component plan that binds it, and the receipt's own hybrid / lobe values), UNBOUND (no intent block: a historical candidate) or MISMATCH
    (the writer redefined something the record owns).  batch_gate decides what UNBOUND may satisfy."""
    return intent_binding(receipt, lm)["status"]


def intent_zones(plan, ib=None, z_hi=None):
    """The zone split of a VERIFIED intent plan: billow = zone A (T14 sheet +- tolerance), ease = zone B (T14 corridor + slope), fitted_waistband = zone C (T7 / T8 / T10 / T10b caps).  source='intent': the zone is not the writer's."""
    z = _zones(plan["zones"]["C"]["z_lo"], "intent", {"plan_sha256": plan["plan_sha256"], "intent_sha256": plan["intent"]["sha256"], "intent": plan["intent"]["path"]},
               "approved intent record (zone C starts where the gather corridor ends; the writer's hybrid heights are echoed and cross-checked, never read)", z_hi)
    z["billow"] = {"z_lo": plan["zones"]["A"]["z_lo"], "z_hi": plan["zones"]["A"]["z_hi"], "gates": ["T14_billow_sheet_profile"], "reference": SHEET.CONTRACT}
    e = plan["shape"]["ease"]
    z["ease"] = {"z_lo": plan["zones"]["B"]["z_lo"], "z_hi": plan["zones"]["B"]["z_hi"], "hug_mm": e["hug_m"] * 1000.0, "lower_slack_mm": e["lower_slack_m"] * 1000.0, "slope_limit": e["slope_limit"],
                 "gates": ["T14_billow_sheet_profile", "T15_transition_defects"],
                 "corridor": "[body + hug - slack, max(sheet + tolerance, body + hug + tolerance)] per side, |slope| <= limit in both signs"}
    return z


def explicit_zones(z_lo, why, z_hi=None):
    """A zone split stated by the caller (a synthetic fixture).  Marked source='explicit': batch_gate refuses a detector record whose zone is not receipt-derived."""
    return _zones(float(z_lo), "explicit", {}, why, z_hi)


def _zones(z_lo, source, inputs, rule, z_hi=None):
    z_hi = FITTED_BAND[1] if z_hi is None else float(z_hi)
    return {"source": source, "rule": "Sculpt Master ruling 3 (2026-10-24): T7/T8/T10/T10b caps apply only in the fitted-waistband zone; every billow zone is gated by the B2 sheet profile",
            "fitted_waistband": {"z_lo": float(z_lo), "z_hi": z_hi, "derivation": rule, "inputs": inputs, "gates": ["T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess"]},
            "billow": {"z_lo": Z_RATIO_LO, "z_hi": float(z_lo), "gates": ["T14_billow_sheet_profile"], "reference": SHEET.CONTRACT}}


# ---- the B2 sheet: billow profile and crotch ---------------------------------------------------------------------------------------------------------------------------------------------------------------
BRIDGE_X_TOL_M = 0.010                 # the midline slab |x| <= 10 mm in which a surface bridges the gap between the legs
APEX_BAND_M = 0.10                     # the exemption of the crotch-apex T8 samples needs the 100 mm under the crotch to be free of cloth across the gap (a web there is a web, not the sheet's crotch)
BRIDGE_SLACK_M = 0.002                 # section/tessellation slack under the hug when comparing the bridge to the body's own crotch apex
CROTCH_BOX = (0.040, -0.010, 0.015, -0.5)   # exempted T8 samples: the DOWNWARD-facing (normal z <= -0.5) underside of the crotch cusp, |x| <= 40 mm, z in [crotch - 10 mm, crotch + 15 mm] (the genuine apex samples of candidate D lie at |x| < 34 mm, z 0.835-0.839 = crotch + 3..7 mm, normals z -0.7..-0.94)


def crotch_box(lm):
    """(x_abs, z_lo, z_hi, nz_max) of the crotch-bridge sample box, in metres, from the body's own crotch landmark."""
    return (CROTCH_BOX[0], lm["z_crotch"] + CROTCH_BOX[1], lm["z_crotch"] + CROTCH_BOX[2], CROTCH_BOX[3])


def crotch_profile(V, F, lm, contract=None):
    """T12 (re-aimed, Sculpt Master ruling 2).  Harem trousers bridge the crotch BY DESIGN: the B2 sheet's inseam slit closes at R ~ 1.07-1.12 leg units (the body's own crotch defines R = 1), so a bridged crotch is not a defect.
    What the sheet does not show is cloth hanging BELOW the crotch: it shows a slit between the legs at every height under its closure.  Measured on the final bytes: the lowest surface point in the midline slab (|x| <= 10 mm),
    the garment's crotch bridge, must lie no lower than the body's crotch apex less one hug (3.8 mm) and 2 mm of slack: a web across the thigh gap, a curtain sheet, or two legs touching under the crotch all put surface in the slab
    BELOW that height and fail.  A bridge at or above the floor passes (including a bridge up to the sheet's closure).  The sheet's slit closure is carried as evidence.
    `apex_ok` (no cloth across the gap in the 100 mm under the body crotch) is what lets T8 exempt the genuine apex-underside samples (crotch_box); a web there denies the exemption.
    DEPTH: the sheet has no side view, so the crotch's front/back depth is UNMEASURED (reported as such, never passed) and is not part of this gate."""
    if lm is None:
        return unmeasured("no landmarks")
    c = contract or SHEET.load_contract()
    if not SHEET.usable(c):
        return unmeasured("the B2 sheet profile contract is absent or malformed")
    low = SIL.midline_floor(V, F, BRIDGE_X_TOL_M, with_point=True)
    if low is None:
        return unmeasured("no garment surface reaches the midline slab")
    zb, at = low
    floor = lm["z_crotch"] - HUG_MM / 1000.0 - BRIDGE_SLACK_M                 # UNCHANGED join-height floor
    slab_ok = bool(zb >= floor)                                                # the former pass/fail, kept as evidence only: it cannot tell a leg's own inner wall from a bridge
    near = SIL.midline_floor(V, F, BRIDGE_X_TOL_M, z_min=lm["z_crotch"] - APEX_BAND_M)
    apex_ok = bool(near is None or near >= floor)                  # no cloth across the gap in the APEX_BAND_M under the crotch: the zone the exempted T8 samples live in
    m = CJ.measure(V, F)
    join, gap = m["join_z_contour_connectivity"], m["leg_gap"]
    join_ok = bool(join is not None and join >= floor)
    gap_ok = gap["status"] == "PASS"
    ok = bool(join_ok and gap_ok)
    status = "UNMEASURED" if (gap["status"] == "UNMEASURED" and join_ok) else _status(ok)
    rr = c["crotch"].get("closure_R_range")
    return {"pass": ok, "status": status, "apex_ok": apex_ok, "join_z_m": join, "join_floor_m": float(floor), "join_ok": join_ok, "below_join_floor_m": None if join is None else float(max(0.0, floor - join)), "first_centre_plane_crossing_z_m": m["first_centre_plane_crossing_z"],
            "leg_gap": {k: gap.get(k) for k in ("status", "min_gap_over_required", "min_gap_mm", "wedge_slope", "wedge_cap_mm", "region_z", "single_contour_heights", "unmeasured_heights", "sample_spacing_mm")}, "slab_evidence": {"pass": slab_ok, "rule": "lowest surface point in |x| <= 10 mm; NOT a gate"},
            "lowest_midline_point_m": at, "bridge_z_m": float(zb), "bridge_floor_m": float(floor), "below_floor_m": float(max(0.0, floor - zb)), "body_crotch_m": lm["z_crotch"], "bridge_R": float((zb - lm["z_cuff"]) / lm["leg"]),
            "sheet_slit_closure_R_range": rr, "sheet_slit_closure_z_m": None if not rr else [float(lm["z_cuff"] + r * lm["leg"]) for r in rr],
            "rule": "the two legs join (ONE connected contour holding material beyond +-50 mm on both sides) no lower than the floor, and below the join the leg contours keep the wedge gap (min(5 mm per 100 mm to the join, 10 mm)); a bridge at or above the floor is the sheet's closed crotch", "floor_derivation": "z_crotch %.4f - %.1f mm hug - %.1f mm slack" % (lm["z_crotch"], HUG_MM, BRIDGE_SLACK_M * 1000),
            "depth": {"status": "UNMEASURED", "why": c["crotch"]["what_the_sheet_does_not_give"]}, "sheet_contract": SHEET.CONTRACT, "sheet_sha256": c["image"]["sha256"]}


def billow_sheet_profile(V, F, BV, BF, parts, lm, zones, contract=None, hug_mm=HUG_MM):
    """T14.  Every BILLOW height (z 0.25 up to the declared fitted-waistband zone) is gated by the B2 sheet's per-height lateral half-width, per side (L = +x extreme, R = -x extreme of the exact plane section):
         lower = sheet - tolerance            (a garment narrower than the sheet by more than the tolerance is OVER-SLIMMED and fails)
         upper = max(sheet + tolerance, body side + hug + tolerance)     (where the body is wider than the sheet the body + hug floor governs and the allowance is measured from it)
       tolerance(z) = sqrt(u_meas^2 + (5 % of the half-width)^2): the sheet's edge/threshold/view uncertainty and the lateral-scale assumption (contracts/pipeline/b2-sheet-profile.json).
    Scope, stated plainly: LATERAL half-width only.  The sheet has no side view; front/back extent in the billow zones is UNMEASURED (T14b), never passed."""
    if lm is None or zones is None:
        return unmeasured("no landmarks" if lm is None else "no declared zone split: the billow zone's upper bound is unknown")
    c = contract or SHEET.load_contract()
    if not SHEET.usable(c):
        return unmeasured("the B2 sheet profile contract is absent or malformed")
    on_disk = (SHEET.REPO / c["image"]["path"]).is_file()
    img_ok = SHEET.verify_image(c)
    if on_disk and not img_ok:
        return unmeasured("the sheet on disk is not the image the contract was measured from (sha256 differs)")
    zb = zones["billow"]
    zs = np.round(np.arange(zb["z_lo"], zb["z_hi"] - 1e-9, 0.01), 3)
    if not len(zs):
        return unmeasured("the billow zone is empty")
    keep = np.zeros(len(BV), bool)
    for n in KEEP_PARTS:
        keep |= parts[n]
    body = SIL.slice_extents(BV, np.asarray(BF)[keep[BF].all(1)], zs)
    gar = SIL.slice_extents(V, F, zs)
    R = (zs - lm["z_cuff"]) / lm["leg"]
    hw_leg, u_leg = SHEET.sheet_at(c, R)
    if not np.isfinite(hw_leg).all():
        return unmeasured("the sheet profile does not cover the billow heights (R %.3f..%.3f)" % (R.min(), R.max()))
    sheet = hw_leg * lm["leg"]
    tol = SHEET.tolerance_leg(c, hw_leg, u_leg) * lm["leg"]
    G, B = _dirs(gar), _dirs(body)
    miss = [float(z) for i, z in enumerate(zs) if not (np.isfinite(G["L"][i]) and np.isfinite(G["R"][i]))]
    if miss:
        return {**unmeasured("the garment has no plane section at %d billow heights" % len(miss)), "unsectioned_heights": miss}
    hug = hug_mm / 1000.0
    per = {}
    over = under = 0
    worst_over = (-1e9, None, None)
    worst_under = (-1e9, None, None)
    for k in ("L", "R"):
        lower = sheet - tol
        upper = np.maximum(sheet + tol, np.where(np.isfinite(B[k]), B[k] + hug + tol, -np.inf))
        d_over = G[k] - upper
        d_under = lower - G[k]
        over += int((d_over > 1e-9).sum())
        under += int((d_under > 1e-9).sum())
        i, j = int(np.argmax(d_over)), int(np.argmax(d_under))
        if d_over[i] > worst_over[0]:
            worst_over = (float(d_over[i]), k, float(zs[i]))
        if d_under[j] > worst_under[0]:
            worst_under = (float(d_under[j]), k, float(zs[j]))
        per[k] = [round(float(x) * 1000, 1) for x in G[k]]
    ease = None
    if zones.get("ease"):
        ease = ease_corridor(V, F, BV, BF, parts, lm, zones["ease"], c, hug_mm)
        if ease["status"] == "UNMEASURED":
            return {**unmeasured("zone B (the gather corridor) could not be sectioned: " + ease["problem"]), "ease": ease}
    ok = bool(over == 0 and under == 0 and (ease is None or ease["pass"]))
    return {"pass": ok, "status": _status(ok), "ease": ease, "scope": "lateral half-width per side; front/back extent UNMEASURED (the sheet has no side view)", "declared_zone": zb, "z_range": [float(zs[0]), float(zs[-1])], "heights": int(len(zs)),
            "heights_over_upper": over, "heights_under_lower": under, "worst_over_mm": [worst_over[0] * 1000.0, worst_over[1], worst_over[2]], "worst_under_mm": [worst_under[0] * 1000.0, worst_under[1], worst_under[2]],
            "tolerance_mm_range": [float(tol.min() * 1000), float(tol.max() * 1000)],
            "body_floor_binds_at": [float(z) for i, z in enumerate(zs) if np.isfinite(B["L"][i]) and B["L"][i] + hug > sheet[i] - tol[i]],
            "sheet_contract": SHEET.CONTRACT, "sheet_sha256": c["image"]["sha256"], "sheet_image_verified_on_disk": bool(img_ok),
            "_table_mm": {"z": [float(z) for z in zs], "sheet": [round(float(x) * 1000, 1) for x in sheet], "tol": [round(float(x) * 1000, 1) for x in tol], "garment_L": per["L"], "garment_R": per["R"],
                          "body_L": [round(float(x) * 1000, 1) for x in B["L"]], "body_R": [round(float(x) * 1000, 1) for x in B["R"]]}}


def ease_corridor(V, F, BV, BF, parts, lm, ze, contract, hug_mm=HUG_MM):
    """T14, zone B (the intent's gather corridor).  Per side (L = +x extreme, R = -x extreme of the exact plane section), 10 mm steps from one step below the corridor to two steps above it:
         lower = body side + hug - slack      the garment is never skinnier than the body offset (slack = the record's lower_slack, a measurement slack for the section tessellation, 1 mm)
         upper = max(sheet + tolerance, body side + hug + tolerance)   the B2 silhouette is an upper bound here (the sash wrap occludes it above about R 1.1), plus its tolerance
         slope = |d half-width / dz| over 10 mm <= max(the record's slope limit 0.62, the body's own slope + 0.15 (as T15) + what the declared smoothstep law adds, 1.5 * (sheet - body offset) / corridor length), BOTH signs;
                 a step (a cliff or a ledge) exceeds this by an order of magnitude (stepped fixtures), a faithful law garment stays inside it
       The corridor itself is [z_lo, z_hi]; the slope is also read across its two edges (a ledge at the join with zone A or zone C is a ledge)."""
    z0, z1, step = float(ze["z_lo"]), float(ze["z_hi"]), 0.01
    zs_c = np.round(np.arange(z0, z1 + 1e-9, step), 4)
    zs = np.round(np.arange(z0 - step, z1 + 2 * step + 1e-9, step), 4)
    keep = np.zeros(len(BV), bool)
    for n in KEEP_PARTS:
        keep |= parts[n]
    body = SIL.slice_extents(BV, np.asarray(BF)[keep[BF].all(1)], zs)
    gar = SIL.slice_extents(V, F, zs)
    G, B = _dirs(gar), _dirs(body)
    R = (zs - lm["z_cuff"]) / lm["leg"]
    hw_leg, u_leg = SHEET.sheet_at(contract, R)
    if not np.isfinite(hw_leg).all():
        return {"pass": False, "status": "UNMEASURED", "problem": "the sheet profile does not cover the corridor heights"}
    miss = [float(z) for i, z in enumerate(zs) if not (np.isfinite(G["L"][i]) and np.isfinite(G["R"][i]))]
    if miss:
        return {"pass": False, "status": "UNMEASURED", "problem": "the garment has no plane section at %d corridor heights" % len(miss), "unsectioned_heights": miss}
    sheet = hw_leg * lm["leg"]
    tol = SHEET.tolerance_leg(contract, hw_leg, u_leg) * lm["leg"]
    hug, slack = float(ze["hug_mm"]) / 1000.0, float(ze["lower_slack_mm"]) / 1000.0
    inz = np.isin(zs, zs_c)
    over = under = steep = 0
    worst = {"over_mm": [-1e9, None, None], "under_mm": [-1e9, None, None], "slope": [0.0, None, None]}
    for k in ("L", "R"):
        lower = B[k] + hug - slack
        upper = np.maximum(sheet + tol, B[k] + hug + tol)
        d_over, d_under = (G[k] - upper)[inz], (lower - G[k])[inz]
        over += int((d_over > 1e-9).sum())
        under += int((d_under > 1e-9).sum())
        sl = np.diff(G[k]) / step
        gap = float(np.nanmax(np.fmax(sheet - (B[k] + hug), 0.0)[inz]))                                   # how far the sheet stands off the body offset in the corridor
        law_extra = 1.5 * gap / (z1 - z0)                                                                 # the steepest slope a smoothstep from the sheet to the body offset ADDS over the corridor (max w' = 1.5 / (z1 - z0))
        lim = np.fmax(ze["slope_limit"], np.abs(np.diff(B[k])) / step + SLOPE_BODY_MARGIN + law_extra)    # a garment may follow the body's own slope (as T15), plus what the declared ease law itself adds, plus the margin
        steep += int((np.abs(sl) > lim + 1e-9).sum())
        for key, arr, zz in (("over_mm", d_over, zs[inz]), ("under_mm", d_under, zs[inz])):
            i = int(np.argmax(arr))
            if arr[i] * 1000.0 > worst[key][0]:
                worst[key] = [float(arr[i] * 1000.0), k, float(zz[i])]
        j = int(np.argmax(np.abs(sl)))
        if abs(sl[j]) > worst["slope"][0]:
            worst["slope"] = [float(abs(sl[j])), k, float(zs[j] + step / 2)]
    ok = bool(over == 0 and under == 0 and steep == 0)
    return {"pass": ok, "status": _status(ok), "z_range": [z0, z1], "heights": int(len(zs_c)), "heights_over_upper": over, "heights_under_lower": under, "steps_over_slope_limit": steep, "slope_limit": ze["slope_limit"],
            "worst_over_mm": worst["over_mm"], "worst_under_mm": worst["under_mm"], "worst_slope": worst["slope"], "hug_mm": hug_mm, "lower_slack_mm": slack * 1000.0, "corridor": ze.get("corridor"),
            "_table_mm": {"z": [float(z) for z in zs], "garment_L": [round(float(x) * 1000, 1) for x in G["L"]], "garment_R": [round(float(x) * 1000, 1) for x in G["R"]],
                          "body_L": [round(float(x) * 1000, 1) for x in B["L"]], "sheet": [round(float(x) * 1000, 1) for x in sheet], "tol": [round(float(x) * 1000, 1) for x in tol]}}


def billow_depth_unmeasured():
    """T14b.  Front/back extent of the billow zones is NOT in the sheet (no side view).  Reported UNMEASURED and False: never a pass, and not silently dropped."""
    return {"pass": False, "status": "UNMEASURED", "gating": False,
            "problem": "the B2 sheet has a front and a back view only; the billow zones' front/back extent has no derivable reference (a depth profile is not invented)",
            "needs": "a Sculpt Master / Gary ruling naming a depth reference (e.g. a side-view design sheet), or the raw-generation depth explicitly adopted as one"}


def sample_excess(V, F, BV, BF, raw, z_lo=Z_EXCESS_LO, z_hi=1.10, exclude_xy=None, top_margin_m=0.015, cap_mm=SAMPLE_EXCESS_CAP_MM, hug_mm=HUG_MM, seed=17, max_samples=3000, tube_m=0.004, reach_m=0.09, grazing_cos=0.5):
    """T10b, per sample.  The body samples of the outer-envelope zone (same selection, same ray, same body-distance valuation as T8) over z_lo..z_hi: the garment's outer standoff minus what the body needs there =
    max(hug, the RAW source's own signed standoff on the same ray).  A garment may stand out as far as the design (raw source) does, and never less than the hug it must keep; beyond that is excess: <= 12 mm."""
    from tools.phase import clearance as CL
    if raw is None:
        return unmeasured("the raw height-aligned source could not be rebuilt")
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    bo = HY.BodyOffset(BV, BF, per_face=10, seed=seed)
    m = (bo.S[:, 2] >= z_lo) & (bo.S[:, 2] <= z_hi) & (np.abs(bo.S[:, 0]) < 0.25)
    S, N = bo.S[m], bo.N[m]
    k = HY.outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006)
    S, N = S[k], N[k]
    if exclude_xy is not None:
        k2 = np.linalg.norm(S[:, :2] - np.asarray(exclude_xy)[None, :], axis=1) >= 0.12
        S, N = S[k2], N[k2]
    if top_margin_m is not None:
        gv = V[np.unique(F.reshape(-1))]
        gv = gv[(gv[:, 2] > z_lo) & (np.hypot(gv[:, 0], gv[:, 1]) < 0.25)]
        top = np.full(36, np.inf)
        sg = ((np.arctan2(gv[:, 1], gv[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        for q in range(36):
            if (sg == q).any():
                top[q] = np.percentile(gv[sg == q, 2], 99.0)
        ss = ((np.arctan2(S[:, 1], S[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        kk = S[:, 2] <= top[ss] - top_margin_m
        S, N = S[kk], N[kk]
    rng = np.random.default_rng(seed)
    if len(S) > max_samples:
        pick = rng.choice(len(S), max_samples, replace=False)
        S, N = S[pick], N[pick]
    G, fi = HY.surface_cloud(V, F, rng)
    og, _ = HY.hit_values(HY.ray_hits(S, N, G, fi, HY.face_normals(V, F), reach_m=reach_m, tube_m=tube_m, grazing_cos=grazing_cos), G, S, N, BV, BF)
    RV, RF_ = np.asarray(raw[0], float), np.asarray(raw[1], np.int64)
    Gr, fr = HY.surface_cloud(RV, RF_, np.random.default_rng(seed))
    rh = HY.ray_hits(S, N, Gr, fr, HY.face_normals(RV, RF_), reach_m=reach_m, tube_m=tube_m, grazing_cos=grazing_cos)
    used = np.unique(np.concatenate(rh)) if any(len(h) for h in rh) else np.zeros(0, np.int64)
    sv = np.full(len(Gr), np.nan)
    if len(used):
        sv[used] = CL.signed_clearance(Gr[used], np.asarray(BV, float), np.asarray(BF)) * 1000.0
    rout, _ = HY.hit_extrema(rh, sv)
    allowed = np.fmax(hug_mm, np.where(np.isfinite(rout), rout, hug_mm))
    cov = np.isfinite(og)
    if not cov.any():
        return unmeasured("no sample is covered by the garment")
    exc = og[cov] - allowed[cov]
    over = exc > cap_mm
    j = int(np.argmax(exc))
    ok = bool(exc.max() <= cap_mm and (~cov).sum() <= 0.02 * len(S))
    zc = S[cov][:, 2]
    return {"pass": ok, "status": _status(ok), "cap_mm": cap_mm, "samples": int(len(S)), "uncovered": int((~cov).sum()), "excess_max_mm": float(exc.max()), "excess_p95_mm": float(np.percentile(exc, 95)), "excess_median_mm": float(np.median(exc)),
            "samples_over_cap": int(over.sum()), "worst_at": [float(x) for x in S[cov][j]], "z_range": [float(z_lo), float(z_hi)], "samples_over_cap_z_range": ([float(zc[over].min()), float(zc[over].max())] if over.any() else None),
            "reference": "max(hug %.1f mm, raw source signed standoff on the same ray)" % hug_mm}


# ---- the declared zones and the assembled set ------------------------------------------------------------------------------------------------------------------------------------------------------------
FITTED_BAND = (0.60, 1.10)      # T7/T8 now cover the whole garment from the hip to the rim (they were 0.79-0.90 and blind to the transition and the hoop at 0.60-0.78); the garment's own top margin trims the band at the rim
OLD_FITTED_BAND = (0.79, 0.90)  # the band D passed in; kept only so a regression can show a defect that passes the old band


def fitted_zone_gates(V, F, BV, BF, exclude_xy=None, band=FITTED_BAND, top_margin_m=0.015, zone=None, crotch_box=None):
    """T7 (nearest-layer standoff <= 8 mm) and T8 (outer envelope 14 / 8 mm, repaired measure) over `band` = the declared fitted-waistband zone (z_lo, z_hi).  Thresholds are HY.STANDOFF_MAX_MM and
    HY.ENVELOPE_LIMITS['trousers'], unchanged.  `crotch_box` (x_abs, z_lo, z_hi) exempts the crotch-bridge samples from T8 ONLY (ruling 2: a bridged crotch is not a defect), and the caller passes it only when crotch_profile found the apex band clear of cloth across the gap (apex_ok);
    the exemption is counted in the T8 record.  `zone` is copied into both records."""
    lim = HY.ENVELOPE_LIMITS["trousers"]
    t7 = HY.fitted_standoff(V, F, BV, BF, band[0], band[1], exclude_xy=exclude_xy, top_margin_m=top_margin_m)
    t8 = HY.outer_envelope(V, F, BV, BF, band[0], band[1], lim["outer_max_mm"], lim["thickness_max_mm"], exclude_xy=exclude_xy, top_margin_m=top_margin_m, exclude_box=crotch_box)
    if zone is not None:
        t7["declared_zone"], t8["declared_zone"] = zone, zone
    return {"T7_fitted_standoff": t7, "T8_outer_envelope": t8}


def transition_defects_gate(V, F, BV, BF, parts, lm, exclude_xy=None, zones=None):
    """T15: shelf, pinch and ledge of the garment's own outline over the whole transition to the rim (tools/phase/visual_defects.py).  The z range comes from the final mesh's rim; the body the garment is judged beyond is the
    dressed parts (thighs, lower legs, torso); the tail-port zone is excluded from the outline (judged by the opening checks)."""
    from tools.phase import visual_defects as VD
    if lm is None:
        return unmeasured("no landmarks")
    rim = rim_profile(V, F, min_z=lm["z_cuff"] + 0.5 * lm["leg"])
    if rim is None:
        return unmeasured("no waist rim loop: the transition range is unknown")
    keep = np.zeros(len(BV), bool)
    for n in KEEP_PARTS:
        keep |= parts[n]
    kw = {}
    if zones and zones.get("ease"):                                # intent-bound: the ledge range starts where the declared gather corridor starts (never LATER than the module's own 0.80; no constant of visual_defects is loosened)
        kw["ledge_z_lo"] = min(VD.LEDGE_Z_LO, float(zones["ease"]["z_lo"]))
    return VD.transition_defects(V, F, rim["z_min"], exclude_xy=exclude_xy, body=(BV, BF, keep), **kw)


def gate_set(V, F, BV, BF, parts, z_cuff, receipt=None, raw=None, sash=None, sash_hem_z=None, exclude_xy=None, zones=None, with_samples=True, sheet=None, sash_face_class=None):
    """Every final-bytes gate of this module on one mesh.  `receipt` (the derivation receipt) is read ONLY for a parameter that describes how the rim was defined (fit.tail_rim.within_m) and for the hybrid law's heights that
    declare the zone split (registration.hybrid); no stage value is a measurement.  `zones` overrides the receipt-derived split (explicit_zones, for fixtures); with neither, the zone-limited gates are UNMEASURED.
    Keys: landmarks, declared_zones, T3_tail_rim, T6_waistband_placement, T7_fitted_standoff, T8_outer_envelope, T10_silhouette_excess, T10b_sample_excess, T11_profile_slope, T12_crotch_profile, T13_sash_overlap,
    T14_billow_sheet_profile, T14b_billow_depth (UNMEASURED, non-gating), _profile, _billow_table, _ratio_info."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    lm = landmarks(BV, parts, z_cuff)
    ib = None
    if isinstance(receipt, dict) and receipt.get("intent") is not None:           # intent-bound receipt: verify it against the approved record BEFORE any zone or rim target is taken
        ib = intent_binding(receipt, lm)
        if ib["status"] == "BOUND" and zones is None:
            zones = intent_zones(ib["plan"], ib)
            lm = landmarks(BV, parts, z_cuff, anchors=ib["anchors"])                # T6 / T13 targets are the record's anchors
    elif zones is None:
        zones = declared_zones(receipt, lm)
    out = {"landmarks": lm, "declared_zones": zones,
           "intent_binding": {"status": UNBOUND_STATUS if ib is None else ib["status"], "reasons": ["the receipt carries no intent block"] if ib is None else ib["reasons"],
                              "plan_sha256": None if not ib or not ib.get("plan") else ib["plan"]["plan_sha256"]}}
    out["T3_tail_rim"] = tail_rim_final_bytes(V, F, BV, BF, parts, ((receipt or {}).get("fit") or {}).get("tail_rim"))
    out["T6_waistband_placement"] = waistband_placement(V, F, lm)
    out["T12_crotch_profile"] = crotch_profile(V, F, lm, sheet)
    out["T15_transition_defects"] = transition_defects_gate(V, F, BV, BF, parts, lm, exclude_xy, zones)
    if zones is None:
        why = "no declared fitted-waistband zone (the receipt carries no hybrid law and none was passed): the caps apply only inside the zone (ruling 3)"
        out["T7_fitted_standoff"], out["T8_outer_envelope"] = unmeasured(why), unmeasured(why)
        band = None
    else:
        band = (zones["fitted_waistband"]["z_lo"], zones["fitted_waistband"]["z_hi"])
        box = crotch_box(lm) if (lm is not None and out["T12_crotch_profile"].get("apex_ok")) else None
        out.update(fitted_zone_gates(V, F, BV, BF, exclude_xy=exclude_xy, band=band, zone=zones["fitted_waistband"], crotch_box=box))
    sg = silhouette_gates(V, F, BV, BF, parts, raw, lm, zones)
    out["_profile"] = sg.pop("_profile", None)
    out["_ratio_info"] = sg.pop("_ratio_info", None)
    out.update(sg)
    if zones is None:
        out["T10b_sample_excess"] = unmeasured("no declared fitted-waistband zone")
    elif with_samples:
        out["T10b_sample_excess"] = sample_excess(V, F, BV, BF, raw, z_lo=max(Z_EXCESS_LO, band[0]), z_hi=band[1], exclude_xy=exclude_xy)
        if "declared_zone" not in out["T10b_sample_excess"]:
            out["T10b_sample_excess"]["declared_zone"] = zones["fitted_waistband"]
    else:
        out["T10b_sample_excess"] = unmeasured("per-sample excess not requested")
    if sash is not None and sash_hem_z is None and sash_face_class is None:
        out["T13_sash_overlap"] = unmeasured("a sash was supplied without face classes: its lowest boundary would mix the owned band with tails, drape and flaps (placement-reconciliation.md section 3); pass sash_face_class")
    elif sash is not None and sash_face_class is not None:
        out["T13_sash_overlap"] = sash_band_overlap(V, F, lm, sash[0], sash[1], sash_face_class)
    else:
        out["T13_sash_overlap"] = sash_overlap(V, F, lm, None if sash is None else sash[0], None if sash is None else sash[1], sash_hem_z)
    out["T14_billow_sheet_profile"] = billow_sheet_profile(V, F, BV, BF, parts, lm, zones, sheet)
    out["_billow_table"] = out["T14_billow_sheet_profile"].pop("_table_mm", None)
    out["T14b_billow_depth"] = billow_depth_unmeasured()
    if ib is not None and ib["status"] == "MISMATCH":                               # the writer redefined something the record owns: every gate that reads the record's zones or rim target FAILS, never passes
        refusal = {"pass": False, "status": "FAIL", "problem": "writer redefined the zone: " + "; ".join(ib["reasons"]), "intent_binding": {"status": "MISMATCH", "reasons": ib["reasons"]}}
        for k in INTENT_BOUND_GATES:
            out[k] = dict(refusal)
    return out


UNBOUND_STATUS = "UNBOUND"
INTENT_BOUND_GATES = ("T6_waistband_placement", "T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess", "T14_billow_sheet_profile")      # the gates whose zone or target comes from the approved record
GATE_KEYS = ("T3_tail_rim", "T6_waistband_placement", "T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile", "T15_transition_defects")
ZONE_LIMITED_GATES = ("T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess")
