"""Derive the trousers WRITER PLAN from the approved intent record, and verify a receipt's echo of it (2026-10-24).

Why.  The f4 receipt shows the writer set its own hybrid heights (CLI HZ/HF) and the detectors then derived the fitted-waistband zone from THAT receipt: the writer redefined the region that decides its own acceptance
(waistband-transition-determination.md, finding 3).  Here the order is reversed.  ONE source of truth, the intent record (contracts/components/lord-z/intent/trousers.json, bound by the component plan's `intent_records`):

    intent record  --derive_plan-->  WriterPlan  --s6t_make --intent-->  writer parameters  (a conflicting explicit flag is REFUSED)
          |                                                                    |
          +--------------- verify_receipt_intent <--- receipt['intent'] (an ECHO) + the receipt's own hybrid / lobe values

The detectors never read the zone from the echo or from the writer's hybrid values; they re-derive it from the record and compare.  A receipt that carries no `intent` block is UNBOUND (only the historical candidates
D / f3 / f4 are legitimately UNBOUND; batch_gate decides what UNBOUND may satisfy); one whose echo, record hash, plan binding or own hybrid/lobe values disagree with the record is MISMATCH ('writer redefined the zone').

Values and their standing (MEASURED vs INFERRED vs DETERMINED).  Every number in the plan is a landmark-bound quantity of the record resolved against THIS body's z_cuff and z_crotch (the record is in leg units).  The record labels
which numbers are measurements and which are the Lead's determination (rim 1.012, zone boundaries 0.78 / 0.95, law lead-in 20 mm, end blend 10 mm); the plan inherits those labels in `standing`.

Refusals are typed (IntentPlanError.code):
  INTENT_UNKNOWN_VALUE   a needed quantity is UNKNOWN or absent in the record (UNKNOWN stays UNKNOWN, never defaulted)
  INTENT_NOT_BOUND       the component plan does not list this record in `intent_records`
  INTENT_INVALID         the record fails its schema, route selection or a frozen ruling (factory/components/intent.select_route)
  INTENT_BODY_MISMATCH   the record's body sha256 is not the body file's
  INTENT_SOURCE_MISMATCH the record's source sha256 is not the Meshy model file's
  INTENT_INCONSISTENT    the record contradicts itself (zones not contiguous, rim outside its floor/ceiling, floor/ceiling not equal to band hem + overlap / band top - 5 mm)

NO bpy, no writer, no geometry beyond the body landmarks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PLAN_ID = "trousers-sash-panels"
TROUSERS_INTENT = "contracts/components/lord-z/intent/trousers.json"
PLAN_SCHEMA = "af-trousers-writer-plan/1"
PARTS_NPZ = "C:/s/y1/lod-r4.npz"                      # the part masks the writer uses (s6t_run.body_parts default)
RIM_BELOW_BAND_TOP_M = 0.005                          # trousers_instruments.RIM_BELOW_BAND_TOP_M (restated; a test pins them equal)
POST_FIT_LAW = {"rim_window": 3, "rim_radius_m": 0.10, "clear_cell_m": 0.03, "clear_gain": 3.0, "clear_rounds": 30, "target_mm": 2.8, "band_mm": [2.0, 3.5], "band_margin_mm": 0.2, "collapse_guard_ratio": 0.25, "lift": "body_normal", "lift_radius_m": 0.012, "rim_hold": "minimal"}      # the tail rim keeps every vertex already inside the T3 band (a vertex outside it is moved to the nearest edge of the band less the margin, not to 2.8 mm; with the 2.8 mm projection 4 of the 5 T9 violators were in band and moved 8.3-10 mm: exact-clearance-conflict-m9.json). attempt 2 refused in post-fit/tail_rim: the vertices the retopology left on the body are lifted as a smooth field first and the rim is placed last on its smoothed curve (support-trace/post-fit-chain-diag.json)
PRE_PORT_ROOT_MARGIN_M = 0.005                           # the zone the pre-port clearance repair leaves to the port rule: the tail's own profile radius + 5 mm, where the tail itself passes through the cloth (preflight p11: lifting cloth 39 mm inside the tail tore 122 edges at x ~ 0, y 131, z 0.90-0.91, 36 mm from the tail axis of radius 37 mm; with +30 mm the port kept 10,333 faces, p12)
SOURCE_FIT_LAW = {"rim_window": 9, "rim_radius_m": 0.05, "clear_cell_m": 0.02, "clear_gain": 3.0, "clear_rounds": 30}      # (a longer repair, 100 rounds, left 3,216 vertices under target and made the post-fit tail rim collapse 4 faces; a mesh-harmonic residual lift tore 5,000-22,000 edges: neither is used) attempt 1 refused at source-fit (71,419 stretched face edges): harmonic spread of the smoothed tail-rim move, field clearance repair (support-trace/tail-rim-spread-diag.json, source-fit-field-diag.json)
ENV_FIELD_CELL_M = 0.02                                 # the envelope cap's displacement VECTOR field is splatted and interpolated on a 20 mm grid (its wall grid stays 10 mm): at 10 mm adjacent crotch-seam vertices moved 2.5 mm apart (preflight p9)
NORMAL_SMOOTH_M = 0.03                                  # the body's smooth push-direction field is averaged over 30 mm (the low-poly body's creases make nearest-sample normals disagree by 20-40 degrees over 8-15 mm: cycle-3 preflight)
FLAP_FLATTEN = {"onset_m": 0.003, "cap_m": 0.0048, "z_lo": 0.90, "z_ramp_m": 0.03, "exclude_r_m": 0.14, "smooth_iters": 4}      # fitted waistband: a trim flap standing more than 3 mm above the cloth under it is eased toward a 4.8 mm layer (the wall under a flap sits 1-2 mm above its inner layer; T8 thickness limit 8 mm) (the envelope layer law) relaxed over the mesh; the envelope's spatial field averaged the thin ridge with the wall and left 375 flap vertices 12-30 mm proud at the front-right hip (T8/T10b 17-26 samples, outer 23-29 mm; support-trace/t8-patch-m3.json)
LOBE_FLATTEN_FIELD_SMOOTH_M = 0.010      # the drape lobes are laid on the wall by a per-vertex slide along a normal estimated from 6 body points; as run, that is where the crumpled wrinkles FIRST appear (clay at the front-right and back-right hip: smooth before, crumpled after; support-trace/waviness-by-stage-m15.json, diag trace-m15/lobe_flatten_fix_probe.png). The displacement field is relaxed over this smoothing length (10 mm) on the lobe mesh
SHARD_RELAX = {"dev_mm": 1.5, "cap_mm": 1.0, "ref_cap_mm": 1.5, "iters": 40}      # after the retopology: vertices that stand off their neighbours' average by more than 1.5 mm (second difference along the normal) and their one-ring are relaxed, capped at 1.5 mm and pulled back inside 2 mm of the fitted source; c1 clay at the front-right flap end and the back-right flap top: shards before, none after (diag trace-m15/)
RIM_SMOOTH = {"iters": 40, "fixed_r_m": 0.14, "cap_mm": 3.0}      # the waist rim of the retopologised shell is smoothed along itself (Taubin, no shrink) outside the tail notch
REFINE_LIMIT_MM = 3.0      # retopology: every sample (vertex, edge midpoint, face centre) farther than this from the fitted source gets a vertex on it (was 3.6). A 3.6 mm chord sag on one large leg face was lifted 1.0-1.5 mm by the interior floor and left the final 4.6 mm from the source (T5 max 4.0); at 3.0: 10,051 triangles, retopology fidelity p95 1.26 / max 3.0, local post-fit T5 max 3.17 (support-trace/proposal-local-validate-m14.json)
OUTLINE_MATCH = {"cap_m": 0.001, "per_round_m": 0.0007, "rounds": 8, "damp": 0.8, "taper_m": 0.02, "margin_below_zone_m": 0.06}      # after the retopology: the shell's outline extent is brought onto the fitted source's over the ease zone (plus the margin below it), moves capped at 1 mm. m14: the retopology left the back outline 0.67 mm inside the source at z 0.775 where the source falls 0.57 per 10 mm, so T15 read 0.638 against 0.62; the fitted source itself read 0.569 (support-trace/m14-t5-t15-locate.json)
CROTCH_LIFT = {"margin_above_floor_m": 0.0045, "l_below_m": 0.045, "l_above_m": 0.040, "sigma_y_m": 0.010, "sigma_x_m": 0.020}      # the seam where the legs meet sits at the body crotch height along most of its length and dips ~25 mm in a ~20 mm stretch near y = 0 (join 0.8085 against the 0.826 floor); that dip is lifted to floor + 4.5 mm by a smooth local field (a bump centred on the dip, 45 mm of ramp below the crest, 40 mm above), before source-fit. The first seam lift flattened every vertex with |x| < 12 mm to the target (88 mm of lift on the leg walls) and tore 30-305x; this one moves 3,843 vertices at most 19 mm, max edge stretch 2.9x (support-trace/crotch-apex-lift-fitted.json)
CLEARANCE_LIMIT = {"floor_mm": 3.0, "smooth_iters": 60, "z_lo": 0.60, "z_hi": 1.07}      # silhouette shaping: a vertex is never carried to less than the source-fit clearance target (3.0 mm, SOURCE_FIT_LAW) from the body unless it already was. The extreme-based shift carried 23,800 vertices of z 0.84-0.94 into the body (min -20 mm); the source-fit clearance repair then lifted them, bumping the right-side outline +4.5 mm at z 0.88 and pushing the cloth (support-trace/inside-body-attribution.json, step-bisect.json, source-fit-attribution.json); offline the limit leaves 15 inside, outline unchanged, tail-zone roughness 1.5% (shaping-clearance-limit-3p0.json)
DEPTH_SLOPE = {"s": 0.55, "z_lo": 0.66, "z_hi": 0.86}      # silhouette shaping: the back/front extent may not fall faster than 0.55 per unit height between z 0.66 and 0.86. The shaping holds the billow depth (back 133 mm at z 0.70-0.74, 48 mm beyond the body hug) and then drops to the body hug in the corridor: slope 0.66 at z 0.765, over the T15 limit 0.62 (support-trace: step_bisect / shaping_clearance_limit B profile). It only raises the extent, a few mm
DEPTH_SMOOTH = {"sigma_bins": 6.0, "blend_bins": 3.0, "columns": "front_back"}      # silhouette shaping: the per-height FRONT/BACK depth shift is smoothed along z above the corridor start. The unsmoothed table shifted rows by the noise of the generation's own folds and made horizontal ridges: tail-zone roughness 1.4% before shaping, 7.8-8.5% after (stage observer); smoothing the lateral columns or heights below the corridor regressed T6/T10/T14 (support-trace/silhouette-offline-*.json)
ROUND_M = 5                                           # plan heights are rounded to 10 micrometres

INTENT_UNKNOWN_VALUE = "INTENT_UNKNOWN_VALUE"
INTENT_NOT_BOUND = "INTENT_NOT_BOUND"
INTENT_INVALID = "INTENT_INVALID"
INTENT_BODY_MISMATCH = "INTENT_BODY_MISMATCH"
INTENT_SOURCE_MISMATCH = "INTENT_SOURCE_MISMATCH"
INTENT_INCONSISTENT = "INTENT_INCONSISTENT"

BOUND, UNBOUND, MISMATCH = "BOUND", "UNBOUND", "MISMATCH"


class IntentPlanError(Exception):
    def __init__(self, code, reason):
        super().__init__(f"{code}: {reason}")
        self.code, self.reason = code, reason


# ---- hashing ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")).hexdigest()


# ---- loading the record THROUGH the component plan ---------------------------------------------------------------------------------------------------------------------------------------------------------
def load_bound(repo_root=REPO, intent_rel=TROUSERS_INTENT, plan_id=PLAN_ID):
    """Load the ComponentPlan, require it to list `intent_rel`, load every record it binds, and run the full route selection (schema, frozen rulings, units, layers, budget) on this one.
    Returns {'intent', 'intent_rel', 'intent_sha256', 'others', 'plan_rel', 'plan_sha256', 'plan_doc', 'selection'}.  Raises IntentPlanError."""
    from factory.components import intent as I
    from factory.components.contracts import ComponentContractError, load_component_plan, load_foundation
    repo_root = Path(repo_root)
    try:
        foundation = load_foundation(repo_root)
        plan = load_component_plan(plan_id, repo_root, foundation)
    except (ComponentContractError, OSError, ValueError) as exc:
        raise IntentPlanError(INTENT_NOT_BOUND, f"the component plan {plan_id!r} does not load: {exc}") from exc
    listed = list(plan.document.get("intent_records") or ())
    if intent_rel not in listed:
        raise IntentPlanError(INTENT_NOT_BOUND, f"component plan {plan_id!r} lists intent_records {listed}; {intent_rel!r} is not bound by it")
    records = {rel: I.load_intent(rel, repo_root) for rel in listed}
    intent = records[intent_rel]
    others = [r for rel, r in records.items() if rel != intent_rel]
    cap, frozen, alloc = I.load_capabilities(repo_root), I.load_frozen_rulings(repo_root), I.load_allocation(repo_root)
    sel = I.select_route(plan, intent, capabilities=cap, frozen=frozen, foundation=foundation, allocation=alloc, other_records=others)
    if sel.refused:
        raise IntentPlanError(INTENT_INVALID, f"{sel.code}: {sel.reason}" + "".join(f" | {c}: {r}" for c, r in sel.also))
    plan_rel = f"contracts/components/{plan.document['avatar_id']}/plans/{plan_id}.json"
    return {"intent": intent, "intent_rel": intent_rel, "intent_sha256": file_sha256(repo_root / intent_rel), "others": others, "plan_rel": plan_rel,
            "plan_sha256": file_sha256(repo_root / plan_rel), "plan_doc": plan.document, "selection": sel}


def verify_files(intent, *, source=True):
    """The record's body (and, for the writer, its Meshy source) must be the files it names."""
    ident, src = intent["identity"]["body"], intent["authority"]["source"]
    if not Path(ident["path"]).is_file():
        raise IntentPlanError(INTENT_BODY_MISMATCH, f"body file {ident['path']} is absent: the record cannot be tied to a body")
    got = file_sha256(ident["path"])
    if got != ident["sha256"]:
        raise IntentPlanError(INTENT_BODY_MISMATCH, f"body file sha256 {got[:12]} is not the record's {ident['sha256'][:12]}")
    if source:
        if not Path(src["path"]).is_file():
            raise IntentPlanError(INTENT_SOURCE_MISMATCH, f"source file {src['path']} is absent")
        got = file_sha256(src["path"])
        if got != src["sha256"]:
            raise IntentPlanError(INTENT_SOURCE_MISMATCH, f"source file sha256 {got[:12]} is not the record's {src['sha256'][:12]}")


def body_landmarks(intent, z_cuff=None):
    """z_cuff / z_crotch / leg of THE RECORD'S body (hash-checked by verify_files).  z_cuff defaults to the writer's trousers anchor (s6_garment_derive.ANCHORS['trousers']['z_bottom'], the record's cuff-bottom anchor)."""
    from tools.phase import trousers_instruments as TI
    if z_cuff is None:
        from tools.phase import s6_garment_derive as S6
        z_cuff = float(S6.ANCHORS["trousers"]["z_bottom"])
    b = np.load(intent["identity"]["body"]["path"])
    a = np.load(PARTS_NPZ, allow_pickle=True)
    parts = {str(n): a["part_mask"][:, i].astype(bool) for i, n in enumerate(a["parts"])}
    lm = TI.landmarks(b["V"].astype(float), parts, z_cuff)
    if lm is None:
        raise IntentPlanError(INTENT_INVALID, "the body landmarks (cuff, crotch) could not be derived")
    return {"z_cuff": lm["z_cuff"], "z_crotch": lm["z_crotch"], "leg": lm["leg"]}


# ---- resolving quantities -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _num(q, what):
    if not isinstance(q, dict) or not isinstance(q.get("value"), (int, float)) or isinstance(q.get("value"), bool):
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"{what} is UNKNOWN or absent in the intent record (it is not defaulted)")
    return float(q["value"])


def _z(q, what, lm):
    if not isinstance(q, dict) or q.get("unit") != "leg_units":
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"{what} is not a leg_units quantity")
    return round(lm["z_cuff"] + _num(q, what) * lm["leg"], ROUND_M)


def _m(q, what):
    v = _num(q, what)
    if q.get("unit") == "mm":
        return v / 1000.0
    if q.get("unit") == "m":
        return v
    raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"{what} is not a length quantity")


def _region(intent, rid):
    r = next((x for x in intent["regions"] if x["id"] == rid), None)
    if r is None:
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"the record declares no region {rid!r}")
    return r


def _anchor_z(intent, aid, lm):
    a = next((x for x in intent["anchors"] if x["id"] == aid), None)
    if a is None:
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"the record declares no anchor {aid!r}")
    d = a.get("derived_from")
    if not d or d.get("formula") != "z_cuff + factor * (z_crotch - z_cuff)":
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"anchor {aid!r} has no landmark derivation")
    return _z(d["factor"], f"anchor {aid}", lm), a


def _ease(intent):
    e = next((x for x in intent["shape_targets"]["ease"] if x["region"] == "gather-ease"), None)
    if e is None:
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, "the record declares no ease law for region 'gather-ease'")
    return e


def derive_plan(intent, lm, *, others=(), intent_sha256=None, plan_binding=None):
    """Pure: the WriterPlan of `intent` on a body with landmarks `lm` ({'z_cuff','z_crotch','leg'})."""
    ease = _ease(intent)
    if ease.get("law") != "SMOOTHSTEP_SHEET_TO_BODY_HUG":
        raise IntentPlanError(INTENT_UNKNOWN_VALUE, f"ease law {ease.get('law')!r} is not one this writer implements")
    cg, bl, ge, fw = (_region(intent, r) for r in ("cuff-gather", "billow-legs", "gather-ease", "fitted-waistband"))
    a0 = _z(cg["extent"]["to"], "cuff-gather.extent.to", lm)
    a1 = _z(bl["extent"]["to"], "billow-legs.extent.to", lm)
    b0, b1 = _z(ge["extent"]["from"], "gather-ease.extent.from", lm), _z(ge["extent"]["to"], "gather-ease.extent.to", lm)
    c0 = _z(fw["extent"]["from"], "fitted-waistband.extent.from", lm)
    rim, rim_a = _anchor_z(intent, "trousers-rim", lm)
    floor, _ = _anchor_z(intent, "rim-floor", lm)
    ceil, _ = _anchor_z(intent, "rim-ceiling", lm)
    hug = _m(ease["limit"], "ease.limit (hug)")
    slope = _num(ease["slope_limit"], "ease.slope_limit")
    slack = _m(ease["lower_slack"], "ease.lower_slack")
    lead_in = _m(ease["law_lead_in"], "ease.law_lead_in")
    end_blend = _m(ease["end_blend"], "ease.end_blend")
    # coherence of the record with itself
    if not (a0 < a1 and abs(a1 - b0) < 1e-6 and b0 < b1 and abs(b1 - c0) < 1e-6 and c0 < rim):
        raise IntentPlanError(INTENT_INCONSISTENT, f"zones are not contiguous and ordered: A {a0}..{a1}, B {b0}..{b1}, C {c0}..{rim}")
    if not (floor < rim < ceil):
        raise IntentPlanError(INTENT_INCONSISTENT, f"rim floor {floor} < intended {rim} < ceiling {ceil} does not hold")
    band = None
    for o in others:
        if o["identity"]["item_id"] == "sash":
            hem, _a = _anchor_z(o, "sash-hem", lm)
            top, _a = _anchor_z(o, "sash-top", lm)
            ov = next((r for r in o["layer_relations"]["relations"] if r["upper"] == "sash" and r["lower"] == "trousers" and r.get("overlap_min")), None)
            if ov is None:
                raise IntentPlanError(INTENT_UNKNOWN_VALUE, "the sash record declares no overlap_min over the trousers")
            overlap = _m(ov["overlap_min"], "sash overlap_min")
            if abs(floor - (hem + overlap)) > 2e-4 or abs(ceil - (top - RIM_BELOW_BAND_TOP_M)) > 2e-4:
                raise IntentPlanError(INTENT_INCONSISTENT, f"rim floor/ceiling {floor}/{ceil} are not band hem {hem} + {overlap} m / band top {top} - {RIM_BELOW_BAND_TOP_M} m")
            band = {"hem": hem, "top": top, "overlap_min_m": overlap, "standing": "EXPECTATION FROM APPROVED IMAGERY (placement-reconciliation.md), not a measurement"}
    z_zero = round(c0 - lead_in, ROUND_M)
    pel_lo, leg_hi = _z(ease["ring_pel_lo"], "ease.ring_pel_lo", lm), _z(ease["ring_leg_hi"], "ease.ring_leg_hi", lm)
    lf = (_z(ease["leg_fade_from"], "ease.leg_fade_from", lm), _z(ease["leg_fade_to"], "ease.leg_fade_to", lm))
    pf = (_z(ease["pel_fade_from"], "ease.pel_fade_from", lm), _z(ease["pel_fade_to"], "ease.pel_fade_to", lm))
    fit0 = _z(ease["pel_fit_zero"], "ease.pel_fit_zero", lm)
    blend = _m(ease["depth_blend"], "ease.depth_blend")
    # cycle 3: the two ring families are valid where each has its evidence (legs below the garment's fork, the pelvis above the body crotch) and never overlap; the earlier rule that put the pelvis window
    # between the crotch and the law start (and let the leg window reach past the crotch) was refuted (support-trace/FINDINGS.md sections 1-2).  The garment's own fork is measured by the writer and refused if contradicted.
    if not (lm["z_crotch"] <= pel_lo <= pf[0] < pf[1] <= z_zero + 1e-9 and lf[0] < lf[1] <= leg_hi + 1e-9 and lf[1] <= pf[0] and pf[0] <= fit0 <= z_zero + 1e-9):
        raise IntentPlanError(INTENT_INCONSISTENT, f"ring-family windows must be disjoint and evidenced: legs fade {lf} (interval end {leg_hi}), pelvis fade {pf} (interval start {pel_lo}, body crotch {lm['z_crotch']}), hug ramp start {fit0}, law start {z_zero}")
    if not 0.0 <= blend <= 0.1:
        raise IntentPlanError(INTENT_INCONSISTENT, f"ease.depth_blend {blend} m is outside 0..0.1 m")
    plan = {
        "schema": PLAN_SCHEMA,
        "product": intent["identity"]["product"], "component": intent["identity"]["component_id"], "item": intent["identity"]["item_id"],
        "landmarks": {k: round(float(v), 6) for k, v in lm.items()},
        "z_band": rim,
        "rim": {"intended": rim, "floor": floor, "ceiling": ceil, "uncertainty_m": _m(rim_a["uncertainty"], "trousers-rim uncertainty")},
        "band": band,
        "zones": {"A": {"z_lo": a0, "z_hi": a1, "kind": "billow", "gate": "T14 sheet +- tolerance"},
                  "B": {"z_lo": b0, "z_hi": b1, "kind": "ease", "gate": "T14 corridor [body + hug - slack, sheet + tolerance], slope"},
                  "C": {"z_lo": c0, "z_hi": rim, "kind": "fitted_waistband", "gate": "T7 / T8 / T10 / T10b caps"}},
        "hybrid": {"off_m": hug, "z_zero": z_zero, "z_full": c0, "z_pel_lo": round(pel_lo, ROUND_M), "z_leg_hi": round(leg_hi, ROUND_M), "leg_fade": [round(lf[0], ROUND_M), round(lf[1], ROUND_M)],
                   "pel_fade": [round(pf[0], ROUND_M), round(pf[1], ROUND_M)], "pel_fit_zero": round(fit0, ROUND_M), "normal_smooth_m": NORMAL_SMOOTH_M, "source_fit_law": dict(SOURCE_FIT_LAW), "pre_port_clearance": True, "post_fit_law": dict(POST_FIT_LAW), "pre_port_root_margin_m": PRE_PORT_ROOT_MARGIN_M, "env_floor": True, "flap_flatten": dict(FLAP_FLATTEN), "crotch_lift": dict(CROTCH_LIFT), "refine_limit_mm": REFINE_LIMIT_MM, "lobe_flatten_field_smooth_m": LOBE_FLATTEN_FIELD_SMOOTH_M, "shard_relax": dict(SHARD_RELAX), "rim_smooth": dict(RIM_SMOOTH), "outline_match": {**OUTLINE_MATCH, "z_lo": round(b0 - OUTLINE_MATCH["margin_below_zone_m"], ROUND_M), "z_hi": b1}, "env_field_cell_m": ENV_FIELD_CELL_M, "guard_scope": "RETAINED_SHELL"},
        "shape": {"z_out": [rim, round(rim + end_blend, ROUND_M)],
                  "ease": {"z0": b0, "z1": b1, "hug_m": hug, "grid_step_m": 0.002, "window_m": 0.002, "passes": 3, "law": ease["law"], "slope_limit": slope, "lower_slack_m": slack, "depth_blend_m": blend, "z_free_hi": rim, "depth_smooth": {**DEPTH_SMOOTH, "z_lo": b0}, "clearance_limit": dict(CLEARANCE_LIMIT), "depth_slope": dict(DEPTH_SLOPE)}},
        "waist_ext": False, "lattice": False,
        "profile": {"axis_policy": "preserve_garment"},
        "standing": {"rim": "LEAD DETERMINATION (placement-reconciliation.md section 6; ruling pending), reading error about 8 mm",
                     "zones": "LEAD CONSTRUCTION DETERMINATION (0.78 / 0.95 m), not a measurement and not a Gary verdict",
                     "hug": "PRODUCT (hybrid law off_m 3.8 mm)", "slope_limit": "PRODUCT (0.62, the repo's own proposed limit)"},
    }
    plan["intent"] = {"path": (plan_binding or {}).get("intent_rel"), "sha256": intent_sha256}
    plan["plan_sha256"] = canonical_sha256({k: v for k, v in plan.items() if k not in ("plan_sha256", "intent")})
    return plan


def writer_plan(repo_root=REPO, *, intent_rel=TROUSERS_INTENT, check_source=True, lm=None):
    """The WriterPlan for the writer: record loaded through the ComponentPlan, body and source hashes checked, landmarks measured on the record's body.  Returns (plan, bound)."""
    bound = load_bound(repo_root, intent_rel)
    verify_files(bound["intent"], source=check_source)
    lm = lm or body_landmarks(bound["intent"])
    return derive_plan(bound["intent"], lm, others=bound["others"], intent_sha256=bound["intent_sha256"], plan_binding=bound), bound


def receipt_block(plan, bound):
    """What the writer ECHOES into its receipt (receipt['intent']).  An echo: the detectors re-derive the plan from the record and compare."""
    return {"path": bound["intent_rel"], "sha256": bound["intent_sha256"], "plan_sha256": plan["plan_sha256"], "zones": plan["zones"], "rim_target": plan["rim"],
            "plan_binding": {"component_plan": bound["plan_rel"], "component_plan_sha256": bound["plan_sha256"], "component_id": plan["component"], "intent_records": list(bound["plan_doc"]["intent_records"])},
            "hybrid": plan["hybrid"], "z_band": plan["z_band"], "shape": plan["shape"], "waist_ext": plan["waist_ext"], "lattice": plan["lattice"]}


# ---- verifying a receipt against the record -------------------------------------------------------------------------------------------------------------------------------------------------------------
def _close(a, b, tol=1e-6):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _same(a, b, tol=1e-6):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return _close(a, b, tol)
    return a == b


def verify_receipt_intent(receipt, *, lm=None, repo_root=REPO):
    """BOUND / UNBOUND / MISMATCH for a derivation receipt.
      UNBOUND   no `intent` block (a historical candidate; the caller decides what UNBOUND may satisfy)
      MISMATCH  the block names a record the component plan does not bind, the record's bytes differ from the echoed sha256, the record fails its own checks, the echoed zones / rim target / plan hash differ from the plan re-derived
                from the record, or the receipt's OWN hybrid / lobe-cut / waist-extension values contradict the plan ('writer redefined the zone')
      BOUND     everything agrees.
    `lm` = {'z_cuff','z_crotch','leg'} measured on the body by the caller (the detectors pass theirs); when absent they are measured on the record's hash-checked body.  Returns {status, reasons, plan, intent, anchors}."""
    blk = (receipt or {}).get("intent") if isinstance(receipt, dict) else None
    if not isinstance(blk, dict):
        return {"status": UNBOUND, "reasons": ["the receipt carries no intent block"], "plan": None, "intent": None}
    bad = lambda *r: {"status": MISMATCH, "reasons": list(r), "plan": None, "intent": None}      # noqa: E731
    rel = blk.get("path")
    if not isinstance(rel, str):
        return bad("the intent block names no record path")
    try:
        bound = load_bound(repo_root, rel)
        verify_files(bound["intent"], source=False)
        lmx = lm or body_landmarks(bound["intent"])
        lmx = {"z_cuff": float(lmx["z_cuff"]), "z_crotch": float(lmx["z_crotch"]), "leg": float(lmx["z_crotch"]) - float(lmx["z_cuff"])}
        plan = derive_plan(bound["intent"], lmx, others=bound["others"], intent_sha256=bound["intent_sha256"], plan_binding=bound)
    except IntentPlanError as exc:
        return bad(f"{exc.code}: {exc.reason}")
    reasons = []
    profile = (receipt.get("profile") or {}).get("params") or {}
    expected_axis = plan["profile"]["axis_policy"]
    if profile.get("axis_policy") != expected_axis or (profile.get("pelvis") or {}).get("axis_policy", expected_axis) != expected_axis:
        reasons.append("writer redefined profile.axis_policy; loose cloth must retain the garment frame")
    if blk.get("sha256") != bound["intent_sha256"]:
        reasons.append(f"the echoed intent sha256 {str(blk.get('sha256'))[:12]} is not the record's bytes {bound['intent_sha256'][:12]}")
    if blk.get("plan_sha256") != plan["plan_sha256"]:
        reasons.append("the echoed plan_sha256 is not the plan derived from the record")
    if not _same(blk.get("zones"), plan["zones"]):
        reasons.append("the echoed zones differ from the record's zones")
    if not _same(blk.get("rim_target"), plan["rim"]):
        reasons.append("the echoed rim target differs from the record's rim anchors")
    pb = blk.get("plan_binding") or {}
    if pb.get("component_plan_sha256") != bound["plan_sha256"] or rel not in (pb.get("intent_records") or ()):
        reasons.append("the echoed component-plan binding is not the plan's")
    reg = (receipt.get("registration") or {}) if isinstance(receipt, dict) else {}
    hy = reg.get("hybrid") or {}
    for k in ("z_zero", "z_full", "z_pel_lo", "z_leg_hi", "pel_fit_zero"):
        if not _close(hy.get(k), plan["hybrid"][k], 1e-6):
            reasons.append(f"writer redefined the zone: receipt hybrid.{k} = {hy.get(k)} but the intent plan says {plan['hybrid'][k]}")
    for k in ("leg_fade", "pel_fade"):
        if not _same(hy.get(k), plan["hybrid"][k], 1e-6):
            reasons.append(f"writer redefined the zone: receipt hybrid.{k} = {hy.get(k)} but the intent plan says {plan['hybrid'][k]}")
    if not _close(hy.get("normal_smooth_m"), plan["hybrid"]["normal_smooth_m"], 1e-9):
        reasons.append(f"writer redefined the body normal field: receipt hybrid.normal_smooth_m = {hy.get('normal_smooth_m')} but the intent plan says {plan['hybrid']['normal_smooth_m']}")
    if hy.get("guard_scope") != "RETAINED_SHELL":
        reasons.append("writer narrowed or widened the damage-check scope (receipt hybrid.guard_scope is not RETAINED_SHELL)")
    if not _close(hy.get("pre_port_root_margin_m"), plan["hybrid"]["pre_port_root_margin_m"], 1e-9):
        reasons.append(f"writer redefined the owned tail-root zone: receipt hybrid.pre_port_root_margin_m = {hy.get('pre_port_root_margin_m')} but the intent plan says {plan['hybrid']['pre_port_root_margin_m']}")
    if not _same(hy.get("post_fit_law"), plan["hybrid"]["post_fit_law"], 1e-9):
        reasons.append(f"writer redefined the post-fit law: receipt hybrid.post_fit_law = {hy.get('post_fit_law')} but the intent plan says {plan['hybrid']['post_fit_law']}")
    if hy.get("pre_port_clearance") is not True:
        reasons.append("writer dropped the pre-port clearance repair (receipt hybrid.pre_port_clearance is not true)")
    if not _same(hy.get("source_fit_law"), plan["hybrid"]["source_fit_law"], 1e-9):
        reasons.append(f"writer redefined the source-fit law: receipt hybrid.source_fit_law = {hy.get('source_fit_law')} but the intent plan says {plan['hybrid']['source_fit_law']}")
    if not _close(hy.get("env_field_cell_m"), plan["hybrid"]["env_field_cell_m"], 1e-9):
        reasons.append(f"writer redefined the envelope field: receipt hybrid.env_field_cell_m = {hy.get('env_field_cell_m')} but the intent plan says {plan['hybrid']['env_field_cell_m']}")
    if hy.get("env_floor") is not True:
        reasons.append("writer dropped the bounded envelope cap (receipt hybrid.env_floor is not true)")
    if not _close(hy.get("off_m"), plan["hybrid"]["off_m"], 1e-9):
        reasons.append(f"writer redefined the standoff: receipt hybrid.off_m = {hy.get('off_m')} but the intent plan says {plan['hybrid']['off_m']}")
    lobes = reg.get("lobes_cut") or {}
    if not _close(lobes.get("z_band"), plan["z_band"], 1e-6):
        reasons.append(f"writer redefined the rim: receipt lobes_cut.z_band = {lobes.get('z_band')} but the intent plan says {plan['z_band']}")
    if reg.get("waist_extension"):
        reasons.append("writer built a waist extension that the intent plan forbids (waist_ext False)")
    sh = reg.get("shape_cfg") or {}
    if not _same(sh.get("z_out"), plan["shape"]["z_out"]) or not _same(sh.get("ease"), plan["shape"]["ease"]):
        reasons.append("writer redefined the shape ease: receipt shape_cfg.z_out / ease differ from the intent plan")
    status = BOUND if not reasons else MISMATCH
    return {"status": status, "reasons": reasons, "plan": plan, "intent": bound["intent"],
            "anchors": {"rim_intended": plan["rim"]["intended"], "rim_floor": plan["rim"]["floor"], "rim_ceiling": plan["rim"]["ceiling"],
                        "sash_hem": None if not plan["band"] else plan["band"]["hem"], "sash_top": None if not plan["band"] else plan["band"]["top"]}}


def receipt_intent_status(receipt, lm=None, repo_root=REPO) -> str:
    return verify_receipt_intent(receipt, lm=lm, repo_root=repo_root)["status"]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Print the trousers WriterPlan derived from the intent record (read only; never starts a writer).")
    ap.add_argument("--no-source-hash", action="store_true", help="skip hashing the Meshy model")
    a = ap.parse_args(argv)
    plan, _ = writer_plan(check_source=not a.no_source_hash)
    print(json.dumps(plan, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
