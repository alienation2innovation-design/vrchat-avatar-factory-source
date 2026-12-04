"""Milestone 2 (gameplan 2026-10-24, amendments R1-R6): coarse PLACEMENT checks driven by an INTENT record, measured on a candidate mesh in the BODY'S OWN FRAME.

Why this exists.  The trousers instruments (trousers_instruments.py) bind a few landmarks but carry world-height constants in places (the billow zone starts at a fixed 0.25 m; the writer's cuff is 0.165 m).  These checks consume the
record (contracts/components/<product>/intent/*.json, schema af-component-intent/1) and ask only semantic questions:

    waistband   a. is the waist rim at the record's landmark-bound anchor (z_cuff + factor * (z_crotch - z_cuff), minus the record's tolerance), and under the sash top?
    width       b. does the billow zone follow the record's shape-target profile (the B2 sheet, in leg units, via TI.billow_sheet_profile)?
    cuff        c. does each hem sit at the cuff-bottom landmark?
    openings    d. is every expected opening open (a boundary loop at its anchor AND nothing across the passage), and is there no other open passage?
    rigid       e. does a rigid region keep its shape (similarity fit: scale 1, residual ~0), and optionally its seat (no translation/rotation)?
    rigid_seat     the frozen volumetric hand clearance (factory/avatar/cuff_hand_clearance.py) for a wrist-worn rigid part
    layer_order f. does the upper layer stay OUTSIDE the lower (the record's layer_relations)?
    standoff    g. does the fitted waistband stay within the record's standoff cap of the body (HY.fitted_standoff, unchanged)?

THE FRAME.  `BodyFrame.from_body` derives yaw from the body alone (the tail is the back), the lateral/depth origin and the floor, so every height is measured above THIS body's floor and every landmark is re-derived from THIS body (z_crotch,
ankle, tail root).  Translating or yawing body and candidate together cannot change a verdict; a body variant (legs/torso/height scaled) moves every landmark with it.  No height is copied from lod-z2 except the unitless cuff-over-ankle ratio
CUFF_OVER_ANKLE (see its comment), which is calibrated so lod-z2 reproduces the writer's frozen 0.165 m cuff anchor.

RULES.  Every check returns {"status": "PASS" | "FAIL" | "UNMEASURED", "pass": bool, ...measured fields}.  UNMEASURED (an input is absent, unresolved, UNKNOWN in the record, or does not describe these bytes) is NEVER a pass, and a check that
does not apply to an intent record says NOT_APPLICABLE (derived from the record, never from absence of data) and is excluded from the aggregate explicitly.  No gate threshold of the trousers instruments is altered; the limits this module
adds are marked PROPOSED and returned in every result that uses them.  Every result carries the mesh sha256 of the bytes measured (`mesh_sha256`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tools.phase import b2_sheet_profile as SHEET
from tools.phase import clearance as CL
from tools.phase import s6_hybrid as HY
from tools.phase import silhouette as SIL
from tools.phase import trousers_instruments as TI

REPO = Path(__file__).resolve().parents[2]
INTENT_DIR = REPO / "contracts" / "components" / "lord-z" / "intent"

# ---- limits THIS module adds (PROPOSED, returned in every result that uses them; none alters a gate of trousers_instruments) -------------------------------------------------------------------------------
CUFF_OVER_ANKLE = 0.8975           # z_cuff / z_ankle, unitless.  The record says the cuff-bottom number "is measured per body, never stored"; the writer's frozen anchor is 0.165 m (s6_garment_derive.ANCHORS) and the body's narrowest
                                   # lower-leg section (the ankle) is at 0.1839 m on lod-z2; this ratio (scale-free, so a body variant moves it with the body) reproduces 0.165 m there (0.18385 m ankle).  CALIBRATION, ruling needed.
CUFF_TOL_LEG = 0.02                # a hem may sit this far (leg units; 13 mm on lod-z2) from the cuff-bottom landmark.  PROPOSED: the record gives cuff-bottom no uncertainty.
TAIL_MATCH_LEG = 0.30              # a boundary loop is the tail port when its centre is within this (leg units) of the tail root.  PROPOSED matching radius, not a pass limit.
LAYER_EPS_MM = 1.0                 # an upper-layer sample may sit this far inside the lower layer's surface before the order counts as reversed.  PROPOSED (sign noise of the nearest-normal signed distance).
LAYER_MAX_INSIDE_FRAC = 0.001      # 0.1 % of the samples: the nearest-surface sign is noisy next to a few body creases (measured on the known-good shells: <= 0.01 %); a reversed layer is >= 1 %.  PROPOSED.
RIGID_SCALE_TOL = 1e-3             # |scale - 1| of the similarity fit.  PROPOSED.
RIGID_RESID_MM = 0.10              # max residual after the best rigid (scale 1) fit.  PROPOSED.
RIGID_MOVE_MM = 0.5                # a rigid region that must stay seated may not translate more than this (the frozen gap_min of the placement contract).  PROPOSED reuse.
RIGID_ROT_DEG = 0.5
TAIL_SPAN_RADII = 0.6              # half-length of the tail port's ray-through segment, in equivalent loop radii.  Method constant.
SEG_SPAN_LEG = (0.15, 0.05)        # the ray-through test spans this far (leg units) into / out of an opening.  Method constant.

STATUSES = ("PASS", "FAIL", "UNMEASURED", "NOT_APPLICABLE")


def _r(status, **kw):
    return {"status": status, "pass": status == "PASS", **kw}


def _unm(why, **kw):
    return _r("UNMEASURED", problem=why, **kw)


def combine(results):
    """FAIL if any FAIL; PASS only if there is at least one applicable result and all are PASS; else UNMEASURED.  NOT_APPLICABLE entries are excluded (and counted by the caller)."""
    st = [r["status"] for r in results if r["status"] != "NOT_APPLICABLE"]
    if any(s == "FAIL" for s in st):
        return "FAIL"
    if st and all(s == "PASS" for s in st):
        return "PASS"
    return "UNMEASURED"


def mesh_sha256(V, F):
    """The sha256 of a mesh's canonical bytes (float64 little-endian vertices, int64 faces).  Distinct from the npz FILE hash; it is the identity every measurement here is bound to."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(V, "<f8")).tobytes() + np.ascontiguousarray(np.asarray(F, "<i8")).tobytes()).hexdigest()


def intent_sha256(intent):
    return hashlib.sha256(json.dumps(intent, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_intent(item_id, directory=None):
    return json.loads((Path(directory) if directory else INTENT_DIR).joinpath(item_id + ".json").read_text(encoding="utf-8"))


# ---- the body's own frame and landmarks --------------------------------------------------------------------------------------------------------------------------------------------------------------------
class BodyFrame:
    """Rigid map world -> body frame: yaw about the vertical so the tail (the back) is +y, lateral/depth origin at the legs' lateral centre and the torso's depth centre, z origin at the floor (lowest lower-leg vertex)."""

    def __init__(self, theta, origin):
        self.theta = float(theta)
        self.origin = np.asarray(origin, float)

    def _R(self):
        c, s = math.cos(self.theta), math.sin(self.theta)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def apply(self, P):
        return np.asarray(P, float) @ self._R().T - self.origin

    @classmethod
    def from_body(cls, BV, parts):
        BV = np.asarray(BV, float)
        tail = BV[parts["tail"]]
        if not len(tail):
            raise ValueError("the body has no tail part: its back (and so its frame) cannot be derived")
        H = float(np.ptp(BV[:, 2]))
        root = tail[tail[:, 2] > tail[:, 2].max() - 0.016 * H].mean(0)
        tc = BV[parts["torso"]].mean(0)
        b = root[:2] - tc[:2]
        theta = math.pi / 2.0 - math.atan2(b[1], b[0])
        fr = cls(theta, np.zeros(3))
        R = fr.apply(BV)
        ll = R[parts["lower-legs"]]
        fr.origin = np.array([0.5 * (ll[:, 0].min() + ll[:, 0].max()), R[parts["torso"]][:, 1].mean(), ll[:, 2].min()])
        return fr

    def describe(self):
        return {"yaw_deg": math.degrees(self.theta), "origin_after_yaw": [float(x) for x in self.origin]}


def _ankle_z(BVf, BF, parts, z_crotch):
    """Height of the narrowest lower-leg section (bounding-box area of the plane section of each leg, smoothed), averaged over the legs; None when a leg has no section."""
    ll = parts["lower-legs"]
    Fm = np.asarray(BF)[ll[BF].all(1)]
    zs = np.linspace(0.10 * z_crotch, 0.60 * z_crotch, 251)
    out = []
    for sgn in (1.0, -1.0):
        Fs = Fm[(BVf[Fm][:, :, 0].mean(1) * sgn) > 0]
        if not len(Fs):
            return None
        e = SIL.slice_extents(BVf, Fs, zs, x_abs_max=10.0)
        area = (e["xmax"] - e["xmin"]) * (e["ymax"] - e["ymin"])
        if not np.isfinite(area).all():
            return None
        k = np.ones(9) / 9.0
        sm = np.convolve(np.pad(area, 4, mode="edge"), k, mode="valid")
        out.append(float(zs[int(np.argmin(sm))]))
    return float(np.mean(out))


def body_landmarks(BVf, BF, parts):
    """Landmarks of a body already in ITS OWN frame: z_crotch (TI.crotch_z: lowest thighs/torso midline vertex, tail left out), z_ankle, z_cuff = CUFF_OVER_ANKLE * z_ankle, leg, tail_root (xyz).  None when the crotch is not found."""
    zc = TI.crotch_z(BVf, parts)
    if zc is None:
        return None
    za = _ankle_z(BVf, BF, parts, zc)
    if za is None:
        return None
    z_cuff = CUFF_OVER_ANKLE * za
    if not zc > z_cuff:
        return None
    tail = BVf[parts["tail"]]
    H = float(np.ptp(BVf[:, 2]))
    root = tail[tail[:, 2] > tail[:, 2].max() - 0.016 * H].mean(0)
    deep = tail[(tail[:, 2] < tail[:, 2].max() - 0.06 * H) & (tail[:, 2] > tail[:, 2].max() - 0.10 * H)]
    if not len(deep):
        return None
    d = deep.mean(0) - root
    d = d / np.linalg.norm(d)
    return {"z_crotch": float(zc), "z_ankle": za, "z_cuff": float(z_cuff), "leg": float(zc - z_cuff), "tail_root": [float(x) for x in root], "tail_dir": [float(x) for x in d], "height": H}


def resolve_anchor(a, lm):
    """An intent anchor -> {"z": ...} or {"xyz": ...} or None (unresolved: the caller reports UNMEASURED, never guesses).  Supports the record's one derivation form: z_cuff + factor (leg_units) * (z_crotch - z_cuff)."""
    d = a.get("derived_from")
    if d:
        f = d.get("factor") or {}
        if d.get("formula") != "z_cuff + factor * (z_crotch - z_cuff)" or f.get("unit") != "leg_units" or not isinstance(f.get("value"), (int, float)):
            return None
        return {"z": lm["z_cuff"] + float(f["value"]) * (lm["z_crotch"] - lm["z_cuff"]), "derived": True}
    name = a.get("landmark")
    if name in ("z_cuff", "z_crotch"):
        return {"z": lm[name]}
    if name == "tail_root":
        return {"xyz": lm["tail_root"]}
    return None


class Context:
    """A body, a candidate and an intent record in the body's own frame.  Everything a check reads is here; the candidate's mesh sha256 is the identity every result is bound to."""

    def __init__(self, intent, BV, BF, parts, V, F, *, frame=None):
        self.intent = intent
        self.BV, self.BF, self.parts = np.asarray(BV, float), np.asarray(BF, np.int64), parts
        self.V, self.F = np.asarray(V, float), np.asarray(F, np.int64)
        self.frame = frame or BodyFrame.from_body(self.BV, parts)
        self.BVf = self.frame.apply(self.BV)
        self.Vf = self.frame.apply(self.V)
        self.lm = body_landmarks(self.BVf, self.BF, parts)
        self.sha = mesh_sha256(self.V, self.F)
        self.anchors = {}
        if self.lm is not None:
            for a in intent.get("anchors", []):
                self.anchors[a["id"]] = resolve_anchor(a, self.lm)

    def base(self, **kw):
        return {"candidate_sha256": self.sha, "intent_item": self.intent.get("identity", {}).get("item_id"), "frame": self.frame.describe(), **kw}

    def anchor(self, aid):
        return self.anchors.get(aid)

    def leg_z(self, v):
        return self.lm["z_cuff"] + float(v) * self.lm["leg"]


def _no_lm(ctx):
    return _unm("the body landmarks (crotch, ankle) could not be derived", candidate_sha256=ctx.sha)


# ---- a. waistband / anchor placement -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def check_waistband(ctx, sash_intent=None):
    """The waist opening's anchor (record: opening 'waist' -> anchor) is a landmark-derived height.  The rim loop of the candidate (TI.rim_profile on frame coordinates) must be >= the record's rim-floor anchor (else anchor - the record's tolerance) in every one of 36 sectors,
    and <= the record's rim-ceiling anchor (else the companion sash record's sash-top anchor - TI.RIM_CEIL_BELOW_SASH_TOP_M).  Without a sash record the ceiling is UNMEASURED and so is the verdict unless the floor already FAILS."""
    if ctx.lm is None:
        return _no_lm(ctx)
    it = ctx.intent
    op = next((o for o in it.get("openings_and_connections", []) if o.get("kind") == "opening" and o.get("id") == "waist"), None)
    if op is None:
        return _r("NOT_APPLICABLE", reason="the record declares no 'waist' opening", candidate_sha256=ctx.sha)
    anc = ctx.anchor(op.get("anchor"))
    if anc is None or "z" not in anc:
        return _unm("the waist anchor %r does not resolve to a height on this body" % op.get("anchor"), candidate_sha256=ctx.sha)
    # the rim FLOOR: the record's 'rim-floor' anchor when it declares one (band hem + overlap, 2026-10-24), else intended - the record's numeric tolerance (the earlier 'rim-vs-navel' / 'rim-below-intended' form)
    floor_anchor = ctx.anchor("rim-floor")
    ceil_anchor = ctx.anchor("rim-ceiling")
    if floor_anchor is not None and "z" in floor_anchor:
        floor, floor_note = floor_anchor["z"], "rim-floor anchor of the record"
    else:
        tol = next((t for t in it.get("qualification", {}).get("tolerances", []) if t.get("id") in ("rim-below-intended", "rim-vs-navel")), None)
        if tol is None or not isinstance(tol["limit"].get("value"), (int, float)) or tol["limit"].get("unit") != "m":
            return _unm("the record carries no rim-floor anchor and no numeric rim tolerance (UNKNOWN stays UNKNOWN)", candidate_sha256=ctx.sha)
        floor, floor_note = anc["z"] - float(tol["limit"]["value"]), "intended - tolerance %s" % tol["id"]
    rim = TI.rim_profile(ctx.Vf, ctx.F, min_z=ctx.lm["z_cuff"] + 0.5 * ctx.lm["leg"])
    if rim is None or rim["empty_sectors"]:
        return _unm("no closed waist rim loop above the knee on the candidate", candidate_sha256=ctx.sha, empty_sectors=None if rim is None else rim["empty_sectors"])
    short = int((rim["sector_min_z"] < floor).sum())
    ceil = None
    sash_note = "no companion sash record"
    if ceil_anchor is not None and "z" in ceil_anchor:
        ceil, sash_note = ceil_anchor["z"], "rim-ceiling anchor of the record (band top - 5 mm)"
    elif sash_intent is not None:
        sa = next((a for a in sash_intent.get("anchors", []) if a.get("id") == "sash-top"), None)
        sr = resolve_anchor(sa, ctx.lm) if sa else None
        if sr and "z" in sr:
            ceil = sr["z"] - TI.RIM_CEIL_BELOW_SASH_TOP_M
            sash_note = "sash-top anchor of the sash record"
    high = None if ceil is None else int((rim["sector_max_z"] > ceil).sum())
    leg = ctx.lm["leg"]
    fields = {"target_m": anc["z"], "floor_m": floor, "floor_source": floor_note, "ceiling_m": ceil, "ceiling_source": sash_note, "rim_z_min_m": rim["z_min"], "rim_z_max_m": rim["z_max"], "shortfall_m": max(0.0, floor - rim["z_min"]),
              "sectors_below_floor": short, "sectors_above_ceiling": high, "rim_min_over_target_leg_units": (rim["z_min"] - anc["z"]) / leg, "target_leg_units_above_cuff": (anc["z"] - ctx.lm["z_cuff"]) / leg,
              "landmarks": ctx.lm, "uncertainty_note": "anchor uncertainty +-3 cm is reported by the record, not used as a pass margin"}
    if short:
        return _r("FAIL", reason="waist rim below the landmark floor in %d of 36 sectors" % short, candidate_sha256=ctx.sha, **fields)
    if high is None:
        return _unm("floor holds but the ceiling cannot be measured (no companion sash record)", candidate_sha256=ctx.sha, **fields)
    if high:
        return _r("FAIL", reason="waist rim above the sash-top ceiling in %d sectors" % high, candidate_sha256=ctx.sha, **fields)
    return _r("PASS", candidate_sha256=ctx.sha, **fields)


# ---- b. width against the shape-target profile ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _leg_extent(ctx, ext):
    if isinstance(ext, dict) and isinstance(ext.get("value"), (int, float)) and ext.get("unit") == "leg_units":
        return ctx.leg_z(ext["value"])
    return None


def check_width(ctx, contract=None):
    """Wrong width: the billow region's heights (extent in leg units from the record, so they move with the body) are gated by the record's silhouette reference (the B2 sheet contract) exactly as T14 does it
    (TI.billow_sheet_profile; sheet scaled by THIS body's leg length).  The record's sheet sha256 must be the contract image's.  Depth is UNKNOWN in the record and is not measured."""
    if ctx.lm is None:
        return _no_lm(ctx)
    reg = next((r for r in ctx.intent.get("regions", []) if r.get("zone_kind") == "billow" and any(c.get("kind") == "profile_gate" for c in r.get("constraints", []))), None)
    if reg is None:
        return _r("NOT_APPLICABLE", reason="the record declares no billow region gated by a profile", candidate_sha256=ctx.sha)
    sil = next((s for s in ctx.intent.get("shape_targets", {}).get("silhouettes", []) if s.get("region") == reg["id"]), None)
    c = contract or SHEET.load_contract()
    if sil is None or not SHEET.usable(c):
        return _unm("no silhouette reference for the billow region, or the sheet contract is absent", candidate_sha256=ctx.sha)
    if sil.get("sha256") != c["image"]["sha256"]:
        return _unm("the record's silhouette sha256 is not the sheet contract's image", candidate_sha256=ctx.sha)
    z_lo, z_hi = _leg_extent(ctx, reg["extent"].get("from")), _leg_extent(ctx, reg["extent"].get("to"))
    if z_lo is None or z_hi is None:
        return _unm("the billow region's extent does not resolve in leg units", candidate_sha256=ctx.sha)
    lm = {"z_cuff": ctx.lm["z_cuff"], "leg": ctx.lm["leg"]}
    zones = {"billow": {"z_lo": z_lo, "z_hi": z_hi}}
    er = next((r for r in ctx.intent.get("regions", []) if r.get("zone_kind") == "ease"), None)               # the gather corridor (zone B), when the record declares one: same corridor and slope as T14
    el = None if er is None else next((e for e in ctx.intent.get("shape_targets", {}).get("ease", []) if e.get("region") == er["id"]), None)
    if er is not None and el is not None:
        e_lo, e_hi = _leg_extent(ctx, er["extent"].get("from")), _leg_extent(ctx, er["extent"].get("to"))
        vals = [el.get("limit", {}).get("value"), el.get("lower_slack", {}).get("value"), el.get("slope_limit", {}).get("value")]
        if e_lo is None or e_hi is None or not all(isinstance(v, (int, float)) for v in vals):
            return _unm("the record's gather corridor or its ease law does not resolve", candidate_sha256=ctx.sha)
        zones["ease"] = {"z_lo": e_lo, "z_hi": e_hi, "hug_mm": float(vals[0]), "lower_slack_mm": float(vals[1]), "slope_limit": float(vals[2])}
    t = TI.billow_sheet_profile(ctx.Vf, ctx.F, ctx.BVf, ctx.BF, ctx.parts, lm, zones, c)
    t.pop("_table_mm", None)
    t["candidate_sha256"] = ctx.sha
    t["zone_leg_units"] = [reg["extent"]["from"]["value"], reg["extent"]["to"]["value"]]
    t["depth"] = "UNKNOWN in the record: not measured"
    if t["status"] == "FAIL":
        t["reason"] = "billow wider than the sheet's upper band at %d heights / narrower than its lower band at %d" % (t["heights_over_upper"], t["heights_under_lower"])
        t["direction"] = "over" if t["heights_over_upper"] >= t["heights_under_lower"] else "under"
    return t


# ---- boundary loops ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _loops(ctx):
    W, loops = TI.loops_of(ctx.Vf, ctx.F, min_len=3)
    return W, [np.asarray(l) for l in loops]


def _loop_info(W, loop):
    P = W[loop]
    c = P.mean(0)
    return {"vertices": int(len(loop)), "centroid": [float(x) for x in c], "z_mean": float(c[2]), "z_min": float(P[:, 2].min()), "z_range": float(np.ptp(P[:, 2])), "plan_extent": float(np.ptp(P[:, 0]) + np.ptp(P[:, 1]))}


def _segment_crossings(V, F, p0, p1):
    """Number of triangles the segment p0-p1 crosses (Moller-Trumbore, vectorised)."""
    tri = np.asarray(V, float)[F]
    d = np.asarray(p1, float) - np.asarray(p0, float)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-14
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = np.asarray(p0, float) - tri[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * (q @ d)
    t = f * np.einsum("ij,ij->i", e2, q)
    return int((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)).sum())


def _opening_kind(intent, op):
    a = next((x for x in intent.get("anchors", []) if x["id"] == op.get("anchor")), None)
    if a is None:
        return None
    if a.get("landmark") == "tail_root":
        return "tail"
    if a.get("landmark") == "z_navel":                          # the earlier navel-named rim anchor
        return "waist"
    if a.get("landmark") == "z_cuff":
        return "waist" if a.get("derived_from") else "hem"       # a rim anchor is z_cuff + factor * leg (derived); the hem is the plain cuff-bottom landmark
    return None


def _match_loops(ctx, W, loops):
    """Assign boundary loops to the record's openings (by the anchor kind, not by a fixed height).  Returns (assignments {opening id: loop index | None | 'UNSUPPORTED'}, unmatched loop indices)."""
    lm, leg = ctx.lm, ctx.lm["leg"]
    info = [_loop_info(W, l) for l in loops]
    used, out = set(), {}
    ops = [o for o in ctx.intent.get("openings_and_connections", []) if o.get("kind") == "opening"]
    order = {"waist": 0, "tail": 1, "hem": 2}
    for op in sorted(ops, key=lambda o: order.get(_opening_kind(ctx.intent, o), 9)):
        kind = _opening_kind(ctx.intent, op)
        pick = None
        if kind == "waist":
            c = [i for i, x in enumerate(info) if i not in used and x["z_mean"] > lm["z_cuff"] + 0.5 * leg]
            pick = max(c, key=lambda i: info[i]["plan_extent"]) if c else None
        elif kind == "tail":
            r = np.asarray(lm["tail_root"])
            c = [(np.linalg.norm(np.asarray(info[i]["centroid"]) - r), i) for i in range(len(loops)) if i not in used]
            c = [t for t in c if t[0] <= TAIL_MATCH_LEG * leg]
            pick = min(c)[1] if c else None
        elif kind == "hem":
            sgn = 1.0 if op["id"].endswith("left") else (-1.0 if op["id"].endswith("right") else None)
            if sgn is None:
                out[op["id"]] = "UNSUPPORTED"
                continue
            c = [i for i, x in enumerate(info) if i not in used and x["z_mean"] < lm["z_cuff"] + 0.3 * leg and x["centroid"][0] * sgn > 0]
            pick = min(c, key=lambda i: info[i]["z_mean"]) if c else None
        else:
            out[op["id"]] = "UNSUPPORTED"
            continue
        out[op["id"]] = pick
        if pick is not None:
            used.add(pick)
    return out, [i for i in range(len(loops)) if i not in used], info


def _loop_axis(lm, kind):
    """The passage direction: vertical for the waist and the hems; for the tail port the tail's own direction leaving the root (the tail hangs down and back from the pelvis)."""
    return np.asarray(lm["tail_dir"]) if kind == "tail" else np.array([0.0, 0.0, 1.0])


# ---- c. cuff placement ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def check_cuff(ctx):
    """Each hem opening's boundary loop must sit at the cuff-bottom anchor: |lowest hem vertex - z_cuff| <= CUFF_TOL_LEG leg units (z_cuff is the lowest vertex of the cuff by the capability table's definition)."""
    if ctx.lm is None:
        return _no_lm(ctx)
    hems = [o for o in ctx.intent.get("openings_and_connections", []) if o.get("kind") == "opening" and _opening_kind(ctx.intent, o) == "hem"]
    if not hems:
        return _r("NOT_APPLICABLE", reason="the record declares no hem opening", candidate_sha256=ctx.sha)
    W, loops = _loops(ctx)
    assign, _, info = _match_loops(ctx, W, loops)
    leg, rows, status = ctx.lm["leg"], {}, "PASS"
    for op in hems:
        pick = assign.get(op["id"])
        anc = ctx.anchor(op.get("anchor"))
        if pick in (None, "UNSUPPORTED") or anc is None or "z" not in anc:
            rows[op["id"]] = {"status": "UNMEASURED", "problem": "no hem loop found for this opening (see the openings check)" if pick is None else "side not derivable from the opening id"}
            status = "FAIL" if status == "FAIL" else "UNMEASURED"
            continue
        x = info[pick]
        off = (x["z_min"] - anc["z"]) / leg                            # the capability table defines z_cuff as the LOWEST vertex of the cuff: compare the hem loop's lowest point
        bad = abs(off) > CUFF_TOL_LEG
        rows[op["id"]] = {"status": "FAIL" if bad else "PASS", "offset_leg_units": off, "offset_mm": (x["z_min"] - anc["z"]) * 1000.0, "loop_z_min_m": x["z_min"], "landmark_z_m": anc["z"], "loop_z_mean_m": x["z_mean"],
                          "loop_z_range_mm": x["z_range"] * 1000.0}                  # the range (a ragged or bell hem) is evidence, not a gate: the record carries no hem-flatness requirement
        if bad:
            status = "FAIL"
    return _r(status, candidate_sha256=ctx.sha, hems=rows, tolerance_leg_units=CUFF_TOL_LEG, limits_status="PROPOSED", landmarks=ctx.lm)


# ---- d. openings: sealed / unexpected passage -------------------------------------------------------------------------------------------------------------------------------------------------------------
def check_openings(ctx):
    """Topology + ray-through.  Every opening of the record needs a boundary loop at its anchor (else SEALED) and an empty passage along the loop's axis (else BLOCKED: a membrane across a hem, a disc across the tail port);
    every OTHER boundary loop (a hole in the cloth) is an UNEXPECTED passage.  Loops of 3+ welded vertices count."""
    if ctx.lm is None:
        return _no_lm(ctx)
    ops = [o for o in ctx.intent.get("openings_and_connections", []) if o.get("kind") == "opening"]
    if not ops:
        return _r("NOT_APPLICABLE", reason="the record declares no opening", candidate_sha256=ctx.sha)
    W, loops = _loops(ctx)
    assign, extra, info = _match_loops(ctx, W, loops)
    leg = ctx.lm["leg"]
    rows, problems = {}, []
    for op in ops:
        kind = _opening_kind(ctx.intent, op)
        pick = assign.get(op["id"])
        if pick == "UNSUPPORTED" or kind is None:
            rows[op["id"]] = {"status": "UNMEASURED", "problem": "opening kind/side not derivable from its anchor"}
            continue
        if pick is None:
            rows[op["id"]] = {"status": "FAIL", "problem": "SEALED: no boundary loop at the %s anchor" % kind}
            problems.append("sealed:" + op["id"])
            continue
        x = info[pick]
        ax = _loop_axis(ctx.lm, kind)
        c = np.asarray(x["centroid"])
        if kind == "tail":
            half = TAIL_SPAN_RADII * x["plan_extent"] / 4.0                                  # the loop's equivalent radius; the port is a hole in a curved shell, so the test stays inside the hole
            a, b = c - half * ax, c + half * ax
        elif kind == "waist":
            a, b = c + np.array([0, 0, -SEG_SPAN_LEG[0] * leg]), c + np.array([0, 0, SEG_SPAN_LEG[1] * leg])
        else:
            a, b = c + np.array([0, 0, SEG_SPAN_LEG[0] * leg]), c + np.array([0, 0, -SEG_SPAN_LEG[1] * leg])
        n = _segment_crossings(ctx.Vf, ctx.F, a, b)
        rows[op["id"]] = {"status": "FAIL" if n else "PASS", "loop": x, "ray_crossings": n}
        if n:
            rows[op["id"]]["problem"] = "BLOCKED: %d triangle(s) lie across the passage" % n
            problems.append("blocked:" + op["id"])
    unexpected = [info[i] for i in extra]
    if unexpected:
        problems.append("unexpected_open_loops:%d" % len(unexpected))
    st = combine([{"status": v["status"]} for v in rows.values()])
    if unexpected:
        st = "FAIL"
    return _r(st, candidate_sha256=ctx.sha, openings=rows, unexpected_open_loops=unexpected, problems=problems, loops_found=len(loops))


# ---- e. rigid regions ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def similarity_fit(A, B):
    """Best s, R, t with s*R*A + t ~ B (Umeyama), plus the rigid-only (s=1) residual.  Returns dict with scale, rotation angle (deg), translation (|t| of the centroid shift in the common frame), residual max/rms (mm) of the rigid fit."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ma, mb = A.mean(0), B.mean(0)
    Ac, Bc = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Bc.T @ Ac)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    s = float((S * np.array([1, 1, d])).sum() / max((Ac ** 2).sum(), 1e-30))
    res = np.linalg.norm((Ac @ R.T) + mb - B, axis=1) * 1000.0
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))
    return {"scale": s, "rotation_deg": ang, "translation_mm": float(np.linalg.norm(mb - ma) * 1000.0), "residual_max_mm": float(res.max()), "residual_rms_mm": float(np.sqrt((res ** 2).mean()))}


def check_rigid_region(ctx, region_id, reference_V, vertex_idx=None, expect_seated=False):
    """A rigid region keeps its shape.  `reference_V` is the region's bytes at the last valid checkpoint (WORLD coordinates, same vertex order); `vertex_idx` selects the region's vertices in the candidate (default: all).  PASS needs
    |scale-1| <= RIGID_SCALE_TOL and the rigid-fit residual <= RIGID_RESID_MM; with `expect_seated` (the part rides a bone/seat and may not slide) the translation and rotation of the fit must also stay within RIGID_MOVE_MM / RIGID_ROT_DEG.
    Numeric rigid dimensions in the record (the gap window) belong to rigid_seat; UNKNOWN ones are listed, not invented."""
    reg = next((r for r in ctx.intent.get("regions", []) if r.get("id") == region_id), None)
    if reg is None or "rigid" not in reg.get("behavior_classes", []):
        return _r("NOT_APPLICABLE", reason="region %r is not declared rigid in the record" % region_id, candidate_sha256=ctx.sha)
    if reference_V is None:
        return _unm("no reference bytes for the rigid region (the last valid checkpoint): shape cannot be compared", candidate_sha256=ctx.sha, region=region_id)
    idx = np.arange(len(ctx.V)) if vertex_idx is None else np.asarray(vertex_idx)
    ref = ctx.frame.apply(np.asarray(reference_V, float))
    if len(ref) != len(idx):
        return _unm("reference and candidate region have different vertex counts (topology changed)", candidate_sha256=ctx.sha, region=region_id)
    fit = similarity_fit(ref, ctx.Vf[idx])
    dims = reg.get("rigid_dimensions", {})
    unknown = sorted(k for k, v in dims.items() if not isinstance(v.get("value"), (int, float)))
    bad = []
    if abs(fit["scale"] - 1.0) > RIGID_SCALE_TOL:
        bad.append("scaled (%.4f)" % fit["scale"])
    if fit["residual_max_mm"] > RIGID_RESID_MM:
        bad.append("deformed (rigid-fit residual %.3f mm)" % fit["residual_max_mm"])
    if expect_seated and (fit["translation_mm"] > RIGID_MOVE_MM or fit["rotation_deg"] > RIGID_ROT_DEG):
        bad.append("moved off its seat (%.2f mm, %.2f deg)" % (fit["translation_mm"], fit["rotation_deg"]))
    return _r("FAIL" if bad else "PASS", candidate_sha256=ctx.sha, region=region_id, **fit, expect_seated=expect_seated, problems=bad, unknown_dimensions=unknown,
              limits={"scale_tol": RIGID_SCALE_TOL, "resid_mm": RIGID_RESID_MM, "move_mm": RIGID_MOVE_MM, "rot_deg": RIGID_ROT_DEG, "status": "PROPOSED"})


def check_rigid_seat(ctx, region_id, hand_V, hand_F, hand_tri_class, axis, origin):
    """The frozen wrist-seat contract for a wrist-worn rigid part (cuff_hand_clearance.analyse; arrays in METRES here, converted to mm): the record's gap window and zero-overlap / zero-coverage limits must equal the frozen contract's
    (else the record disagrees with the contract: FAIL), then the candidate's distal edge must sit gap_min..gap_max proximal of the protected hand boundary in every measured sector, with no penetration and no covered protected sample."""
    from factory.avatar import cuff_hand_clearance as CHC
    reg = next((r for r in ctx.intent.get("regions", []) if r.get("id") == region_id), None)
    if reg is None or "rigid" not in reg.get("behavior_classes", []):
        return _r("NOT_APPLICABLE", reason="region %r is not declared rigid" % region_id, candidate_sha256=ctx.sha)
    dims = reg.get("rigid_dimensions", {})
    lo, hi = dims.get("gap_to_protected_hand_min", {}).get("value"), dims.get("gap_to_protected_hand_max", {}).get("value")
    if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
        return _unm("the record carries no numeric gap window", candidate_sha256=ctx.sha)
    lim = CHC.frozen_limits()
    if (lo, hi) != (lim["gap_min_mm"], lim["gap_max_mm"]):
        return _r("FAIL", reason="the record's gap window %s..%s mm disagrees with the frozen placement contract %s..%s" % (lo, hi, lim["gap_min_mm"], lim["gap_max_mm"]), candidate_sha256=ctx.sha)
    # the cuff and the hand are given in the SAME world frame as the body; analyse() works in the frame of its axis/origin, in mm
    rep = CHC.analyse(ctx.V * 1000.0, ctx.F, np.asarray(hand_V, float) * 1000.0, hand_F, hand_tri_class, np.asarray(axis, float), np.asarray(origin, float) * 1000.0)
    if "error" in rep:
        return _unm(rep["error"], candidate_sha256=ctx.sha)
    gmin, gmax = rep.get("gap_min_mm"), rep.get("gap_max_mm")
    if gmin is None:
        return _unm("no sector could be measured", candidate_sha256=ctx.sha, sectors_measured=rep.get("sectors_measured"))
    prob = []
    if gmin < lo:
        prob.append("a sector's distal edge is %.2f mm from the hand (< %.1f)" % (gmin, lo))
    if gmax > hi:
        prob.append("a sector's gap is %.2f mm (> %.1f)" % (gmax, hi))
    if rep["intersecting_cuff_faces_total"] > lim["intersecting_cuff_faces"]:
        prob.append("%d cuff faces penetrate the protected hand" % rep["intersecting_cuff_faces_total"])
    if rep["covered_protected_samples_total"] > lim["protected_samples_covered"]:
        prob.append("%d protected hand samples are covered" % rep["covered_protected_samples_total"])
    return _r("FAIL" if prob else "PASS", candidate_sha256=ctx.sha, region=region_id, gap_min_mm=gmin, gap_max_mm=gmax, sectors_measured=rep["sectors_measured"], intersecting_cuff_faces=rep["intersecting_cuff_faces_total"],
              covered_protected_samples=rep["covered_protected_samples_total"], problems=prob, sampled_sign_trusted=rep.get("sampled_sign_trusted"), contract="avatar-projects/lord-z/placement-contract.json (frozen_limits)")


# ---- f. layer order ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def signed_clearance_vote(S, V, F, k=9):
    """Signed distance of points S to a mesh (positive outside): magnitude = distance to the nearest surface sample, sign = the MEDIAN of the signed distances to the k nearest surface samples (each by its face's normal).  The approved body carries thin
    legacy sheets with inward normals; a single nearest sample would flip the sign next to one, the median of k does not."""
    from scipy.spatial import cKDTree
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    tri = V[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-30)[:, None]
    b = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(F), 3))
    smp = np.einsum("nkj,njd->nkd", b, tri).reshape(-1, 3)
    P = np.vstack([smp, tri.mean(1)])
    N = np.vstack([np.repeat(nrm, 3, axis=0), nrm])
    d, i = cKDTree(P).query(np.asarray(S, float), k=k)
    sd = np.einsum("nkj,nkj->nk", np.asarray(S, float)[:, None, :] - P[i], N[i])
    return d[:, 0] * np.where(np.median(sd, axis=1) >= 0, 1.0, -1.0)


DRESSED_PARTS = {"loose_trousers": tuple(TI.KEEP_PARTS), "rigid_band": ("forearms",)}      # the body parts an item kind sits over; an item kind not listed here has no layer test (UNMEASURED), never a vacuous pass


def _body_layer(ctx, parts=None):
    names = parts or DRESSED_PARTS.get(ctx.intent.get("identity", {}).get("item_kind"))
    if not names:
        return None
    keep = np.zeros(len(ctx.BVf), bool)
    for n in names:
        keep |= ctx.parts[n]
    ok = keep & ~ctx.parts["tail"]
    F = ctx.BF[ok[ctx.BF].all(1)]
    return (ctx.BVf, F) if len(F) else None


def check_layer_order(ctx, exclude_idx=None, body_parts=None):
    """The record's layer_relations say the garment is OVER (or in CONTACT with) the body: no candidate sample (vertices and face centroids) may sit more than LAYER_EPS_MM INSIDE the body (signed clearance by the nearest body face's normal,
    CL.signed_clearance).  A reversed overlap (the cloth pulled under the skin) FAILs with the depth and count.  `exclude_idx`: candidate vertices that belong to other layers (e.g. a rigid accessory)."""
    if ctx.lm is None:
        return _no_lm(ctx)
    rels = ctx.intent.get("layer_relations", {}).get("relations", [])
    rel = [r for r in rels if r.get("lower") == "body" and r.get("relation") in ("OVER", "CONTACT")]
    if not rel:
        return _r("NOT_APPLICABLE", reason="the record declares no layer over the body", candidate_sha256=ctx.sha)
    bl = _body_layer(ctx, body_parts)
    if bl is None:
        return _unm("no body part mapping for item kind %r: the lower layer cannot be named" % ctx.intent.get("identity", {}).get("item_kind"), candidate_sha256=ctx.sha)
    BV, BF = bl
    keepv = np.ones(len(ctx.Vf), bool)
    if exclude_idx is not None:
        keepv[np.asarray(exclude_idx)] = False
    used = np.unique(ctx.F.reshape(-1))
    used = used[keepv[used]]
    Fk = ctx.F[keepv[ctx.F].all(1)]
    S = np.vstack([ctx.Vf[used], ctx.Vf[Fk].mean(1)]) if len(Fk) else ctx.Vf[used]
    sd = signed_clearance_vote(S, BV, BF) * 1000.0
    inside = sd < -LAYER_EPS_MM
    frac = float(inside.mean())
    ok = frac <= LAYER_MAX_INSIDE_FRAC
    return _r("PASS" if ok else "FAIL", candidate_sha256=ctx.sha, relations=[(r["upper"], r["relation"], r["lower"]) for r in rel], samples=int(len(S)), samples_inside=int(inside.sum()), inside_fraction=frac,
              max_penetration_mm=float(max(0.0, -sd.min())), min_clearance_mm=float(sd.min()), eps_mm=LAYER_EPS_MM, limits_status="PROPOSED",
              reason=None if ok else "layer order reversed: %d samples up to %.1f mm inside the body" % (int(inside.sum()), float(-sd.min())))


# ---- g. fitted-waistband standoff -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def check_standoff(ctx):
    """The fitted waistband region (extent from its leg-unit anchor to the rim) stays within the record's standoff_cap of the body: HY.fitted_standoff unchanged (body samples to the garment's nearest surface), tail root disc excluded."""
    if ctx.lm is None:
        return _no_lm(ctx)
    reg = next((r for r in ctx.intent.get("regions", []) if r.get("zone_kind") == "fitted_waistband"), None)
    cap = None if reg is None else next((c for c in reg.get("constraints", []) if c.get("kind") == "standoff_cap"), None)
    if reg is None or cap is None:
        return _r("NOT_APPLICABLE", reason="the record declares no fitted-waistband standoff cap", candidate_sha256=ctx.sha)
    lim = cap.get("limit", {})
    z_lo = _leg_extent(ctx, reg["extent"].get("from"))
    rim_anchor = ctx.anchor(reg["extent"].get("to")) if isinstance(reg["extent"].get("to"), str) else None
    if z_lo is None or rim_anchor is None or "z" not in rim_anchor or not isinstance(lim.get("value"), (int, float)) or lim.get("unit") != "mm":
        return _unm("the fitted zone or its cap does not resolve in the record", candidate_sha256=ctx.sha)
    try:
        r = HY.fitted_standoff(ctx.Vf, ctx.F, ctx.BVf, ctx.BF, z_lo, rim_anchor["z"], exclude_xy=ctx.lm["tail_root"][:2], top_margin_m=0.015, max_mm=float(lim["value"]))
    except ValueError:                                           # no body sample is left under the garment's own top margin (the garment stops just above the zone's start): nothing to measure, never a pass
        return _unm("the garment leaves no body sample inside the fitted zone after the top margin (it ends within 15 mm of the zone's start)", candidate_sha256=ctx.sha)
    if not r["samples"]:
        return _unm("no body sample in the fitted zone", candidate_sha256=ctx.sha)
    r["candidate_sha256"] = ctx.sha
    r["status"] = "PASS" if r["pass"] else "FAIL"
    r["zone"] = [z_lo, rim_anchor["z"]]
    return r


# ---- aggregate -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
CHECKS = ("waistband", "width", "cuff", "openings", "layer_order", "standoff")


def run_checks(intent, BV, BF, parts, V, F, *, sash_intent="auto", contract=None, include=CHECKS, frame=None):
    """Every applicable placement check on one candidate; `rigid` / `rigid_seat` need arguments and are called directly.  Returns {"candidate_sha256", "intent_sha256", "checks": {...}, "overall"}; NOT_APPLICABLE checks are listed and excluded."""
    ctx = Context(intent, BV, BF, parts, V, F, frame=frame)
    if sash_intent == "auto":
        p = INTENT_DIR / "sash.json"
        sash_intent = json.loads(p.read_text(encoding="utf-8")) if p.is_file() and intent.get("identity", {}).get("item_id") == "trousers" else None
    fns = {"waistband": lambda: check_waistband(ctx, sash_intent), "width": lambda: check_width(ctx, contract), "cuff": lambda: check_cuff(ctx), "openings": lambda: check_openings(ctx),
           "layer_order": lambda: check_layer_order(ctx), "standoff": lambda: check_standoff(ctx)}
    out = {k: fns[k]() for k in include}
    return {"candidate_sha256": ctx.sha, "intent_sha256": intent_sha256(intent), "landmarks": ctx.lm, "checks": out, "not_applicable": sorted(k for k, v in out.items() if v["status"] == "NOT_APPLICABLE"),
            "overall": combine(list(out.values())), "context": ctx}


def verdict_row(res):
    return {k: v["status"] for k, v in res["checks"].items()}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Run the intent-driven placement checks on a saved candidate npz.")
    ap.add_argument("--intent", default="trousers")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--body", default="C:/s/z1/lod-z2.npz")
    ap.add_argument("--parts", default="C:/s/y1/lod-r4.npz")
    a = ap.parse_args(argv)
    b = np.load(a.body)
    p = np.load(a.parts, allow_pickle=True)
    parts = {str(n): p["part_mask"][:, i].astype(bool) for i, n in enumerate(p["parts"])}
    z = np.load(a.candidate)
    r = run_checks(load_intent(a.intent), b["V"].astype(float), b["F"], parts, z["V"].astype(float), z["F"])
    r.pop("context")
    r["candidate_file_sha256"] = hashlib.sha256(Path(a.candidate).read_bytes()).hexdigest()
    print(json.dumps(r, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    return 0 if r["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
