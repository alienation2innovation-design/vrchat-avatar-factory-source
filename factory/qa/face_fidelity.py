"""Face fidelity checks against the ORIGINAL Meshy source (the binding construction and appearance authority; the reviewed interface is only the authorized derivative topology carrier).

Pure numpy / stdlib, host-only.  Every function REFUSES or reports UNMEASURED when its evidence is missing -- absence of evidence is never a PASS, and no result here is
Gary's approval (verdicts always carry visual_review_required = True).  The visual identity contract is fail-closed: a DRAFT_UNMEASURED contract raises
ContractDraftRefused for any operational consumer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DRAFT_STATUS = "DRAFT_UNMEASURED"

# Full-mask evidence an eye-region verdict needs.  Scalar aggregates (areas, mean thicknesses, gaps) cannot stand in for any of these.
REQUIRED_EYE_MASK_EVIDENCE = ("upper_band_mask", "lower_lid_mask", "aperture_mask", "inner_canthus_mask", "outer_canthus_mask", "blink100_mask")
MASK_ROW_KEYS = ("iou", "area_ratio", "boundary_roughness")


class ContractDraftRefused(Exception):
    """A DRAFT_UNMEASURED (or otherwise non-authoritative) visual identity contract was used operationally."""


def load_contract(path, *, operational: bool = False) -> dict:
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    if operational and (c.get("status") == DRAFT_STATUS or c.get("operational_use") == "REFUSED"):
        raise ContractDraftRefused(
            f"{path}: contract status {c.get('status')!r} / operational_use {c.get('operational_use')!r} is refused; "
            f"missing_for_operational_use={c.get('missing_for_operational_use', [])}")
    return c


# ------------------------------------------------------------------ named threshold classes
# A frozen limit only means something relative to WHAT is being compared.  `source_copy_integrity` judges a byte-for-byte-style COPY of the approved Meshy source (its controls are
# exact copies, 1-ulp noise, sub-pixel camera jitter, hot pixels) and is calibrated from DECLARED controls only.  `optimized_carrier` is a SEPARATE class for the reviewed, retopologised
# carrier the producer re-bakes; it is an EMPTY SLOT here (its thresholds belong to the carrier worker, are never borrowed from the other class, and never derived from the carrier).
# The contract names the classes under `threshold_classes`; a measurement names its class explicitly; the receipt records the class name and its hash; a missing, unknown, empty or
# mismatched class REFUSES.  Authority: Approved Meshy source = binding construction and appearance authority. Reviewed interface = authorized derivative topology carrier.
CLASS_SOURCE_COPY = "source_copy_integrity"
CLASS_OPTIMIZED_CARRIER = "optimized_carrier"
THRESHOLD_CLASSES = (CLASS_SOURCE_COPY, CLASS_OPTIMIZED_CARRIER)
CLASS_BLOCKS = ("thresholds", "appearance_thresholds", "local_defect_thresholds")
# VERDICT-BEARING blocks beyond the three: the optimized_carrier CHANNEL limits.  They are hashed into the class whenever present (so source_copy_integrity, which has none, keeps the hash it
# always had), REQUIRED for optimized_carrier and REFUSED for source_copy_integrity.  The applicability declarations (NOT_APPLICABLE + hashed reason) and the zero-emission source fact live
# inside appearance_thresholds (face_appearance.not_applicable_problems / source_facts_problems), so they are hashed with that block and therefore with the class.
# `key_dispositions` (factory.qa.face_key_dispositions): the hashed per-key DIAGNOSTIC dispositions of null limits; REFUSED for source_copy_integrity, so that class keeps its hash.
EXTRA_CLASS_BLOCKS = ("channel_thresholds", "key_dispositions")
CHANNEL_LIMIT_KEYS = ("miss_fraction", "position_distance_p95_m", "albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction", "alpha_err_p95", "metal_rough_err_p95",
                      "normal_angle_p95_deg", "normal_angle_p99_deg", "emissive_loss_fraction", "emissive_spurious_mean", "material_mismatch_fraction", "black_excess_fraction")
CHANNEL_FACT_LIMIT = "SOURCE_FACT:zero_emission"          # non-numeric limit: emissive_loss_fraction judged by the bound zero-emission source fact (never by a number)
CHANNEL_STRUCTURAL_LIMIT = "STRUCTURAL:zero_missing_samples"   # non-numeric limit for miss_fraction ONLY: the recomputed value must be EXACTLY 0.0 (== face_key_dispositions.STRUCTURAL_ZERO_MISSING)
CHANNEL_TOOL = "factory.qa.face_carrier_bake.measure_channels"


def threshold_class_sha(name: str, block: dict) -> str:
    """Canonical hash of one class: its name, the three frozen blocks and (when present) the channel limits (descriptive prose in the class is not hashed)."""
    return _canon_sha({"name": name, **{k: block.get(k) for k in CLASS_BLOCKS}, **{k: block[k] for k in EXTRA_CLASS_BLOCKS if k in block}})


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def class_structure_problems(name: str, block: dict) -> list:
    """Structural refusals for a class block (nulls are allowed here - an open limit is reported UNMEASURED by the readers - but a MISSING / UNKNOWN / misplaced entry never is)."""
    from factory.qa import face_appearance as APPR
    from factory.qa import face_key_dispositions as KD
    app = block.get("appearance_thresholds") or {}
    out = APPR.not_applicable_problems(app) + APPR.source_facts_problems(app)
    if name == CLASS_SOURCE_COPY:
        if KD.BLOCK in block:
            out.append(f"source_copy_integrity carries no {KD.BLOCK} (every source-copy limit is numeric; dispositions belong to optimized_carrier)")
        if "channel_thresholds" in block:
            out.append("source_copy_integrity carries no channel_thresholds (they belong to optimized_carrier)")
        if "not_applicable" in app:
            out.append("source_copy_integrity may not declare any metric NOT_APPLICABLE: uv_displacement_p95 and texture_pixel_mismatch_fraction are REQUIRED numeric limits there")
        if "source_facts" in app:
            out.append("source_copy_integrity carries no source facts: its emissive_loss_fraction is a numeric limit")
        return out
    ct = block.get("channel_thresholds")
    if not (isinstance(ct, dict) and isinstance(ct.get("max"), dict)):
        out.append("optimized_carrier lacks channel_thresholds.max (the channel limits are verdict-bearing and must be in the hashed class)")
    else:
        mx = ct["max"]
        miss = [k for k in CHANNEL_LIMIT_KEYS if k not in mx]
        extra = [k for k in mx if k not in CHANNEL_LIMIT_KEYS]
        out += [f"optimized_carrier channel_thresholds.max lacks the limit {k!r}" for k in miss]
        out += [f"optimized_carrier channel_thresholds.max names unknown channel metric {k!r}" for k in extra]
        if set(ct) != {"max"}:
            out.append(f"optimized_carrier channel_thresholds carries unknown field(s) {sorted(set(ct) - {'max'})}")
        for k, v in mx.items():
            if k in CHANNEL_LIMIT_KEYS and not (v is None or _isnum(v) or (k == "emissive_loss_fraction" and v == CHANNEL_FACT_LIMIT) or (k == "miss_fraction" and v == CHANNEL_STRUCTURAL_LIMIT)):
                out.append(f"optimized_carrier channel limit {k!r} must be a number, null (open) or, for emissive_loss_fraction only, {CHANNEL_FACT_LIMIT!r}, "
                           f"or, for miss_fraction only, {CHANNEL_STRUCTURAL_LIMIT!r}")
        if mx.get("emissive_loss_fraction") == CHANNEL_FACT_LIMIT and APPR.FACT_ZERO_EMISSION not in (app.get("source_facts") or {}):
            out.append("channel emissive_loss_fraction is judged by the zero-emission source fact, which the class does not bind")
    na = app.get("not_applicable")
    if not isinstance(na, dict) or set(na) != set(APPR.NA_SECTION):
        out.append(f"optimized_carrier must declare exactly {sorted(APPR.NA_SECTION)} NOT_APPLICABLE (with a hashed reason) in appearance_thresholds.not_applicable")
    out += KD.disposition_problems(block)
    return out


def select_threshold_class(contract: dict, name) -> dict:
    """The contract with the NAMED class's blocks installed as `thresholds` / `appearance_thresholds` / `local_defect_thresholds` (plus `threshold_class` = {name, sha256}).
    REFUSES (UNMEASURED) for a missing/None name, a name that is not a known class, a contract with no `threshold_classes`, an empty slot (None) or a class lacking a block."""
    if not isinstance(name, str) or not name:
        raise FidelityRefused("no threshold class was named: a measurement must select its class explicitly (source_copy_integrity | optimized_carrier): UNMEASURED")
    if name not in THRESHOLD_CLASSES:
        raise FidelityRefused(f"{name!r} is not a known threshold class {list(THRESHOLD_CLASSES)}: UNMEASURED")
    classes = contract.get("threshold_classes")
    if not isinstance(classes, dict) or name not in classes:
        raise FidelityRefused(f"the contract defines no threshold class {name!r}: UNMEASURED")
    block = classes[name]
    if not isinstance(block, dict) or not block:
        raise FidelityRefused(f"the threshold class {name!r} is an EMPTY SLOT (no frozen limits); its limits are not invented or borrowed from another class: UNMEASURED")
    gone = [k for k in CLASS_BLOCKS if not isinstance(block.get(k), dict) or not block[k]]
    if gone:
        raise FidelityRefused(f"the threshold class {name!r} lacks frozen block(s) {gone}: UNMEASURED")
    bad = class_structure_problems(name, block)
    if bad:
        raise FidelityRefused(f"the threshold class {name!r} is malformed: " + "; ".join(bad) + ": UNMEASURED")
    out = dict(contract)
    for k in CLASS_BLOCKS:
        out[k] = block[k]
    for k in EXTRA_CLASS_BLOCKS:
        out.pop(k, None)
        if k in block:
            out[k] = block[k]
    out["threshold_class"] = {"name": name, "sha256": threshold_class_sha(name, block)}
    return out


CHANNEL_SAMPLES = 200_000            # the pinned deterministic sample of the measurement tool AND the reader (area-weighted carrier surface points)
CHANNEL_SEED = 7


def measure_channel_numbers(source_path, candidate_path, *, matrix=None, equivalence=None, surface=None) -> dict:
    """THE pure channel measurement: factory.qa.face_carrier_bake.measure_channels on the exact source and candidate GLB bytes with the pinned sample (CHANNEL_SAMPLES, CHANNEL_SEED) and
    default Settings.  The measurement tool and the receipt reader both call this, so the reader RECOMPUTES what the tool measured.  Returns {every CHANNEL_LIMIT_KEYS metric: number}.
    `surface` is an optional pre-built SourceSurface (the tool builds it once for many candidates); it must come from source_path."""
    from factory.qa import face_carrier_bake as CB
    S = surface if surface is not None else CB.SourceSurface.from_glb(source_path)
    ch = CB.measure_channels(S, candidate_path, matrix=matrix, equivalence=equivalence, n_samples=CHANNEL_SAMPLES, seed=CHANNEL_SEED)
    return {k: _num(ch[k]) for k in CHANNEL_LIMIT_KEYS}


def channel_evidence_problems(doc, contract, *, repo_root=None, source_path=None, equivalence=None, _measure=None) -> list:
    """READER side of the channel limits.  `contract` is the class-selected contract.  For optimized_carrier the receipt MUST carry evidence.channels = {tool, limits_sha256,
    candidate_sha256, source_sha256, n_samples, seed, material_equivalence_sha256, measurements:{<every channel limit key>: number}}.  The reader does NOT trust the stored numbers: it
    RECOMPUTES every channel metric from the exact candidate GLB and the exact source GLB (current bytes, hash-checked against the receipt) with measure_channel_numbers, using the
    registration matrix of evidence.registration and the manifest's material equivalence, requires the stored numbers to equal the recomputed ones, and judges the RECOMPUTED numbers
    against the class's hashed channel limits.  Missing / unknown / non-numeric / over-limit / open limits, a limits hash that is not the class's, bytes that do not hash as bound,
    a pinned-parameter mismatch, or a recomputation that cannot run are all problems.  For source_copy_integrity a receipt must carry no channels.
    `_measure` is a test seam (defaults to measure_channel_numbers)."""
    name = (contract.get("threshold_class") or {}).get("name")
    ev = (doc.get("evidence") or {})
    ch = ev.get("channels")
    if name != CLASS_OPTIMIZED_CARRIER:
        return ["a source_copy_integrity receipt carries channel evidence, which it has no limits for"] if ch is not None else []
    ct = contract.get("channel_thresholds")
    if not (isinstance(ct, dict) and isinstance(ct.get("max"), dict)):
        return ["the optimized_carrier class carries no channel limits: UNMEASURED"]
    if not isinstance(ch, dict):
        return ["the receipt carries no channel evidence (evidence.channels): optimized_carrier channels are UNMEASURED"]
    out = []
    if ch.get("tool") != CHANNEL_TOOL:
        out.append("the channel evidence was not produced by the channel measurement tool")
    if ch.get("limits_sha256") != _canon_sha(ct):
        out.append("the channel limits changed since the measurement (limits hash differs from the class's)")
    if ch.get("candidate_sha256") != (doc.get("candidate") or {}).get("sha256") or ch.get("source_sha256") != (doc.get("source") or {}).get("sha256"):
        out.append("the channel evidence is not bound to the receipt's candidate and source bytes")
    if ch.get("n_samples") != CHANNEL_SAMPLES or ch.get("seed") != CHANNEL_SEED:
        out.append(f"the channel evidence was not measured with the pinned sample (n_samples {CHANNEL_SAMPLES}, seed {CHANNEL_SEED})")
    if ch.get("material_equivalence_sha256") != _canon_sha(equivalence or {}):
        out.append("the channel evidence was measured under a different material equivalence than the capture manifest's")
    meas = ch.get("measurements")
    if not isinstance(meas, dict):
        return out + ["the channel evidence carries no measurements"]
    out += [f"the channel evidence names unknown metric {k!r}" for k in meas if k not in CHANNEL_LIMIT_KEYS]
    from factory.qa import face_key_dispositions as KD
    diag = KD.channel_part(KD.diagnostic_keys(contract))
    judged = meas
    # ---- RECOMPUTE from the exact bytes
    cand = Path(repo_root) / (doc.get("candidate") or {}).get("path", "") if repo_root is not None and (doc.get("candidate") or {}).get("path") else None
    if repo_root is None or source_path is None or cand is None or not cand.is_file() or not Path(source_path).is_file():
        out.append("the exact candidate / source files are not available: the channel metrics cannot be recomputed: UNMEASURED")
        judged = None
    elif _file_sha(cand) != (doc.get("candidate") or {}).get("sha256") or _file_sha(source_path) != (doc.get("source") or {}).get("sha256"):
        out.append("the candidate / source bytes now on disk are not the receipt's bound bytes: the channel metrics cannot be recomputed: UNMEASURED")
        judged = None
    else:
        reg = ev.get("registration") or {}
        try:
            matrix = np.asarray(reg["matrix"], float)
            rec = (_measure or measure_channel_numbers)(source_path, cand, matrix=matrix, equivalence=equivalence)
        except Exception as exc:                                                  # noqa: BLE001 - any refusal / unreadable input is UNMEASURED, never a pass
            out.append(f"the channel metrics cannot be recomputed from the exact candidate and source: {type(exc).__name__}: {exc}: UNMEASURED")
            judged = None
        else:
            judged = rec
            for k in CHANNEL_LIMIT_KEYS:
                if not _isnum(meas.get(k)) or not _isnum(rec.get(k)) or abs(rec[k] - meas[k]) > 1e-9:
                    out.append(f"channel {k} stored {meas.get(k)!r} is not what the exact candidate measures (recomputed {rec.get(k)!r})")
    if judged is None:
        return out
    for k in CHANNEL_LIMIT_KEYS:
        lim, v = ct["max"].get(k), judged.get(k)
        if not _isnum(v):
            out.append(f"channel {k} has no numeric measurement: UNMEASURED")
        elif lim == CHANNEL_FACT_LIMIT:
            continue                                                  # judged by the zero-emission source fact the appearance reader re-derives from the source bytes
        elif lim == CHANNEL_STRUCTURAL_LIMIT and k == "miss_fraction":
            if v != 0.0:
                out.append(f"channel {k} {v} is not exactly 0.0: the structural limit allows ZERO missing samples (recomputed)")
        elif lim is None and k in diag:
            continue                                                  # DIAGNOSTIC (hashed key_dispositions): measured above, judged by its limited replacement keys
        elif not _isnum(lim):
            out.append(f"channel {k} has no frozen limit (open): UNMEASURED")
        elif v > lim:
            out.append(f"channel {k} {v} exceeds the frozen limit {lim} (recomputed)")
    return out


# ------------------------------------------------------------------ shading

def _unit(a):
    a = np.asarray(a, float)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(n == 0, 1.0, n)


def shading_continuity(candidate_normals, source_normals, *, max_p99_deg) -> dict:
    """Angle (deg) between corresponding candidate / source normals (same sampling points); ok only if the 99th percentile is within max_p99_deg."""
    c, s = _unit(candidate_normals), _unit(source_normals)
    if c.shape != s.shape or c.ndim != 2 or c.shape[1] != 3 or not len(c):
        raise ValueError(f"normals must be matching non-empty (N,3) arrays, got {c.shape} vs {s.shape}")
    ang = np.degrees(np.arccos(np.clip((c * s).sum(-1), -1.0, 1.0)))
    p99 = float(np.percentile(ang, 99))
    return {"p99_deg": p99, "median_deg": float(np.median(ang)), "max_deg": float(ang.max()), "samples": int(len(ang)), "ok": bool(p99 <= max_p99_deg)}


# ------------------------------------------------------------------ contour

def _perimeter_edges(m):
    m = np.asarray(m, bool)
    p = np.pad(m, 1)
    return int((p[1:, :] != p[:-1, :]).sum() + (p[:, 1:] != p[:, :-1]).sum())


def boundary_roughness(mask, sigma: float = 2.0) -> float:
    """Excess boundary length over the same mask smoothed with a Gaussian (0 for a smooth contour, rising with ragged edges)."""
    from scipy import ndimage as ndi
    m = np.asarray(mask, bool)
    if not m.any():
        return 0.0
    smooth = ndi.gaussian_filter(m.astype(float), sigma) > 0.5
    ps = _perimeter_edges(smooth)
    return float(max(_perimeter_edges(m) / ps - 1.0, 0.0)) if ps else 0.0


def contour_comparison(candidate_mask, source_mask) -> dict:
    c, s = np.asarray(candidate_mask, bool), np.asarray(source_mask, bool)
    if c.shape != s.shape:
        raise ValueError(f"masks must share one camera/grid, got {c.shape} vs {s.shape}")
    u = (c | s).sum()
    sa = int(s.sum())
    both_empty = not u                      # a feature absent in BOTH (e.g. no lower-lid outline) is a match; absent in only one is not
    return {"iou": 1.0 if both_empty else float((c & s).sum() / u),
            "area_ratio": 1.0 if both_empty else (float(c.sum() / sa) if sa else float("inf")),
            "boundary_roughness": boundary_roughness(c),
            "source_boundary_roughness": boundary_roughness(s)}


# ------------------------------------------------------------------ eye region verdict

def eye_region_verdict(eye_report_section, contract) -> dict:
    """PASS / FAIL only from FULL-MASK evidence compared with FROZEN contract thresholds; anything missing or unfrozen is UNMEASURED.

    eye_report_section["mask_evidence"] = {name: {"iou","area_ratio","boundary_roughness"}} for every name in REQUIRED_EYE_MASK_EVIDENCE.
    contract["eye_mask_thresholds"] = {name: {"iou_min","area_ratio_min","area_ratio_max","boundary_roughness_max"}} (frozen from source + controls).
    """
    sec = eye_report_section or {}
    ev = sec.get("mask_evidence") or {}
    missing = [n for n in REQUIRED_EYE_MASK_EVIDENCE if not (isinstance(ev.get(n), dict) and all(k in ev[n] for k in MASK_ROW_KEYS))]
    reasons = []
    c = contract or {}
    if c.get("status") == DRAFT_STATUS or c.get("operational_use") == "REFUSED":
        reasons.append("contract is DRAFT_UNMEASURED: thresholds and source masks are not authoritative")
    thr = c.get("eye_mask_thresholds") or {}
    unfrozen = [n for n in REQUIRED_EYE_MASK_EVIDENCE if n not in thr]
    if unfrozen:
        reasons.append("no frozen thresholds for: " + ", ".join(unfrozen))
    out = {"verdict": "UNMEASURED", "missing": missing, "reasons": reasons, "failed": [], "visual_review_required": True}
    if missing:
        reasons.append("full-mask evidence absent; aggregate scalar rows cannot pass the eye region")
    if missing or reasons:
        return out
    failed = []
    for n in REQUIRED_EYE_MASK_EVIDENCE:
        r, t = ev[n], thr[n]
        if r["iou"] < t["iou_min"] or not (t["area_ratio_min"] <= r["area_ratio"] <= t["area_ratio_max"]) or r["boundary_roughness"] > t["boundary_roughness_max"]:
            failed.append(n)
    out["failed"] = failed
    out["verdict"] = "FAIL" if failed else "PASS"
    return out


# ------------------------------------------------------------------ outside-the-transition comparison helpers (pure; synthetic controls only here)

def _outside(transition_mask, n):
    t = np.zeros(n, bool) if transition_mask is None else np.asarray(transition_mask, bool)
    if t.shape != (n,):
        raise ValueError(f"transition mask must have shape ({n},), got {t.shape}")
    return ~t


def geometry_problems(candidate_positions, source_positions, transition_mask=None, *, tol_mm=0.001) -> list:
    """Vertices outside the declared functional transition that moved by more than tol_mm (positions in the same unit; tol_mm is applied in that unit)."""
    c, s = np.asarray(candidate_positions, float), np.asarray(source_positions, float)
    if c.shape != s.shape:
        return [f"vertex count / layout differs outside the transition: {c.shape} vs {s.shape}"]
    out = _outside(transition_mask, len(c))
    d = np.linalg.norm(c - s, axis=1)[out]
    bad = int((d > tol_mm).sum())
    return [f"{bad} vertices outside the transition moved (max {float(d.max()):.6g} > {tol_mm})"] if bad else []


def normals_problems(candidate_normals, source_normals, transition_mask=None, *, max_p99_deg=8.0) -> list:
    c, s = np.asarray(candidate_normals, float), np.asarray(source_normals, float)
    if c.shape != s.shape:
        return [f"normal layout differs: {c.shape} vs {s.shape}"]
    out = _outside(transition_mask, len(c))
    if not out.any():
        return []
    r = shading_continuity(c[out], s[out], max_p99_deg=max_p99_deg)
    return [] if r["ok"] else [f"shading outside the transition is faceted: p99 {r['p99_deg']:.2f} deg > {max_p99_deg}"]


def uv_problems(candidate_uvs, source_uvs, transition_mask=None, *, tol=1e-6) -> list:
    c, s = np.asarray(candidate_uvs, float), np.asarray(source_uvs, float)
    if c.shape != s.shape:
        return [f"UV layout differs: {c.shape} vs {s.shape}"]
    out = _outside(transition_mask, len(c))
    bad = int((np.abs(c - s).max(-1)[out] > tol).sum())
    return [f"{bad} UVs outside the transition changed"] if bad else []


def material_problems(candidate_material_ids, source_material_ids, transition_mask=None) -> list:
    """Per-face / per-vertex material slot ids outside the transition must be identical."""
    c, s = np.asarray(candidate_material_ids), np.asarray(source_material_ids)
    if c.shape != s.shape:
        return [f"material id layout differs: {c.shape} vs {s.shape}"]
    out = _outside(transition_mask, len(c))
    bad = int((c[out] != s[out]).sum())
    return [f"{bad} material assignments outside the transition changed"] if bad else []


def inventory_problems(candidate_objects, source_objects, *, allowed_added=(), allowed_removed=()) -> list:
    """Object inventory (names): nothing may vanish or duplicate except what the declared scope allows."""
    cl, sl = list(candidate_objects), list(source_objects)
    problems = []
    dup = sorted({n for n in cl if cl.count(n) > 1})
    if dup:
        problems.append("duplicate objects: " + ", ".join(dup))
    cs, ss = set(cl), set(sl)
    miss = sorted(ss - cs - set(allowed_removed))
    extra = sorted(cs - ss - set(allowed_added))
    if miss:
        problems.append("objects missing from the candidate: " + ", ".join(miss))
    if extra:
        problems.append("unexpected objects in the candidate: " + ", ".join(extra))
    return problems


# =====================================================================================================================================================================
# GAP-5 MEASUREMENT CORE: complete candidate vs the ORIGINAL Meshy source, from frozen matched cameras.  numpy only (PIL is never required); no Blender, no Unity.
#
#   * The source is the only appearance authority.  The reviewed interface is a derivative topology carrier and is REFUSED as a reference.
#   * A fidelity failure rejects the candidate.  This module emits NUMBERS (and the hashes that bind them); pass/fail is recomputed by the reader
#     (factory.qa.face_records.fidelity_receipt_problems) against the contract's frozen thresholds.  There is no verdict boolean anywhere in the output.
#   * Source captures are rendered ONCE (capture_source) and frozen by hash in a manifest; measure() never re-renders the source and never tunes anything.
#   * Every missing/unbound input raises FidelityRefused (UNMEASURED); absence of evidence is never a number.
# See docs/afgen/relay-baseline/FIDELITY-DESIGN.md for the contract/manifest field layout.
# =====================================================================================================================================================================
import hashlib  # noqa: E402
import struct  # noqa: E402

TOOL_NAME = "face_fidelity_measure"
TOOL_VERSION = "1"
MANIFEST_SCHEMA = "face-source-capture-manifest/1"
CAPTURE_MODE = "depth_normal_material"
UNMASKED_METRICS = ("unmasked_depth_dev_p99_norm", "unmasked_depth_dev_max_norm", "unmasked_depth_defect_area_fraction")   # whole-silhouette depth deviation, NO mask: a defect inside or outside any mask counts
UNMASKED_DEFECT_NORM = 0.0015                                                                                                   # a pixel deviating more than this (fraction of the length scale) is a depth defect pixel
RESIDUAL_METRICS = ("resid_inward_max_mm", "resid_inward_component_mm2", "resid_local_mean_6mm_max_mm", "resid_local_mean_8mm_max_mm", "resid_local_mean_12mm_max_mm",
                    "resid_flip_normal_component_mm2")                                                                          # detrended local dent + flipped-normal component (factory.qa.face_local_residual)
VIEW_METRICS = ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "material_mismatch") + UNMASKED_METRICS + RESIDUAL_METRICS
DEPTH_UNMATCHED = 1.0e6                     # a candidate view that shares no pixel with the source is the WORST value, never a refusal
_FCAP_MAGIC = b"FCAP1\n"


class FidelityRefused(Exception):
    """The measurement is UNMEASURED / refused: unbound, incomplete, changed, draft, or measuring against a non-authority.  Never turn this into a number."""


def _canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _num(x, nd=9) -> float:
    return round(float(x), nd)


# ------------------------------------------------------------------ deterministic capture container (no zip timestamps)
def write_fcap(path, arrays: dict, meta: dict) -> str:
    """Write named arrays + JSON meta as bytes that depend only on the content.  Returns the file sha256."""
    entries, blobs = [], []
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        entries.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape)})
        blobs.append(a.tobytes())
    head = json.dumps({"arrays": entries, "meta": meta}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    data = _FCAP_MAGIC + struct.pack("<I", len(head)) + head + b"".join(blobs)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_fcap(path) -> tuple:
    b = Path(path).read_bytes()
    if b[:len(_FCAP_MAGIC)] != _FCAP_MAGIC:
        raise FidelityRefused(f"{path}: not a capture file (bad magic)")
    o = len(_FCAP_MAGIC)
    (n,) = struct.unpack_from("<I", b, o)
    o += 4
    head = json.loads(b[o:o + n].decode("utf-8"))
    o += n
    out = {}
    for e in head["arrays"]:
        dt = np.dtype(e["dtype"])
        count = int(np.prod(e["shape"], dtype=np.int64))
        out[e["name"]] = np.frombuffer(b, dtype=dt, count=count, offset=o).reshape(e["shape"]).copy()
        o += count * dt.itemsize
    return out, head["meta"]


# ------------------------------------------------------------------ GLB mesh loader (static rest geometry; nodes' world transforms applied)
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _glb_parts(path):
    b = Path(path).read_bytes()
    if len(b) < 20 or b[:4] != b"glTF":
        raise FidelityRefused(f"{path}: not a GLB")
    js, binc, o = None, b"", 12
    while o + 8 <= len(b):
        n, typ = struct.unpack_from("<II", b, o)
        chunk = b[o + 8:o + 8 + n]
        if typ == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif typ == 0x004E4942 and not binc:
            binc = chunk
        o += 8 + n
    if js is None:
        raise FidelityRefused(f"{path}: no JSON chunk")
    return js, binc


def _accessor(js, binc, i):
    a = js["accessors"][i]
    if a.get("sparse"):
        raise FidelityRefused("sparse accessors are not supported by the fidelity loader")
    bv = js["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]]).newbyteorder("<")
    nc = _NC[a["type"]]
    count = a["count"]
    elem = dt.itemsize * nc
    stride = bv.get("byteStride") or elem
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    if count == 0:
        return np.zeros((0, nc), dt)
    raw = np.frombuffer(binc, dtype=np.uint8, count=(count - 1) * stride + elem, offset=off)
    arr = np.ndarray(shape=(count, nc), dtype=dt, buffer=raw, strides=(stride, dt.itemsize)).copy()
    if a.get("normalized"):
        arr = arr.astype(np.float64) / float(np.iinfo(dt).max)
    return arr


def _node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    t = np.array(n.get("translation", [0, 0, 0]), float)
    q = np.array(n.get("rotation", [0, 0, 0, 1]), float)
    s = np.array(n.get("scale", [1, 1, 1]), float)
    x, y, z, w = q / (np.linalg.norm(q) or 1.0)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = t
    return m


def smooth_normals(positions, faces):
    """Area-weighted vertex normals (used only when the file carries none; the same rule is applied to source and candidate)."""
    p = np.asarray(positions, float)
    f = np.asarray(faces, np.int64)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    out = np.zeros_like(p)
    for k in range(3):
        np.add.at(out, f[:, k], fn)
    return _unit(out)


def load_glb_mesh(path) -> dict:
    """{positions (N,3) f8, faces (M,3) i8, normals (N,3) f8, uv (N,2)|None, face_material (M,) i4, material_names [str], node_names [str]}.  Triangles only; world space."""
    js, binc = _glb_parts(path)
    nodes = js.get("nodes", [])
    scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
    roots = scene.get("nodes")
    if roots is None:
        child = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in child]
    mats = js.get("materials", [])

    def mname(p):
        mi = p.get("material")
        return (mats[mi].get("name") or f"material_{mi}") if mi is not None and mi < len(mats) else ""

    names = sorted({mname(p) for m in js.get("meshes", []) for p in m.get("primitives", [])})
    P, F, N, U, FM = [], [], [], [], []
    st = {"base": 0, "n": True, "uv": True}

    def visit(i, parent):
        n = nodes[i]
        w = parent @ _node_matrix(n)
        if "mesh" in n:
            for prim in js["meshes"][n["mesh"]].get("primitives", []):
                if prim.get("mode", 4) != 4:
                    raise FidelityRefused("only triangle-list primitives are supported")
                at = prim["attributes"]
                pos = _accessor(js, binc, at["POSITION"]).astype(np.float64)
                idx = _accessor(js, binc, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos), dtype=np.int64)
                if len(idx) % 3:
                    raise FidelityRefused("index count is not a multiple of 3")
                P.append(pos @ w[:3, :3].T + w[:3, 3])
                if "NORMAL" in at:
                    N.append(_unit(_accessor(js, binc, at["NORMAL"]).astype(np.float64) @ np.linalg.inv(w[:3, :3])))   # inverse-transpose
                else:
                    st["n"] = False
                    N.append(None)
                if "TEXCOORD_0" in at:
                    U.append(_accessor(js, binc, at["TEXCOORD_0"]).astype(np.float64))
                else:
                    st["uv"] = False
                    U.append(None)
                tri = idx.reshape(-1, 3) + st["base"]
                if np.linalg.det(w[:3, :3]) < 0:                                      # glTF: a mirroring node transform reverses the winding; re-wind so geometric normals stay outward
                    tri = tri[:, [0, 2, 1]]
                F.append(tri)
                FM.append(np.full(len(idx) // 3, names.index(mname(prim)), np.int32))
                st["base"] += len(pos)
        for c in n.get("children", []):
            visit(c, w)

    for r in roots:
        visit(r, np.eye(4))
    if not P:
        raise FidelityRefused(f"{path}: no triangle geometry")
    positions, faces = np.concatenate(P), np.concatenate(F)
    if faces.max() >= len(positions) or faces.min() < 0:
        raise FidelityRefused("face index out of range")
    normals = np.concatenate(N) if st["n"] else smooth_normals(positions, faces)
    return {"positions": positions, "faces": faces, "normals": normals, "uv": np.concatenate(U) if st["uv"] else None,
            "face_material": np.concatenate(FM), "material_names": names, "node_names": [str(n.get("name", "")) for n in nodes]}


# ------------------------------------------------------------------ camera + z-buffer rasteriser
def normalize_camera(c: dict) -> dict:
    """Validate a frozen camera definition.  Every field is required (a missing one is UNMEASURED, never defaulted), so the camera hash binds everything the image depends on."""
    if not isinstance(c, dict):
        raise FidelityRefused("camera definition is not an object")
    miss = [k for k in ("name", "projection", "position", "target", "up", "resolution", "length_scale") if k not in c]
    if c.get("projection") == "orthographic" and "ortho_scale" not in c:
        miss.append("ortho_scale")
    if c.get("projection") == "perspective":
        miss += [k for k in ("fov_y_deg", "near") if k not in c]
    if miss:
        raise FidelityRefused(f"camera {c.get('name')!r} is missing frozen fields {miss}")
    if c["projection"] not in ("orthographic", "perspective"):
        raise FidelityRefused(f"camera {c['name']!r}: unknown projection {c['projection']!r}")
    if not (isinstance(c["length_scale"], (int, float)) and c["length_scale"] > 0):
        raise FidelityRefused(f"camera {c['name']!r}: length_scale must be a positive number")
    w, h = (int(v) for v in c["resolution"])
    if w < 2 or h < 2:
        raise FidelityRefused(f"camera {c['name']!r}: resolution too small")
    pos, tgt, up = (np.asarray(c[k], float) for k in ("position", "target", "up"))
    f = tgt - pos
    if not np.linalg.norm(f) > 0:
        raise FidelityRefused(f"camera {c['name']!r}: position equals target")
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    if not np.linalg.norm(r) > 1e-12:
        raise FidelityRefused(f"camera {c['name']!r}: up is parallel to the view direction")
    r = r / np.linalg.norm(r)
    persp = c["projection"] == "perspective"
    return {"name": str(c["name"]), "persp": persp, "pos": pos, "f": f, "r": r, "u": np.cross(r, f), "W": w, "H": h,
            "ortho_scale": float(c.get("ortho_scale", 0.0)), "tan": float(np.tan(np.radians(c["fov_y_deg"]) / 2)) if persp else 0.0,
            "near": float(c.get("near", 0.0)), "length_scale": float(c["length_scale"])}


def pixel_world(cam: dict, source_depth=None) -> float:
    """World units per pixel of a NORMALISED camera, derived from the frozen camera and the SOURCE capture only.  Orthographic: ortho_scale / H.  Perspective: the footprint at the median
    source depth, 2 * tan(fov/2) * median depth / H (the source capture is bound by hash, so the reader derives the same number)."""
    if not cam["persp"]:
        return cam["ortho_scale"] / cam["H"]
    d = np.asarray(source_depth, np.float64) if source_depth is not None else np.zeros(0)
    d = d[np.isfinite(d)]
    if not len(d):
        raise FidelityRefused(f"camera {cam['name']!r} is perspective and its source capture has no depth: the pixel size is UNMEASURED")
    return 2.0 * cam["tan"] * float(np.median(d)) / cam["H"]


def _project(cam, positions):
    d = positions - cam["pos"]
    x, y, z = d @ cam["r"], d @ cam["u"], d @ cam["f"]
    W, H = cam["W"], cam["H"]
    if cam["persp"]:
        zz = np.where(z > cam["near"], z, 1.0)
        sx = (x / zz / (cam["tan"] * W / H) * 0.5 + 0.5) * W
        sy = (0.5 - y / zz / cam["tan"] * 0.5) * H
        return sx, sy, z
    s = cam["ortho_scale"]
    return (x / (s * W / H) + 0.5) * W, (0.5 - y / s) * H, z


def _chunk_fragments(P, idx, cw, ch, W, persp, bx0, by0, bx1, by1):
    """Fragments (pixel index, depth, triangle id) of triangles `idx`, each tested over its cw x ch pixel window."""
    ax = np.tile(np.arange(cw), ch)
    ay = np.repeat(np.arange(ch), cw)
    gx = bx0[idx][:, None] + ax[None, :]
    gy = by0[idx][:, None] + ay[None, :]
    x0, x1, x2 = (P["sx"][idx, k][:, None] for k in range(3))
    y0, y1, y2 = (P["sy"][idx, k][:, None] for k in range(3))
    det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    cx, cy = gx + 0.5, gy + 0.5
    l0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / det
    l1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / det
    l2 = 1.0 - l0 - l1
    eps = -1e-9
    inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps) & (gx <= bx1[idx][:, None]) & (gy <= by1[idx][:, None])
    ti, pj = np.nonzero(inside)
    if not len(ti):
        return None
    a0, a1, a2 = l0[ti, pj], l1[ti, pj], l2[ti, pj]
    z = P["z"][idx[ti]]
    if persp:
        depth = 1.0 / (a0 / z[:, 0] + a1 / z[:, 1] + a2 / z[:, 2])
    else:
        depth = a0 * z[:, 0] + a1 * z[:, 1] + a2 * z[:, 2]
    return (gy[ti, pj] * W + gx[ti, pj]).astype(np.int64), depth, idx[ti]


def rasterize(mesh: dict, camera: dict, *, budget: int = 1_500_000) -> dict:
    """Deterministic z-buffer under a frozen pinhole camera.  Pixel (x, y) is sampled at its centre; the nearest fragment wins and equal depths go to the lowest triangle id,
    so the result is the per-pixel argmin of (depth, triangle id) and independent of chunking.  No back-face culling.  Triangles crossing the near plane (perspective) are
    counted in `clipped_triangles` and not drawn; a measurement refuses them.  Returns depth (view-axis distance, NaN = background), tri (-1), normal, material (-1), uv."""
    cam = camera if "persp" in camera else normalize_camera(camera)
    W, H = cam["W"], cam["H"]
    pos, faces = mesh["positions"], np.asarray(mesh["faces"], np.int64)
    sx, sy, z = _project(cam, pos)
    P = {"sx": sx[faces], "sy": sy[faces], "z": z[faces]}
    clipped = 0
    keep = np.ones(len(faces), bool)
    if cam["persp"]:
        behind = (P["z"] <= cam["near"]).any(axis=1)
        clipped = int(behind.sum())
        keep &= ~behind
    det = (P["sy"][:, 1] - P["sy"][:, 2]) * (P["sx"][:, 0] - P["sx"][:, 2]) + (P["sx"][:, 2] - P["sx"][:, 1]) * (P["sy"][:, 0] - P["sy"][:, 2])
    keep &= np.abs(det) > 1e-12
    bx0 = np.maximum(np.ceil(P["sx"].min(1) - 0.5 - 1e-9), 0).astype(np.int64)
    bx1 = np.minimum(np.floor(P["sx"].max(1) - 0.5 + 1e-9), W - 1).astype(np.int64)
    by0 = np.maximum(np.ceil(P["sy"].min(1) - 0.5 - 1e-9), 0).astype(np.int64)
    by1 = np.minimum(np.floor(P["sy"].max(1) - 0.5 + 1e-9), H - 1).astype(np.int64)
    bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
    keep &= (bw > 0) & (bh > 0)
    sel = np.nonzero(keep)[0]
    zbuf = np.full(W * H, np.inf)
    tbuf = np.full(W * H, -1, np.int64)
    if len(sel):
        cwc = 1 << np.ceil(np.log2(np.maximum(bw[sel], 1))).astype(np.int64)
        chc = 1 << np.ceil(np.log2(np.maximum(bh[sel], 1))).astype(np.int64)
        small = (cwc <= 64) & (chc <= 64)
        key = cwc * 1024 + chc
        groups = []
        for k in np.unique(key[small]):
            m = np.nonzero(small & (key == k))[0]
            groups.append((int(cwc[m[0]]), int(chc[m[0]]), sel[m]))
        for j in np.nonzero(~small)[0]:                                    # large triangles: one exact window each
            t = sel[j]
            groups.append((int(bw[t]), int(bh[t]), np.array([t])))
        for cw, ch, tris in groups:
            step = max(1, budget // (cw * ch))
            for s in range(0, len(tris), step):
                fr = _chunk_fragments(P, tris[s:s + step], cw, ch, W, cam["persp"], bx0, by0, bx1, by1)
                if fr is None:
                    continue
                pix, d, t = fr
                o = np.lexsort((t, d, pix))
                pix, d, t = pix[o], d[o], t[o]
                first = np.concatenate(([True], pix[1:] != pix[:-1]))
                pix, d, t = pix[first], d[first], t[first]
                better = (d < zbuf[pix]) | ((d == zbuf[pix]) & (t < tbuf[pix]))
                zbuf[pix[better]], tbuf[pix[better]] = d[better], t[better]
    pix = np.nonzero(tbuf >= 0)[0]
    t = tbuf[pix]
    cx, cy = (pix % W) + 0.5, (pix // W) + 0.5
    x0, x1, x2 = (P["sx"][t, k] for k in range(3))
    y0, y1, y2 = (P["sy"][t, k] for k in range(3))
    dt = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    l0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / dt
    l1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / dt
    L = np.stack([l0, l1, 1.0 - l0 - l1], 1)
    if cam["persp"]:
        L = L / P["z"][t]
        L = L / L.sum(1, keepdims=True)
    f3 = faces[t]
    depth = np.full(W * H, np.nan, np.float32)
    depth[pix] = zbuf[pix]
    nimg = np.zeros((W * H, 3), np.float32)
    nimg[pix] = _unit(np.einsum("kj,kjc->kc", L, mesh["normals"][f3]))
    mat = np.full(W * H, -1, np.int32)
    mat[pix] = np.asarray(mesh["face_material"], np.int32)[t]
    tri = np.full(W * H, -1, np.int32)
    tri[pix] = t
    bary = np.zeros((W * H, 3), np.float32)
    bary[pix] = L
    out = {"depth": depth.reshape(H, W), "normal": nimg.reshape(H, W, 3), "material": mat.reshape(H, W), "tri": tri.reshape(H, W),
           "bary": bary.reshape(H, W, 3), "clipped_triangles": clipped, "drawn_triangles": int(len(sel))}
    if mesh.get("uv") is not None:
        uv = np.zeros((W * H, 2), np.float32)
        uv[pix] = np.einsum("kj,kjc->kc", L, mesh["uv"][f3])
        out["uv"] = uv.reshape(H, W, 2)
    return out


# ------------------------------------------------------------------ per-view metrics (all numeric)
def _angle_deg(a, b):
    """Angle between unit vectors via atan2(|a x b|, a . b): accurate near 0 (arccos of a float dot is not)."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))


def _p(x, q):
    return float(np.percentile(x, q)) if len(x) else 0.0


def _material_keys(names_c, names_s, equivalence):
    """Candidate material id -> source material id (-2 = a candidate material the source does not have)."""
    idx = {n: i for i, n in enumerate(names_s)}
    eq = equivalence or {}
    return np.array([idx.get(eq.get(n, n), -2) for n in names_c], np.int32)


def unmasked_deviation(src: dict, cand: dict, length_scale: float) -> dict:
    """UNMASKED whole-silhouette depth deviation: every pixel visible in BOTH captures, mask or not (the masked population can hide a local defect that sits inside or beside a mask).  p99 and max of
    |depth difference| / length_scale, and the fraction of the source silhouette whose deviation exceeds UNMASKED_DEFECT_NORM.  A pure function of the two captures: the reader re-derives it."""
    cs, cc = ~np.isnan(src["depth"]), ~np.isnan(cand["depth"])
    joint = cs & cc
    if not joint.any():
        return {"unmasked_depth_dev_p99_norm": DEPTH_UNMATCHED, "unmasked_depth_dev_max_norm": DEPTH_UNMATCHED, "unmasked_depth_defect_area_fraction": 1.0}
    du = np.abs(cand["depth"][joint].astype(np.float64) - src["depth"][joint].astype(np.float64)) / length_scale
    return {"unmasked_depth_dev_p99_norm": _num(np.percentile(du, 99)), "unmasked_depth_dev_max_norm": _num(du.max()),
            "unmasked_depth_defect_area_fraction": _num((du > UNMASKED_DEFECT_NORM).sum() / cs.sum())}


def view_metrics(src: dict, cand: dict, length_scale: float, *, material_map=None, transition_mask=None, continuity=None, px_world=None) -> dict:
    """Numbers for ONE matched view.  src / cand: capture arrays (depth NaN = background, normal, material -1 = background).  material_map maps candidate ids to source ids.
    px_world (world units per pixel of the frozen camera) enables the detrended local residual keys (RESIDUAL_METRICS); a caller that omits it gets none of them."""
    cs, cc = ~np.isnan(src["depth"]), ~np.isnan(cand["depth"])
    if not cs.any():
        raise FidelityRefused("the frozen source view covers no pixel: UNMEASURED")
    joint = cs & cc
    union = cs | cc
    r = {"silhouette_mismatch": _num((cs ^ cc).sum() / union.sum()), "source_coverage_fraction": _num(cs.mean()), "joint_coverage_fraction": _num(joint.sum() / cs.sum())}
    cmat = cand["material"]
    if material_map is not None:
        cmat = np.where(cmat >= 0, np.asarray(material_map)[np.maximum(cmat, 0)], -1)
    # GEOMETRY / MATERIAL POPULATION: the pixels visible in BOTH captures and OUTSIDE the frozen transition mask.  Inside the mask the candidate is ALLOWED to differ (the eye
    # apertures expose back-facing cap triangles 5-10 mm behind the source skin; docs/afgen/relay-baseline/CAUSE-PACKET.md), exactly as face_appearance already excludes it.  The
    # guard against an oversized mask hiding a defect is the frozen maximum mask area (appearance_thresholds.max_mask_area_fraction, enforced at capture and in measure()), reported
    # here as `mask_area_fraction`.
    if transition_mask is not None:
        mk = np.asarray(transition_mask, bool)
        if mk.shape != joint.shape:
            raise FidelityRefused(f"the transition mask has shape {mk.shape}, not the view's {joint.shape}: UNMEASURED")
        r["mask_area_fraction"] = _num(mk[cs].sum() / cs.sum())
        pop = joint & ~mk
    else:
        pop = joint
    r["measured_pixel_fraction"] = _num(pop.sum() / cs.sum())
    r.update(unmasked_deviation(src, cand, length_scale))
    if px_world is not None:
        from factory.qa import face_local_residual as LR
        r.update(LR.measure(src, cand, px_world, length_scale, transition_mask, defect_norm=UNMASKED_DEFECT_NORM))
    if pop.any():
        dd = np.abs(cand["depth"][pop].astype(np.float64) - src["depth"][pop].astype(np.float64))
        r["depth_p95_norm"] = _num(np.percentile(dd, 95) / length_scale)
        r["normal_p99_deg"] = _num(np.percentile(_angle_deg(cand["normal"][pop].astype(np.float64), src["normal"][pop].astype(np.float64)), 99))
        r["material_mismatch"] = _num((cmat[pop] != src["material"][pop]).mean())
    else:
        r.update(depth_p95_norm=DEPTH_UNMATCHED, normal_p99_deg=180.0, material_mismatch=1.0)
    pairs, excess = 0, []
    if continuity is not None:
        return _skin_continuity(r, src, cand, cmat, joint, cs, transition_mask, continuity)
    # LEGACY (continuity definition v1, refused by the receipt reader): neighbouring pixel pairs on opposite sides of the transition mask
    if transition_mask is not None:
        m = np.asarray(transition_mask, bool)
        ring = np.zeros_like(m)
        for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
            diff = (m[a] != m[b]) & joint[a] & joint[b]
            pairs += int(diff.sum())
            ys, xs = np.nonzero(diff)
            oa = (ys + (a[0].start or 0), xs + (a[1].start or 0))
            ob = (ys + (b[0].start or 0), xs + (b[1].start or 0))
            ja = _angle_deg(cand["normal"][oa].astype(np.float64), cand["normal"][ob].astype(np.float64))
            sa = _angle_deg(src["normal"][oa].astype(np.float64), src["normal"][ob].astype(np.float64))
            excess.append(np.maximum(0.0, ja - sa))
            ring[oa] = True
            ring[ob] = True
        ex = np.concatenate(excess) if excess else np.zeros(0)
        ring_n = int(ring.sum())
        r["boundary_normal_jump_excess_p99_deg"] = _num(_p(ex, 99))
        r["boundary_material_mismatch"] = _num((cmat[ring] != src["material"][ring]).sum() / ring_n) if ring_n else 0.0
    r["boundary_pairs"] = float(pairs)
    return r


CONTINUITY_VERSION = "skin_to_skin_guard/2"      # == face_masks.CONTINUITY_VERSION; the only continuity definition the receipt reader accepts


def _skin_continuity(r, src, cand, cmat, joint, cs, transition_mask, continuity) -> dict:
    """Continuity definition v2 (skin to skin).  `continuity` = {'guard': bool (H, W), 'ring': bool (H, W)} frozen with the source captures: the guard band contains the transition mask (the
    aperture interior, its rim ring and a symmetric band beyond the mask edge); the ring is the skin annulus beyond it.  A pair is two ADJACENT pixels that are both in the ring and visible
    in both captures, so no pair touches the aperture interior or the guard band; the excess jump (candidate minus source) and the material mismatch are judged on skin only."""
    guard, ring = np.asarray(continuity["guard"], bool), np.asarray(continuity["ring"], bool)
    if guard.shape != joint.shape or ring.shape != joint.shape:
        raise FidelityRefused(f"the continuity masks have shape {guard.shape} / {ring.shape}, not the view's {joint.shape}: UNMEASURED")
    if (guard & ring).any():
        raise FidelityRefused("the skin ring intersects the guard band: a continuity pair would touch the aperture or its guard: REFUSED")
    if transition_mask is not None and (np.asarray(transition_mask, bool) & ~guard).any():
        raise FidelityRefused("the guard band does not contain the transition mask: REFUSED")
    rj = ring & joint
    if transition_mask is not None and not np.asarray(transition_mask, bool).any():
        rj = np.zeros_like(rj)                       # a view that shows no aperture has no skin-around-an-aperture to compare
    pairs, excess = 0, []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        diff = rj[a] & rj[b]
        pairs += int(diff.sum())
        ys, xs = np.nonzero(diff)
        oa = (ys + (a[0].start or 0), xs + (a[1].start or 0))
        ob = (ys + (b[0].start or 0), xs + (b[1].start or 0))
        ja = _angle_deg(cand["normal"][oa].astype(np.float64), cand["normal"][ob].astype(np.float64))
        sa = _angle_deg(src["normal"][oa].astype(np.float64), src["normal"][ob].astype(np.float64))
        excess.append(np.maximum(0.0, ja - sa))
    ex = np.concatenate(excess) if excess else np.zeros(0)
    n = int(rj.sum())
    r["boundary_normal_jump_excess_p99_deg"] = _num(_p(ex, 99))
    r["boundary_material_mismatch"] = _num((cmat[rj] != src["material"][rj]).sum() / n) if n else 0.0
    r["boundary_pairs"] = float(pairs)
    r["guard_area_fraction"] = _num(guard[cs].sum() / cs.sum())
    r["skin_ring_fraction"] = _num(n / cs.sum())
    return r


def continuity_masks(man: dict, man_dir, camera: str) -> dict:
    """The frozen {'guard', 'ring'} masks of ONE camera from a source-capture manifest, hash-checked against the manifest and against frozen.continuity_sha256.  REFUSES (UNMEASURED) a
    manifest with no continuity section or another version (a pre-v2 manifest and every receipt built on it)."""
    c = man.get("continuity")
    if not isinstance(c, dict) or c.get("version") != CONTINUITY_VERSION:
        raise FidelityRefused(f"the source captures carry no continuity definition {CONTINUITY_VERSION!r} (a pre-guard-band capture): UNMEASURED")
    if _canon_sha(c.get("definition")) != c.get("definition_sha256"):
        raise FidelityRefused("the continuity definition was edited after freezing: REFUSED")
    want = _canon_sha({"version": c["version"], "definition_sha256": c["definition_sha256"]} | {"masks": [[m["camera"], m["region"], m["sha256"]] for m in c.get("masks") or []]})
    if (man.get("frozen") or {}).get("continuity_sha256") != want:
        raise FidelityRefused("the continuity masks are not the ones frozen with the source captures: REFUSED")
    out = {}
    for key in ("guard", "ring"):
        e = next((m for m in c.get("masks") or [] if m.get("camera") == camera and m.get("region") == key), None)
        if e is None:
            raise FidelityRefused(f"no continuity {key} mask for camera {camera!r}: UNMEASURED")
        f = Path(man_dir) / e["file"]
        if not f.is_file() or _file_sha(f) != e.get("sha256"):
            raise FidelityRefused(f"the continuity {key} mask for camera {camera!r} is missing or changed: UNMEASURED")
        out[key] = read_fcap(f)[0]["mask"].astype(bool)
    return out


# ------------------------------------------------------------------ frozen source captures
def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except FileNotFoundError:
        raise FidelityRefused(f"{what} is missing: UNMEASURED") from None
    except (OSError, ValueError) as exc:
        raise FidelityRefused(f"{what} is unreadable: {exc}") from exc


def interface_hashes(repo_root) -> set:
    doc = _read_json(Path(repo_root) / "contracts/assembly/relay-face-assembly.json", "the assembly contract (interface hashes)")
    out = {str(i.get("sha256", "")).lower() for i in doc.get("interface_inputs", [])}
    out.discard("")
    return out


def _check_reference(repo_root, source_path, contract) -> str:
    """The reference must be the contract's approved Meshy source, by path and by CURRENT bytes, and never an interface.  Returns the source sha256."""
    sp = Path(source_path)
    if not sp.is_file():
        raise FidelityRefused(f"the reference {source_path} is missing: UNMEASURED")
    sha = _file_sha(sp)
    ifaces = interface_hashes(repo_root)
    if sha in ifaces:
        raise FidelityRefused("the reference is the reviewed topology INTERFACE; it is a derivative carrier and never an appearance authority")
    decl = contract.get("source") or {}
    want = str(decl.get("sha256", "")).lower()
    if want in ifaces:
        raise FidelityRefused("the contract's declared source is an interface hash; refused")
    if len(want) != 64:
        raise FidelityRefused("the contract declares no approved source sha256")
    if sha != want:
        raise FidelityRefused(f"the reference hashes {sha[:12]}, not the contract's approved source {want[:12]}: the source bytes changed or this is not the source")
    if decl.get("path") and (Path(repo_root) / decl["path"]).resolve() != sp.resolve():
        raise FidelityRefused("the reference path is not the contract's approved source path")
    return sha


def capture_source(repo_root, *, source_path, contract_path, cameras, out_dir, thresholds=None, transition_masks=None, material_equivalence=None,
                   appearance_thresholds=None, local_defect_thresholds=None, threshold_class=None, continuity=None, rim_inputs=None) -> Path:
    """Render the FROZEN matched source captures ONCE (the source lane), before any candidate is measured, and write the hash-bound manifest.  Returns the manifest path.
    thresholds (optional) is recorded as a hash so the contract cannot be tuned after the captures exist; transition_masks maps camera name -> bool array (H, W).
    appearance_thresholds (the contract's frozen appearance block) makes the source APPEARANCE layers (unlit albedo / emissive / uv ... from the GLB's real textures) be captured too,
    into `<out_dir>/appearance/`, hash-bound in manifest['appearance'] and frozen by hash; without it the manifest has no appearance section and measure() refuses it.
    local_defect_thresholds (the contract's frozen local-defect block) is frozen by hash the same way (`frozen.local_defect_thresholds_sha256`); its spec is validated here.
    threshold_class names the contract threshold class these frozen blocks belong to; the explicit blocks must EQUAL that class's blocks, and the manifest freezes the class name and hash."""
    root = Path(repo_root)
    contract = _read_json(contract_path, "the visual identity contract")
    start = _check_reference(root, source_path, contract)
    cls = None
    if threshold_class is not None:
        sel = select_threshold_class(contract, threshold_class)
        cls = sel["threshold_class"]
        for k, given in (("thresholds", thresholds), ("appearance_thresholds", appearance_thresholds), ("local_defect_thresholds", local_defect_thresholds)):
            if given is not None and given != sel[k]:
                raise FidelityRefused(f"the {k} supplied to the capture are not the contract's {threshold_class!r} class block: REFUSED")
    if local_defect_thresholds is not None:
        from factory.qa import face_local_defects as FLD
        bad = FLD.threshold_problems(local_defect_thresholds)
        if bad:
            raise FidelityRefused("; ".join(bad))
    cams = [dict(c) for c in cameras]
    names = [c.get("name") for c in cams]
    if not cams or len(set(names)) != len(names):
        raise FidelityRefused("the camera set is empty or has duplicate names")
    norm = {c["name"]: normalize_camera(c) for c in cams}
    mesh = load_glb_mesh(source_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images, masks = [], []
    for c in cams:
        cam = norm[c["name"]]
        r = rasterize(mesh, cam)
        if r["clipped_triangles"]:
            raise FidelityRefused(f"camera {c['name']!r} clips {r['clipped_triangles']} source triangles at the near plane; fix the frozen camera")
        f = f"{c['name']}.src.fcap"
        sha = write_fcap(out / f, {"depth": r["depth"], "normal": r["normal"], "material": r["material"]},
                         {"role": "source", "camera": c["name"], "camera_sha256": _canon_sha(c), "source_sha256": start, "material_names": mesh["material_names"],
                          "resolution": [cam["W"], cam["H"]], "tool": TOOL_NAME, "tool_version": TOOL_VERSION})
        images.append({"file": f, "camera": c["name"], "mode": CAPTURE_MODE, "sha256": sha})
        if transition_masks and c["name"] in transition_masks:
            mk = np.asarray(transition_masks[c["name"]], bool)
            if mk.shape != (cam["H"], cam["W"]):
                raise FidelityRefused(f"transition mask for {c['name']!r} has shape {mk.shape}, not {(cam['H'], cam['W'])}")
            mf = f"{c['name']}.transition.fcap"
            masks.append({"file": mf, "camera": c["name"], "region": "transition",
                          "sha256": write_fcap(out / mf, {"mask": mk.astype(np.uint8)}, {"role": "transition_mask", "camera": c["name"]})})
    cont_man = None
    if continuity is not None:                                                 # continuity definition v2: the guard band and the skin ring are frozen with the source captures
        if continuity.get("version") != CONTINUITY_VERSION:
            raise FidelityRefused(f"the continuity definition is {continuity.get('version')!r}, not {CONTINUITY_VERSION!r}: REFUSED")
        cont_man = {"version": CONTINUITY_VERSION, "definition_sha256": _canon_sha(continuity.get("definition")), "definition": continuity.get("definition"), "masks": []}
        for c in cams:
            n = c["name"]
            for key in ("guard", "ring"):
                arr = (continuity.get(key) or {}).get(n)
                if arr is None:
                    raise FidelityRefused(f"the continuity {key} mask for camera {n!r} is missing: REFUSED")
                arr = np.asarray(arr, bool)
                cam = norm[n]
                if arr.shape != (cam["H"], cam["W"]):
                    raise FidelityRefused(f"the continuity {key} mask for {n!r} has shape {arr.shape}, not {(cam['H'], cam['W'])}")
                f = f"{n}.{key}.fcap"
                cont_man["masks"].append({"file": f, "camera": n, "region": key, "sha256": write_fcap(out / f, {"mask": arr.astype(np.uint8)}, {"role": f"continuity_{key}", "camera": n})})
        for c in cams:                                                          # structural checks on the frozen pair, before anything is measured
            g, rg = (np.asarray(continuity[k][c["name"]], bool) for k in ("guard", "ring"))
            tm = np.asarray(transition_masks[c["name"]], bool) if transition_masks and c["name"] in transition_masks else np.zeros_like(g)
            if (g & rg).any() or (tm & ~g).any():
                raise FidelityRefused(f"camera {c['name']!r}: the guard band must contain the transition mask and be disjoint from the skin ring: REFUSED")
    app = None
    if appearance_thresholds is not None:
        from factory.qa import face_appearance as APPR
        bad = APPR.threshold_problems(appearance_thresholds, names)
        if bad:
            raise FidelityRefused("; ".join(bad))
        app = APPR.capture_appearance(source_path, cams, {c["name"]: np.asarray(transition_masks[c["name"]], bool) for c in cams if transition_masks and c["name"] in transition_masks},
                                    out / "appearance", role="source", max_mask_area_fraction=appearance_thresholds["max_mask_area_fraction"])
        for cap in app["captures"]:
            cap["file"] = f"appearance/{cap['file']}"                           # relative to the manifest directory
    end = _file_sha(source_path)
    man = {"schema": MANIFEST_SCHEMA, "source": {"path": str(contract.get("source", {}).get("path", "")), "sha256_start": start, "sha256_end": end, "unchanged": start == end},
           "cameras": cams, "images": images, "masks": masks, "material_equivalence": dict(material_equivalence or {}),
           "frozen": {"camera_set_sha256": _canon_sha(cams), "thresholds_sha256": _canon_sha(thresholds) if thresholds is not None else None,
                      "appearance_thresholds_sha256": _canon_sha(appearance_thresholds) if appearance_thresholds is not None else None,
                      "local_defect_thresholds_sha256": _canon_sha(local_defect_thresholds) if local_defect_thresholds is not None else None,
                      "threshold_class": cls["name"] if cls else None, "threshold_class_sha256": cls["sha256"] if cls else None},
           "renderer": {"tool": TOOL_NAME, "version": TOOL_VERSION, "sampling": "pixel-centre z-buffer, no culling", "numpy": np.__version__}}
    if app is not None:
        man["appearance"] = app
    if rim_inputs is not None:
        man["rim_inputs"] = rim_inputs                                          # {"topology": {"path": repo-relative, "sha256"}}: the validated apertures the rim gates are measured against
    if cont_man is not None:
        man["continuity"] = cont_man
        man["frozen"]["continuity_sha256"] = _canon_sha({k: cont_man[k] for k in ("version", "definition_sha256")} | {"masks": [[m["camera"], m["region"], m["sha256"]] for m in cont_man["masks"]]})
    p = out / "manifest.json"
    p.write_text(json.dumps(man, sort_keys=True, indent=1), encoding="utf-8")
    return p


# ------------------------------------------------------------------ budget -> source registration (the candidate lives in the INTERFACE/budget frame; cameras and masks are SOURCE space)
IDENTITY_REGISTRATION = "identity_synthetic_control"
REGISTRATION_ROLE = "budget_to_source_registration"
REGISTRATION_RECORD = "contracts/assembly/relay-registration.json"


def _matrix_sha(m) -> str:
    return hashlib.sha256(np.asarray(m, "<f8").tobytes()).hexdigest()


def _reg_identity(matrix, source_sha, target_sha, role):
    from factory.qa import face_producer as FP
    try:
        return FP.registration_identity(matrix, source_sha256=source_sha, target_sha256=target_sha, role=role)
    except FP.ProducerRefused as exc:
        raise FidelityRefused(f"the registration is unusable: {exc}") from exc


def candidate_metadata(path) -> dict:
    """asset.extras.relay_face_metadata of a candidate GLB, or {}."""
    ex = ((_glb_parts(path)[0].get("asset") or {}).get("extras") or {})
    m = ex.get("relay_face_metadata") if isinstance(ex, dict) else None
    return m if isinstance(m, dict) else {}


def resolve_registration(repo_root, cand_path, *, source_sha, cand_sha, registration=None, synthetic_control=False, expected_id=None) -> dict:
    """The hash-bound budget->source registration the candidate is measured under.  Returns the evidence block {kind, registration_id, role, source_sha256, target_sha256, matrix,
    matrix_sha256, scale, origin}.  A REAL measurement needs the candidate's own `relay_face_metadata.registration` whose id RECOMPUTES from its matrix, registers THIS source, is
    the producer receipt's id (expected_id, when supplied) and the ratified record's (contracts/assembly/relay-registration.json, when it exists); anything else REFUSES (UNMEASURED).
    registration=IDENTITY_REGISTRATION is an explicitly labelled synthetic control and needs synthetic_control=True."""
    if registration == IDENTITY_REGISTRATION:
        if not synthetic_control:
            raise FidelityRefused("an identity registration is a synthetic control only; a real measurement needs the producer's budget->source registration: UNMEASURED")
        m = np.eye(4)
        return {"kind": IDENTITY_REGISTRATION, "registration_id": _reg_identity(m, source_sha, cand_sha, IDENTITY_REGISTRATION), "role": IDENTITY_REGISTRATION, "source_sha256": source_sha,
                "target_sha256": cand_sha, "matrix": m.tolist(), "matrix_sha256": _matrix_sha(m), "scale": 1.0, "origin": "synthetic control"}
    if registration is not None:
        raise FidelityRefused("registration must be None (read it from the candidate) or IDENTITY_REGISTRATION")
    meta = candidate_metadata(cand_path)
    reg = meta.get("registration")
    if not isinstance(reg, dict) or not reg.get("registration_id"):
        raise FidelityRefused("the candidate carries no budget->source registration (relay_face_metadata.registration): the candidate is in the interface frame and cannot be "
                              "compared with the source-space cameras unregistered: UNMEASURED")
    if meta.get("synthetic_control") is True and not synthetic_control:
        raise FidelityRefused("the candidate is a synthetic producer control; a real measurement refuses it")
    t = {**{k: v for k, v in reg.items() if k != "transform"}, **(reg.get("transform") or {})}
    m = t.get("target_to_source_gltf")
    rid = _reg_identity(m, t.get("source_sha256"), t.get("target_sha256"), t.get("role"))
    if t.get("role") != REGISTRATION_ROLE:
        raise FidelityRefused(f"the registration role is {t.get('role')!r}, not {REGISTRATION_ROLE!r}")
    if rid != reg["registration_id"] or meta.get("registration_id", rid) != rid:
        raise FidelityRefused("the candidate's registration_id is not the hash of the transform bytes it carries (tampered or foreign registration): UNMEASURED")
    if t.get("source_sha256") != source_sha:
        raise FidelityRefused("the candidate's registration registers another source than the approved Meshy source")
    origin = ["candidate relay_face_metadata"]
    if expected_id is not None:
        if expected_id != rid:
            raise FidelityRefused(f"the candidate's registration {rid[:12]} is not the producer receipt's {str(expected_id)[:12]}: REFUSED")
        origin.append("producer receipt")
    rec_path = Path(repo_root) / REGISTRATION_RECORD
    if rec_path.is_file():
        try:
            rec = json.loads(rec_path.read_text("utf-8"))
        except ValueError as exc:
            raise FidelityRefused(f"{REGISTRATION_RECORD} is unreadable: {exc}") from exc
        if rec.get("registration_id") != rid:
            raise FidelityRefused(f"the candidate's registration {rid[:12]} is not the ratified record {REGISTRATION_RECORD} ({str(rec.get('registration_id'))[:12]}): REFUSED")
        origin.append("ratified record")
    a = np.asarray(m, float)[:3, :3]
    return {"kind": "budget_to_source", "registration_id": rid, "role": REGISTRATION_ROLE, "source_sha256": source_sha, "target_sha256": t["target_sha256"], "matrix": np.asarray(m, float).tolist(),
            "matrix_sha256": _matrix_sha(m), "scale": _num(abs(np.linalg.det(a)) ** (1 / 3)), "origin": "; ".join(origin)}


def apply_registration(mesh: dict, matrix) -> dict:
    """Candidate (budget frame) -> source frame: positions by the 4x4 (column-vector, glTF), normals by its inverse transpose.  A NEGATIVE-determinant (mirroring) registration reverses
    the apparent winding, so the faces are RE-WOUND (columns 1 and 2 swapped) to keep the geometric normals outward and agree with the transformed stored normals; a mirror can therefore
    never blind the stored-normal metric.  A non-finite or singular matrix REFUSES."""
    m = np.asarray(matrix, float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise FidelityRefused("the registration is not a finite 4x4 matrix: UNMEASURED")
    a, t = m[:3, :3], m[:3, 3]
    det = float(np.linalg.det(a))
    if not abs(det) > 1e-12:
        raise FidelityRefused("the registration matrix is singular: UNMEASURED")
    out = dict(mesh)
    out["positions"] = mesh["positions"] @ a.T + t
    if det < 0:
        out["faces"] = np.asarray(mesh["faces"], np.int64)[:, [0, 2, 1]]
    if mesh.get("normals") is not None:
        out["normals"] = _unit(mesh["normals"] @ np.linalg.inv(a))
    return out


def registration_receipt_problems(repo_root, doc, source_sha) -> list:
    """Reader side: the evidence's registration must recompute, register the approved source, be the candidate's own live metadata registration and the ratified record's."""
    reg = (doc.get("evidence") or {}).get("registration")
    if not isinstance(reg, dict):
        return ["evidence.registration is missing: the candidate was not registered into source space: UNMEASURED"]
    out = []
    if reg.get("kind") != "budget_to_source":
        out.append(f"the registration kind is {reg.get('kind')!r}: only the producer's budget_to_source registration is Relay evidence")
    try:
        if _reg_identity(reg.get("matrix"), reg.get("source_sha256"), reg.get("target_sha256"), reg.get("role")) != reg.get("registration_id"):
            out.append("evidence.registration.registration_id is not the hash of its matrix")
        if _matrix_sha(reg["matrix"]) != reg.get("matrix_sha256"):
            out.append("evidence.registration.matrix_sha256 is not the hash of its matrix")
    except (FidelityRefused, KeyError, ValueError, TypeError) as exc:
        return out + [f"evidence.registration is unusable: {exc}"]
    if reg.get("source_sha256") != source_sha:
        out.append("the registration registers another source than the approved Meshy source")
    cand = Path(repo_root) / doc["candidate"]["path"]
    try:
        cm = (candidate_metadata(cand).get("registration") or {}) if cand.is_file() else {}
    except (FidelityRefused, OSError, ValueError):
        cm = {}
    if cm.get("registration_id") != reg.get("registration_id"):
        out.append("the candidate's own registration is not the one the measurement applied")
    rec_path = Path(repo_root) / REGISTRATION_RECORD
    if rec_path.is_file():
        try:
            rid = json.loads(rec_path.read_text("utf-8")).get("registration_id")
        except ValueError:
            rid = None
        if rid != reg.get("registration_id"):
            out.append(f"the measurement's registration is not the ratified record {REGISTRATION_RECORD}")
    ap = (doc["evidence"].get("appearance") or {}).get("bindings", {}).get("candidate", {})
    if ap.get("registration_id") != reg.get("registration_id") or ap.get("registration_matrix_sha256") != reg.get("matrix_sha256"):
        out.append("the appearance candidate binding does not carry the applied registration")
    return out


def registration_shape_problems(reg) -> list:
    if not isinstance(reg, dict):
        return ["evidence.registration is missing: UNMEASURED"]
    ok_sha = lambda v: isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)       # noqa: E731
    out = [f"evidence.registration.{k} is not a sha256" for k in ("registration_id", "matrix_sha256", "source_sha256", "target_sha256") if not ok_sha(reg.get(k))]
    mat = reg.get("matrix")
    if not (isinstance(mat, list) and len(mat) == 4 and all(isinstance(r, list) and len(r) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r) for r in mat)):
        out.append("evidence.registration.matrix is not a numeric 4x4")
    if reg.get("kind") not in ("budget_to_source", IDENTITY_REGISTRATION):
        out.append("evidence.registration.kind is unknown")
    return out


# ------------------------------------------------------------------ the measurement
def _rel(root, path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        raise FidelityRefused(f"{path} is not inside the repository root; the receipt could not reference it") from None


def measure(repo_root, *, candidate_path, source_path, contract_path, capture_manifest_path, out_dir, registration=None, synthetic_control=False,
            expected_registration_id=None, threshold_class=None) -> dict:
    """Measure ONE exact complete candidate against the frozen source captures.  Returns the receipt fields {candidate, source, capture_manifest, camera_set_sha256,
    thresholds, thresholds_sha256, evidence, evidence_sha256, numbers_sha256, state: 'MEASURED'} - numbers and bindings only, never a pass/fail.  Raises FidelityRefused
    (UNMEASURED) for a draft/refused contract, an unbound/incomplete manifest, a changed source or frozen set, a non-source reference (an interface), a region packet or an
    incomplete candidate.  Candidate captures are written under out_dir (which must be inside repo_root).
    threshold_class names the contract's frozen threshold class (CLASS_SOURCE_COPY | CLASS_OPTIMIZED_CARRIER); it is REQUIRED, must be a non-empty class of the contract and must be the
    class the source captures were frozen under; the result records it as {name, sha256}.  The local-defect measurement (factory.qa.face_local_defects) runs on the same bound
    captures and its numbers are part of the evidence and of numbers_sha256."""
    from factory.qa import face_assembly as FA
    from factory.qa import packet_guard as PG
    root = Path(repo_root)
    try:
        contract = load_contract(contract_path, operational=True)
    except ContractDraftRefused as exc:
        raise FidelityRefused(f"UNMEASURED: {exc}") from exc
    except (OSError, ValueError) as exc:
        raise FidelityRefused(f"the visual identity contract is unreadable: {exc}") from exc
    contract = select_threshold_class(contract, threshold_class)               # REFUSES a missing / unknown / empty class: the limits below are THIS class's
    cls = contract["threshold_class"]
    src_sha = _check_reference(root, source_path, contract)
    th = contract.get("thresholds")
    if not isinstance(th, dict) or not isinstance(th.get("matched_view_max"), dict) or not th["matched_view_max"] \
            or th.get("normal_p99_deg_max") is None or th.get("material_mismatch_max") is None:
        raise FidelityRefused("the operational contract carries no complete frozen thresholds {matched_view_max, normal_p99_deg_max, material_mismatch_max}")
    unknown = sorted(set(th["matched_view_max"]) - set(VIEW_METRICS) - {"source_coverage_fraction"})
    if unknown:
        raise FidelityRefused(f"matched_view_max names metrics this tool does not produce: {unknown}")
    th_sha = _canon_sha(th)
    from factory.qa import face_appearance as APPR
    ath = contract.get("appearance_thresholds")
    bad = APPR.threshold_problems(ath, (contract.get("cameras") or {}).get("names") or ())
    if bad:
        raise FidelityRefused("appearance is UNMEASURED: " + "; ".join(bad))
    from factory.qa import face_local_defects as FLD
    ldt = contract.get("local_defect_thresholds")
    bad = FLD.threshold_problems(ldt, (contract.get("cameras") or {}).get("names") or ())
    if bad:
        raise FidelityRefused("local defects are UNMEASURED: " + "; ".join(bad))
    cand = Path(candidate_path)
    if not cand.is_file():
        raise FidelityRefused(f"the candidate {candidate_path} is missing")
    cand_sha = _file_sha(cand)
    if cand_sha in interface_hashes(root):
        raise FidelityRefused("the candidate is the reviewed topology interface, not a complete face")
    if PG.read_marker(cand):
        raise FidelityRefused("the candidate carries a REGION_ONLY region_packet marker: a region packet is never a complete face")
    try:
        inv = FA.inventory_problems(FA.glb_node_names(cand))
    except ValueError as exc:
        raise FidelityRefused(f"the candidate is not a readable GLB: {exc}") from exc
    if inv:
        raise FidelityRefused("the candidate is not a complete face: " + "; ".join(inv))
    man_path = Path(capture_manifest_path)
    man = _read_json(man_path, "the source-capture manifest")
    ms = man.get("source") or {}
    if not (ms.get("sha256_start") == ms.get("sha256_end") == src_sha) or ms.get("unchanged") is not True:
        raise FidelityRefused("the capture manifest is not bound to the approved source bytes (start/end hashes or unchanged flag)")
    cams = man.get("cameras")
    if not isinstance(cams, list) or not cams:
        raise FidelityRefused("the capture manifest carries no camera set")
    cam_sha = _canon_sha(cams)
    fz = man.get("frozen") or {}
    if fz.get("camera_set_sha256") != cam_sha:
        raise FidelityRefused("the camera set changed after the source captures were frozen")
    if fz.get("thresholds_sha256") is None or fz.get("thresholds_sha256") != th_sha:
        raise FidelityRefused("the contract thresholds are not the thresholds frozen with the source captures (changed after freezing, or never frozen)")
    if fz.get("threshold_class") != cls["name"]:
        raise FidelityRefused(f"the source captures were frozen under threshold class {fz.get('threshold_class')!r}, not {cls['name']!r}: REFUSED")
    if fz.get("threshold_class_sha256") != cls["sha256"]:
        raise FidelityRefused(f"the limits of threshold class {cls['name']!r} are not the ones frozen with the source captures (the class changed after freezing): REFUSED")
    if fz.get("local_defect_thresholds_sha256") is None or fz.get("local_defect_thresholds_sha256") != _canon_sha(ldt):
        raise FidelityRefused("the contract's local-defect thresholds are not the ones frozen with the source captures (changed after freezing, or never frozen)")
    app_man = man.get("appearance")
    if not isinstance(app_man, dict):
        raise FidelityRefused("the capture manifest carries no source appearance layers: appearance UNMEASURED")
    if fz.get("appearance_thresholds_sha256") is None or fz.get("appearance_thresholds_sha256") != _canon_sha(ath):
        raise FidelityRefused("the contract's appearance thresholds are not the ones frozen with the source captures (changed after freezing, or never frozen)")
    if _canon_sha(app_man.get("bindings")) != app_man.get("binding_sha256") or (app_man.get("bindings") or {}).get("mesh_sha256") != src_sha \
            or app_man.get("camera_set_sha256") != cam_sha:
        raise FidelityRefused("the source appearance capture is not bound to the approved source bytes and the frozen camera set")
    defs = (contract.get("cameras") or {}).get("definitions")
    if not isinstance(defs, list) or _canon_sha(defs) != cam_sha:
        raise FidelityRefused("the contract's frozen camera definitions are missing or are not the manifest's camera set")
    required = (contract.get("cameras") or {}).get("names")
    have = {c.get("name") for c in cams}
    if required and sorted(set(required) - have):
        raise FidelityRefused(f"the manifest does not cover the contract's cameras (missing {sorted(set(required) - have)}): UNMEASURED")
    norm = {c["name"]: normalize_camera(c) for c in cams}
    img = {i.get("camera"): i for i in man.get("images", []) if i.get("mode") == CAPTURE_MODE}
    msk = {m.get("camera"): m for m in man.get("masks", []) if m.get("region") == "transition"}
    for n in norm:
        if n not in img:
            raise FidelityRefused(f"no hash-bound source capture for camera {n!r}: UNMEASURED")
        if n not in msk:
            raise FidelityRefused(f"no transition mask for camera {n!r}: continuity UNMEASURED")
    out = Path(out_dir)
    out_rel = _rel(root, out)
    out.mkdir(parents=True, exist_ok=True)
    reg = resolve_registration(root, cand, source_sha=src_sha, cand_sha=cand_sha, registration=registration, synthetic_control=synthetic_control, expected_id=expected_registration_id)
    mesh = apply_registration(load_glb_mesh(cand), reg["matrix"])              # budget/interface frame -> SOURCE frame, before ANY rasterisation
    cams_ev, boundary_pairs, ex_p99, mis = [], 0, [], []
    for c in cams:
        n = c["name"]
        cam = norm[n]
        sfile = man_path.parent / img[n]["file"]
        if not sfile.is_file() or _file_sha(sfile) != img[n].get("sha256"):
            raise FidelityRefused(f"the source capture for camera {n!r} is missing or its bytes changed: UNMEASURED")
        sarr, smeta = read_fcap(sfile)
        if smeta.get("source_sha256") != src_sha or smeta.get("camera_sha256") != _canon_sha(c):
            raise FidelityRefused(f"the source capture for camera {n!r} is not bound to this source and camera")
        mfile = man_path.parent / msk[n]["file"]
        if not mfile.is_file() or _file_sha(mfile) != msk[n].get("sha256"):
            raise FidelityRefused(f"the transition mask for camera {n!r} is missing or changed")
        mask = read_fcap(mfile)[0]["mask"].astype(bool)
        r = rasterize(mesh, cam)
        if r["clipped_triangles"]:
            raise FidelityRefused(f"camera {n!r} clips {r['clipped_triangles']} candidate triangles at the near plane: UNMEASURED")
        carr = {"depth": r["depth"], "normal": r["normal"], "material": r["material"]}
        csha = write_fcap(out / f"{n}.cand.fcap", carr,
                          {"role": "candidate", "camera": n, "camera_sha256": _canon_sha(c), "candidate_sha256": cand_sha, "registration_id": reg["registration_id"], "material_names": mesh["material_names"],
                           "resolution": [cam["W"], cam["H"]], "tool": TOOL_NAME, "tool_version": TOOL_VERSION})
        m = view_metrics(sarr, carr, cam["length_scale"], material_map=_material_keys(mesh["material_names"], smeta["material_names"], man.get("material_equivalence")),
                         transition_mask=mask, continuity=continuity_masks(man, man_path.parent, n), px_world=pixel_world(cam, sarr["depth"]))
        boundary_pairs += int(m["boundary_pairs"])
        ex_p99.append(m["boundary_normal_jump_excess_p99_deg"])
        mis.append(m["boundary_material_mismatch"])
        cams_ev.append({"name": n, "source_capture": {"path": _rel(root, sfile), "sha256": img[n]["sha256"]},
                        "candidate_capture": {"path": f"{out_rel}/{n}.cand.fcap", "sha256": csha}, "measurements": m})
    if boundary_pairs == 0:
        raise FidelityRefused("no pixel pair crosses the transition boundary in any frozen view: continuity UNMEASURED")
    # appearance: the candidate is captured with the SOURCE masks (it cannot choose its own), then compared layer by layer from the bound files
    src_entries = APPR.entries_from_manifest(app_man, man_path.parent)
    if sorted(set(norm) - set(src_entries)):
        raise FidelityRefused(f"the source appearance capture does not cover cameras {sorted(set(norm) - set(src_entries))}: UNMEASURED")
    masks = {}
    for n in norm:
        e = src_entries[n]
        if not e["path"].is_file() or _file_sha(e["path"]) != e["sha256"]:
            raise FidelityRefused(f"the source appearance capture for camera {n!r} is missing or its bytes changed: UNMEASURED")
        masks[n] = read_fcap(e["path"])[0]["mask"].astype(bool)
    cand_app = APPR.capture_appearance(cand, cams, masks, out / "appearance", role="candidate", max_mask_area_fraction=ath["max_mask_area_fraction"], registration=reg)
    for cap in cand_app["captures"]:
        cap["file"] = f"{out_rel}/appearance/{cap['file']}"                       # relative to the repository root
    appearance = APPR.build_evidence(root, ath, cams, app_man, man_path.parent, cand_app, root)
    # geometry masks must be the appearance masks (one frozen transition mask per camera), within the frozen maximum area (the guard against a mask that hides a defect)
    for n in norm:
        gm = read_fcap(man_path.parent / msk[n]["file"])[0]["mask"].astype(bool)
        if not np.array_equal(gm, masks[n]):
            raise FidelityRefused(f"camera {n!r}: the geometry transition mask is not the appearance transition mask: REFUSED")
    # local defects: spatial evidence from the same four bound captures per camera (the candidate geometry written above and the candidate layers captured above)
    src_geo = {n: {"path": man_path.parent / img[n]["file"], "sha256": img[n]["sha256"]} for n in norm}
    cand_geo = {c["name"]: {"path": root / c["candidate_capture"]["path"], "sha256": c["candidate_capture"]["sha256"]} for c in cams_ev}
    local = FLD.build_evidence(ldt, cams, FLD.measure_entries(cams, src_geo, cand_geo, src_entries, APPR.entries_from_manifest(cand_app, root), ldt["spec"]))
    channels = None
    if cls["name"] == CLASS_OPTIMIZED_CARRIER:                                  # the class's channel limits are verdict-bearing: measured HERE by the same pure function the reader recomputes
        cm = measure_channel_numbers(source_path, cand, matrix=np.asarray(reg["matrix"], float), equivalence=man.get("material_equivalence"))
        channels = {"tool": CHANNEL_TOOL, "limits_sha256": _canon_sha(contract["channel_thresholds"]), "candidate_sha256": cand_sha, "source_sha256": src_sha,
                    "n_samples": CHANNEL_SAMPLES, "seed": CHANNEL_SEED, "material_equivalence_sha256": _canon_sha(man.get("material_equivalence") or {}), "measurements": cm}
    evidence = {"cameras": cams_ev, "continuity": {"version": CONTINUITY_VERSION, "definition_sha256": man["continuity"]["definition_sha256"], "frozen_sha256": fz["continuity_sha256"]},
                "appearance": appearance, "local_defects": local, "registration": reg,
                "normal_continuity": {"p99_deg": _num(max(ex_p99)), "basis": "worst view: p99 over boundary pixel pairs of max(0, candidate jump - source jump), degrees"},
                "material_continuity": {"mismatch_fraction": _num(max(mis)), "basis": "worst view: fraction of boundary-ring pixels whose candidate material differs from the source"}}
    if channels is not None:
        evidence["channels"] = channels
    from factory.qa import face_rim_gates as RG
    if RG.required(man):                                                        # an aperture-derived continuity definition: the rim gates are measured on the candidate (the carrier) itself
        ri = (man.get("rim_inputs") or {}).get("topology") or {}
        topo = root / str(ri.get("path", ""))
        if not topo.is_file() or _file_sha(topo) != ri.get("sha256"):
            raise FidelityRefused("the validated-aperture topology the rim gates need is not bound by the capture manifest (rim_inputs) or changed: UNMEASURED")
        try:
            evidence["rim_gates"] = RG.build_evidence(root, cand, topo, to_source=reg["matrix"])
        except FidelityRefused as exc:                                          # includes MaskRefused: the candidate does not carry the validated aperture's opening vertices
            raise FidelityRefused(f"the aperture rim gates cannot be measured on the candidate (it must carry the topology's opening vertices): {exc}") from exc
    result = {"state": "MEASURED", "candidate": {"path": _rel(root, cand), "sha256": cand_sha}, "source": {"path": _rel(root, source_path), "sha256": src_sha},
              "capture_manifest": {"path": _rel(root, man_path), "sha256": _file_sha(man_path)}, "camera_set_sha256": cam_sha, "thresholds": th, "thresholds_sha256": th_sha,
              "threshold_class": cls, "evidence": evidence, "evidence_sha256": _canon_sha(evidence),
              "numbers_sha256": _canon_sha([[c["name"], c["measurements"]] for c in cams_ev]
                                           + [evidence["normal_continuity"]["p99_deg"], evidence["material_continuity"]["mismatch_fraction"]]
                                           + [[c["name"], c["measurements"]] for c in appearance["cameras"]] + [appearance["global"], reg["registration_id"]]
                                           + [[c["name"], c["measurements"]] for c in local["cameras"]] + [cls] + ([channels["measurements"]] if channels else [])),
              "tool": {"name": TOOL_NAME, "version": TOOL_VERSION}}
    (out / "evidence.json").write_text(json.dumps(result, sort_keys=True, indent=1), encoding="utf-8")
    return result
