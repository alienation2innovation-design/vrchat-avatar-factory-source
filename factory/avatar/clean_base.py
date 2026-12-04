"""CANONICAL clean-base checks for any avatar's BASE body (pure python; inputs come from the Blender census/mesh exports).

Three states, never one (a numeric pass never implies visual readiness; the technical state is reported as BASE_CLEAN_TECHNICAL_PASS_VISUAL_REPAIR_REQUIRED until the rest holds):
  MATERIAL_CLEAN_PASS  every face of the WHOLE body (head included, no exemption) is on a bare-skin or template material, no garment-colour / dark / metallic / off-target texel remains
                       outside a DECLARED keep set (claws, mouth interior ...), skin is continuous across material boundaries, and band/cuff ring residuals are within an ABSOLUTE limit.
  BASE_CLEAN_READY     MATERIAL_CLEAN_PASS + matched-source arm rest form + a preview identity that is whole-avatar, free of foreign appearance bindings and free of contradictory claims.
MATERIAL_CLEAN_PASS alone never licenses "clean base": a recoloured legacy tube arm passes it and fails the rest-form check.

Why (2026-10-13, topo29/clean3 rulings): the gate exempted the head, compared ring residuals against the same arm's noisy control (5.6-8.5 mm passed a banner that said <=3.0 mm), a whole-avatar preview carried
region=null, Candidate04 diamond maps and a Unity binding, and "GATE 2 REFUSED" sat beside "census PASS" in one banner.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar.repair_quality import repair_topology_problems

MATERIAL_CLEAN_PASS = "MATERIAL_CLEAN_PASS"
BASE_CLEAN_TECHNICAL_PASS = "BASE_CLEAN_TECHNICAL_PASS"      # numeric/material/shape gates pass; says NOTHING about visual readiness
BASE_CLEAN_READY = "BASE_CLEAN_READY"                        # technical pass + no unresolved visual-defect record + Gary's verdict bound to the exact candidate hash + no temporary data
TARGET_SKIN_SRGB = (171, 143, 204)
TEMPLATE_MATERIAL = "BASE_template_skin"
#: flat-colour materials the base body may own besides the skin (named, counted, never hidden); each must carry its constant colour in the census
DECLARED_FLAT_MATERIALS = ("BASE_claw",)
#: appearance/runtime bindings that belong to a DESIGNED, dressed avatar and are foreign to a bare base-body preview
FOREIGN_BINDING_KEYS = ("appearance_binding", "unity_fbx_sha256", "unity_prefab_sha256", "material_maps", "diamond_base", "diamond_normal", "diamond_metal", "diamond_emission", "diamond_smooth")
LUM = np.array([0.2126, 0.7152, 0.0722])


def lin2srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb2lab(rgb01):
    c = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def slot_kinds(C) -> dict:
    kind = {}
    for m in C["materials"]:
        if m["name"] is None:
            kind[m["slot"]] = "none"
        elif m["name"] == TEMPLATE_MATERIAL:
            kind[m["slot"]] = "template"
        elif m["name"] in DECLARED_FLAT_MATERIALS and "flat_base_color_linear" in m:
            kind[m["slot"]] = "keep_flat"
        elif m.get("bare_variant"):
            kind[m["slot"]] = "bare"
        else:
            kind[m["slot"]] = "legacy"
    return kind


def material_problems(C, F, *, max_de=3.0, keep_slots_prefix=("BASE_bare_Material", "BASE_bare_head_keep")) -> tuple[list, dict]:
    """WHOLE body, no height exemption.  Returns (failures, stats).  Declared keep set = faces on `keep_slots_prefix` materials whose effective colour differs from skin (claws, mouth interior); named, counted, never hidden."""
    kind = slot_kinds(C)
    mat, rgb, met = F["mat"], F["rgb"], F["metal"]
    k = np.array([kind.get(int(m), "none") for m in mat])
    lum = rgb @ LUM
    lab = srgb2lab(lin2srgb(rgb))
    tmpl = next((m for m in C["materials"] if m["name"] == TEMPLATE_MATERIAL), None)
    if tmpl is None or "flat_base_color_linear" not in tmpl:
        return [f"no {TEMPLATE_MATERIAL} reference colour in the census: the target skin colour is unknown"], {}
    tlab = srgb2lab(lin2srgb(np.array(tmpl["flat_base_color_linear"])))
    de = np.linalg.norm(lab - tlab, axis=1)
    keep_slot = {m["slot"] for m in C["materials"] if m.get("bare_variant") and (m["name"] or "").startswith(tuple(keep_slots_prefix))}
    keep = (np.isin(mat, list(keep_slot)) & (k == "bare") & (de > max_de)) | (k == "keep_flat")
    fails = []
    leg = k == "legacy"
    if leg.any():
        names = sorted({C["materials"][int(m)]["name"] for m in np.unique(mat[leg])})
        fails.append(f"{int(leg.sum())} faces (whole body, head included) are still on a legacy material: {names}")
    gold = (rgb[:, 0] - rgb[:, 2]) > 0.1
    bad = (k != "none") & (k != "legacy") & ~keep & (gold | (lum < 0.12) | (met > 0.5) | (de > max_de))
    if bad.any():
        fails.append(f"{int(bad.sum())} faces carry garment-colour, dark, metallic or off-target skin texels outside the declared keep set")
    return fails, {"legacy_faces": int(leg.sum()), "garment_colour_faces": int(bad.sum()), "keep_faces_named": int(keep.sum()), "lab": lab, "k": k, "keep": keep, "de": de}


def scene_texture_problems(C, legacy_hashes) -> list:
    """No object in the scene (body, eyes, teeth, tongue ...) may reference a legacy clothing texture by hash; a census without the scene inventory proves nothing."""
    objs = C.get("scene_objects")
    if objs is None:
        return ["census has no scene-wide object/image inventory: texture ownership of the eyes, teeth and tongue is unproven"]
    legacy = {h for h in legacy_hashes if h}
    out = []
    for o in objs:
        bad = sorted({(im.get("sha256") or "")[:12] for im in o.get("images", []) if im.get("sha256") in legacy})
        if bad:
            out.append(f"object {o['object']} still references legacy clothing texture(s) {bad}")
    return out


def ring_problems(residuals: dict, max_ring_mm: float, source_residuals: dict | None = None) -> tuple[list, float]:
    """The limit is ABSOLUTE in millimetres and never relative to the same arm's own control.  With `source_residuals` (the same measurement on the matched generated source, same zones) the limit applies to the
    EXCESS of the candidate's residual over the source's (anatomical relief is not a cuff); without it, to the candidate's residual itself.  Returns (failures, worst compared value)."""
    worst, fails = 0.0, []
    for side, zones in residuals.items():
        src = (source_residuals or {}).get(side)
        for i, z in enumerate(zones):
            r = float(z["worst_ring_residual_mm"])
            if source_residuals is not None:
                if src is None or i >= len(src):
                    fails.append(f"arm {side}: no matched-source residual for zone {i}")
                    continue
                r = r - float(src[i]["worst_ring_residual_mm"])
            worst = max(worst, r)
            if r > max_ring_mm:
                what = "excess over the matched source" if source_residuals is not None else "residual"
                fails.append(f"arm {side}: band/cuff {what} {r:.2f} mm at t {z['t_from_m']}..{z['t_to_m']} m exceeds the {max_ring_mm} mm limit")
    return fails, worst


def _station_sectors(P, axis_pt, ax, t0, t1, step=0.01, nsec=24, rmax=0.10):
    t = (P - axis_pt) @ ax
    perp = P - axis_pt - np.outer(t, ax)
    sel = (t >= t0) & (t < t1) & (np.linalg.norm(perp, axis=1) < rmax)
    u = np.cross(ax, [0, 0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    out = {}
    for i, s0 in enumerate(np.arange(t0, t1, step)):
        k = sel & (t >= s0) & (t < s0 + step)
        if k.sum() < 8:
            continue
        q = perp[k]
        out[i] = (q, np.arctan2(q @ w, q @ u))
    return out, u, w


def arm_rest_form(cand_co, src_co, shoulder, wrist, *, sign=1, t_from=0.06, t_to_margin=0.02, step=0.01, nsec=24, rmax=0.10):
    """MATCHED-SOURCE arm rest-form: per 10 mm station and 15 degree sector, the outer radius of the candidate vs the source about the SOURCE's own station centre.
    Returns {"p95_mm", "max_mm", "mean_mm", "worst_t_m", "stations"} ; both meshes must be in one frame and one pose."""
    ax = np.array(wrist, float) - np.array(shoulder, float)
    L = float(np.linalg.norm(ax))
    ax /= L
    sh = np.array(shoulder, float)
    flip = np.array([sign, 1, 1.0])
    C, S = np.asarray(cand_co, float) * flip, np.asarray(src_co, float) * flip
    xmin = sh[0] * 0.8
    C, S = C[C[:, 0] > xmin], S[S[:, 0] > xmin]
    t1 = L - t_to_margin
    cs, u, w = _station_sectors(C, sh, ax, t_from, t1, step, nsec, rmax)
    ss, _, _ = _station_sectors(S, sh, ax, t_from, t1, step, nsec, rmax)
    edges = np.linspace(-np.pi, np.pi, nsec + 1)
    devs, worst, worst_t = [], 0.0, 0.0
    for i in sorted(set(cs) & set(ss)):
        qs, as_ = ss[i]
        c0 = qs.mean(0)
        qc, ac = cs[i]
        for j in range(nsec):
            ms = (as_ >= edges[j]) & (as_ < edges[j + 1])
            mc = (ac >= edges[j]) & (ac < edges[j + 1])
            if ms.sum() < 2 or mc.sum() < 2:
                continue
            rs = np.linalg.norm(qs[ms] - c0, axis=1).max()
            rc = np.linalg.norm(qc[mc] - c0, axis=1).max()
            d = abs(rc - rs) * 1000
            devs.append(d)
            if d > worst:
                worst, worst_t = d, t_from + i * step
    if not devs:
        return {"p95_mm": float("inf"), "max_mm": float("inf"), "mean_mm": float("inf"), "worst_t_m": 0.0, "stations": 0}
    d = np.array(devs)
    return {"p95_mm": round(float(np.percentile(d, 95)), 2), "max_mm": round(float(worst), 2), "mean_mm": round(float(d.mean()), 2), "worst_t_m": round(float(worst_t), 3), "stations": len(set(cs) & set(ss))}


def rest_form_problems(results: dict, *, max_p95_mm=6.0, max_mm=12.0) -> list:
    """`results` = {side: arm_rest_form(...)}.  A recoloured legacy tube cannot pass: it differs from the muscular source by more than this."""
    out = []
    if not results:
        return ["no matched-source arm rest-form measurement: arms cannot be called rebuilt anatomy"]
    for side, r in results.items():
        if r["p95_mm"] > max_p95_mm or r["max_mm"] > max_mm:
            out.append(f"arm {side} rest form differs from the matched Meshy source: p95 {r['p95_mm']} mm (limit {max_p95_mm}), max {r['max_mm']} mm (limit {max_mm}) at t {r['worst_t_m']} m")
    return out


#: regions rebuilt from the accepted generated source; each is measured against that source's SURFACE (nearest-vertex distance; the source is ~10x denser than the candidate, so this is a conservative upper bound)
REBUILT_ZONES = {
    "shoulder_L": ((0.12, -1.0, 1.15), (0.45, 1.0, 1.50)), "shoulder_R": ((-0.45, -1.0, 1.15), (-0.12, 1.0, 1.50)),
    "upper_arm_L": ((0.30, -0.2, 0.95), (0.50, 1.0, 1.30)), "upper_arm_R": ((-0.50, -0.2, 0.95), (-0.30, 1.0, 1.30)),
    "neck_base": ((-0.12, -1.0, 1.34), (0.12, 1.0, 1.47)),
    "ankle_L": ((0.08, -1.0, 0.17), (0.25, 1.0, 0.30)), "ankle_R": ((-0.25, -1.0, 0.17), (-0.08, 1.0, 0.30)),
}


def surface_distance(cand_co, src_co, zones=None) -> dict:
    """{zone: {n, median_mm, p90_mm, p99_mm}} distance of the candidate's vertices to the source surface inside each rebuilt zone"""
    zones = zones or REBUILT_ZONES
    C = np.asarray(cand_co, float)
    d, _ = cKDTree(np.asarray(src_co, float)).query(C)
    out = {}
    for name, (lo, hi) in zones.items():
        k = np.all((C >= np.array(lo)) & (C <= np.array(hi)), axis=1)
        out[name] = ({"n": int(k.sum()), "median_mm": round(float(np.median(d[k]) * 1000), 2), "p90_mm": round(float(np.percentile(d[k], 90) * 1000), 2), "p99_mm": round(float(np.percentile(d[k], 99) * 1000), 2)}
                     if k.any() else {"n": 0, "median_mm": None, "p90_mm": None, "p99_mm": None})
    return out


def surface_distance_problems(results: dict, *, max_p90_mm=6.5) -> list:
    out = []
    if not results:
        return ["no rebuilt-region surface-distance measurement against the matched source"]
    for name, r in results.items():
        if not r["n"]:
            out.append(f"rebuilt zone {name}: no vertices measured")
        elif r["p90_mm"] > max_p90_mm:
            out.append(f"rebuilt zone {name} differs from the matched source: p90 {r['p90_mm']} mm (limit {max_p90_mm}), median {r['median_mm']} mm")
    return out


def preservation_problems(base_co, new_co, boxes: dict, margin=0.0) -> tuple[list, dict]:
    """Every vertex of the preserved BASE (e.g. the accepted checkpoint) lying outside all declared repair boxes (grown by `margin`) must exist bit-identical in the NEW mesh.
    `boxes` = {name: (lo, hi)}.  Returns (failures, stats); a repair may not wander outside what it declared."""
    B, N = np.asarray(base_co, float), np.asarray(new_co, float)
    inside = np.zeros(len(B), bool)
    per = {}
    for name, (lo, hi) in boxes.items():
        k = np.all((B >= np.array(lo) - margin) & (B <= np.array(hi) + margin), axis=1)
        per[name] = int(k.sum())
        inside |= k
    out_idx = ~inside
    d, _ = cKDTree(N).query(B[out_idx]) if out_idx.any() else (np.zeros(0), None)
    bad = int((d > 1e-7).sum())
    stats = {"base_vertices": int(len(B)), "outside_declared_boxes": int(out_idx.sum()), "outside_missing_or_moved": bad, "max_outside_distance_mm": round(float(d.max() * 1000), 6) if len(d) else 0.0, "base_vertices_in_box": per}
    fails = [f"{bad} base vertices outside every declared repair box were moved or removed (max {stats['max_outside_distance_mm']} mm)"] if bad else []
    return fails, stats


def _texts(ident) -> list:
    t = []
    for k in ("banner_derived", "label"):
        v = ident.get(k)
        t += list(v) if isinstance(v, list) else ([v] if isinstance(v, str) else [])
    comp = ident.get("composition") or {}
    t += list(comp.get("partial_reasons") or []) + [comp.get("label") or ""]
    return [x for x in t if isinstance(x, str)]


def preview_problems(ident: dict) -> list:
    """For a whole-body BASE-v1 preview identity (tour_mode base_v1).  Empty for any other preview."""
    if ident.get("tour_mode") != "base_v1":
        return []
    out = []
    reg = ident.get("region")
    if not reg:
        out.append("whole-avatar base preview has region=null: declare the whole-avatar region list (head, arms_hands, torso, legs_feet) it covers")
    else:
        names = {r["name"] if isinstance(r, dict) else str(r) for r in reg}
        miss = {"head", "arms_hands", "torso", "legs_feet"} - names
        if miss:
            out.append(f"whole-avatar base preview does not declare regions {sorted(miss)}")
    foreign = sorted(k for k in FOREIGN_BINDING_KEYS if k in ident and ident[k])
    if foreign:
        out.append(f"foreign/stale appearance or runtime bindings on a bare base-body preview ({foreign}): Candidate04 diamond maps and old Unity FBX/prefab hashes are not this body")
    txt = _texts(ident)
    cand = str(ident.get("candidate_name") or "")
    import re
    for t in txt:
        m = re.search(r"BASE-v1 CANDIDATE (\d+)", t)
        if m and cand and f"CANDIDATE {m.group(1)}" not in cand and cand.upper().find("CANDIDATE") >= 0:
            out.append(f"stale candidate name in the banner ({m.group(0)!r}) contradicts this preview's candidate {cand!r}")
            break
    gate = ident.get("clean_gate") or {}
    verdicts = {"PASS": any(("PASS" in t and "REFUSED" not in t and ("GATE" in t or "CENSUS" in t.upper())) for t in txt),
                "REFUSED": any(("REFUSED" in t and ("GATE" in t or "CENSUS" in t.upper())) for t in txt)}
    if verdicts["PASS"] and verdicts["REFUSED"]:
        out.append("contradictory gate claims in one preview: a banner line says REFUSED while another says PASS")
    if gate.get("verdict") == "PASS" and ident.get("gate2_problems"):
        out.append(f"clean-base gate says PASS while the same file still fails the build-order base-body gate ({len(ident['gate2_problems'])} problem(s), e.g. legacy clothing texture still referenced)")
    if gate.get("verdict") == "PASS" and verdicts["REFUSED"]:
        out.append("banner says REFUSED while the bound clean-base gate says PASS")
    if gate.get("verdict") and gate.get("verdict") != "PASS" and verdicts["PASS"]:
        out.append("banner says PASS while the bound clean-base gate did not")
    return out


def visual_defect_problems(records) -> list:
    """`records` = list of {id, region, description, status}.  Any record that is not RESOLVED is an unresolved visual defect; a missing record file proves nothing."""
    if records is None:
        return ["no visual-defect record supplied: visual readiness cannot be established"]
    return [f"unresolved visual defect {r.get('id')!r} ({r.get('region')}): {str(r.get('description'))[:80]}" for r in records if str(r.get("status", "OPEN")).upper() != "RESOLVED"]


def gary_verdict_problems(verdict, candidate_sha256) -> list:
    """Gary's visual verdict must name this exact candidate hash and be an approval; a numeric pass never stands in for it."""
    if not isinstance(verdict, dict) or not verdict:
        return ["no Gary visual verdict bound to this candidate"]
    out = []
    if str(verdict.get("candidate_sha256", "")).lower() != str(candidate_sha256 or "").lower():
        out.append("Gary's verdict is bound to a different candidate hash")
    if str(verdict.get("verdict", "")).upper() not in ("APPROVED", "BASE_APPROVED"):
        out.append(f"Gary's verdict is {verdict.get('verdict')!r}, not an approval")
    if str(verdict.get("by", "")).lower() not in ("gary", "gary barrios"):
        out.append("the verdict was not recorded by Gary")
    return out


def temporary_data_problems(temporary) -> list:
    """Data copied only to keep a rebuild running (nearest-vertex weights, UV and shape-key copies) may not survive a freeze."""
    return [f"temporary data not yet replaced by a proper transfer: {t}" for t in (temporary or [])]


def skin_target_problems(template_linear, target_srgb=TARGET_SKIN_SRGB, max_de=1.0) -> list:
    """The flat skin material must equal the declared target sRGB within `max_de` (the pale template colour is not authority)."""
    if template_linear is None:
        return ["no template skin colour recorded"]
    d = float(np.linalg.norm(srgb2lab(lin2srgb(np.array(template_linear))) - srgb2lab(np.array(target_srgb) / 255.0)))
    return [] if d <= max_de else [f"flat skin colour is {d:.1f} dE from the declared target sRGB {tuple(target_srgb)}"]


def verdicts(material_failures, ring_failures, rest_failures, preview_failures, visual_failures, verdict_failures, temporary_failures) -> dict:
    """every argument is required: an omitted check must never read as a pass"""
    mat_ok = not material_failures and not ring_failures
    technical = mat_ok and not rest_failures and not preview_failures
    ready = technical and not visual_failures and not verdict_failures and not temporary_failures
    return {"material": MATERIAL_CLEAN_PASS if mat_ok else "REFUSED",
            "technical": BASE_CLEAN_TECHNICAL_PASS if technical else "NOT_PASSED",
            "base": BASE_CLEAN_READY if ready else ("BASE_CLEAN_TECHNICAL_PASS_VISUAL_REPAIR_REQUIRED" if technical else "NOT_READY")}
