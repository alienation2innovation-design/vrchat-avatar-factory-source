"""Clothing-ready geometry (long order phases 1, 3, 4): the eight accepted region parts + the two reused hands, welded, smoothed across the joins, with the two one-attempt fixes.

    python -m tools.phase.clothing_geometry --out <dir>

Writes <dir>/asm-v5.npz (V, F, face_part, part_names) and <dir>/asm-v5-geometry.json (every number).  No Blender here; the UV/bake/board stage is tools/phase/asm_v5_build.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import assembly_join as AJ, c5_derive as D, neck_region as N, ring_clean as RC, self_intersection as SI  # noqa: E402
from tools.c007_rev7_gates import master_source  # noqa: E402
from tools.phase import hands_fit as HF, smooth_joins as SJ  # noqa: E402

B = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1")
PARTS = {"torso": ("torso-back-pelvis", "v2-c007-blend"), "neck-shoulders": ("neck-shoulders", "v1-ns10"), "head": ("head-face-ears", "v1-head-face-ears5"),
         "upper-arms": ("upper-arms-elbows", "v1-upper-arms-elbows5"), "forearms": ("forearms-wrists", "v1-forearms-wrists6"), "thighs": ("thighs-knees", "v1-thighs-knees9"),
         "lower-legs": ("lower-legs-ankles-feet", "v1-lower-legs-ankles-feet7"), "tail": ("tail", "v1-tail7")}
HANDS = {"left": B.parent / "lord-z-replay-r1" / "hands-20260927T102415Z" / "h3_rest_form_left" / "rest-form.blend", "right": B.parent / "lord-z-replay-r1" / "hands-20260927T102415Z" / "h3_rest_form_right" / "rest-form.blend"}


def load_part(region, it):
    z = np.load(B / region / "jobs" / it / "delivered.npz")
    return z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)


def ring_stats(V, F, ring):
    """Largest edge ratio among faces touching the ring and tiny faces among them."""
    s = np.zeros(len(V), bool)
    s[np.asarray(ring, np.int64)] = True
    fs = F[s[F].any(axis=1)]
    tri = V[fs]
    ln = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return {"ratio_max": float((ln.max(1) / np.maximum(ln.min(1), 1e-12)).max()), "tiny_faces": int((area < 1e-7).sum()), "faces": int(len(fs))}


def wrist_ring(V, F, side):
    sgn = 1 if side == "left" else -1
    for lp in N.boundary_loops(F):
        c = V[np.asarray(lp)].mean(axis=0)
        if np.sign(c[0]) == sgn and abs(c[0]) > 0.45:
            return [int(x) for x in lp]
    raise RuntimeError("no wrist ring")


def run(out: Path, *, flip=False, refine_muzzle=False, hands_by_images=False, eye_apertures=False, eyes_by_images=False, source_defects=None, hands_v2=False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rep = {"parts": {k: {"region": r, "iteration": i} for k, (r, i) in PARTS.items()}}
    parts = {k: load_part(r, i) for k, (r, i) in PARTS.items()}
    # ---- face-dot order F3: the muzzle patch of the head is refined (conforming split) and the new vertices are projected onto the registered source -----------------------------------------------------
    if refine_muzzle:
        from factory.avatar import feature_rows as FR, patch_refine as PRF
        hv0, hf0 = parts["head"]
        src = np.load(B / "head-face-ears" / "jobs" / PARTS["head"][1] / "build" / f"source-region-{PARTS['head'][1]}.npz")
        sv, sf = src["V"].astype(float), src["F"].reshape(-1, 3).astype(np.int64)
        ss_h = D.SourceSurface(sv, sf)

        def inbox(X):
            return (np.abs(X[:, 0]) < 0.05) & (X[:, 1] < -0.10) & (X[:, 2] > 1.49) & (X[:, 2] < 1.60)

        def patch_of(Vx, Fx):
            m = inbox(Vx)[Fx].all(axis=1)
            f = Fx[m]
            u = np.unique(f)
            rm = -np.ones(len(Vx), np.int64)
            rm[u] = np.arange(len(u))
            return Vx[u], rm[f]
        fm0 = inbox(hv0)[hf0].all(axis=1)
        chord0 = PRF.patch_chordal_deviation(hv0, hf0, fm0, ss_h)
        sp_v, sp_f = patch_of(sv, sf)
        rough0 = FR.roughness_row(*patch_of(hv0, hf0), sp_v, sp_f, margin_m=0.003)
        whole0 = FR.roughness_row(hv0, hf0, sv, sf)
        hv1, hf1, rr = PRF.refine_patch(hv0, hf0, fm0, ss_h)
        fm1 = inbox(hv1)[hf1].all(axis=1)
        chord1 = PRF.patch_chordal_deviation(hv1, hf1, fm1, ss_h)
        rough1 = FR.roughness_row(*patch_of(hv1, hf1), sp_v, sp_f, margin_m=0.003)
        whole1 = FR.roughness_row(hv1, hf1, sv, sf)
        assert len(N.boundary_loops(hf1)) == len(N.boundary_loops(hf0))
        parts["head"] = (hv1, hf1)
        rep["muzzle_refine"] = {"patch_box": "|x|<0.05, y<-0.10, 1.49<z<1.60 m", "refine": rr, "tris_before_after": [int(len(hf0)), int(len(hf1))], "head_budget_window": [10918, 19107],
                                "chordal_deviation_mm": {"before": chord0, "after": chord1},
                                "roughness_patch": {"before_p95": rough0["p95_ratio"], "after_p95": rough1["p95_ratio"], "limit": FR.ROUGHNESS_P95_LIMIT},
                                "roughness_whole_head": {"before_p95": whole0["p95_ratio"], "after_p95": whole1["p95_ratio"]}}
    # ---- Meshy-images order R2/R3: confirmed source_defects (a bump in the mesh the design images do not have) are flattened on the candidate; the patch is logged as a deviation-gate exclusion -------------------------------------
    if source_defects:
        from factory.avatar import source_defect as SDF
        sd = json.loads(Path(source_defects).read_text("utf-8"))
        applied, exclusions = [], []
        regmap = {"head-face-ears": "head", "neck-shoulders": "neck-shoulders", "upper-arms-elbows": "upper-arms", "forearms-wrists": "forearms", "thighs-knees": "thighs", "lower-legs-ankles-feet": "lower-legs", "tail": "tail", "torso-back-pelvis": "torso"}
        for grp in SDF.group_flags(sd["confirmed"]):
            region = regmap[grp["rows"][0]["region"]]
            pv, pf = parts[region]
            nv, frep = SDF.fair_patch(pv, pf, grp["centre"], 0.007)
            parts[region] = (nv, pf)
            applied.append({"ids": [r["id"] for r in grp["rows"]], "region": grp["rows"][0]["region"], "views": sorted({r["view"] for r in grp["rows"]}), "heights_mm": [r["height_mm"] for r in grp["rows"]], "applied": True, "fair": frep,
                            "centre_m": grp["centre"], "judge_a_says": [r["judge_a_says"] for r in grp["rows"]]})
            exclusions.append({"ids": [r["id"] for r in grp["rows"]], "region": grp["rows"][0]["region"], "centre_m": grp["centre"], "radius_mm": 10.0, "evidence": [r["panel"] for r in grp["rows"]]})
        rep["source_defect_corrections"] = {"confirmed_in_list": len(sd["confirmed"]), "applied": applied, "deviation_gate_exclusions": exclusions}
    # ---- Meshy-images order: eye apertures authored from the design images ------------------------------------------------------------------------------------------------------------------
    if eye_apertures:
        from factory.avatar import eye_aperture as EA
        hv0, hf0 = parts["head"]
        polys = EA.aperture_polygons()
        face_out = out / "face"
        face_out.mkdir(parents=True, exist_ok=True)
        eyes_rep = {}
        hv, hf = hv0, hf0
        _src = np.load(B / "head-face-ears" / "jobs" / PARTS["head"][1] / "build" / f"source-region-{PARTS['head'][1]}.npz")
        ss_h_eye = D.SourceSurface(_src["V"].astype(float), _src["F"].reshape(-1, 3).astype(np.int64))
        for side, fname in (("left", "LeftEye"), ("right", "RightEye")):
            ap_ = polys[side]
            ev = np.load(B / "clothing-ready" / "face" / f"{fname}.npz")
            cy = float(ev["V"].mean(axis=0)[1])
            target = np.array([ap_["centre"][0], cy, ap_["centre"][1]])
            hp_, fp_, lrep = EA.lid_prepare(hv, hf, ss_h_eye, ap_["polygon"])
            y_lid = EA.lid_surface_y(hp_, fp_, ap_["polygon"])
            Y, erep = EA.place_eye(ev["V"], ap_["polygon"], y_lid, hp_, fp_)
            erep["lid_surface_y_m"] = y_lid
            radius = erep["radius_mm"] / 1000.0
            hv, hf, crep = EA.cut_and_close(hp_, fp_, ap_["polygon"], np.asarray(erep["centre"]), radius)
            crep["lid_prepare"] = lrep
            np.savez(face_out / f"{fname}.npz", V=Y, F=ev["F"])
            eyes_rep[side] = {"aperture_centre_xz_m": [float(ap_["centre"][0]), float(ap_["centre"][1])], "aperture_mm": [ap_["width_mm"], ap_["height_mm"]], "eye": erep, "cut": crep, "eye_moved_mm": float(np.linalg.norm(Y.mean(axis=0) - ev["V"].mean(axis=0)) * 1000)}
        for nm in ("Beeruz_TeethUpper", "Beeruz_TeethLower", "Beeruz_Tongue"):
            z_ = np.load(B / "clothing-ready" / "face" / f"{nm}.npz")
            np.savez(face_out / f"{nm}.npz", V=z_["V"], F=z_["F"])
        assert len(N.boundary_loops(hf)) == len(N.boundary_loops(hf0))
        parts["head"] = (hv, hf)
        rep["eye_apertures"] = eyes_rep
    # ---- Meshy-images order: eyeballs at the design's eye positions, inside the closed lids (no aperture is cut; see rep['eye_aperture_attempt'] in the evidence) --------------------------------------------
    if eyes_by_images and not eye_apertures:
        from factory.avatar import eye_aperture as EA
        hv0, hf0 = parts["head"]
        polys = EA.aperture_polygons()
        face_out = out / "face"
        face_out.mkdir(parents=True, exist_ok=True)
        eyes_rep = {}
        for side, fname in (("left", "LeftEye"), ("right", "RightEye")):
            ap_ = polys[side]
            ev = np.load(B / "clothing-ready" / "face" / f"{fname}.npz")
            c = ap_["centre"]
            tiny = np.array([[c[0] - 1e-4, c[1] - 1e-4], [c[0] + 1e-4, c[1] - 1e-4], [c[0], c[1] + 1e-4]])       # nothing is exempt: the skin is not cut
            y_lid = EA.lid_surface_y(hv0, hf0, ap_["polygon"])
            Y, erep = EA.place_eye(ev["V"], tiny, y_lid, hv0, hf0)
            np.savez(face_out / f"{fname}.npz", V=Y, F=ev["F"])
            eyes_rep[side] = {"design_eye_centre_xz_m": [float(c[0]), float(c[1])], "design_opening_mm": [ap_["width_mm"], ap_["height_mm"]], "eye": erep, "moved_mm": float(np.linalg.norm(Y.mean(axis=0) - ev["V"].mean(axis=0)) * 1000)}
        for nm in ("Beeruz_TeethUpper", "Beeruz_TeethLower", "Beeruz_Tongue"):
            z_ = np.load(B / "clothing-ready" / "face" / f"{nm}.npz")
            np.savez(face_out / f"{nm}.npz", V=z_["V"], F=z_["F"])
        rep["eyes_by_images"] = eyes_rep
    # ---- Phase 4b (one attempt): the right wrist ring of the forearms resampled at the density rule -----------------------------------------------------------------------------------
    fv, ff = parts["forearms"]
    ring_r = wrist_ring(fv, ff, "right")
    before = ring_stats(fv, ff, ring_r)
    h_target = float(np.median(np.linalg.norm(fv[ff[:, 0]] - fv[ff[:, 1]], axis=1)))
    try:
        rs = RC.resample_ring(fv, ff, ring_r, spacing_m=0.7 * h_target, rows=2)
        after = ring_stats(rs["vertices"], rs["faces"], rs["ring"])
        keep = after["ratio_max"] < before["ratio_max"] and after["tiny_faces"] <= before["tiny_faces"] and len(N.boundary_loops(rs["faces"])) == len(N.boundary_loops(ff))
        rep["fix_right_forearm_ring"] = {"before": before, "after": after, "kept": bool(keep), "ring_vertices": [len(ring_r), len(rs["ring"])], "resample": rs["report"]["edge_mm_after"]}
        if keep:
            parts["forearms"] = (rs["vertices"], rs["faces"])
    except Exception as exc:                                           # noqa: BLE001
        rep["fix_right_forearm_ring"] = {"before": before, "kept": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    # ---- Phase 1: the reused hands -----------------------------------------------------------------------------------------------------------------------------------------------
    fv, ff = parts["forearms"]
    near = lambda c: fv[np.argsort(np.linalg.norm(fv - c, axis=1))[-200:]].mean(axis=0)            # noqa: E731  (forearm side reference point for the ring normal)
    hands_rep = {}
    for side in ("left", "right"):
        ring = wrist_ring(fv, ff, side)
        h = np.load(B / "clothing-ready" / "hands-src" / f"HAND_REST_{side.capitalize()}.npz")
        fwd = (int(ring[0]), int(ring[1])) in {(int(f[k]), int(f[(k + 1) % 3])) for f in ff for k in range(3)}
        if hands_v2:
            design = json.loads((REPO / "tools/phase/design_hand_table.json").read_text("utf-8"))[side]
            target = (json.loads((REPO / "tools/phase/design_hand_table.json").read_text("utf-8")).get("f0_hand_length", {}).get("chosen_mm") or design["L_hand_mm"]) / 1000.0
            fore_pts = fv[ring]
            probe = HF.fit_hand_v2(h["W"], h["F"].astype(np.int64), fore_pts, near(fore_pts.mean(axis=0)), fore_forward=fwd, tip_target_m=target, flip=flip, gap_m=0.0)
            # wrist fuse: the forearm's last 35 mm tapers toward the radius the hand arrives with, so the arm runs into the palm without a collar
            fv2, trep = HF.taper_forearm(fv, ff, ring, near(fore_pts.mean(axis=0)), probe["cut_ring_radius_mm"] / 1000.0)
            parts["forearms"] = (fv2, ff)
            fv = fv2
            fore_pts = fv[ring]
            r = None
            for gap in (0.0, 0.004, 0.008):
                r = HF.fit_hand_v2(h["W"], h["F"].astype(np.int64), fore_pts, near(fore_pts.mean(axis=0)), fore_forward=fwd, tip_target_m=target, flip=flip, gap_m=gap)
                if SI.census(r["V"], r["F"])["crossing_pairs"] == 0:
                    break
            r["gap_m"] = gap
            parts[f"hand-{side}"] = (r["V"], r["F"])
            hands_rep[side] = {k: v for k, v in r.items() if k not in ("V", "F", "rotation", "forearm_ring_ids")} | {"design": design, "source": str(HANDS[side]), "forearm_taper": trep}
            continue
        fore_pts = fv[ring]
        ref_pt = near(fore_pts.mean(axis=0))
        wrist_c = fore_pts.mean(axis=0)
        extra, hand_ratio = 1.0, None
        if hands_by_images:
            from factory.avatar import reference_images as RI
            if "_hand_ratio" not in rep:
                rep["_hand_ratio"] = RI.hand_to_forearm_ratio()
            target_ratio = rep["_hand_ratio"]["ratio_mean"]
            same = fv[np.sign(fv[:, 0]) == np.sign(wrist_c[0])]
            elbow_c = same[np.argsort(np.linalg.norm(same - wrist_c, axis=1))[-300:]].mean(axis=0)
            forearm_len = float(np.linalg.norm(wrist_c - elbow_c))
            probe = HF.fit_hand(h["W"], h["F"].astype(np.int64), fore_pts, ref_pt, fore_forward=fwd, flip=flip, gap_m=0.008)
            tip = float(np.linalg.norm(probe["V"] - wrist_c, axis=1).max())
            extra = float(target_ratio * forearm_len / tip)
            hand_ratio = {"target_ratio_from_images": target_ratio, "forearm_length_mm": forearm_len * 1000, "hand_tip_mm_before": tip * 1000, "extra_scale": extra, "hand_tip_mm_target": target_ratio * forearm_len * 1000}
        r = None
        for gap in (0.008, 0.012, 0.016, 0.022, 0.03, 0.04):                 # the smallest wrist gap whose hand + strip has no self-crossing
            r = HF.fit_hand(h["W"], h["F"].astype(np.int64), fore_pts, ref_pt, fore_forward=fwd, flip=flip, gap_m=gap, extra_scale=extra)
            if SI.census(r["V"], r["F"])["crossing_pairs"] == 0:
                break
        r["gap_m"] = gap
        if hand_ratio:
            hand_ratio["hand_tip_mm_after"] = float(np.linalg.norm(r["V"] - wrist_c, axis=1).max() * 1000)
            r["hand_ratio"] = hand_ratio
        parts[f"hand-{side}"] = (r["V"], r["F"])
        hands_rep[side] = {k: r[k] for k in ("scale", "ring_radius_mm", "cyclic_shift", "shift_cost_mm2", "hand_ring_vertices_before_after", "place")} | {"source": str(HANDS[side]), "hand_triangles_before_strip": int(len(h["F"])), "strip_reversed": r["strip_reversed"], "hand_reversed": r["hand_reversed"], "gap_mm": r["gap_m"] * 1e3, "pairs": r["pairs"], "hand_ratio": r.get("hand_ratio")}
    rep["hands"] = hands_rep
    asm = AJ.assemble(parts)
    # the strips and the hands must be wound like the body; flip a hand part wholesale if its faces disagree with the forearm at the ring
    rows = AJ.join_rows(asm, declared_open={})
    rep["weld"] = asm["weld_report"]
    rep["open_boundary_loops"] = len(N.boundary_loops(asm["faces"]))
    rep["non_manifold_edges"] = rows["manifold_edges_over_2"]
    rep["joins_raw"] = {k: {x: y for x, y in v.items() if x != "vertex_ids"} for k, v in rows["joins"].items()}
    si0 = SI.census(asm["vertices"], asm["faces"])
    rep["self_intersection_raw"] = {k: v for k, v in si0.items() if k != "hits"}
    # ---- Phase 3: one smoothing pass across every join -------------------------------------------------------------------------------------------------------------------------------
    mv, mf = master_source()
    ss = D.SourceSurface(np.asarray(mv, float), np.asarray(mf, np.int64).reshape(-1, 3))
    sm = SJ.smooth_joins(asm, ss)
    asm2 = sm["asm"]
    rep["smoothing"] = sm["report"]
    np.savez(out / "asm-v5-raw.npz", V=asm["vertices"], F=asm["faces"], face_part=asm["face_part"], part_names=np.asarray([str(n) for n in asm["part_names"]]))
    np.savez(out / "asm-v5-smoothed.npz", V=asm2["vertices"], F=asm2["faces"], face_part=asm2["face_part"], part_names=np.asarray([str(n) for n in asm2["part_names"]]))
    # ---- Phase 4a (one attempt): tail-root fillet = a wider, longer relaxation of the torso|tail band only -----------------------------------------------------------------------------------
    rows2 = AJ.join_rows(asm2, declared_open={})
    tj = next(k for k in rows2["joins"] if set(k.split("|")) == {"torso", "tail"})
    before_t = {x: rows2["joins"][tj][x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}
    Vf, Ff = np.asarray(asm2["vertices"], float), np.asarray(asm2["faces"], np.int64)
    nb = SJ._adjacency(Ff, len(Vf))
    fixed = np.zeros(len(Vf), bool)
    for lp in N.boundary_loops(Ff):
        fixed[np.asarray(lp, np.int64)] = True
    band = SJ.band_vertices(Ff, nb, rows2["joins"][tj]["vertex_ids"], 12)
    Vt = SJ.relax(Vf, Ff, nb, band, fixed, None, iterations=40, lam=0.5)
    cand = {**asm2, "vertices": Vt}
    rt = AJ.join_rows(cand, declared_open={})["joins"][tj]
    after_t = {x: rt[x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}
    keep_t = after_t["dihedral_p95_deg"] < before_t["dihedral_p95_deg"] and after_t["dihedral_max_deg"] <= before_t["dihedral_max_deg"] + 5.0 and after_t["ring_face_ratio_max"] <= before_t["ring_face_ratio_max"] * 1.05
    # a fillet must not push other joins backwards
    if keep_t:
        others_before = {k: (v["dihedral_p95_deg"], v["dihedral_max_deg"]) for k, v in rows2["joins"].items() if k != tj}
        others_after = AJ.join_rows(cand, declared_open={})["joins"]
        if any(others_after[k]["dihedral_p95_deg"] > others_before[k][0] + 0.5 for k in others_before):
            keep_t = False
    rep["fix_tail_fillet"] = {"join": tj, "before": before_t, "after": after_t, "kept": bool(keep_t), "band_rows": 12, "iterations": 40, "method": "tangential relaxation of a 12-row band; nothing authored off the surface"}
    if keep_t:
        asm2 = cand
    final = AJ.join_rows(asm2, declared_open={})
    rep["joins_final"] = {k: {x: y for x, y in v.items() if x != "vertex_ids"} for k, v in final["joins"].items()}
    rep["boundary_edges_final"] = final["boundary_edges"]
    rep["non_manifold_edges_final"] = final["manifold_edges_over_2"]
    si = SI.census(asm2["vertices"], asm2["faces"])
    rep["self_intersection_final"] = {k: v for k, v in si.items() if k != "hits"}
    names = [str(n) for n in asm2["part_names"]]
    rep["part_names"] = names
    np.savez(out / "asm-v5.npz", V=asm2["vertices"], F=asm2["faces"], face_part=asm2["face_part"], part_names=np.asarray(names))
    (out / "asm-v5-geometry.json").write_text(json.dumps(rep, indent=1, default=float), "utf-8")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip-hands", action="store_true")
    ap.add_argument("--hands-by-images", action="store_true", help="Meshy-images order: hand size from the design images hand/forearm proportion")
    ap.add_argument("--hands-v2", action="store_true")
    ap.add_argument("--eye-apertures", action="store_true")
    ap.add_argument("--eyes-by-images", action="store_true")
    ap.add_argument("--source-defects", default=None)
    ap.add_argument("--refine-muzzle", action="store_true", help="face-dot order F3")
    a = ap.parse_args(argv)
    rep = run(Path(a.out), flip=a.flip_hands, refine_muzzle=a.refine_muzzle, hands_by_images=a.hands_by_images, eye_apertures=a.eye_apertures, eyes_by_images=a.eyes_by_images, source_defects=a.source_defects, hands_v2=a.hands_v2)
    print(json.dumps({k: rep[k] for k in ("weld", "open_boundary_loops", "non_manifold_edges", "self_intersection_raw", "self_intersection_final", "boundary_edges_final", "non_manifold_edges_final")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
