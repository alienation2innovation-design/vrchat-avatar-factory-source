"""S6-T: run every hard detector on a fitted trousers piece and write one record (docs/r14/evidence/s6/trousers/detectors.json).

    python -m tools.phase.s6t_checks <piece_dir> [--id-dir <dir with <view>_id.png>]

T1 rim census, T2 cuff rings (both legs), T3 tail rim clearance + back-view/all-view exposure (ID renders, rendered separately by tools/phase/s6_exposure_render.py), clearance map (>= 2 mm, none inside),
T4 push cap, T5 garment_source_fidelity.  Every entry carries `pass`; the record's `green` is the AND of all of them.  Read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from tools.phase import s2_garment_derive as D
from tools.phase import s6_detectors as DT
from tools.phase import s6_hybrid as HY
from tools.phase import s6_shell as SH
from tools.phase import s6t_run as T
from tools.phase import trousers_instruments as TI

BODY = "C:/s/z1/lod-z2.npz"
FITTED_Z = TI.FITTED_BAND                                      # upper bound of the fitted-waistband zone; its LOWER bound is derived from the receipt's hybrid law (TI.declared_zones, Sculpt Master ruling 3) and recorded in rec["declared_zones"]


VISUAL_LINEAGE = "lord-z/trousers/f-series"      # the visual-review registry's lineage key for the trousers (contracts/pipeline/visual-observations.jsonl)


def final_fidelity(candidate_path, receipt, *, candidate_bytes=None, in_memory_sources=None):
    """Measure current geometry against the bound edited/fitted retopology target.

    This certifies approximation of that intermediate surface, never preservation
    of the original generation. The original-source witness remains separate.
    A prefit correspondence verdict cannot establish fidelity after local fitting.
    """
    from tools.phase import s6_refit as RF
    from tools.phase import surface_distance as SD

    unmeasured = {"pass": False, "status": "UNMEASURED",
                  "scope": "final geometry to edited fitted source; not original-generation preservation"}
    try:
        binding = receipt["geometry_sources"]["fitted_source"]
        if binding["role"] != "EDITED_FITTED_SOURCE":
            raise ValueError("reference role is not EDITED_FITTED_SOURCE")
        ref_path = Path(binding["path"])
        if not ref_path.is_absolute():
            raise ValueError("fitted-source path must be absolute")
        reference_bytes = ref_path.read_bytes() if in_memory_sources is None else in_memory_sources[ref_path.name]
        if hashlib.sha256(reference_bytes).hexdigest() != binding["sha256"]:
            raise ValueError("fitted-source sha256 does not match its bytes")
        candidate_path = Path(candidate_path).resolve()
        if candidate_bytes is None:
            candidate_bytes = candidate_path.read_bytes()
        meshes = []
        for data in (candidate_bytes, reference_bytes):
            with np.load(io.BytesIO(data), allow_pickle=False) as mesh:
                vertices, faces = mesh["V"].astype(float), mesh["F"]
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                    or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                    or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
                    or faces.min() < 0 or faces.max() >= len(vertices)):
                raise ValueError("candidate or fitted source has invalid geometry arrays")
            meshes.append((vertices, faces))
        measured, _points, _distances = RF.fidelity(*meshes[0], SD.MeshDistance(*meshes[1], per_face=2, exact=True))
        limits = T.S6.FIDELITY
        passed = bool(measured["p95_mm"] <= limits["p95_mm"] and measured["max_mm"] <= limits["max_mm"])
        return {**measured, "pass": passed, "status": "PASS" if passed else "FAIL", "scope": unmeasured["scope"],
                "tolerance_mm": limits["p95_mm"], "max_tolerance_mm": limits["max_mm"],
                "candidate": {"path": str(candidate_path), "sha256": hashlib.sha256(candidate_bytes).hexdigest()},
                "reference": {"path": str(ref_path), "sha256": binding["sha256"], "role": binding["role"]}}
    except (KeyError, OSError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        return {**unmeasured, "problem": "final fidelity not established: " + str(exc)}


def cuffs(V, F, BV, BF, parts, A, cuff_top):
    """T2 on the cuff rim loops (the opening that rings the ankle): every vertex 2-6 mm off the body and the loop closed around all 36 sectors of the ankle."""
    from tools.phase import surface_distance as SD
    W, inv, G = T.weld_map(V, F)
    md = SD.MeshDistance(BV, BF)
    out = {}
    for l in SH.boundary_loops(G):
        c = W[l].mean(0)
        if c[2] >= 0.30:
            continue
        name = "L" if c[0] > 0 else "R"
        p0 = W[l]
        p = np.vstack([p0 + (np.roll(p0, -1, axis=0) - p0) * s for s in np.linspace(0, 1, 12, endpoint=False)])        # the loop's edges, densely
        d = md.distance(p) * 1000.0
        sgn = 1 if name == "L" else -1
        ring = BV[(parts["lower-legs"] | parts["thighs"]) & (BV[:, 0] * sgn > 0.003) & (np.abs(BV[:, 2] - c[2]) < 0.01)]
        axis = 0.5 * (ring[:, :2].min(0) + ring[:, :2].max(0))
        sec = ((np.arctan2(p[:, 1] - axis[1], p[:, 0] - axis[0]) + np.pi) / (2 * np.pi) * DT.NSEC).astype(int) % DT.NSEC
        per = [float(d[sec == s].min()) if (sec == s).any() else None for s in range(DT.NSEC)]
        empty = sum(1 for v in per if v is None)
        worst = max(v for v in per if v is not None) if empty < DT.NSEC else None
        out[name] = {"loop_vertices": int(len(l)), "min_mm": float(d.min()), "p50_mm": float(np.percentile(d, 50)), "max_mm": float(d.max()), "empty_sectors": int(empty), "worst_sector_mm": worst,
                     "pass": bool(empty == 0 and d.min() >= 2.0 and d.max() <= 6.0)}
    return out


def _generated_bytes(path, in_memory_sources):
    """Explicit memory mode never falls back to old generated files on disk."""
    if in_memory_sources is not None:
        return in_memory_sources.get(path.name)
    return path.read_bytes() if path.is_file() else None


def evaluate(d, r, candidate_bytes, sash_npz=None, id_dir=None, derivation_bytes=None, *, in_memory_sources=None, body_npz=None):
    """The final-candidate measurements of the trousers whose bytes are `candidate_bytes` and whose derivation receipt is `r`; `d` holds the source shell and albedo the receipt names.  Pure measurement (no file is written),
    shared by the verb below and by the post-fit replay, which measures a successor IN MEMORY before the attempt that writes it.
    Full replay supplies generated source bytes by filename in in_memory_sources; missing entries stay unmeasured and never fall back to stale disk outputs. The normal disk-backed call is unchanged."""
    d = Path(d)
    candidate_sha256 = hashlib.sha256(candidate_bytes).hexdigest()
    z = np.load(io.BytesIO(candidate_bytes), allow_pickle=False)
    V, F = z["V"].astype(float), z["F"]
    body_npz = body_npz or BODY
    b = np.load(body_npz)
    BV, BF = b["V"].astype(float), b["F"]
    parts = T.body_parts()
    A = T.S6.ANCHORS["trousers"]
    # the census runs on the welded final mesh (the npz carries UV-seam duplicates)
    W, inv, G = T.weld_map(V, F)
    lobed = bool((r.get("registration") or {}).get("lobes_cut"))
    # T6 cut the waist band off, so the tail port (which reaches the band) opens into the waist rim: a lobe-cut trousers has the waist rim (with the tail notch) and the two cuffs
    hybrid = bool((r.get("registration") or {}).get("hybrid"))
    # hybrid fit law: the wall hugs at 3.8 mm, so the tail port is only the faces on the root bulge: a closed hole below the waist rim, not an opening in it (waist rim, tail port, two cuffs)
    census = SH.census(G, expected=3) if lobed else SH.census(G)
    if lobed and hybrid and not census["pass"]:                    # the notch may be open to the rim (3 loops) or a closed hole below it (4 loops); both are simple, pinhole-free rims
        c4 = SH.census(G, expected=4)
        census = c4 if c4["pass"] else census
    rec = {"T1_rim_census": census, "T2_cuff_rings": cuffs(V, F, BV, BF, parts, A, T.PROFILE_PARAMS["cuff_top"]), "clearance_map": DT.clearance_map(V, F, BV, BF),
           "T3_tail_rim": {k: v for k, v in r["fit"].get("tail_rim", {}).items() if k != "loop_index_vertices"}, "T4_push": {"required_push_max_mm": r["fit"]["required_push_max_mm"], "legacy_estimator_mm": r["fit"].get("required_push_max_mm_legacy_estimator"), "estimator": "exact point-to-triangle distance and exact ray-parity sign (the earlier nearest-sample distance with cell-centre sign is carried as legacy_estimator_mm)", "cap_mm": 8.0, "pass": bool(r["fit"]["required_push_max_mm"] <= 8.0)},
           "T5_fidelity": final_fidelity(d / "trousers.npz", r, candidate_bytes=candidate_bytes, in_memory_sources=in_memory_sources), "T5_prefit_stage_record": r.get("correspondence")}
    tail = BV[parts["tail"]]
    tail_xy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]
    dsp = r["fit"].get("displacement")
    rec["T9_cumulative_displacement"] = dsp if dsp else {"pass": False, "problem": "the receipt carries no displacement ledger: cumulative applied displacement across all stages was not measured"}
    # T3 and the new gates are measured on the FINAL bytes (the receipt's stage value clearance_after_mm is carried as information and never gates)
    raw = TI.aligned_raw_source(r)
    sash = None
    if sash_npz and Path(sash_npz).is_file():
        sz = np.load(sash_npz)
        sash = (sz["V"].astype(float), sz["F"])
    gs = TI.gate_set(V, F, BV, BF, parts, A["z_bottom"], receipt=r, raw=raw, sash=sash, exclude_xy=tail_xy)
    rec["T3_tail_rim_stage_record"] = rec["T3_tail_rim"]
    rec["T3_tail_rim"] = gs["T3_tail_rim"]
    rec["T7_fitted_standoff"], rec["T8_outer_envelope"] = gs["T7_fitted_standoff"], gs["T8_outer_envelope"]
    for k in ("T6_waistband_placement", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile", "T14b_billow_depth"):
        rec[k] = gs[k]
    rec["T15_transition_defects"] = gs["T15_transition_defects"]                  # shelf / pinch / ledge of the outline over the whole transition (tools/phase/visual_defects.py)
    rec["intent_binding"] = gs.get("intent_binding")                              # BOUND / UNBOUND / MISMATCH of the receipt's intent echo (the writer cannot define its own acceptance zone)
    # T16: the tail opening is not rougher than the generation's own surface in the same zone; T17: the baked trim keeps the source's coverage (TEXTURE-cause evidence)
    from tools.phase import opening_defects as OD
    from tools.phase import appearance_checks as AC
    srcp = d / "trousers.source.npz"
    source_bytes = _generated_bytes(srcp, in_memory_sources)
    if source_bytes is not None:
        if in_memory_sources is not None:
            binding = r.get("geometry_sources", {}).get("edited_source", {})
            if binding.get("role") != "EDITED_SOURCE" or hashlib.sha256(source_bytes).hexdigest() != binding.get("sha256"):
                raise ValueError("in-memory edited source does not match the receipt")
        sz_ = np.load(io.BytesIO(source_bytes), allow_pickle=False)
        rec["T16_tail_opening"] = OD.tail_port_roughness(V, F, tail_xy, (sz_["V"].astype(float), sz_["F"]))
        alb, salb = d / "trousers_albedo.png", d / "trousers_source_albedo.png"
        albedo, source_albedo = _generated_bytes(alb, in_memory_sources), _generated_bytes(salb, in_memory_sources)
        if albedo is not None and source_albedo is not None and "UV" in z and "UV" in sz_:
            from PIL import Image
            rec["T17_trim_coverage"] = AC.trim_coverage(V, F, z["UV"], np.asarray(Image.open(io.BytesIO(albedo)).convert("RGB")), sz_["V"].astype(float), sz_["F"], sz_["UV"], np.asarray(Image.open(io.BytesIO(source_albedo)).convert("RGB")))
    rec.setdefault("T16_tail_opening", {"pass": False, "status": "UNMEASURED", "problem": "no source shell beside the candidate"})
    rec.setdefault("T17_trim_coverage", {"pass": False, "status": "UNMEASURED", "problem": "no baked albedo / source albedo / UV beside the candidate"})
    rec["landmarks"] = gs["landmarks"]
    rec["declared_zones"] = gs["declared_zones"]                                   # the zone split that decides which cap governs which height (ruling 3); batch_gate refuses a record without it
    rec["billow_table_mm"] = gs["_billow_table"]
    rec["silhouette_ratio_info"] = gs["_ratio_info"]
    rec["silhouette_profile_mm"] = gs["_profile"]
    rec["T5_raw_source_evidence"] = TI.raw_source_evidence(V, F, raw)          # source preservation against the RAW height-aligned source: evidence beside the fit gates, not a gate
    if id_dir:
        from PIL import Image
        idp = Path(id_dir) / "identity.json"
        ident = json.loads(idp.read_text(encoding="utf-8")) if idp.is_file() else None
        sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()
        imgs = {}
        for v in DT.EXPOSURE_VIEWS:
            p = Path(id_dir) / ("%s_id.png" % v)
            if p.is_file():
                imgs[v] = (np.asarray(Image.open(p).convert("RGB")), sha(p))
        es = DT.exposure_set(imgs, ident, candidate_sha256, sha(body_npz))             # AC-2.3: all six views, nonblank, bound to THIS piece
        rec["T3_exposure"] = es["views"]
        rec["T3_exposure_problems"] = es["problems"]
        rec["T3_exposure_pass"] = bool(es["pass"])
    cuff_ok = len(rec["T2_cuff_rings"]) == 2 and all(x["pass"] for x in rec["T2_cuff_rings"].values())
    rec["candidate"] = {"piece": "trousers", "npz_path": str(d / "trousers.npz").replace("\\", "/"), "npz_sha256": candidate_sha256,
                        "derivation_sha256": hashlib.sha256(derivation_bytes if derivation_bytes is not None else (d / "trousers.derivation.json").read_bytes()).hexdigest()}               # the record names the bytes it measured (batch_gate binds it to the registered candidate)
    rec["gates"] = {"T1_rim_census": rec["T1_rim_census"]["pass"], "T2_cuff_rings": bool(cuff_ok), "T3_tail_rim": rec["T3_tail_rim"]["pass"], "T3_exposure": rec.get("T3_exposure_pass", False),
                    "clearance_map": rec["clearance_map"]["pass"], "T4_push_cap": rec["T4_push"]["pass"], "T5_fidelity": rec["T5_fidelity"]["pass"], "T6_waistband_placement": rec["T6_waistband_placement"]["pass"], "T7_fitted_standoff": rec["T7_fitted_standoff"]["pass"], "T8_outer_envelope": rec["T8_outer_envelope"]["pass"],
                    "T9_cumulative_displacement": bool(rec["T9_cumulative_displacement"]["pass"]), "T10_silhouette_excess": rec["T10_silhouette_excess"]["pass"], "T10b_sample_excess": rec["T10b_sample_excess"]["pass"], "T11_profile_slope": rec["T11_profile_slope"]["pass"],
                    "T12_crotch_profile": rec["T12_crotch_profile"]["pass"], "T13_sash_overlap": rec["T13_sash_overlap"]["pass"], "T14_billow_sheet_profile": rec["T14_billow_sheet_profile"]["pass"]}
    # visual review: looked at, on the actual images, for exactly these bytes (tools/phase/visual_review.py).  No record = UNVERIFIED = not green.  A measurement never produces this verdict.
    from tools.phase import visual_review as VR
    vr = VR.status(rec["candidate"]["npz_sha256"], purpose="appearance", lineage=VISUAL_LINEAGE)
    rec["visual_review"] = vr
    rec["gates"].update({"T15_transition_defects": bool(rec["T15_transition_defects"]["pass"]), "T16_tail_opening": bool(rec["T16_tail_opening"]["pass"]), "T17_trim_coverage": bool(rec["T17_trim_coverage"]["pass"]),
                         "visual_review": vr["status"] == "REVIEWED"})
    rec["unmeasured"] = sorted(k for k in rec["gates"] if isinstance(rec.get(k), dict) and rec[k].get("status") == "UNMEASURED")      # an UNMEASURED gate is False above, never a pass
    rec["unmeasured_not_gating"] = {"T14b_billow_depth": rec["T14b_billow_depth"]["problem"]}                   # the sheet has no side view: a green record certifies LATERAL billow only, never front/back extent
    rec["green_scope"] = "excludes front/back extent in the billow zones (UNMEASURED: the B2 sheet has no side view)"
    rec["green"] = bool(all(rec["gates"].values()))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("piece_dir")
    ap.add_argument("--id-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sash-npz", default=None, help="the sash piece (for the T13 coverage overlap); without it T13 is UNMEASURED and the record is not green")
    a = ap.parse_args(argv)
    d = Path(a.piece_dir)
    r = json.loads((d / "trousers.derivation.json").read_text(encoding="utf-8"))
    candidate_bytes = (d / "trousers.npz").read_bytes()
    rec = evaluate(d, r, candidate_bytes, a.sash_npz, a.id_dir)
    out = Path(a.out) if a.out else d / "detectors.json"
    out.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(rec["gates"], indent=1))
    print("T2:", {k: (round(v["min_mm"], 1), round(v["p50_mm"], 1), round(v["max_mm"], 1), v["empty_sectors"]) for k, v in rec["T2_cuff_rings"].items()})
    print("T7 standoff:", {k: rec["T7_fitted_standoff"][k] for k in ("max_mm", "p95_mm", "median_mm", "worst_at", "pass")})
    print("T6 waistband:", {k: rec["T6_waistband_placement"].get(k) for k in ("rim_z_min_m", "intended_m", "floor_m", "shortfall_m", "status")})
    print("T3 final bytes:", {k: rec["T3_tail_rim"].get(k) for k in ("clearance_final_bytes_mm", "stage_clearance_after_mm", "status")})
    for k in ("T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile"):
        print("%s:" % k, {x: rec[k].get(x) for x in ("status", "max_excess_mm", "excess_max_mm", "max_slope", "bridge_z_m", "bridge_floor_m", "heights_over_upper", "heights_under_lower", "worst_over_mm", "worst_under_mm", "overlap_min_m", "problem") if x in rec[k]})
    print("declared zones:", rec["declared_zones"] and rec["declared_zones"]["fitted_waistband"]["z_lo"], rec["declared_zones"] and rec["declared_zones"]["source"])
    print("unmeasured:", rec["unmeasured"])
    print("T8 envelope:", {k: rec["T8_outer_envelope"].get(k) for k in ("outer_max_mm", "thickness_max_mm", "uncovered", "pass")})
    print("T9 displacement:", {k: (v.get("max_net_mm"), v.get("max_path_mm"), v.get("pass")) for k, v in (rec["T9_cumulative_displacement"].get("zones") or {}).items()})
    print("clearance:", {k: rec["clearance_map"][k] for k in ("min_clearance_mm", "samples_inside_body", "samples_under_2mm")})
    return rec


if __name__ == "__main__":
    sys.exit(0 if main()["green"] else 1)                          # AC-2 (FMEA row 35): a detector that FAILS exits non-zero; a caller cannot read exit 0 as a pass
