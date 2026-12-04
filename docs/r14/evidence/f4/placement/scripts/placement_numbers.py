"""Numbers behind placement-reconciliation.md: (1) what the three crotch fractions measure, (2) the pack-fitted black band in the body landmark frame, (3) the rim interval that hides under it.

Run from the repo root:  python -I docs/r14/evidence/f4/placement/scripts/placement_numbers.py OUT.json GEN_NPZ
GEN_NPZ is the raw generation (V, F) written by docs/r14/evidence/f4/sash-hem-circumference/scripts/gen_load.py (vault model.glb sha256 976064607a3cbf96...).
Everything is deterministic; the slice topology uses the triangle-plane intersection of the actual faces, rasterised at 4 mm of generation units.
"""
import json
import sys
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, ".")
from tools.phase import s6t_landmarks as L           # noqa: E402

Z_CUFF, Z_CROTCH, Z_NAVEL = 0.165, 0.8318349719047546, 1.058
LEG = Z_CROTCH - Z_CUFF
# pack views: (file, scale to the 784-px front grid, band readings) -- rows read on the original images, see placement_board.py
K = 1.469
CUFF_ROW, NAVEL_ROW = 995.0, 417.0
PPM = (CUFF_ROW - NAVEL_ROW) / (Z_NAVEL - Z_CUFF)     # 647 px per m on the 784-px grid (cuff-to-navel scale; total-height scale would be 586 and would put the navel 0.16 m high)
READ = {
    "front": {"scale": 1.0, "top": {"hip_L": 431, "front_dip": 439, "hip_R": 429}, "hem": {"hip_R": 476}},
    "back": {"scale": K, "top": {"back_L": 613, "back_c": 617, "back_R": 614}, "hem": {"back_L": 694, "back_c": 690, "back_R": 679}},
    "side": {"scale": K, "top": {"front": 635}, "hem": {"back": 701}},   # the A_left back column (620) is crossed by the forearm: its skin-to-black row is the arm, not the band top, so it is not read
}


def z_of(row, scale):
    return Z_CUFF + (CUFF_ROW * scale - row) / (PPM * scale)


def slice_components(V, F, f_list, g=0.004, closing=1, min_cells=200):
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    H = zmax - zmin
    Z = V[F][:, :, 2]
    fz0, fz1 = Z.min(1), Z.max(1)
    x0, y0 = V[:, 0].min() - 0.02, V[:, 1].min() - 0.02
    nx, ny = int((V[:, 0].max() - x0) / g) + 4, int((V[:, 1].max() - y0) / g) + 4
    out = []
    for f in f_list:
        z = zmin + f * H
        idx = np.where((fz0 < z) & (fz1 > z))[0]
        T = V[F[idx]]
        ids, pts = [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            pa, pb = T[:, a], T[:, b]
            c = ((pa[:, 2] - z) * (pb[:, 2] - z)) < 0
            t = (z - pa[c, 2]) / (pb[c, 2] - pa[c, 2])
            ids.append(idx[c])
            pts.append(pa[c] + t[:, None] * (pb[c] - pa[c]))
        ids, pts = np.concatenate(ids), np.concatenate(pts)
        o = np.argsort(ids, kind="stable")
        ids, pts = ids[o], pts[o]
        first = np.r_[True, ids[1:] != ids[:-1]]
        ok = np.where(first)[0]
        ok = ok[(ok + 1 < len(ids)) & (ids[np.minimum(ok + 1, len(ids) - 1)] == ids[ok])]
        p, q = pts[ok], pts[ok + 1]
        n = np.maximum(2, (np.linalg.norm((q - p)[:, :2], axis=1) / g).astype(int) + 2)
        G = np.zeros((nx, ny), bool)
        for k in range(int(n.max())):
            m = n > k
            w = k / np.maximum(n[m] - 1, 1)
            pp = p[m] + (q[m] - p[m]) * w[:, None]
            G[((pp[:, 0] - x0) / g).astype(int), ((pp[:, 1] - y0) / g).astype(int)] = True
        Gf = ndi.binary_fill_holes(ndi.binary_closing(G, iterations=closing)) if closing else ndi.binary_fill_holes(G)
        lab, nc = ndi.label(Gf)
        sz = np.array(ndi.sum(Gf, lab, range(1, nc + 1))) if nc else np.array([])
        out.append((float(f), sorted([int(s) for s in sz if s >= min_cells], reverse=True)))
    return out, float(zmin), float(zmax)


def main(out, gen_npz):
    g = np.load(gen_npz)
    V, F = g["V"], g["F"]
    H = float(V[:, 2].max() - V[:, 2].min())
    # (1) leg-merge height of the generation as a fraction of its total vertical extent, at two closing strengths (4 mm gen units = about 2 mm on the body)
    fr = [round(x, 3) for x in np.arange(0.52, 0.60, 0.005)]
    merge = {}
    for cl in (1, 2):
        res, zmin, zmax = slice_components(V, F, fr, closing=cl)
        first = next((f for f, big in res if len(big) == 1 and f >= 0.52), None)
        merge[str(cl)] = {"first_single_component_fraction": first, "series": res}
    # lowest midline vertex (any cloth) and the first height with >= 400 midline vertices per 1.25 percent of H
    mid = np.abs(V[:, 0]) < 0.02
    zs = V[mid, 2]
    lowest_midline = float((zs.min() - V[:, 2].min()) / H)
    h, edges = np.histogram(zs, np.linspace(V[:, 2].min(), V[:, 2].max(), 81))
    dense = float((edges[int(np.argmax(h >= 400))] - V[:, 2].min()) / H)
    sheet = json.load(open("contracts/pipeline/b2-sheet-profile.json"))
    slit = sheet["crotch"]["closure_R_range"]
    fractions = {
        "0.667": {"what": "a REGISTRATION DEFINITION: B2 sheet units are cuff-bottom = 0, 'body crotch' = 1.00 BY DEFINITION, sash top = 1.50 (the knot top row 34); 1.00/1.50 = 0.667. Never measured on the generation; "
                          "the check quoted for it (generation crotch lands 0.829 against the body's 0.832) is the registration's own constraint.",
                  "denominator": "cuff bottom to sash top (sheet) / to generation top (code)", "value": 0.667},
        "0.733": {"what": "the SHEET's visible inseam slit closing in the two frontal drawings (last row where the slit between the legs is >= 3 px wide in both views): R %.4f front / %.4f back, "
                          "divided by 1.50. A 2-D silhouette event under the drawn drape and flaps, in the sheet's own (stylised) vertical scale; not a 3-D fork, not a body landmark." % (slit[0], slit[1]),
                  "denominator": "cuff bottom to sash top (sheet)", "value": round(float(np.mean(slit)) / 1.5, 3), "range": [round(slit[0] / 1.5, 3), round(slit[1] / 1.5, 3)]},
        "0.577": {"what": "the GENERATION's own leg-merge height: the lowest height at which the two leg cross-sections of the raw mesh (triangle-plane slices, filled, 4 mm of generation units) become ONE component. "
                          "It is the fork of the draped GARMENT (the harem sag), measured on the generation output, as a fraction of the generation's total vertical extent (lowest vertex to the knot/tail top).",
                  "denominator": "lowest generation vertex to highest generation vertex", "value": merge["1"]["first_single_component_fraction"],
                  "closing_sensitivity": {"light (1 px)": merge["1"]["first_single_component_fraction"], "heavy (2 px)": merge["2"]["first_single_component_fraction"]},
                  "other_midline_readings": {"lowest single midline vertex": round(lowest_midline, 3), "midline cloth becomes dense (>=400 vertices per bin)": round(dense, 3)}},
    }
    # where each lands in the body frame under the writer's f4 map
    pw = L.piecewise_registration(Z_CUFF, 1.02, H, Z_CROTCH, 1.1647525815663486, crotch_frac=0.667)
    zf = lambda f: float(np.interp(f * H, pw["u"], pw["z"]))
    fractions["0.577"]["registered_z_under_f4_map"] = round(zf(fractions["0.577"]["value"]), 4)
    fractions["0.577"]["below_body_crotch_mm_under_f4_map"] = round((Z_CROTCH - zf(fractions["0.577"]["value"])) * 1000, 1)
    # the two anchors of Ruling 1 together: fork -> body crotch AND top -> navel-0.04 force an upper/lower vertical scale ratio
    squash = {}
    for ztop in (1.018, 1.058, 1.1648):
        p2 = L.piecewise_registration(Z_CUFF, 1.02, H, Z_CROTCH, ztop, crotch_frac=fractions["0.577"]["value"])
        squash[str(ztop)] = {"k_below_crotch": round(p2["k"], 3), "t_above_crotch": round(p2["t"], 3), "ratio_t_over_k": round(p2["t"] / p2["k"], 3)}
    # (2) the pack band in the body landmark frame
    band = {}
    for view, d in READ.items():
        s = d["scale"]
        band[view] = {"top_z": {k: round(z_of(v, s), 4) for k, v in d["top"].items()}, "hem_z": {k: round(z_of(v, s), 4) for k, v in d["hem"].items()}}
    tops = [v for d in band.values() for v in d["top_z"].values()]
    hems = [v for view, d in band.items() for k, v in d["hem_z"].items()]
    fb = {"scale_px_per_m_784_grid": round(PPM, 1), "reading_error_px": 5, "scale_uncertainty_rel": 0.05, "navel_uncertainty_m": 0.01,
          "top_min": min(tops), "top_max": max(tops), "hem_min": min(hems), "hem_max": max(hems),
          "front_dip_top": band["front"]["top_z"]["front_dip"], "back_top_mean": round(float(np.mean(list(band["back"]["top_z"].values()))), 4),
          "hem_back_mean": round(float(np.mean(list(band["back"]["hem_z"].values()))), 4), "hem_front_hipR": band["front"]["hem_z"]["hip_R"]}
    # (3) planar rim interval that hides under the pack band: rim >= hem_max + 20 mm ; rim <= top_min - 10 mm (no trouser fabric above the black band)
    lo = fb["hem_max"] + 0.020
    hi = fb["top_min"] - 0.010
    rim = {"lower_bound": round(lo, 4), "upper_bound": round(hi, 4), "width_mm": round((hi - lo) * 1000, 1), "midpoint": round((lo + hi) / 2, 4),
           "midpoint_vs_navel_mm": round(((lo + hi) / 2 - Z_NAVEL) * 1000, 1), "D_rim": 0.897, "f4_rim": 1.0655588623523712,
           "f4_rim_above_band_top_min_mm": round((1.0655588623523712 - fb["top_min"]) * 1000, 1), "D_bare_below_band_hem_mm": round((fb["hem_max"] - 0.897) * 1000, 1)}
    json.dump({"fractions": fractions, "ruling1_squash_if_fork_to_body_crotch": squash, "pack_band": band, "pack_band_summary": fb, "rim_interval": rim, "generation_extent": {"zmin": float(V[:, 2].min()), "zmax": float(V[:, 2].max()), "H": H}},
              open(out, "w", newline="
"), indent=1)
    print(json.dumps({"fractions": {k: {kk: vv for kk, vv in v.items() if kk != "what"} for k, v in fractions.items()}, "squash": squash, "band": fb, "rim": rim}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
