"""S6 ring-piece detectors (the sash wrap, the front banner): one record per piece, read-only.

    python -m tools.phase.s6_ring_checks <piece_dir> <piece> [--over <npz> ...] [--out detectors.json]

Gates (each carries `pass`; `green` is their AND):
  R1 rim census        the sash has exactly its tail port (1 loop), the banner is a closed solid (0 loops); simple loops, no non-manifold edge (measured on the WELDED final mesh)
  R2 body clearance    exact distance to the ship body >= 2 mm over vertices and face samples, 0 inside
  R3 layer clearance   exact distance to every layer it lies over (the trousers, and for the banner the sash) >= 2 mm, measured beside the layer (not past its edge)
  R4 tail rim          (sash) the tail-port loop sits 2.0-3.5 mm off the body all round
  R5 push cap          the clearance repair after the profile fit stayed inside the 8 mm cap
  R6 fidelity          garment_source_fidelity p95 <= 1.5 mm and max <= 4 mm, exact distance, measured before the local fit
  R8 fitted standoff  (sash) every body sample under the wrapped band is within 8 mm of the garment (hard; the hybrid fit law)
  R7 budget            triangles within the piece's budget (the sash wrap <= 26k under the hybrid fit (it was 15k; the S5 D3 "budget before tolerance" raise: at 12k its p95 is 1.55 and max 4.38 mm, over the gate; the 70k total holds), the banner <= 6k)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tools.phase import s2_garment_derive as D
from tools.phase import s6_hybrid as HY
from tools.phase import s6_ring as RG
from tools.phase import s6_shell as SH
from tools.phase import s6t_run as T
from tools.phase import surface_distance as SD

BODY = "C:/s/z1/lod-z2.npz"
BUDGET = {"sash": 26000, "panel": 6000}
FITTED_Z = {"sash": (0.955, 1.0)}                                  # the wrapped band the sheet shows hugging: 4-8 mm off the body, hard; from 3 cm above the trousers rim (top 0.925) to 2 cm below the band's own upper edge at each angle (an edge is not a standoff); the knot and the tails are draped detail
EXPECT_LOOPS = {"sash": 1, "panel": 0}


def body_clearance(V, F, BV, BF, per_face=8, seed=99):
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1.5, 1.5, 1.5], size=(len(F), per_face))
    pts = np.vstack([V, np.einsum("fkj,fjd->fkd", bary, V[F]).reshape(-1, 3)])
    d = SD.MeshDistance(BV, BF).distance(pts) * 1000.0
    ins = D.ColumnInside(BV, BF).inside(pts)
    return {"samples": int(len(pts)), "min_clearance_mm": float(d.min()), "samples_inside_body": int(ins.sum()), "samples_under_2mm": int((d < 2.0).sum()),
            "pass": bool(ins.sum() == 0 and (d < 2.0).sum() == 0)}


def layer_clearance(V, F, name, OV, OF, BV, BF, per_face=6, seed=98, tail_xy=None):
    """Samples of the piece that lie BESIDE the layer (their nearest point on it is not on its boundary edge) must be >= 2 mm outside it (outside = farther from the body than the layer's nearest point)."""
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1.5, 1.5, 1.5], size=(len(F), per_face))
    pts = np.vstack([V, np.einsum("fkj,fjd->fkd", bary, V[F]).reshape(-1, 3)])
    sh = RG.ShellSigned(OV, OF, body=(BV, BF))
    sd, _ = sh.query(pts)
    sd = sd * 1000.0
    near = sd < 60.0                                                             # only samples that are actually beside the layer
    zt = float(OV[:, 2].max())
    beside = near & (pts[:, 2] < zt + 0.005)                                     # a piece above a layer's top edge has nothing to clear
    if tail_xy is not None:                                                      # the tail port of the sash and the notch of the trousers sit on the same axis, each 2.8 mm off the tail: not a layer-on-layer contact
        beside &= ~((np.linalg.norm(pts[:, :2] - tail_xy, axis=1) < 0.08) & (pts[:, 2] > 0.80))
    under = beside & (sd < 2.0)
    return {"layer": name, "samples_beside": int(beside.sum()), "min_clearance_mm": float(sd[beside].min()) if beside.any() else None, "samples_under_2mm": int(under.sum()), "pass": bool(not under.any())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("piece_dir")
    ap.add_argument("piece", choices=sorted(BUDGET))
    ap.add_argument("--over", action="append", default=[])
    ap.add_argument("--trousers", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.piece_dir)
    r = json.loads((d / (a.piece + ".derivation.json")).read_text(encoding="utf-8"))
    z = np.load(d / (a.piece + ".npz"))
    V, F = z["V"].astype(float), z["F"]
    b = np.load(BODY)
    BV, BF = b["V"].astype(float), b["F"]
    parts = T.body_parts()
    W, inv, G = T.weld_map(V, F)                                                  # the census runs on the welded final mesh (the npz carries UV-seam duplicates)
    rec = {"piece": a.piece, "R1_rim_census": SH.census(G, expected=EXPECT_LOOPS[a.piece]), "R2_body_clearance": body_clearance(V, F, BV, BF)}
    layers = []
    tr = np.load(a.trousers)
    tail = BV[parts["tail"]]
    tail_xy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]
    layers.append(layer_clearance(V, F, "trousers", tr["V"].astype(float), tr["F"], BV, BF, tail_xy=tail_xy))
    for o in a.over:
        oz = np.load(o)
        layers.append(layer_clearance(V, F, Path(o).stem, oz["V"].astype(float), oz["F"], BV, BF, tail_xy=tail_xy))
    rec["R3_layer_clearance"] = layers
    rim = r["fit"].get("tail_rim")
    if a.piece == "sash":
        loops = SH.boundary_loops(G)
        tail = BV[parts["tail"]]
        root = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)
        lp = min(loops, key=lambda l: float(np.linalg.norm(W[l].mean(0) - root))) if loops else []
        dd = SD.MeshDistance(BV, BF).distance(W[lp]) * 1000.0 if len(lp) else np.array([np.nan])
        dt = SD.MeshDistance(tr["V"].astype(float), tr["F"]).distance(W[lp]) * 1000.0 if len(lp) else np.array([np.nan])
        on_body = (dd >= 2.0) & (dd <= 3.5)                                              # hugging the tail ...
        on_layer = (dt >= 4.5) & (dt <= 6.5)                                             # ... or, where the trousers wall lies beneath, holding the 5 mm layer clearance over it
        rec["R4_tail_rim"] = {"loop_vertices": int(len(lp)), "clearance_mm": [float(dd.min()), float(np.median(dd)), float(dd.max())], "over_trousers_mm": [float(dt.min()), float(np.median(dt)), float(dt.max())],
                              "vertices_on_body": int(on_body.sum()), "vertices_on_layer": int((on_layer & ~on_body).sum()), "pass": bool(len(lp) and (on_body | on_layer).all())}
    rec["R5_push_cap"] = {"required_push_max_mm": r["fit"]["required_push_max_mm"], "cap_mm": 8.0, "pass": bool(r["fit"]["required_push_max_mm"] <= 8.0)}
    # R6 is re-measured from the files (source + prefit), not read from the receipt
    from tools.phase import s6_refit as RF
    src = np.load(d / (a.piece + ".source.npz"))
    pre = np.load(d / (a.piece + ".prefit.npz"))
    used, inv2 = np.unique(src["F"].reshape(-1), return_inverse=True)
    md = SD.MeshDistance(src["V"].astype(np.float64)[used], inv2.reshape(-1, 3), per_face=6)
    fid, _, _ = RF.fidelity(pre["V"].astype(np.float64), pre["F"], md)
    fid["pass"] = bool(fid["p95_mm"] <= 1.5 and fid["max_mm"] <= 4.0)
    fid["receipt_p95_mm"], fid["receipt_max_mm"] = r["correspondence"]["p95_mm"], r["correspondence"]["max_mm"]
    rec["R6_fidelity"] = fid
    from tools.phase import budget_ledger as BL
    alloc = BL.allocation_for(a.piece)
    rec["R7_budget"] = {"triangles": int(len(F)), "budget": alloc["delivery_tris"] if alloc else None, "source": BL.ALLOCATION, "pass": bool(alloc and len(F) <= alloc["delivery_tris"])}      # AC-1: the whole-avatar allocation, not a per-piece cap chosen locally
    if a.piece in FITTED_Z:                                          # R8 fitted-zone standoff (hybrid fit law, garment-production 2.2.0): every body sample under the band is within 8 mm of it
        rec["R8_fitted_standoff"] = HY.fitted_standoff(V, F, BV, BF, FITTED_Z[a.piece][0], FITTED_Z[a.piece][1], exclude_xy=tail_xy, top_margin_m=0.02)
    if a.piece == "sash":                                                         # AC-2.4: outer envelope of the wrapped band (visible bulk + stack thickness) beside R8's nearest-layer standoff
        el = HY.ENVELOPE_LIMITS["sash"]
        rec["R9_outer_envelope"] = HY.outer_envelope(V, F, BV, BF, FITTED_Z["sash"][0], FITTED_Z["sash"][1], el["outer_max_mm"], el["thickness_max_mm"], exclude_xy=tail_xy, top_margin_m=0.02)
    dsp = r["fit"].get("displacement")
    rec["R10_cumulative_displacement"] = dsp if dsp else {"pass": False, "problem": "the receipt carries no displacement ledger: cumulative applied displacement across all stages was not measured"}
    gates = {"R1_rim_census": rec["R1_rim_census"]["pass"], "R2_body_clearance": rec["R2_body_clearance"]["pass"], "R3_layer_clearance": all(x["pass"] for x in layers),
             "R5_push_cap": rec["R5_push_cap"]["pass"], "R6_fidelity": fid["pass"], "R7_budget": rec["R7_budget"]["pass"]}
    if a.piece == "sash":
        gates["R4_tail_rim"] = rec["R4_tail_rim"]["pass"]
    if "R8_fitted_standoff" in rec:
        gates["R8_fitted_standoff"] = rec["R8_fitted_standoff"]["pass"]
    if "R9_outer_envelope" in rec:
        gates["R9_outer_envelope"] = rec["R9_outer_envelope"]["pass"]
    gates["R10_cumulative_displacement"] = bool(rec["R10_cumulative_displacement"]["pass"])
    import hashlib
    rec["candidate"] = {"piece": a.piece, "npz_path": str(d / (a.piece + ".npz")).replace("\\", "/"), "npz_sha256": hashlib.sha256((d / (a.piece + ".npz")).read_bytes()).hexdigest(),
                        "derivation_sha256": hashlib.sha256((d / (a.piece + ".derivation.json")).read_bytes()).hexdigest()}        # the record names the bytes it measured
    rec["gates"] = gates
    rec["green"] = bool(all(gates.values()))
    out = Path(a.out) if a.out else d / (a.piece + ".detectors.json")
    out.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(gates, indent=1))
    if "R8_fitted_standoff" in rec:
        print("R8:", {k: rec["R8_fitted_standoff"][k] for k in ("max_mm", "p95_mm", "median_mm", "worst_at", "pass")})
    print("R3:", [(x["layer"], x["min_clearance_mm"], x["samples_under_2mm"]) for x in layers], " R2 min %.2f" % rec["R2_body_clearance"]["min_clearance_mm"])
    return rec


if __name__ == "__main__":
    sys.exit(0 if main()["green"] else 1)                          # AC-2 (FMEA row 35): a detector that FAILS exits non-zero; a caller cannot read exit 0 as a pass
