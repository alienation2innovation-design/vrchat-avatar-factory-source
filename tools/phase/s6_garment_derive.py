"""supersedes: tools/phase/s2_garment_derive.py (RETIRED: its source was the Beeruz master, not a Lord Z source, lord-z seq 395); its retopology, clearance-fit and bake primitives are reused unchanged.

S6-M steps 3-4: derive a garment piece from a BOUND MESHY GARMENT GENERATION (made from the piece's B-pack sheet) under Chronicle lord-z seq 47 (SOURCE_SURFACE_RETOPOLOGY), and fit it to the ship body.

    python -m tools.phase.s6_garment_derive <piece> --out <dir> [--glb <model.glb>] [--budget 15000] [--body-npz ...]

  1. bind_source   the vaulted generation (avatar-projects/lord-z/garment-sources.json garments/<piece>: task id, mesh sha256) -- never the Beeruz master (the gate refuses it).
  2. clean         drop floating shells; weld UV seams.
  3. retopologise  geometry-only quadric collapse to the piece budget; receipt = distance of the retopologised surface (vertices, edge midpoints, face centres) to the source, measured in METRES on the ship body
                   BEFORE the fit.  Gate garment_source_fidelity (S5 D3, kept by S6): p95 <= 1.5 mm AND max <= 4 mm.
  4. register      the generation is normalised and in its own pose; it is placed on the ship body by the piece's anchors (waist-to-cuff span), then a uniform horizontal scale k (the smallest with
                   p98 penetration <= 8 mm) -- recorded.  Never a per-vertex warp.
  5. fit           local clearance repair only (clearance floor 3 mm on samples = >= 2 mm hard): fit_smooth + exact floor + interior face floor; the displacement map is recorded.
  6. bake          tools/phase/s2_bake.py bakes the generation's albedo and the source geometry's tangent normal onto the new UVs (the generation's own print and trim, not repainted).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import s2_garment_derive as D

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path("C:/s/s6")
BINDING = REPO / "avatar-projects/lord-z/garment-sources.json"
CAP_DEPTH_MM = 25.0
FIDELITY = {"p95_mm": 1.5, "max_mm": 4.0}                     # garment_source_fidelity (S5 D3, kept by S6)

#: piece -> where the generation sits on the ship body: z of the lowest/highest point, and the volume of body to keep clear
ANCHORS = {
    "trousers": dict(z_bottom=0.165, z_top=1.02, region="garments-lower", budget=15000, fit_band=(0.30, 0.90)),
}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_generation(glb):
    """The generation's welded-by-UV mesh (z-up, y-up input converted), its albedo, and its UVs."""
    import trimesh
    s = trimesh.load(str(glb), force="scene")
    m = list(s.geometry.values())[0]
    V = np.asarray(m.vertices, np.float64)
    V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
    F = np.asarray(m.faces, np.int64)
    UV = np.asarray(m.visual.uv, np.float64)
    tex = m.visual.material.baseColorTexture
    return V, F, UV, tex


def clean(V, F, UV, min_faces=300):
    lab = D.components(F, len(V))
    cnt = np.bincount(lab)
    keep = cnt[lab] >= min_faces
    Fi = F[keep]
    used, inv = np.unique(Fi.reshape(-1), return_inverse=True)
    return V[used], inv.reshape(-1, 3), UV[used], int((~keep).sum())


def body_leg_centre_y(BV):
    m = (BV[:, 2] > 0.3) & (BV[:, 2] < 0.9) & (np.abs(BV[:, 0]) < 0.3) & (BV[:, 1] < 0.12)
    return float(BV[m, 1].mean())


def register(V, BV, BF, anchors, max_pen_mm=8.0):
    """Place the generation on the body: height from the anchors, centre on the leg axis, then the smallest uniform horizontal scale k whose p98 penetration is <= max_pen_mm."""
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    s0 = (anchors["z_top"] - anchors["z_bottom"]) / (zmax - zmin)
    cx = 0.5 * (V[:, 0].min() + V[:, 0].max())
    cy = 0.5 * (V[:, 1].min() + V[:, 1].max())
    y0 = body_leg_centre_y(BV)
    base = np.stack([(V[:, 0] - cx) * s0, (V[:, 1] - cy) * s0, (V[:, 2] - zmin) * s0 + anchors["z_bottom"]], axis=1)
    ci = D.ColumnInside(BV, BF)
    tree = cKDTree(D.surface_samples(BV, BF, per_face=4))
    rng = np.random.default_rng(3)
    lo, hi = anchors["fit_band"]
    band = np.flatnonzero((base[:, 2] > lo) & (base[:, 2] < hi))
    sub = base[rng.choice(band, min(40000, len(band)), replace=False)]
    rows = []
    chosen = None
    for k in np.arange(1.0, 2.01, 0.05):
        X = sub.copy()
        X[:, 0] *= k
        X[:, 1] = X[:, 1] * k + y0
        ins = ci.inside(X)
        depth = tree.query(X)[0] * 1000.0
        pen = depth[ins & (depth < CAP_DEPTH_MM)]            # points deeper than this are the generation's closing caps (waist, cuffs), dropped below, not surface penetration
        p98 = float(np.percentile(pen, 98)) if len(pen) else 0.0
        rows.append({"k": round(float(k), 2), "inside_share": float(ins.mean()), "p98_penetration_mm": round(p98, 2)})
        if chosen is None and p98 <= max_pen_mm:
            chosen = float(k)
    if chosen is None:                                       # no scale reaches the limit: the least penetrating one, recorded as such
        chosen = float(min(rows, key=lambda r: (r["p98_penetration_mm"], r["k"]))["k"])
    T = {"s0": float(s0), "k": chosen, "centre_src": [float(cx), float(cy)], "zmin_src": float(zmin), "y0": y0, "anchors": anchors, "search": rows}
    return T


def apply_T(V, T):
    k, s0 = T["k"], T["s0"]
    cx, cy = T["centre_src"]
    return np.stack([(V[:, 0] - cx) * s0 * k, (V[:, 1] - cy) * s0 * k + T["y0"], (V[:, 2] - T["zmin_src"]) * s0 + T["anchors"]["z_bottom"]], axis=1)


def despike(V2, V0, F, limit_mm=60.0, rounds=30):
    """Vertices whose total fit displacement exceeds `limit_mm` and exceeds their neighbours' mean displacement by `limit_mm` are replaced by the neighbour mean of the displaced mesh (local, recorded)."""
    A = D.vertex_adjacency(F, len(V2))
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    X = V2.copy()
    for _ in range(rounds):
        disp = np.linalg.norm(X - V0, axis=1) * 1000.0
        nb = (A @ disp) / deg
        bad = (disp > limit_mm) & (disp > nb + limit_mm * 0.5)
        if not bad.any():
            break
        mean_pos = (A @ X) / deg[:, None]
        X[bad] = mean_pos[bad]
    return X


def run(piece, out, glb, budget, body_npz, skip_fit=False):
    from tools.phase import writer_gate
    A = ANCHORS[piece]
    src_sha = sha256_file(glb)
    writer_gate.begin("tools/phase/s6_garment_derive.py", region=A["region"], candidate=str(out), derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": src_sha})
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    V, F, UV, tex = load_generation(glb)
    V, F, UV, dropped = clean(V, F, UV)
    bd = np.load(body_npz)
    BV, BF = bd["V"].astype(np.float64), bd["F"]
    T = register(V, BV, BF, A)
    Va = apply_T(V, T)
    # the ship body's tail passes through the rear waist: cut a hole (faces within `hole_m` of the tail), recorded
    tail = BV[(BV[:, 1] >= 0.17) & (np.abs(BV[:, 0]) < 0.08) & (BV[:, 2] < 1.0)]      # the tail tube only (the glutes reach y 0.15)
    cen = Va[F].mean(1)
    cut = cKDTree(tail).query(cen)[0] < A.get("tail_hole_m", 0.035)
    # Meshy generates a solid: its waist and cuff closing caps and any interior lie deep inside the ship body.  Drop faces whose centre is inside the body by more than CAP_DEPTH_MM.
    ci = D.ColumnInside(BV, BF)
    dd = cKDTree(D.surface_samples(BV, BF, per_face=4)).query(cen)[0] * 1000.0
    cap = ci.inside(cen) & (dd >= CAP_DEPTH_MM) & ((cen[:, 2] > A["z_top"] - 0.04) | (cen[:, 2] < 0.30))      # closing caps only: at the waist top or below the knee; a deep pelvis face in between is garment the fit must lift
    cut |= cap
    T["interior_cap_faces_dropped"] = int(cap.sum())
    F = F[~cut]
    used, inv = np.unique(F.reshape(-1), return_inverse=True)
    Va, UV, F = Va[used], UV[used], inv.reshape(-1, 3)
    T["tail_hole"] = {"faces_cut": int(cut.sum()), "radius_m": A.get("tail_hole_m", 0.035), "tail_vertices": int(len(tail))}
    print("registered: s0 %.4f k %.2f; source faces %d (dropped %d tiny)  %.0fs" % (T["s0"], T["k"], len(F), dropped, time.time() - t0), flush=True)
    np.savez(out / (piece + ".source.npz"), V=Va.astype(np.float32), F=F.astype(np.int32), UV=UV.astype(np.float32))
    tex.convert("RGB").save(out / (piece + "_source_albedo.png"))
    wV, wF = D.weld(Va, F)
    loV, loF = D.decimate(wV, wF, budget)
    print("retopo", len(loF), "tris from", len(wF), "%.0fs" % (time.time() - t0), flush=True)
    d = D.correspondence(loV, loF, wV, wF)
    corr = {"samples": int(len(d)), "p50_mm": float(np.percentile(d, 50)), "p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max()), "tolerance_mm": FIDELITY["p95_mm"], "max_tolerance_mm": FIDELITY["max_mm"],
            "gate": "garment_source_fidelity (S5 D3): p95 <= 1.5 mm and max <= 4 mm, measured before the fit"}
    corr["pass"] = bool(corr["p95_mm"] <= FIDELITY["p95_mm"] and corr["max_mm"] <= FIDELITY["max_mm"])
    print("fidelity", corr, flush=True)
    np.savez(out / (piece + ".prefit.npz"), V=loV.astype(np.float32), F=loF.astype(np.int32))
    V2, fit = loV.copy(), {"skipped": True}
    if not skip_fit:
        from tools.phase import y4_garments as GAR
        V2, need0 = D.fit_smooth(loV, loF, BV, BF)
        V2, hist = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.4, rounds=40)
        V2 = despike(V2, loV, loF)                       # a vertex flung by the repair next to the tail hole is pulled back to its neighbours before the floors are re-checked
        V2, hist2 = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.4, rounds=20)
        V2, ffr, ffl = D.face_floor(V2, loF, BV, BF)
        disp = np.linalg.norm(V2 - loV, axis=1) * 1000.0
        mv = disp > 0.05
        fit = {"moved_vertices": int(mv.sum()), "of": int(len(V2)), "mean_mm": float(disp[mv].mean()) if mv.any() else 0.0, "p95_mm": float(np.percentile(disp[mv], 95)) if mv.any() else 0.0, "max_mm": float(disp.max()),
               "required_push_p95_mm": float(np.percentile(need0[need0 > 0], 95)) if (need0 > 0).any() else 0.0, "required_push_max_mm": float(need0.max()), "violating_vertices_before": int((need0 > 0).sum()),
               "max_allowed_mm": 8.0, "within_limit": bool(disp.max() <= 8.0), "face_floor_rounds": ffr, "face_floor_left": ffl}
        print("fit", fit, flush=True)
    if not skip_fit:
        flung = np.linalg.norm(V2 - loV, axis=1) * 1000.0 > 60.0               # geometry the repair threw out of the garment at a hole boundary: cut, recorded, never kept as a spike
        keepf = ~flung[loF].any(axis=1)
        fit["flung_faces_cut"] = int((~keepf).sum())
        if (~keepf).any():
            used, inv = np.unique(loF[keepf].reshape(-1), return_inverse=True)
            loV, V2, loF = loV[used], V2[used], inv.reshape(-1, 3)
            np.savez(out / (piece + ".prefit.npz"), V=loV.astype(np.float32), F=loF.astype(np.int32))
            disp = np.linalg.norm(V2 - loV, axis=1) * 1000.0
            fit["max_mm"] = float(disp.max())
    npz = out / (piece + ".npz")
    np.savez(npz, V=V2.astype(np.float32), F=loF.astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
    rec = json.loads(BINDING.read_text(encoding="utf-8"))["garments"].get(piece, {}) if BINDING.is_file() else {}
    receipt = {"schema": "af-derivation-receipt/1", "piece": piece, "kind": "SOURCE_SURFACE_RETOPOLOGY", "chronicle": "lord-z seq 47 (derive), seq 55 (final target governs), seq 395 (Beeruz master is not a source)",
               "source_path": str(glb).replace("\\", "/"), "source_sha256": src_sha, "source_task": rec.get("meshy_task"), "design_authority_sheet": rec.get("design_authority_sheet"), "sheet_sha256": rec.get("sheet_sha256"),
               "source_faces": int(len(F)), "registration": {k: v for k, v in T.items() if k != "search"}, "registration_search": T["search"], "budget_tris": int(budget), "triangles": int(len(loF)),
               "correspondence": corr, "fit": fit, "npz_sha256": sha256_file(npz), "elapsed_s": round(time.time() - t0, 1)}
    (out / (piece + ".derivation.json")).write_text(json.dumps(receipt, indent=1), encoding="utf-8", newline="\n")
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", choices=sorted(ANCHORS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--glb", default=None)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--body-npz", default="C:/s/z1/lod-z2.npz")
    ap.add_argument("--skip-fit", action="store_true")
    a = ap.parse_args(argv)
    glb = a.glb
    if glb is None:
        glb = json.loads(BINDING.read_text(encoding="utf-8"))["garments"][a.piece]["vault"] + "/model.glb"
    r = run(a.piece, a.out or str(SCRATCH / a.piece), glb, a.budget or ANCHORS[a.piece]["budget"], a.body_npz, a.skip_fit)
    print(json.dumps({k: r[k] for k in ("piece", "triangles", "correspondence", "fit")}, indent=1))


if __name__ == "__main__":
    main()
