"""E3 ONE POSED-TARGET TEST (Gary, 2026-11-10): Left shoulder, recorded lateral 60 (arm-motion-t1 L_lat_e60).  DIAGNOSTIC.  Blender-side display only; nothing exported, no rig / weight / texture / neutral change.

    python e3_pose_test.py prep            -> scene.npz + identity.json for the Blender diagnostic scene (a geometric snapshot of z4m at the pose, from Unity's BakeMesh)
    python e3_pose_test.py target <name>   -> target_<name>.npy (posed target, Blender coordinates) + target_<name>.json

Regions (per body vertex, code in scene.npz `region`):
  3 editable web core, 2 editable falloff (two welded rings), 1 fixed boundary ring, 4 fixed: skin beneath the armband (+-10 mm of the band's span along the arm), 5 fixed: upper-arm skin inside the region
  (UpperArm weight >= 0.9: the arm's own volume), 0 everything else (fixed).
Targets:
  smooth   editable vertices solved as a curvature-continuous (bi-Laplacian) blend between the fixed arm skin and the fixed back, rest cotangent weights
  filled   smooth + a rounded outward fill (posterior fold) so the arm keeps a filled connection to the back
"""
import json
import sys
from pathlib import Path

import numpy as np

import e3_predict as E

POSE, SIDE = "L_lat_e60", "Left"
OUT = E.BUILDS / "arm-e3" / "pose-test-L-lat60"
BAND_MARGIN = 0.010
FILL_MM = 12.0


def to_b(P):
    return np.c_[-P[:, 0], -P[:, 2], P[:, 1]]


def setup():
    mod = E.Model(); cap = mod.cap
    P = E.AS._pose(E.T, POSE, 0, cap.n)
    r1 = next(x for x in cap.meta["dump_renderers"] if x["index"] == 1)
    gn = r1["vertices"]
    hum = [h or b for h, b in zip(r1["bones_humanoid"], r1["bones"])]
    bi = np.fromfile(E.T / "dump" / "r1_bw_index.i32", dtype=np.int32).reshape(gn, 4); bw = np.fromfile(E.T / "dump" / "r1_bw_weight.f32", dtype=np.float32).reshape(gn, 4)
    G = np.fromfile(E.T / "dump" / ("%s_r1_baked.f32" % POSE), dtype=np.float32).reshape(gn, 3).astype(float)
    gtri = np.fromfile(E.T / "dump" / "r1_triangles.i32", dtype=np.int32).reshape(-1, 3)
    J = np.array(cap.rows[POSE]["bones"][SIDE + "UpperArm"]); El = np.array(cap.rows[POSE]["bones"][SIDE + "LowerArm"]); ax = (El - J) / np.linalg.norm(El - J)
    gua = (bw * (bi == hum.index(SIDE + "UpperArm"))).sum(axis=1); tg = (G - J) @ ax
    band = (gua > 0.9) & (tg > 0.02) & (tg < 0.13)
    lo, hi = np.percentile(tg[band], [1, 99])
    t = (P - J) @ ax; w = cap.W[:, cap.bone(SIDE + "UpperArm")]
    under = (t > lo - BAND_MARGIN) & (t < hi + BAND_MARGIN) & (w > 0.3)
    core, U, B = mod.region(SIDE)
    code = np.zeros(cap.n, dtype=np.int32)
    code[np.isin(mod.rep, B)] = 1
    code[np.isin(mod.rep, U)] = 2
    code[np.isin(mod.rep, core)] = 3
    inreg = code >= 2
    code[inreg & (w >= 0.9)] = 5
    code[under & (code > 0)] = 4
    # welded consistency: a welded vertex is editable only if every duplicate is
    ed = code >= 2
    ed &= code <= 3
    bad = np.unique(mod.rep[~ed])
    edr = np.setdiff1d(np.unique(mod.rep[ed]), bad)
    return mod, cap, P, G, gtri, band, code, edr, J, ax


def prep():
    ident = E.verify_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    mod, cap, P, G, gtri, band, code, edr, J, ax = setup()
    ed = np.isin(mod.rep, edr) & (code >= 2) & (code <= 3)
    code = np.where((code >= 2) & (code <= 3) & ~ed, 1, code)
    np.savez_compressed(OUT / "scene.npz", body_co=to_b(P).astype(np.float32), body_tri=cap.tri[:, ::-1].astype(np.int32), garm_co=to_b(G).astype(np.float32), garm_tri=gtri[:, ::-1].astype(np.int32),
                        region=code, band=band, joint=to_b(J[None])[0], elbow=to_b(np.array(cap.rows[POSE]["bones"][SIDE + "LowerArm"])[None])[0])
    counts = {k: int((code == v).sum()) for k, v in (("editable_web_core", 3), ("editable_falloff", 2), ("fixed_boundary_ring", 1), ("fixed_skin_beneath_armband", 4), ("fixed_upper_arm_skin", 5))}
    ident.update({"label": "DIAGNOSTIC", "pose": POSE, "side": SIDE, "source": "Unity BakeMesh of lord-z-ship-z4m at arm-motion-t1 %s (body renderer 0 + garments renderer 1); untextured geometric snapshot" % POSE,
                  "regions": counts, "armband_vertices": int(band.sum()), "scene_npz_sha256": E.sha(OUT / "scene.npz")})
    (OUT / "identity.json").write_text(json.dumps(ident, indent=1), encoding="utf-8")
    print(json.dumps(ident, indent=1))


def target(name):
    mod, cap, P, G, gtri, band, code, edr, J, ax = setup()
    Pr = np.zeros((len(mod.Vr), 3)); Pr[mod.rep] = P
    Eset = [int(i) for i in edr]
    ie = {v: k for k, v in enumerate(Eset)}
    rows = sorted(set(Eset) | {j for i in Eset for j in mod.nbrs[i]})
    A = np.zeros((len(rows), len(Eset))); b = np.zeros((len(rows), 3))
    for r, i in enumerate(rows):
        ws = np.array([mod.wij(i, j) for j in mod.nbrs[i]]); ws = ws / ws.sum()
        if i in ie:
            A[r, ie[i]] += 1.0
        else:
            b[r] -= Pr[i]
        for wj, j in zip(ws, mod.nbrs[i]):
            if j in ie:
                A[r, ie[j]] -= wj
            else:
                b[r] += wj * Pr[j]
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    if name == "filled":
        # rounded outward fill: along the smooth surface's outward normal, scaled by a bump that is 0 at the fixed boundary
        Lh = np.zeros((len(Eset), len(Eset)));
        for i in Eset:
            for j in mod.nbrs[i]:
                wv = mod.wij(i, j); Lh[ie[i], ie[i]] += wv
                if j in ie:
                    Lh[ie[i], ie[j]] -= wv
        bump = np.linalg.solve(Lh, np.ones(len(Eset))); bump /= bump.max()
        cur = Pr.copy(); cur[Eset] = X
        full = cur[mod.rep]
        nrm, area = E.AS._normals(full, cap.tri)
        vn = np.zeros((len(mod.Vr), 3))
        for k in range(3):
            np.add.at(vn, mod.rep[cap.tri[:, k]], nrm * area[:, None])
        n = vn[Eset] / np.maximum(np.linalg.norm(vn[Eset], axis=1, keepdims=True), 1e-12)
        X = X + (FILL_MM / 1000.0) * bump[:, None] * n
    elif name != "smooth":
        raise SystemExit("unknown target")
    out = Pr.copy(); out[Eset] = X
    full = out[mod.rep]
    moved = np.linalg.norm(full - P, axis=1)
    assert moved[(code != 2) & (code != 3)].max() == 0.0
    idx = np.where(moved > 0)[0]
    d = np.linalg.solve(mod.blend3(POSE, idx), (full - mod.skin(POSE))[idx][:, :, None])[:, :, 0]

    def vol(Q):  # signed volume of the closed body mesh (m^3 -> cm^3)
        a, b_, c = Q[cap.tri[:, 0]], Q[cap.tri[:, 1]], Q[cap.tri[:, 2]]
        return float(abs(np.einsum("ij,ij->i", a, np.cross(b_, c)).sum()) / 6.0 * 1e6)

    ar = lambda Q: E.AS._normals(Q, cap.tri)[1]
    tri_ed = np.isin(cap.tri, idx).any(axis=1)
    rest_area = ar(mod.V)
    # armband fit: distance from each band vertex to the nearest body vertex, before / after
    gb = G[band]
    near = np.where(np.linalg.norm(P - J, axis=1) < 0.30)[0]
    dist = lambda Q: np.sqrt(((gb[:, None, :] - Q[near][None, :, :]) ** 2).sum(axis=2).min(axis=1))
    d0, d1 = dist(P), dist(full)
    info = {"target": name, "pose": POSE, "vertices_moved": int(len(idx)), "welded_editable": len(Eset), "max_move_mm": round(float(moved.max() * 1000), 2), "mean_move_mm": round(float(moved[idx].mean() * 1000), 2),
            "fixed_vertices_moved_mm": 0.0, "body_volume_cm3_before_after": [round(vol(P), 1), round(vol(full), 1)],
            "editable_area_vs_rest_before_after": [round(float(ar(P)[tri_ed].sum() / rest_area[tri_ed].sum()), 3), round(float(ar(full)[tri_ed].sum() / rest_area[tri_ed].sum()), 3)],
            "armband_to_skin_gap_mm_before_after": {"median": [round(float(np.median(d0) * 1000), 2), round(float(np.median(d1) * 1000), 2)], "max": [round(float(d0.max() * 1000), 2), round(float(d1.max() * 1000), 2)],
                                                    "band_vertices_whose_gap_changed_over_0p5mm": int((np.abs(d1 - d0) > 0.0005).sum())},
            "bind_space_delta_max_mm_if_this_were_a_shape_key": round(float(np.linalg.norm(d, axis=1).max() * 1000), 2),
            "note": "posed target only; nothing written to the avatar; neutral, bones, lengths, weights, textures untouched"}
    np.save(OUT / ("target_%s.npy" % name), to_b(full).astype(np.float32))
    (OUT / ("target_%s.json" % name)).write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    {"prep": prep, "target": lambda: target(sys.argv[2])}[sys.argv[1]]()
