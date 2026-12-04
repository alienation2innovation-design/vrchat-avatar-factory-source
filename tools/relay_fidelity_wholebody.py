"""PHASE 5 WHOLE-AVATAR SOURCE-PRESERVING CARRIER (amendment 6).  Host only: numpy + scipy + numba; no Blender, no Unity, no spending, no publishing.

    python -m tools.relay_fidelity_wholebody build  --out-dir <dir> [--eps-mm 0.5] [--iteration N] [--dry-run]
    python -m tools.relay_fidelity_wholebody verify --candidate <glb> --out <json>

The carrier is the approved Meshy source itself, simplified PER CONNECTED SURFACE by a manifold-preserving half-edge collapse (tools.relay_qem), with no clustering and no baked texture:
  * every surviving vertex is an exact source vertex at its exact position with its own UV and normal; the source material and its textures are used as they are (no bake, so no bake artifact);
  * the link condition keeps each connected surface manifold and keeps a thin sheet from being welded to its other side; nothing is ever merged across components, materials, UV islands, garment / skin boundaries, cuffs, hems
    or zipper structures, because a collapse only moves a vertex along an existing edge of the same surface;
  * PINNED (never removed): every vertex on a UV seam or hard edge (island borders, material borders, garment openings, cuffs, hems, apertures), every vertex on a visible COLOUR border (an edge whose end or mid colour differs by
    more than the existing face_appearance.BAD_ERR bound), every vertex of a small island (fewer than SMALL_ISLAND_FACES faces: details are kept as exact source triangles);
  * the simplification bound is the quadric error EPS_MM; the diagnostic triangle budget is secondary to visible correctness;
  * the MANDATORY WHOLE-AVATAR PREFLIGHT (factory.qa.face_preflight, no frozen zone, plus the island census, the foreign-colour check and the per-region gates) runs on the face arrays BEFORE any GLB is written; a failed
    preflight writes the evidence and NO candidate and returns nonzero."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_appearance as APP  # noqa: E402
from factory.qa import face_carrier_defects as D  # noqa: E402
from factory.qa import face_graft_checks as G  # noqa: E402
from factory.qa import face_preflight as PF  # noqa: E402
from tools import relay_fidelity_successor as SU  # noqa: E402
from tools import relay_qem as Q  # noqa: E402
from tools import relay_source_semantics as SEM  # noqa: E402
from tools import relay_whole_avatar_census as CEN  # noqa: E402

EPS_MM = 0.5
UV_TOL_TEXELS = 1.5
SHOE_Y_M = -0.78                   # exact source triangles are retained below this height (shoe detail is finer than the simplification scale)
CREASE_DEG = 15.0                  # geometric crease pin: a vertex whose incident source faces spread more than this is never removed
NRM_TOL_DEG = 5.0                 # attribute guard: a collapse may not change the removed vertex's interpolated normal by more than this (below the 25 degree shading gate)
BORDER_SAMPLES = (0.2, 0.4, 0.5, 0.6, 0.8)
SMALL_ISLAND_FACES = 300
SHADE_NB_MM = 0.5                  # neighbourhood radius of the shading rule: the declared geometric tolerance (the quadric bound)
SHADE_DEG = 25.0                   # a shading normal (normal map in the tangent frame) more than this far from the source's at the matched point is a visible lighting difference
MAX_TRIANGLES = 800_000            # diagnostic budget: SECONDARY to visible correctness, below the source's own 930,176
AMENDMENT = "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-6.json"
HASHED = ("factory/qa/face_preflight.py", "factory/qa/face_graft_checks.py", "factory/qa/face_carrier_defects.py", "tools/relay_qem.py", "tools/relay_fidelity_wholebody.py", "tools/relay_fidelity_graft.py",
          "tools/relay_fidelity_successor.py", "tools/relay_source_semantics.py", "tools/relay_whole_avatar_census.py", "tests/unit/qa/test_qem.py", "tests/unit/qa/test_preflight_regressions.py",
          "tests/unit/qa/test_wholebody_fixtures.py", "tests/fixtures/phase5_succ2_b1_defects.npz", "tests/fixtures/phase5_succ1_wrist_pants_defects.npz",
          "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-6.md", "docs/afgen/relay-false-green/phase5/source-semantics.json")


def file_sha(f) -> str:
    b = (REPO / f).read_bytes()
    return hashlib.sha256(b if f.endswith((".npz", ".npy")) else b.replace(bytes([13, 10]), bytes([10]))).hexdigest()


def assert_declared() -> str:
    am = json.loads((REPO / AMENDMENT).read_text("utf-8"))
    if am["preflight"] != PF.declaration() or am["whole_avatar"] != declaration():
        raise SystemExit("REFUSED: the preflight or the method differs from the committed PHASE5-AMENDMENT-6.json")
    for f, h in am["code_sha256"].items():
        if file_sha(f) != h:
            raise SystemExit(f"REFUSED: {f} differs from the hash committed in PHASE5-AMENDMENT-6.json")
    return am["amendment_sha256"]


def declaration() -> dict:
    return {"eps_mm": EPS_MM, "uv_tol_texels": UV_TOL_TEXELS, "nrm_tol_deg": NRM_TOL_DEG, "crease_deg": CREASE_DEG, "shoe_y_m": SHOE_Y_M, "border_samples": list(BORDER_SAMPLES), "small_island_faces": SMALL_ISLAND_FACES, "max_triangles": MAX_TRIANGLES, "colour_border_bound": float(APP.BAD_ERR), "flip_deg": Q.FLIP_DEG, "fold_deg": 150.0,
            "min_area_ratio": Q.MIN_AREA_RATIO, "min_uv_area_ratio": Q.MIN_UV_AREA_RATIO, "island_area_ratio": [0.97, 1.03], "shade_deg": SHADE_DEG, "shade_nb_mm": SHADE_NB_MM, "regions": "tools.relay_whole_avatar_census.region_of"}


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_mesh(S):
    """Welded source mesh with per-corner attributes: positions (nw,3), faces over welded ids, corner UV / normals, the source face id of every kept face."""
    wid = G.weld_ids(S.P)
    nw = int(wid.max()) + 1
    Pw = np.zeros((nw, 3))
    Pw[wid] = S.P
    Fw = wid[S.F_oriented]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    return Pw, Fw[ok], S.UV[S.F_oriented[ok]], S.N[S.F_oriented[ok]], np.nonzero(ok)[0], wid


def colour_border_locks(S, Fw, cuv, nv) -> np.ndarray:
    """Welded vertices at a visible colour border: an edge whose end colours, or any of BORDER_SAMPLES points along it (against the linear mix of the end colours), differ by more than the existing BAD_ERR bound."""
    smat = S.single_material()
    c = np.asarray(smat.albedo(cuv.reshape(-1, 2))).reshape(len(Fw), 3, 4)
    locks = np.zeros(nv, bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        border = APP._err(c[:, a], c[:, b]) > APP.BAD_ERR
        for t in BORDER_SAMPLES:
            cm = np.asarray(smat.albedo((1 - t) * cuv[:, a] + t * cuv[:, b]))
            border |= APP._err(cm, (1 - t) * c[:, a] + t * c[:, b]) > APP.BAD_ERR
        locks[Fw[border][:, [a, b]].reshape(-1)] = True
    return locks


def small_island_locks(S, Fw, kept_src_faces, face_island, nv) -> np.ndarray:
    cnt = np.bincount(face_island)
    small = cnt[face_island[kept_src_faces]] < SMALL_ISLAND_FACES
    locks = np.zeros(nv, bool)
    locks[Fw[small].reshape(-1)] = True
    return locks


def texture_size() -> float:
    from PIL import Image
    import io
    from tools import relay_fidelity_calibrate as C
    m = C.Model.load(SU.SOURCE)
    return float(Image.open(io.BytesIO(m.images[0])).size[0])


def crease_locks(Pw, Fw, nv, deg=CREASE_DEG) -> np.ndarray:
    """Welded vertices where the incident source faces' geometric normals differ by more than `deg` (creases that smooth vertex normals hide)."""
    n = np.cross(Pw[Fw[:, 1]] - Pw[Fw[:, 0]], Pw[Fw[:, 2]] - Pw[Fw[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-30)[:, None]
    ok = ln > 1e-18
    acc = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    for k in range(3):
        np.add.at(acc, Fw[ok, k], n[ok])
        np.add.at(cnt, Fw[ok, k], 1.0)
    m = acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-30)[:, None]
    worst = np.ones(nv)
    for k in range(3):
        d = (m[Fw[ok, k]] * n[ok]).sum(axis=1)
        np.minimum.at(worst, Fw[ok, k], d)
    return worst < np.cos(np.radians(deg))


def plan(S, *, eps_mm=EPS_MM, log=print) -> dict:
    t0 = time.time()
    Pw, Fw, cuv, cn, kept, wid = source_mesh(S)
    nv = len(Pw)
    face_island = np.load(SEM.REPO / "docs/afgen/relay-false-green/phase5/source-semantics.face_island.npy")
    seam = Q.corner_locks(Fw, cuv, cn, nv)
    bnd = Q.boundary_locks(Fw, nv)
    col = colour_border_locks(S, Fw, cuv, nv)
    small = small_island_locks(S, Fw, kept, face_island, nv)
    crease = crease_locks(Pw, Fw, nv)
    shoe = Pw[:, 1] < SHOE_Y_M
    locked = seam | bnd | col | small | crease | shoe
    log(f"source {len(Fw)} faces / {nv} welded vertices; pinned: UV seams+hard edges {int(seam.sum())}, boundary {int(bnd.sum())}, colour borders {int(col.sum())}, small islands {int(small.sum())}, creases {int(crease.sum())}, shoes {int(shoe.sum())}, total {int(locked.sum())}")
    out = Q.decimate(Pw, Fw, cuv, cn, locked, target_faces=1, eps_mm=eps_mm, uv_tol=UV_TOL_TEXELS / texture_size(), nrm_deg=NRM_TOL_DEG)
    log(f"QEM {out['faces_in']} -> {out['faces_out']} faces at {eps_mm} mm, collapses {out['collapses']}, rejected {out['rejected']}, {time.time() - t0:.0f}s")
    F = out["F"]
    P = Pw[F].reshape(-1, 3)
    arr = {"P": P, "F": np.arange(len(P)).reshape(-1, 3), "UV": out["cuv"].reshape(-1, 2), "N": out["cn"].reshape(-1, 3), "FM": np.zeros(len(F), np.int32), "cuv": out["cuv"], "cn": out["cn"]}
    return {"arr": arr, "pins": {"uv_seam_hard_edge": int(seam.sum()), "boundary": int(bnd.sum()), "colour_border": int(col.sum()), "small_island": int(small.sum()), "total": int(locked.sum())}, "qem": {k: out[k] for k in ("faces_in", "faces_out", "collapses", "rejected")},
            "faces_in": int(len(Fw)), "elapsed_s": round(time.time() - t0, 1)}


def colour_check(S, arr) -> dict:
    """Foreign-colour faces over the whole avatar: the carrier colour is the SOURCE texture at the candidate's own UV, compared with the source colour at the matched point and (the neighbourhood rule) around it."""
    from tools import relay_fidelity_graft as GR
    smat = S.single_material()
    F = arr["F"]
    P = arr["P"]
    nF = len(F)
    pos = np.einsum("sk,fkc->fsc", GR.BARY, P[F]).reshape(-1, 3)
    uv = np.einsum("sk,fkc->fsc", GR.BARY, arr["cuv"]).reshape(-1, 2)
    nrm = np.einsum("sk,fkc->fsc", GR.BARY, arr["cn"]).reshape(-1, 3)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    res = S.query(pos, nrm, max_distance=0.02, facing_min=0.0, chunk=150_000)
    hit = ~res["miss"]
    err = np.full(len(pos), 2.0)
    hi = np.nonzero(hit)[0]
    c_hi = np.asarray(smat.albedo(uv[hi]))
    err[hi] = APP._err(smat.albedo(S.uv_at(res["tri"][hi], res["bary"][hi])), c_hi)
    over = np.nonzero(err > APP.BAD_ERR)[0]
    nb = np.full((len(over), len(GR.NEIGHBOUR_OFFSETS)), np.inf)
    if len(over):
        c_over = np.asarray(smat.albedo(uv[over]))
        mp = res["point"][over]
        ns = S.normal_at(res["tri"][over], res["bary"][over])
        t1 = np.cross(ns, np.array([0.3, 0.5, 0.8]))
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
        t2 = np.cross(ns, t1)
        for k, (a, b) in enumerate(GR.NEIGHBOUR_OFFSETS):
            r2 = S.query(mp + (a * t1 + b * t2) * G.NB_MM * 1e-3, None, max_distance=0.005, facing_min=-2.0, chunk=150_000)
            h2 = ~r2["miss"]
            if h2.any():
                nb[h2, k] = APP._err(smat.albedo(S.uv_at(r2["tri"][h2], r2["bary"][h2])), c_over[h2])
    flag = np.zeros(len(pos), bool)
    flag[over] = G.corrupt_samples(err[over], nb, APP.BAD_ERR)
    faces = G.faces_with_any(flag, len(GR.BARY))
    return {"faces": faces, "count": int(faces.sum()), "samples": int(len(pos)), "samples_over_bound": int(len(over))}


def island_census(P, F, UV) -> dict:
    """UV islands of a carrier (corners agreeing in position and UV are one vertex): count and per-island area; compared with the source's."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    wid = G.weld_ids(P.reshape(-1, 3))
    uvk = np.round(UV / 1e-5).astype(np.int64)
    _, uvw = np.unique(np.concatenate([wid[:, None], uvk], axis=1), axis=0, return_inverse=True)
    uvw = uvw.reshape(-1)
    Fi = uvw[F]
    n = int(uvw.max()) + 1
    r = np.concatenate([Fi[:, 0], Fi[:, 1], Fi[:, 2]])
    c = np.concatenate([Fi[:, 1], Fi[:, 2], Fi[:, 0]])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    return {"face_island": lab[Fi[:, 0]], "islands": int(lab.max()) + 1}


def shading_check(S, arr) -> dict:
    """Per-face shading-normal comparison with the source at the matched point (normal map applied in the glTF tangent frame, as the viewer does), over the whole avatar."""
    from factory.qa import face_carrier_bake as CB
    from tools import relay_fidelity_graft as GR
    smat = S.single_material()
    P, F = arr["P"], arr["F"]
    dpdu, ok_c, _ = CB.tri_frames(P, F, arr["UV"])
    pos = np.einsum("sk,fkc->fsc", GR.BARY, P[F]).reshape(-1, 3)
    uv = np.einsum("sk,fkc->fsc", GR.BARY, arr["cuv"]).reshape(-1, 2)
    nrm = CB._unit(np.einsum("sk,fkc->fsc", GR.BARY, arr["cn"]).reshape(-1, 3))
    tri = np.repeat(np.arange(len(F)), len(GR.BARY))
    res = S.query(pos, nrm, max_distance=0.02, facing_min=0.0, chunk=150_000)
    hit = ~res["miss"]
    hi = np.nonzero(hit)[0]
    Tc, Bc, _ = CB.frame(nrm[hi], dpdu[tri[hi]], ok_c[tri[hi]])
    ts_c = smat.normal_ts(uv[hi])
    c_n = nrm[hi] if ts_c is None else CB._unit(ts_c[:, 0:1] * Tc + ts_c[:, 1:2] * Bc + ts_c[:, 2:3] * nrm[hi])
    suv = S.uv_at(res["tri"][hi], res["bary"][hi])
    Ts, Bs, _ = S.frame_at(res["tri"][hi], res["bary"][hi])
    Ns = S.normal_at(res["tri"][hi], res["bary"][hi])
    ts_s = smat.normal_ts(suv)
    s_n = Ns if ts_s is None else CB._unit(ts_s[:, 0:1] * Ts + ts_s[:, 1:2] * Bs + ts_s[:, 2:3] * Ns)
    ang = np.degrees(np.arccos(np.clip((c_n * s_n).sum(1), -1.0, 1.0)))
    # NEIGHBOURHOOD RULE: a sample whose normal differs by more than SHADE_DEG is flagged only if NO source shading normal within SHADE_NB_MM of the matched point is within SHADE_DEG of it
    over = np.nonzero(ang > SHADE_DEG)[0]
    if len(over):
        mp = res["point"][hi[over]]
        ns = Ns[over]
        t1 = np.cross(ns, np.array([0.3, 0.5, 0.8]))
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
        t2 = np.cross(ns, t1)
        best = ang[over].copy()
        for a_, b_ in GR.NEIGHBOUR_OFFSETS:
            r2 = S.query(mp + (a_ * t1 + b_ * t2) * SHADE_NB_MM * 1e-3, None, max_distance=0.005, facing_min=-2.0, chunk=150_000)
            h2 = ~r2["miss"]
            if not h2.any():
                continue
            suv2 = S.uv_at(r2["tri"][h2], r2["bary"][h2])
            Ts2, Bs2, _ = S.frame_at(r2["tri"][h2], r2["bary"][h2])
            Ns2 = S.normal_at(r2["tri"][h2], r2["bary"][h2])
            ts2 = smat.normal_ts(suv2)
            n2 = Ns2 if ts2 is None else CB._unit(ts2[:, 0:1] * Ts2 + ts2[:, 1:2] * Bs2 + ts2[:, 2:3] * Ns2)
            a2 = np.degrees(np.arccos(np.clip((c_n[over][h2] * n2).sum(1), -1.0, 1.0)))
            best[np.nonzero(h2)[0]] = np.minimum(best[np.nonzero(h2)[0]], a2)
        ang = ang.copy()
        ang[over] = best
    full = np.zeros(len(pos))
    full[hi] = ang
    faces = (full.reshape(-1, len(GR.BARY)) > SHADE_DEG).any(axis=1)
    return {"faces": faces, "count": int(faces.sum()), "p99_deg": float(np.percentile(ang, 99)), "p9999_deg": float(np.percentile(ang, 99.99)), "max_deg": float(ang.max()), "samples": int(len(pos))}


def whole_preflight(S, arr, pins=None) -> dict:
    """The mandatory whole-avatar preflight on the arrays: the generic conditions (no frozen zone), the island census, the foreign-colour check and the per-region report."""
    tree = cKDTree(S.P)
    e, cnt, first, second, mid = D.edge_table(S.P, S.F_oriented)
    fn = D.face_normals(S.P, S.F_oriented)
    two = cnt == 2
    dot = np.clip((fn[first[two]] * fn[second[two]]).sum(1), -1.0, 1.0)
    src_folds = int((np.degrees(np.arccos(dot)) > D.FOLD_DEG).sum())
    res = PF.run(S, arr["P"], arr["F"], arr["cuv"], arr["cn"], arr["FM"], frozen_zone=lambda p: np.zeros(len(p), bool), source_vertex_tree=tree, source_components=1, source_fold_edges=src_folds,
                 seam_cross_layer=0, frozen_face_mask=np.zeros(len(arr["F"]), bool))
    k, viol = res["keys"], list(res["violated"])
    # islands: none missing, none duplicated (area within the declared ratio)
    sem_isl = np.load(SEM.REPO / "docs/afgen/relay-false-green/phase5/source-semantics.face_island.npy")
    src_area = np.bincount(sem_isl, weights=S.area, minlength=int(sem_isl.max()) + 1)
    ic = island_census(arr["P"], arr["F"], arr["UV"])
    c_area = np.bincount(ic["face_island"], weights=0.5 * np.linalg.norm(np.cross(arr["P"][arr["F"][:, 1]] - arr["P"][arr["F"][:, 0]], arr["P"][arr["F"][:, 2]] - arr["P"][arr["F"][:, 0]]), axis=1), minlength=ic["islands"])
    k["source_islands"], k["candidate_islands"] = int(len(src_area)), int(ic["islands"])
    k["islands_missing_or_extra"] = abs(int(len(src_area)) - int(ic["islands"]))
    ratio_ok = True
    srt, crt = np.sort(src_area[src_area > 0]), np.sort(c_area[c_area > 0])
    big = srt > 1e-5
    if len(srt) == len(crt):
        r = crt[big] / srt[big]
        k["island_area_ratio_min"], k["island_area_ratio_max"] = float(r.min()), float(r.max())
        ratio_ok = bool(r.min() >= 0.97 and r.max() <= 1.03)
    else:
        k["island_area_ratio_min"] = k["island_area_ratio_max"] = None
        ratio_ok = False
    if k["islands_missing_or_extra"] or not ratio_ok:
        viol.append("island_census")
    col = colour_check(S, arr)
    sh = shading_check(S, arr)
    base = np.load(REPO / "docs/afgen/relay-false-green/phase5/source-detector-baseline.npz")
    cen_c = arr["P"][arr["F"]].mean(axis=1)

    def unexplained(flag, key):
        pts = cen_c[flag]
        if not len(pts):
            return np.zeros(0, bool)
        if not len(base[key]):
            return np.ones(len(pts), bool)
        d, _ = cKDTree(base[key]).query(pts)
        return d > 0.003
    col_un, sh_un = unexplained(col["faces"], "colour_centres"), unexplained(sh["faces"], "shading_centres")
    k["foreign_colour_faces"], k["foreign_colour_unexplained"] = col["count"], int(col_un.sum())
    k["shading_normal_faces"], k["shading_normal_unexplained"] = sh["count"], int(sh_un.sum())
    k["shading_normal_p99_deg"], k["shading_normal_p9999_deg"], k["shading_normal_max_deg"] = sh["p99_deg"], sh["p9999_deg"], sh["max_deg"]
    if k["foreign_colour_unexplained"]:
        viol.append("foreign_colour_faces")
    if k["shading_normal_unexplained"]:
        viol.append("shading_normal_faces")
    k["unexplained_centres"] = {"colour": cen_c[col["faces"]][col_un][:100].round(4).tolist(), "shading": cen_c[sh["faces"]][sh_un][:300].round(4).tolist()}
    if len(arr["F"]) > MAX_TRIANGLES:
        viol.append("triangle_budget")
    k["triangles"] = int(len(arr["F"]))
    cen = arr["P"][arr["F"]].mean(axis=1)
    reg = np.array(CEN.region_of(cen), object)
    dev = PF.sampled_deviation_mm(S, arr["P"], arr["F"], np.arange(len(arr["F"])))
    per = {}
    for r_ in sorted(set(reg)):
        m = reg == r_
        per[r_] = {"faces": int(m.sum()), "deviation_max_mm": round(float(dev[m].max()), 3), "foreign_colour_faces": int(col["faces"][m].sum()), "shading_normal_faces": int(sh["faces"][m].sum())}
    return {"ok": not viol, "violated": sorted(set(viol)), "keys": k, "report": res["report"], "regions": per, "colour": {x: col[x] for x in ("count", "samples", "samples_over_bound")}}


def run_build(out_dir, *, eps_mm=EPS_MM, iteration=1, dry_run=False) -> int:
    if not dry_run:
        assert_declared()
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = SU.load_surface()
    pl = plan(S, eps_mm=eps_mm, log=lambda *a: print(*a, flush=True))
    pf = whole_preflight(S, pl["arr"], pl["pins"])
    rec = {"schema": "relay-phase5-wholebody-build/1", "iteration": iteration, "eps_mm": eps_mm, "pins": pl["pins"], "qem": pl["qem"], "preflight": {"ok": pf["ok"], "violated": pf["violated"], "keys": pf["keys"], "regions": pf["regions"], "colour": pf["colour"],
           "report": {k: v for k, v in pf["report"].items() if not k.endswith("midpoints")}}, "elapsed_s": round(time.time() - t0, 1)}
    if dry_run or not pf["ok"]:
        rec["glb"] = None
        (out_dir / f"wholebody-build-{iteration}.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
        print(("DRY RUN" if dry_run else "PREFLIGHT FAILED") + ": no GLB written:", pf["violated"], json.dumps(pf["keys"], default=float), flush=True)
        return 0 if (dry_run and pf["ok"]) else 1
    glb = out_dir / f"wholebody-carrier-{iteration}.glb"
    sha = write_glb(pl["arr"], glb, {"synthetic_control": True, "calibration": True, "control_id": f"WHOLEBODY_iteration_{iteration}", "label": "phase5-wholebody", "not_a_relay_candidate": True, "source_sha256": SU.SOURCE_SHA})
    rec["glb"], rec["glb_sha256"] = str(glb), sha
    (out_dir / f"wholebody-build-{iteration}.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"glb_sha256": sha, "triangles": pf["keys"]["triangles"]}), flush=True)
    return 0


def write_glb(arr, out_glb, extras) -> str:
    from tools import relay_fidelity_calibrate as C
    model = C.Model.load(SU.SOURCE)
    model.P, model.Nn, model.U = arr["P"].astype(np.float32), arr["N"].astype(np.float32), arr["UV"].astype(np.float32)
    model.F, model.FM = arr["F"].astype(np.uint32), arr["FM"].astype(np.int32)
    model.node_name = "Relay_Carrier_WholeAvatar"
    return model.emit(str(out_glb), extras=extras)


def verify(candidate_glb, out_path) -> dict:
    """Independent post-write verification: re-read the GLB and re-run the whole-avatar preflight on ITS arrays."""
    from tools import relay_fidelity_calibrate as C
    assert_declared()
    t0 = time.time()
    S = SU.load_surface()
    m = C.Model.load(candidate_glb)
    F = m.F.astype(np.int64)
    P = m.P.astype(np.float64)
    arr = {"P": P[F].reshape(-1, 3), "F": np.arange(len(F) * 3).reshape(-1, 3), "UV": m.U[F].reshape(-1, 2).astype(np.float64), "N": m.Nn[F].reshape(-1, 3).astype(np.float64), "FM": m.FM,
           "cuv": m.U[F].astype(np.float64), "cn": m.Nn[F].astype(np.float64)}
    pf = whole_preflight(S, arr)
    src_img = C.Model.load(SU.SOURCE).images
    res = {"schema": "relay-phase5-wholebody-verification/1", "candidate_sha256": sha_file(candidate_glb), "source_sha256": SU.SOURCE_SHA, "ok": pf["ok"] and all(a == b for a, b in zip(m.images, src_img)), "textures_are_the_sources": bool(all(a == b for a, b in zip(m.images, src_img))),
           "preflight_from_file": {"ok": pf["ok"], "violated": pf["violated"], "keys": pf["keys"], "regions": pf["regions"], "colour": pf["colour"], "report": {k: v for k, v in pf["report"].items() if not k.endswith("midpoints")}}, "elapsed_s": round(time.time() - t0, 1)}
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"ok": res["ok"], "violated": pf["violated"], "keys": pf["keys"]}, default=float), flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--eps-mm", type=float, default=EPS_MM)
    b.add_argument("--iteration", type=int, default=1)
    b.add_argument("--dry-run", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--candidate", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        return run_build(a.out_dir, eps_mm=a.eps_mm, iteration=a.iteration, dry_run=a.dry_run)
    return 0 if verify(a.candidate, a.out)["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
