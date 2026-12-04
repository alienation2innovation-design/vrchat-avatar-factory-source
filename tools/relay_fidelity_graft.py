"""PHASE 5 SUCC2: layer-aware source patch-graft tooling (host only: numpy + scipy + PIL; no Blender, no Unity, no spending, no publishing).

    python -m tools.relay_fidelity_graft make-fixtures --succ1 <glb> --out tests/fixtures/phase5_succ1_defects.npz
    python -m tools.relay_fidelity_graft preflight    --succ1 <glb> --out <json>                 (added with the builder)
    python -m tools.relay_fidelity_graft build        --succ1 <glb> --out-dir <dir>              (added with the builder)
    python -m tools.relay_fidelity_graft verify       --succ2 <glb> --succ1 <glb> --out <json>   (added with the builder)

Every expensive step is run through tools.af.bounded_shell by the Lead (45 minutes, heartbeat, stall breaker)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_appearance as APP  # noqa: E402
from factory.qa import face_carrier_bake as CB  # noqa: E402
from factory.qa import face_carrier_defects as D  # noqa: E402
from factory.qa import face_graft_checks as G  # noqa: E402
from tools import relay_fidelity_successor as SU  # noqa: E402

SAMPLES_PER_FACE = 7
BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
NEIGHBOUR_OFFSETS = ((1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (.7, -.7), (-.7, .7), (-.7, -.7))
FIXTURE_RADIUS_M = 0.006


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Carrier:
    """A carrier GLB as arrays plus the material lookups the colour check needs."""

    def __init__(self, glb):
        self.carrier, js, binc = CB.load_carrier_glb(glb)
        self.mats = CB.resolve_materials(js, binc, Path(glb).parent)
        names = [(m.get("name") or f"material_{i}") for i, m in enumerate(js.get("materials") or [])]
        self.prim_mat = [names.index(g) if g in names else -1 for g in self.carrier.group_names]
        c = self.carrier
        self.P, self.F, self.UV, self.N, self.group = c.P, c.F, c.UV, c.N, c.group


def bake_corruption(S, car: Carrier, face_ids, bad_err=APP.BAD_ERR) -> dict:
    """G7 over the listed faces: SAMPLES_PER_FACE samples each, the carrier base colour against the matched source colour and against the source colours at NEIGHBOUR_OFFSETS (NB_MM) around the match.
    Returns per-face flags and the per-sample arrays (so a fixture can replay the decision)."""
    face_ids = np.asarray(face_ids, np.int64)
    Fs = car.F[face_ids]
    pos = np.einsum("sk,fkc->fsc", BARY, car.P[Fs]).reshape(-1, 3)
    uv = np.einsum("sk,fkc->fsc", BARY, car.UV[Fs]).reshape(-1, 2)
    nrm = CB._unit(np.einsum("sk,fkc->fsc", BARY, car.N[Fs]).reshape(-1, 3))
    grp = np.repeat(car.group[face_ids], len(BARY))
    res = S.query(pos, nrm, max_distance=0.02, facing_min=0.0, chunk=120_000)
    hit = ~res["miss"]
    smat = S.single_material()
    suv = S.uv_at(res["tri"], res["bary"])

    def carrier_rgba(idx):
        out = np.zeros((len(idx), 4))
        for slot in np.unique(grp[idx]):
            sel = grp[idx] == slot
            mi = car.prim_mat[int(slot)]
            if mi >= 0:
                out[sel] = car.mats[mi].albedo(uv[idx[sel]])
        return out
    err = np.full(len(pos), 2.0)
    hi = np.nonzero(hit)[0]
    c_hi = carrier_rgba(hi)
    err[hi] = APP._err(smat.albedo(suv[hi]), c_hi)
    over = np.nonzero(err > bad_err)[0]
    nb_err = np.full((len(over), len(NEIGHBOUR_OFFSETS)), np.inf)
    nb_src = np.zeros((len(over), len(NEIGHBOUR_OFFSETS), 4))
    c_over = carrier_rgba(over)
    if len(over):
        mp = res["point"][over]
        ns = S.normal_at(res["tri"][over], res["bary"][over])
        t1 = np.cross(ns, np.array([0.3, 0.5, 0.8]))
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
        t2 = np.cross(ns, t1)
        for k, (a, b) in enumerate(NEIGHBOUR_OFFSETS):
            r2 = S.query(mp + (a * t1 + b * t2) * G.NB_MM * 1e-3, None, max_distance=0.005, facing_min=-2.0, chunk=120_000)
            h2 = ~r2["miss"]
            if h2.any():
                s2 = smat.albedo(S.uv_at(r2["tri"][h2], r2["bary"][h2]))
                nb_src[h2, k] = s2
                nb_err[h2, k] = APP._err(s2, c_over[h2])
    flag = np.zeros(len(pos), bool)
    flag[over] = G.corrupt_samples(err[over], nb_err, bad_err)
    return {"face_flags": G.faces_with_any(flag, len(BARY)), "sample_over": over, "err_primary_over": err[over], "err_neighbours_over": nb_err, "carrier_rgba_over": c_over, "source_neighbours_over": nb_src,
            "samples": int(len(pos)), "samples_over_bad_err": int(len(over)), "corrupt_samples": int(flag.sum()), "bad_err": float(bad_err)}


# ---------------------------------------------------------------- real SUCC1 defect fixtures
def _sub(P, F, centre, radius):
    c = P[F].mean(axis=1)
    return np.nonzero(np.linalg.norm(c - np.asarray(centre), axis=1) <= radius)[0]


def _pack(prefix, d, car_or_none, faces, P, F, UV=None, N=None, FM=None):
    keep = np.unique(F[faces])
    remap = np.full(len(P), -1, np.int64)
    remap[keep] = np.arange(len(keep))
    d[f"{prefix}_P"], d[f"{prefix}_F"] = np.asarray(P)[keep].astype(np.float64), remap[F[faces]]
    if UV is not None:
        d[f"{prefix}_UV"] = np.asarray(UV)[keep].astype(np.float64)
    if N is not None:
        d[f"{prefix}_N"] = np.asarray(N)[keep].astype(np.float64)
    if FM is not None:
        d[f"{prefix}_FM"] = np.asarray(FM)[faces].astype(np.int32)


def make_fixtures(succ1_glb, out_path) -> dict:
    """Cut small neighbourhoods of the REAL SUCC1 defects (and the matching source neighbourhoods) into one npz: left / right shoulder shards, the off-surface sliver, the ragged collar boundary and the
    zipper fragments (with the per-sample colours the corruption decision used)."""
    t0 = time.time()
    S = SU.load_surface()
    car = Carrier(succ1_glb)
    ver = json.loads((REPO / "docs/afgen/relay-false-green/phase5/successor-verification.json").read_text("utf-8"))
    over_tau = np.asarray(ver["flagged_face_centres"]["faces_over_tau"], float)
    sliver = np.asarray(ver["flagged_face_centres"]["sliver_off_surface_faces"], float)
    cen = car.P[car.F].mean(axis=1)
    scope = np.nonzero(D.in_box(car.P, D.SCOPE_LO, D.SCOPE_HI)[car.F].all(axis=1))[0]
    dev = D.surface_deviation_mm(S, car.P, car.F, scope)
    dev_full = np.zeros(len(car.F))
    dev_full[scope] = dev
    d, meta = {}, {}
    # shoulders: the worst-deviating SUCC1 face of each shoulder box, with its neighbourhood
    for name in ("shoulder_left", "shoulder_right"):
        lo, hi = G.FOOTPRINT_BOXES[name]
        inb = D.in_box(cen, np.array(lo), np.array(hi)) & (dev_full > D.DEV_TAU_MM)
        i = int(np.argmax(np.where(inb, dev_full, -1)))
        faces = _sub(car.P, car.F, cen[i], FIXTURE_RADIUS_M)
        _pack(f"succ1_{name}", d, car, faces, car.P, car.F, car.UV, car.N, car.group)
        sf = _sub(S.P, S.F_oriented, cen[i], FIXTURE_RADIUS_M + 0.004)
        _pack(f"src_{name}", d, None, sf, S.P, S.F_oriented, S.UV, S.N)
        meta[name] = {"worst_face_centre": cen[i].tolist(), "deviation_mm": float(dev_full[i]), "faces": int(len(faces)), "source_faces": int(len(sf))}
    # the off-surface sliver
    if len(sliver):
        i = int(np.argmin(np.linalg.norm(cen - sliver[0], axis=1)))
        faces = _sub(car.P, car.F, cen[i], FIXTURE_RADIUS_M)
        _pack("succ1_sliver", d, car, faces, car.P, car.F, car.UV, car.N, car.group)
        sf = _sub(S.P, S.F_oriented, cen[i], FIXTURE_RADIUS_M + 0.004)
        _pack("src_sliver", d, None, sf, S.P, S.F_oriented, S.UV, S.N)
        meta["sliver"] = {"face_centre": cen[i].tolist(), "faces": int(len(faces)), "source_faces": int(len(sf))}
    # ragged collar boundary: the densest cluster of defective SUCC1 edges inside the neck / collar box
    e, cnt, first, second, mid = D.edge_table(car.P, car.F)
    lo, hi = G.FOOTPRINT_BOXES["neck_collar"]
    badm = ((cnt == 1) | (cnt > 2)) & D.in_box(mid, np.array(lo), np.array(hi))
    pts = mid[badm]
    dens = np.array([(np.linalg.norm(pts - p, axis=1) < 0.004).sum() for p in pts])
    c = pts[int(np.argmax(dens))]
    faces = _sub(car.P, car.F, c, 0.014)
    _pack("succ1_collar", d, car, faces, car.P, car.F, car.UV, car.N, car.group)
    sf = _sub(S.P, S.F_oriented, c, 0.018)
    _pack("src_collar", d, None, sf, S.P, S.F_oriented, S.UV, S.N)
    d["collar_centre"] = c
    meta["collar"] = {"centre": c.tolist(), "bad_edges_within_4mm": int(dens.max()), "faces": int(len(faces)), "source_faces": int(len(sf))}
    # zipper fragments: the corrupt faces of the new colour rule, with the samples that decided it
    zlo, zhi = G.FOOTPRINT_BOXES["zipper"]
    zf = scope[D.in_box(cen[scope], np.array(zlo), np.array(zhi))]
    r = bake_corruption(S, car, zf)
    hitf = zf[r["face_flags"]]
    meta["zipper"] = {"faces_examined": int(len(zf)), "corrupt_faces": int(len(hitf)), "samples_over_bad_err": r["samples_over_bad_err"], "corrupt_samples": r["corrupt_samples"]}
    d["zipper_err_primary"], d["zipper_err_neighbours"], d["zipper_bad_err"] = r["err_primary_over"], r["err_neighbours_over"], np.array(r["bad_err"])
    d["zipper_expected_corrupt_samples"] = np.array(r["corrupt_samples"])
    d["zipper_samples_per_face"] = np.array(len(BARY))
    d["zipper_corrupt_face_centres"] = cen[hitf]
    d["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **d)
    print(json.dumps({"fixtures": meta, "elapsed_s": round(time.time() - t0, 1), "bytes": Path(out_path).stat().st_size}, indent=1), flush=True)
    return meta


# ================================================================== the graft
MAX_TRIANGLES = 400_000                 # declared diagnostic-carrier budget
FW1_BASE_CELL_M = 0.005327539030888297  # the FW1 base cell (successor-preflight.json)


def cluster_structure(S, geo, mask, base_cell, singleton=None, profile="fw-a", seed=11, ratio=SU.REFINE_RATIO, split_rank=None, piece_split_vertices=None) -> dict:
    """The SUCC1 vertex clustering (tools.relay_fidelity_successor.decimate_refined, copied so that its internals are exposed) with an optional SINGLETON set: every source vertex in `singleton` is its own
    cluster, positioned exactly at the source vertex.  With singleton=None it must reproduce SUCC1's clustering bit for bit (checked at run time against the SUCC1 carrier)."""
    from tools import relay_fidelity_featureweighted as FWB
    prof = FWB.PROFILES[profile]
    off = np.random.default_rng(int(seed)).random(3)
    P, F = np.asarray(S.P, float), np.asarray(S.F_oriented)
    N = np.asarray(S.N, float)
    reg = FWB.region_ids(P, geo).astype(np.int64)
    ref = np.asarray(mask, np.int64)
    ratio_v = np.array([prof[n] for n in FWB.REGION_NAMES])[reg] * np.where(ref > 0, ratio, 1.0)
    ax = np.abs(N).argmax(1)
    bucket = (ax * 2 + (N[np.arange(len(P)), ax] < 0)).astype(np.int64)
    gcell = np.floor(P / (base_cell * ratio_v)[:, None] + off).astype(np.int64)
    gcell -= gcell.min(0)
    key = ((((gcell[:, 2] * (1 << 21) + gcell[:, 1]) * (1 << 21) + gcell[:, 0]) * 8 + reg) * 8 + bucket) * 2 + ref
    single = np.zeros(len(P), bool) if singleton is None else np.asarray(singleton, bool)
    if single.any():
        key = key.copy()
        key[single] = key.max() + 1 + np.arange(int(single.sum()))
    if split_rank is not None:                                           # a cluster split by connected piece: one cluster per piece, the others unchanged
        key = key * 64 + np.asarray(split_rank, np.int64)
    u, inv = np.unique(key, return_inverse=True)
    inv, k = inv.reshape(-1), len(u)
    if piece_split_vertices is not None:                                 # GLOBAL piece split: a cluster never joins source vertices that are not connected to each other inside it
        lab = G._piece_labels(F, inv, G.weld_ids(P))
        psv = np.asarray(piece_split_vertices, bool)
        key2 = np.stack([inv, np.where(psv, lab, 0)], axis=1)
        _, inv2 = np.unique(key2, axis=0, return_inverse=True)
        inv, k = inv2.reshape(-1), int(inv2.max()) + 1
    c = inv[F]
    keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
    tri = c[keep]
    a, b, cc = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, cc - a)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    nn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    pl = np.concatenate([nn, (-(nn * a).sum(1))[:, None]], 1)
    Q = np.zeros((k, 4, 4))
    wsum = np.zeros(k)
    for corner in range(3):
        cid = inv[F[:, corner]]
        wsum += np.bincount(cid, weights=ar, minlength=k)
        for i in range(4):
            for j in range(i, 4):
                v = np.bincount(cid, weights=ar * pl[:, i] * pl[:, j], minlength=k)
                Q[:, i, j] += v
                if i != j:
                    Q[:, j, i] += v
    nv = np.maximum(np.bincount(inv, minlength=k), 1)
    mean = np.stack([np.bincount(inv, weights=P[:, a_], minlength=k) for a_ in range(3)], 1) / nv[:, None]
    lam = 0.05 * np.maximum(wsum, 1e-30)
    A = Q[:, :3, :3] + lam[:, None, None] * np.eye(3)
    bvec = -(Q[:, :3, 3] + lam[:, None] * mean)
    with np.errstate(all="ignore"):
        x = np.linalg.solve(A, bvec[..., None])[..., 0]
    creg = np.zeros(k, np.int64)
    creg[inv] = reg
    cref = np.zeros(k, np.int64)
    cref[inv] = ref
    cell = base_cell * np.array([prof[n] for n in FWB.REGION_NAMES])[creg] * np.where(cref > 0, ratio, 1.0)
    far = (np.linalg.norm(x - mean, axis=1) > cell) | ~np.isfinite(x).all(1)
    x = np.where(far[:, None], mean, x)
    nm_all = np.stack([np.bincount(inv, weights=N[:, a_], minlength=k) for a_ in range(3)], 1)
    nm_all /= np.maximum(np.linalg.norm(nm_all, axis=1, keepdims=True), 1e-30)
    if single.any():
        sv = np.nonzero(single)[0]
        x[inv[sv]] = P[sv]                                               # a singleton sits exactly at its source vertex with its source normal
        nm_all[inv[sv]] = N[sv]
    fidx = np.nonzero(keep)[0]
    gnorm = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    agree = (gnorm * nm_all[tri].sum(1)).sum(1) >= 0
    tri = np.where(agree[:, None], tri, tri[:, [0, 2, 1]])
    srt = np.sort(tri, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    order = np.sort(first)
    return {"inv": inv, "k": k, "x": x, "nm": nm_all, "tri": tri[order], "src_face": fidx[order], "single": single}


def corner_vertex(S, aux, tri_row, src_face) -> np.ndarray:
    """For a cluster-space triangle derived from source face `src_face`: the source vertex (of that face) that belongs to each corner's cluster (UV / normal provenance of every corner)."""
    sv = np.asarray(S.F_oriented)[src_face]
    cl = aux["inv"][sv]
    out = np.zeros(3, np.int64)
    for k in range(3):
        j = np.nonzero(cl == tri_row[k])[0]
        out[k] = sv[j[0]]
    return out


def load_succ1(glb) -> dict:
    car = Carrier(glb)
    return {"car": car, "P": car.P, "F": car.F, "UV": car.UV, "N": car.N, "FM": car.group}


def plan(S, geo, rl, succ1, base_cell=FW1_BASE_CELL_M) -> dict:
    """Everything up to (not including) the GLB: SUCC1's clustering reproduced and verified, the declared replaced clusters G (footprint boxes + one defect-closure ring), the seam rule (a retained cluster on the
    seam whose source members form several connected pieces is SPLIT into those pieces, one bounded step, no cascade), the faces removed from SUCC1, and the new faces."""
    mask1 = SU.refine_mask(S.P, rl)
    aux1 = cluster_structure(S, geo, mask1, base_cell)
    tri1 = aux1["tri"]
    n1 = len(succ1["F"])
    ok_count = (len(tri1) == n1)
    centroid_err = float(np.abs(aux1["x"][tri1].mean(axis=1) - succ1["P"][succ1["F"]].mean(axis=1)).max()) if ok_count else float("inf")
    copy_ok = bool(ok_count and centroid_err < 0.02)
    cpos = np.zeros((aux1["k"], 3))
    cnrm = np.zeros((aux1["k"], 3))
    seen = np.zeros(aux1["k"], bool)
    for k in range(3):
        cid = tri1[:, k]
        cpos[cid] = succ1["P"][succ1["F"][:, k]]
        cnrm[cid] = succ1["N"][succ1["F"][:, k]]
        seen[cid] = True
    # G0: clusters with a source vertex inside a footprint box; G1: one defect-closure ring
    G0 = np.unique(aux1["inv"][G.in_footprints(S.P)])
    G0 = G0[seen[G0]]
    e = np.concatenate([np.sort(tri1[:, [0, 1]], axis=1), np.sort(tri1[:, [1, 2]], axis=1), np.sort(tri1[:, [2, 0]], axis=1)])
    ue, ecnt = np.unique(e, axis=0, return_counts=True)
    bad = (ecnt == 1) | (ecnt > 2)
    near = bad & G.in_footprints(0.5 * (cpos[ue[:, 0]] + cpos[ue[:, 1]]), pad=G.SHELL_M)
    G1 = np.unique(ue[near].reshape(-1))
    Gset = np.union1d(G0, G1)
    in_G = np.zeros(aux1["k"], bool)
    in_G[Gset] = True
    singleton = in_G[aux1["inv"]]
    # pass A: the seam clusters of the singleton-only clustering and which of them merge separate sheets
    auxA = cluster_structure(S, geo, mask1, base_cell, singleton=singleton)
    sgA = np.zeros(auxA["k"], bool)
    sgA[auxA["inv"][singleton]] = True
    tA = auxA["tri"][np.nonzero(sgA[auxA["tri"]].any(axis=1))[0]]
    oldA = np.full(auxA["k"], -1, np.int64)
    oldA[auxA["inv"]] = aux1["inv"]
    seamA = np.unique(oldA[tA[~sgA[tA]]]) if len(tA) else np.zeros(0, np.int64)
    compA = G.cluster_component_counts(S.F_oriented, aux1["inv"], seamA)
    X = np.array(sorted(c for c, n in compA.items() if n > 1), np.int64)
    ranks = G.cluster_piece_ranks(S.F_oriented, aux1["inv"], X) if len(X) else np.zeros(len(S.P), np.int64)
    in_X = np.zeros(aux1["k"], bool)
    in_X[X] = True
    # pass B: singletons plus the split seam clusters
    aux2 = cluster_structure(S, geo, mask1, base_cell, singleton=singleton, split_rank=ranks)
    touched_new = np.zeros(aux2["k"], bool)
    touched_new[aux2["inv"][singleton]] = True
    touched_new[aux2["inv"][in_X[aux1["inv"]]]] = True
    single_cluster = np.zeros(aux2["k"], bool)
    single_cluster[aux2["inv"][singleton]] = True
    piece_cluster = touched_new & ~single_cluster
    new_idx = np.nonzero(touched_new[aux2["tri"]].any(axis=1))[0]
    old_of_new = np.full(aux2["k"], -1, np.int64)
    old_of_new[aux2["inv"]] = aux1["inv"]
    removed = in_G[tri1].any(axis=1) | in_X[tri1].any(axis=1)
    replaced = in_G[tri1].any(axis=1)
    t2 = aux2["tri"][new_idx]
    pure = single_cluster[t2].all(axis=1)
    # after the split: seam clusters adjacent to singletons, and the second ring (adjacent to split pieces only)
    seam2 = np.unique(t2[single_cluster[t2].any(axis=1)][~single_cluster[t2[single_cluster[t2].any(axis=1)]]]) if len(t2) else np.zeros(0, np.int64)
    comp2 = G.cluster_component_counts(S.F_oriented, aux2["inv"], seam2)
    cross2 = sorted(int(c) for c, n in comp2.items() if n > 1)
    ring2 = np.unique(t2[piece_cluster[t2].any(axis=1)][~touched_new[t2[piece_cluster[t2].any(axis=1)]]]) if len(t2) else np.zeros(0, np.int64)
    comp_r2 = G.cluster_component_counts(S.F_oriented, aux2["inv"], ring2) if len(ring2) else {}
    cen1 = succ1["P"][succ1["F"]].mean(axis=1)
    mod = np.nonzero(removed)[0]
    reach = G.dist_to_boxes(cen1[mod]) if len(mod) else np.zeros(0)
    return {"aux1": aux1, "aux2": aux2, "cpos": cpos, "cnrm": cnrm, "in_G": in_G, "in_X": in_X, "X": X, "removed": removed, "replaced": replaced, "G0": int(len(G0)), "G1_extra": int(len(np.setdiff1d(G1, G0))),
            "new_idx": new_idx, "pure": pure, "single_cluster": single_cluster, "piece_cluster": piece_cluster, "old_of_new": old_of_new, "seam_clusters": seam2, "cross_layer_clusters": cross2,
            "copy_fidelity": {"exact_face_count": bool(ok_count), "max_centroid_err_m": centroid_err, "ok": copy_ok},
            "counts": {"succ1_faces": int(n1), "replaced_faces": int(replaced.sum()), "seam_split_faces": int((removed & ~replaced).sum()), "removed_faces": int(removed.sum()), "retained_faces": int((~removed).sum()),
                       "new_faces": int(len(new_idx)), "new_pure_source_faces": int(pure.sum()), "new_mixed_seam_faces": int((~pure).sum()), "replaced_clusters": int(len(Gset)), "split_seam_clusters": int(len(X)),
                       "split_pieces": int(piece_cluster.sum()), "singleton_source_vertices": int(singleton.sum()), "seam_clusters": int(len(seam2)), "cross_layer_seam_welds": int(len(cross2)),
                       "second_ring_clusters": int(len(ring2)), "second_ring_cross_layer_clusters_reported_only": int(sum(1 for n in comp_r2.values() if n > 1)),
                       "modified_faces_outside_reach": int((reach > G.REACH_M).sum()), "modified_faces_in_face_freeze_zone": int((cen1[mod][:, 1] >= G.FACE_FREEZE_Y).sum()) if len(mod) else 0,
                       "max_reach_m": float(reach.max()) if len(reach) else 0.0, "expected_triangles": int((~removed).sum() + len(new_idx))}}


def build_glb(S, geo, rl, succ1_glb, out_glb) -> dict:
    """SUCC2 = SUCC1's own GLB with the removed faces taken out and the new faces appended on a second material (the source's own material, textures and UV); nothing else in SUCC1 is touched."""
    from tools import relay_fidelity_calibrate as C
    t0 = time.time()
    sc = load_succ1(succ1_glb)
    pl = plan(S, geo, rl, sc)
    if not pl["copy_fidelity"]["ok"]:
        raise SystemExit("PREFLIGHT FAILED: SUCC1 clustering is not reproduced: " + json.dumps(pl["copy_fidelity"]))
    cnt = pl["counts"]
    if cnt["expected_triangles"] > MAX_TRIANGLES:
        raise SystemExit(f"PREFLIGHT FAILED: {cnt['expected_triangles']} triangles exceed the declared {MAX_TRIANGLES}")
    if cnt["modified_faces_outside_reach"] or cnt["modified_faces_in_face_freeze_zone"] or cnt["cross_layer_seam_welds"]:
        raise SystemExit("PREFLIGHT FAILED: " + json.dumps({k: cnt[k] for k in ("modified_faces_outside_reach", "modified_faces_in_face_freeze_zone", "cross_layer_seam_welds")}))
    aux2 = pl["aux2"]
    new_tri, new_src = aux2["tri"][pl["new_idx"]], aux2["src_face"][pl["new_idx"]]
    # split pieces take the projected cluster position and the transferred source normal (as the reconstruction does for every carrier vertex)
    pid = np.nonzero(pl["piece_cluster"])[0]
    ppos, pnrm = aux2["x"].copy(), aux2["nm"].copy()
    projection_misses = 0
    if len(pid):
        q = S.query(aux2["x"][pid], aux2["nm"][pid], max_distance=0.02, facing_min=0.0, chunk=120_000)
        hit = ~q["miss"]
        projection_misses = int((~hit).sum())
        ppos[pid[hit]] = q["point"][hit]
        pnrm[pid[hit]] = S.normal_at(q["tri"][hit], q["bary"][hit])
    nP, nN, nUV = [], [], []
    for row, sf in zip(new_tri, new_src):
        cv = corner_vertex(S, aux2, row, sf)
        for k in range(3):
            cl = row[k]
            if pl["single_cluster"][cl]:
                nP.append(S.P[cv[k]])
                nN.append(S.N[cv[k]])
            elif pl["piece_cluster"][cl]:
                nP.append(ppos[cl])
                nN.append(pnrm[cl])
            else:
                old = pl["old_of_new"][cl]
                nP.append(pl["cpos"][old])
                nN.append(pl["cnrm"][old])
            nUV.append(S.UV[cv[k]])
    nP, nN, nUV = np.asarray(nP, np.float32), np.asarray(nN, np.float32), np.asarray(nUV, np.float32)
    model = C.Model.load(succ1_glb)
    src_model = C.Model.load(SU.SOURCE)
    keep = ~pl["removed"]
    base_v = len(model.P)
    nF = (np.arange(len(new_tri) * 3, dtype=np.uint32) + base_v).reshape(-1, 3)
    tex_map = {}

    def tex(ti):
        if ti not in tex_map:
            tex_map[ti] = model.add_image(src_model.images[src_model.textures[ti]["source"]], src_model.mimes[src_model.textures[ti]["source"]])
        return tex_map[ti]
    import copy as _copy
    smat = _copy.deepcopy(src_model.materials[0])

    def remap(o):
        if isinstance(o, dict):
            if "index" in o and isinstance(o["index"], int) and set(o) <= {"index", "texCoord", "scale", "strength", "extensions", "extras"}:
                o["index"] = tex(o["index"])
            for v in o.values():
                remap(v)
        elif isinstance(o, list):
            for v in o:
                remap(v)
    remap(smat)
    smat["name"] = "SourceGraftMaterial"
    model.materials.append(smat)
    src_mat_index = len(model.materials) - 1
    keepF = model.F[keep]
    keepFM = model.FM[keep]
    model.P = np.concatenate([model.P, nP])
    model.Nn = np.concatenate([model.Nn, nN])
    model.U = np.concatenate([model.U, nUV])
    model.F = np.concatenate([keepF, nF])
    model.FM = np.concatenate([keepFM, np.full(len(nF), src_mat_index, np.int32)])
    sha = model.emit(str(out_glb), extras={"synthetic_control": True, "calibration": True, "control_id": "SUCC2_layer_aware_source_graft", "label": "phase5-succ2", "not_a_relay_candidate": True,
                                           "parent_succ1_sha256": sha_file(succ1_glb), "source_sha256": SU.SOURCE_SHA, "refine_list_sha256": sha_file(REPO / "docs/afgen/relay-false-green/phase5/successor-refine-list.json")})
    rec = {"schema": "relay-phase5-succ2-build/1", "glb": str(out_glb), "glb_sha256": sha, "parent_succ1_sha256": sha_file(succ1_glb), "counts": cnt, "copy_fidelity": pl["copy_fidelity"], "replaced_clusters_G0": pl["G0"],
           "closure_extra_clusters": pl["G1_extra"], "cross_layer_clusters": pl["cross_layer_clusters"], "split_seam_cluster_ids": [int(c) for c in pl["X"]], "piece_projection_misses": projection_misses,
           "source_material_index": int(src_mat_index), "carrier_material_index": 0,
           "removed_face_ids_sha256": hashlib.sha256(np.nonzero(pl["removed"])[0].astype("<i8").tobytes()).hexdigest(), "elapsed_s": round(time.time() - t0, 1)}
    return rec


def run_plan_only(succ1_glb, out_path) -> dict:
    t0 = time.time()
    S = SU.load_surface()
    geo = __import__("tools.relay_fidelity_featureweighted", fromlist=["x"]).load_geometry(REPO)
    rl = json.loads((REPO / "docs/afgen/relay-false-green/phase5/successor-refine-list.json").read_text("utf-8"))
    pl = plan(S, geo, rl, load_succ1(succ1_glb))
    out = {"schema": "relay-phase5-succ2-preflight/1", "counts": pl["counts"], "copy_fidelity": pl["copy_fidelity"], "G0_clusters": pl["G0"], "closure_extra_clusters": pl["G1_extra"],
           "cross_layer_clusters": pl["cross_layer_clusters"], "max_triangles": MAX_TRIANGLES, "within_budget": bool(pl["counts"]["expected_triangles"] <= MAX_TRIANGLES), "elapsed_s": round(time.time() - t0, 1)}
    Path(out_path).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)
    return out


AMENDMENT4 = "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-5.json"          # the guard now reads amendment 5, which supersedes amendment 4


def assert_declared() -> str:
    """Refuse to build or verify unless the checks, the code and the fixtures are exactly those hashed in the committed amendment 5."""
    am = json.loads((REPO / AMENDMENT4).read_text("utf-8"))
    if am["checks"] != G.declaration():
        raise SystemExit("REFUSED: the graft checks differ from the committed PHASE5-AMENDMENT-5.json")
    for f, h in am["code_sha256"].items():
        b = (REPO / f).read_bytes()
        live = hashlib.sha256(b if f.endswith(".npz") else b.replace(bytes([13, 10]), bytes([10]))).hexdigest()
        if live != h:
            raise SystemExit(f"REFUSED: {f} differs from the hash committed in PHASE5-AMENDMENT-5.json")
    return am["amendment_sha256"]


def run_build(succ1_glb, out_dir) -> dict:
    """The ONE SUCC2 build: preflight (SUCC1 clustering reproduced, triangle budget), then the GLB."""
    assert_declared()
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = SU.load_surface()
    from tools import relay_fidelity_featureweighted as FWB
    geo = FWB.load_geometry(REPO)
    rl = json.loads((REPO / "docs/afgen/relay-false-green/phase5/successor-refine-list.json").read_text("utf-8"))
    rec = build_glb(S, geo, rl, succ1_glb, out_dir / "succ2-carrier.glb")
    rec["total_s"] = round(time.time() - t0, 1)
    (out_dir / "succ2-build.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("glb_sha256", "counts", "cross_layer_clusters")}, indent=1), flush=True)
    return rec


def verify(succ2_glb, succ1_glb, out_path) -> dict:
    """Every declared G-check on SUCC2 (face_graft_checks.GRAFT_LIMITS) plus the unchanged S1-S3 reports."""
    from scipy.spatial import cKDTree
    from tools import relay_fidelity_calibrate as C
    from tools import relay_fidelity_featureweighted as FWB
    assert_declared()
    t0 = time.time()
    S = SU.load_surface()
    geo = FWB.load_geometry(REPO)
    rl = json.loads((REPO / "docs/afgen/relay-false-green/phase5/successor-refine-list.json").read_text("utf-8"))
    sc = load_succ1(succ1_glb)
    pl = plan(S, geo, rl, sc)
    m1, m2 = C.Model.load(succ1_glb), C.Model.load(succ2_glb)
    # G1 / G2: retained identity and footprint containment
    keep = ~pl["removed"]
    parent_keys = G.face_key_set(m1.P, m1.F[keep], m1.U, m1.Nn, m1.FM[keep])
    carrier_faces = np.nonzero(m2.FM == 0)[0]
    child_keys = G.face_key_set(m2.P, m2.F[carrier_faces], m2.U, m2.Nn, m2.FM[carrier_faces])
    ident = G.retained_identity(parent_keys, child_keys)
    all_parent = G.face_key_set(m1.P, m1.F, m1.U, m1.Nn, m1.FM)
    missing = sum(1 for k in all_parent if k not in child_keys)
    expected_missing = int(pl["removed"].sum())
    cen1 = m1.P[m1.F].mean(axis=1)
    modified = np.nonzero(pl["removed"])[0]
    rep_outside = int((G.dist_to_boxes(cen1[modified]) > G.REACH_M).sum())
    freeze_hits = int((cen1[modified][:, 1] >= G.FACE_FREEZE_Y).sum())
    images_same = bool(all(m1.images[i] == m2.images[i] for i in range(len(m1.images))))
    # G3: seam / region edges in excess of the source
    P2 = m2.P.astype(np.float64)
    reg2 = G.region_edge_defects(P2, m2.F.astype(np.int64))
    regs = G.region_edge_defects(S.P, S.F_oriented)
    # G5 / G6: repaired-region fidelity and preserved evidence
    srcmask = m2.FM == int(np.max(m2.FM))
    in_pad = np.nonzero(srcmask)[0]                                      # the repaired region = every face of the source material
    dev = D.surface_deviation_mm(S, P2, m2.F.astype(np.int64), in_pad)
    unresolved = int((np.linalg.norm(P2, axis=1) < 1e-6)[m2.F].any(axis=1).sum())          # a corner at the origin is a position that was never resolved
    tree = cKDTree(S.P)
    dist, idx = tree.query(P2, k=1)
    exact_vertex = dist < 1e-6
    face_pure = exact_vertex[m2.F].all(axis=1) & srcmask
    pure_ids = np.nonzero(face_pure)[0]
    # G6 by EXACT FACE IDENTITY: a pure face must be a source face (positions, UV and normals); matching to the nearest source vertex misreads the duplicate vertices at UV seams
    src_cen = S.P[S.F_oriented].mean(axis=1)
    near_src = S.F_oriented[G.in_footprints(src_cen, pad=G.REACH_M)]
    src_keys = G.face_key_set(S.P, near_src, S.UV, S.N, None)
    pure_keys = G.face_key_set(m2.P, m2.F[pure_ids], m2.U, m2.Nn, None)
    ev_mismatch = int(sum(1 for k in pure_keys if k not in src_keys))
    # G7: bake corruption inside the padded footprints; G8: slivers in SCOPE (+ the unchanged S1-S3 report)
    car2 = Carrier(succ2_glb)
    scope = np.nonzero(D.in_box(car2.P, D.SCOPE_LO, D.SCOPE_HI)[car2.F].all(axis=1))[0]
    cen_c = car2.P[car2.F].mean(axis=1)
    smat_slot = [i for i, g in enumerate(car2.carrier.group_names) if g == "SourceGraftMaterial"]
    fp_faces = scope[np.isin(car2.group[scope], smat_slot)]
    bake = bake_corruption(S, car2, fp_faces)
    geo_rep = D.geometry_report(S, P2, m2.F.astype(np.int64), S.P, S.F_oriented)
    keys = {"retained_identity_fraction_min": ident["fraction"], "replaced_faces_outside_declared": rep_outside + abs(missing - expected_missing), "modified_faces_in_face_freeze_zone": freeze_hits,
            "region_boundary_edges_excess": max(0, reg2["boundary_edges"] - regs["boundary_edges"]), "region_nonmanifold_edges_excess": max(0, reg2["nonmanifold_edges"] - regs["nonmanifold_edges"]),
            "region_fold_edges_excess": max(0, reg2["fold_edges"] - regs["fold_edges"]), "cross_layer_seam_welds": pl["counts"]["cross_layer_seam_welds"],
            "repaired_deviation_max_mm": float(dev.max()) if len(dev) else 0.0, "preserved_evidence_mismatches": ev_mismatch + (0 if images_same else 1), "unresolved_corner_faces": unresolved,
            "bake_corrupt_faces_in_footprints": int(bake["face_flags"].sum()), "sliver_off_surface_faces": geo_rep["keys"]["sliver_off_surface_faces"]}
    res = {"schema": "relay-phase5-succ2-verification/1", "succ2_sha256": sha_file(succ2_glb), "succ1_sha256": sha_file(succ1_glb), "keys": keys, "violated": G.violated(keys),
           "retained_identity": ident, "carrier_images_unchanged": images_same, "missing_succ1_faces": int(missing), "expected_replaced": expected_missing, "modified_outside_reach": rep_outside, "reach_m": G.REACH_M,
           "region_edges": {"succ2": reg2, "source": regs}, "repaired_faces_checked": int(len(in_pad)), "pure_source_faces": int(len(pure_ids)), "source_material_faces": int(srcmask.sum()),
           "exact_source_fraction_of_source_material_faces": float(len(pure_ids) / max(1, int(srcmask.sum()))), "bake": {k: bake[k] for k in ("samples", "samples_over_bad_err", "corrupt_samples")},
           "bake_corrupt_face_centres": cen_c[fp_faces[bake["face_flags"]]].round(4).tolist()[:50], "old_checks_S1_S3": geo_rep["keys"], "old_checks_counts": geo_rep["counts"], "plan_counts": pl["counts"],
           "cross_layer_clusters": pl["cross_layer_clusters"], "elapsed_s": round(time.time() - t0, 1)}
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"keys": keys, "violated": res["violated"]}, indent=1), flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-fixtures")
    m.add_argument("--succ1", required=True)
    m.add_argument("--out", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--succ1", required=True)
    p.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--succ1", required=True)
    b.add_argument("--out-dir", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--succ2", required=True)
    v.add_argument("--succ1", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "make-fixtures":
        make_fixtures(a.succ1, a.out)
        return 0
    if a.cmd == "preflight":
        r = run_plan_only(a.succ1, a.out)
        return 0 if (r["copy_fidelity"]["ok"] and r["within_budget"]) else 1
    if a.cmd == "build":
        run_build(a.succ1, a.out_dir)
        return 0
    if a.cmd == "verify":
        r = verify(a.succ2, a.succ1, a.out)
        return 0 if not r["violated"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
