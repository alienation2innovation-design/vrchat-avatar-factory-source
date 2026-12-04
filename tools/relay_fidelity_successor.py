"""PHASE 5 successor carrier tooling (amendment 2): evidence run of the acceptance checks on a carrier, the refinement list, the single successor build and its verification.  Host only: numpy + scipy
+ PIL; no Blender, no Unity, no spending, no publishing.

    python -m tools.relay_fidelity_successor evidence --carrier <FW1 carrier.glb> --out <json>
    python -m tools.relay_fidelity_successor build    --refine <refine.json> --out-dir <dir>      (added after the evidence run is committed)
    python -m tools.relay_fidelity_successor verify   --carrier <glb> --out <json>

Every expensive step is run through tools.af.bounded_shell by the Lead (45 minutes, heartbeat, stall breaker)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_appearance as APP  # noqa: E402
from factory.qa import face_carrier_bake as CB  # noqa: E402
from factory.qa import face_carrier_defects as D  # noqa: E402
from tools import relay_fidelity_featureweighted as FWB  # noqa: E402

SOURCE = Path(r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb")
SOURCE_SHA = "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
AMENDMENT2 = "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-2.json"
BAKE_SAMPLES = 400_000
CLUSTER_MERGE_M, BALL_MARGIN_M, BALL_MIN_M = 0.012, 0.008, 0.010
CANTHUS_RADIUS_M, CANTHUS_OFFSET_M = 0.014, 0.017
SITES = {                                         # where each Codex-confirmed defect lives: used ONLY to report whether a check flagged something there
    "D1_canthus_left": ("ball", "left"), "D1_canthus_right": ("ball", "right"),
    "D2_cheek_ear": ("box", (-0.115, 0.700, -0.12), (0.115, 0.830, 0.10)),
    "D3_neck_collar": ("collar",), "D4_shoulders": ("box", (-0.20, 0.50, -0.15), (0.20, 0.668, 0.15))}


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canthus_centres(geo) -> dict:
    """Outer canthus of each eye: CANTHUS_OFFSET_M outward (away from the eye midpoint) along the eye line from the eyeball centre."""
    out = {}
    for side in ("left", "right"):
        e = np.asarray(geo["eyes"][side], float)
        outward = np.sign(e[0] - geo["eye_mid_x"]) * np.array([1.0, 0.0, 0.0])
        out[side] = e + outward * CANTHUS_OFFSET_M
    return out


def load_surface(source_path=SOURCE):
    if sha_file(source_path) != SOURCE_SHA:
        raise SystemExit("REFUSED: the Meshy source does not match its bound sha256")
    return CB.SourceSurface.from_glb(source_path)


def bake_report(S, glb_path, n=BAKE_SAMPLES, seed=7) -> dict:
    """S4: base-colour comparison of area-weighted carrier samples inside SCOPE (the same sampling, query and colour error as face_carrier_bake.measure_channels), then the patch rule."""
    st = CB.Settings()
    carrier, js, binc = CB.load_carrier_glb(glb_path)
    mats = CB.resolve_materials(js, binc, Path(glb_path).parent)
    names = [(m.get("name") or f"material_{i}") for i, m in enumerate(js.get("materials") or [])]
    prim_mat = [names.index(g) if g in names else -1 for g in carrier.group_names]
    Nc = carrier.N if carrier.N is not None else CB.welded_normals(carrier)
    scope = np.nonzero(D.in_box(carrier.P, D.SCOPE_LO, D.SCOPE_HI)[carrier.F].all(axis=1))[0]
    Fs = carrier.F[scope]
    tri, bary = CB._surface_samples(carrier.P, Fs, n, seed)
    f3 = Fs[tri]
    pos = np.einsum("kj,kjc->kc", bary, carrier.P[f3])
    nrm = CB._unit(np.einsum("kj,kjc->kc", bary, Nc[f3]))
    uv = np.einsum("kj,kjc->kc", bary, carrier.UV[f3])
    grp = carrier.group[scope][tri]
    res = S.query(pos, nrm, max_distance=st.max_distance, facing_min=(st.facing_min if st.facing_mode == "require" else -2.0), eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos, chunk=st.chunk)
    hit = ~res["miss"]
    smat = S.single_material()
    suv = S.uv_at(res["tri"], res["bary"])
    err = np.full(len(pos), 2.0)
    hi = np.nonzero(hit)[0]
    s_alb = smat.albedo(suv[hi])
    c_alb = np.zeros_like(s_alb)
    for slot in np.unique(grp[hi]):
        sel = grp[hi] == slot
        mi = prim_mat[int(slot)]
        if mi >= 0:
            c_alb[sel] = mats[mi].albedo(uv[hi[sel]])
    err[hi] = APP._err(s_alb, c_alb)
    bad = ~hit | (err > APP.BAD_ERR)
    out = D.bake_patches(pos, bad)
    out.update({"samples": int(len(pos)), "bad_fraction": float(bad.mean()), "miss_fraction": float((~hit).mean()), "bad_err": float(APP.BAD_ERR)})
    return out


def cluster_points(pts, merge=CLUSTER_MERGE_M):
    pts = np.asarray(pts, float).reshape(-1, 3)
    if len(pts) == 0:
        return []
    lab = np.ones(1, int) if len(pts) == 1 else fcluster(linkage(pts, "single"), merge, criterion="distance")
    out = []
    for k in np.unique(lab):
        m = pts[lab == k]
        c = m.mean(axis=0)
        out.append({"centre": [round(float(v), 5) for v in c], "members": int(len(m)), "extent_m": float(np.linalg.norm(m - c, axis=1).max())})
    return out


def refinement_balls(geo, geometry_where, bake_patches) -> list:
    """The declared refinement set R: canthus balls, collar boxes (as their circumscribed balls) and a ball around every cluster of flagged faces / bake patches."""
    balls = []
    for side, c in canthus_centres(geo).items():
        balls.append({"kind": f"canthus_{side}", "centre": [round(float(v), 5) for v in c], "radius_m": CANTHUS_RADIUS_M})
    for i, c in enumerate(D.COLLAR_CENTRES):
        balls.append({"kind": f"collar_{i}", "centre": list(c), "radius_m": float(D.COLLAR_HALF_M * np.sqrt(3.0))})
    flagged = list(geometry_where.get("faces_over_tau", [])) + list(geometry_where.get("sliver_off_surface_faces", [])) + [p["centre"] for p in bake_patches]
    for k, cl in enumerate(cluster_points(flagged)):
        balls.append({"kind": "observed_defect_cluster", "index": k, "centre": cl["centre"], "members": cl["members"], "radius_m": float(max(BALL_MIN_M, cl["extent_m"] + BALL_MARGIN_M))})
    return balls


def site_report(geo, where, patches) -> dict:
    """For each Codex-confirmed defect site: how many flagged faces / bake patches fall inside it (a check that flags none is BLIND there)."""
    flagged = np.asarray(list(where.get("faces_over_tau", [])) + list(where.get("sliver_off_surface_faces", [])), float).reshape(-1, 3)
    pc = np.asarray([p["centre"] for p in patches], float).reshape(-1, 3)
    cc = canthus_centres(geo)
    out = {}
    for name, spec in SITES.items():
        if spec[0] == "ball":
            c = cc[spec[1]]
            inside = lambda X: np.linalg.norm(X - c, axis=1) <= CANTHUS_RADIUS_M     # noqa: E731
        elif spec[0] == "box":
            lo, hi = np.asarray(spec[1]), np.asarray(spec[2])
            inside = lambda X: D.in_box(X, lo, hi)                                    # noqa: E731
        else:
            inside = lambda X: np.any([D.in_box(X, np.asarray(c) - D.COLLAR_HALF_M, np.asarray(c) + D.COLLAR_HALF_M) for c in D.COLLAR_CENTRES], axis=0)   # noqa: E731
        nf = int(inside(flagged).sum()) if len(flagged) else 0
        npatch = int(inside(pc).sum()) if len(pc) else 0
        out[name] = {"flagged_faces": nf, "bake_patches": npatch, "flagged_by_a_check": bool(nf or npatch)}
    return out


# ---------------------------------------------------------------- refinement rule v3 (amendment 3): bounded balls and the collar boxes, never a chained cluster
COVER_RADIUS_M, REFINE_RADIUS_M, REFINE_RATIO = 0.010, 0.014, 0.35
MAX_VERTICES = 80_000


def greedy_cover(points, cover_r=COVER_RADIUS_M) -> list:
    """Deterministic greedy cover: points sorted lexicographically; each uncovered point becomes a centre and covers every point within cover_r."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if not len(pts):
        return []
    pts = pts[np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))]
    left = np.ones(len(pts), bool)
    centres = []
    while left.any():
        i = int(np.argmax(left))
        c = pts[i]
        covered = np.linalg.norm(pts - c, axis=1) <= cover_r
        centres.append(c)
        left &= ~covered
    return [[round(float(v), 5) for v in c] for c in centres]


def refine_list_v3(evidence_json: dict, geo) -> dict:
    """The refinement set R from a carrier evidence record: two canthus balls, the two collar BOXES, and a REFINE_RADIUS_M ball around every greedy-cover centre of the flagged faces / bake patches."""
    flagged = list(evidence_json["flagged_face_centres"].get("faces_over_tau", [])) + list(evidence_json["flagged_face_centres"].get("sliver_off_surface_faces", [])) + [p["centre"] for p in evidence_json["bake_patches"]]
    balls = [{"kind": f"canthus_{side}", "centre": [round(float(v), 5) for v in c], "radius_m": CANTHUS_RADIUS_M} for side, c in canthus_centres(geo).items()]
    balls += [{"kind": "observed_defect", "centre": c, "radius_m": REFINE_RADIUS_M} for c in greedy_cover(flagged)]
    boxes = [{"kind": f"collar_{i}", "lo": [round(float(v - D.COLLAR_HALF_M), 5) for v in c], "hi": [round(float(v + D.COLLAR_HALF_M), 5) for v in c]} for i, c in enumerate(D.COLLAR_CENTRES)]
    return {"schema": "relay-phase5-refine-list/3", "source_evidence_sha256_of_carrier": evidence_json["carrier_sha256"], "cell_ratio": REFINE_RATIO, "cover_radius_m": COVER_RADIUS_M,
            "refine_radius_m": REFINE_RADIUS_M, "flagged_inputs": len(flagged), "balls": balls, "boxes": boxes}


def refine_mask(P, rl) -> np.ndarray:
    P = np.asarray(P, float)
    m = np.zeros(len(P), bool)
    for b in rl["balls"]:
        m |= np.linalg.norm(P - np.asarray(b["centre"]), axis=1) <= b["radius_m"]
    for b in rl["boxes"]:
        m |= D.in_box(P, np.asarray(b["lo"]), np.asarray(b["hi"]))
    return m


def decimate_refined(src, *, base_cell, profile, seed, geom, mask=None, ratio=REFINE_RATIO, name="BakedMaterial"):
    """face_carrier_bake-compatible CarrierMesh: the SAME quadric vertex clustering as tools.relay_fidelity_featureweighted.decimate_feature_weighted with the base cell FIXED (no bisection) and, only for
    source vertices in `mask`, a cell ratio multiplied by `ratio` and a distinct cluster key.  With mask=None it must reproduce the FW builder bit for bit at the same base cell (checked at run time)."""
    prof = FWB.PROFILES[profile] if isinstance(profile, str) else dict(profile)
    off = np.random.default_rng(int(seed)).random(3)
    P, F = np.asarray(src.P, float), np.asarray(src.F_oriented)
    N = np.asarray(src.N, float)
    reg = FWB.region_ids(P, geom).astype(np.int64)
    ref = np.zeros(len(P), np.int64) if mask is None else np.asarray(mask, np.int64)
    ratio_v = np.array([prof[n] for n in FWB.REGION_NAMES])[reg] * np.where(ref > 0, ratio, 1.0)
    ax = np.abs(N).argmax(1)
    bucket = (ax * 2 + (N[np.arange(len(P)), ax] < 0)).astype(np.int64)
    size = (base_cell * ratio_v)[:, None]
    g = np.floor(P / size + off).astype(np.int64)
    g -= g.min(0)
    key = (((g[:, 2] * (1 << 21) + g[:, 1]) * (1 << 21) + g[:, 0]) * 8 + reg) * 8 + bucket
    if mask is not None:
        key = key * 2 + ref
    u, inv = np.unique(key, return_inverse=True)
    inv, k = inv.reshape(-1), len(u)
    c = inv[F]
    keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
    tri = c[keep]
    a, b, cc = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, cc - a)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    nn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    dd = -(nn * a).sum(1)
    pl = np.concatenate([nn, dd[:, None]], 1)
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
    gnorm = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    agree = (gnorm * nm_all[tri].sum(1)).sum(1) >= 0
    flipped = int((~agree).sum())
    tri = np.where(agree[:, None], tri, tri[:, [0, 2, 1]])
    srt = np.sort(tri, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    tri = tri[np.sort(first)]
    used = np.unique(tri)
    remap = np.full(k, -1, np.int64)
    remap[used] = np.arange(len(used))
    return CB.CarrierMesh(x[used], remap[tri], nm_all[used], None, np.zeros(len(tri), np.int32), [name],
                          {"method": "feature_weighted_vertex_clustering_refined", "profile": profile if isinstance(profile, str) else "explicit", "seed": int(seed), "base_cell_m": float(base_cell),
                           "refined": bool(mask is not None), "refine_ratio": float(ratio), "source_vertices": int(len(P)), "vertices": int(len(used)), "triangles": int(len(tri)), "fold_overs_flipped": flipped})


def evidence(carrier_glb, out_path) -> dict:
    t0 = time.time()
    declared = json.loads((REPO / AMENDMENT2).read_text("utf-8"))
    if declared["checks"] != D.declaration():
        raise SystemExit("REFUSED: the checks differ from the committed PHASE5-AMENDMENT-2.json")
    for f, h in declared["code_sha256"].items():
        live = hashlib.sha256((REPO / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()
        if live != h:
            raise SystemExit(f"REFUSED: {f} differs from the hash committed in PHASE5-AMENDMENT-2.json")
    from factory.qa import face_fidelity as FF
    S = load_surface()
    m = FF.load_glb_mesh(carrier_glb)
    P, F = np.asarray(m["positions"], float), np.asarray(m["faces"], np.int64)
    print(f"source and carrier loaded {time.time() - t0:.0f} s; carrier {len(P)} vertices {len(F)} faces", flush=True)
    geo = FWB.load_geometry(REPO)
    g = D.geometry_report(S, P, F, S.P, S.F_oriented)
    print(f"geometry checks {time.time() - t0:.0f} s: {g['keys']}", flush=True)
    b = bake_report(S, carrier_glb)
    print(f"bake check {time.time() - t0:.0f} s: patches {b['bake_bad_patches']}", flush=True)
    keys = {**g["keys"], "bake_bad_patches": b["bake_bad_patches"]}
    where = g["where"]
    res = {"schema": "relay-phase5-carrier-evidence/1", "carrier": str(carrier_glb), "carrier_sha256": sha_file(carrier_glb), "source_sha256": SOURCE_SHA, "amendment2_sha256": declared["amendment_sha256"],
           "keys": keys, "violated": D.violated(keys), "counts": g["counts"], "bake": {k: v for k, v in b.items() if k != "patches"}, "bake_patches": b["patches"],
           "sites": site_report(geo, where, b["patches"]), "refine_balls": refinement_balls(geo, where, b["patches"]), "elapsed_s": round(time.time() - t0, 1)}
    res["flagged_face_centres"] = {k: [[round(v, 5) for v in c] for c in cs] for k, cs in where.items()}
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return res


def fw1_base_cell(S, geo):
    """The FW1 base cell: the deterministic bisection of the FW builder at FW1's declared spec (profile fw-a, seed 11, 52,000 vertices).  Returns (base cell, the FW builder's mesh)."""
    ref = FWB.decimate_feature_weighted(S, target_vertices=52_000, profile="fw-a", seed=11, geom=geo)
    return float(ref.info["base_cell_m"]), ref


def preflight(rl_path, out_path) -> dict:
    """Vertex budget and copy fidelity, from the clustering alone (no bake, no GLB).  A failure is reported, never retuned."""
    t0 = time.time()
    S = load_surface()
    geo = FWB.load_geometry(REPO)
    rl = json.loads(Path(rl_path).read_text("utf-8"))
    base, ref = fw1_base_cell(S, geo)
    same = decimate_refined(S, base_cell=base, profile="fw-a", seed=11, geom=geo, mask=None)
    copy_ok = bool(same.P.shape == ref.P.shape and np.array_equal(np.sort(same.P, axis=0), np.sort(ref.P, axis=0)) and len(same.F) == len(ref.F))
    mask = refine_mask(S.P, rl)
    fine = decimate_refined(S, base_cell=base, profile="fw-a", seed=11, geom=geo, mask=mask)
    floor = FWB.floor_report(fine, geo)
    res = {"schema": "relay-phase5-preflight/1", "base_cell_m": base, "fw1_rebuild_vertices": int(len(ref.P)), "copy_fidelity_exact": copy_ok, "refined_source_vertices": int(mask.sum()),
           "successor_vertices": int(len(fine.P)), "successor_triangles": int(len(fine.F)), "max_vertices": MAX_VERTICES, "within_budget": bool(len(fine.P) <= MAX_VERTICES), "floor": floor,
           "meets_floor": bool(floor.get("meets_floor", False)), "refine_list_sha256": sha_file(rl_path), "elapsed_s": round(time.time() - t0, 1)}
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("copy_fidelity_exact", "successor_vertices", "within_budget", "meets_floor")}), flush=True)
    return res


def build(rl_path, out_dir) -> dict:
    """The ONE successor: refined clustering at the FW1 base cell, the FW1 reconstruction / bake settings, emitted through the control pack writer."""
    from tools import relay_fidelity_carrier_control as K
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = preflight(rl_path, out_dir / "preflight.json")
    if not (pre["copy_fidelity_exact"] and pre["within_budget"] and pre["meets_floor"]):
        raise SystemExit("PREFLIGHT FAILED: " + json.dumps({k: pre[k] for k in ("copy_fidelity_exact", "within_budget", "meets_floor", "successor_vertices")}))
    S = load_surface()
    geo = FWB.load_geometry(REPO)
    rl = json.loads(Path(rl_path).read_text("utf-8"))
    car = decimate_refined(S, base_cell=pre["base_cell_m"], profile="fw-a", seed=11, geom=geo, mask=refine_mask(S.P, rl))
    car.info["floor"] = FWB.floor_report(car, geo)
    st = CB.Settings(max_distance=K.MAX_DISTANCE, atlas_size=4096, normal_mode="stored")
    t1 = time.time()
    rec = CB.reconstruct(S, car, st)
    pack = K.Pack(rec, S.single_material())
    glb = out_dir / "successor-carrier.glb"
    sha = pack.emit(str(glb), {"synthetic_control": True, "calibration": True, "control_id": "SUCC1_fw_a_refined_seed11", "label": "phase5-successor-carrier", "not_a_relay_candidate": True,
                               "refine_list_sha256": pre["refine_list_sha256"], "source_sha256": SOURCE_SHA})
    res = {"schema": "relay-phase5-successor-build/1", "glb": str(glb), "glb_sha256": sha, "vertices": int(len(car.P)), "triangles": int(len(car.F)), "atlas": rec.evidence["atlas"],
           "reconstruct_refused": bool(rec.evidence["would_refuse"]), "reconstruct_reasons": rec.evidence["would_refuse_reasons"], "preflight": pre, "reconstruction_settings": st.declared(),
           "decimate_s": round(t1 - t0, 1), "reconstruct_s": round(time.time() - t1, 1)}
    (out_dir / "successor-build.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("glb_sha256", "vertices", "triangles", "reconstruct_refused")}), flush=True)
    return res


def _face_keys(P, F) -> set:
    tri = np.asarray(P, np.float32)[F]
    return {tuple(sorted(map(tuple, row.tolist()))) for row in tri}


def untouched_identity(fw1_glb, succ_glb, rl, base_cell) -> dict:
    """Every FW1 face whose vertices all lie farther than (ball radius + two base cells) from every ball and outside every padded collar box must exist unchanged in the successor."""
    from factory.qa import face_fidelity as FF
    pad = 2.0 * base_cell
    a, b = FF.load_glb_mesh(fw1_glb), FF.load_glb_mesh(succ_glb)
    Pa, Fa = np.asarray(a["positions"], np.float32), np.asarray(a["faces"], np.int64)
    Pb, Fb = np.asarray(b["positions"], np.float32), np.asarray(b["faces"], np.int64)
    near = np.zeros(len(Pa), bool)
    for ball in rl["balls"]:
        near |= np.linalg.norm(Pa.astype(float) - np.asarray(ball["centre"]), axis=1) <= ball["radius_m"] + pad
    for box in rl["boxes"]:
        near |= D.in_box(Pa.astype(float), np.asarray(box["lo"]) - pad, np.asarray(box["hi"]) + pad)
    untouched = ~near[Fa].any(axis=1)
    kb, ka = _face_keys(Pb, Fb), _face_keys(Pa, Fa[untouched])
    found = sum(1 for k in ka if k in kb)
    return {"fw1_faces": int(len(Fa)), "untouched_faces": int(untouched.sum()), "untouched_identical": int(found), "untouched_identical_fraction": (found / len(ka)) if ka else 1.0, "pad_m": pad, "required": 1.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evidence")
    e.add_argument("--carrier", required=True)
    e.add_argument("--out", required=True)
    r = sub.add_parser("refine-list")
    r.add_argument("--evidence", required=True)
    r.add_argument("--out", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--refine", required=True)
    p.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--refine", required=True)
    b.add_argument("--out-dir", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--carrier", required=True)
    v.add_argument("--fw1", required=True)
    v.add_argument("--refine", required=True)
    v.add_argument("--base-cell", type=float, required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "evidence":
        res = evidence(a.carrier, a.out)
        print(json.dumps({"violated": res["violated"], "sites": res["sites"], "balls": len(res["refine_balls"])}, indent=1))
        return 0
    if a.cmd == "refine-list":
        rl = refine_list_v3(json.loads(Path(a.evidence).read_text("utf-8")), FWB.load_geometry(REPO))
        Path(a.out).write_text(json.dumps(rl, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"balls": len(rl["balls"]), "boxes": len(rl["boxes"]), "flagged_inputs": rl["flagged_inputs"]}))
        return 0
    if a.cmd == "preflight":
        res = preflight(a.refine, a.out)
        return 0 if (res["copy_fidelity_exact"] and res["within_budget"] and res["meets_floor"]) else 1
    if a.cmd == "build":
        build(a.refine, a.out_dir)
        return 0
    if a.cmd == "verify":
        rl = json.loads(Path(a.refine).read_text("utf-8"))
        ev = evidence(a.carrier, a.out)
        ev["untouched_identity"] = untouched_identity(a.fw1, a.carrier, rl, a.base_cell)
        Path(a.out).write_text(json.dumps(ev, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"violated": ev["violated"], "untouched": ev["untouched_identity"]}, indent=1))
        return 0 if (not ev["violated"] and ev["untouched_identity"]["untouched_identical_fraction"] >= 1.0) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
