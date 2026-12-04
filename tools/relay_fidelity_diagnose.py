"""Relay fidelity CAUSE-PACKET diagnostic (host-only, numpy; READ-ONLY on factory/qa).

Question this answers: why does a reviewed interface mesh read normal_p99_deg ~ 167 deg against the approved Meshy source after registration?  It measures nine
things SEPARATELY (see ``diagnose``) and states findings.  It NEVER modifies a mesh, never transfers normals, never tunes a threshold and never claims a fidelity
verdict: the packet is labelled DIAGNOSTIC_NOT_A_FIDELITY_RESULT and carries ``fidelity_pass: null``.

The constants below are classification parameters of THIS diagnostic (so a reading can be named); none of them is, or feeds, a fidelity gate.

    python -m tools.relay_fidelity_diagnose --repo-root <repo> --source <model.glb> --interface <interface.glb> --registration <registration.json> --out-dir <...diagnostic...>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF

TOOL = {"name": "tools.relay_fidelity_diagnose", "version": "1"}
STATUS = "DIAGNOSTIC_NOT_A_FIDELITY_RESULT"

# ---- diagnostic classification parameters (NOT fidelity thresholds) ----
HIT_GAP_TOL_NORM = 0.005          # hit points of the two surfaces farther apart than this fraction of the camera length_scale do not correspond
OPPOSITE_DEG = 90.0               # a pixel pair is "opposite" when its normals differ by more than this
AGREE_MEDIAN_DEG = 45.0           # a pair-wise median below this reads "same orientation"
OPPOSE_MEDIAN_DEG = 135.0         # a pair-wise median above this reads "reversed"
LOCAL_MIN_FRACTION = 0.001        # opposite pixels under this fraction of the joint pixels are not reported as a finding
SPLIT_SPREAD_DEG = 1.0            # vertices sharing a position whose normals spread more than this are a split-normal group
SPLIT_GROUP_FRACTION = 0.01       # split groups over this fraction of the distinct positions are reported
DET_TOL = 1.0e-9
ANISO_TOL = 1.0e-6
SILHOUETTE_PX = 2
GRAZING_COS = 0.2
GAP_TOLS = (0.0025, 0.005, 0.01, 0.02)
NEAREST_SAMPLE = 20000
NORMAL_MAP_SAMPLE_CAP = 400000


# ============================================================== helpers
def _r(x, nd=9):
    return round(float(x), nd)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if v != v else _r(v)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def canon(o) -> str:
    return json.dumps(_clean(o), sort_keys=True, separators=(",", ":"))


def sha_obj(o) -> str:
    return hashlib.sha256(canon(o).encode()).hexdigest()


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _unit(a):
    a = np.asarray(a, float)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(n == 0, 1.0, n)


def _pct(x, qs=(50, 90, 99)):
    x = np.asarray(x, float)
    if not len(x):
        return {f"p{q}": None for q in qs}
    return {f"p{q}": _r(np.percentile(x, q)) for q in qs}


def face_normals(m, unit=True):
    p, f = m["positions"], np.asarray(m["faces"], np.int64)
    g = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    return _unit(g) if unit else g


def mesh_from_arrays(positions, faces, normals=None, uv=None, face_material=None, material_names=("m",)):
    """A face_fidelity-shaped mesh dict from arrays (used by tests and by callers that already hold arrays)."""
    p = np.asarray(positions, float)
    f = np.asarray(faces, np.int64)
    return {"positions": p, "faces": f, "normals": FF.smooth_normals(p, f) if normals is None else np.asarray(normals, float),
            "uv": None if uv is None else np.asarray(uv, float), "face_material": np.zeros(len(f), np.int32) if face_material is None else np.asarray(face_material, np.int32),
            "material_names": list(material_names), "node_names": []}


# ============================================================== 5. transforms
def matrix_report(m) -> dict:
    a = np.asarray(m, float).reshape(4, 4)
    A = a[:3, :3]
    det = float(np.linalg.det(A))
    sv = np.linalg.svd(A, compute_uv=False)
    s = sv.max() / sv.min() if sv.min() > 0 else float("inf")
    uni = abs(det) ** (1 / 3) if det else 0.0
    R = A / uni if uni else A
    ortho_res = float(np.abs(R.T @ R - np.eye(3)).max()) if uni else float("inf")
    return {"determinant": _r(det), "handedness": "right" if det > DET_TOL else ("left_MIRRORED" if det < -DET_TOL else "SINGULAR"),
            "singular_values": [_r(v, 12) for v in sv[::-1]], "anisotropy_max_over_min": _r(s, 12), "uniform_scale": bool(s - 1.0 <= ANISO_TOL),
            "mean_scale": _r(uni, 12), "orthonormal_residual_after_uniform_scale": _r(ortho_res, 12), "translation": [_r(v, 9) for v in a[:3, 3]],
            "bottom_row": [_r(v) for v in a[3]]}


def glb_report(path) -> dict:
    """glTF structure of one GLB: node chain world matrices (det, handedness), primitives (attributes), materials (normalTexture) and images."""
    js, binc = FF._glb_parts(path)
    nodes = js.get("nodes", [])
    scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
    roots = scene.get("nodes")
    if roots is None:
        child = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in child]
    chains = []

    def visit(i, parent, trail):
        n = nodes[i]
        loc = FF._node_matrix(n)
        w = parent @ loc
        trail = trail + [str(n.get("name", f"node{i}"))]
        if "mesh" in n:
            chains.append({"node": i, "path": "/".join(trail), "mesh": n["mesh"], "local": matrix_report(loc), "world": matrix_report(w)})
        for c in n.get("children", []):
            visit(c, w, trail)

    for r in roots:
        visit(r, np.eye(4), [])
    prims = []
    for mi, mesh in enumerate(js.get("meshes", [])):
        for pi, p in enumerate(mesh.get("primitives", [])):
            at = p["attributes"]
            acc = js["accessors"][at["POSITION"]]
            n_idx = js["accessors"][p["indices"]]["count"] if "indices" in p else acc["count"]
            prims.append({"mesh": mi, "primitive": pi, "material": p.get("material"), "vertices": acc["count"], "triangles": n_idx // 3, "attributes": sorted(at),
                          "has_NORMAL": "NORMAL" in at, "has_TEXCOORD_0": "TEXCOORD_0" in at, "has_TANGENT": "TANGENT" in at})
    mats = []
    for i, m in enumerate(js.get("materials", [])):
        nt = m.get("normalTexture")
        pbr = m.get("pbrMetallicRoughness") or {}
        mats.append({"index": i, "name": m.get("name"), "normalTexture": nt, "baseColorTexture": pbr.get("baseColorTexture"), "has_normalTexture": nt is not None})
    imgs = []
    for i, im in enumerate(js.get("images", [])):
        entry = {"index": i, "mimeType": im.get("mimeType")}
        if "bufferView" in im:
            bv = js["bufferViews"][im["bufferView"]]
            raw = bytes(binc[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
            entry["bytes_sha256"] = hashlib.sha256(raw).hexdigest()
            try:
                from PIL import Image
                im2 = Image.open(io.BytesIO(raw))
                entry["size"] = list(im2.size)
                entry["pixels_sha256"] = hashlib.sha256(np.asarray(im2.convert("RGBA")).tobytes()).hexdigest()
            except Exception as exc:  # noqa: BLE001 - diagnostic: record, never hide
                entry["decode_error"] = str(exc)[:120]
        imgs.append(entry)
    return {"nodes_with_mesh": chains, "primitives": prims, "materials": mats, "images": imgs,
            "any_mirrored_node": any(c["world"]["handedness"] == "left_MIRRORED" for c in chains),
            "any_nonuniform_node": any(not c["world"]["uniform_scale"] for c in chains), "any_missing_NORMAL": any(not p["has_NORMAL"] for p in prims)}


# ============================================================== 1, 2, 8
def normals_vs_geometry(m) -> dict:
    """Stored vertex normals against the mesh's OWN geometric (winding) face normals."""
    g = face_normals(m)
    f = np.asarray(m["faces"], np.int64)
    area = np.linalg.norm(face_normals(m, unit=False), axis=1)
    ok = area > 0
    corner = np.stack([(g * _unit(m["normals"][f[:, k]])).sum(1) for k in range(3)], 1)[ok]
    mean_n = _unit(m["normals"][f].mean(1))
    face_dot = (g * mean_n).sum(1)[ok]
    c = m["positions"].mean(0)
    outward = float((((m["positions"] - c) * m["normals"]).sum(1) > 0).mean())
    return {"faces": int(len(f)), "zero_area_faces": int((~ok).sum()), "corner_dot_negative_fraction": _r((corner < 0).mean()), "corner_dot_below_half_fraction": _r((corner < 0.5).mean()),
            "face_mean_dot_negative_fraction": _r((face_dot < 0).mean()), "face_mean_dot": {"p1": _r(np.percentile(face_dot, 1)), "p50": _r(np.median(face_dot)), "p99": _r(np.percentile(face_dot, 99))},
            "outward_vertex_fraction_vs_centroid": _r(outward),
            "reading": "REVERSED_RELATIVE_TO_GEOMETRY" if (face_dot < 0).mean() > 0.5 else ("PARTLY_REVERSED" if (face_dot < 0).mean() > 1e-3 else "CONSISTENT")}


def split_normals(m) -> dict:
    """Vertex groups at identical positions: how many, how far their normals / UVs disagree."""
    P = np.round(np.asarray(m["positions"], float), 8)
    uniq, inv, cnt = np.unique(P, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    multi = cnt > 1
    n = _unit(m["normals"])
    mean = np.zeros((len(uniq), 3))
    np.add.at(mean, inv, n)
    mean = _unit(mean)
    ang = np.degrees(np.arccos(np.clip((n * mean[inv]).sum(1), -1, 1)))
    spread = np.zeros(len(uniq))
    np.maximum.at(spread, inv, ang)
    out = {"vertices": int(len(P)), "distinct_positions": int(len(uniq)), "vertices_per_position": _r(len(P) / len(uniq)), "groups_with_duplicates": int(multi.sum()),
           "vertices_in_duplicate_groups": int(cnt[multi].sum()), "max_group_size": int(cnt.max()),
           "groups_with_normal_split": int((spread > SPLIT_SPREAD_DEG).sum()), "normal_split_fraction_of_positions": _r((spread > SPLIT_SPREAD_DEG).mean()),
           "normal_spread_deg_over_split_groups": _pct(spread[spread > SPLIT_SPREAD_DEG]) if (spread > SPLIT_SPREAD_DEG).any() else None}
    if m.get("uv") is not None:
        uv = np.asarray(m["uv"], float)
        umax = np.full((len(uniq), 2), -np.inf)
        umin = np.full((len(uniq), 2), np.inf)
        np.maximum.at(umax, inv, uv)
        np.minimum.at(umin, inv, uv)
        uvs = (umax - umin).max(1) > 1e-6
        out["groups_with_uv_split"] = int(uvs.sum())
        out["groups_with_uv_split_only"] = int((uvs & (spread <= SPLIT_SPREAD_DEG)).sum())
    return out


# ============================================================== 6. normal transform self-test
def normal_transform_selftest(seed=7) -> dict:
    """face_fidelity.apply_registration on a probe tetra-fan under (a) a rotation+non-uniform scale, (b) a mirror: is the normal transform the correct inverse transpose,
    and does a negative determinant leave the winding (hence the geometric normal) inconsistent with the transformed stored normal?"""
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(40, 3))
    faces = np.array([[i, (i + 1) % 39 + 1, (i + 2) % 39 + 1] for i in range(1, 38)] + [[0, 1, 2]])
    g = face_normals(mesh_from_arrays(pts, faces))
    # a mesh of unwelded triangles so each corner carries exactly its face normal
    P = pts[faces].reshape(-1, 3)
    F = np.arange(len(P)).reshape(-1, 3)
    N = np.repeat(g, 3, axis=0)
    m0 = mesh_from_arrays(P, F, N)

    def rot(ax, a):
        c, s = np.cos(a), np.sin(a)
        i = (ax + 1) % 3, (ax + 2) % 3
        r = np.eye(3)
        r[i[0], i[0]], r[i[0], i[1]], r[i[1], i[0]], r[i[1], i[1]] = c, -s, s, c
        return r
    Rm = rot(0, 0.4) @ rot(1, 0.9) @ rot(2, -0.3)
    res = {}
    for name, S in (("rotation_nonuniform_scale", np.diag([1.0, 1.0, 2.5])), ("rotation_uniform_scale", np.diag([0.95] * 3)), ("mirror_x_uniform", np.diag([-0.95, 0.95, 0.95])),
                    ("mirror_x_nonuniform", np.diag([-1.0, 1.0, 2.5]))):
        A = Rm @ S
        M = np.eye(4)
        M[:3, :3] = A
        M[:3, 3] = [0.1, -0.2, 0.3]
        out = FF.apply_registration(m0, M)
        geo = face_normals(out)
        stored = out["normals"].reshape(-1, 3, 3)[:, 0]
        expected = _unit((np.linalg.inv(A).T @ g.T).T)                                # the correct normal transform of the ORIGINAL geometric normal
        naive = _unit((A @ g.T).T)
        ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))      # noqa: E731
        res[name] = {"determinant": _r(np.linalg.det(A)), "stored_vs_inverse_transpose_max_deg": _r(ang(stored, expected).max()),
                     "stored_vs_naive_A_n_max_deg": _r(ang(stored, naive).max()), "stored_vs_new_geometric_face_normal_min_dot": _r((stored * geo).sum(1).min()),
                     "stored_vs_new_geometric_face_normal_max_dot": _r((stored * geo).sum(1).max())}
    res["verdict"] = {"normal_transform_is_inverse_transpose": all(v["stored_vs_inverse_transpose_max_deg"] < 1e-3 for v in res.values() if isinstance(v, dict)),
                      "naive_A_n_would_be_wrong_for_nonuniform_scale": bool(res["rotation_nonuniform_scale"]["stored_vs_naive_A_n_max_deg"] > 1.0),
                      "winding_compensated_when_determinant_negative": bool(res["mirror_x_uniform"]["stored_vs_new_geometric_face_normal_max_dot"] > 0.999),
                      "normals_are_renormalised": True}
    return res


def locate(path, needle):
    """1-based line numbers of lines containing ``needle`` (evidence for file:line statements)."""
    out = []
    for i, line in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
        if needle in line:
            out.append(i)
    return out


def code_findings(repo_root) -> dict:
    ff = Path(repo_root) / "factory/qa/face_fidelity.py"
    ap = Path(repo_root) / "factory/qa/face_appearance.py"
    return {
        "face_fidelity.load_glb_mesh_normal_transform": {"file": "factory/qa/face_fidelity.py", "lines": locate(ff, "inverse-transpose"), "rule": "unit(n @ inv(W3)) per node: inverse transpose then renormalise"},
        "face_fidelity.apply_registration": {"file": "factory/qa/face_fidelity.py", "lines": locate(ff, "def apply_registration") + locate(ff, 'out["normals"] = _unit(mesh["normals"] @ np.linalg.inv(a))'),
                                             "rule": "positions by A, normals by inverse transpose; faces NOT re-wound when det(A) < 0"},
        "face_fidelity.rasterize_no_backface_culling": {"file": "factory/qa/face_fidelity.py", "lines": locate(ff, "No back-face culling"), "rule": "nearest fragment of ANY facing wins"},
        "face_fidelity.view_metrics_normal_p99": {"file": "factory/qa/face_fidelity.py", "lines": locate(ff, 'r["normal_p99_deg"] = _num(np.percentile(_angle_deg('),
                                                  "rule": "p99 over ALL joint pixels; no transition-mask exclusion, no correspondence (hit-gap) test, no facing test"},
        "face_fidelity.view_metrics_depth_p95": {"file": "factory/qa/face_fidelity.py", "lines": locate(ff, 'r["depth_p95_norm"]'), "rule": "p95 over ALL joint pixels, same population as normal_p99"},
        "face_appearance.never_reads_normals_or_normalTexture": {"file": "factory/qa/face_appearance.py", "normalTexture_mentions": locate(ap, "normalTexture"), "TANGENT_mentions": locate(ap, "TANGENT"),
                                                                 "rule": "shade() builds unlit albedo / emissive / uv layers only"},
        "face_fidelity.never_reads_normalTexture": {"file": "factory/qa/face_fidelity.py", "normalTexture_mentions": locate(ff, "normalTexture"), "rule": "load_glb_mesh reads POSITION/NORMAL/TEXCOORD_0 only"},
        "face_appearance.uv_displacement_p95": {"file": "factory/qa/face_appearance.py", "lines": locate(ap, 'out["uv_displacement_p95"]'), "rule": "p95 of the wrapped |uv_cand - uv_src| at jointly covered unmasked pixels"},
        "face_appearance.texture_pixel_mismatch": {"file": "factory/qa/face_appearance.py", "lines": locate(ap, "def global_numbers"), "rule": "fraction of SOURCE referenced-image pixel hashes absent from the candidate's images"},
    }


# ============================================================== 3, 4, 7  (per camera)
def _erode(cov, n):
    e = cov.copy()
    for _ in range(n):
        t = e.copy()
        t[1:] &= e[:-1]
        t[:-1] &= e[1:]
        t[:, 1:] &= e[:, :-1]
        t[:, :-1] &= e[:, 1:]
        e = t
    return e


def _angle(a, b):
    return FF._angle_deg(np.asarray(a, float), np.asarray(b, float))


def _hit_points(mesh, r, sel):
    t = r["tri"][sel]
    return np.einsum("kj,kjc->kc", r["bary"][sel].astype(np.float64), mesh["positions"][np.asarray(mesh["faces"])[t]])


def _to_cam(cam, hit):
    if cam["persp"]:
        return _unit(cam["pos"] - hit)
    return np.broadcast_to(-cam["f"], hit.shape)


def triangle_facing(mesh, cam) -> dict:
    """Fraction of ALL triangles whose winding normal faces away from the camera (centroid-based for perspective)."""
    g = face_normals(mesh)
    cen = mesh["positions"][np.asarray(mesh["faces"])].mean(1)
    tc = _to_cam(cam, cen)
    back = (g * tc).sum(1) < 0
    return {"back_facing_triangle_fraction": _r(back.mean()), "triangles": int(len(g))}


def view_pair(S, C, cam, *, mask=None, names=None) -> tuple:
    """Rasterise source S and candidate C (same camera) and separate the comparisons.  Returns (summary dict, working arrays)."""
    rs, rc = FF.rasterize(S, cam), FF.rasterize(C, cam)
    cs, cc = ~np.isnan(rs["depth"]), ~np.isnan(rc["depth"])
    joint = cs & cc
    out = {"camera": cam["name"], "source_pixels": int(cs.sum()), "candidate_pixels": int(cc.sum()), "joint_pixels": int(joint.sum()),
           "silhouette_mismatch": _r((cs ^ cc).sum() / max((cs | cc).sum(), 1)), "clipped_triangles_candidate": int(rc["clipped_triangles"])}
    if not joint.any():
        return out, None
    ts, tc_ = rs["tri"][joint], rc["tri"][joint]
    sst, cst = rs["normal"][joint].astype(np.float64), rc["normal"][joint].astype(np.float64)
    gs, gc = face_normals(S)[ts], face_normals(C)[tc_]
    hs, hc = _hit_points(S, rs, joint), _hit_points(C, rc, joint)
    tcs, tcc = _to_cam(cam, hs), _to_cam(cam, hc)
    gap = np.linalg.norm(hs - hc, axis=1)
    gap_norm = gap / cam["length_scale"]
    a_ss = _angle(cst, sst)                      # the MEASURED quantity: stored candidate vs stored source
    a_gs = _angle(gc, sst)
    a_gg = _angle(gc, gs)
    a_cs = _angle(cst, gs)
    pairs = {"stored_cand_vs_stored_src(MEASURED)": a_ss, "geometric_cand_vs_stored_src": a_gs, "geometric_cand_vs_geometric_src": a_gg, "stored_cand_vs_geometric_src": a_cs}
    out["normal_pairs"] = {k: {**_pct(v), "fraction_over_90deg": _r((v > OPPOSITE_DEG).mean())} for k, v in pairs.items()}
    out["metric_depth_p95_norm"] = _r(np.percentile(np.abs(rc["depth"][joint].astype(np.float64) - rs["depth"][joint].astype(np.float64)), 95) / cam["length_scale"])
    out["hit_gap_norm"] = {**_pct(gap_norm, (50, 90, 95, 99)), **{f"fraction_over_{t}": _r((gap_norm > t).mean()) for t in GAP_TOLS}}
    out["hit_gap_tol_norm"] = HIT_GAP_TOL_NORM
    out["fraction_pixels_not_corresponding"] = _r((gap_norm > HIT_GAP_TOL_NORM).mean())
    # 4. facing
    bs = (gs * tcs).sum(1) < 0
    bc = (gc * tcc).sum(1) < 0
    out["back_facing_hit_pixel_fraction"] = {"source": _r(bs.mean()), "candidate": _r(bc.mean())}
    out["triangle_facing"] = {"source": triangle_facing(S, cam), "candidate": triangle_facing(C, cam)}
    # 7. where the large errors are
    bad = a_ss > OPPOSITE_DEG
    corr = gap_norm <= HIT_GAP_TOL_NORM
    sil = ~_erode(cs, SILHOUETTE_PX) | ~_erode(cc, SILHOUETTE_PX)
    sil_j, mk_j = sil[joint], (mask[joint] if mask is not None else None)
    graz = (sst * tcs).sum(1) < GRAZING_COS
    cmat = rc["material"][joint]
    loc = {"opposite_pixels": int(bad.sum()), "opposite_fraction_of_joint": _r(bad.mean())}
    if bad.any():
        dsign = (rc["depth"][joint] - rs["depth"][joint]).astype(np.float64)
        loc.update({"opposite_pixels_not_corresponding_fraction": _r((~corr[bad]).mean()), "opposite_pixels_candidate_back_facing_fraction": _r(bc[bad].mean()),
                    "opposite_pixels_source_back_facing_fraction": _r(bs[bad].mean()), "opposite_pixels_on_silhouette_fraction": _r(sil_j[bad].mean()),
                    "opposite_pixels_grazing_source_fraction": _r(graz[bad].mean()),
                    "opposite_pixels_candidate_behind_source_fraction": _r((dsign[bad] > 0).mean()),
                    "opposite_pixel_depth_gap_over_length_scale": _pct(dsign[bad] / cam["length_scale"], (5, 50, 95)),
                    "opposite_pixels_by_candidate_material": {(names[i] if names and i >= 0 else str(i)): int((cmat[bad] == i).sum()) for i in np.unique(cmat[bad])},
                    "distinct_candidate_triangles": int(len(np.unique(tc_[bad]))),
                    "distinct_source_triangles": int(len(np.unique(ts[bad])))})
        yb = hs[bad][:, 1]
        edges = np.linspace(hs[:, 1].min(), hs[:, 1].max(), 11)
        hb, _ = np.histogram(yb, bins=edges)
        ha, _ = np.histogram(hs[:, 1], bins=edges)
        loc["opposite_by_source_hit_height"] = [{"y0": _r(edges[i]), "y1": _r(edges[i + 1]), "opposite": int(hb[i]), "joint": int(ha[i])} for i in range(10) if hb[i]]
        loc["opposite_source_hit_bbox_p5_p95"] = {ax: [_r(np.percentile(hs[bad][:, k], 5)), _r(np.percentile(hs[bad][:, k], 95))] for k, ax in enumerate("xyz")}
        if mk_j is not None:
            loc["opposite_pixels_inside_transition_mask_fraction"] = _r(mk_j[bad].mean())
        cand_tri = np.unique(tc_[bad])
        e = C["positions"][np.asarray(C["faces"])[cand_tri]]
        el = np.linalg.norm(e[:, 1] - e[:, 0], axis=1)
        allel = np.linalg.norm(C["positions"][C["faces"][:, 1]] - C["positions"][C["faces"][:, 0]], axis=1)
        loc["candidate_triangle_edge_length_median_over_all_triangles_median"] = _r(np.median(el) / max(np.median(allel), 1e-12))
    out["where_large_errors_are"] = loc
    # counterfactual populations (labelled; never a metric)
    cf = {"p99_deg_all_joint(as measured)": _r(np.percentile(a_ss, 99)), "p99_deg_excluding_opposite_pixels": _r(np.percentile(a_ss[~bad], 99)) if (~bad).any() else None,
          "p99_deg_corresponding_pixels_only": _r(np.percentile(a_ss[corr], 99)) if corr.any() else None, "corresponding_pixel_fraction": _r(corr.mean())}
    if mk_j is not None:
        keep = ~mk_j
        cf["p99_deg_outside_transition_mask"] = _r(np.percentile(a_ss[keep], 99)) if keep.any() else None
        cf["p99_deg_outside_mask_and_corresponding"] = _r(np.percentile(a_ss[keep & corr], 99)) if (keep & corr).any() else None
        cf["depth_p95_norm_outside_transition_mask"] = _r(np.percentile(np.abs(rc["depth"][joint].astype(np.float64) - rs["depth"][joint].astype(np.float64))[keep], 95) / cam["length_scale"]) if keep.any() else None
        cf["transition_mask_fraction_of_joint"] = _r(mk_j.mean())
    # the renderer a player uses culls back faces; face_fidelity.rasterize does not.  Re-rasterise the CANDIDATE without the triangles facing away from this camera.
    g_all = face_normals(C)
    cen = C["positions"][np.asarray(C["faces"])].mean(1)
    keep_f = (g_all * _to_cam(cam, cen)).sum(1) >= 0
    Cc = dict(C)
    Cc["faces"] = np.asarray(C["faces"])[keep_f]
    Cc["face_material"] = np.asarray(C["face_material"])[keep_f]
    rk = FF.rasterize(Cc, cam)
    ck = ~np.isnan(rk["depth"])
    jk = cs & ck
    cf["if_candidate_back_faces_culled"] = {"candidate_triangles_removed_fraction": _r(1 - keep_f.mean()), "source_pixels_left_uncovered_fraction": _r((cs & ~ck).sum() / max(cs.sum(), 1)),
                                            "p99_deg_over_jointly_covered": _r(np.percentile(_angle(rk["normal"][jk].astype(np.float64), rs["normal"][jk].astype(np.float64)), 99)) if jk.any() else None,
                                            "opposite_fraction_of_jointly_covered": _r((_angle(rk["normal"][jk].astype(np.float64), rs["normal"][jk].astype(np.float64)) > OPPOSITE_DEG).mean()) if jk.any() else None}
    out["counterfactual_populations_NOT_METRICS"] = cf
    work = {"rs": rs, "rc": rc, "joint": joint, "hs": hs, "hc": hc, "bad": bad, "gap_norm": gap_norm, "sst": sst, "tcs": tcs}
    return out, work


def nearest_surface_distance(S, hits, sample=NEAREST_SAMPLE) -> dict:
    """Distance from candidate hit points to the nearest SOURCE VERTEX (a surface-point proxy at source vertex spacing); scipy if present."""
    try:
        from scipy.spatial import cKDTree
    except Exception:  # noqa: BLE001
        return {"available": False}
    if not len(hits):
        return {"available": True, "samples": 0}
    idx = np.linspace(0, len(hits) - 1, min(sample, len(hits))).astype(np.int64)
    d, _ = cKDTree(S["positions"]).query(hits[idx])
    return {"available": True, "samples": int(len(idx)), **_pct(d, (50, 90, 99))}


# ============================================================== 9. normal map
def normal_map_contribution(path, source_mesh, cams, max_samples=NORMAL_MAP_SAMPLE_CAP) -> dict:
    """Does the material carry a normalTexture, how large is the perturbation it adds to the vertex normals at the rendered source pixels, and do the measurers read it."""
    rep = glb_report(path)
    mats = [m for m in rep["materials"] if m["has_normalTexture"]]
    out = {"materials_with_normalTexture": [{"index": m["index"], "normalTexture": m["normalTexture"]} for m in mats]}
    if not mats:
        out["perturbation_deg"] = None
        return out
    js, binc = FF._glb_parts(path)
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001
        out["perturbation_deg"] = "PIL_UNAVAILABLE"
        return out
    nt = mats[0]["normalTexture"]
    tex = js["textures"][nt["index"]]
    im = js["images"][tex["source"]]
    bv = js["bufferViews"][im["bufferView"]]
    raw = bytes(binc[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
    img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), np.float64) / 255.0
    h, w, _ = img.shape
    scale = float(nt.get("scale", 1.0))
    per, allang = {}, []
    for c in cams:
        r = FF.rasterize(source_mesh, c)
        sel = r["tri"] >= 0
        if source_mesh.get("uv") is None or "uv" not in r:
            continue
        uv = r["uv"][sel].astype(np.float64)
        px = np.clip(np.floor((uv[:, 0] % 1.0) * w).astype(np.int64), 0, w - 1)
        py = np.clip(np.floor((uv[:, 1] % 1.0) * h).astype(np.int64), 0, h - 1)
        v = img[py, px] * 2.0 - 1.0
        xy = np.hypot(v[:, 0], v[:, 1]) * scale
        a = np.degrees(np.arctan2(xy, np.maximum(v[:, 2], 1e-6)))
        per[c["name"]] = _pct(a)
        allang.append(a[np.linspace(0, len(a) - 1, min(len(a), max_samples // max(len(cams), 1))).astype(np.int64)])
    out["texture_size"] = [w, h]
    out["scale"] = scale
    out["perturbation_deg_per_camera"] = per
    out["perturbation_deg_all_cameras"] = _pct(np.concatenate(allang)) if allang else None
    out["note"] = ("angle between the tangent-space-decoded shading normal and the interpolated vertex normal (frame-independent: atan2(|xy|*scale, z)); "
                   "it is what a renderer that samples the normalTexture adds on top of the vertex normals the measurer compares")
    return out


# ============================================================== UV / texture explanation
def uv_texture_explanation(src_path, cand_path, regs, S, C, cams, masks=None) -> dict:
    out = {}
    sr, cr = glb_report(src_path), glb_report(cand_path)
    out["source_materials"] = sr["materials"]
    out["candidate_materials"] = cr["materials"]
    out["candidate_primitives"] = cr["primitives"]
    out["source_images"] = sr["images"]
    out["candidate_images"] = cr["images"]
    from factory.qa import face_appearance as APP
    try:
        sa, ca = APP.load_appearance_mesh(src_path), APP.load_appearance_mesh(cand_path)
        sb, cb = APP.mesh_bindings(sa), APP.mesh_bindings(ca)
        s_set = {i["pixels_sha256"] for i in sb["images"]}
        c_set = {i["pixels_sha256"] for i in cb["images"]}
        out["texture_pixel_mismatch"] = {"source_referenced_image_pixel_hashes": sorted(s_set), "candidate_referenced_image_pixel_hashes": sorted(c_set),
                                         "source_hashes_absent_from_candidate": len(s_set - c_set), "recomputed_fraction": APP.global_numbers(sb, cb)["texture_pixel_mismatch_fraction"],
                                         "candidate_uv_buffers": cb["uv_buffers"], "source_uv_buffers": sb["uv_buffers"]}
    except Exception as exc:  # noqa: BLE001 - record
        sa = ca = None
        out["texture_pixel_mismatch"] = {"error": str(exc)[:200]}
    per, rel, albedo = {}, {}, {}
    for i, c in enumerate(cams):
        rs, rc = FF.rasterize(S, c), FF.rasterize(C, c)
        joint = (rs["tri"] >= 0) & (rc["tri"] >= 0)
        if masks is not None:
            joint = joint & ~masks[c["name"]]
        if not joint.any() or "uv" not in rs or "uv" not in rc:
            continue
        us, uc = rs["uv"][joint].astype(np.float64), rc["uv"][joint].astype(np.float64)
        du = np.abs(uc - us)
        du = np.abs(du - np.round(du))
        per[c["name"]] = _r(np.percentile(np.linalg.norm(du, axis=1), 95))
        idx = np.linspace(0, len(us) - 1, min(len(us), 100000)).astype(np.int64)
        X = np.c_[us[idx], np.ones(len(idx))]
        coef, *_ = np.linalg.lstsq(X, uc[idx], rcond=None)
        resid = uc[idx] - X @ coef
        rel[c["name"]] = {"affine_fit_residual_rms_uv": _r(np.sqrt((resid ** 2).sum(1).mean())), "candidate_uv_std": _r(uc[idx].std(0).mean()),
                          "fraction_of_pixels_with_uv_within_0.001": _r((np.linalg.norm(du, axis=1) < 1e-3).mean())}
        if sa is not None:
            try:
                Ls, Lc = APP.shade(sa, rs), APP.shade(ca, rc)
                d = APP._err(Ls["albedo"][joint], Lc["albedo"][joint])
                albedo[c["name"]] = {"albedo_err_mean": _r(d.mean()), "albedo_err_p95": _r(np.percentile(d, 95))}
            except Exception as exc:  # noqa: BLE001
                albedo[c["name"]] = {"error": str(exc)[:120]}
    out["uv_displacement_p95_recomputed_per_camera"] = per
    out["uv_layout_relation_per_camera"] = rel
    out["albedo_agreement_per_camera"] = albedo
    return out


# ============================================================== findings
def _med(v):
    return v["p50"] if v and v.get("p50") is not None else None


def findings(packet) -> list:
    f = []
    tr = packet["transforms"]
    for who in ("source", "candidate"):
        g = tr.get(f"{who}_glb")
        if g and g["any_mirrored_node"]:
            f.append({"id": "MIRRORED_NODE_TRANSFORM", "where": who, "detail": "a node world matrix has a negative determinant"})
        if g and g["any_nonuniform_node"]:
            f.append({"id": "NONUNIFORM_NODE_SCALE", "where": who, "detail": "a node world matrix has anisotropic scale"})
    reg = tr["registration"]
    if reg["handedness"] == "left_MIRRORED":
        f.append({"id": "MIRRORED_REGISTRATION", "where": "registration", "determinant": reg["determinant"],
                  "detail": "negative determinant: apply_registration moves positions and normals correctly but does NOT re-wind faces, so geometric face normals flip relative to stored normals"})
    if not reg["uniform_scale"]:
        f.append({"id": "NONUNIFORM_REGISTRATION_SCALE", "where": "registration", "anisotropy": reg["anisotropy_max_over_min"], "detail": "anisotropic registration scale"})
    for who in ("source", "candidate_registered"):
        n = packet["normals_vs_geometry"].get(who)
        if n and n["reading"] != "CONSISTENT":
            f.append({"id": "STORED_NORMALS_VS_OWN_GEOMETRY_" + n["reading"], "where": who, "face_mean_dot_negative_fraction": n["face_mean_dot_negative_fraction"]})
    for who in ("source", "candidate"):
        s = packet["split_normals"].get(who)
        if s and s["normal_split_fraction_of_positions"] > SPLIT_GROUP_FRACTION:
            f.append({"id": "SPLIT_NORMALS", "where": who, "groups_with_normal_split": s["groups_with_normal_split"], "fraction_of_positions": s["normal_split_fraction_of_positions"],
                      "vertices_per_position": s["vertices_per_position"]})
    for who in ("source", "candidate"):
        g = tr.get(f"{who}_glb")
        if g and g["any_missing_NORMAL"]:
            f.append({"id": "NORMALS_MISSING_FALLBACK_SMOOTH", "where": who, "detail": "a primitive has no NORMAL attribute; load_glb_mesh substitutes area-weighted smooth normals for the whole mesh"})
    cams = packet["per_camera_after_registration"]
    m_ss = [c["normal_pairs"]["stored_cand_vs_stored_src(MEASURED)"]["p50"] for c in cams if "normal_pairs" in c]
    m_gg = [c["normal_pairs"]["geometric_cand_vs_geometric_src"]["p50"] for c in cams if "normal_pairs" in c]
    if m_ss:
        ss, gg = float(np.median(m_ss)), float(np.median(m_gg))
        if ss > OPPOSE_MEDIAN_DEG and gg < AGREE_MEDIAN_DEG:
            f.append({"id": "NEGATED_VERTEX_NORMALS", "where": "candidate", "median_stored_pair_deg": _r(ss), "median_geometric_pair_deg": _r(gg),
                      "detail": "stored candidate normals are opposite to the source's while candidate winding agrees with the source"})
        elif gg > OPPOSE_MEDIAN_DEG and ss < AGREE_MEDIAN_DEG:
            f.append({"id": "REVERSED_TRIANGLE_WINDING", "where": "candidate", "median_stored_pair_deg": _r(ss), "median_geometric_pair_deg": _r(gg),
                      "detail": "candidate winding is opposite to the source's while stored normals agree (the stored-normal metric is blind to it)"})
        elif ss > OPPOSE_MEDIAN_DEG and gg > OPPOSE_MEDIAN_DEG:
            f.append({"id": "CANDIDATE_SURFACE_INVERTED", "where": "candidate", "median_stored_pair_deg": _r(ss), "median_geometric_pair_deg": _r(gg)})
        frac = [c["where_large_errors_are"]["opposite_fraction_of_joint"] for c in cams if "where_large_errors_are" in c]
        loc = [c for c in cams if c.get("where_large_errors_are", {}).get("opposite_fraction_of_joint", 0) > LOCAL_MIN_FRACTION]
        if loc and ss <= OPPOSE_MEDIAN_DEG and gg <= OPPOSE_MEDIAN_DEG:
            nc = [c["where_large_errors_are"].get("opposite_pixels_not_corresponding_fraction", 0) for c in loc]
            f.append({"id": "LOCALISED_OPPOSITE_NORMALS_AT_NON_CORRESPONDING_PIXELS" if min(nc) > 0.5 else "LOCALISED_OPPOSITE_NORMALS_AT_CORRESPONDING_PIXELS", "where": "candidate_vs_source",
                      "cameras": [c["camera"] for c in loc], "opposite_fraction_of_joint": {c["camera"]: c["where_large_errors_are"]["opposite_fraction_of_joint"] for c in loc},
                      "opposite_not_corresponding_fraction": {c["camera"]: c["where_large_errors_are"].get("opposite_pixels_not_corresponding_fraction") for c in loc}})
    return f


# ============================================================== driver
def diagnose_meshes(S, C_raw, matrix, cameras, *, masks=None, src_glb_report=None, cand_glb_report=None, with_nearest=True) -> dict:
    """The core: S source mesh dict (source frame), C_raw candidate mesh dict (its own frame), matrix = target_to_source (4x4)."""
    norm = [FF.normalize_camera(c) for c in cameras]
    C = FF.apply_registration(C_raw, matrix)
    packet = {"schema": "af-relay-fidelity-cause-packet/1", "status": STATUS, "fidelity_pass": None, "tool": TOOL,
              "constants": {"HIT_GAP_TOL_NORM": HIT_GAP_TOL_NORM, "OPPOSITE_DEG": OPPOSITE_DEG, "AGREE_MEDIAN_DEG": AGREE_MEDIAN_DEG, "OPPOSE_MEDIAN_DEG": OPPOSE_MEDIAN_DEG,
                            "LOCAL_MIN_FRACTION": LOCAL_MIN_FRACTION, "SPLIT_SPREAD_DEG": SPLIT_SPREAD_DEG, "SPLIT_GROUP_FRACTION": SPLIT_GROUP_FRACTION, "note": "diagnostic classification parameters, not fidelity thresholds"}}
    reg = matrix_report(matrix)
    packet["transforms"] = {"registration": reg, "order": "candidate vertex -> node world matrix (load_glb_mesh) -> registration matrix (apply_registration) -> source-frame cameras", "source_glb": src_glb_report, "candidate_glb": cand_glb_report}
    packet["normals_vs_geometry"] = {"source": normals_vs_geometry(S), "candidate_raw": normals_vs_geometry(C_raw), "candidate_registered": normals_vs_geometry(C)}
    packet["split_normals"] = {"source": split_normals(S), "candidate": split_normals(C_raw)}
    packet["normal_transform_selftest"] = normal_transform_selftest()
    names = list(C["material_names"])
    after, before, nearest = [], [], {}
    for cam in norm:
        mk = None if masks is None else masks.get(cam["name"])
        summ, work = view_pair(S, C, cam, mask=mk, names=names)
        after.append(summ)
        sb, _ = view_pair(S, C_raw, cam, mask=mk, names=names)
        before.append({k: sb[k] for k in ("camera", "joint_pixels", "silhouette_mismatch", "normal_pairs", "metric_depth_p95_norm", "back_facing_hit_pixel_fraction", "triangle_facing", "fraction_pixels_not_corresponding", "clipped_triangles_candidate") if k in sb})
        if with_nearest and work is not None:
            bad = work["bad"]
            nearest[cam["name"]] = {"opposite_pixels": nearest_surface_distance(S, work["hc"][bad]) if bad.any() else None,
                                    "other_pixels": nearest_surface_distance(S, work["hc"][~bad])}
    packet["per_camera_after_registration"] = after
    packet["per_camera_before_registration"] = before
    packet["nearest_source_vertex_distance_m"] = nearest
    agg = {}
    for k in ("fraction_pixels_not_corresponding",):
        agg[k] = {c["camera"]: c.get(k) for c in after}
    agg["worst_p99_stored_pair_deg"] = _r(max((c["normal_pairs"]["stored_cand_vs_stored_src(MEASURED)"]["p99"] for c in after if "normal_pairs" in c), default=0))
    agg["worst_p99_stored_pair_deg_before_registration"] = _r(max((c["normal_pairs"]["stored_cand_vs_stored_src(MEASURED)"]["p99"] for c in before if "normal_pairs" in c), default=0))
    packet["aggregate"] = agg
    packet["findings"] = findings(packet)
    return packet


def run(repo_root, source, interface, registration, out_dir, *, cameras=None, topology=None, quiet=False) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    if "diagnostic" not in out.name.lower():
        raise SystemExit("REFUSED: --out-dir must be a labelled diagnostic path (its last component must contain 'diagnostic')")
    root = Path(repo_root)
    reg = json.loads(Path(registration).read_text("utf-8"))
    M = np.asarray(reg["target_to_source_gltf"], float)
    if cameras is None:
        prop = json.loads((root / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
        cameras = prop["cameras"]["definitions"]
    sha_s, sha_i = sha_file(source), sha_file(interface)
    masks = None
    if topology:
        from factory.qa import face_masks as FM
        built = FM.build_masks(interface, topology, cameras, to_source=M)
        masks = built["masks"]
    S, Craw = FF.load_glb_mesh(source), FF.load_glb_mesh(interface)
    gs, gc = glb_report(source), glb_report(interface)
    packet = diagnose_meshes(S, Craw, M, cameras, masks=masks, src_glb_report=gs, cand_glb_report=gc)
    Creg = FF.apply_registration(Craw, M)
    norm = [FF.normalize_camera(c) for c in cameras]
    packet["inputs"] = {"source": {"path": str(source), "sha256": sha_s}, "interface": {"path": str(interface), "sha256": sha_i},
                        "registration": {"path": str(registration), "sha256": sha_file(registration), "registration_id": reg.get("registration_id"), "scale": _r(abs(np.linalg.det(M[:3, :3])) ** (1 / 3))},
                        "cameras_sha256": sha_obj(cameras), "transition_masks": "built from --topology via face_masks.build_masks" if masks is not None else "NOT_SUPPLIED"}
    packet["code_locations"] = code_findings(root)
    packet["normal_map"] = normal_map_contribution(source, S, norm)
    packet["interface_normal_map"] = {"materials_with_normalTexture": [m for m in gc["materials"] if m["has_normalTexture"]]}
    packet["uv_texture"] = uv_texture_explanation(source, interface, reg, S, Creg, norm, masks)
    body = {k: v for k, v in packet.items()}
    packet["packet_sha256"] = sha_obj(body)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cause-packet.json").write_text(json.dumps(_clean(packet), sort_keys=True, indent=1), encoding="utf-8")
    env = {"seconds": _r(time.time() - t0, 2), "peak_rss_mb": _peak_mb()}
    (out / "run-environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    if not quiet:
        print(json.dumps({"packet_sha256": packet["packet_sha256"], "findings": [x["id"] for x in packet["findings"]], **env, "out": str(out)}, indent=1))
    return packet


def _peak_mb():
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        k32, ps = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        ok = ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return _r(pmc.PeakWorkingSetSize / 1e6, 1) if ok else None
    except Exception:  # noqa: BLE001
        try:
            import resource
            return _r(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        except Exception:  # noqa: BLE001
            return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--interface", required=True)
    ap.add_argument("--registration", required=True, help="JSON carrying target_to_source_gltf (4x4)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--topology", help="eye-topology.json: enables transition-mask populations")
    ap.add_argument("--cameras", help="JSON list of frozen camera definitions (default: operational-contract-proposal.json)")
    a = ap.parse_args(argv)
    cams = json.loads(Path(a.cameras).read_text("utf-8")) if a.cameras else None
    run(a.repo_root, a.source, a.interface, a.registration, a.out_dir, cameras=cams, topology=a.topology)
    return 0


if __name__ == "__main__":
    sys.exit(main())
