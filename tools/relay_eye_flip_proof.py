"""CLI: prove that an eye-topology interface successor differs from the reviewed interface ONLY by the declared connectivity flips.

    python -m tools.relay_eye_flip_proof [--old <eye-topology dir>] [--new <eye-topology dir>]

Writes into the NEW directory:
    flip-proof.json            bit-identity of every array except patch_tris, the changed triangle ids, manifold / boundary-loop / loop-order checks, quad convexity
                               recomputed independently from the reviewed mesh, neutral signed areas and normals, closure results (the v7 arc-length closure of the eye
                               authoring iteration) for EVERY triangle in the neighbourhood of the flips at the 17 sampled weights, in the reviewed and in the flipped mesh
    flip-<cluster>-before-after.png   clay + wireframe of every flipped quad at neutral and at Blink 100 (seam closure), reviewed and flipped
Exit 0 only when every proof passes.  Host-side only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factory.dcc import relay_eye_author as A  # noqa: E402
from factory.dcc import relay_eye_author_build as B  # noqa: E402
from factory.dcc import relay_eye_flip as RF  # noqa: E402
from tools import relay_eye_author as RA  # noqa: E402
from tools import relay_eye_boundary as TB  # noqa: E402

OLD_DEFAULT = ROOT / "builds/_work/relay-v1/eye-topology-20261007T113944Z"
SIDES = ("left", "right")
NEIGHBOURHOOD_MM = 4.0
WEIGHTS = [k / 16 for k in range(1, 17)]


def sha_arr(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def edge_use(tris):
    cnt = {}
    for t in np.asarray(tris):
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            cnt.setdefault((min(a, b), max(a, b)), []).append((a, b))
    return cnt


def build_author(d):
    """The authoring mesh of an interface directory (v7 closure): per-vertex state, per-side records, closing tables."""
    iface = A.load_interface(d)
    params = json.load(open(TB.PARAMS))
    S = B.State(iface)
    recs = {side: B.author_side(S, si, side, iface, None, params, dict(A.RULES)) for si, side in enumerate(SIDES)}
    cols = {s: A.column_functions(recs[s]["E"], recs[s]["centre"], S.P[recs[s]["upper_ids"]], S.P[recs[s]["lower_ids"]], recs[s]["radius"]) for s in SIDES}
    return S, recs, cols


def closure_neighbourhood(S, recs, cols, centre_pts, radius_m, weights=WEIGHTS):
    """Collapse / inversion of every patch triangle with a vertex within `radius_m` of the given neutral points, at every weight."""
    T = S.patch_tris
    near = np.zeros(len(T), bool)
    from scipy.spatial import cKDTree
    tree = cKDTree(centre_pts)
    d, _ = tree.query(S.P[T].reshape(-1, 3))
    near = (d.reshape(-1, 3) <= radius_m).any(1)
    q0 = S.P[T]
    n0 = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
    a0 = np.linalg.norm(n0, axis=1) / 2
    n0u = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    judged = near & (a0 * 1e6 >= 1.0e-3)
    loops = set()
    for s in SIDES:
        loops |= set(int(v) for v in recs[s]["loop"])
    all_loop = np.isin(T, np.fromiter(loops, np.int64)).all(1)
    res = dict(triangles_in_neighbourhood=int(near.sum()), judged=int(judged.sum()), margin_only=int((near & all_loop).sum()), frames={}, failing_rows=set())
    for t in weights:
        Pt = RA.pose_body(S, recs, cols, t)
        q = Pt[T]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        ar = np.linalg.norm(n, axis=1) / 2 / np.maximum(a0, 1e-30)
        nd = (n * n0u).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
        col = judged & (ar < 0.02)
        inv = judged & (nd < 0)
        res["frames"][round(t, 4)] = dict(collapsed=int(col.sum()), inverted=int(inv.sum()), min_area_ratio=float(ar[judged].min()), min_normal_dot=float(nd[judged].min()))
        res["failing_rows"] |= set(np.flatnonzero(col | inv).tolist())
    res["failing_rows"] = sorted(int(r) for r in res["failing_rows"])
    res["failing_centroids_mm"] = [[round(float(c) * 1000, 3) for c in S.P[T[r]].mean(0)] for r in res["failing_rows"]]
    return res, near


def render_cluster(path, label, old, new, rows_vertices, side, poses=(0.0, 1.0), half_mm=3.0):
    """Clay + wireframe in the eye chart of the quad region: reviewed (top) and flipped (bottom), neutral (left) and Blink 100 (right)."""
    import cv2
    panels = []
    for (S, recs, cols, tag) in (old + ("reviewed",), new + ("flipped",)):
        r = recs[side]
        row = []
        for t in poses:
            Pt = S.P if t == 0 else RA.pose_body(S, recs, cols, t)
            L = ((Pt - r["o"]) @ r["E"].T)[:, :2] * 1000.0
            vs = np.array(sorted(rows_vertices))
            cen = ((S.P[vs] - r["o"]) @ r["E"].T)[:, :2].mean(0) * 1000.0
            W = 560
            sc = W / (2 * half_mm)
            img = np.full((W, W, 3), 255, np.uint8)
            T = S.patch_tris
            Lc = ((S.P - r["o"]) @ r["E"].T)[:, :2] * 1000.0
            sel = np.flatnonzero((np.linalg.norm(Lc[T].mean(1) - cen, axis=1) < half_mm * 1.6))
            inq = np.isin(T, vs).all(1)
            for k in sel:
                pts = np.stack([((L[T[k]][:, 0] - (cen[0] if t == 0 else cen[0])) * sc + W / 2), (W / 2 - (L[T[k]][:, 1] - cen[1]) * sc)], 1).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(img, [pts], (170, 170, 244) if inq[k] else (225, 225, 225))
                cv2.polylines(img, [pts], True, (0, 0, 190) if inq[k] else (130, 130, 130), 1, cv2.LINE_AA)
            cv2.putText(img, "%s %s %s" % (side, tag, "neutral" if t == 0 else "Blink %d%%" % round(t * 100)), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            row.append(img)
        panels.append(np.hstack(row))
    cv2.imwrite(str(path), np.vstack(panels))


class ProofOutputRefused(Exception):
    """The requested evidence directory already exists or lies inside an immutable build directory."""


def fresh_evidence_dir(new_dir, out_dir=None):
    """Proof output NEVER goes into an existing build dir (builds are immutable).

    Default: a fresh versioned directory under builds/_evidence/relay-v1/. An explicit out_dir must not
    exist and must not be inside the inspected build dir (or any builds/_work directory).
    """
    import time
    new_dir = Path(new_dir).resolve()
    if out_dir is None:
        out_dir = ROOT / "builds/_evidence/relay-v1" / ("%s-flip-proof-%s" % (new_dir.name, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    out_dir = Path(out_dir).resolve()
    work = (ROOT / "builds/_work").resolve()
    if out_dir.exists():
        raise ProofOutputRefused("evidence directory already exists: %s" % out_dir)
    if out_dir == new_dir or new_dir in out_dir.parents or work in out_dir.parents or out_dir == work:
        raise ProofOutputRefused("evidence must not be written inside an immutable build directory: %s" % out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def run(old_dir, new_dir, out_dir=None):
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    out_dir = fresh_evidence_dir(new_dir, out_dir)
    problems = []
    zo, zn = np.load(old_dir / "repaired-working-mesh.npz", allow_pickle=True), np.load(new_dir / "repaired-working-mesh.npz", allow_pickle=True)
    proof = dict(schema="af-relay-eye-flip-proof/1", old=str(old_dir), new=str(new_dir), old_glb_sha256=sha_file(old_dir / "repaired-working-mesh.glb"),
                 new_glb_sha256=sha_file(new_dir / "repaired-working-mesh.glb"))
    # ---- bit identity of every array except patch_tris
    arrays = {}
    for k in sorted(set(zo.files) | set(zn.files)):
        if k not in zo.files or k not in zn.files:
            arrays[k] = dict(identical=False, note="present in only one npz")
            problems.append("array %s present in only one npz" % k)
            continue
        same = bool(np.array_equal(zo[k], zn[k]) and zo[k].dtype == zn[k].dtype)
        arrays[k] = dict(identical=same, sha256_old=sha_arr(zo[k]), sha256_new=sha_arr(zn[k]))
        if not same and k != "patch_tris":
            problems.append("array %s differs (only patch_tris may)" % k)
    proof["arrays"] = arrays
    proof["geometry_arrays_identical"] = all(v["identical"] for k, v in arrays.items() if k != "patch_tris")
    po, pn = zo["patch_tris"].astype(np.int64), zn["patch_tris"].astype(np.int64)
    changed = np.flatnonzero((po != pn).any(1))
    nb = int(len(zo["budget_tris"]) + len(zo["cap_tris"]))
    proof["connectivity"] = dict(patch_tris_sha256_before=sha_arr(po), patch_tris_sha256_after=sha_arr(pn), changed_patch_rows=changed.tolist(),
                                 changed_glb_triangle_ids=(changed + nb).tolist(), glb_triangle_offset=nb)
    # ---- opening loops: files identical, loop order identical
    ops = {}
    for s in SIDES:
        a, b = json.loads((old_dir / ("opening-%s.json" % s)).read_text("utf-8")), json.loads((new_dir / ("opening-%s.json" % s)).read_text("utf-8"))
        ops[s] = dict(file_identical=sha_file(old_dir / ("opening-%s.json" % s)) == sha_file(new_dir / ("opening-%s.json" % s)), vertex_indices_identical=a["mesh_vertex_indices"] == b["mesh_vertex_indices"],
                      polygon_identical=a["polygon_mm"] == b["polygon_mm"], loop_vertices=len(a["mesh_vertex_indices"]))
        if not (ops[s]["vertex_indices_identical"] and ops[s]["polygon_identical"]):
            problems.append("%s opening loop changed" % s)
    proof["opening_loops"] = ops
    # ---- manifold + boundary
    eo, en = edge_use(po), edge_use(pn)
    bnd_o = sorted(k for k, v in eo.items() if len(v) == 1)
    bnd_n = sorted(k for k, v in en.items() if len(v) == 1)
    nonman = [k for k, v in en.items() if len(v) > 2 or (len(v) == 2 and v[0] == v[1])]
    proof["manifold"] = dict(boundary_edges_old=len(bnd_o), boundary_edges_new=len(bnd_n), boundary_identical=bnd_o == bnd_n, non_manifold_edges_new=len(nonman),
                             edges_old=len(eo), edges_new=len(en), vertices_used_identical=bool(np.array_equal(np.unique(po), np.unique(pn))))
    if bnd_o != bnd_n or nonman:
        problems.append("boundary edges changed or non-manifold edges created")
    # ---- margin-only triangles before / after, with the quads
    P = zo["positions"].astype(np.float64)
    loops = {s: json.loads((old_dir / ("opening-%s.json" % s)).read_text("utf-8"))["mesh_vertex_indices"] for s in SIDES}
    mo = {s: dict(before=RF.margin_only(po, loops[s]).tolist(), after=RF.margin_only(pn, loops[s]).tolist()) for s in SIDES}
    proof["margin_only_triangles"] = mo
    for s in SIDES:
        if mo[s]["after"]:
            problems.append("%s: margin-only triangles remain after the flips: %s" % (s, mo[s]["after"]))
    # ---- independent replay of the flips from the reviewed mesh, convexity per flip
    diff = json.loads((new_dir / "flip-diff.json").read_text("utf-8"))
    cur = po.copy()
    table = []
    for fl in diff["flips"]:
        ra, rb = fl["rows"]
        u, v = fl["edge"]
        qc = RF.quad_check(P, cur[ra], cur[rb], u, v, 0.0)
        na, nb_, x, y = RF.flipped_rows(cur, ra, rb, u, v)
        row = dict(index=fl["index"], rows=[ra, rb], glb_ids=[ra + nb, rb + nb], removed_edge=[u, v], new_edge=[int(x), int(y)], quad_convex=qc["convex"], min_corner_turn=qc["min_corner_turn"],
                   min_angle_deg_before=qc["min_angle_old_deg"], min_angle_deg_after=qc["min_angle_new_deg"], normal_dot_new_vs_old=qc["new_normal_dot_old"],
                   rows_before=[cur[ra].tolist(), cur[rb].tolist()], rows_after=[na.tolist(), nb_.tolist()])
        if not qc["convex"]:
            problems.append("flip %d: quad not convex" % fl["index"])
        cur[ra], cur[rb] = na, nb_
        table.append(row)
    proof["flips"] = table
    proof["replay_matches_new_patch_tris"] = bool(np.array_equal(cur, pn))
    if not proof["replay_matches_new_patch_tris"]:
        problems.append("independent replay of the declared flips does not reproduce the successor's patch_tris")
    # ---- neutral signed areas of the changed rows (eye-local plane of each cluster is implied by quad_check); orientation of every changed triangle vs its old normal
    qo, qn = P[po[changed]], P[pn[changed]]
    no_ = np.cross(qo[:, 1] - qo[:, 0], qo[:, 2] - qo[:, 0])
    nn_ = np.cross(qn[:, 1] - qn[:, 0], qn[:, 2] - qn[:, 0])
    dots = (no_ * nn_).sum(1) / np.maximum(np.linalg.norm(no_, axis=1) * np.linalg.norm(nn_, axis=1), 1e-30)
    proof["neutral"] = dict(min_area_mm2_old=float(np.linalg.norm(no_, axis=1).min() / 2 * 1e6), min_area_mm2_new=float(np.linalg.norm(nn_, axis=1).min() / 2 * 1e6),
                            min_normal_dot_old_vs_new=float(dots.min()), changed_triangles=int(len(changed)))
    if dots.min() <= 0:
        problems.append("a changed triangle's neutral normal turned by more than 90 degrees")
    proof["neutral_surface_deviation"] = diff["neutral_surface"]
    # ---- closure: v7 arc-length closure, reviewed vs flipped
    old_b, new_b = build_author(old_dir), build_author(new_dir)
    changed_vertices = np.unique(po[changed])
    pts = P[changed_vertices]
    r_old, near_old = closure_neighbourhood(*old_b, pts, NEIGHBOURHOOD_MM / 1000.0)
    r_new, near_new = closure_neighbourhood(*new_b, pts, NEIGHBOURHOOD_MM / 1000.0)
    proof["closure"] = dict(rule="v7 arc-length closure of the eye authoring iteration (factory/dcc/relay_eye_author.py), 16 weights 1/16 .. 1 (includes Blink 25 / 50 / 75 / 100 %)",
                            neighbourhood_mm=NEIGHBOURHOOD_MM, reviewed=r_old, flipped=r_new)
    for name, r in (("reviewed", r_old), ("flipped", r_new)):
        r["failing_rows_count"] = len(r["failing_rows"])
    if r_new["margin_only"]:
        problems.append("margin-only triangles remain in the authoring mesh of the successor")
    if r_new["failing_rows"]:
        problems.append("%d triangles in the neighbourhood of the flips collapse or invert at closure in the successor (see closure.flipped.failing_rows)" % len(r_new["failing_rows"]))
    # ---- renders
    clusters = {}
    for fl in diff["flips"]:
        clusters.setdefault(fl.get("cluster", "all"), []).append(fl)
    images = []
    for cname, fls in clusters.items():
        side = cname.split("-")[0] if cname.split("-")[0] in SIDES else "left"
        vs = set()
        for fl in fls:
            for r in fl["rows"]:
                vs |= set(int(w) for w in zo["patch_tris"][r]) | set(int(w) for w in pn[r])
        path = out_dir / ("flip-%s-before-after.png" % cname)
        try:
            render_cluster(path, cname, old_b, new_b, vs, side)
            images.append(path.name)
        except Exception as exc:                         # pictures never decide a proof
            proof.setdefault("image_errors", []).append("%s: %s" % (cname, exc))
    proof["images"] = images
    proof["evidence_dir"] = str(out_dir)
    proof["problems"] = problems
    proof["status"] = "PASS" if not problems else "FAIL"
    (out_dir / "flip-proof.json").write_text(json.dumps(proof, indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o) if isinstance(o, (set, tuple)) else str(o)), "utf-8")
    return proof


def main(argv=None):
    from factory.chronicle import iteration as _IT
    _IT.cli_gate(ROOT, "relay", "relay_eye_flip_proof", invocation={"tool": "relay_eye_flip_proof"})
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", default=str(OLD_DEFAULT))
    ap.add_argument("--new", default=None)
    ap.add_argument("--out", default=None, help="fresh evidence directory (must not exist; never inside a build dir)")
    args = ap.parse_args(argv)
    new = args.new
    if new is None:
        cands = sorted((ROOT / "builds/_work/relay-v1").glob("eye-topology-*"))
        cands = [c for c in cands if (c / "flip-diff.json").exists()]
        new = str(cands[-1])
    try:
        proof = run(args.old, new, args.out)
    except ProofOutputRefused as exc:
        print("REFUSED:", exc)
        return 2
    print(new)
    print("evidence:", proof["evidence_dir"])
    print("changed patch rows:", proof["connectivity"]["changed_patch_rows"])
    print("margin-only before/after:", proof["margin_only_triangles"])
    print("closure reviewed failing rows:", proof["closure"]["reviewed"]["failing_rows_count"], " flipped failing rows:", proof["closure"]["flipped"]["failing_rows_count"])
    for p in proof["problems"]:
        print("   PROBLEM", p)
    print("OVERALL", proof["status"])
    return 0 if proof["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
