"""Is the residual elbow crossing a TOPOLOGY problem? -- in-memory crease-band subdivision, scored beside the coarse mesh.
READ ONLY (the subdivided mesh is never saved).

For each side the elbow-crease band faces (any vertex in the weight band, |station| <= 60 mm of the bone elbow) are
split once (bmesh subdivide, grid fill, touched faces triangulated). New vertices sit at the flat edge midpoints (the
rest surface is unchanged), take the mean weights of their weighted neighbours, and the fitted law is then re-evaluated
from their rest position. Four meshes are posed and scored on the same poses (topology-independent metrics: total
intersection-curve length, and pair counts):
    coarse+baseline weights | subdivided+baseline | coarse+law | subdivided+law
A topology cause shows as subdivision (with the same weights) clearing crossings the coarse mesh cannot.

    blender -b --factory-startup --python elbow_topology_probe.py -- --blend X --fit fit.json --out DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import bmesh
import bpy
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elbow_common as C

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
blend = Path(A["blend"]).resolve()
fit = json.loads(Path(A["fit"]).read_text(encoding="utf-8"))
out = Path(A["out"]).resolve(); out.mkdir(parents=True, exist_ok=True)
rig = C.init(blend)
body = rig.body
POSE_LABELS = ("flex90", "flex105", "flex120", "angle.elbow_90", "angle.elbow_120")


def build(side):
    S = rig.sides[side]; r = C.ROI[side]
    bm = bmesh.new(); bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    n0 = len(bm.verts)
    st = r["station"]
    mask, ui, li, pair = C.band_mask(side)
    faces = [f for f in bm.faces if all(abs(st[v.index]) <= 60.0 and r["dist"][v.index] <= 100 for v in f.verts) and any(mask[v.index] for v in f.verts)]
    edges = list({e for f in faces for e in f.edges})
    res = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    bm.verts.index_update(); bm.verts.ensure_lookup_table()
    new_verts = [v for v in res["geom_inner"] if isinstance(v, bmesh.types.BMVert)]
    touched = {f for v in new_verts for f in v.link_faces}
    bmesh.ops.triangulate(bm, faces=list(touched))
    bm.verts.index_update(); bm.faces.index_update(); bm.verts.ensure_lookup_table()
    Mw = np.array(body.matrix_world)
    co = np.array([np.array(v.co) for v in bm.verts]) @ Mw[:3, :3].T + Mw[:3, 3]
    polys = [tuple(v.index for v in f.verts) for f in bm.faces]
    nb = {}
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    bm.free()
    return co, polys, n0, nb


def law_on(side, co, nb, n0, Wbase, use_law):
    """dense weights for the (possibly subdivided) vertex set."""
    S = rig.sides[side]
    n = len(co)
    W = np.zeros((n, Wbase.shape[1])); W[:n0] = Wbase
    have = np.zeros(n, bool); have[:n0] = True
    for _ in range(20):
        left = 0
        for v in range(n0, n):
            if have[v]:
                continue
            ns = [x for x in nb.get(v, ()) if have[x]]
            if not ns:
                left += 1
                continue
            W[v] = W[ns].mean(0); have[v] = True
        if not left:
            break
    if use_law:
        f = fit["sides"][side]
        ui, li = rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]
        along = (co - S["sh"]) @ S["d"]
        station = along * 1000 - S["s_el"]
        rel = co - S["sh"] - np.outer(along, S["d"])
        h = (rel @ S["m"]) * 1000; lat = (rel @ S["l"]) * 1000
        phi = np.arctan2(lat, h + 30.0)
        dist = np.linalg.norm(co - S["el"], axis=1) * 1000
        pair = W[:, ui] + W[:, li]
        msk = (pair > 0.05) & (np.abs(station) <= C.BAND_MM) & (dist <= C.BAND_MM)
        hw = C.field(f["hw_knots"], phi); sh = C.field(f["sh_knots"], phi)
        t = C.smoothstep((station - sh + hw) / (2.0 * hw))
        beta = 1.0 - C.smoothstep((np.abs(station) - 0.6 * C.BAND_MM) / (0.4 * C.BAND_MM))
        gamma = C.smoothstep((pair - 0.15) / 0.5)
        lo0 = W[:, li]
        lo = lo0 + beta * gamma * (pair * t - lo0)
        W[msk, li] = lo[msk]; W[msk, ui] = (pair - lo)[msk]
    return W


def skin(co, W, mats):
    ph = np.append(co, np.ones((len(co), 1)), 1)
    acc = np.zeros((len(co), 3)); tot = np.zeros(len(co))
    for c in range(W.shape[1]):
        if not W[:, c].any():
            continue
        M = mats.get(rig.gnames[c])
        if M is None:
            continue
        w = W[:, c]; acc += w[:, None] * (ph @ M.T)[:, :3]; tot += w
    return np.where(tot[:, None] > 1e-9, acc / np.maximum(tot, 1e-12)[:, None], co)


def score(P, polys, sel_verts):
    tri, tp = [], []
    for k, p in enumerate(polys):
        if not all(v in sel_verts for v in p):
            continue
        for i in range(1, len(p) - 1):
            tri.append((p[0], p[i], p[i + 1])); tp.append(k)
    tree = BVHTree.FromPolygons([tuple(x) for x in P.tolist()], tri, all_triangles=True)
    acc = {}
    for x, y in tree.overlap(tree):
        if x >= y:
            continue
        fa, fb = tp[x], tp[y]
        if fa == fb or set(polys[fa]) & set(polys[fb]):
            continue
        Ln = C.ECP.tri_tri_segment(P[list(tri[x])], P[list(tri[y])]) * 1000
        if Ln < C.MIN_LEN_MM:
            continue
        acc[(fa, fb)] = acc.get((fa, fb), 0.0) + Ln
    return len(acc), round(sum(acc.values()), 1)


res = {"schema": "af-elbow-topology-probe/1", "blend": str(blend), "sides": {}}
for side in ("Left", "Right"):
    co, polys, n0, nb = build(side)
    S = rig.sides[side]
    dist = np.linalg.norm(co - S["el"], axis=1) * 1000
    sel = set(np.where(dist < C.ROI_MM)[0].tolist())
    coarse_polys = [tuple(p) for p in rig.polys]
    sel0 = set(np.where(np.linalg.norm(rig.rest - S["el"], axis=1) * 1000 < C.ROI_MM)[0].tolist())
    W_b = rig.W0
    W_law_c = C.ramp_weights(side, fit["sides"][side]["hw_knots"], fit["sides"][side]["sh_knots"])[0]
    variants = {"coarse+baseline": (rig.rest, coarse_polys, sel0, W_b),
                "coarse+law": (rig.rest, coarse_polys, sel0, W_law_c)}
    W_sub_b = law_on(side, co, nb, n0, W_b, False)
    W_sub_l = law_on(side, co, nb, n0, W_law_c, True)
    variants["subdiv+baseline"] = (co, polys, sel, W_sub_b)
    variants["subdiv+law"] = (co, polys, sel, W_sub_l)
    rows = {}
    for name, (cc, pp, ss, WW) in variants.items():
        rows[name] = {"rest": score(cc, pp, ss)}
        for fam, label, subj, mats in C.POSES:
            if subj is not None and subj != side:
                continue
            if label.split(".")[0] not in POSE_LABELS and label not in POSE_LABELS:
                continue
            P = skin(cc, WW, mats)
            rows[name][label] = score(P, pp, ss)
        print(side, name, rows[name], flush=True)
    res["sides"][side] = {"new_vertices": len(co) - n0, "rows[pairs,length_mm]": rows}
(out / "topology_probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("<<<TOPO_OK>>>")
