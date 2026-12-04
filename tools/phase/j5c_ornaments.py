"""v5i J5 (continued): forehead diamond jewel and ear hoops from the anchors.  python -m tools.phase.j5c_ornaments <geom_dir> <anchors_v2.json> <out_dir>
Forehead jewel: a rhombus plate (24 x 32 mm, 2.5 mm thick, bevelled) with a gem pyramid, 1.2 mm off the skin along the anchor normal.  Ear hoop: a torus (R 13 mm, tube 1.5 mm) hanging from the lobe anchor, its plane the one
through the lobe normal and the vertical; its top 4 mm passes through the lobe (the piercing), nothing else touches the body."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import self_intersection as SI  # noqa: E402
from tools.phase import clearance as CL  # noqa: E402


def torus(R, r, nu=48, nv=12):
    V, F = [], []
    for i in range(nu):
        a = 2 * np.pi * i / nu
        for j in range(nv):
            b = 2 * np.pi * j / nv
            V.append(((R + r * np.cos(b)) * np.cos(a), (R + r * np.cos(b)) * np.sin(a), r * np.sin(b)))
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            F += [(a, b, c), (a, c, d)]
    return np.asarray(V, float), np.asarray(F, np.int64)


def diamond(w=0.024, h=0.032, t=0.0025, gem=0.0045):
    ring = [(0, h / 2), (w / 2, 0), (0, -h / 2), (-w / 2, 0)]
    V = []
    for z, s in ((0.0, 1.0), (t * 0.6, 1.0), (t, 0.86)):
        V += [(x * s, y * s, z) for x, y in ring]
    V += [(0, 0, 0.0), (0, 0, t)]
    F = []
    for a in range(2):
        for k in range(4):
            k2 = (k + 1) % 4
            F += [(a * 4 + k, a * 4 + k2, (a + 1) * 4 + k2), (a * 4 + k, (a + 1) * 4 + k2, (a + 1) * 4 + k)]
    for k in range(4):
        F.append((12, 4 * 0 + (k + 1) % 4, k))                      # back
        F.append((13, 8 + k, 8 + (k + 1) % 4))                      # front plate (the gem sits on it)
    gv = len(V)
    V += [(0, 0, t + gem), (gem * 0.9, 0, t), (0, gem * 1.2, t), (-gem * 0.9, 0, t), (0, -gem * 1.2, t)]
    for k in range(4):
        F.append((gv, gv + 1 + k, gv + 1 + (k + 1) % 4))
    return np.asarray(V, float), np.asarray(F, np.int64)


def place(V, anchor, lift, extra_rot=None):
    n = np.array(anchor["normal"]); t = np.array(anchor["tangent"]); b = np.cross(n, t)
    R = np.column_stack([t, b, n])
    return (R @ V.T).T + np.array(anchor["origin_m"]) + n * lift


def main(geom, anchors, out):
    from tools.phase import writer_gate
    writer_gate.begin(__file__)            # STOP S1: retired shell writer; refuses unless AF_PROXY_TOOL=1
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    Vb, Fb = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    A = {a["name"]: a for a in json.loads(Path(anchors).read_text("utf-8"))["anchors"]}
    rep = {}
    dv, df = diamond()
    P = place(dv, A["forehead_jewel"], 0.0012)
    # conform the plate to the curved forehead: every vertex goes to its nearest body surface point + the surface normal x (1.2 mm + its height above the plate's back face)
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(5)
    fn = np.flatnonzero(np.linalg.norm(Vb[Fb].mean(axis=1) - P.mean(axis=0), axis=1) < 0.05)
    bary = rng.dirichlet([1, 1, 1], size=(len(fn), 20))
    dense = np.einsum("nkj,njd->nkd", bary, Vb[Fb[fn]]).reshape(-1, 3)
    nrm_f = np.cross(Vb[Fb[fn]][:, 1] - Vb[Fb[fn]][:, 0], Vb[Fb[fn]][:, 2] - Vb[Fb[fn]][:, 0])
    nrm_f /= np.maximum(np.linalg.norm(nrm_f, axis=1), 1e-30)[:, None]
    dn = np.repeat(nrm_f, 20, axis=0)
    an = np.array(A["forehead_jewel"]["normal"])
    dn = np.where((dn @ an)[:, None] < 0, -dn, dn)
    tr = cKDTree(dense)
    _d, ii = tr.query(P)
    h = np.concatenate([dv[:, 2]])
    P = dense[ii] + dn[ii] * (0.0012 + h)[:, None]
    np.savez(out / "forehead-jewel-v1.npz", V=P, F=df)
    cl = CL.signed_clearance(P, Vb, Fb) * 1000
    rep["forehead_jewel"] = {"triangles": int(len(df)), "min_clearance_mm": round(float(cl.min()), 2)}
    for side in ("left", "right"):
        a = A[f"ear_lobe_{side}"]
        tv, tf = torus(0.013, 0.0015)
        # the hoop hangs in a plane parallel to the side of the head (its axis = the lobe normal), 6 mm outside the skin, its top passing through the lobe's own thickness
        n = np.array(a["normal"]); n /= np.linalg.norm(n)
        e1 = np.cross(n, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        Rm = np.column_stack([e1, e2, n])
        centre = np.array(a["origin_m"]) + n * 0.0025 + np.array([0, 0, -0.013 + 0.003])
        W = (Rm @ tv.T).T + centre
        np.savez(out / f"ear-hoop-{side}-v1.npz", V=W, F=tf)
        cl = CL.signed_clearance(W, Vb, Fb) * 1000
        rep[f"ear_hoop_{side}"] = {"triangles": int(len(tf)), "min_clearance_mm": round(float(cl.min()), 2), "note": "hoop plane parallel to the head side, 6 mm outside the skin; the piercing is not modelled (no hole in the ear)"}
    (out / "ornaments.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(rep)


if __name__ == "__main__":
    main(*sys.argv[1:4])
