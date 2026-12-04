"""v5i J5: extend the accessory anchors (forehead jewel, armbands, belt medallion) and build the first jewelry piece (the belt medallion).  python -m tools.phase.j5_anchors <geom_dir> <anchors_v1.json> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL  # noqa: E402

BELT_Z = 1.03     # the harem/shorts waist (z 1.045) sits on the belt: the medallion rides on the belt's upper edge
FOREHEAD_Z = 1.655


def frame(n, up=(0, 0, 1)):
    n = np.asarray(n, float) / np.linalg.norm(n)
    t = np.asarray(up, float) - n * (np.asarray(up, float) @ n)
    return n, t / np.linalg.norm(t)


def surface_point(V, F, vn, x, z, front=True, band=0.004):
    sel = np.flatnonzero((np.abs(V[:, 0] - x) < band) & (np.abs(V[:, 2] - z) < band) & (V[:, 1] < 0.0))
    i = sel[np.argmin(V[sel, 1])] if front else sel[np.argmax(V[sel, 1])]
    return V[i], vn[i]


def medallion(radius=0.022, rim=0.0045, height=0.005, seg=48):
    """A round bezel (outer R, inner R - rim) with a faceted gem dome in the middle: <= 3k tris, local frame: +z = outward normal, origin on the back face."""
    V, F = [], []
    def ring(r, z, n=seg):
        return [(r * np.cos(2 * np.pi * k / n), r * np.sin(2 * np.pi * k / n), z) for k in range(n)]
    layers = [(radius, 0.0), (radius, height * 0.6), (radius - rim * 0.4, height), (radius - rim, height * 0.85), (radius - rim, 0.0015)]
    base = 0
    idx = []
    for r, z in layers:
        idx.append(list(range(len(V), len(V) + seg)))
        V += ring(r, z)
    for a, b in zip(idx[:-1], idx[1:]):
        for k in range(seg):
            k2 = (k + 1) % seg
            F += [(a[k], a[k2], b[k2]), (a[k], b[k2], b[k])]
    # back disc
    c0 = len(V); V.append((0, 0, 0.0))
    for k in range(seg):
        F.append((c0, idx[0][(k + 1) % seg], idx[0][k]))
    # gem: a faceted dome, 3 rings, on the inner floor
    gem_r = radius - rim - 0.0015
    g_idx = [idx[-1]]
    for r, z in ((gem_r * 0.78, 0.0015 + 0.0035), (gem_r * 0.45, 0.0015 + 0.0058)):
        g_idx.append(list(range(len(V), len(V) + seg)))
        V += ring(r, z)
    top = len(V); V.append((0, 0, 0.0015 + 0.0068))
    for a, b in zip(g_idx[:-1], g_idx[1:]):
        for k in range(seg):
            k2 = (k + 1) % seg
            F += [(a[k], b[k2], a[k2]) if False else (a[k], a[k2], b[k2]), (a[k], b[k2], b[k])]
    for k in range(seg):
        F.append((g_idx[-1][k], g_idx[-1][(k + 1) % seg], top))
    return np.asarray(V, float), np.asarray(F, np.int64)


def main(geom, anchors_v1, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = [str(n) for n in z["part_names"]]
    fp = z["face_part"]
    vn = CL.vertex_normals(V, F, smooth=1)
    data = json.loads(Path(anchors_v1).read_text("utf-8"))
    A = data["anchors"]
    def add(name, kind, origin, normal, tangent, r_mm, note):
        n, t = frame(normal, tangent)
        A.append({"name": name, "kind": kind, "parent": "Body_Anchor", "origin_m": [round(float(x), 5) for x in origin], "normal": [round(float(x), 5) for x in n], "tangent": [round(float(x), 5) for x in t],
                  "surface_radius_mm": round(float(r_mm), 2), "clearance_ring_radius_mm": round(float(r_mm) + 10.0, 2), "note": note})
    head = np.unique(F[fp == names.index("head")])
    for side, sg in (("left", 1.0), ("right", -1.0)):                      # v5i: the lobe is the lowest outer point of the EAR (|x| > 0.12, z > 1.60), not the lowest cheek vertex of the v1 anchor
        hv = head[(sg * V[head, 0] > 0.14) & (V[head, 2] > 1.60)]
        i = hv[np.argmin(V[hv, 2])]
        A[:] = [a for a in A if a["name"] != f"ear_lobe_{side}"]
        nn = vn[i] if sg * vn[i][0] > 0 else np.array([sg, 0, 0])
        add(f"ear_lobe_{side}", "point", V[i], nn, [0, 0, 1], 0.0, "lowest outer vertex of the ear itself (earring hole); clearance ring = 10 mm sphere")
    p, n = surface_point(V, F, vn, 0.0, FOREHEAD_Z, band=0.012)
    add("forehead_jewel", "point", p, n, [0, 0, 1], 0.0, f"forehead centre between the brows at z {FOREHEAD_Z} m (final target: diamond jewel); the front-most head vertex there")
    ua = np.unique(F[fp == names.index("upper-arms")])
    for side, sg in (("left", 1.0), ("right", -1.0)):
        P = V[ua][sg * V[ua][:, 0] > 0.0]
        c0 = P.mean(axis=0)
        u, s, vt = np.linalg.svd(P - c0, full_matrices=False)
        ax = vt[0]
        t = (P - c0) @ ax
        lo, hi = t.min(), t.max()
        sl = P[np.abs(t - (lo + 0.5 * (hi - lo))) < 0.006]                # the armband sits mid-way between shoulder and elbow
        c = sl.mean(axis=0)
        r = float(np.linalg.norm((sl - c) - np.outer((sl - c) @ ax, ax), axis=1).mean())
        if ax[0] * sg < 0:
            ax = -ax
        add(f"armband_{side}", "ring", c, ax, [0, 1, 0], r * 1000, "mid upper arm (halfway shoulder to elbow); normal points toward the elbow")
    p, n = surface_point(V, F, vn, 0.0, BELT_Z, band=0.006)
    add("belt_medallion", "point", p, n, [0, 0, 1], 22.0, f"front centre of the belt at z {BELT_Z} m; the medallion's radius is 22 mm; clearance ring = 10 mm beyond it")
    add_note = "finger rings: NO anchor (the reused hands carry no digit groups, so a finger centreline cannot be located without segmenting the hand; blocked)"
    data["anchors"] = A
    data["blocked"] = [add_note]
    data["schema"] = "af-accessory-anchors/2"
    (out / "anchors-v2.json").write_text(json.dumps(data, indent=1), "utf-8")
    # the medallion piece
    mv, mf = medallion()
    anc = next(a for a in A if a["name"] == "belt_medallion")
    nz, tx = np.array(anc["normal"]), np.array(anc["tangent"])
    ty = np.cross(nz, tx)
    R = np.column_stack([tx, ty, nz])
    W = (R @ mv.T).T + np.array(anc["origin_m"]) + nz * 0.009            # 9 mm off the skin: outside the 4-6 mm garment shell, riding on the belt line
    np.savez(out / "belt-medallion-v1.npz", V=W, F=mf)
    print(len(mf), "tris;", [a["name"] for a in A])


if __name__ == "__main__":
    main(*sys.argv[1:4])
