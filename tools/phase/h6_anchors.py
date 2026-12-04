"""H6: jewelry / accessory anchors on the body of record (prep only, no jewelry): ear lobes, neck ring, wrists (the fused forearm|hand ring), ankles.  Each anchor = an empty under the body anchor with a local frame (normal + tangent)
and a clearance ring 10 mm beyond the surface.   python -m tools.phase.h6_anchors <geom_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import assembly_join as AJ  # noqa: E402
from tools.phase import clearance as CL  # noqa: E402


def ring_frame(P):
    c = P.mean(axis=0)
    u, s, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    r = float(np.linalg.norm(P - c - np.outer((P - c) @ n, n), axis=1).mean())
    t = vt[0]
    return c, n, t, r


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = [str(n) for n in z["part_names"]]
    fp = z["face_part"]
    vn = CL.vertex_normals(V, F, smooth=1)
    anchors = []

    def add(name, kind, origin, normal, tangent, ring_r_mm, note):
        normal = np.asarray(normal, float) / np.linalg.norm(normal)
        tangent = np.asarray(tangent, float)
        tangent = tangent - normal * (tangent @ normal)
        tangent /= np.linalg.norm(tangent)
        anchors.append({"name": name, "kind": kind, "parent": "Body_Anchor", "origin_m": [round(float(x), 5) for x in origin], "normal": [round(float(x), 5) for x in normal], "tangent": [round(float(x), 5) for x in tangent],
                        "surface_radius_mm": round(float(ring_r_mm), 2), "clearance_ring_radius_mm": round(float(ring_r_mm) + 10.0, 2), "note": note})

    head = np.unique(F[fp == names.index("head")])
    for side, sg in (("left", 1.0), ("right", -1.0)):
        hv = head[(sg * V[head, 0] > 0.11) & (V[head, 2] > 1.56)]
        i = hv[np.argmin(V[hv, 2])]                                  # lowest point of the outer ear base: the lobe position for an earring
        nrm = vn[i]
        add(f"ear_lobe_{side}", "point", V[i], nrm if sg * nrm[0] > 0 else np.array([sg, 0, 0]), [0, 0, 1], 0.0, "lowest outer vertex of the ear base (earring hole); clearance ring = 10 mm sphere")
    ns = np.unique(F[fp == names.index("neck-shoulders")])
    NECK_Z = 1.49                              # plate front silhouette: width 162 mm at z 1.49 (collar line), widening to 269 mm one centimetre lower; the head begins at z 1.485
    s = V[ns][np.abs(V[ns][:, 2] - NECK_Z) < 0.006]
    c = s.mean(axis=0)
    r = float(np.linalg.norm(s[:, [0, 1]] - c[[0, 1]], axis=1).mean())
    add("neck", "ring", c, [0, 0, 1], [1, 0, 0], r * 1000, f"collar line at the design neckline height (z {NECK_Z} m, from the plate silhouette); {len(s)} neck vertices in the slice")
    rows = AJ.join_rows({"vertices": V, "faces": F, "face_part": fp, "part_names": names, "vertex_parts": _vp(V, F, fp)}, declared_open={})
    for side in ("left", "right"):
        jn = next(k for k in rows["joins"] if set(k.split("|")) == {"forearms", f"hand-{side}"})
        c, n, t, r = ring_frame(V[np.asarray(rows["joins"][jn]["vertex_ids"])])
        if n @ (c - V[np.unique(F[fp == names.index("torso")])].mean(0)) < 0:
            n = -n
        add(f"wrist_{side}", "ring", c, n, t, r * 1000, "the fused forearm|hand ring (cuff seat); normal points to the hand")
    ll = np.unique(F[fp == names.index("lower-legs")])
    prof = {}
    for side, sg in (("left", 1.0), ("right", -1.0)):
        lv = V[ll][(sg * V[ll][:, 0] > 0.0)]
        for zz in np.arange(0.08, 0.24, 0.004):
            s_ = lv[np.abs(lv[:, 2] - zz) < 0.004]
            if len(s_) > 10:
                prof.setdefault(round(float(zz), 3), {})[side] = (float(np.linalg.norm(s_[:, [0, 1]] - s_[:, [0, 1]].mean(0), axis=1).mean()), s_.mean(axis=0))
    zbest = min((z_ for z_ in prof if len(prof[z_]) == 2), key=lambda z_: sum(v[0] for v in prof[z_].values()))     # one common height: the narrowest mean section of both ankles
    for side in ("left", "right"):
        rr, ctr = prof[zbest][side]
        add(f"ankle_{side}", "ring", ctr, [0, 0, 1], [1, 0, 0], rr * 1000, f"narrowest common section of the lower legs above the foot (z {zbest:.3f} m)")
    (out / "anchors-v1.json").write_text(json.dumps({"schema": "af-accessory-anchors/1", "parent": "Body_Anchor", "units": "m", "body": str(Path(geom) / "asm-v5.npz"), "anchors": anchors}, indent=1), "utf-8")
    for a in anchors:
        print(a["name"], a["origin_m"], a["surface_radius_mm"])


def _vp(V, F, fp):
    vp = [set() for _ in range(len(V))]
    for f, k in zip(F, fp):
        for v in f:
            vp[int(v)].add(int(k))
    return vp


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
