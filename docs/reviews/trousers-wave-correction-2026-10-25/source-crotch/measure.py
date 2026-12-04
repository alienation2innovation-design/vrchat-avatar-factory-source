"""Read-only source/T12 audit; no fitting, replay, or candidate output."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from tools.phase import trousers_instruments as TI, s6t_run as RUN, s6_shell as SH

OUT = Path(__file__).parent


def lowest(V, F, tol):
    """Exact slab minimum with source face id; linear minima occur at clipped vertices."""
    T = V[F]
    ids = np.flatnonzero((T[:, :, 0].min(1) <= tol) & (T[:, :, 0].max(1) >= -tol))
    t = T[ids]
    points, faces = [], []
    for i in range(3):
        ok = abs(t[:, i, 0]) <= tol
        points.append(t[ok, i]); faces.append(ids[ok])
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for x in (-tol, tol):
            da, db = t[:, a, 0] - x, t[:, b, 0] - x
            ok = da * db < 0
            q = t[ok, a] + (da[ok] / (da[ok] - db[ok]))[:, None] * (t[ok, b] - t[ok, a])
            points.append(q); faces.append(ids[ok])
    P, I = np.vstack(points), np.concatenate(faces)
    if not len(P):
        return None
    k = P[:, 2].argmin(); fid = int(I[k])
    return dict(point_m=P[k].tolist(), face_id=fid, triangle_m=V[F[fid]].tolist())


def section(V, F, z):
    """Exact edge/plane intersections and connected sections, no surface inference."""
    zf = V[F, 2]
    p = zf > z
    Fc, pc = F[p.any(1) & ~p.all(1)], p[p.any(1) & ~p.all(1)]
    edges, faceids = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = pc[:, a] != pc[:, b]
        edges.append(np.sort(Fc[m][:, [a, b]], axis=1));faceids.append(np.flatnonzero(m))
    e, f = np.vstack(edges), np.concatenate(faceids)
    ue, ei = np.unique(e, axis=0, return_inverse=True)
    order = np.argsort(f, kind="stable"); pairs = ei[order].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ue), len(ue)))
    _, labels = connected_components(graph, directed=False)
    a, b = V[ue[:, 0]], V[ue[:, 1]]
    P = a + ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a)
    summary = []
    for lab in np.unique(labels):
        q = P[labels == lab]
        summary.append(dict(points=len(q), min_xy_m=q[:, :2].min(0).tolist(), max_xy_m=q[:, :2].max(0).tolist(),
                            crosses_x_zero=bool(q[:, 0].min() < 0 < q[:, 0].max())))
    return P, summary


def main():
    replay_path = OUT.parent / "full-replay-02.json"
    replay = json.loads(replay_path.read_text())
    receipt = replay["receipt"]
    path = Path(receipt["source_path"])
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == receipt["source_sha256"] == "976064607a3cbf96e04ebd1f638229a13c43f828d378582a9a6fa4d6592d4bfb"
    V, F = TI.aligned_raw_source(receipt)
    W, inv, G = RUN.weld_map(V, F)
    keep, opening = SH.open_generation(W, G, receipt["registration"]["anchors"], None)
    raw = path.read_bytes(); n, typ = struct.unpack_from("<II", raw, 12); manifest=json.loads(raw[20:20+n])
    report = dict(kind="READ_ONLY_SOURCE_CROTCH_AUDIT", source_path=str(path), source_sha256=actual,
                  replay_path=str(replay_path), replay_sha256=hashlib.sha256(replay_path.read_bytes()).hexdigest(),
                  raw_vertices=len(V), raw_faces=len(F), welded_vertices=len(W), initial_open_faces=int(keep.sum()),
                  initial_opening_rules=opening, current_replay_T12=replay["measurements"]["T12_crotch_profile"],
                  glb_meshes=[dict(name=m.get("name"), primitives=[dict(material=p.get("material"),mode=p.get("mode",4),attributes=list(p.get("attributes",{}))) for p in m["primitives"]]) for m in manifest["meshes"]],
                  glb_materials=[dict(name=m.get("name"),extras=m.get("extras")) for m in manifest.get("materials",[])],
                  glb_node_names=[m.get("name") for m in manifest.get("nodes",[])],
                  measurements={}, section_summary={})
    datasets=[("registered_original",V,F),("opened_original",W,G[keep])]
    oldbase=Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3/a3-finish")
    for fn in ("trousers.source.npz","trousers.fitted_source.npz","trousers.prefit.npz","trousers.npz"):
        p=oldbase/fn
        with np.load(p) as d: datasets.append(("OLD_REJECTED_"+fn,d["V"],d["F"]))
        report.setdefault("old_files",{})[fn]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for name,x,f in datasets:
        report["measurements"][name]={str(tol):lowest(x,f,tol) for tol in (.01,.005,0.)}
        print(name, {k:None if v is None else v["point_m"] for k,v in report["measurements"][name].items()},flush=True)
    for tol in (.01, 0.):
        production = TI.SIL.midline_floor(V, F, tol, with_point=True)
        assert np.allclose(production[1], report["measurements"]["registered_original"][str(tol)]["point_m"], atol=1e-12, rtol=0)
    report["minimum_crosscheck"] = "Independent vectorized face-ID measurement agrees with production silhouette.midline_floor at 10 mm and 0 mm to 1e-12 m."
    report["provenance"] = dict(git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), ROOT/"tools/phase/silhouette.py", ROOT/"tools/phase/trousers_instruments.py", ROOT/"tools/phase/s6_garment_derive.py", ROOT/"tools/phase/s6_shell.py", ROOT/"tools/phase/s6_lobes.py")})
    report["registered_low_face_kept_after_initial_openings"] = bool(keep[report["measurements"]["registered_original"]["0.01"]["face_id"]])
    centre_z = report["measurements"]["registered_original"]["0.0"]["point_m"][2]
    pw = receipt["registration"]["piecewise"]
    report["registration_assumption"] = dict(assumed_crotch_fraction=pw["params"]["crotch_frac"],
        mapped_assumed_crotch_z_m=pw["z_crotch_check"],
        centre_plane_intersection_fraction_approx=float(np.interp(centre_z,pw["z"],pw["u"])/pw["u"][-1]),
        note="The centre-plane intersection is not, by itself, proof of semantic crotch ownership or full connecting bridge topology.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,8))
    for ax,z in zip(axes.flat,(.59,.65,.75,.80,.82,.85)):
        P,summary=section(W,G[keep],z)
        report["section_summary"][str(z)]=summary
        ax.scatter(P[:,0]*1000,P[:,1]*1000,s=.4)
        ax.axvspan(-10,10,alpha=.12,color="red");ax.axvline(0,color="red",lw=.5)
        ax.set(title=f"Registered original: z={z:.2f} m",xlabel="x (mm)",ylabel="y (mm)",xlim=(-250,250),ylim=(-300,300),aspect="equal")
    fig.suptitle("Exact mesh/plane sections — SOURCE MEASUREMENTS ONLY\nNot a product render; original before fitting; red band = T12's ±10 mm slab")
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/"source-sections.png",dpi=150)
    (OUT/"measurements.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__ == "__main__":main()
