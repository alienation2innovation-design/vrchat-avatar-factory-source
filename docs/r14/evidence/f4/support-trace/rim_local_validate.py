"""Local validation of the tail-rim operation before any replay: old (project every rim vertex to 2.8 mm, smooth the whole loop) vs band-preserving (a vertex already in [2.0, 3.5] keeps its clearance, smoothing only where a vertex is out of band),
on the retopologised shell of a replay's artifacts, after the clearance field exactly as post_fit runs it.  Measures exact rim clearance, rim/net movement, and the connected surface (edge stretch, collapsed faces, area ratio).  Diagnostic only.
python -B rim_local_validate.py ARTIFACTS.pkl OUT.json"""
import io, json, pickle, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import intent_plan as IP, s6t_run as T, deformation_integrity as DI, surface_distance as SD, s2_garment_derive as D

arts = pickle.loads(Path(sys.argv[1]).read_bytes())
a = np.load(io.BytesIO(arts["trousers.prefit.npz"])); loV, loF = a["V"].astype(float), a["F"].astype(np.int64)
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True); BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
parts = T.body_parts()
D.install_robust_sign()
law = dict(IP.POST_FIT_LAW)
V1, _ = T.clearance_repair_field(loV, np.arange(len(loV)), BV, BF, law, clear_target_mm=float(law["target_mm"]))
md = SD.MeshDistance(BV, BF)
res = {}
for tag, lw in (("old_projection_to_2.8", {k: v for k, v in law.items() if k not in ("band_mm", "band_margin_mm")}), ("band_preserving", law)):
    X, rim = T.tail_rim_smooth(V1, loF, BV, BF, parts, lw, within_m=0.12)
    notch = np.asarray(rim["notch_index_vertices"], int)
    c0, c1 = md.distance(V1[notch]) * 1000, md.distance(X[notch]) * 1000
    mv = np.linalg.norm(X - V1, axis=1) * 1000
    inband0 = (c0 >= 2.0) & (c0 <= 3.5)
    e = np.concatenate([loF[:, [0, 1]], loF[:, [1, 2]], loF[:, [2, 0]]])
    r = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) / np.maximum(np.linalg.norm(V1[e[:, 0]] - V1[e[:, 1]], axis=1), 1e-9)
    try:
        rep = DI.require_intact(V1, X, loF, stage="post-fit/tail_rim", **T.stage_flatten("post-fit/tail_rim")); integ = {"pass": True, "max_edge_stretch": rep.get("max_edge_stretch"), "newly_collapsed_faces": rep.get("newly_collapsed_faces"), "min_area_ratio": rep.get("min_area_ratio")}
    except Exception as ex:
        integ = {"pass": False, "refused": str(ex)[:160]}
    res[tag] = {"notch_vertices": int(len(notch)), "in_band_before": int(inband0.sum()), "out_of_band_before": int((~inband0).sum()),
                "out_of_band_after": int(((c1 < 2.0) | (c1 > 3.5)).sum()), "clearance_after_mm": [round(float(c1.min()), 2), round(float(c1.max()), 2)],
                "in_band_vertices_moved_over_1mm": int((mv[notch][inband0] > 1.0).sum()), "in_band_vertices_move_max_mm": round(float(mv[notch][inband0].max()), 2) if inband0.any() else 0.0,
                "rim_move_max_mm": round(float(mv[notch].max()), 2), "surface_move_max_mm": round(float(mv.max()), 2), "edge_stretch_max": round(float(r.max()), 2), "integrity": integ}
    print(tag, json.dumps(res[tag]), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
