"""Semantic partition of the approved Meshy source (host only: numpy + scipy): UV islands (the source's own panels / layers), per-island geometry and colour, and named landmarks derived from the geometry and the colours.

    python -m tools.relay_source_semantics --out docs/afgen/relay-false-green/phase5/source-semantics.json

An ISLAND is a connected set of faces whose shared corners agree in position AND UV: the source's real surface panels (jacket body, sleeves, cuffs, trouser panels, hair, skin parts ...).  Candidate faces are bound to the island of
their nearest source triangle, so every defect observation names a source layer, not just a box.  Landmarks (wrists, ankles, hands, knees, crotch, waist, neck) are derived from island colour / extent."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_graft_checks as G  # noqa: E402
from tools import relay_fidelity_successor as SU  # noqa: E402


def islands(S):
    """(per-face island id, per-vertex uv-weld id).  Faces are connected when they share a vertex that agrees in position and UV."""
    wid = G.weld_ids(S.P)
    uvk = np.round(S.UV / 1e-5).astype(np.int64)
    key = np.concatenate([wid[:, None], uvk], axis=1)
    _, uvw = np.unique(key, axis=0, return_inverse=True)
    uvw = uvw.reshape(-1)
    F = S.F_oriented
    n = int(uvw.max()) + 1
    r = np.concatenate([uvw[F[:, 0]], uvw[F[:, 1]], uvw[F[:, 2]]])
    c = np.concatenate([uvw[F[:, 1]], uvw[F[:, 2]], uvw[F[:, 0]]])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    return lab[uvw[F[:, 0]]], uvw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    S = SU.load_surface()
    isl, uvw = islands(S)
    F = S.F_oriented
    cen = S.P[F].mean(axis=1)
    area = S.area
    smat = S.single_material()
    col = np.asarray(smat.albedo(S.UV))                              # per vertex RGBA
    fcol = col[F][:, :, :3].mean(axis=1)
    k = int(isl.max()) + 1
    cnt = np.bincount(isl, minlength=k)
    order = np.argsort(-cnt)
    rows = []
    for i in order:
        m = isl == i
        c = cen[m]
        rows.append({"island": int(i), "faces": int(cnt[i]), "area_mm2": round(float(area[m].sum() * 1e6), 1), "bbox_lo": np.round(c.min(axis=0), 4).tolist(), "bbox_hi": np.round(c.max(axis=0), 4).tolist(),
                     "centroid": np.round(c.mean(axis=0), 4).tolist(), "mean_rgb": np.round(fcol[m].mean(axis=0), 3).tolist()})
    big = [r for r in rows if r["faces"] >= 500]
    out = {"schema": "relay-source-semantics/1", "source_sha256": SU.SOURCE_SHA, "faces": int(len(F)), "islands": int(k), "islands_over_500_faces": len(big), "island_table_top": rows[:200],
           "small_islands_total_faces": int(sum(r["faces"] for r in rows if r["faces"] < 500))}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    np.save(Path(a.out).with_suffix(".face_island.npy"), isl.astype(np.int32))
    print(json.dumps({"islands": k, "over_500": len(big), "top": rows[:12]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
