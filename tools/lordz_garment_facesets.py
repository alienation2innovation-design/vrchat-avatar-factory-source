"""Grow the Meshy-master garment face sets a few millimetres ALONG the Meshy surface so classification slivers (thin slits between hand-drawn component polygons and misclassified skin patches) close, bounded by a height window.

    python -I -m tools.lordz_garment_facesets --inventory <source-inventory dir> --out <new dir> --rings 14

Ring growth is vertex-adjacency over the master's WELDED vertices (the master duplicates seam vertices; the worker's weld map joins them), so growth crosses UV seams.  Each result is a face-index set in master polygon order, like the inventory's.
Nothing is written but the new npz files.  The master itself is only read."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

WINDOWS = {"trousers_incl_stole": (0.19, 0.99), "vest_and_shoulder_panels": (0.90, 1.53), "belt_band": (0.95, 1.09), "collar_gorget": (1.42, 1.53),
           "stole_front_center": (0.45, 0.99), "stole_back_center": (0.45, 0.99), "swag_sash_front_L": (0.69, 0.99), "swag_sash_front_R": (0.69, 0.99), "swag_sash_back_L": (0.69, 0.99), "swag_sash_back_R": (0.69, 0.99)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rings", type=int, default=14)
    a = ap.parse_args(argv)
    inv, out = Path(a.inventory), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    m = np.load(inv / "master_Mesh_0.npz")
    weld = np.load(inv / "master_weld_inv.npy")
    attrs = np.load(inv / "master_face_attrs.npz")
    cen = attrs["cen"]
    tri = m["loopv"].reshape(-1, 3)
    assert (m["lens"] == 3).all()
    wv = weld[tri]
    nF, nV = len(tri), int(weld.max()) + 1
    rows = np.repeat(np.arange(nF), 3)
    A = sparse.csr_matrix((np.ones(nF * 3, np.int8), (rows, wv.ravel())), shape=(nF, nV))
    z_body = cen[:, 2]   # the inventory's centroids are already in the approved body frame (the worker registered the master first)
    report = {}
    for name, (zlo, zhi) in WINDOWS.items():
        base = np.load(inv / "components" / f"{name}.npz")["face_idx"]
        sel = np.zeros(nF, bool)
        sel[base] = True
        window = (z_body >= zlo) & (z_body <= zhi)
        for _ in range(a.rings):
            vsel = (A.T @ sel.astype(np.int8)) > 0
            grown = (A @ vsel.astype(np.int8)) > 0
            sel = sel | (grown & window)
        idx = np.nonzero(sel)[0]
        np.savez_compressed(out / f"{name}.npz", face_idx=idx)
        report[name] = {"before": int(len(base)), "after": int(len(idx)), "rings": a.rings, "z_window_body_frame": [zlo, zhi]}
        print(name, report[name], flush=True)
    (out / "grown.json").write_text(json.dumps(report, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
