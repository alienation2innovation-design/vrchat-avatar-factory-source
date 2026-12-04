"""AC-2.2: re-measure a saved piece's R6/T5 fidelity (prefit LOD against its fitted source) with the OLD candidate-selection search and the globally EXACT one, report the difference, and cross-check the worst samples
against the exhaustive reference.  Reports; never tunes a threshold.

    python -m tools.phase.remeasure_fidelity <piece_dir> <piece> [--out file.json] [--brute N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.phase import s6_refit as RF
from tools.phase import surface_distance as SD


def remeasure(d, piece, brute=24):
    d = Path(d)
    src = np.load(d / (piece + ".source.npz"))
    pre = np.load(d / (piece + ".prefit.npz"))
    used, inv = np.unique(src["F"].reshape(-1), return_inverse=True)
    hV, hF = src["V"].astype(np.float64)[used], inv.reshape(-1, 3)
    P = RF.sample_points(pre["V"].astype(np.float64), pre["F"])
    old = SD.MeshDistance(hV, hF, per_face=6, exact=False).distance(P) * 1000.0
    md = SD.MeshDistance(hV, hF, per_face=6)
    new = md.distance(P) * 1000.0
    rec = {"piece_dir": str(d), "piece": piece, "samples": int(len(P)), "triangles_source": int(len(hF)), "prefit_sha256": hashlib.sha256((d / (piece + ".prefit.npz")).read_bytes()).hexdigest(),
           "old_search": {"p95_mm": float(np.percentile(old, 95)), "max_mm": float(old.max())}, "exact_search": {"p95_mm": float(np.percentile(new, 95)), "max_mm": float(new.max())},
           "samples_changed_over_0p05mm": int((old - new > 0.05).sum()), "largest_overestimate_mm": float((old - new).max()), "never_smaller_than_exact": bool((old >= new - 1e-9).all())}
    top = np.argsort(-new)[:brute]
    if brute:
        ref = SD.brute_force_distance(hV, hF, P[top]) * 1000.0
        rec["brute_force_cross_check"] = {"points": int(len(top)), "max_abs_diff_mm": float(np.abs(ref - new[top]).max()), "agrees_1e-6_mm": bool(np.abs(ref - new[top]).max() < 1e-6)}
    rec["gate"] = {"p95_le_1p5": bool(rec["exact_search"]["p95_mm"] <= 1.5), "max_le_4p0": bool(rec["exact_search"]["max_mm"] <= 4.0)}
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("piece_dir")
    ap.add_argument("piece")
    ap.add_argument("--out", default=None)
    ap.add_argument("--brute", type=int, default=24)
    a = ap.parse_args(argv)
    r = remeasure(a.piece_dir, a.piece, a.brute)
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    return r


if __name__ == "__main__":
    main()
