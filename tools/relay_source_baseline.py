"""The DETECTOR BASELINE: run the whole-avatar foreign-colour and shading-normal checks on the approved source ITSELF.

    python -m tools.relay_source_baseline --out docs/afgen/relay-false-green/phase5/source-detector-baseline.json

The source is the approved appearance by definition, so whatever these detectors flag on it is detector noise at that spot (a nearest-point match that lands on the opposite layer of a thin sheet, a tangent-frame difference at a
seam), not a defect.  A candidate may therefore be flagged only where the source itself is flagged; any flagged candidate face farther than MATCH_M from every source-flagged face is UNEXPLAINED and fails.  The baseline is computed
once, hashed, and bound to the source sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import relay_fidelity_successor as SU  # noqa: E402
from tools import relay_fidelity_wholebody as WB  # noqa: E402

MATCH_M = 0.003
OUT_NPY = REPO / "docs/afgen/relay-false-green/phase5/source-detector-baseline.npz"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    S = SU.load_surface()
    F = S.F_oriented
    arr = {"P": S.P[F].reshape(-1, 3), "F": np.arange(len(F) * 3).reshape(-1, 3), "UV": S.UV[F].reshape(-1, 2), "N": S.N[F].reshape(-1, 3), "cuv": S.UV[F], "cn": S.N[F]}
    col = WB.colour_check(S, arr)
    sh = WB.shading_check(S, arr)
    cen = S.P[F].mean(axis=1)
    np.savez_compressed(OUT_NPY, colour_centres=cen[col["faces"]], shading_centres=cen[sh["faces"]])
    res = {"schema": "relay-source-detector-baseline/1", "source_sha256": SU.SOURCE_SHA, "match_m": MATCH_M, "faces": int(len(F)), "foreign_colour_faces": col["count"], "colour_samples": col["samples"],
           "shading_normal_faces": sh["count"], "shading_p99_deg": sh["p99_deg"], "shading_p9999_deg": sh["p9999_deg"], "shading_max_deg": sh["max_deg"], "shade_deg": WB.SHADE_DEG,
           "npz_sha256": hashlib.sha256(OUT_NPY.read_bytes()).hexdigest()}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
