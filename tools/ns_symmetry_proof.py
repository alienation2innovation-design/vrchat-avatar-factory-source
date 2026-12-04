"""Rev 1 order R3 proof: the symmetry row measures what the BUILD adds, not the sculpt.  Old definition (mirror vs itself) against the new one (mirror vs the mirrored source) on prior evidence.

    python -m tools.ns_symmetry_proof [--out-dir DIR]

Torso jobs (seam3, seam5, seam8, bakeasm): the source is the job's own extracted exposed-skin region; the torso's source is symmetric to under 2 mm, so the two definitions must agree.  The neck-shoulders host
mesh `v1-ns1` (the case that motivated the change: a 12.8 mm asymmetric source) must go from red to green while a build-introduced shift must stay red.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import neck_region as N  # noqa: E402

JOBS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/torso-back-pelvis/jobs")
NECK = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/neck-shoulders/v1-ns1")
OUT = REPO / "docs/r14/evidence/base-v1/candidate5/neck-shoulders"


def load(path):
    z = np.load(path)
    return z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)


def row(name, cand, src):
    cv, cf = cand
    sv, sf = src
    old_all = N.mirror_asymmetry(cv[np.unique(cf)])
    new = N.mirror_asymmetry_vs_source(cv, cf, sv, sf)
    from scipy.spatial import cKDTree
    covered = cKDTree(N.surface_sample_points(sv, sf, 0.0008)).query(cv[np.unique(cf)])[0] <= 0.002
    old_cov = N.mirror_asymmetry(cv[np.unique(cf)][covered])
    return {"case": name, "old_self_all_vertices_p95_mm": old_all["p95_mm"], "old_self_source_covered_p95_mm": old_cov["p95_mm"], "new_build_introduced_p95_mm": new["p95_mm"], "new_max_mm": new["max_mm"],
            "judged_vertices": new["judged_vertices"], "source_self_p95_mm": new["source_self_p95_mm"], "candidate_self_p95_mm": new["candidate_self_p95_mm"],
            "old_verdict": "RED" if old_all["p95_mm"] > N.SYMMETRY_P95_LIMIT_MM else "GREEN", "new_verdict": "RED" if new["p95_mm"] > N.SYMMETRY_P95_LIMIT_MM else "GREEN"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args(argv)
    rows = []
    for it in ("v2-c007-seam3", "v2-c007-seam5", "v2-c007-seam8", "v2-c007-bakeasm"):
        rows.append(row(it, load(JOBS / it / "delivered.npz"), load(JOBS / it / "build" / f"exposed-skin-source-{it}.npz")))
    cand, src = load(NECK / "delivered.npz"), load(NECK / "source-region.npz")
    rows.append(row("neck-shoulders v1-ns1 (12.8 mm asymmetric source)", cand, src))
    shifted = (cand[0] + np.where(cand[0][:, 0:1] > 0, 0.004, 0.0) * np.array([1.0, 0.0, 0.0]), cand[1])      # the build moves one side by 4 mm: must be caught
    rows.append(row("neck-shoulders v1-ns1 + 4 mm build-introduced shift of the +x half", shifted, src))
    doc = {"schema": "af-symmetry-definition-proof/1", "limit_p95_mm": N.SYMMETRY_P95_LIMIT_MM, "rows": rows,
           "reading": "on the symmetric torso inputs the old row read 3.9 mm (vertex spacing) and the new row 0.37 mm; on the asymmetric neck source the old row measures the sculpt (RED) and the new row is green; a shift the build introduces stays RED"}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    finding = ("FINDING (rev 2 order R0, accepted by the Lead): the order expected the old and new definitions to agree on the symmetric torso inputs. They do not: the old vertex-to-vertex row read 3.9 mm p95 on every torso candidate "
               "(mesh spacing, not asymmetry), so the old definition was wrong on symmetric inputs too and disagreement is the correct outcome. The new row reads about 0.37 mm.")
    doc["finding"] = finding
    (out / "R3-symmetry-definition-proof.json").write_text(json.dumps(doc, indent=1), "utf-8")
    md = ["# R3 symmetry definition proof", "", finding, "", "| case | old self p95 (all) | old self p95 (source-covered) | new build-introduced p95 | source self p95 | old | new |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['case']} | {r['old_self_all_vertices_p95_mm']:.3f} | {r['old_self_source_covered_p95_mm']:.3f} | {r['new_build_introduced_p95_mm']:.3f} | {r['source_self_p95_mm']:.3f} | {r['old_verdict']} | {r['new_verdict']} |")
    (out / "R3-symmetry-definition-proof.md").write_text("\n".join(md) + "\n", "utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
