"""m1a-r5 knee-anatomy authoring driver (pure math, host-side only).

Applies the deterministic `builder.v2.knee_anatomy` refinement to the
committed r4 canonical body and writes candidate geometry as canonical
JSON bytes. Run with plain Python from the repo root:

  python blender_scripts/authoring/refine_knee.py --out <dir>          # all candidates
  python blender_scripts/authoring/refine_knee.py --candidate B_balanced --out <dir>
  python blender_scripts/authoring/refine_knee.py --measure            # r4 + candidates

K1 note: this driver NEVER writes into the canonical production_base
directory. Promoting a Gary-selected candidate to the canonical r5
`base_body.json` is the K2 slice's first step, gated on GATE-K1
approval. Canonical generation runs host-side by design (the angular
windows use atan2; see knee_anatomy's determinism note).

Exit codes: 0 ok / 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, knee_anatomy  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir for candidate geometry JSON")
    parser.add_argument("--candidate", default=None,
                        choices=sorted(knee_anatomy.CANDIDATES),
                        help="generate one candidate (default: all)")
    parser.add_argument("--measure", action="store_true",
                        help="print r4 + candidate knee measurements")
    args = parser.parse_args(argv)

    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()

    if base_data.canonical_mesh_hash(base) != knee_anatomy.R4_CANONICAL_MESH_HASH:
        print("refine_knee: committed base_body.json is not the frozen r4 "
              "source this refinement is defined against - STOP")
        return 2

    names = [args.candidate] if args.candidate else sorted(knee_anatomy.CANDIDATES)

    if args.measure:
        print("r4:", json.dumps(knee_anatomy.knee_measurements(base, landmarks)))
        for name in names:
            cand = knee_anatomy.candidate_geometry(base, sym, name)
            print(f"{name}:", json.dumps(knee_anatomy.knee_measurements(cand, landmarks)))
        return 0

    if args.out is None:
        parser.error("--out is required unless --measure is used")
    out_dir = args.out
    if out_dir.resolve() == base_data.PRODUCTION_BASE_DIR.resolve():
        print("refine_knee: refusing to write into the canonical "
              "production_base dir during K1 (promotion is K2, gated on "
              "GATE-K1 approval)")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        cand = knee_anatomy.candidate_geometry(base, sym, name)
        path = out_dir / f"base_body_r5_{name}.json"
        base_data.write_data_file(path, cand)
        print(f"wrote {path} (canonical_mesh_hash "
              f"{base_data.canonical_mesh_hash(cand)[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
