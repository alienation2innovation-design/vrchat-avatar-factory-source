"""S2 production-weight authoring driver (pure math, no bpy).

The ONLY canonical path to `weights.json` / `weight_provenance.json`:
runs the deterministic `builder.v2.weights3` pipeline over the frozen
S1 canonical inputs plus the reviewed `weight_overrides.json`, verifies
the full contract battery, and writes the canonical artifacts. Run with
plain Python from the repo root:

  python blender_scripts/authoring/propose_weights.py             # regenerate
  python blender_scripts/authoring/propose_weights.py --check     # byte-drift check
  python blender_scripts/authoring/propose_weights.py --explain N # why these weights?

Regeneration is byte-identical for the same committed inputs (the
double-run and committed-artifact identity are test-enforced). Hand
edits to the generated artifacts are never legitimate: change a rule in
`weights3.py` or add a reviewed `weight_overrides.json` entry and
regenerate instead.

Exit codes: 0 ok / 1 contract violation or byte drift / 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, skeleton2, weights3  # noqa: E402

GENERATED_FILES = ("weights.json", "weight_provenance.json")


def _generate():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    overrides = weights3.load_overrides()
    result = weights3.generate(base, landmarks, sym, overrides)

    failures = [
        c for c in weights3.validate_weights(base, sym, result["weights_doc"])
        if not c["ok"]
    ] + [
        c for c in weights3.validate_provenance(
            result["provenance_doc"], result["weights_doc"]
        )
        if not c["ok"]
    ]
    if failures:
        for c in failures:
            print(f"CONTRACT FAIL {c['name']}: expected {c['expected']}, "
                  f"actual {c['actual']}")
        raise SystemExit(1)
    return result


def _summarize(result) -> None:
    weights = result["weights_doc"]["weights"]
    histogram: dict[int, int] = {}
    usage: dict[str, int] = {}
    for w in weights:
        histogram[len(w)] = histogram.get(len(w), 0) + 1
        for name in w:
            usage[name] = usage.get(name, 0) + 1
    print(f"vertices weighted: {len(weights)}")
    print(f"influence histogram: {dict(sorted(histogram.items()))}")
    # The denominator is COMPUTED, never typed: it read /54 until lane
    # p0-48bone found it, six bones stale since the four-digit product
    # decision removed the Ring column. A literal here goes stale silently
    # because it is emitted output, not a comment.
    print(f"bones used: {len(usage)}/{len(skeleton2.BONE_NAMES_V2)} "
          "(Eye.L/Eye.R deliberately unweighted — eye geometry is not "
          "ingested in S1)")
    print("weights hash:", result["provenance_doc"]["outputs"]["weights_hash"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir (default: the canonical production_base dir)")
    parser.add_argument("--check", action="store_true",
                        help="regenerate and verify the committed artifacts are "
                             "byte-identical; exit 1 on drift")
    parser.add_argument("--explain", type=int, metavar="VERTEX", default=None,
                        help="explain one vertex's final weights from the "
                             "committed artifacts")
    args = parser.parse_args(argv)

    if args.explain is not None:
        weights_doc = json.loads(
            (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
        )
        provenance_doc = json.loads(
            (base_data.PRODUCTION_BASE_DIR / "weight_provenance.json").read_text(
                encoding="utf-8"
            )
        )
        print(weights3.explain_vertex(weights_doc, provenance_doc, args.explain))
        return 0

    result = _generate()
    docs = {
        "weights.json": result["weights_doc"],
        "weight_provenance.json": result["provenance_doc"],
    }

    if args.check:
        drifted = []
        for name in GENERATED_FILES:
            committed = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
            regenerated = base_data.canonical_json_bytes(docs[name]) + b"\n"
            if committed != regenerated:
                drifted.append(name)
        if drifted:
            print(f"DRIFT: {drifted} no longer match a clean regeneration")
            return 1
        print("CHECK OK: committed weighting artifacts regenerate byte-identically")
        _summarize(result)
        return 0

    out_dir = args.out if args.out is not None else base_data.PRODUCTION_BASE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in GENERATED_FILES:
        base_data.write_data_file(out_dir / name, docs[name])
        print("wrote", out_dir / name)
    _summarize(result)
    print("WEIGHTS OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
