"""D1P scratch re-promotion SIMULATOR — measures the full chain output
without promoting anything.

WHAT THIS IS NOT. This is not a promotion and it must never be used as
one. It creates no approval, it writes nothing under
data/production_base/, nothing under builds/, and it never calls the
canonical writer (authoring/promote_base.py). Its only outputs are JSON
files in a scratch directory the caller names.

WHY IT NEEDS A MEASUREMENT SHIM. `promotion.promote()` currently STOPs
at the first frozen-history archive whose derived bytes differ, so the
chain cannot be observed past that point. Reading promotion.py shows
the archives are compared and then DISCARDED -- the chain continues on
the DERIVED documents either way -- so the archive check is a
verification, not an input. This module therefore replaces
`promotion._require` for the duration of ONE in-process measurement run
with a version that RECORDS archive-mismatch messages and re-raises
everything else unchanged. Every other gate in the chain still fails
closed exactly as written.

The recorded mismatches are the answer to "which frozen history
artifacts would a re-promotion also have to re-issue", which is a fact
Gary needs and which nothing else in the repo reports.

  python tools/af/d1p_repromotion_simulate.py --out <scratch-dir>

Exit codes: 0 measured / 1 the chain failed a NON-archive gate / 2 usage.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, promotion  # noqa: E402

ARCHIVE_MARKER = "does not match the archive"
GENERATED = ("base_body.json", "symmetry_map.json", "provenance.json",
             "weights.json", "weight_provenance.json")


def measure() -> tuple[dict, list[str]]:
    """Run the chain once, recording archive mismatches instead of
    stopping at the first one. Any other gate failure still raises."""
    recorded: list[str] = []
    original = promotion._require

    def recording_require(condition: bool, message: str) -> None:
        if not condition and ARCHIVE_MARKER in message:
            recorded.append(message)
            return
        original(condition, message)

    promotion._require = recording_require
    try:
        docs = promotion.promote()
    finally:
        promotion._require = original
    return docs, recorded


def json_diff_summary(committed: bytes, derived: bytes) -> dict:
    a = committed.decode("utf-8").splitlines()
    b = derived.decode("utf-8").splitlines()
    added = removed = 0
    sample: list[str] = []
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
        else:
            continue
        if len(sample) < 40:
            sample.append(line[:200])
    return {
        "identical": committed == derived,
        "committed_bytes": len(committed),
        "derived_bytes": len(derived),
        "lines_removed": removed,
        "lines_added": added,
        "sample": sample,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    out = args.out.resolve()
    if out == base_data.PRODUCTION_BASE_DIR.resolve():
        print("REFUSED: --out is the canonical dir; this never promotes")
        return 2
    if "builds" in out.parts:
        print("REFUSED: --out is under builds/; build dirs are immutable")
        return 2
    if base_data.PRODUCTION_BASE_DIR.resolve() in out.parents:
        print("REFUSED: --out is inside the canonical tree")
        return 2
    out.mkdir(parents=True, exist_ok=True)

    try:
        docs, archive_mismatches = measure()
    except promotion.PromotionError as exc:
        print(f"CHAIN FAILED A NON-ARCHIVE GATE: {exc}")
        return 1

    files = {
        "base_body.json": docs["base_body"],
        "symmetry_map.json": docs["symmetry_map"],
        "provenance.json": docs["provenance"],
        "weights.json": docs["weights"],
        "weight_provenance.json": docs["weight_provenance"],
    }

    per_file = {}
    for name in GENERATED:
        derived = base_data.canonical_json_bytes(files[name]) + b"\n"
        committed = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
        (out / name).write_bytes(derived)
        per_file[name] = json_diff_summary(committed, derived)

    committed_prov = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "provenance.json").read_text(
            encoding="utf-8"))
    report = {
        "harness": "d1p-repromotion-simulate/1",
        "note": "MEASUREMENT ONLY. Nothing promoted. No approval created. "
                "The archive check was recorded, not satisfied.",
        "revision_committed": committed_prov["geometry_revision"],
        "revision_derived": docs["provenance"]["geometry_revision"],
        "identity": {
            "canonical_mesh_hash_committed":
                committed_prov["canonical"]["canonical_mesh_hash"],
            "canonical_mesh_hash_derived":
                docs["provenance"]["canonical"]["canonical_mesh_hash"],
            "topology_hash_committed":
                committed_prov["canonical"]["topology_hash"],
            "topology_hash_derived":
                docs["provenance"]["canonical"]["topology_hash"],
            "skeleton_fit_hash_committed":
                committed_prov["skeleton_fit"]["fit_hash"],
            "skeleton_fit_hash_derived":
                docs["provenance"]["skeleton_fit"]["fit_hash"],
            "weights_hash_committed":
                json.loads((base_data.PRODUCTION_BASE_DIR
                            / "weight_provenance.json").read_text(
                    encoding="utf-8"))["outputs"]["weights_hash"],
            "weights_hash_derived":
                docs["weight_provenance"]["outputs"]["weights_hash"],
        },
        "frozen_history_archives_that_no_longer_verify": archive_mismatches,
        "canonical_files": per_file,
        "files_that_change": [n for n, d in per_file.items()
                              if not d["identical"]],
        "files_byte_identical": [n for n, d in per_file.items()
                                 if d["identical"]],
    }
    (out / "simulate.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
