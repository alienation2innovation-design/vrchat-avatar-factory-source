"""S2 slice-3 T-pose calibration driver (host interpreter, no bpy).

The ONLY canonical path to `calibration.json`: runs the deterministic
`builder.v2.tpose_calibration` generator over the frozen canonical
inputs, verifies the full validation battery, and writes the canonical
artifact. Run with plain Python from the repo root:

  python blender_scripts/authoring/propose_tpose.py           # regenerate
  python blender_scripts/authoring/propose_tpose.py --check   # byte-drift check

Regeneration is byte-identical for the same committed inputs
(test-enforced). Exit codes: 0 ok / 1 validation failure or byte
drift / 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, tpose_calibration  # noqa: E402


def _generate() -> dict:
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    weights_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )
    try:
        return tpose_calibration.build_calibration_doc(
            base, sym, landmarks, weights_doc)
    except ValueError as exc:
        print(f"CALIBRATION FAIL: {exc}")
        raise SystemExit(1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir (default: the canonical production_base dir)")
    parser.add_argument("--check", action="store_true",
                        help="regenerate and verify the committed calibration.json "
                             "is byte-identical; exit 1 on drift")
    args = parser.parse_args(argv)

    doc = _generate()
    regenerated = base_data.canonical_json_bytes(doc) + b"\n"

    if args.check:
        committed = (base_data.PRODUCTION_BASE_DIR / "calibration.json").read_bytes()
        if committed != regenerated:
            print("DRIFT: calibration.json no longer matches a clean regeneration")
            return 1
        print("CHECK OK: calibration.json regenerates byte-identically")
        return 0

    out_dir = args.out if args.out is not None else base_data.PRODUCTION_BASE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    base_data.write_data_file(out_dir / "calibration.json", doc)
    print("wrote", out_dir / "calibration.json")
    print("version:", doc["version"])
    print("rotated bones:", len(doc["rotations"]))
    print("CALIBRATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
