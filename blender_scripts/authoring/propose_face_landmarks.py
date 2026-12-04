"""landmarks-2.0.0 writer (host interpreter, pure math, no bpy).

The ONLY writer of the canonical `face_landmarks.json` artifact: runs
`builder.v2.face_landmarks.generate` on the canonical r8 body with the
frozen v1 landmarks + symmetry map, proves the full validation battery,
and writes the canonical bytes. The frozen `landmarks.json` (the
67-set skelfit input) is NEVER rewritten.

  python blender_scripts/authoring/propose_face_landmarks.py           # write
  python blender_scripts/authoring/propose_face_landmarks.py --check   # drift check

Exit codes: 0 ok / 1 battery failure or byte drift / 2 usage error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, face_landmarks  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="regenerate and verify the committed "
                             "artifact is byte-identical; exit 1 on drift")
    args = parser.parse_args(argv)

    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = face_landmarks.generate(base, landmarks_v1, sym)
    checks = face_landmarks.validate_face_landmarks(
        doc, base, landmarks_v1, sym)
    failures = [c for c in checks if not c["ok"]]
    if failures:
        for c in failures:
            print(f"BATTERY FAIL {c['name']}: expected {c['expected']} "
                  f"actual {c['actual']}")
        return 1

    target = base_data.PRODUCTION_BASE_DIR / face_landmarks.FACE_LANDMARKS_FILE
    regenerated = base_data.canonical_json_bytes(doc) + b"\n"
    if args.check:
        if not target.exists():
            print("DRIFT: face_landmarks.json does not exist")
            return 1
        if target.read_bytes() != regenerated:
            print("DRIFT: face_landmarks.json no longer matches the "
                  "generator")
            return 1
        print("CHECK OK: face_landmarks.json regenerates byte-identically")
        return 0

    base_data.write_data_file(target, doc)
    print("wrote", target)
    print("version:", doc["version"])
    print("sets:", len(doc["sets"]))
    print("hash:", face_landmarks.face_landmark_hash(doc))
    print("FACE LANDMARKS OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
