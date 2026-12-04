"""Canonical promotion driver (host interpreter, pure math, no bpy).

The ONLY writer of the promoted canonical production-base artifacts:
runs the deterministic `builder.v2.promotion` chain (committed m1a-r4
stage -> r6 knee -> r7 axilla -> r8 face -> the GATE-LB-TOPO
lb1-r9-body reinforcement + weights3-2.4.0) with every gate re-proven,
then writes base_body.json, symmetry_map.json, provenance.json,
weights.json and weight_provenance.json. landmarks.json is frozen
shared input and is never rewritten here; body_landmarks.json,
face_landmarks.json and calibration.json are re-issued by their own
propose_* writers after a promotion.

  python blender_scripts/authoring/promote_base.py           # regenerate canonical
  python blender_scripts/authoring/promote_base.py --check   # byte-drift check

Regeneration is byte-identical for the same committed stage (test-
enforced: the unit suite replays the whole chain and compares bytes).
Exit codes: 0 ok / 1 gate failure or byte drift / 2 usage error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, promotion  # noqa: E402

GENERATED = ("base_body.json", "symmetry_map.json", "provenance.json",
             "weights.json", "weight_provenance.json")
ARCHIVED = ("base_body.json", "symmetry_map.json", "provenance.json")
# The r8 archive preserves the COMPLETE r8-era production revision
# (GATE-LB-TOPO frozen-history requirement): the three replayed stage
# docs + the replayed weights pair (all five byte-verified inside
# promote() on every run) + the r8-era calibration and landmark
# artifacts as frozen evidence (body-landmarks-1.0.0 additionally
# regenerates byte-identically from the archived stage with explicit
# version arguments — test-enforced).
ARCHIVED_R8 = ("base_body.json", "symmetry_map.json", "provenance.json",
               "weights.json", "weight_provenance.json",
               "calibration.json", "body_landmarks.json",
               "face_landmarks.json")


def ensure_r8_archive() -> None:
    """Archive the m1b-r8 canonical revision byte-exactly before the
    first r9 promotion; a NO-OP once it exists. Only ever created from
    a canonical tree whose provenance says m1b-r8-face — never
    synthesized."""
    if base_data.R8_STAGE_DIR.exists():
        missing = [n for n in ARCHIVED_R8
                   if not (base_data.R8_STAGE_DIR / n).exists()]
        if missing:
            raise SystemExit(f"r8 archive incomplete: missing {missing}")
        return
    prov = base_data.load_provenance()
    if prov["geometry_revision"] != "m1b-r8-face":
        raise SystemExit(
            "cannot create the r8 archive: canonical revision is "
            f"{prov['geometry_revision']!r}, not m1b-r8-face")
    base_data.R8_STAGE_DIR.mkdir(parents=True)
    for name in ARCHIVED_R8:
        data = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
        (base_data.R8_STAGE_DIR / name).write_bytes(data)
        print("archived", base_data.R8_STAGE_DIR / name)


def ensure_r7_archive() -> None:
    """Archive the m1a-r7 canonical stage byte-exactly (the r4/r6
    model) before the first r8 promotion; a NO-OP once it exists. The
    archive is only ever created from a canonical tree whose
    provenance says m1a-r7-axilla — never synthesized."""
    if base_data.R7_STAGE_DIR.exists():
        missing = [n for n in ARCHIVED
                   if not (base_data.R7_STAGE_DIR / n).exists()]
        if missing:
            raise SystemExit(f"r7 archive incomplete: missing {missing}")
        return
    prov = base_data.load_provenance()
    if prov["geometry_revision"] != "m1a-r7-axilla":
        raise SystemExit(
            "cannot create the r7 archive: canonical revision is "
            f"{prov['geometry_revision']!r}, not m1a-r7-axilla")
    base_data.R7_STAGE_DIR.mkdir(parents=True)
    for name in ARCHIVED:
        data = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
        (base_data.R7_STAGE_DIR / name).write_bytes(data)
        print("archived", base_data.R7_STAGE_DIR / name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", type=Path, default=None,
                        help="m1a-r4 stage dir (default: the committed "
                             "history/m1a-r4/ archive)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output dir (default: the canonical production_base dir)")
    parser.add_argument("--check", action="store_true",
                        help="regenerate and verify the committed canonical "
                             "artifacts are byte-identical; exit 1 on drift")
    args = parser.parse_args(argv)

    ensure_r7_archive()
    ensure_r8_archive()
    try:
        docs = promotion.promote(args.stage)
    except promotion.PromotionError as exc:
        print(f"PROMOTION GATE FAIL: {exc}")
        return 1

    files = {
        "base_body.json": docs["base_body"],
        "symmetry_map.json": docs["symmetry_map"],
        "provenance.json": docs["provenance"],
        "weights.json": docs["weights"],
        "weight_provenance.json": docs["weight_provenance"],
    }

    if args.check:
        drifted = []
        for name in GENERATED:
            committed = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
            regenerated = base_data.canonical_json_bytes(files[name]) + b"\n"
            if committed != regenerated:
                drifted.append(name)
        if drifted:
            print(f"DRIFT: {drifted} no longer match the promotion chain")
            return 1
        print("CHECK OK: canonical artifacts regenerate byte-identically "
              "from the committed m1a-r4 stage")
        return 0

    out_dir = args.out if args.out is not None else base_data.PRODUCTION_BASE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in GENERATED:
        base_data.write_data_file(out_dir / name, files[name])
        print("wrote", out_dir / name)
    print("revision:", docs["provenance"]["geometry_revision"])
    print("canonical_mesh_hash:", docs["provenance"]["canonical"]["canonical_mesh_hash"])
    print("weights_hash:", docs["weight_provenance"]["outputs"]["weights_hash"])
    print("PROMOTION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
