"""Seal the Lord Beeruz 0.4.0 PC facial system.

Hashes the deliverable, re-proves that BOTH frozen sets -- the 0.2.0
retopology and the 0.3.0 rig -- and the approved 0.1.0 master are
byte-for-byte unchanged, makes a verified on-machine copy, and writes
VERSION.json.

As with LB-PC1 and LB-RIG1: a second copy on the same disk is not a
backup. The 0.1.0 master this chain derives from is not reproducible,
builds/ is gitignored, and an off-machine copy is Gary's action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.lb_retopo import common as retopo  # noqa: E402

WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
FROZEN_DIRS = (WORK / "0.2.0-pc-retopo", WORK / "0.3.0-pc-rig")
OUT_DIR = WORK / "0.4.0-pc-face"
DELIVERABLE = "lord-beeruz-0.4.0-pc-face.blend"
REPORTS = ("f0_landmarks.json", "f1_shapes.json", "f2_qa.json",
           "f5_finalize.json", "f9_board.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    frozen_sets = {}
    for directory in FROZEN_DIRS:
        manifest = json.loads((directory / "FROZEN.json").read_text(
            encoding="utf-8"))
        for relative, entry in manifest["files"].items():
            got = sha256_file(directory / relative)
            if got != entry["sha256"]:
                raise SystemExit(
                    f"FROZEN {directory.name} CHANGED: {relative} -> {got}")
        frozen_sets[manifest["avatar_version"]] = manifest
    master = sha256_file(retopo.MASTER_BLEND)
    if master != retopo.MASTER_SHA256:
        raise SystemExit(f"the approved 0.1.0 master changed: {master}")

    path = out_dir / DELIVERABLE
    if not path.is_file():
        raise SystemExit(f"missing deliverable: {path}")
    files = {DELIVERABLE: {"sha256": sha256_file(path),
                           "bytes": path.stat().st_size}}

    backup = out_dir / "BACKUP"
    backup.mkdir(parents=True, exist_ok=True)
    target = backup / DELIVERABLE
    shutil.copy2(path, target)
    verified = sha256_file(target) == files[DELIVERABLE]["sha256"]

    reports = {}
    for name in REPORTS:
        candidate = out_dir / name
        if candidate.is_file():
            reports[name] = json.loads(candidate.read_text(encoding="utf-8"))

    qa = reports.get("f2_qa.json", {})
    final = reports.get("f5_finalize.json", {})
    shapes = reports.get("f1_shapes.json", {})

    version = {
        "avatar_version": "0.4.0-pc-face",
        "what": "The facial performance system over the frozen "
                "0.3.0-pc-rig: 61 shape keys on the face mesh plus "
                "identically-named companions on the lower teeth and the "
                "tongue. Geometry, UVs, textures, materials, bones and "
                "weights are unchanged, and the neutral face is "
                "bit-unchanged at rest.",
        "approves": "NOTHING. GATE-LB-FACE1-VISUAL has not been held.",
        "visual_pass": "PENDING",
        "created_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "blender": "4.5.12 LTS",
        "derived_from": {
            "frozen_sets": frozen_sets,
            "unchanged": True,
            "master_0_1_0_sha256": master,
            "how": "opened read-only every run; tools/lb_face.py "
                   "re-hashes all seven frozen files before and after "
                   "every stage",
        },
        "not_done_yet": ["Unity project", "Avatar Descriptor",
                         "FX controller", "expression menu / parameters",
                         "PhysBones", "graffiti", "Quest derivative",
                         "upload", "body and clothing correctives"],
        "shapes": {
            "shell_total": final.get("totals", {}).get("shell_shape_keys"),
            "layers": {k: len(v) for k, v in
                       final.get("shape_layers", {}).items()
                       if isinstance(v, list)},
            "companions": final.get("totals", {})
            .get("companion_shape_keys"),
            "jaw_open_degrees": shapes.get("jaw", {}).get("open_degrees"),
            "lid_travel_deg": shapes.get("lid_travel_deg"),
        },
        "validation": {
            "shapes_checked": qa.get("shell_shape_count"),
            "zero_shapes": qa.get("zero_shapes"),
            "uncontained_shapes": qa.get("uncontained_shapes"),
            "clearance_failures": qa.get("clearance_failures"),
            "clearance_allowances": qa.get("clearance_allowances"),
            "symmetry_worst_mm": qa.get("symmetry_worst_mm"),
            "mirror_map": qa.get("mirror_map"),
            "eyelid_seating": qa.get("eyelid_seating"),
            "normal_flips": qa.get("shapes_with_normal_flips"),
            "flip_area_worst_pct": qa.get("flip_area_worst_pct"),
            "rest_is_identity": final.get("rest_is_identity"),
            "rest_drift_mm": final.get("rest_drift_mm"),
        },
        "vrchat_readiness": final.get("vrchat_readiness"),
        "face_tracking_readiness": final.get("face_tracking_readiness"),
        "eye_look_limits": final.get("eye_look_limits"),
        "geometry": final.get("totals"),
        "files": files,
        "backup": {
            "on_machine_copy": backup.as_posix(),
            "verified_byte_identical": verified,
            "OFF_MACHINE_BACKUP_STILL_REQUIRED": True,
        },
        "next_stage_must_not_overwrite": [
            retopo.MASTER_BLEND.as_posix(),
            (FROZEN_DIRS[0] / "lord-beeruz-0.2.0-pc-retopo.blend")
            .as_posix(),
            (FROZEN_DIRS[1] / "lord-beeruz-0.3.0-pc-rig.blend").as_posix(),
            path.as_posix(),
        ],
    }
    version_path = out_dir / "VERSION.json"
    version_path.write_text(json.dumps(version, indent=2, sort_keys=True)
                            + "\n", encoding="utf-8")
    print(json.dumps({"version_json": version_path.as_posix(),
                      "deliverable_sha256": files[DELIVERABLE]["sha256"],
                      "bytes": files[DELIVERABLE]["bytes"],
                      "frozen_unchanged": True,
                      "master_unchanged": True,
                      "backup_verified": verified}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
