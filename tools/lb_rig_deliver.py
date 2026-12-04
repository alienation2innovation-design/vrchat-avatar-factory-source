"""Seal the Lord Beeruz 0.3.0 PC rig.

Hashes the rigged deliverable, re-proves that the frozen 0.2.0
retopology and the approved 0.1.0 master are byte-for-byte unchanged,
makes a verified on-machine copy, and writes VERSION.json.

As with LB-PC1: a second copy on the same disk is not a backup. The
0.1.0 master this whole chain derives from is not reproducible, builds/
is gitignored, and an off-machine copy is Gary's action.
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

FROZEN_DIR = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
              / "0.2.0-pc-retopo")
OUT_DIR = (REPO_ROOT / "builds" / "_work" / "lord-beeruz" / "0.3.0-pc-rig")
DELIVERABLE = "lord-beeruz-0.3.0-pc-rig.blend"
REPORTS = ("g0_measure.json", "g1_armature.json", "g2_weights.json",
           "g3_poses.json", "g4_qa.json", "g5_finalize.json")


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

    frozen = json.loads((FROZEN_DIR / "FROZEN.json").read_text(
        encoding="utf-8"))
    for relative, entry in frozen["files"].items():
        got = sha256_file(FROZEN_DIR / relative)
        if got != entry["sha256"]:
            raise SystemExit(f"FROZEN LB-PC1 CHANGED: {relative} -> {got}")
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

    qa = reports.get("g4_qa.json", {})
    poses = reports.get("g3_poses.json", {})
    final = reports.get("g5_finalize.json", {})
    armature = reports.get("g1_armature.json", {})

    version = {
        "avatar_version": "0.3.0-pc-rig",
        "what": "Unity/VRChat humanoid armature and skin weights over the "
                "frozen 0.2.0-pc-retopo. Geometry, UVs and textures are "
                "unchanged; the rest pose is the modelled A-pose and the "
                "rig moves no vertex at rest.",
        "approves": "NOTHING. GATE-LB-RIG1-VISUAL has not been held.",
        "visual_pass": "PENDING",
        "created_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "blender": "4.5.12 LTS",
        "derived_from": {
            "avatar_version": "0.2.0-pc-retopo",
            "gate": frozen["gate"],
            "files": frozen["files"],
            "unchanged": True,
            "master_0_1_0_sha256": master,
            "how": "opened read-only every run; tools/lb_rig.py re-hashes "
                   "every frozen byte before and after every stage",
        },
        "not_done_yet": ["Unity project", "Avatar Descriptor", "visemes",
                         "facial shape keys", "PhysBones", "Quest "
                         "derivative", "upload"],
        "rig": {
            "bones": final.get("totals", {}).get("armature_bones"),
            "humanoid": qa.get("humanoid"),
            "symmetry_worst_mm": qa.get("symmetry", {}).get("worst_mm"),
            "finger_mapping": armature.get("finger_mapping"),
            "unity_ring_slot_empty": True,
            "tpose_action": final.get("tpose_action", {}).get("name"),
            "rest_is_identity": final.get("rest_is_identity"),
        },
        "weights": qa.get("weights", {}),
        "deformation": {
            "poses": poses.get("pose_count"),
            "thresholds": poses.get("thresholds"),
            "failures": poses.get("failures"),
            "clipping_baseline_pct": poses.get("clipping_baseline_pct"),
        },
        "geometry": final.get("totals"),
        "files": files,
        "backup": {
            "on_machine_copy": backup.as_posix(),
            "verified_byte_identical": verified,
            "OFF_MACHINE_BACKUP_STILL_REQUIRED": True,
        },
        "next_stage_must_not_overwrite": [
            retopo.MASTER_BLEND.as_posix(),
            (FROZEN_DIR / "lord-beeruz-0.2.0-pc-retopo.blend").as_posix(),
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
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
