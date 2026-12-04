"""Seal the Lord Beeruz 0.2.0 PC retopology stage.

Hashes every delivered file, makes a verified second copy on this
machine, writes VERSION.json, and re-proves that the approved 0.1.0
master is byte-for-byte what it was.

The second copy is NOT a backup in the sense that matters. builds/ is
gitignored and this asset is not reproducible -- the hosted generation
that made it is non-deterministic and the vendor's copy expired -- so
the only real protection is an OFF-MACHINE copy, and that is Gary's
action, not this script's. VERSION.json says so in its own field rather
than leaving it to be inferred.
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

from blender_scripts.authoring.lb_retopo import common  # noqa: E402

OUT_DIR = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
           / "0.2.0-pc-retopo")
DELIVERABLE = "lord-beeruz-0.2.0-pc-retopo.blend"

#: Everything a reviewer or a rigger needs, relative to OUT_DIR.
DELIVERED = (
    DELIVERABLE,
    "textures/beeruz_basecolor.png",
    "textures/beeruz_metallic.png",
    "textures/beeruz_roughness.png",
    "textures/beeruz_normal.png",
)

REPORTS = ("s0_proxy.json", "s1_scaffold.json", "s2_face.json",
           "s3_limbs.json", "s4_uvbake.json", "s5_finalize.json",
           "qa_FINAL.json")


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

    master_sha = sha256_file(common.MASTER_BLEND)
    master_glb = sha256_file(
        common.MASTER_BLEND.parent / "source" / "model.glb")
    if master_sha != common.MASTER_SHA256:
        raise SystemExit(
            f"THE APPROVED MASTER CHANGED: {master_sha}")
    if master_glb != common.MASTER_GLB_SHA256:
        raise SystemExit(f"the approved GLB changed: {master_glb}")

    files = {}
    for relative in DELIVERED:
        path = out_dir / relative
        if not path.is_file():
            raise SystemExit(f"missing deliverable: {path}")
        files[relative] = {"sha256": sha256_file(path),
                           "bytes": path.stat().st_size}

    backup = out_dir / "BACKUP"
    verified, mismatched = [], []
    for relative in DELIVERED:
        source = out_dir / relative
        target = backup / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        got = sha256_file(target)
        (verified if got == files[relative]["sha256"]
         else mismatched).append(relative)

    reports = {}
    for name in REPORTS:
        path = out_dir / name
        if path.is_file():
            reports[name] = json.loads(path.read_text(encoding="utf-8"))

    finalize = reports.get("s5_finalize.json", {})
    qa = reports.get("qa_FINAL.json", {})
    limbs = reports.get("s3_limbs.json", {})
    face = reports.get("s2_face.json", {})
    bake = reports.get("s4_uvbake.json", {})

    version = {
        "avatar_version": "0.2.0-pc-retopo",
        "what": "PC production retopology of the approved Lord Beeruz "
                "Meshy master. Geometry and textures only: NOT rigged, "
                "NOT weighted, no armature, no shape keys, no Unity or "
                "VRChat SDK step taken.",
        "approves": "NOTHING. GATE-LB-PC1-VISUAL has not been held.",
        "visual_pass": "PENDING",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "blender": "4.5.12 LTS",
        "derived_from": {
            "avatar_version": "0.1.0-meshy-master",
            "blend": common.MASTER_BLEND.as_posix(),
            "blend_sha256": master_sha,
            "glb_sha256": master_glb,
            "meshy_task_id": common.MESHY_TASK_ID,
            "gate": "GATE-LB-VR1-VISUAL = PASS",
            "unchanged": True,
            "how": "opened read-only every run; re-hashed before and "
                   "after every stage by tools/lb_retopo.py",
        },
        "provider_calls": {
            "meshy_calls": 0, "credits_spent": 0,
            "why": "this stage never touches a network provider; it "
                   "reads a vaulted asset off local disk",
        },
        "geometry": {
            "triangles": finalize.get("totals", {}).get("triangles"),
            "vertices": finalize.get("totals", {}).get("vertices"),
            "objects": finalize.get("totals", {}).get("objects"),
            "materials": finalize.get("totals", {}).get("materials"),
            "bounds": finalize.get("normalisation", {}).get("bounds_after"),
            "feet_at_z0": finalize.get("normalisation", {}).get("feet_at_z0"),
        },
        "quality": {
            "source_to_retopo": qa.get("deviation_exterior", {}).get(
                "source_to_retopo"),
            "retopo_to_source": qa.get("deviation_exterior", {}).get(
                "retopo_to_source"),
            "silhouette": {view: row.get("intersection_over_union")
                           for view, row in qa.get("silhouette", {}).items()},
            "failing_joints": limbs.get("failing_after"),
            "hand_digits_master": limbs.get(
                "fingers_on_approved_master", {}).get(
                    "proxy_left", {}).get("max_separate_digits"),
            "hand_digits_retopo": limbs.get("fingers", {}).get(
                "retopo_left", {}).get("max_separate_digits"),
        },
        "face": {
            "eyeball_radius_m": face.get("eye_radius", {}).get("used_m"),
            "separate_eyes": [common.EYE_L_OBJECT, common.EYE_R_OBJECT],
            "mouth_slit_mm": face.get("lip_closure", {}).get("slit_after_mm"),
            "interior_faces": face.get("interior_faces", {}).get("count"),
            "shape_keys": "none authored; topology is being validated "
                          "first, as briefed",
        },
        "textures": bake.get("bake", {}).get("images"),
        "files": files,
        "backup": {
            "on_machine_copy": backup.as_posix(),
            "verified_byte_identical": verified,
            "mismatched": mismatched,
            "OFF_MACHINE_BACKUP_STILL_REQUIRED": True,
            "why": "builds/ is gitignored and the 0.1.0 master this is "
                   "derived from is NOT reproducible: hosted generation "
                   "is non-deterministic and the vendor retained the "
                   "assets for three days only. A second copy on the "
                   "same disk protects against nothing that matters.",
        },
        "next_stage_must_not_overwrite": [
            common.MASTER_BLEND.as_posix(),
            f"builds/_vault/generation/meshy/{common.MESHY_TASK_ID}",
            (out_dir / DELIVERABLE).as_posix(),
        ],
    }

    path = out_dir / "VERSION.json"
    path.write_text(json.dumps(version, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    print(json.dumps({"version_json": path.as_posix(),
                      "master_unchanged": True,
                      "backup_verified": len(verified),
                      "backup_mismatched": mismatched,
                      "triangles": version["geometry"]["triangles"]},
                     indent=2))
    return 1 if mismatched else 0


if __name__ == "__main__":
    raise SystemExit(main())
