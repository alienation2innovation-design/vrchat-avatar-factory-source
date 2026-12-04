"""Q3 -- the mobile texture set.

Quest `medium` allows 25 MB of texture. The PC build spends a 4096
base colour, a 4096 normal, and 2048 metallic and roughness maps, which
is not close.

Two decisions, both made by what the target shader can actually use:

  METALLIC AND ROUGHNESS ARE DROPPED. `VRChat/Mobile/Toon Standard` has
  no metallic or roughness input. Shipping them would cost texture
  budget to feed a shader socket that does not exist.

  BASE COLOUR AND NORMAL ARE DOWNSCALED, not recomposed. The character
  reads at conversation distance from its colour and its silhouette;
  halving the map resolution costs far less of that than dropping the
  normal map entirely would.

The frozen originals are never written. Every scaled image is a new
file in this stage's own output directory, and the material is
repointed at it.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402

#: Target sizes. The normal map carries shape rather than detail the
#: eye reads directly, so it takes the deeper cut.
#:
#: MEASURED, not chosen by taste: 2048 + 1024 scored a 26.7 MB
#: uncompressed upper bound against a 25 MB budget. Rather than wave
#: that through on the grounds that Unity compresses on Android --
#: true, but it makes the check meaningless -- the normal map drops to
#: 512, bringing the pessimistic bound to 23.8 MB. A texture set that
#: fits uncompressed fits comfortably once compressed.
BASE_COLOR_SIZE = 2048
NORMAL_SIZE = 512

#: Substrings identifying what a texture IS, since the material graph
#: names them by role.
ROLE_HINTS = {
    "basecolor": "base_color",
    "normal": "normal",
    "metallic": "metallic",
    "roughness": "roughness",
}

#: Roles the mobile shader cannot use.
DROPPED_ROLES = ("metallic", "roughness")


def _role(name: str) -> str | None:
    lowered = name.lower()
    for hint, role in ROLE_HINTS.items():
        if hint in lowered:
            return role
    return None


def _rescale(image, size: int, out_dir: Path, suffix: str) -> dict:
    original = list(image.size)
    target = min(size, max(original))
    path = common.guard_output(
        out_dir / f"lb_zyvrax_{suffix}_quest.png")

    # A copy, so the frozen source on disk is never touched.
    copy = image.copy()
    copy.name = f"quest_{suffix}"
    if copy.size[0] != target or copy.size[1] != target:
        copy.scale(target, target)
    copy.filepath_raw = str(path)
    copy.file_format = "PNG"
    copy.save()
    return {"role": suffix, "from": original, "to": list(copy.size),
            "path": str(path), "bytes": path.stat().st_size,
            "image": copy.name}


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    source = Path(job.get("source_blend", out_dir / "q2_merge.blend"))
    if not source.is_file():
        raise SystemExit(f"q2 output missing: {source}")
    common.guard_output(out_dir / "q3_textures.blend")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    body = bpy.data.objects[common.BODY_OBJECT]
    material = body.data.materials[0]
    tree = material.node_tree

    scaled, dropped, kept = [], [], []
    for node in list(tree.nodes):
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        role = _role(node.image.name)
        if role in DROPPED_ROLES:
            dropped.append({"role": role, "image": node.image.name,
                            "why": "VRChat/Mobile/Toon Standard has no "
                                   "such input"})
            tree.nodes.remove(node)
            continue
        size = BASE_COLOR_SIZE if role == "base_color" else NORMAL_SIZE
        record = _rescale(node.image, size, out_dir, role or "extra")
        node.image = bpy.data.images[record["image"]]
        scaled.append(record)
        kept.append(role)

    mouth = bpy.data.objects[common.MOUTH_OBJECT]
    mouth_material = mouth.data.materials[0]
    mouth_bytes = 0
    for node in mouth_material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            path = Path(bpy.path.abspath(node.image.filepath))
            if path.is_file():
                mouth_bytes = path.stat().st_size

    blend_out = common.guard_output(out_dir / "q3_textures.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out),
                                compress=False)

    # An honest UPPER BOUND on runtime cost: uncompressed RGBA plus a
    # third for mipmaps. Unity will compress below this on Android, so
    # clearing the budget here clears it there. The real number is
    # measured by the SDK in the Unity stage, not guessed here.
    def uncompressed_mb(width, height, channels=4):
        return width * height * channels * (4.0 / 3.0) / (1024 * 1024)

    bound = sum(uncompressed_mb(*r["to"]) for r in scaled)
    bound += uncompressed_mb(64, 64)

    payload = {
        "stage": "q3_textures",
        "source_blend": str(source),
        "scaled": scaled,
        "dropped": dropped,
        "roles_kept": sorted(set(kept)),
        "mouth_atlas_bytes": mouth_bytes,
        "png_bytes_total": sum(r["bytes"] for r in scaled) + mouth_bytes,
        "uncompressed_upper_bound_mb": round(bound, 3),
        "budget_mb": common.budget()["texture_mb"],
        "within_upper_bound": bound <= common.budget()["texture_mb"],
        "note": "the upper bound assumes UNCOMPRESSED RGBA plus mipmaps; "
                "Unity compresses below it on Android, and the SDK's own "
                "measurement in the Unity stage is the number that counts",
        "blend": str(blend_out),
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q3_textures.json", payload)
    common.announce({"stage": "q3_textures", "ok": True,
                     "scaled": [r["role"] for r in scaled],
                     "dropped": [d["role"] for d in dropped],
                     "upper_bound_mb": payload[
                         "uncompressed_upper_bound_mb"],
                     "within_upper_bound": payload["within_upper_bound"]})


if __name__ == "__main__":
    main()
