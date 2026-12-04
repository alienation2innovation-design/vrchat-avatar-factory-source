"""Ingest the EXACT reviewed Astral Diamond appearance candidate (candidate04) into the project's immutable vault namespace and write its committed hash manifest.

Re-hashes every file before and after the copy and refuses on any difference from the expected hashes.  Never edits, regenerates or approximates anything.

    python -m tools.lordz_ingest_candidate04 --repo <coordinating checkout>"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

CODEX = Path(r"C:\Users\developer\.codex\worktrees\unity-review-integrity\vrchat-avatar-factory\.local\appearance-polish\codex-review")
AUTH = CODEX / "astral-diamond-04"
BAND = CODEX / "eyelid-closure-20261003" / "band-flips03"
EXPECT = {
    "candidate_blend": ("0ae0bc360ae321b281044763f26ba1c9a43c152ea6aff2e244586588712e2ffb", BAND / "result" / "candidate.blend"),
    "diamond_base": ("830fd40a8b29c84322369e64ad4910b9d4f21c5974e129fb8f33131e2bc32ac8", AUTH / "textures" / "diamond_base.png"),
    "diamond_normal": ("72ec087f4ae0a3649f2cc5a807e3c9dc6be6330b27cd550f1b8ade8f74247167", AUTH / "textures" / "diamond_normal.png"),
    "diamond_emission": ("0dd6d5c09f794585f999f83c3141355821de3d58eb177c6c82d254a933e6ff66", AUTH / "textures" / "diamond_emission.png"),
    "diamond_metal": ("c628db77dfc9048c7151ed9d2bb350fe70a3a984b10f1d66fa5c4d22073cf832", AUTH / "textures" / "diamond_metal.png"),
    "diamond_smooth": ("5d1aa034827b95a505a95f018e65272b7b4e7a2007708ac71b4161d83202240f", AUTH / "textures" / "diamond_smooth.png"),
    "unity_fbx": ("0be2c41ad37a28849f70123c9a7a7b1a03bfb157e4d627f84821baaa9f5313bd", None),
    "unity_prefab": ("310754a2e06f51ae3f9ae2f97ab6110c08c00dadc8bce3caeb485f59f6157827", None),
    "art": ("0d7bce3a5c632679e776efb0de4094bca6660dc7ed1782e78333279beca47048", AUTH / "astral-diamond-art.png"),
}
UNPINNED = {"author_py": AUTH / "author.py", "projection_json": AUTH / "projection.json", "receipt_json": AUTH / "receipt.json", "authoring_manifest_json": AUTH / "manifest.json"}
VAULT = Path("builds/_vault/appearance/lord-z/astral-diamond-candidate04")
MANIFEST = Path("assets/reference/lord-z/astral-diamond-candidate04/MANIFEST.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    unity = repo / "builds/_unity/lord-z-replay-r1/Assets/AFReview/Variants/codex-astral-diamond-04"
    srcs = {k: (h, p) for k, (h, p) in EXPECT.items()}
    srcs["unity_fbx"] = (EXPECT["unity_fbx"][0], unity / "codex-astral-diamond-04.fbx")
    srcs["unity_prefab"] = (EXPECT["unity_prefab"][0], unity / "codex-astral-diamond-04.prefab")
    files = {}
    (repo / VAULT).mkdir(parents=True, exist_ok=True)
    for key, (want, src) in srcs.items():
        if not src.is_file() or sha(src) != want:
            raise SystemExit(f"REFUSED: {key} at {src} is missing or does not hash to {want}")
        dst = repo / VAULT / src.name
        if not dst.is_file():
            shutil.copyfile(src, dst)
        if sha(dst) != want:
            raise SystemExit(f"REFUSED: the vault copy of {key} does not hash to {want}")
        files[key] = {"original_path": str(src), "vault_path": (VAULT / src.name).as_posix(), "sha256": want, "bytes": dst.stat().st_size, "pinned_by": "the expected hash given by Gary/Codex and the authoring receipt"}
    for key, src in UNPINNED.items():
        if not src.is_file():
            raise SystemExit(f"REFUSED: {src} is missing")
        dst = repo / VAULT / src.name
        if not dst.is_file():
            shutil.copyfile(src, dst)
        files[key] = {"original_path": str(src), "vault_path": (VAULT / src.name).as_posix(), "sha256": sha(dst), "bytes": dst.stat().st_size, "pinned_by": "re-hashed after copy; preserved authoring record"}
        if sha(src) != files[key]["sha256"]:
            raise SystemExit(f"REFUSED: the vault copy of {key} differs from the original")
    receipt = json.loads((repo / VAULT / "receipt.json").read_text("utf-8"))
    for key, name in (("diamond_base", "diamond_base.png"), ("diamond_normal", "diamond_normal.png"), ("diamond_emission", "diamond_emission.png"), ("diamond_metal", "diamond_metal.png"), ("diamond_smooth", "diamond_smooth.png")):
        if receipt[name]["sha256"] != files[key]["sha256"] if name in receipt else False:
            raise SystemExit(f"REFUSED: {name} differs from the receipt")
    doc = {"schema": "af-exact-appearance-candidate/1", "id": "astral-diamond-candidate04", "product": "lord-z", "ingested_utc": "2026-10-11",
           "what": "The exact Astral Diamond appearance candidate Gary previously liked: material override RemeshPBRLil on the eyelid-closure band-flips03 candidate, authored by Codex (writer-20261003T113853Z-f78eb25e).",
           "candidate_blend_sha256": files["candidate_blend"]["sha256"], "unity_fbx_sha256": files["unity_fbx"]["sha256"], "unity_prefab_sha256": files["unity_prefab"]["sha256"],
           "material_maps": {k: files[k]["sha256"] for k in ("diamond_base", "diamond_normal", "diamond_emission", "diamond_metal", "diamond_smooth")},
           "authoring": {k: files[k]["sha256"] for k in ("author_py", "projection_json", "receipt_json", "authoring_manifest_json")}, "art_sha256": files["art"]["sha256"],
           "files": files, "receipt_facts": {k: receipt.get(k) for k in ("source_fbx_sha256", "source_blend_sha256", "art_sha256", "geometry_uv_rig_shapes_unchanged", "source_material_override_only", "visual_approval", "known_limit")},
           "gary_conditions": ["placement and scale are NOT reopened", "remaining condition: graininess in the final Unity / in-game presentation"],
           "forbidden": ["hue-based replacement", "invented scales", "removing cuff motifs", "recreating or approximating the artwork", "substituting a motif name or swatch for these hashes"],
           "rejected_approach": "docs/LORD-Z-REJECTED-APPROACHES-2026-10-11.md"}
    (repo / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (repo / MANIFEST).write_text(json.dumps(doc, indent=1) + "\n", "utf-8")
    print(json.dumps({"manifest": MANIFEST.as_posix(), "files": len(files), "manifest_sha256": sha(repo / MANIFEST)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
