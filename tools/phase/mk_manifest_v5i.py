"""asm-v5i manifest.  The body geometry is asm-v5h's (J1 = the applied nose attempt, J2 not applied, J3 skipped by J0), so the body files are asm-v5h's, same sha; v5i adds the garments, jewelry, anchors and the reference-binding change.
python -m tools.phase.mk_manifest_v5i"""
import hashlib, json, shutil
from pathlib import Path
R = Path("docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready")
B = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready")
v5h = json.load(open(R / "asm-v5h/manifest.json"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
(R / "asm-v5i").mkdir(exist_ok=True)
for name in ("prescreen.json", "reference-panels.json", "silhouette-panels.json"):
    for src in (R / "asm-v5h" / name, R / "asm-v5h/board" / name):
        if src.exists():
            shutil.copy(src, R / "asm-v5i" / name)
if (R / "asm-v5h/board").exists():
    shutil.copytree(R / "asm-v5h/board", R / "asm-v5i/board", dirs_exist_ok=True)
G = B / "garments"
g = {"shorts": {"blend": str(G / "j4bake/trousers-v2-baked.blend"), "normal_4096": str(G / "j4bake/trousers-v2-normal.png")},
     "harem_trousers": {"blend": str(G / "harem-v3-final-baked.blend"), "glb": str(G / "harem-v3-final-baked.glb"), "normal_4096": str(G / "j4bake/harem-v3-final-normal.png"), "metrics": "docs/r14/evidence/base-v1/candidate5/v5i/garments/harem-final-metrics.json"},
     "belt_medallion": str(G / "belt-medallion-v1.blend"), "bands": {n: str(G / f"jewelry-{n}-v1.blend") for n in ("armband_left", "armband_right", "wrist_left", "wrist_right", "ankle_left", "ankle_right", "neck")},
     "anchors": str(G / "anchors-v2.blend")}
m = {"schema": "af-clothing-ready-manifest/1", "candidate": "asm-v5i", "supersedes": "asm-v5h", "status": "CLOTHING-READY-CLOSED-EYES (nose attempt 3 applied; eyes not applied; garments + jewelry set built)",
     "files": v5h["files"], "body_geometry": "identical to asm-v5h (geom37)", "mesh": v5h.get("mesh"), "garments": g, "reference_binding": "contracts/pipeline/reference-binding-v2.json",
     "J": {"J0": "docs/r14/evidence/base-v1/candidate5/v5i/j0.json", "J1": "nose judged PASS against the textured source design (nose-j1-panels.json)", "J2": "NOT APPLIED", "J3": "SKIPPED (J0: the source is the generation)", "J4": "harem PASS vs final target, bake path, garment-panels.json", "J5": "jewelry-set-judge.json PASS, jewelry-judge.json PASS"},
     "prescreen": v5h.get("prescreen")}
json.dump(m, open(R / "asm-v5i/manifest.json", "w", newline="\n"), indent=1, default=str)
print("ok")
