"""asm-v5g manifest (body of record: geometry geom32 = asm-v5f + H3 band relax).  python -m tools.phase.mk_manifest_v5g"""
import hashlib
import json
from pathlib import Path

R = Path("docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready")
B = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


g = json.load(open(B / "geom30/asm-v5-geometry.json"))
h3 = json.load(open(B / "geom32/h3.json"))
d = B / "asm-v5g"
files = {k: {"path": str(d / n), "sha256": sha(d / n)} for k, n in (("blend", "lord-z-base-body-asm-v5g.blend"), ("bodyonly_blend", "lord-z-base-body-asm-v5g-bodyonly.blend"), ("glb", "lord-z-base-body-asm-v5g.glb"))}
ref = R / "asm-v5g/reference-panels.json"
refd = json.load(open(ref)) if ref.exists() else None
pre = json.load(open(R / "asm-v5g/prescreen.json"))
uv = json.load(open(R / "asm-v5g/uv-bake.json"))
m = {"schema": "af-clothing-ready-manifest/1", "candidate": "asm-v5g", "supersedes": "asm-v5f",
     "status": "BUILT; NOT QUEUED (eyes closed, nub present, ear-base lumps, thigh ledge advisory; see reference-panels.json)",
     "geometry": "asm-v5f + H3 tangential band relax of torso|thighs and torso|tail (geom32); hands, face objects, joins otherwise unchanged",
     "files": files, "H3": h3, "mesh": {"triangles": 133092, "self_intersecting_pairs": h3["final_self_crossings"]},
     "garments": {"trousers": "builds/_work/base-v1/clothing-ready/garments/trousers-v1g.blend", "upper_proxy": "builds/_work/base-v1/clothing-ready/garments/upper-proxy-v1.blend", "anchors": "builds/_work/base-v1/clothing-ready/garments/anchors-v1b.blend",
                  "evidence": "docs/r14/evidence/base-v1/candidate5/garments/"},
     "uv_quality": uv.get("uv_quality"), "bake_rows": uv.get("bake_rows"),
     "prescreen": {"judge_a_geometry": pre.get("verdict"), "reference_panels": (refd or {}).get("verdict", "PENDING"), "reference_blocking_anatomy": (refd or {}).get("blocking_anatomy"), "advisory": (refd or {}).get("advisory_fails")},
     "board": "docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready/asm-v5g/board/BOARD.png"}
json.dump(m, open(R / "asm-v5g/manifest.json", "w", newline="\n"), indent=1, default=str)
print(m["prescreen"])
