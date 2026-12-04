"""asm-v5h manifest (geometry geom37 = asm-v5g + I0 nose resculpt).  python -m tools.phase.mk_manifest_v5h"""
import hashlib
import json
from pathlib import Path

R = Path("docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready")
B = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


g = json.load(open(B / "geom30/asm-v5-geometry.json"))
h3 = json.load(open(B / "geom32/h3.json"))
i0 = json.load(open(B / "geom37/i0.json"))
d = B / "asm-v5h"
files = {k: {"path": str(d / n), "sha256": sha(d / n)} for k, n in (("blend", "lord-z-base-body-asm-v5h.blend"), ("bodyonly_blend", "lord-z-base-body-asm-v5h-bodyonly.blend"), ("glb", "lord-z-base-body-asm-v5h.glb"))}
ref = R / "asm-v5h/reference-panels.json"
refd = json.load(open(ref)) if ref.exists() else None
pre = json.load(open(R / "asm-v5h/prescreen.json")) if (R / "asm-v5h/prescreen.json").exists() else {"verdict": "PENDING"}
uv = json.load(open(R / "asm-v5h/uv-bake.json"))
m = {"schema": "af-clothing-ready-manifest/1", "candidate": "asm-v5h", "supersedes": "asm-v5g",
     "status": "CLOTHING-READY-CLOSED-EYES (nose bulb resculpted; eyes not applied; see reference-panels.json)",
     "geometry": "asm-v5g (asm-v5f + H3 relax) + I0 nose-underside/lip resculpt (attempt 3: margin 14 mm, 25 smoothing iterations, mouth line protected, no groove); I3 kept nothing; eyes still closed",
     "files": files, "H3": h3, "I0": i0, "mesh": {"triangles": 133092, "self_intersecting_pairs": h3["final_self_crossings"]},
     "garments": {"trousers": "builds/_work/base-v1/clothing-ready/garments/trousers-v2b.blend", "harem_blockout": "builds/_work/base-v1/clothing-ready/garments/harem-v1.blend (I7, PENDING_GARY_DESIGN_APPROVAL)", "upper_proxy": "builds/_work/base-v1/clothing-ready/garments/upper-proxy-v1.blend", "anchors": "builds/_work/base-v1/clothing-ready/garments/anchors-v1b.blend",
                  "evidence": "docs/r14/evidence/base-v1/candidate5/garments/"},
     "uv_quality": uv.get("uv_quality"), "bake_rows": uv.get("bake_rows"),
     "prescreen": {"judge_a_geometry": pre.get("verdict"), "reference_panels": (refd or {}).get("verdict", "PENDING"), "reference_blocking_anatomy": (refd or {}).get("blocking_anatomy"), "advisory": (refd or {}).get("advisory_fails")},
     "board": "docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready/asm-v5h/board/BOARD.png"}
json.dump(m, open(R / "asm-v5h/manifest.json", "w", newline="\n"), indent=1, default=str)
print(m["prescreen"])
