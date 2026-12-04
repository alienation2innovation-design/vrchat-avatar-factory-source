"""Build render-index.json: every review PNG with its sha256.

`builds/` is gitignored, so the images themselves do not survive in git.
The index is a required output and the same hashes are copied into the
committed doc, which is what makes a picture citable later.
"""
import hashlib
import json
import os
from pathlib import Path

REVIEW = Path(r"C:\Projects\vrchat-avatar-factory\builds\_review\z-blender")
WORK = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\lord-beeruz"
            r"\6.0.0-pc-armredesign")
OUT = Path(r"C:\Projects\vrchat-avatar-factory\builds\_agents\z-blender-1"
           r"\render-index.json")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


STEPS = {
    "s0-current": "BASELINE: the shipped master 7fb2dbdbed07, for comparison",
    "s3-armvolume": "after step 1 (shoulder off the acromion) + step 2 "
                    "(chain 495mm, arm volume authored)",
    "s4-handbones": "after step 3a (digit lengths + MCP spread)",
    "s5-digitshell": "after step 3b (digit taper and cross-section), "
                     "spread 57.0 -- FAILS two gates, superseded",
    "s6-candidate": "THE DELIVERED CANDIDATE: spread 66.0, all measured "
                    "gates green",
}

renders = []
for d in sorted(REVIEW.iterdir()):
    if not d.is_dir():
        continue
    for p in sorted(d.glob("*.png")):
        rel = p.relative_to(REVIEW.parent.parent).as_posix()
        stem = p.stem.split("__")
        renders.append({
            "path": "builds/" + rel,
            "step": stem[0] if stem else d.name,
            "pose": stem[1] if len(stem) > 2 else None,
            "view": stem[2] if len(stem) > 2 else None,
            "sha256": sha256(p),
            "bytes": p.stat().st_size,
        })

blends = []
for p in sorted(WORK.glob("*.blend")):
    blends.append({
        "path": "builds/_work/lord-beeruz/6.0.0-pc-armredesign/" + p.name,
        "sha256": sha256(p), "bytes": p.stat().st_size,
    })

doc = {
    "lane": "z-blender-1",
    "avatar": "lord-zyvrax",
    "generation_dir": "builds/_work/lord-beeruz/6.0.0-pc-armredesign/",
    "candidate_blend": "builds/_work/lord-beeruz/6.0.0-pc-armredesign"
                       "/s5_sp66p0.blend",
    "renderer": "Blender 4.5.12 workbench, orthographic, STUDIO light, "
                "single colour, cavity on, 900x900, AA 8",
    "why_solid_shading": "the review is about anatomy and a texture hides "
                         "a silhouette; the build Gary rejected passed 18 "
                         "numeric gates while looking wrong",
    "poses": {
        "tpose": "the rig's rest pose, unmodified",
        "hang": "the concept sheet's relaxed hang, ~15 degrees of lateral "
                "splay; the pose the arm spec's section 6 acceptance test "
                "is defined in. Applied as a POSE and never saved.",
    },
    "steps": STEPS,
    "renders": renders,
    "blends": blends,
    "counts": {"renders": len(renders), "blends": len(blends)},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
print("WROTE", OUT, len(renders), "renders", len(blends), "blends")
