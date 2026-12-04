"""S7/S8: the VRChat performance rank of a measured avatar, read from the DATED contract (contracts/vrchat/performance-ranks-<date>.json), never from a literal (rules-register SR-12).

    python -m tools.phase.rank_check <ship-report.json> [--platform pc|mobile] [--contract path]

Maps the Unity script's raw counts onto the contract's categories; each category rates Excellent/Good/Medium/Poor by the first tier whose limit holds, otherwise Very Poor; overall = the worst category.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "vrchat" / "performance-ranks-2026-04-21.json"
TIERS = ("Excellent", "Good", "Medium", "Poor")
MAP = {"triangles": "raw_triangles", "texture_memory_mb": "raw_texture_memory_mb", "skinned_meshes": "raw_skinned_meshes", "material_slots": "raw_material_slots", "bones": "raw_bones",
       "physbones_components": "raw_physbone_components", "physbones_affected_transforms": "raw_physbone_affected_transforms", "physbones_colliders": "raw_physbone_colliders", "animators": "raw_animators"}


def rate(value, limits):
    for name, lim in zip(TIERS, limits):
        if value <= lim:
            return name
    return "Very Poor"


def check(report, platform="pc", contract=CONTRACT):
    c = json.loads(Path(contract).read_text(encoding="utf-8"))
    table = c[platform]
    cats = {}
    for cat, key in MAP.items():
        if cat in table and key in report:
            cats[cat] = {"value": report[key], "limits": table[cat], "rating": rate(report[key], table[cat])}
    order = list(TIERS) + ["Very Poor"]
    overall = max((v["rating"] for v in cats.values()), key=order.index)
    return {"platform": platform, "contract": str(Path(contract).name), "page_dated": c["page_dated"], "verified": c["verified"], "categories": cats, "overall": overall}


if __name__ == "__main__":
    rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    plat = sys.argv[sys.argv.index("--platform") + 1] if "--platform" in sys.argv else "pc"
    out = check(rep, plat, sys.argv[sys.argv.index("--contract") + 1] if "--contract" in sys.argv else CONTRACT)
    print(json.dumps(out, indent=1))
