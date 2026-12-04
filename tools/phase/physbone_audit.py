"""P4 (harvest row 13, vrchat-avatar-modding: PhysBone component budget and duplicate audit): read-only audit of the PhysBone roots in the Unity build report (`physbone_roots`: "path|transform count" per component):
component count and affected transforms against the DATED rank contract (PC and the mobile hard caps), duplicate roots, and nested roots (one component's root under another's: its transforms are driven twice).
    python -m tools.phase.physbone_audit <ship-report.json>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "vrchat" / "performance-ranks-2026-04-21.json"


def audit(report: dict, contract=CONTRACT) -> dict:
    c = json.loads(Path(contract).read_text(encoding="utf-8"))
    roots = [r.rsplit("|", 1) for r in report.get("physbone_roots", [])]
    paths = [r[0] for r in roots]
    transforms = sum(int(r[1]) for r in roots)
    dup = sorted({p for p in paths if paths.count(p) > 1})
    nested = sorted({b for a in paths for b in paths if a != b and b.startswith(a + "/")})
    pc, mob = c["pc"], c["mobile"]["hard_caps"]
    return {"components": len(roots), "affected_transforms": transforms, "duplicate_roots": dup, "nested_roots": nested,
            "pc_rating_components": next((t for t, lim in zip(("Excellent", "Good", "Medium", "Poor"), pc["physbones_components"]) if len(roots) <= lim), "Very Poor"),
            "pc_rating_transforms": next((t for t, lim in zip(("Excellent", "Good", "Medium", "Poor"), pc["physbones_affected_transforms"]) if transforms <= lim), "Very Poor"),
            "mobile_hard_cap_ok": bool(len(roots) <= mob["physbone_components"] and transforms <= mob["physbone_affected_transforms"]),
            "ok": bool(not dup and not nested)}


if __name__ == "__main__":
    print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_text("utf-8"))), indent=1))
