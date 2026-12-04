"""Writes docs/afgen/relay-false-green/phase5/PHASE5-DECLARATION.json from the code, BEFORE any Phase 5 control is measured."""
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from tools import relay_fidelity_parent_integrity as PIT  # noqa: E402

d = PIT.declaration()
d["status"] = "DECLARATION v2 (Phase 5 amendment 1): committed before the corrected paired-gate pass; supersedes v1 (instrument defect in run 1); controls, masks and physical limits are unchanged; nothing is measured, derived or frozen by this file"
d["phase4_finding"] = {"commit": "f33ac619", "status": "immutable failed experiment; its declaration, controls, hashes and result are unchanged", "fw5": "NOT built; stays a genuinely unseen final held-out until both proof classes have frozen declarations and separable derivation controls"}
out = WT / "docs/afgen/relay-false-green/phase5/PHASE5-DECLARATION-v2.json"
out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["declaration_sha256"])
