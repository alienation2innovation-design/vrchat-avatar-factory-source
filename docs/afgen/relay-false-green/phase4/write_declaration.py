"""Writes docs/afgen/relay-false-green/phase4/PHASE4-DECLARATION.json from the code, BEFORE any Phase 4 derivation, build or held-out measurement."""
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from tools import relay_fidelity_carrier_control as K  # noqa: E402
from tools import relay_fidelity_featureweighted as FW  # noqa: E402
from tools import relay_fidelity_phase4 as P4  # noqa: E402

d = P4.declaration()
d["control_set_sha256"] = K.control_set_sha256()
d["featureweighted_declaration_sha256"] = FW.declaration(WT)["declaration_sha256"]
d["heldout"] = {"id": "FW5_fw_e_46k_seed45_heldout", "profile": "fw-e", "profile_weights": FW.PROFILES["fw-e"], "seed": 45, "target_vertices": 46_000,
                "floor": "unchanged: >= 35,000 declared-head-box triangles and >= 3 resolved cells across the narrowest eye opening; a carrier that fails the floor is refused as a positive",
                "rule": "independent seed and independent weighting profile; never built or measured until the Phase 4 derivation is frozen and hashed; judged once against the frozen limits with no threshold, scale, area-rule or replacement-list change"}
d["retired_heldouts"] = ["FW3_fw_c_50k_seed33_heldout (Phase 2)", "FW4_fw_d_45k_seed44_heldout (Phase 3)"]
d["derivation_set"] = {"positives": [c["id"] for c in K.control_table(None, None) if c["polarity"] == "positive"],
                       "negatives": [c["id"] for c in K.control_table(None, None) if c["polarity"] == "negative"],
                       "not_built": ["N02_coarser_fw_6500 (recorded: exceeded its unit allowance in Phase 2; unchanged)"]}
d["declaration_sha256"] = P4.canon({k: v for k, v in d.items() if k != "declaration_sha256"})
out = WT / "docs/afgen/relay-false-green/phase4/PHASE4-DECLARATION.json"
out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["declaration_sha256"])
