"""Writes docs/afgen/relay-false-green/phase4/DERIVATION-HASH.json: the optimized_carrier limits, class and classification hashed from the Phase 4 derivation ledger BEFORE the fresh held-out FW5 is built or measured."""
import datetime
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from tools import relay_fidelity_carrier_control as K  # noqa: E402
from tools import relay_fidelity_phase4 as P4  # noqa: E402

L = json.loads((WT / "docs/afgen/relay-false-green/phase4/derivation-ledger.json").read_text("utf-8"))
op = L["optimized_carrier_proposed"]
cs = {c["id"]: c for c in L["controls"]}
pos = [i for i, c in cs.items() if c["polarity"] == "positive"]
d = {
    "schema": "relay-phase4-derivation-hash/1",
    "status": "HASHED_PRE_HELDOUT (Phase 4): frozen for good only if FW5 passes against these limits without any threshold, scale, area-rule or replacement-list change and every key is covered; otherwise a recorded finding and nothing is frozen",
    "hashed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "statement": "FW5 (the fresh held-out positive) had not been built, measured or seen when this file was written.",
    "limits_sha256": op["limits_sha256"], "class_sha256": op["class_sha256"], "derivation_ledger_sha256": L["ledger_sha256"],
    "phase4_declaration_sha256": json.loads((WT / "docs/afgen/relay-false-green/phase4/PHASE4-DECLARATION.json").read_text("utf-8"))["declaration_sha256"],
    "control_set_sha256": K.control_set_sha256(), "quality_floor_sha256": K.quality_floor_sha256(),
    "derivation_positives": {i: {"glb_sha256": cs[i]["glb_sha256"]} for i in pos},
    "negatives": {i: c["glb_sha256"] for i, c in cs.items() if c["polarity"] == "negative" and c.get("glb_sha256")},
    "negative_not_built": {"N02_coarser_fw_6500": "declared; its reconstruction exceeded its unit allowance in Phase 2 (unchanged)"},
    "retired_heldouts": ["FW3_fw_c_50k_seed33_heldout", "FW4_fw_d_45k_seed44_heldout"],
    "legacy_rows_not_in_derivation": list(K.LEGACY_IDS),
    "thresholds": L["threshold_classes"]["optimized_carrier"]["thresholds"],
    "channel_thresholds": L["threshold_classes"]["optimized_carrier"].get("channel_thresholds"),
    "key_dispositions": op.get("key_dispositions"), "classification": op.get("classification"), "open_keys": op.get("open_keys"), "structural_check": op.get("structural_check"),
    "inseparable_or_undeclared": op["inseparable"],
    "circuit_breaker_at_hash": L["circuit_breaker"], "tool_versions": K.tool_versions(),
    "heldout_command_requirement": "--only <all derivation ids + FW5_fw_e_46k_seed45_heldout> --expect-limits-sha256 " + op["limits_sha256"],
    "phase4_protocol": P4.declaration()["protocol"],
}
(WT / "docs/afgen/relay-false-green/phase4/DERIVATION-HASH.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["limits_sha256"], d["class_sha256"], "open keys:", d["open_keys"])
