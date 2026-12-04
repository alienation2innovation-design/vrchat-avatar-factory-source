"""Writes docs/afgen/relay-false-green/FW-DERIVATION-HASH.json: the optimized_carrier limits hash taken from the derivation ledger BEFORE the held-out carrier (FW3) is built or measured."""
import datetime
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from tools import relay_fidelity_carrier_control as K  # noqa: E402

L = json.loads((WT / "docs/afgen/relay-false-green/fw-derivation-ledger.json").read_text("utf-8"))
op = L["optimized_carrier_proposed"]
cs = {c["id"]: c for c in L["controls"]}
d = {
    "schema": "relay-fw-derivation-hash/1",
    "status": "HASHED_PRE_HELDOUT: the limits are frozen for good only if FW3 passes against them without any threshold change; otherwise this is a recorded finding and nothing is frozen",
    "hashed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "statement": "FW3 (the held-out positive) had not been built, measured or seen when this file was written.",
    "limits_sha256": op["limits_sha256"], "class_sha256": op["class_sha256"], "derivation_ledger_sha256": L["ledger_sha256"],
    "control_set_sha256": K.control_set_sha256(), "quality_floor_sha256": K.quality_floor_sha256(),
    "derivation_positives": {i: {"glb_sha256": cs[i]["glb_sha256"], "floor": cs[i]["construction"]["floor"]} for i in ("FW1_fw_a_52k_seed11", "FW2_fw_b_37k_seed22")},
    "negatives": {i: c["glb_sha256"] for i, c in cs.items() if c["polarity"] == "negative" and c.get("glb_sha256")},
    "negative_not_built": {"N02_coarser_fw_6500": "declared; its reconstruction exceeded the 2400 s unit allowance (killed at 2400.157 s, TIME_BUDGET_EXCEEDED) so it is NOT part of this derivation; N01 (13,000 vertices) took about 1,570 s"},
    "legacy_rows_not_in_derivation": list(K.LEGACY_IDS),
    "thresholds": L["threshold_classes"]["optimized_carrier"]["thresholds"],
    "inseparable_or_undeclared": op["inseparable"],
    "circuit_breaker_at_hash": L["circuit_breaker"], "tool_versions": K.tool_versions(),
    "heldout_command_requirement": "--only <all derivation ids + FW3_fw_c_50k_seed33_heldout> --expect-limits-sha256 " + op["limits_sha256"],
}
(WT / "docs/afgen/relay-false-green/FW-DERIVATION-HASH.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["limits_sha256"])
