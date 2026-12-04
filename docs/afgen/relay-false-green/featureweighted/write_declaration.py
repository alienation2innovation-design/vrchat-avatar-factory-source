"""Writes docs/afgen/relay-false-green/CONTROL-SET-DECLARATION.json (the Phase 1 declaration of the feature-weighted control family) from the code, before any measurement."""
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from tools import relay_fidelity_carrier_control as K  # noqa: E402
from tools import relay_fidelity_featureweighted as FW  # noqa: E402
from tools import relay_fidelity_phase4 as P4  # noqa: E402

table = K.control_table(None, None)
fwd = FW.declaration(WT)
iface = json.loads((WT / "docs/afgen/relay-false-green/featureweighted/interface-vs-floor.json").read_text("utf-8"))
d = {
    "schema": "relay-carrier-control-set-declaration/4",
    "phase": "4: detrended local residual keys (local dent + flipped-normal component), shallow positive dents S1-S4, added negatives N32-N34, fresh held-out FW5 (declared and hashed before any FW5 build); FW3 and FW4 retired as held-outs",
    "phase4_declaration_sha256": P4.declaration()["declaration_sha256"],
    "previous_declaration": "CONTROL-SET-DECLARATION.phase3.json (kept)",
    "supersedes": "relay-carrier-control-set-declaration/1 (uniform clustering, eye-opening >= 2.5 cells; its derivation and freeze remain recorded history)",
    "ruling": "Codex Item 1 (binding): optimized_carrier must cover the actual feature-weighted production construction family; >= 35,000 triangles in the declared head box; >= 3 resolved carrier cells across the narrowest eye opening; two derivation positives and one independent held-out positive; freeze nothing unless the held-out positive passes without threshold changes",
    "quality_floor": K.QUALITY_FLOOR,
    "quality_floor_sha256": K.quality_floor_sha256(),
    "control_set_sha256": K.control_set_sha256(),
    "featureweighted_declaration_sha256": fwd["declaration_sha256"],
    "head_box": fwd["head_box"], "head_box_sha256": fwd["head_box_sha256"], "profiles": fwd["profiles"], "profiles_sha256": fwd["profiles_sha256"],
    "carriers": fwd["carriers"], "carriers_sha256": fwd["carriers_sha256"],
    "roles": {
        "derivation_positives": [c["id"] for c in table if c["polarity"] == "positive"],
        "entirely_held_out_positive": {"id": next(c["id"] for c in table if c["polarity"] == "heldout"),
                                       "rule": "independent seed and independent weighting profile; never measured until the derivation is frozen and hashed; judged against the frozen limits with no threshold change"},
        "recorded_legacy_rows": [c["id"] for c in table if c["polarity"] == "legacy"],
        "retired_heldout": [c["id"] for c in table if c["polarity"] == "retired_heldout"],
        "phase3_negatives": [c["id"] for c in table if c["id"][:3] in ("N26", "N27", "N28", "N29", "N30", "N31")],
        "phase4_shallow_positives": [p["id"] for p in P4.SHALLOW_POSITIVES],
        "phase4_negatives": [P4.N32["id"], P4.N33["id"], P4.N34["id"]],
        "residual_keys": list(__import__("factory.qa.face_fidelity", fromlist=["x"]).RESIDUAL_METRICS),
        "unmasked_keys": list(__import__("factory.qa.face_fidelity", fromlist=["x"]).UNMASKED_METRICS),
        "recorded_out_of_range_probe": [c["id"] for c in table if c["polarity"] == "probe"],
        "negatives": [c["id"] for c in table if c["polarity"] == "negative"],
        "negative_base": K.GOOD_BASE_ID,
    },
    "legacy_decision": "G01/G02/P1/P4/X01 (uniform clustering) stay as recorded history and are NOT in the new class derivation, whether or not one of them would meet the floor on triangle count (G02 and P1 do; G01, P4 and X01 do not): the ruling requires the feature-weighted family, and a uniform positive would reintroduce the family gap the ruling closes.",
    "negatives_decision": "rebuilt from FW1 (a floor-meeting positive); N01/N02 are feature-weighted carriers (profile fw-a) at 13,000 and 6,500 vertices; N01's head-box triangle count is about 14.7k, the head budget of the reviewed interface. Cached results of the old G01-based negatives can never satisfy the new base: degraded carriers are keyed by their base sha256.",
    "interface_vs_floor": iface,
    "interface_consequence": "The reviewed interface (13c7ab8d...) has 17,486 triangles in the declared head box (14,592 in the legacy cube) and falls BELOW the 35,000 floor; it also spends its head triangles on the eye ring (6,716) and almost none on mouth (662), cheeks (513) and jaw (175). The class will NOT cover the current interface carrier.",
    "tool_versions": K.tool_versions(),
}
Path(WT / "docs/afgen/relay-false-green/CONTROL-SET-DECLARATION.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["control_set_sha256"], d["featureweighted_declaration_sha256"])
