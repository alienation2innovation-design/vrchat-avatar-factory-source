"""The committed control-set declaration matches the code (floor, head box, carriers, hashes)."""
from __future__ import annotations

import json
from pathlib import Path

from tools import relay_fidelity_carrier_control as K
from tools import relay_fidelity_featureweighted as FW

ROOT = Path(__file__).resolve().parents[3]
DECL = ROOT / "docs" / "afgen" / "relay-false-green" / "CONTROL-SET-DECLARATION.json"


def test_committed_declaration_matches_the_code():
    d = json.loads(DECL.read_text("utf-8"))
    assert d["quality_floor_sha256"] == K.quality_floor_sha256()
    assert d["control_set_sha256"] == K.control_set_sha256()
    assert d["featureweighted_declaration_sha256"] == FW.declaration(ROOT)["declaration_sha256"]
    assert d["quality_floor"] == K.QUALITY_FLOOR and d["roles"]["derivation_positives"][:2] == [FW.FW_BASE_ID, "FW2_fw_b_37k_seed22"] and len(d["roles"]["derivation_positives"]) == 6
    assert d["roles"]["entirely_held_out_positive"]["id"] == "FW5_fw_e_46k_seed45_heldout"


def test_declaration_states_the_interface_consequence():
    d = json.loads(DECL.read_text("utf-8"))
    iface = d["interface_vs_floor"]
    assert iface["declared_box_triangles"] < 35_000 and iface["meets_floor"] is False
    assert iface["legacy_cube_triangles"] < iface["declared_box_triangles"]
