from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = REPO_ROOT / "factory" / "itemmap" / "contracts.py"
SPEC = importlib.util.spec_from_file_location("lane_itemmap_contracts", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"unable to load module from {MODULE_PATH}")
ITEMMAP_CONTRACTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ITEMMAP_CONTRACTS)
load_contract = ITEMMAP_CONTRACTS.load_contract
validate_contract = ITEMMAP_CONTRACTS.validate_contract

CONTRACT_PATH = REPO_ROOT / "contracts" / "items" / "lord-zyvrax-costume.json"

EXPECTED_ITEMS = {
    "pants",
    "front-hanging-panel",
    "rear-hanging-panel",
    "vest-drape",
    "belt-sash",
    "collar",
    "chest-jewelry-medallion-beads",
    "wrist-bands",
    "arm-bands",
    "ankle-jewelry",
    "finger-toe-jewelry",
    "ear-piercings",
    "forehead-gemstone-tiara",
    "necklace",
    "tail",
    "ears",
}


def _load() -> dict:
    return load_contract(CONTRACT_PATH)


def _item(doc: dict, item_id: str) -> dict:
    for item in doc["items"]:
        if item.get("item_id") == item_id:
            return item
    raise AssertionError(f"missing item {item_id!r}")


def test_contract_is_valid_and_complete_for_the_brief_inventory():
    doc = _load()
    assert validate_contract(doc, repo_root=REPO_ROOT) == []
    assert {item["item_id"] for item in doc["items"]} == EXPECTED_ITEMS
    assert all(item["implementation_state"] == "NOT_IMPLEMENTED"
               for item in doc["items"])


def test_colour_class_only_evidence_is_refused():
    doc = _load()
    target = _item(doc, "pants")
    target["evidence"] = [{"kind": "lb_matclass", "source": "cloth_green"}]
    problems = validate_contract(doc, repo_root=REPO_ROOT)
    assert any("colour classes" in problem["message"] for problem in problems)


def test_soft_cloth_physics_claim_requires_live_implementation_path():
    doc = _load()
    target = _item(doc, "vest-drape")
    target["attachment"]["mechanism"] = "cloth simulation via physbone chain"
    target["implementation_path"] = None
    problems = validate_contract(doc, repo_root=REPO_ROOT)
    assert any(
        "SOFT_CLOTH physics claims require implementation_path" in problem["message"]
        for problem in problems
    )


def test_kairo_or_gumbo_evidence_is_refused_for_lord_zyvrax_items():
    doc = _load()
    target = _item(doc, "collar")
    target["evidence"] = copy.deepcopy(target["evidence"])
    target["evidence"].append(
        {
            "kind": "design_doc",
            "source": "docs/r3/KAIRO-CLOTHING-ARCHITECTURE.md",
        }
    )
    problems = validate_contract(doc, repo_root=REPO_ROOT)
    assert any("Kairo/Gumbo design references" in problem["message"]
               for problem in problems)


def test_wrist_coverage_must_disclose_absent_anatomy():
    doc = _load()
    target = _item(doc, "wrist-bands")
    target["body_coverage"] = copy.deepcopy(target["body_coverage"])
    target["body_coverage"]["anatomy_under_item"] = []
    problems = validate_contract(doc, repo_root=REPO_ROOT)
    assert any("wrist coverage must explicitly declare" in problem["message"]
               for problem in problems)

