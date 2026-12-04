"""The closed component catalog: ids, neighbours, interfaces, stages,
dependency order, and the deterministic plan/assembly derivation."""
from __future__ import annotations

import json
from types import MappingProxyType

import pytest

from factory.components import catalog
from factory.components.contracts import load_foundation, topological_order

from lordz_synthetic import synthetic_foundation_doc, write_contract_tree


def test_the_twelve_ids_are_closed_and_ordered_as_approved():
    assert catalog.COMPONENT_IDS == (
        "head-face-ears", "neck-shoulders", "torso-back-pelvis",
        "upper-arms-elbows", "forearms-wrists", "hands-digits",
        "thighs-knees", "lower-legs-ankles-feet", "tail", "upper-garments",
        "trousers-sash-panels", "accessories")
    assert isinstance(catalog.COMPONENT_IDS, tuple)
    assert isinstance(catalog.DEPENDENCIES, MappingProxyType)
    assert isinstance(catalog.INTERFACE_SPECS, MappingProxyType)


def test_kinds_partition_the_components():
    anatomy = {c for c, k in catalog.COMPONENT_KIND.items() if k == "anatomy"}
    garments = {c for c, k in catalog.COMPONENT_KIND.items() if k == "garment"}
    items = {c for c, k in catalog.COMPONENT_KIND.items() if k == "item"}
    assert len(anatomy) == 9 and garments == {
        "upper-garments", "trousers-sash-panels"} and items == {"accessories"}


def test_dependencies_follow_the_approved_order():
    d = catalog.DEPENDENCIES
    assert d["neck-shoulders"] == ("torso-back-pelvis",)
    assert d["head-face-ears"] == ("neck-shoulders",)
    assert d["forearms-wrists"] == ("upper-arms-elbows",)
    assert d["hands-digits"] == ("forearms-wrists",)
    assert d["lower-legs-ankles-feet"] == ("thighs-knees",)
    assert "torso-back-pelvis" in d["upper-garments"]
    assert "thighs-knees" in d["trousers-sash-panels"]
    assert set(d["accessories"]) >= {"upper-garments", "trousers-sash-panels",
                                     "hands-digits", "head-face-ears"}
    assert d["torso-back-pelvis"] == ()


def test_topological_order_respects_every_dependency(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    order = topological_order(foundation)
    assert set(order) == set(catalog.COMPONENT_IDS) and len(order) == 12
    seen = set()
    for cid in order:
        assert set(foundation.dependencies[cid]) <= seen, cid
        seen.add(cid)
    assert order[0] == "torso-back-pelvis"
    assert order[-1] == "accessories"


def test_every_interface_names_two_distinct_components_and_an_owner():
    for iid, spec in catalog.INTERFACE_SPECS.items():
        a, b = spec.between
        assert a != b, iid
        assert a in catalog.COMPONENT_IDS and b in catalog.COMPONENT_IDS, iid
        assert spec.owner in spec.between, iid
        assert spec.kind in ("seam", "attachment"), iid


def test_seam_ownership_follows_the_canonical_connector_rule():
    """The body side defines the seam; the replacement copies it."""
    s = catalog.INTERFACE_SPECS
    assert s["wrist-left"].owner == "forearms-wrists"
    assert s["elbow-left"].owner == "upper-arms-elbows"
    assert s["shoulder-left"].owner == "neck-shoulders"
    assert s["neck-torso"].owner == "torso-back-pelvis"
    assert s["hip-left"].owner == "torso-back-pelvis"
    assert s["knee-left"].owner == "thighs-knees"
    assert s["tail-root"].owner == "torso-back-pelvis"
    assert s["head-neck"].owner == "neck-shoulders"


def test_bilateral_seams_exist_on_both_sides():
    for stem in ("shoulder", "elbow", "wrist", "hip", "knee"):
        assert f"{stem}-left" in catalog.INTERFACE_SPECS
        assert f"{stem}-right" in catalog.INTERFACE_SPECS


def test_interfaces_of_is_the_inverse_of_the_specs():
    for cid in catalog.COMPONENT_IDS:
        for iid in catalog.interfaces_of(cid):
            assert cid in catalog.INTERFACE_SPECS[iid].between
    for iid, spec in catalog.INTERFACE_SPECS.items():
        for cid in spec.between:
            assert iid in catalog.interfaces_of(cid)


def test_derive_plans_is_deterministic_and_pins_the_digest():
    doc = synthetic_foundation_doc()
    digest = catalog.foundation_digest_of(doc)
    a = catalog.derive_plans(doc, digest)
    b = catalog.derive_plans(doc, digest)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a) == set(catalog.COMPONENT_IDS)
    for cid, plan in a.items():
        assert plan["schema"] == catalog.PLAN_SCHEMA
        assert plan["component_id"] == cid
        assert plan["foundation_sha256"] == digest
        assert plan["package_namespace"] == (
            f"builds/_components/lord-z/lord-z-full-rebuild-v1/{cid}/")
        assert plan["pin_path"] == f"contracts/components/lord-z/packages/{cid}.json"


def test_derive_assembly_lists_all_twelve_and_forbids_the_shortcuts():
    doc = synthetic_foundation_doc()
    digest = catalog.foundation_digest_of(doc)
    asm = catalog.derive_assembly(doc, digest)
    assert asm["schema"] == catalog.ASSEMBLY_SCHEMA
    assert set(asm["inputs"]) == set(catalog.COMPONENT_IDS)
    assert asm["foundation_sha256"] == digest
    for forbidden in ("global_remesh", "decimate", "move_protected_vertices",
                      "change_source_identity", "reuse_old_body_collars",
                      "hide_failed_seam_behind_cuff",
                      "treat_technical_pass_as_visual_approval"):
        assert asm["may_not"][forbidden] is False
    assert asm["visual_gate"] == "GATE-LZ-ASSEMBLY-PC-VISUAL"


def test_the_foundation_digest_covers_content_not_whitespace(tmp_path):
    doc = synthetic_foundation_doc()
    d1 = catalog.foundation_digest_of(doc)
    d2 = catalog.foundation_digest_of(json.loads(json.dumps(doc, indent=4)))
    assert d1 == d2
    doc["budgets"]["triangles"] += 1
    assert catalog.foundation_digest_of(doc) != d1


def test_visual_gate_names_are_closed_per_component():
    assert catalog.visual_gate("hands-digits") == (
        "GATE-LZ-COMPONENT-HANDS-DIGITS-VISUAL")
    with pytest.raises(KeyError):
        catalog.visual_gate("wings")
