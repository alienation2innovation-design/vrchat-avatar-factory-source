"""Interfaces are bidirectional, owned, and pinned to the foundation.

A seam that one plan declares and its neighbour does not is how a
failed join gets hidden behind a cuff: each side would believe the
other owns the loop. `interface_mismatches` reports every one-sided,
unowned or foundation-less interface, and the generated plans report
none.
"""
from __future__ import annotations

import dataclasses
import json

import pytest

from factory.components import catalog
from factory.components.contracts import (
    ComponentContractError,
    interface_mismatches,
    interface_pairs,
    load_component_plan,
    load_component_plans,
    load_foundation,
)


def test_interface_names_are_bidirectional(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    assert interface_mismatches(
        load_component_plans(contract_fixture_root, foundation)) == ()


def test_interface_pairs_come_from_the_foundation(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    pairs = dict(interface_pairs(foundation))
    assert set(pairs) == set(catalog.INTERFACE_SPECS)
    assert pairs["wrist-left"] == ("forearms-wrists", "hands-digits")


def test_a_one_sided_interface_is_a_mismatch(contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    plans = dict(load_component_plans(contract_fixture_root, foundation))
    path = (contract_fixture_root / "contracts/components/lord-z/plans/"
            "hands-digits.json")
    doc = json.loads(path.read_text("utf-8"))
    doc["interface_ids"] = [i for i in doc["interface_ids"]
                            if i != "wrist-left"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    plans = load_component_plans(contract_fixture_root, foundation)
    mismatches = interface_mismatches(plans)
    assert any("wrist-left" in m and "hands-digits" in m for m in mismatches)


def test_an_interface_unknown_to_the_foundation_is_a_mismatch(
        contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    path = (contract_fixture_root / "contracts/components/lord-z/plans/"
            "tail.json")
    doc = json.loads(path.read_text("utf-8"))
    doc["interface_ids"] = doc["interface_ids"] + ["tail-wing"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    # the loader refuses first; the mismatch scan is the second defence
    with pytest.raises(ComponentContractError, match="tail-wing"):
        load_component_plans(contract_fixture_root, foundation)
    good = load_component_plan("hands-digits", contract_fixture_root,
                               foundation)
    forged = dataclasses.replace(good, interface_ids=("tail-wing",))
    assert any("tail-wing" in m
               for m in interface_mismatches({"hands-digits": forged}))


def test_every_seam_has_one_owner_and_every_neighbor_protects_it(
        contract_fixture_root):
    foundation = load_foundation(contract_fixture_root)
    plans = load_component_plans(contract_fixture_root, foundation)
    for iid, row in foundation.interfaces.items():
        a, b = row["between"]
        assert row["owner"] in (a, b)
        other = b if row["owner"] == a else a
        assert row["owner"] in plans[other].protected_neighbors, (iid, other)
