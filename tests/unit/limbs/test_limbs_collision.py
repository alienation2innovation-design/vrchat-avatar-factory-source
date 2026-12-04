"""factory.limbs.collision: one definition of total / exposed / garment
collision for every candidate; hidden is never subtracted from total."""
from __future__ import annotations

import math

import pytest

from factory.limbs import collision as C


def test_the_exposure_directions_are_42_fixed_unit_vectors_covering_the_sphere():
    d = C.sphere_directions()
    assert len(d) == 42 and len(set(d)) == 42
    assert all(abs(math.sqrt(sum(c * c for c in v)) - 1.0) < 1e-12 for v in d)
    # symmetric: every direction's opposite is present, so no side of a limb is favoured
    assert all(any(math.dist(tuple(-c for c in v), w) < 1e-12 for w in d) for v in d)
    assert C.sphere_directions() == d


def test_hidden_crossings_stay_in_the_total():
    rep = C.summarise([
        {"side": "Left", "kind": "body_self", "length_mm": 10.0, "exposed": False},
        {"side": "Left", "kind": "body_self", "length_mm": 2.5, "exposed": True},
        {"side": "Left", "kind": "body_garment", "length_mm": 4.0, "exposed": False},
    ], garment_objects=["LeftCuff"])
    L = rep["sides"]["Left"]
    assert L["total_mm"] == 16.5 and L["exposed_mm"] == 2.5 and L["hidden_mm"] == 14.0
    assert L["body_self"]["hidden_mm"] == 10.0 and L["body_garment"]["total_mm"] == 4.0
    assert rep["note"] is None


def test_a_candidate_without_garments_says_its_garment_kinds_are_zero_by_construction():
    rep = C.summarise([{"side": "Right", "kind": "body_self", "length_mm": 1.0, "exposed": True}],
                      garment_objects=[])
    assert rep["sides"]["Right"]["body_garment"]["total_mm"] == 0.0
    assert "by construction" in rep["note"]
    assert rep["definitions"] is C.DEFINITIONS


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        C.summarise([{"side": "Left", "kind": "cuff", "length_mm": 1.0, "exposed": True}], garment_objects=[])
