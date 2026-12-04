"""The limb gates join the resolvable library without being registered,
and the certificate refuses them as release requirements.

`-m "not blender"` safe: nothing here opens Blender.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.limbs import gates as limb_gates
from factory.motion import gates as motion_gates
from factory.motion.gates import Gate, GateSet, ThresholdError

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def library_restored():
    snapshot = dict(motion_gates.GATE_LIBRARY)
    try:
        yield motion_gates.GATE_LIBRARY
    finally:
        motion_gates.GATE_LIBRARY.clear()
        motion_gates.GATE_LIBRARY.update(snapshot)


def test_the_limb_gates_are_resolvable_without_being_registered():
    """The `rigweights` / `armgates` pattern, for the same reason: the
    library AT REST stays 43 and never depends on who imported first."""
    resolvable = motion_gates._resolvable_library()
    for name in limb_gates.REGISTERED_GATE_NAMES:
        assert name in resolvable
        assert resolvable[name] is limb_gates.BY_NAME[name]
        assert name not in motion_gates.GATE_LIBRARY
    assert len(motion_gates.GATE_LIBRARY) == 43


def test_registration_is_a_call_and_not_an_import(library_restored):
    for name in limb_gates.REGISTERED_GATE_NAMES:
        assert name not in library_restored
    limb_gates.register_all()
    for name in limb_gates.REGISTERED_GATE_NAMES:
        assert library_restored[name] is limb_gates.BY_NAME[name]
    with pytest.raises(ValueError):
        limb_gates.register_all()            # twice is a collision, not a no-op


def test_no_limb_gate_name_collides_with_the_rest_of_the_library():
    resolvable = motion_gates._resolvable_library()
    others = {name for name in resolvable if name not in limb_gates.BY_NAME}
    assert not others & set(limb_gates.REGISTERED_GATE_NAMES)
    assert len(resolvable) == len(others) + 8


def _contract(required=(), tolerated=()):
    return {"contract_id": "test", "version": "1.0.0",
            "required_gates": list(required),
            "tolerated_unmeasured": list(tolerated)}


@pytest.mark.parametrize("name", limb_gates.REGISTERED_GATE_NAMES)
def test_a_self_declared_provisional_gate_cannot_be_required_even_without_a_row(name):
    """The existing refusal needed the contract to have written a
    tolerated row with `provisional: true`. A contract that simply
    listed the gate under `required_gates` was not refused; now the
    gate's own declaration is enough."""
    with pytest.raises(ThresholdError, match="declare their own limits PROVISIONAL"):
        GateSet.from_contract(_contract(required=[name]))
    with pytest.raises(ThresholdError, match="PROVISIONAL"):
        GateSet.from_contract(_contract(required=[name],
                                        tolerated=limb_gates.contract_rows()))


def test_the_limb_gates_may_be_tolerated_as_provisional():
    gate_set = GateSet.from_contract(
        _contract(required=["no_stray_weights"], tolerated=limb_gates.contract_rows()))
    assert set(limb_gates.REGISTERED_GATE_NAMES) <= {g.name for g in gate_set.gates}
    assert all(gate_set.tolerated[name]["provisional"] for name in limb_gates.REGISTERED_GATE_NAMES)


def test_a_threshold_override_keeps_the_placeholder_provisional():
    gate_set = GateSet.from_contract({
        "contract_id": "t", "version": "1.0.0",
        "required_gates": [], "tolerated_unmeasured": limb_gates.contract_rows(),
        "thresholds": {"limb_palm_rest_area": {"limit": 0.9}}})
    moved = next(g for g in gate_set.gates if g.name == "limb_palm_rest_area")
    assert moved.limit == 0.9 and moved.provisional is True
    with pytest.raises(ThresholdError):
        GateSet.from_contract({"contract_id": "t", "version": "1.0.0",
                               "required_gates": ["limb_palm_rest_area"],
                               "thresholds": {"limb_palm_rest_area": {"limit": 0.9}}})


def test_a_provisional_gate_must_say_why():
    with pytest.raises(ValueError, match="provisional"):
        Gate("x", "d", ["a.b"], kind="le", limit=1.0, provisional=True)


def test_no_motion_contract_names_a_limb_gate_yet():
    """Which contract observes these gates, and at what limit, is a later
    and separate decision; this lane touched no contract."""
    for path in sorted((REPO_ROOT / "contracts" / "motion").glob("*.json")):
        text = path.read_text(encoding="utf-8")
        for name in limb_gates.REGISTERED_GATE_NAMES:
            assert name not in text, f"{path.name} names {name}"
        doc = json.loads(text)
        assert not set(doc.get("required_gates") or []) & set(limb_gates.REGISTERED_GATE_NAMES)
