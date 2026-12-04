# -*- coding: utf-8 -*-
"""PROPOSED regression test — the vacuous-PASS rule and the four-digit canary.

PROPOSAL ONLY. `tests/` is not owned by lane `z1-d-contradictions`.
Suggested destination: `tests/unit/motion/test_vacuous_pass.py`.
The Lead applies it. Nothing here is wired into any suite yet.

WHY THIS EXISTS. A flat dict with dotted keys was passed where
`Gate.evaluate` traverses a NESTED dict. Every gate returned
`status: UNMEASURED` -- and because the returned dict is TRUTHY, a
`PASS if result` test printed PASS for all four builds, including the
known-bad's failing 2. It was caught only when the known-bad also read
PASS. These tests encode the four rules that follow from that, and the
four-digit canary whose premise is verified rather than assumed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from factory.motion.controls import check_negative_controls
from factory.motion.gates import PASS, UNMEASURED, GateSet
from factory.qa import zyvrax_gates as zg

REPO = Path(__file__).resolve().parents[3]
EVIDENCE = REPO / "docs" / "r14" / "evidence" / "z-blender-1"
PRODUCTION_BASE = (REPO / "blender_scripts" / "builder" / "v2" / "data"
                   / "production_base")


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def _needs():
    return sorted({n for g in zg.GATES for n in g.needs})


def _nest(paths, valuemap=None, default=0):
    """Build the NESTED fact block gates actually read."""
    valuemap = valuemap or {}
    root: dict = {}
    for p in paths:
        node = root
        parts = p.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = valuemap.get(p, default)
    return root


def _flat(paths, default=0):
    """The DEFECT: dotted keys in a flat dict."""
    return {p: default for p in paths}


def _statuses(results):
    out: dict = {}
    for row in results.values():
        out[row["status"]] = out.get(row["status"], 0) + 1
    return out


# =====================================================================
# RULE 1 -- read result["status"], never truth-test the result
# =====================================================================

def test_a_result_dict_is_truthy_even_when_wholly_unmeasured():
    """The exact shape of the original false green."""
    results = zg.evaluate(_flat(_needs()))

    assert _statuses(results) == {UNMEASURED: len(zg.GATES)}
    # The trap, stated so it cannot be rediscovered by accident:
    assert bool(results) is True, (
        "a results dict is truthy regardless of what it says; "
        "`PASS if result` is therefore ALWAYS PASS")


def test_nested_facts_actually_discriminate():
    """The same gates, correctly shaped, do NOT all read the same."""
    results = zg.evaluate(_nest(_needs()))
    statuses = _statuses(results)

    assert statuses.get(UNMEASURED, 0) == 0, (
        "correctly shaped facts must not leave gates unmeasured")
    assert len(statuses) > 1, (
        "a run in which every gate returns the same status is not a "
        "measurement; it is the vacuous-PASS signature")


# =====================================================================
# RULE 2 -- UNMEASURED is never PASS
# =====================================================================

@pytest.mark.parametrize("gate", zg.GATES, ids=lambda g: g.name)
def test_unmeasured_is_never_pass(gate):
    verdict = gate.evaluate({})
    assert verdict["status"] == UNMEASURED
    assert verdict["status"] != PASS


# =====================================================================
# RULE 3 -- every gate run carries a known-good AND a known-bad control
# =====================================================================

def test_soundness_requires_a_demonstration():
    """`sound: True` must not survive a run that demonstrated nothing.

    REGRESSION. check_negative_controls computes
    `sound = not (broken or disagreeing)`. An UNMEASURED verdict is
    `continue`d past -- "said, not counted" -- so wrongly shaped
    control facts leave BOTH fault buckets empty and the run reports
    sound while demonstrating nothing at all.
    """
    gate_set = GateSet(zg.GATES, contract_id="vacuous-pass-probe")
    control_names = sorted({c for g in zg.GATES for c in g.fails_on})
    assert control_names, "the library must name control builds"

    wrong_shape = {c: _flat(_needs()) for c in control_names}
    report = check_negative_controls(gate_set, wrong_shape)

    demonstrated = [name for name, row in report["rows"].items()
                    if row.get("demonstrated")]
    assert demonstrated == [], "precondition: nothing was demonstrated"
    assert len(report["undemonstrated"]) == len(zg.GATES)

    # THE DEFECT IS NOW FIXED, and this assertion is its obituary.
    #
    # It used to read `assert report["sound"] is True`, asserted in the
    # POSITIVE so that it would go RED the moment controls.py was
    # repaired -- with instructions to delete it and keep the rule
    # below. controls.py and certificate.py now both require at least
    # one demonstration, so the same run reports sound False and
    # vacuous True. Inverted rather than deleted, so the repair itself
    # is now the thing under test and cannot silently regress.
    assert report["sound"] is False, (
        "zero demonstrations must be VOID, not sound; a soundness "
        "claim that survives having checked nothing is the vacuous "
        "PASS this module exists to prevent")
    assert report["vacuous"] is True
    assert report["demonstrated"] == []

    # THE RULE the repair must satisfy: zero demonstrations is VOID.
    def run_is_trustworthy(rep) -> bool:
        return bool(rep["sound"]) and any(
            row.get("demonstrated") for row in rep["rows"].values())

    assert not run_is_trustworthy(report), (
        "a control run that demonstrated no gate must never be "
        "trustworthy, however `sound` is computed")

    # And the same helper must accept a genuinely demonstrated run.
    right_shape = {}
    for control in control_names:
        values = {g.needs[0]: g.fails_on[control] for g in zg.GATES
                  if control in g.fails_on and len(g.needs) == 1}
        right_shape[control] = _nest(_needs(), values)
    good = check_negative_controls(gate_set, right_shape)
    assert any(row.get("demonstrated") for row in good["rows"].values()), (
        "correctly shaped control facts must demonstrate at least one "
        "gate, or this test proves nothing about the helper")


def test_known_bad_controls_exist_for_most_gates():
    """A gate naming no build it fails cannot be demonstrated at all."""
    with_controls = [g.name for g in zg.GATES if g.fails_on]
    assert len(with_controls) >= 16, (
        "gates carrying a known-bad control regressed: %d" % len(with_controls))


# =====================================================================
# THE FOUR-DIGIT CANARY -- premise verified, not assumed
# =====================================================================

def test_known_bad_fixture_really_is_five_digit():
    """The canary's known-bad premise.

    The RETRACTED canary asserted generation 7fb2dbdbed07 must FAIL the
    four-digit assertion because "the mesh still carries 150 ring-finger
    vertices per hand". That was the lb1-r9 production_base body -- a
    DIFFERENT character. This asserts the premise about the rig it is
    actually true of, so the canary can never again rest on an
    unchecked claim.
    """
    weights = (PRODUCTION_BASE / "weights.json").read_text(encoding="utf-8")
    ring = sorted(set(re.findall(r'"(Ring\d[^"]*)"', weights)))
    assert ring == ["Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R",
                    "Ring3.L", "Ring3.R"], ring
    # The naming convention that distinguishes the two characters.
    assert '"Hand.L"' in weights or '"Hand.R"' in weights


def test_known_good_zyvrax_has_no_ring_anything():
    """The canary's known-good: 7fb2dbdbed07 is four-digit already."""
    inv = json.loads((EVIDENCE / "p0_inventory.json").read_text(
        encoding="utf-8"))

    assert inv["armature_has_ring_bones"] == []
    assert inv["ring_geometry"] == {}
    assert inv["armature"]["bone_count"] == 59
    assert "Ring" not in json.dumps(inv)

    digits = [b for b in inv["armature"]["bones"]
              if any(t in b for t in ("Thumb", "Index", "Middle", "Little"))]
    assert len(digits) == 24, "4 digits x 3 joints x 2 sides"
    assert not [b for b in inv["armature"]["bones"] if "." in b], (
        "Zyvrax uses RightHand, not Hand.R; a dot-suffixed bone means "
        "the wrong rig was loaded")


def test_the_canary_discriminates():
    """PASS on the known-good and FAIL on the known-bad, or it is void.

    A four-digit assertion that passes a rig with six ring vertex
    groups is measuring nothing, and the only way to know is to feed it
    something that must fail.
    """
    def four_digit_assertion(ring_tokens) -> bool:
        return not ring_tokens

    good = json.loads((EVIDENCE / "p0_inventory.json").read_text(
        encoding="utf-8"))["armature_has_ring_bones"]
    bad = sorted(set(re.findall(
        r'"(Ring\d[^"]*)"',
        (PRODUCTION_BASE / "weights.json").read_text(encoding="utf-8"))))

    assert four_digit_assertion(good) is True, "known-good must PASS"
    assert four_digit_assertion(bad) is False, (
        "KNOWN-BAD DID NOT FAIL -- the run is VOID, not green")
