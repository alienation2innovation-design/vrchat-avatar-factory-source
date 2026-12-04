"""O4 hardening: lower-bound-only flexion-plane gate, O5 owns convergence.

Geometric reasoning (rest bend-axis angle, folded to [0, 90]):

Two digit chains curl in planes whose normals are the bend axes
``_find_bend`` selects. Parallel bend axes (O4 ~ 0°) imply parallel
flexion planes, so tip trajectories never meet — that is exactly the
rolled-finger / paw fake (measured coplanarity 0.306°). A LOWER bound
``ge 45°`` is therefore the right shape for O4.

Near-orthogonal bend axes (O4 ~ 82°) guarantee the planes *intersect*,
but plane intersection is not tip convergence. Tip convergence is
whether the driven *arcs* meet. Arc shape is set by
``theta_deg`` / ``approach_deg`` / ``base_f_fraction`` / ``length_scale``
(c19_thumb_solver) and by which way the driver closes the digit. A hand
near 82° was solved down to a 1.2773 mm pinch; another hand also near
82° left a 72.187 mm gap. Plane angle alone therefore cannot carry an
UPPER bound that both admits a converging hand and refuses
non-converging thumbs.

PROVENANCE OF THE CONSTANTS BELOW -- read before reusing them. None of
them describes the current promoted master. They all come from the
Wave-2/3 candidate lineage, whose generation ``9fae9b36c7b0`` was
promoted on 2026-09-02 and ROLLED BACK the same day as visibly
deformed. They are retained here as THRESHOLD FIXTURES: the arithmetic
they exercise (a ``ge`` bound at 45°, a ``le`` bound at 5.0 mm) is
independent of which build supplied the numbers, and the three cases
below still bracket that arithmetic correctly.

They are also not a matched pair. 81.957877° is the PRE-SOLVE baseline
(``c19_thumb_final.json`` ``baseline_facts.thumb_flexion_plane_deg``,
measured on ``1.2.0-pc-wave2/c16_silhouette.blend``); the 1.2773 mm
pinch was achieved by the solver at 82.645679°
(``c19_thumb_final.json`` ``final.Left.facts``). No single measured hand
ever reported both. Do not cite either as "the promoted hand".

Decision (a): keep O4 as lower-bound-only. O5 (posed pinch gap) remains
the final functional authority for convergence. A thumb that clears O4
but cannot converge is not impossible by construction — O5 is the only
component that catches it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import hand as hand_mod

REPO = Path(__file__).resolve().parents[3]
CONTRACT = REPO / "contracts" / "hands" / "lord-zyvrax.json"

# Threshold fixtures from the WITHDRAWN Wave-2/3 candidate lineage
# (generation 9fae9b36c7b0, rolled back 2026-09-02T18:04:49Z). Neither
# value was measured on the current promoted master b8f1ac698a6b, and
# they were not measured on the same hand as each other -- see the
# module docstring. Kept because the threshold arithmetic they exercise
# does not depend on their provenance.
#
# Pre-solve baseline plane angle: c19_thumb_final.json baseline_facts.
CANDIDATE_BASELINE_O4_DEG = 81.957877
# Post-solve pinch achieved by the c19 solver on that same lineage.
CANDIDATE_SOLVED_PINCH_MM = 1.2773
# Original parallel-plane fake cited in HAND-SPECIFICATION / paw forensics.
PARALLEL_FAKE_O4_DEG = 0.306
# Pre-fix near-orthogonal thumb that passed O4 while failing pinch.
WRONG_WAY_PINCH_MM = 72.187


def _load_contract():
    return hand_mod.load_contract(CONTRACT)


def _thresholds_from_contract(contract: dict) -> dict:
    """Merge contract opposition_thresholds onto module defaults.

    The contract names the pinch row ``thumb_pinch_gap_mm`` while the
    evaluator's required key is ``thumb_pinch_gap``; fold that alias so
    O5 participates under the name the certificate already uses.
    """
    thresholds = {
        name: dict(spec)
        for name, spec in hand_mod.DEFAULT_OPPOSITION_THRESHOLDS.items()
    }
    overrides = contract.get("opposition_thresholds") or {}
    for name, row in overrides.items():
        if name in thresholds:
            thresholds[name] = {**thresholds[name], **row}
    pinch = overrides.get("thumb_pinch_gap_mm")
    if isinstance(pinch, dict):
        thresholds["thumb_pinch_gap"] = {
            **thresholds["thumb_pinch_gap"], **pinch
        }
    return thresholds


def test_o4_decision_is_lower_bound_only():
    """Choice (a): O4 stays ge/45; limitation explicitly covered by O5."""
    contract = _load_contract()
    o4 = contract["opposition_thresholds"]["thumb_flexion_plane"]
    assert o4["fact"] == "thumb_flexion_plane_deg"
    assert o4["kind"] == "ge"
    assert o4["limit"] == 45.0
    assert o4["bound"] == "lower_only"
    assert o4["decision"] == "a"
    assert o4["covered_by"] == "thumb_pinch_gap_mm"
    assert "upper" not in o4.get("kind", "")
    assert "le" != o4["kind"]
    # No second numeric ceiling sneaked in under another key.
    assert "limit_max" not in o4
    assert "upper_limit" not in o4
    rejected = o4["rejected"]
    assert "b_upper_bound" in rejected
    assert "c_replace_metric" in rejected


def test_parallel_plane_thumb_is_refused_by_o4():
    """Negative control: the original rolled/parallel fake fails O4."""
    contract = _load_contract()
    thresholds = _thresholds_from_contract(contract)
    facts = {"thumb_flexion_plane_deg": PARALLEL_FAKE_O4_DEG}
    rows = hand_mod.evaluate_opposition(facts, thresholds)
    assert rows["thumb_flexion_plane"]["status"] == hand_mod.FAIL
    assert rows["thumb_flexion_plane"]["measured"] == pytest.approx(
        PARALLEL_FAKE_O4_DEG)
    assert rows["thumb_flexion_plane"]["limit"] == 45.0
    assert rows["thumb_flexion_plane"]["kind"] == "ge"


def test_converging_o4_and_pinch_are_accepted():
    """Positive control: a near-orthogonal O4 + a clearing O5 both PASS.

    The two numbers come from the withdrawn Wave-2/3 lineage and from
    two different hands within it. This test asserts the THRESHOLD
    arithmetic accepts that region, not that any shipped build measures
    these values.
    """
    contract = _load_contract()
    thresholds = _thresholds_from_contract(contract)
    facts = {
        "thumb_flexion_plane_deg": CANDIDATE_BASELINE_O4_DEG,
        "thumb_pinch_gap_mm": CANDIDATE_SOLVED_PINCH_MM,
    }
    rows = hand_mod.evaluate_opposition(facts, thresholds)
    assert rows["thumb_flexion_plane"]["status"] == hand_mod.PASS
    assert rows["thumb_flexion_plane"]["measured"] == pytest.approx(
        CANDIDATE_BASELINE_O4_DEG)
    assert rows["thumb_pinch_gap"]["status"] == hand_mod.PASS
    assert rows["thumb_pinch_gap"]["measured"] == pytest.approx(
        CANDIDATE_SOLVED_PINCH_MM)
    assert rows["thumb_pinch_gap"]["kind"] == "le"
    assert rows["thumb_pinch_gap"]["limit"] == 5.0


def test_o4_pass_with_nonconverging_pinch_is_caught_only_by_o5():
    """O4 alone cannot refuse a near-orthogonal wrong-way sweep.

    A thumb at that same near-orthogonal plane angle with the pre-fix
    72.187 mm gap still PASSes O4. That case is not impossible by
    construction of the lower-bound metric — O5 is the only component
    that fails it.
    """
    contract = _load_contract()
    thresholds = _thresholds_from_contract(contract)
    facts = {
        "thumb_flexion_plane_deg": CANDIDATE_BASELINE_O4_DEG,
        "thumb_pinch_gap_mm": WRONG_WAY_PINCH_MM,
    }
    rows = hand_mod.evaluate_opposition(facts, thresholds)
    assert rows["thumb_flexion_plane"]["status"] == hand_mod.PASS
    assert rows["thumb_pinch_gap"]["status"] == hand_mod.FAIL
    assert rows["thumb_pinch_gap"]["measured"] == pytest.approx(
        WRONG_WAY_PINCH_MM)


def test_o5_remains_final_functional_authority_in_contract_text():
    """Contract text must say O5 covers O4's blind spot."""
    raw = CONTRACT.read_text(encoding="utf-8")
    o4 = json.loads(raw)["opposition_thresholds"]["thumb_flexion_plane"]
    assert o4["covered_by"] == "thumb_pinch_gap_mm"
    assert "O5" in o4["why"] or "pinch" in o4["why"].lower()
    assert "lower" in o4["why"].lower()
    pinch = json.loads(raw)["opposition_thresholds"]["thumb_pinch_gap_mm"]
    assert pinch["kind"] == "le"
    assert pinch["limit"] == 5.0
