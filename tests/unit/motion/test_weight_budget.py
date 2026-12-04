"""The Zyvrax arm/shoulder correction budget: pure arithmetic, no Blender.

Lane `z13-weight-budget`. `docs/r14/ZYVRAX-ARM-WEIGHT-PLAN.md` budgeted the
per-side shoulder correction from 598.65 mm, which is the SHIPPED MASTER, not
the null the candidates were built on. The null is 579.154 mm, so the plan was
9.748 mm per side too generous -- wrong in the direction that hides failure.

These tests pin three things:

  1. the corrected arithmetic, derived rather than restated;
  2. the bound that arithmetic exposes -- a weight field can only remove the
     POSE term, so neither the 534.2 mm primary nor the 523.5 mm lower boundary
     is reachable by re-weighting alone;
  3. that the committed report and the proposed plan replacement still say so,
     and cannot quietly drift back to the stale null.

Every measured value below is re-derived in
`builds/_agents/z13-weight-budget/derive_budget.py` from z10-arm-author's raw
arrays. `builds/` is gitignored, so the numbers are pinned here and in
`docs/r14/ZYVRAX-WEIGHT-BUDGET.md`, which is committed. Where the evidence file
IS present these tests cross-check against it rather than trusting the constants.
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
REPORT = REPO / "docs/r14/ZYVRAX-WEIGHT-BUDGET.md"
LIVE_PLAN = REPO / "docs/r14/ZYVRAX-ARM-WEIGHT-PLAN.md"
NAMESPACE = REPO / "builds/_agents/z13-weight-budget"
EVIDENCE = NAMESPACE / "evidence/budget.json"
PROPOSED_PLAN = NAMESPACE / "proposed/ZYVRAX-ARM-WEIGHT-PLAN.md"

# Gary's ruling, docs/r14/ZYVRAX-RULINGS-BUILD-MODE.md.
PRIMARY_MM = 534.2
LOWER_BOUND_MM = 523.5

# Measured. 7.3.0-pc-basis-repair/z5_basis_repair.blend, the file all three
# arm candidates were built from, in the hang pose.
NULL_HANG_MM = 579.154

# Also measured, and also correct -- of a DIFFERENT subject:
# 5.0.0-pc-chainrepair/c15_solved, the shipped master. This is the figure the
# weight plan wrongly budgeted from.
SHIPPED_MASTER_MM = 598.65

# The adopted arm c2-balanced, rest pose. Re-derived by offline linear blend
# skinning that reproduces Blender's own evaluated mesh to 0.000508 mm.
ADOPTED_REST_MM = 551.470   # freeze.json bideltoid_rest_mm, c2-balanced
NULL_REST_MM = 548.277      # the same row on the null

# The stale derivation, quoted so a regression can be recognised by sight.
STALE_DERIVATION = "598.65 - 534.2 = 64.45 mm"


def per_side(total_mm: float) -> float:
    """The bideltoid is a breadth across two shoulders; a budget is per side."""
    return total_mm / 2.0


# --------------------------------------------------------------------------
# 1. the corrected arithmetic
# --------------------------------------------------------------------------
def test_the_null_is_not_the_shipped_master():
    """Two correct measurements of two different subjects, 19.496 mm apart."""
    assert NULL_HANG_MM != SHIPPED_MASTER_MM
    assert SHIPPED_MASTER_MM - NULL_HANG_MM == pytest.approx(19.496, abs=5e-4)


def test_corrected_per_side_budget():
    assert per_side(NULL_HANG_MM - PRIMARY_MM) == pytest.approx(22.477, abs=5e-4)
    assert per_side(NULL_HANG_MM - LOWER_BOUND_MM) == pytest.approx(27.827, abs=5e-4)


def test_the_plan_overstated_both_bounds_by_the_same_9_748_mm():
    """The overstatement cannot depend on the target -- it is half the null gap."""
    primary = per_side(SHIPPED_MASTER_MM - PRIMARY_MM) - \
        per_side(NULL_HANG_MM - PRIMARY_MM)
    lower = per_side(SHIPPED_MASTER_MM - LOWER_BOUND_MM) - \
        per_side(NULL_HANG_MM - LOWER_BOUND_MM)
    assert primary == pytest.approx(lower, abs=1e-9)
    assert primary == pytest.approx(9.748, abs=5e-4)


def test_the_error_was_in_the_direction_that_hides_failure():
    """A too-generous budget overshoots and still reads as success."""
    assert per_side(SHIPPED_MASTER_MM - PRIMARY_MM) > \
        per_side(NULL_HANG_MM - PRIMARY_MM)


def test_523_5_is_a_boundary_and_never_a_midpoint():
    midpoint = (PRIMARY_MM + LOWER_BOUND_MM) / 2.0
    assert midpoint == pytest.approx(528.85, abs=1e-9)
    assert f"{midpoint:.2f}" not in REPORT.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# 2. the decomposition, and the bound it exposes
# --------------------------------------------------------------------------
def test_the_decomposition_sums_for_the_null_and_for_the_adopted_arm():
    """Same total, different split. The 14.1 + 30.9 split describes the NULL."""
    total = NULL_HANG_MM - PRIMARY_MM
    assert total == pytest.approx(44.954, abs=5e-4)

    null_rest, null_pose = NULL_REST_MM - PRIMARY_MM, NULL_HANG_MM - NULL_REST_MM
    assert null_rest == pytest.approx(14.077, abs=5e-4)
    assert null_pose == pytest.approx(30.877, abs=5e-4)
    assert null_rest + null_pose == pytest.approx(total, abs=1e-9)

    adopted_rest = ADOPTED_REST_MM - PRIMARY_MM
    adopted_pose = NULL_HANG_MM - ADOPTED_REST_MM
    assert adopted_rest == pytest.approx(17.270, abs=5e-4)
    assert adopted_pose == pytest.approx(27.684, abs=5e-4)
    assert adopted_rest + adopted_pose == pytest.approx(total, abs=1e-9)


def test_the_adopted_arm_moved_the_rest_bideltoid_the_wrong_way():
    assert ADOPTED_REST_MM > NULL_REST_MM
    assert ADOPTED_REST_MM - NULL_REST_MM == pytest.approx(3.193, abs=5e-4)


def test_reweighting_can_remove_the_pose_term_and_nothing_else():
    """Handing ALL limb weight back to the torso returns the row to its REST
    value -- measured, and identical on all three candidates and the null. So
    the pose term IS the weights lane's entire headroom."""
    floor = ADOPTED_REST_MM
    headroom = per_side(NULL_HANG_MM - floor)
    assert headroom == pytest.approx(13.842, abs=5e-4)
    assert headroom == pytest.approx(per_side(NULL_HANG_MM - ADOPTED_REST_MM))


def test_neither_bound_is_reachable_by_weights_alone():
    """The load-bearing conclusion. A bound, not an estimate: no weight field
    beats total de-weighting."""
    floor = ADOPTED_REST_MM
    assert floor > PRIMARY_MM
    assert floor > LOWER_BOUND_MM
    assert floor - PRIMARY_MM == pytest.approx(17.270, abs=5e-4)
    assert floor - LOWER_BOUND_MM == pytest.approx(27.970, abs=5e-4)

    asked = per_side(NULL_HANG_MM - PRIMARY_MM)
    available = per_side(NULL_HANG_MM - floor)
    assert available < asked
    assert asked - available == pytest.approx(8.635, abs=5e-4)


def test_the_residual_is_a_geometry_job_not_a_weights_job():
    """What only geometry can remove is exactly the rest-form term."""
    geometry_only = per_side(ADOPTED_REST_MM - PRIMARY_MM)
    weights_reachable = per_side(NULL_HANG_MM - ADOPTED_REST_MM)
    assert geometry_only + weights_reachable == \
        pytest.approx(per_side(NULL_HANG_MM - PRIMARY_MM), abs=1e-9)
    assert geometry_only == pytest.approx(8.635, abs=5e-4)


# --------------------------------------------------------------------------
# 3. the committed report cannot drift back
# --------------------------------------------------------------------------
def test_report_exists_and_carries_the_corrected_budget():
    text = REPORT.read_text(encoding="utf-8")
    for figure in ("579.154", "22.477", "27.827", "9.748", "551.470", "13.842"):
        assert figure in text, f"{figure} missing from the report"


def test_report_does_not_reinstate_the_stale_derivation():
    """598.65 may be CITED -- it is a correct measurement of the master. It may
    not be the thing a budget is computed from."""
    text = REPORT.read_text(encoding="utf-8")
    assert STALE_DERIVATION not in text
    assert "Null bideltoid today is **598.65" not in text

    # 598.65 must be introduced as the master before it is used for anything.
    first = re.search(r"598\.65", text)
    assert first is not None, "the superseded figure should still be discussed"
    intro = text[first.start(): first.start() + 400].lower()
    assert "master" in intro, \
        "598.65 is used before the report says whose measurement it is"

    # and it must never be re-asserted as the null
    for m in re.finditer(r"598\.65", text):
        sentence = text[max(0, m.start() - 120): m.end() + 120].lower()
        assert not re.search(r"null[^.]{0,40}is[^.]{0,20}598\.65", sentence), \
            "598.65 is presented as the null"


def test_report_classifies_all_nine_stature_rows():
    text = REPORT.read_text(encoding="utf-8")
    for station in ("acromion", "deltoid rising", "deltoid crest", "mid humerus",
                    "elbow", "forearm belly", "wrist", "knuckles", "fingertip"):
        assert station in text, f"row '{station}' is not classified"
    assert "PROVENANCE ONLY" in text
    assert "MISLABELLED" in text


def test_report_states_plainly_what_the_target_is_measured_from():
    """Ruling 6 cannot be applied while this stays buried in an audit."""
    text = REPORT.read_text(encoding="utf-8")
    assert "v2460" in text
    assert "0.6641" in text or "66.4%" in text
    assert "186.106" in text


def test_report_does_not_claim_a_visual_or_headset_result():
    """Gary is the visual gate; a host lane may not stand in for him."""
    text = REPORT.read_text(encoding="utf-8").lower()
    assert "no blender opened" in text or "no blender" in text
    for forbidden in ("human_test_ready", "approved by gary", "visually approved"):
        assert forbidden not in text


def test_the_success_criterion_is_not_a_gate_that_cannot_fail():
    """no_limb_weight_outside_envelope is monotone the wrong way for a medial
    move; its zero is predicted in advance and is therefore not evidence."""
    text = REPORT.read_text(encoding="utf-8")
    assert "no_limb_weight_outside_envelope" in text
    assert "must NOT be" in text or "must not be" in text


# --------------------------------------------------------------------------
# 4. the live plan, and the proposal that corrects it
# --------------------------------------------------------------------------
def test_the_live_plan_is_either_uncorrected_or_correctly_corrected():
    """Before the Lead applies the proposal the stale derivation is still
    there. Afterwards it must be the CORRECTED figures -- not some third
    value that quietly reintroduces a wrong budget."""
    text = LIVE_PLAN.read_text(encoding="utf-8")
    if STALE_DERIVATION in text:
        pytest.skip("proposal not yet applied by the Lead; plan still stale")
    assert "579.154" in text
    assert "22.477" in text
    assert "27.827" in text


@pytest.mark.skipif(not PROPOSED_PLAN.exists(),
                    reason="builds/ is gitignored; proposal absent in a clean tree")
def test_the_proposed_replacement_removes_the_stale_arithmetic():
    text = PROPOSED_PLAN.read_text(encoding="utf-8")
    assert STALE_DERIVATION not in text
    assert "579.154 - 534.2 = 44.954 mm" in text
    assert "579.154 - 523.5 = 55.654 mm" in text
    # it must remain the COMPLETE file, not an excerpt
    assert "## 1. The headline" in text
    assert len(text.splitlines()) > 690


@pytest.mark.skipif(not EVIDENCE.exists(),
                    reason="builds/ is gitignored; evidence absent in a clean tree")
def test_constants_here_match_the_re_derived_evidence():
    """When the evidence file IS present, these constants are not trusted."""
    d = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert d["null"]["hang_bideltoid_mm"] == pytest.approx(NULL_HANG_MM, abs=5e-4)
    assert d["null"]["rest_bideltoid_mm"] == pytest.approx(NULL_REST_MM, abs=5e-4)
    assert d["budget"]["primary"]["true_per_side_mm"] == pytest.approx(22.477, abs=5e-4)
    assert d["budget"]["primary"]["overstated_per_side_mm"] == \
        pytest.approx(9.748, abs=5e-4)
    assert d["budget"]["lower_bound"]["overstated_per_side_mm"] == \
        pytest.approx(9.748, abs=5e-4)

    floor = d["reweighting_floor"]
    assert floor["bideltoid_mm"] == pytest.approx(ADOPTED_REST_MM, abs=5e-4)
    assert floor["primary_reachable_by_weights_alone"] is False
    assert floor["lower_bound_reachable_by_weights_alone"] is False
    assert floor["max_removable_per_side_mm"] == pytest.approx(13.842, abs=5e-4)

    # the floor IS the rest row, on every candidate -- that identity is what
    # makes the pose term exactly the weights lane's headroom
    for cid, row in floor["per_candidate_floor"].items():
        assert row["identical"] is True, f"{cid}: floor is not the rest row"
        assert row["reweighting_floor_bideltoid_mm"] == \
            pytest.approx(row["rest_bideltoid_mm"], abs=5e-4)

    # calibrations that license the whole derivation
    cal = d["calibration"]
    assert cal["weight_columns_are"] == "vertex_groups"
    assert max(cal["lbs_max_error_mm_by_pose"].values()) < 1e-3
    assert cal["row_reconstruction_max_error_mm"] < 1e-2


@pytest.mark.skipif(not EVIDENCE.exists(),
                    reason="builds/ is gitignored; evidence absent in a clean tree")
def test_evidence_shows_the_deltoid_moved_against_a_real_zero():
    """'0 mm deltoid' is false, and the negative control shows what 0 means."""
    d = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    moved = d["deltoid_moved"]
    assert moved["strong_moved"] == 267
    assert moved["strong_max_mm"] == pytest.approx(5.261, abs=5e-4)
    assert moved["band_moved"] > 0


@pytest.mark.skipif(not EVIDENCE.exists(),
                    reason="builds/ is gitignored; evidence absent in a clean tree")
def test_evidence_shows_the_target_row_is_a_torso_vertex_that_did_not_move():
    d = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    crest = d["crest_vertex"]
    assert crest["vertex"] == 2460
    assert crest["torso_weight"] > 0.5
    assert crest["torso_weight"] > crest["arm_weight"]
    assert d["crest_rise_above_glenohumeral_mm"] == pytest.approx(186.106, abs=5e-3)
    # the instrument certifying the primary target is insensitive to the edit
    hangs = {c["hang_bideltoid_recomputed_mm"] for c in d["candidates"].values()}
    assert len(hangs) == 1
    assert hangs.pop() == pytest.approx(NULL_HANG_MM, abs=5e-4)


@pytest.mark.skipif(not EVIDENCE.exists(),
                    reason="builds/ is gitignored; evidence absent in a clean tree")
def test_evidence_shows_every_world_z_row_changes_which_vertex_it_names():
    """A world-Z slab cannot carry an anatomical label; a rest-frame band can."""
    d = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    rows = d["reweighting_floor"]["pose_stability"]["world_z_rows"]
    assert len(rows) == 9
    for station, row in rows.items():
        assert row["distinct_widest_vertices"] > 1, \
            f"{station} was expected to be pose-unstable"
    assert max(r["pose_spread_mm"] for r in rows.values()) > 600.0

    membership = d["reweighting_floor"]["pose_stability"]["chain_band_membership"]
    digests = {v["membership_digest"] for v in membership.values()}
    assert len(digests) == 1, "the rest-frame band is not pose-stable"
    assert len(membership) == 5
