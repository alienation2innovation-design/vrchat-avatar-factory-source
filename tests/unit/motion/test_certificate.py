"""The Motion Certificate, and every way it must refuse.

THE CENTRAL CASE, at the bottom of this file: Lord Zyvrax's CURRENT
master, with its real measured facts, must be REFUSED -- because
`elbow_fraction` reads 0.40612 against a 0.50-0.60 band and
`min_reach` reads 0.18775 against a 0.15 ceiling, and neither is
waived to obtain a certificate. That refusal is the system working,
and it stays until the reach rebalance wave actually lands.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import certificate as cert
from factory.motion import contracts as contracts_mod
from factory.motion import sweep as sweep_mod

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = (REPO_ROOT / "tests" / "fixtures" / "motion"
          / "zyvrax-gate-verdicts.json")


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pair():
    return contracts_mod.load_pair(REPO_ROOT, "lord-zyvrax")


def sweeps_for(motion, generation="gen2"):
    """A report for every sweep the contract requires."""
    out = []
    for name in motion.required_sweeps:
        report = sweep_mod.sweep_report(name, [{"pose": name}])
        report["generation"] = generation
        out.append(report)
    return out


def green_facts():
    """Facts that satisfy every gate the paw contract requires."""
    return {
        "hands": {
            "stray_weight_vertices": 0,
            "stray_worst_incident_edge_mm": 0.0,
            "max_cross_digit_weight": 0.0,
            "worst_cross_hand_weight": 0.0,
            "worst_bridge_signed_fraction": -0.0258,
            "min_distal_gap_mm": 6.2826,
            "worst_posed_spike_mm": 0.0,
            "curl_hysteresis_mm": 0.0,
            "unexpected_bridges": 0,
            "non_manifold_edges": 0,
            # THE SURFACE, which nothing used to ask about. A green
            # build makes no crossing between two digits above the
            # crotch; the TOTAL crossing count is carried at the
            # repaired master's own measured 21, because a correct
            # hand creases into itself at a full curl and the
            # contract records that as observational rather than red.
            "distal_cross_digit_self_intersections": 0,
            "worst_distal_cross_digit_overlap_mm": 0.0,
            "self_intersections": 21,
            # O1-O5 and the palm, which the professional-hand
            # certificate reads. It had no caller outside its own
            # tests until `issue` grew one, so a green motion
            # certificate now has to carry hand evidence too.
            "thumb_opposition_deg": 50.0,
            "thumb_opposition_margin_ratio": 5.0,
            "thumb_base_proximal_fraction": -0.30,
            "thumb_flexion_plane_deg": 81.957877,
            "thumb_pinch_gap_mm": 1.2773,
            "palm_area_fraction": 0.95,
        },
        "eyes": {
            "max_rest_outward_deg": 8.0, "worst_outward_deg": 24.0,
            "inner_gaze_deg": -7.0, "worst_recession_mm": -0.4992,
            "max_pivot_off_centre_mm": 0.0,
            "min_lid_follow_fraction": 0.9894,
            "bone_head_mirror_mm": 0.0, "rest_outward_delta_deg": 0.0,
        },
        "arms": {
            "mirror_worst_mm": 0.0, "elbow_fraction": 0.55,
            "segment_difference_fraction": 0.10,
            "biacromial_over_height": 0.27,
            "biacromial_over_crown": 0.27,
            "rest_worst_from_horizontal_deg": 0.0,
            "worst_backward_elbow_deg": 0.0,
            "rest_twist_consumed_fraction": 0.0,
            "sweep_mirror_worst_mm": 0.0,
            "chain_breaks": 0,
        },
        "derivative": {
            "min_digit_vertex_fraction": 1.0,
            "protected_triangles_kept_fraction": 1.0,
            "visemes": 15,
        },
        "viewpoint": {"space_declared": True, "eye_height_m": 1.6137},
        # The contract declares which part of the mesh is the head.
        # Inferred from a bounding box, this avatar is measured to its
        # ear tips -- which is what the shoulder ratio was divided by.
        "stature": {"declared": True, "datum": "crown"},
        # The IK matrix's own counts, which is what the envelope gates
        # read. A clean avatar clears every cell of every profile the
        # contract requires, subsidises nothing, and leaves no
        # required profile unauthored.
        "ik": {"failed_cell_count": 0,
               "compensating_cell_count": 0,
               "missing_profile_count": 0},
    }


GREEN_IK = {"profiles": ["adult-p50-mixed", "adult-p05-short",
                         "adult-p95-tall", "segment-sum-convention",
                         "arm-span-convention"],
            "failed_cells": [], "marginal_cells": []}


def issue(pair, facts, **over):
    anatomy, motion = pair
    kwargs = {
        "generation": "gen2",
        "source_sha256": "b8f1ac69" + "0" * 56,
        "sweeps": sweeps_for(motion),
        "controls": {},
        "motion_fingerprint": "f" * 64,
        "ik_matrix": GREEN_IK,
        "repo_root": REPO_ROOT,
    }
    kwargs.update(over)
    return cert.issue(anatomy, motion, facts, **kwargs)


# --------------------------------------------------------------------
# A certificate can be issued
# --------------------------------------------------------------------

def test_green_evidence_certifies(pair):
    issued = issue(pair, green_facts())
    assert issued["result"] == cert.CERTIFIED, issued["refusals"]
    assert issued["satisfied"] is True


def test_the_certificate_binds_both_contracts_by_HASH(pair):
    """An id alone names a moving target: the file can be edited after
    the certificate is issued and it would still look right."""
    anatomy, motion = pair
    issued = issue(pair, green_facts())
    assert issued["contracts"]["anatomy_contract"]["sha256"] == \
        anatomy.digest
    assert issued["contracts"]["motion_contract"]["sha256"] == \
        motion.digest


def test_the_certificate_hashes_itself(pair):
    issued = issue(pair, green_facts())
    assert len(issued["certificate_sha256"]) == 64
    assert issued["certificate_id"].startswith(
        "lord-zyvrax:master:gen2:")


def test_thumb_opposition_is_no_longer_recorded_as_not_applicable(pair):
    """INVERTED by Gary's ruling of 2026-09-04, not relaxed.

    This asserted that the certificate recorded `thumb_opposition` as
    NOT_APPLICABLE, which was true while Zyvrax bound the paw
    archetype. The ruling makes a four-digit HUMANOID HAND with one
    functional opposable thumb, and `thumb_opposition` REQUIRED.

    The property worth keeping is that the certificate says PLAINLY
    which gates it waived. So the assertion is that the waiver is gone
    from that list, not that some other gate took its place.
    """
    issued = issue(pair, green_facts())
    assert "thumb_opposition" not in issued["not_applicable"], (
        "the paw waiver is still on the certificate; Gary's ruling "
        "makes thumb_opposition REQUIRED for Zyvrax")
    assert issued["gates"]["thumb_opposition"]["status"] != "NOT_APPLICABLE"


def test_the_provisional_gate_is_named_on_the_certificate(pair):
    """It must be useful evidence without falsely blocking or falsely
    certifying, and a reader has to be able to see which it is."""
    issued = issue(pair, green_facts())
    assert issued["provisional_gates"] == ["posed_cross_digit_aspect"]
    assert "posed_cross_digit_aspect" in issued["tolerated_unmeasured"]


# --------------------------------------------------------------------
# Every way it refuses
# --------------------------------------------------------------------

def test_a_red_required_gate_refuses(pair):
    facts = green_facts()
    facts["arms"]["elbow_fraction"] = 0.406
    issued = issue(pair, facts)
    assert issued["result"] == cert.REFUSED
    assert any("elbow_fraction" in line for line in issued["refusals"])


def test_an_unmeasured_required_gate_refuses(pair):
    """UNMEASURED is never PASS."""
    facts = green_facts()
    del facts["arms"]["elbow_fraction"]
    issued = issue(pair, facts)
    assert issued["result"] == cert.REFUSED
    assert "elbow_fraction" in issued["required_unmeasured"]
    assert any("UNMEASURED is never" in line
               for line in issued["refusals"])


def test_a_sweep_that_did_not_run_refuses(pair):
    _, motion = pair
    partial = sweeps_for(motion)[:-1]
    issued = issue(pair, green_facts(), sweeps=partial)
    assert issued["result"] == cert.REFUSED
    assert any("required sweeps did not run" in line
               for line in issued["refusals"])


def test_a_missing_fingerprint_refuses(pair):
    issued = issue(pair, green_facts(), motion_fingerprint=None)
    assert issued["result"] == cert.REFUSED
    assert any("motion fingerprint" in line
               for line in issued["refusals"])


def test_a_missing_ik_matrix_refuses(pair):
    issued = issue(pair, green_facts(), ik_matrix=None)
    assert issued["result"] == cert.REFUSED
    assert any("IK Compatibility Matrix" in line
               for line in issued["refusals"])


def test_an_ik_matrix_missing_a_required_profile_refuses(pair):
    issued = issue(pair, green_facts(), ik_matrix={
        "profiles": ["adult-p50-mixed"], "failed_cells": []})
    assert issued["result"] == cert.REFUSED
    assert any("does not cover required" in line
               for line in issued["refusals"])


def test_a_failed_ik_cell_refuses(pair):
    issued = issue(pair, green_facts(), ik_matrix={
        **GREEN_IK,
        "failed_cells": ["adult-p50-mixed/forward"]})
    assert issued["result"] == cert.REFUSED
    assert any("FAIL cell" in line for line in issued["refusals"])


# --------------------------------------------------------------------
# Stale evidence never satisfies a newer generation
# --------------------------------------------------------------------

def test_evidence_measured_on_an_older_generation_refuses(pair):
    issued = issue(pair, green_facts(), evidence={
        "arm_sweep": {"generation": "gen1"},
        "hand_sweep": {"generation": "gen2"}})
    assert issued["result"] == cert.REFUSED
    assert any("does not belong to generation gen2" in line
               for line in issued["refusals"])


def test_evidence_that_names_no_generation_refuses(pair):
    """Evidence that cannot say which body it describes describes
    none."""
    issued = issue(pair, green_facts(), evidence={
        "arm_sweep": {"samples": 12}})
    assert issued["result"] == cert.REFUSED
    row = issued["generation_check"]["stale_or_unstamped"][0]
    assert row["generation"] is None


def test_evidence_at_the_right_generation_is_accepted(pair):
    issued = issue(pair, green_facts(), evidence={
        "arm_sweep": {"generation": "gen2"},
        "hand_sweep": {"generation": "gen2"}})
    assert issued["result"] == cert.CERTIFIED, issued["refusals"]


# --------------------------------------------------------------------
# The negative-control clause
# --------------------------------------------------------------------

def test_a_loosened_threshold_is_caught_by_its_own_control(pair):
    """A certificate that cannot demonstrate its own gates still fire
    is not worth issuing.

    THE LOOSENED-THRESHOLD CASE: the control build measures exactly
    the value the gate claims it does, and the gate passes it anyway.
    Somebody widened a limit.
    """
    from factory.motion.gates import GateSet

    contract = {
        "contract_id": "loosened", "version": "1.0.0",
        "required_gates": ["no_cross_digit_weights"],
        # 0.4816 is precisely what `pc_frozen` measures, and precisely
        # what the gate's `fails_on` claims. Widened past it, the gate
        # can never fire on the build it was written for.
        "thresholds": {"no_cross_digit_weights": {"limit": 0.6}},
    }
    gate_set = GateSet.from_contract(contract)
    report = cert.check_negative_controls(
        gate_set, {"pc_frozen": {"hands":
                                 {"max_cross_digit_weight": 0.4816}}})
    assert report["gates_that_stopped_firing"] == [
        "no_cross_digit_weights"]
    assert report["gates_whose_control_value_disagrees"] == []
    assert report["sound"] is False


def test_a_loosened_threshold_refuses_the_certificate(pair):
    controls = {"pc_frozen": green_facts()}
    issued = issue(pair, green_facts(), controls=controls)
    assert issued["result"] == cert.REFUSED
    assert issued["negative_controls"]["sound"] is False


def test_a_gate_that_still_fails_its_control_is_demonstrated(pair,
                                                             golden):
    controls = {"pc_frozen": golden["facts"]["pc_frozen"]}
    issued = issue(pair, green_facts(), controls=controls)
    rows = issued["negative_controls"]["rows"]
    assert rows["elbow_fraction"]["demonstrated"] is True
    assert rows["elbow_fraction"]["still_fails"][0]["measured"] == \
        pytest.approx(0.40612)
    assert rows["elbow_fraction"]["still_fails"][0]["claimed"] == 0.406


def test_a_control_value_that_disagrees_with_the_build_is_reported(
        pair, golden):
    """The clause that surfaced the shoulder-width disagreement, kept
    as a regression on a synthetic case now that the real one is
    resolved.

    A gate that PASSES a control it names, while measuring something
    other than the value it claims, is reported as a provenance fault
    in the evidence rather than as a loosened threshold. The two want
    different repairs: one sends you to the gate, the other to the
    thing that measured it.
    """
    from factory.motion.gates import Gate, GateSet

    library = {"synthetic_ratio": Gate(
        "synthetic_ratio", "a ratio measured two ways",
        ["arms.some_ratio"], kind="le", limit=0.28,
        fails_on={"a_build": 0.2947})}
    gate_set = GateSet.from_contract(
        {"contract_id": "t", "version": "1.0.0",
         "required_gates": ["synthetic_ratio"]}, library=library)

    report = cert.check_negative_controls(
        gate_set, {"a_build": {"arms": {"some_ratio": 0.27028}}})
    assert report["gates_whose_control_value_disagrees"] == [
        "synthetic_ratio"]
    # NOT a loosened threshold: nothing changed the rule.
    assert report["gates_that_stopped_firing"] == []
    row = report["rows"]["synthetic_ratio"]["control_value_disagrees"][0]
    assert row["claimed"] == 0.2947
    assert row["measured"] == pytest.approx(0.27028)
    assert report["sound"] is False


def test_the_shoulder_width_disagreement_is_resolved(pair, golden):
    """THE RESOLUTION, measured in Blender and recorded here.

    The numerator was never in dispute: 513.621mm between the two
    UpperArm bone heads, identical on all three PC masters. The
    denominator was the whole disagreement. `c9_verify` takes the
    maximum Z of the body mesh as `skull_top`, and on a feline that is
    an EAR TIP -- 1328 of the shell's 28,353 vertices are dominated by
    the four Ear bones and stand 158.9mm above the crown.

        513.621 / 1900.31 (ear tips) = 0.27028   the recorded facts
        513.621 / 1741.38 (crown)    = 0.29495   the 0.2947 claim

    So the 0.28 limit was always a crown limit, the gate's control
    value was always the crown reading, and a pair of ears in the
    denominator carried this build from FAIL to PASS. Neither number
    was wrong; they were never the same measurement.
    """
    measured = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "motion"
         / "zyvrax-shoulder-width.json").read_text(encoding="utf-8"))

    for tag in ("pc_frozen", "pc_corrected_published", "pc_repaired"):
        report = measured["reports"][tag]
        assert report["numerators_mm"][
            "upper_arm_head_separation"] == pytest.approx(513.621)
        assert report["denominators_m"][
            "crown_excluding_ears"] == pytest.approx(1.74138)
        assert report["denominators_m"][
            "shell_top_including_ears"] == pytest.approx(1.90031)
        assert report["ratios"][
            "upper_arm_head_separation / crown_excluding_ears"] == \
            pytest.approx(0.29495)
        assert report["ratios"][
            "upper_arm_head_separation / shell_top_including_ears"] == \
            pytest.approx(0.27028)

    ears_mm = (1.90031 - 1.74138) * 1000.0
    assert ears_mm == pytest.approx(158.93, abs=0.1)

    # The corrected gate FAILS the build the old one passed.
    from factory.motion.gates import FAIL, GATE_LIBRARY, PASS

    assert GATE_LIBRARY["shoulder_width_over_crown"].evaluate(
        {"arms": {"biacromial_over_crown": 0.29495}})["status"] == FAIL
    assert GATE_LIBRARY["shoulder_width_ratio"].evaluate(
        golden["facts"]["pc_frozen"])["status"] == PASS


def test_the_superseded_gate_cannot_be_a_release_requirement():
    """It is kept so the reading that was wrong stays on the record.
    Requiring it would go on certifying by that reading."""
    from factory.motion.gates import (
        SUPERSEDED_GATES, GateSet, ThresholdError,
    )

    assert SUPERSEDED_GATES["shoulder_width_ratio"] == \
        "shoulder_width_over_crown"
    with pytest.raises(ThresholdError) as caught:
        GateSet.from_contract({
            "contract_id": "t", "version": "1.0.0",
            "required_gates": ["shoulder_width_ratio"]})
    assert "superseded" in str(caught.value)


def test_the_shipped_contract_requires_the_corrected_gate(pair):
    _, motion = pair
    assert "shoulder_width_over_crown" in motion.required_gates
    assert "shoulder_width_ratio" not in motion.required_gates
    assert "stature_datum_declared" in motion.required_gates


def test_an_avatar_that_declares_no_stature_datum_is_refused(pair):
    """Inferred from a bounding box, an avatar with ears, horns or a
    crest is measured to its ornament and every stature ratio is
    quietly divided by it."""
    from factory.motion.gates import FAIL, GATE_LIBRARY

    assert GATE_LIBRARY["stature_datum_declared"].evaluate(
        {"stature": {"declared": False}})["status"] == FAIL


def test_a_gate_that_was_loosened_is_reported_as_a_broken_rule(pair):
    """The other fault, told apart from the one above: the build
    measures exactly what the gate claims, and the gate passes it."""
    loose = golden_like = {"hands": {"stray_weight_vertices": 0}}
    issued = issue(pair, green_facts(),
                   controls={"pc_frozen": loose})
    rows = issued["negative_controls"]["rows"]
    # `no_stray_weights` claims pc_frozen measures 2 and this control
    # measures 0, so it DISAGREES rather than having been loosened.
    assert rows["no_stray_weights"]["control_value_disagrees"]
    assert not rows["no_stray_weights"]["stopped_firing"]

    exact = {"hands": {"stray_weight_vertices": 2}}
    relaxed = issue(pair, green_facts(),
                    controls={"pc_frozen": exact})
    exact_row = relaxed["negative_controls"]["rows"]["no_stray_weights"]
    # Measured 2 against a limit of 0 still FAILS, which is the gate
    # working; it appears under still_fails, not under either fault.
    assert exact_row["still_fails"][0]["measured"] == 2
    assert not exact_row["stopped_firing"]


def test_a_gate_with_no_control_is_undemonstrated_not_failed(pair):
    """Some rules are genuine regressions that have never been
    violated. That is not the same as a broken gate."""
    issued = issue(pair, green_facts(), controls={})
    rows = issued["negative_controls"]["rows"]
    assert rows["arm_symmetry"]["demonstrated"] is False
    assert "no build it is known to fail" in rows["arm_symmetry"]["why"]
    assert issued["negative_controls"]["sound"] is True
    assert issued["result"] == cert.CERTIFIED, issued["refusals"]


def test_every_refusal_is_reported_at_once(pair):
    """A certificate that reveals its faults one run at a time costs
    an operator four round trips to fix."""
    facts = green_facts()
    facts["arms"]["elbow_fraction"] = 0.406
    del facts["hands"]["non_manifold_edges"]
    issued = issue(pair, facts, ik_matrix=None,
                   motion_fingerprint=None, sweeps=[])
    assert len(issued["refusals"]) >= 4


# --------------------------------------------------------------------
# THE CENTRAL CASE
# --------------------------------------------------------------------

def test_the_current_zyvrax_master_is_refused_today(pair, golden):
    """The two gates `CURRENT-PC-MASTER.json` lists under
    `gates_still_open` are REQUIRED and RED, and refusing on them is
    the system doing its job.

    They must not be waived to obtain a certificate, and this test is
    what stops a later wave doing that quietly.
    """
    facts = golden["facts"]["pc_repaired"]
    issued = issue(pair, facts, controls={
        "pc_frozen": golden["facts"]["pc_frozen"],
        "good_published": golden["facts"]["good_published"]})

    assert issued["result"] == cert.REFUSED
    assert "elbow_fraction" in issued["required_failed"]
    assert "min_reach" in issued["required_failed"]
    assert issued["gates"]["elbow_fraction"]["measured"] == \
        pytest.approx(0.40612)
    assert issued["gates"]["min_reach"]["measured"] == \
        pytest.approx(0.18775)


def test_the_refusal_names_the_sweeps_nobody_has_run_yet(pair, golden):
    """The master has never been swept. That is a refusal on its own,
    separately from the two red arm gates."""
    issued = issue(pair, golden["facts"]["pc_repaired"], sweeps=[])
    assert any("required sweeps did not run" in line
               for line in issued["refusals"])
    assert issued["sweeps"]["ran"] == []


def test_the_summary_the_release_layer_reads_is_small_and_honest(
        pair, golden):
    issued = issue(pair, golden["facts"]["pc_repaired"])
    summary = cert.summarise(issued)
    assert summary["satisfied"] is False
    assert set(summary["required_failed"]) == {"elbow_fraction",
                                               "min_reach"}
    assert summary["motion_fingerprint"] == "f" * 64
    assert summary["provisional_gates"] == ["posed_cross_digit_aspect"]


def test_the_human_report_names_the_red_gates_and_their_numbers(
        pair, golden):
    issued = issue(pair, golden["facts"]["pc_repaired"])
    text = "\n".join(cert.human(issued))
    assert "MOTION_REFUSED" in text
    assert "elbow_fraction" in text
    assert "0.40612" in text
    assert "thumb_opposition" in text


def test_the_real_matrix_refuses_the_current_master_end_to_end(
        pair, golden):
    """The envelope, the matrix and the certificate, wired together on
    the facts the current master actually measures.

    This is the whole W5 claim in one assertion: `reach_ratio` is gone
    and nothing is waived, the avatar is scored against two CITED
    conventions rather than one person's tape measure, and the
    certificate refuses -- naming the short arm, the subsidised
    lateral pass, and the two arm gates that were already open.
    """
    from factory.motion import envelope, ik_matrix

    anatomy, motion = pair
    facts = json.loads(json.dumps(golden["facts"]["pc_repaired"]))
    ratios = envelope.avatar_ratios(facts["arms"])
    eye = facts["arms"]["eye_height_m"]
    reach = {
        "lateral": {
            "from_centre_over_eye_height": 0.67838 / eye,
            "over_eye_height": 0.431084 / eye},
        "forward": {"over_eye_height": 0.431084 / eye},
        "overhead": {"over_eye_height": 0.431084 / eye},
        "cross_body": {"over_eye_height": 0.431084 / eye},
        "to_chest": {"over_eye_height": 0.0812 / eye},
    }
    chosen = envelope.release_profiles(
        REPO_ROOT, motion.compatibility_profiles)
    matrix = ik_matrix.build(chosen["profiles"], ratios, reach,
                             motion.marginal_fraction,
                             missing_profiles=chosen["missing"])
    facts["ik"] = {
        "failed_cell_count": len(matrix["failed_cells"]),
        "compensating_cell_count": len(matrix["compensating_cells"]),
        "missing_profile_count": len(matrix["missing_profiles"]),
    }

    issued = issue(pair, facts, ik_matrix=matrix)
    assert issued["result"] == cert.REFUSED

    red = set(issued["required_failed"])
    # The two gates that were already open, still open.
    assert {"elbow_fraction", "min_reach"} <= red
    # And the three the envelope made measurable.
    assert {"directional_reach", "compensating_proportions"} <= red
    # The matrix itself is complete -- both required profiles exist --
    # so THAT gate passes while the reach it measures does not.
    assert "ik_matrix_complete" not in red

    assert issued["ik_check"]["failed_cells"]
    assert any("FAIL cell" in line for line in issued["refusals"])
