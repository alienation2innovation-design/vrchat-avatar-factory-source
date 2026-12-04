"""The driver may not overwrite the producer's verdict with the exit code.

THE DEFECT THIS FILE EXISTS FOR
--------------------------------
`tools/lb_retopo.py` and `tools/lb_rig.py` wrote

    "stage_outcome": "PASS" if proc.returncode == 0 else "FAIL"

and neither had ever read the failure list the stage announces beside
it. On 2026-09-05 `g3_poses` announced FIVE clipping failures --
shoulder raise, elbow bend, hip flex, knee bend, neck turn -- exited 0,
and its driver recorded `stage_outcome: PASS`, `ok: true`.

Lane w1-instrument-guards then made the STAGE derive its own `ok` from
its failures. That did not close it: the producer now says `ok: false`
and the driver overwrote the verdict with its own.

An exit code says THE PROCESS DID NOT CRASH. It has never said the
measurements passed, and this repository already knows Blender exits 0
on an uncaught exception.

HOW THIS FILE IS BUILT
-----------------------
Almost every case here is a NEGATIVE fixture -- a record that WOULD have
fooled the old driver, asserted to no longer fool it. A positive test
passes just as happily against a driver that believes its own exit code,
which is precisely what shipped. The positive controls are here to prove
the repair did not simply turn everything red.
"""
from __future__ import annotations

import json

import pytest

from tools import lb_retopo, lb_rig

PASS, FAIL, UNMEASURED = "PASS", "FAIL", "UNMEASURED"


# ---------------------------------------------------------------------
# THE HISTORICAL RUN. This is the reason the lane exists.
# ---------------------------------------------------------------------
# Copied VERBATIM out of the announcement in
#   builds/_work/lord-beeruz/0.3.0-pc-rig/_logs/g3_poses.log
# which recorded `rc=0 seconds=11.2`. Measured 2026-09-08:
#   log sha256           b0084fb0aa05194210ed2ef2104f6354050d083a97e175
#                        0bf6e129177fc875a0
#   announcement sha256  790e6aa90101c1553c3f2d301c6cd60b895a86954c45c0
#                        71e3a9f471ebab7565 (481 bytes, between the
#                        markers, exclusive)
# It is inlined rather than read from that path because `builds/` is
# gitignored: a fixture that lives only there does not survive a commit,
# and this run must outlive the tree that produced it.
G3_POSES_SHEET = (
    "C:\\Projects\\vrchat-avatar-factory\\builds\\_work\\lord-beeruz"
    "\\0.3.0-pc-rig\\boards\\deformation\\deformation_sheet.png")

G3_POSES_20260905 = {
    "stage": "g3_poses",
    # ANNOUNCED AS A LITERAL, beside five failures. This is the exact
    # document `g3_poses.audit_announcement` now refuses to emit.
    "ok": True,
    "sheet": G3_POSES_SHEET,
    "poses": 15,
    "failures": [
        {"pose": "shoulder_raise", "clipping_above_rest_pct": 1.7},
        {"pose": "elbow_bend", "clipping_above_rest_pct": 1.525},
        {"pose": "hip_flex", "clipping_above_rest_pct": 3.675},
        {"pose": "knee_bend", "clipping_above_rest_pct": 5.775},
        {"pose": "neck_turn", "clipping_above_rest_pct": 1.35},
    ],
}

G3_POSES_RETURNCODE = 0

#: The five poses, by name. A count would go green on any five rows.
G3_POSES_FAILING = ("shoulder_raise", "elbow_bend", "hip_flex",
                    "knee_bend", "neck_turn")


def announce(payload) -> str:
    """A stage's stdout, in the shape the driver actually parses."""
    return ("Blender 4.5.12 LTS\nSaved: 'somewhere.png'\n"
            + lb_retopo.MARKER + json.dumps(payload) + lb_retopo.MARKER_END
            + "\nBlender quit\n")


BOTH_DRIVERS = pytest.mark.parametrize(
    "driver", [lb_retopo, lb_rig], ids=["lb_retopo", "lb_rig"])


# ---------------------------------------------------------------------
# THE FIXTURE THAT PROVES IT
# ---------------------------------------------------------------------

def test_the_historical_g3_poses_run_now_reads_fail():
    """rc=0, `ok: true`, five clipping failures. It was PASS. It is FAIL."""
    old = PASS if G3_POSES_RETURNCODE == 0 else FAIL   # what shipped
    assert old == PASS, "the shipped rule called this run PASS"

    verdict = lb_retopo.join_outcome(G3_POSES_RETURNCODE, G3_POSES_20260905)
    assert verdict["stage_outcome"] == FAIL


def test_the_historical_run_names_which_failures_decided_it():
    """`FAIL` alone is not the evidence. The record must say WHICH."""
    verdict = lb_retopo.join_outcome(G3_POSES_RETURNCODE, G3_POSES_20260905)
    decided = " ".join(verdict["stage_outcome_decided_by"])
    for pose in G3_POSES_FAILING:
        assert pose in decided, f"{pose} is not named in the verdict"
    assert len(verdict["announced_failures"]["failures"]) == 5


def test_the_historical_run_keeps_the_two_facts_separate():
    """A reader must be able to see that a stage exited 0 and failed."""
    verdict = lb_retopo.join_outcome(G3_POSES_RETURNCODE, G3_POSES_20260905)
    # the raw exit code, unchanged and still visible
    assert G3_POSES_RETURNCODE == 0
    # what the stage claimed about itself, recorded rather than replaced
    assert verdict["announced_ok"] is True
    # and the join, which disagrees with both of them
    assert verdict["stage_outcome"] == FAIL
    assert "stage_returncode" in verdict["stage_outcome_joined"]
    assert "announced.failures" in verdict["stage_outcome_joined"]


@BOTH_DRIVERS
def test_both_drivers_join_the_historical_run_identically(driver):
    """The defect was in both files, so the repair is in both."""
    assert driver.join_outcome(
        G3_POSES_RETURNCODE, G3_POSES_20260905)["stage_outcome"] == FAIL


def test_the_join_is_one_function_not_two_copies():
    """Two copies of a verdict is one verdict and one thing that looks
    like a verdict. `tools/lb_quest.py` borrows `lb_unity`'s guard for
    the same reason."""
    assert lb_rig.join_outcome is lb_retopo.join_outcome
    assert lb_rig.read_announcement is lb_retopo.read_announcement


# ---------------------------------------------------------------------
# NEGATIVE FIXTURES -- records that WOULD have fooled the old driver
# ---------------------------------------------------------------------

def test_returncode_zero_with_announced_failures_is_fail():
    verdict = lb_retopo.join_outcome(0, {"stage": "s", "ok": True,
                                         "failures": [{"pose": "x"}]})
    assert verdict["stage_outcome"] == FAIL
    assert verdict["announced_failures"] == {"failures": [{"pose": "x"}]}


def test_returncode_zero_with_a_producer_that_says_not_ok_is_fail():
    """The w1-instrument-guards repair, no longer overwritten.

    The producer derives `ok` from its failures now. A driver that reads
    only the exit code discards that and re-announces PASS.
    """
    verdict = lb_retopo.join_outcome(
        0, {"stage": "g3_poses", "ok": False,
            "failures": [{"pose": "knee_bend"}], "failure_count": 1})
    assert verdict["stage_outcome"] == FAIL
    assert verdict["announced_ok"] is False


@pytest.mark.parametrize("key,value", [
    ("failures", [{"pose": "hip_flex"}]),
    ("failing_joints", ["left_elbow"]),
    ("name_mismatches", ["Body.001"]),
    ("missing", ["left_thumb_distal"]),
    ("failure_count", 3),
])
def test_every_announced_failure_spelling_is_read(key, value):
    """`failures` is the spelling g3_poses uses. It is not the only one.

    `s3_limbs` announces `failing_joints`, `s10_review` announces
    `name_mismatches`, `g0_measure` announces `missing`. A key the
    driver did not look for is a failure it did not see.
    """
    verdict = lb_retopo.join_outcome(0, {"stage": "s", "ok": True,
                                         key: value})
    assert verdict["stage_outcome"] == FAIL, f"{key} was not read"
    assert key in verdict["announced_failures"]
    assert f"announced.{key}" in verdict["stage_outcome_joined"]


@pytest.mark.parametrize("key", [
    "normalised", "humanoid_valid", "feet_at_z0", "rest_is_identity",
    "comparison_matched",
])
def test_an_assertion_announced_false_is_fail(key):
    verdict = lb_retopo.join_outcome(0, {"stage": "s", "ok": True,
                                         key: False})
    assert verdict["stage_outcome"] == FAIL


@pytest.mark.parametrize("key", [
    "normalised", "humanoid_valid", "feet_at_z0", "rest_is_identity",
    "comparison_matched",
])
def test_an_assertion_announced_null_is_unmeasured_not_pass(key):
    """A stage saying it did not establish the thing is not a PASS."""
    verdict = lb_retopo.join_outcome(0, {"stage": "s", "ok": True,
                                         key: None})
    assert verdict["stage_outcome"] == UNMEASURED


def test_an_absent_payload_is_unmeasured_not_pass():
    payload, err = lb_retopo.read_announcement("Blender quit\n")
    assert payload is None and err
    verdict = lb_retopo.join_outcome(0, payload, err)
    assert verdict["stage_outcome"] == UNMEASURED
    assert verdict["stage_outcome"] != PASS
    assert verdict["announcement_error"] == err


def test_an_unparseable_payload_is_unmeasured_and_does_not_raise():
    """It used to raise out of `json.loads` AFTER Blender had run.

    A traceback is not a verdict, and it destroyed the record of a run
    that had already cost the capacity-1 lease.
    """
    stdout = (lb_retopo.MARKER + '{"stage": "s", "ok": tru'
              + lb_retopo.MARKER_END)
    payload, err = lb_retopo.read_announcement(stdout)
    assert payload is None
    assert "not valid JSON" in err
    assert lb_retopo.join_outcome(0, payload, err)["stage_outcome"] \
        == UNMEASURED


def test_an_unterminated_announcement_is_unmeasured():
    payload, err = lb_retopo.read_announcement(
        lb_retopo.MARKER + '{"stage": "s", "ok": true}')
    assert payload is None
    assert lb_retopo.MARKER_END in err
    assert lb_retopo.join_outcome(0, payload, err)["stage_outcome"] \
        == UNMEASURED


def test_a_payload_that_is_not_an_object_is_unmeasured():
    payload, err = lb_retopo.read_announcement(
        lb_retopo.MARKER + '["ok"]' + lb_retopo.MARKER_END)
    assert payload is None
    assert lb_retopo.join_outcome(0, payload, err)["stage_outcome"] \
        == UNMEASURED


def test_a_payload_that_claims_nothing_about_success_is_unmeasured():
    """A stage that announced only a file path announced no verdict."""
    verdict = lb_retopo.join_outcome(0, {"stage": "s9_board",
                                         "sheet": "board.png"})
    assert verdict["stage_outcome"] == UNMEASURED


def test_a_failure_list_spelling_holding_a_scalar_does_not_crash():
    """A driver that crashes while naming a failure has lost the failure.

    `_signal_state` calls any truthy value under a failure-list spelling
    a FAIL, which is right. But `failures: 5` -- a count filed under the
    list spelling -- would take `len()` and `list()` down with it.
    """
    verdict = lb_retopo.join_outcome(0, {"stage": "s", "ok": True,
                                         "failures": 5})
    assert verdict["stage_outcome"] == FAIL
    assert "5" in " ".join(verdict["stage_outcome_decided_by"])


def test_a_nonzero_returncode_with_a_clean_payload_is_still_fail():
    verdict = lb_retopo.join_outcome(
        17, {"stage": "s", "ok": True, "failures": []})
    assert verdict["stage_outcome"] == FAIL
    assert "stage_returncode 17 is non-zero" in \
        " ".join(verdict["stage_outcome_decided_by"])


def test_a_nonzero_returncode_with_no_payload_is_fail_not_unmeasured():
    """FAIL outranks UNMEASURED, the way a contradiction outranks an
    absence in `attest._verdict`. Something is actively wrong and
    reporting only the gap would understate it."""
    verdict = lb_retopo.join_outcome(1, None, "no announcement")
    assert verdict["stage_outcome"] == FAIL


def test_ok_true_beside_a_failure_never_survives_as_pass():
    """The exact shape of the shipped record: a literal True beside
    evidence to the contrary. `ok` must lose."""
    verdict = lb_retopo.join_outcome(
        0, {"stage": "s", "ok": True, "failing_joints": ["left_knee"],
            "failure_count": 1})
    assert verdict["announced_ok"] is True
    assert verdict["stage_outcome"] == FAIL


# ---------------------------------------------------------------------
# POSITIVE CONTROLS -- the repair must not simply turn everything red
# ---------------------------------------------------------------------

def test_a_clean_stage_still_reads_pass():
    verdict = lb_retopo.join_outcome(
        0, {"stage": "g3_poses", "ok": True, "poses": 15,
            "failures": [], "failure_count": 0})
    assert verdict["stage_outcome"] == PASS


def test_a_clean_stage_keeps_the_field_names_existing_readers_use():
    """`stage_returncode`, `stage_outcome` and `ok` keep their names.
    A repair that renames them breaks every reader to fix one."""
    verdict = lb_retopo.join_outcome(0, {"stage": "s", "ok": True})
    assert verdict["stage_outcome"] == PASS
    assert set(verdict) >= {"stage_outcome", "stage_outcome_joined",
                            "announced_ok", "announced_failures"}


@pytest.mark.parametrize("payload", [
    # THE SHIPPED, APPROVED RETOPOLOGY. Both UV stages announce a
    # non-zero count of overlapping face pairs at ~0.04% of covered
    # area. `pairs` is a MEASUREMENT: a verdict on it needs a threshold,
    # and a driver that invents one is authoring a gate it does not own.
    {"stage": "s7_uvprobe", "ok": True, "overlap_pct": 0.0435,
     "pairs": 77},
    {"stage": "s11_uvexperiment", "ok": True, "overlap_pct": 0.0484,
     "pairs": 66},
    # `zero_influence` is already gated, with an argued absolute limit
    # of 0, by `factory/motion/rigweights.py`. The driver records it and
    # does not re-adjudicate a gate that exists.
    {"stage": "g2_weights", "ok": True, "max_influences": 4,
     "normalised": True, "zero_influence": 0},
])
def test_a_measurement_is_recorded_but_never_joined(payload):
    verdict = lb_retopo.join_outcome(0, payload)
    assert verdict["stage_outcome"] == PASS
    for key, signal in verdict["announced_signals"].items():
        if signal["kind"] == "measurement":
            assert signal["joined"] is False
            assert f"announced.{key}" not in verdict["stage_outcome_joined"]


def test_a_measurement_is_still_visible_in_the_record():
    """Not joined is not the same as not recorded."""
    verdict = lb_retopo.join_outcome(
        0, {"stage": "s7_uvprobe", "ok": True, "pairs": 77})
    assert verdict["announced_signals"]["pairs"]["value"] == 77


def test_an_unrecognised_key_is_named_rather_than_ignored():
    """The defence against the NEXT spelling nobody looked for.

    A new announced key does not fail the stage -- that would break
    every good run the moment a stage adds a field -- but it is reported
    by name so a human can decide whether it should be joined.
    """
    verdict = lb_retopo.join_outcome(
        0, {"stage": "s", "ok": True, "clipping_violations": ["knee"]})
    assert verdict["stage_outcome"] == PASS
    assert verdict["announced_unrecognised_keys"] == ["clipping_violations"]


def test_a_known_inert_key_is_not_reported_as_unrecognised():
    verdict = lb_retopo.join_outcome(
        0, {"stage": "s3_limbs", "ok": True, "blend": "x.blend",
            "ok_is_derived_from": "failing_joints", "ok_means": "...",
            "failing_joints": []})
    assert verdict["announced_unrecognised_keys"] == []
    assert verdict["stage_outcome"] == PASS


# ---------------------------------------------------------------------
# THE CENSUS ITSELF
# ---------------------------------------------------------------------

def test_every_shipped_announcement_still_reads_the_same_but_g3_poses():
    """THE WHOLE CORPUS, replayed. 19 stage runs shipped in
    `0.2.0-pc-retopo` and `0.3.0-pc-rig`; every one exited 0, so the old
    rule called all 19 PASS. Exactly one is a lie.

    Inlined for the same reason as the g3_poses payload: `builds/` is
    gitignored and this evidence must survive a commit.
    """
    corpus = {
        "s0_proxy": {"ok": True},
        "s0b_faceprobe": {"ok": True},
        "s10_review": {"ok": True, "name_mismatches": []},
        "s11_uvexperiment": {"ok": True, "best_utilisation": "a",
                             "overlap_pct": 0.0484, "pairs": 66},
        "s1_scaffold": {"ok": True, "triangles": 52004},
        "s2_face": {"ok": True, "triangles_total": 58514,
                    "shell_boundary_edges": 0},
        "s3_limbs": {"ok": True, "triangles_total": 58514,
                     "failing_joints": []},
        "s4_uvbake": {"ok": True},
        "s5_finalize": {"ok": True, "triangles": 58514,
                        "feet_at_z0": True},
        "s7_uvprobe": {"ok": True, "overlap_pct": 0.0435, "pairs": 77},
        "s8_qa": {"ok": True, "label": "FINAL", "triangles": 58514,
                  "src_to_retopo_p95_mm": 4.0905,
                  "retopo_to_src_p95_mm": 2.7937,
                  "silhouette_iou_front": 0.98913},
        "s9_board": {"ok": True, "label": "FINAL_DETAIL"},
        "g0_measure": {"ok": True, "joints": 42, "missing": []},
        "g1_armature": {"ok": True, "bones": 59},
        "g2_weights": {"ok": True, "max_influences": 4,
                       "normalised": True, "zero_influence": 0},
        "g3_poses": G3_POSES_20260905,
        "g4_qa": {"ok": True, "humanoid_valid": True,
                  "symmetry_worst_mm": 0.0, "normalised": True},
        "g5_finalize": {"ok": True, "bones": 59, "rest_is_identity": True},
        "g8_boneboard": {"ok": True},
    }
    assert len(corpus) == 19
    outcomes = {stage: lb_retopo.join_outcome(0, dict(payload,
                                                      stage=stage))
                ["stage_outcome"]
                for stage, payload in corpus.items()}
    flipped = sorted(s for s, o in outcomes.items() if o != PASS)
    assert flipped == ["g3_poses"], (
        f"the repair changed the verdict of {flipped}; every stage but "
        f"g3_poses announced a clean run and must still read PASS")
    assert outcomes["g3_poses"] == FAIL


def test_the_census_declares_a_kind_and_a_producer_for_every_spelling():
    for key, entry in lb_retopo.ANNOUNCED_SIGNALS.items():
        kind, joined, producers = entry
        assert kind in {"verdict", "failure_list", "failure_count",
                        "assertion", "measurement"}, key
        assert isinstance(joined, bool), key
        assert producers, f"{key} names no producer"
        # a measurement is never joined, and nothing else is exempt
        assert joined is (kind != "measurement"), key


def test_a_censused_signal_is_recorded_even_when_the_stage_passes():
    """The census is a record, not only a trigger."""
    verdict = lb_retopo.join_outcome(
        0, {"stage": "g4_qa", "ok": True, "humanoid_valid": True,
            "normalised": True, "symmetry_worst_mm": 0.0})
    assert set(verdict["announced_signals"]) == {
        "ok", "humanoid_valid", "normalised", "symmetry_worst_mm"}
