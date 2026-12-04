"""The whole-run arm summary is authority for the whole-run arm facts; a per-pose report never is.

`record_not_live`. `certify.load_facts` merged sweep reports in FILE order. `arm_sweep.run` writes one report per pose plus `arm.sweep_summary`; each per-pose report
carries an `arms` block computed from ITS OWN samples under the same key names, and `wrist_rotate.json` sorts after `arm_sweep_summary.json`, so the last pose's
`arms` overwrote the whole-run extrema: sweep_mirror_worst_mm 14.96346 (FAIL) became 1.8684 (PASS) and worst_backward_elbow_deg 125.56547 became 15.71951.

The fixtures are generated with the real `sweep.analyse_arm_sweep`, so a consistent run is consistent by construction and every negative differs from it in exactly one
way. Nothing here takes a maximum across reports: the summary is accepted only when it IS the recomputation from its own run's per-pose samples, and otherwise the
aggregates are withheld (the gates then read UNMEASURED), never reduced to a single pose and never taken from a stale or partial run.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import certify
from factory.motion import sweep as sweep_mod

pytestmark = pytest.mark.record_not_live

EYE, CROWN = 1.6127, 1.7414
GEN = "59bfdd5f12a9"


def sample(pose, side, x, mirror_dy=0.0, sign=1, bend=20.0, intact=True):
    return {"pose": pose, "side": side, "wrist": [x, mirror_dy, 1.4], "elbow_bend_deg": bend, "elbow_bend_sign": sign, "twist_fraction": 0.0, "chain_intact": intact}


def pair(pose, mirror_mm=0.0, **kw):
    """A Left+Right sample pair whose wrists mirror to `mirror_mm` (the right wrist is offset along the mirrored axis)."""
    return [sample(pose, "Left", 0.5, **kw), sample(pose, "Right", -0.5 + mirror_mm / 1000.0, **kw)]


def per_pose_report(name, samples, gen=GEN, strip=()):
    arms = sweep_mod.analyse_arm_sweep(samples, 0, EYE, CROWN)
    arms["chain_mm"] = 494.5                                   # a rest-style fact a per-pose report may also carry
    for key in strip:
        arms.pop(key, None)
    return {"sweep": name, "generation": gen, "samples": samples, "facts": {"arms": arms}}


def summary_report(reports, gen=GEN, override=None):
    every = [s for r in reports for s in r["samples"]]
    arms = sweep_mod.analyse_arm_sweep(every, 0, EYE, CROWN)
    arms.update({"mirroring": {"mirror_axis_index": 0}, "eye_height_m": EYE, "crown_m": CROWN, "chain_mm": 494.5})
    arms.update(override or {})
    return {"sweep": certify.SUMMARY_SWEEP, "generation": gen, "samples": every, "facts": {"arms": arms}}


def write_run(directory: Path, reports, summary=None, extra=None):
    """Files named like the real run: arm_*.json, arm_sweep_summary.json, wrist_*.json (the summary sorts BEFORE the last pose)."""
    directory.mkdir(parents=True, exist_ok=True)
    names = {"arm.rest": "arm_rest.json", "arm.tpose": "arm_tpose.json", "arm.forward": "arm_forward.json", "wrist.rotate": "wrist_rotate.json", "arm.a": "arm_a.json"}
    for r in reports:
        (directory / names.get(r["sweep"], r["sweep"].replace(".", "_") + ".json")).write_text(json.dumps(r), encoding="utf-8")
    if summary is not None:
        (directory / "arm_sweep_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    for name, body in (extra or {}).items():
        (directory / name).write_text(json.dumps(body), encoding="utf-8")
    return directory


def standard_reports(mid_mirror=10.0, last_mirror=1.0):
    return [per_pose_report("arm.rest", pair("arm.rest", 0.0)),
            per_pose_report("arm.forward", pair("arm.forward", mid_mirror, sign=-1, bend=30.0)),
            per_pose_report("wrist.rotate", pair("wrist.rotate", last_mirror))]


def facts_for(tmp_path, *dirs):
    return certify.load_facts(tmp_path, "av", list(dirs))


def arms_of(facts):
    return facts["arms"]


# ------------------------------------------------------------------ the headline: the summary is not overwritten by the last pose
def test_the_whole_run_extrema_survive_the_last_pose_that_sorts_after_the_summary(tmp_path):
    reports = standard_reports(mid_mirror=10.0, last_mirror=1.0)
    d = write_run(tmp_path / "run", reports, summary_report(reports))
    arms = arms_of(facts_for(tmp_path, d))
    assert arms["sweep_mirror_worst_mm"] == pytest.approx(10.0, abs=1e-3), "the 10 mm pose is the run's worst; the last pose's 1 mm must not replace it"
    assert arms["worst_backward_elbow_deg"] == 30.0 and arms["backward_elbow_poses"] == ["arm.forward:Left", "arm.forward:Right"]
    assert arms["sample_count"] == 6 and arms["poses_measured"] == ["arm.forward", "arm.rest", "wrist.rotate"]
    assert "arm_sweep_aggregate" not in (facts_for(tmp_path, d).get("provenance") or {})


def test_the_old_reader_order_really_would_have_overwritten_it():
    """Guards the fixture: a last-wins merge of these files in name order reads the LAST pose's value, which is the defect."""
    reports = standard_reports(10.0, 1.0)
    last = reports[-1]["facts"]["arms"]["sweep_mirror_worst_mm"]
    assert last == pytest.approx(1.0, abs=1e-3) and summary_report(reports)["facts"]["arms"]["sweep_mirror_worst_mm"] == pytest.approx(10.0, abs=1e-3)


def test_unrelated_per_pose_and_other_section_facts_still_merge(tmp_path):
    reports = standard_reports()
    hand = {"sweep": "hand.curl", "generation": GEN, "facts": {"hands": {"curl_hysteresis_mm": 0.4}}}
    d = write_run(tmp_path / "run", reports, summary_report(reports), extra={"hand_curl.json": hand})
    facts = facts_for(tmp_path, d)
    assert facts["hands"]["curl_hysteresis_mm"] == 0.4 and facts["arms"]["chain_mm"] == 494.5


# ------------------------------------------------------------------ fail closed: each negative differs from the consistent run in one way
def withheld(facts):
    block = (facts.get("provenance") or {}).get("arm_sweep_aggregate")
    assert block and all(key not in facts.get("arms", {}) for key in certify.ARM_SWEEP_AGGREGATE_KEYS), facts.get("arms")
    return block["why"]


def test_a_newer_run_with_per_pose_reports_and_no_summary_withholds_instead_of_reinstating_the_old_summary(tmp_path):
    """QA control 1: old run (pose 1 mm + summary 1 mm), newer run (pose 10 mm, no summary). Directory precedence, not name-map insertion order."""
    old = write_run(tmp_path / "old", [per_pose_report("arm.a", pair("arm.a", 1.0))], summary_report([per_pose_report("arm.a", pair("arm.a", 1.0))]))
    new = write_run(tmp_path / "new", [per_pose_report("arm.a", pair("arm.a", 10.0))])
    why = withheld(facts_for(tmp_path, old, new))
    assert "no arm.sweep_summary" in why or "another run" in why


def test_with_the_precedence_reversed_the_newer_directory_is_the_one_that_wins(tmp_path):
    old = write_run(tmp_path / "old", [per_pose_report("arm.a", pair("arm.a", 10.0))])
    new_reports = [per_pose_report("arm.a", pair("arm.a", 1.0))]
    new = write_run(tmp_path / "new", new_reports, summary_report(new_reports))
    arms = arms_of(facts_for(tmp_path, old, new))
    assert arms["sweep_mirror_worst_mm"] == pytest.approx(1.0, abs=1e-3), "a later actual run that legitimately repairs the maximum REPLACES the older run's"


def test_a_per_pose_report_without_its_samples_or_coverage_fails_closed(tmp_path):
    """QA control 2: the bad pose (10 mm) has no sample_count/samples, so the run's coverage cannot be shown; the summary alone is not trusted."""
    good = [per_pose_report("arm.rest", pair("arm.rest", 0.0))]
    bad = per_pose_report("arm.forward", pair("arm.forward", 10.0), strip=("sample_count", "poses_measured"))
    bad.pop("samples")
    d = write_run(tmp_path / "run", good + [bad], summary_report(good))
    assert "carries no samples" in withheld(facts_for(tmp_path, d))


def test_a_per_pose_sample_the_summary_does_not_contain_fails_closed(tmp_path):
    good = [per_pose_report("arm.rest", pair("arm.rest", 0.0))]
    extra = per_pose_report("wrist.rotate", pair("wrist.rotate", 10.0))
    d = write_run(tmp_path / "run", good + [extra], summary_report(good))
    assert "not exactly the union" in withheld(facts_for(tmp_path, d))


def test_a_per_pose_chain_break_the_summary_misses_fails_closed(tmp_path):
    """QA control 3: per-pose chain_breaks 1 vs summary 0."""
    broken = per_pose_report("arm.rest", pair("arm.rest", 0.0, intact=False))
    clean_summary = summary_report([per_pose_report("arm.rest", pair("arm.rest", 0.0))])
    d = write_run(tmp_path / "run", [broken], clean_summary)
    assert "not exactly the union" in withheld(facts_for(tmp_path, d))


def test_a_summary_whose_aggregates_disagree_with_its_own_samples_is_withheld_not_trusted(tmp_path):
    reports = standard_reports(mid_mirror=10.0)
    for lie, value in (("sweep_mirror_worst_mm", 1.0), ("worst_backward_elbow_deg", 0.0), ("chain_breaks", 7), ("sample_count", 5)):
        d = write_run(tmp_path / ("lie-" + lie), reports, summary_report(reports, override={lie: value}))
        assert "disagree with a recomputation" in withheld(facts_for(tmp_path, d)), lie
    d = write_run(tmp_path / "lie-poses", reports, summary_report(reports, override={"poses_measured": ["arm.rest"]}))
    assert "disagree with a recomputation" in withheld(facts_for(tmp_path, d))


def test_per_pose_reports_without_any_summary_do_not_stand_in_for_the_run(tmp_path):
    d = write_run(tmp_path / "run", standard_reports())
    why = withheld(facts_for(tmp_path, d))
    assert "no arm.sweep_summary" in why


def test_a_run_whose_reports_carry_mixed_generations_is_withheld(tmp_path):
    reports = standard_reports()
    reports[1]["generation"] = "000000000000"
    d = write_run(tmp_path / "run", reports, summary_report(reports))
    assert "more than one generation" in withheld(facts_for(tmp_path, d))


def test_a_stale_summary_cannot_mask_a_fresh_pose_from_a_newer_run(tmp_path):
    """The old run is complete; a newer run re-measured ONE pose and nothing else. The old summary describes poses the newer run superseded."""
    old_reports = standard_reports(mid_mirror=1.0, last_mirror=1.0)
    old = write_run(tmp_path / "old", old_reports, summary_report(old_reports))
    new = write_run(tmp_path / "new", [per_pose_report("arm.forward", pair("arm.forward", 10.0))])
    why = withheld(facts_for(tmp_path, old, new))
    assert why, "the old summary must not read PASS over the fresh 10 mm pose"


def test_a_summary_with_no_samples_or_no_mirror_axis_cannot_be_recomputed(tmp_path):
    reports = standard_reports()
    s = summary_report(reports)
    s.pop("samples")
    assert "no samples" in withheld(facts_for(tmp_path, write_run(tmp_path / "a", reports, s)))
    s = summary_report(reports)
    s["facts"]["arms"].pop("mirroring")
    assert "no mirror axis" in withheld(facts_for(tmp_path, write_run(tmp_path / "b", reports, s)))


# ------------------------------------------------------------------ the Unity reference-subject precedence and the constant itself
def _unity_run(tmp_path, name, unity_value, override=None):
    reports = standard_reports()
    run = write_run(tmp_path / ("run-" + name), reports, summary_report(reports, override=override))
    unity = {"arms": {name: unity_value}, "provenance": {"rigpose": {"facts": {name: {"subject": "reference"}}}}}
    (run / "facts.json").write_text(json.dumps(unity), encoding="utf-8")
    return facts_for(tmp_path, run)


def test_the_unity_reference_subject_still_wins_over_a_non_aggregate_sweep_reading(tmp_path):
    from factory.motion import rigpose_facts as rp
    name = next(n for n in sorted(rp.GATED_FACTS) if n not in certify.ARM_SWEEP_AGGREGATE_KEYS)
    facts = _unity_run(tmp_path, name, 0.0, override={name: 57.97})
    assert facts["arms"][name] == 0.0 and facts["provenance"]["rest_subject_conflicts"][name] == {"sweep_reading": 57.97, "unity_reference": 0.0}
    assert facts["arms"]["sweep_mirror_worst_mm"] == pytest.approx(10.0, abs=1e-3)


def test_the_unity_reference_subject_also_wins_over_the_bind_reading_of_an_aggregate_key(tmp_path):
    """`rest_twist_consumed_fraction` is BOTH a Unity-gated fact and a sweep aggregate: the (consistent) summary reading is displaced and recorded."""
    facts = _unity_run(tmp_path, "rest_twist_consumed_fraction", 0.5)
    assert facts["arms"]["rest_twist_consumed_fraction"] == 0.5
    assert facts["provenance"]["rest_subject_conflicts"]["rest_twist_consumed_fraction"] == {"sweep_reading": 0.0, "unity_reference": 0.5}
    assert "arm_sweep_aggregate" not in facts["provenance"]


def test_the_aggregate_key_list_covers_every_fact_analyse_arm_sweep_derives_from_the_sample_set():
    rich = []
    for pose in ("arm.rest", "arm.tpose", "arm.forward", "arm.lateral", "arm.overhead", "arm.cross_body", "arm.elbow_135"):
        for side, x in (("Left", 0.5), ("Right", -0.5)):
            rich.append({"pose": pose, "side": side, "wrist": [x, 0.0, 1.4], "elbow_bend_deg": 5.0, "elbow_bend_sign": -1, "twist_fraction": 0.2, "chain_intact": False,
                         "worst_edge_stretch": 1.2, "worst_displacement_mm": 3.0, "shoulder": [x, 0.0, 1.5], "digit_tip": [x, 0.0, 1.3]})
    emitted = set(sweep_mod.analyse_arm_sweep(rich, 0, EYE, CROWN))
    assert emitted <= set(certify.ARM_SWEEP_AGGREGATE_KEYS), emitted - set(certify.ARM_SWEEP_AGGREGATE_KEYS)


# ------------------------------------------------------------------ the real archived runs (read-only), when the main checkout is present
MAIN = Path("C:/Projects/vrchat-avatar-factory")
RUNS = MAIN / "builds/_avatar/lord-z-arm-v4-face-finish/motion/evidence/Windows/runs"


@pytest.mark.skipif(not (RUNS / "face-finish-publish-windows-20261001T0550").is_dir(), reason="the archived completed runs are not on this machine")
def test_the_completed_runs_read_their_whole_run_values_not_the_last_pose():
    got = {}
    for run in ("face-finish-publish-windows-20261001T0550", "face-finish-hinge-bound-20261001T0658"):
        arms = certify.load_facts(MAIN, "lord-z-arm-v4-face-finish", [RUNS / run])["arms"]
        got[run] = (arms["sweep_mirror_worst_mm"], arms["worst_backward_elbow_deg"], arms["sample_count"], arms["rest_twist_consumed_fraction"])
    assert got["face-finish-publish-windows-20261001T0550"] == (14.96346, 125.56547, 32, 0.0)
    assert got["face-finish-hinge-bound-20261001T0658"] == (33.45592, 0.01978, 32, 0.0)
