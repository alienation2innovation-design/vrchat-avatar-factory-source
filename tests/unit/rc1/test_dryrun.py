"""The dry run is the mission's hard gate: does the engine know WHY
our old heads were bad, and does it blame the right region?

A comparator that only says "overall similarity is low" is worse than
none, because it invites correction of the wrong thing. These tests
are what stands between that and autonomous correction.
"""

from __future__ import annotations

import numpy as np
import pytest

from factory.rc1 import ablations as ab
from factory.rc1 import contracts as C
from factory.rc1 import dryrun as D


@pytest.fixture(scope="module")
def baseline():
    from builder.v2 import beeruz_assembly, feline_head2
    return beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)


@pytest.fixture(scope="module")
def synthetic(baseline):
    return D.run_synthetic(baseline)


# ---------------------------------------------------------------------
# THE GATE
# ---------------------------------------------------------------------


def test_the_dry_run_passes(synthetic):
    report = D.dry_run_report(synthetic)
    assert report["passed"], report["reasons_for_failure"]


def test_an_unchanged_rebuild_measures_as_exactly_identical(synthetic):
    """The control. Without it, any 'failure' downstream could be
    measurement noise rather than a defect."""
    assert synthetic["control_unchanged_rebuild_max_error"] == 0.0


@pytest.mark.parametrize("defect", sorted(ab.ABLATIONS))
def test_every_defect_is_attributed_to_its_own_region(synthetic,
                                                      defect):
    result = synthetic["results"][defect]
    assert result["caught"], (
        f"{defect} ({result['reproduces']}) was never blamed on "
        f"{result['expected_region']}; blames were "
        f"{result['misattributed']}")


@pytest.mark.parametrize("defect", sorted(ab.ABLATIONS))
def test_the_blamed_region_leads_by_a_real_margin(synthetic, defect):
    """Being first by a hair is not attribution."""
    result = synthetic["results"][defect]
    assert result["margin_ok"], (
        f"{defect} led by only {result['best_margin']:.2f}x, below "
        f"the {D.MIN_ATTRIBUTION_MARGIN}x floor")


def test_the_ears_never_take_the_blame_for_someone_elses_defect(
        synthetic):
    """The mission names this explicitly. The ears are much the
    largest region and would be the default culprit if the per-region
    normalisation were wrong."""
    assert synthetic["ears_falsely_blamed"] == []


def test_the_missing_chin_is_blamed_on_the_chin(synthetic):
    assert "chin" == synthetic["results"]["NO_CHIN"]["expected_region"]
    assert synthetic["results"]["NO_CHIN"]["caught"]


def test_the_pig_muzzle_is_blamed_on_the_muzzle_neighbourhood(
        synthetic):
    result = synthetic["results"]["PIG_MUZZLE"]
    assert result["caught"]
    # muzzle, whisker pads, mouth and nose are contiguous; any
    # misattribution must stay inside that neighbourhood
    for entry in result["misattributed"]:
        assert entry["verdict"] == "adjacent region", entry


def test_tiny_eyes_are_blamed_on_the_eyes_and_not_the_jaw(synthetic):
    result = synthetic["results"]["TINY_EYES"]
    assert result["caught"]
    blamed = {e["blamed"] for e in result["misattributed"]}
    assert C.Region.JAW.value not in blamed


def test_a_single_region_defect_does_not_fail_everything(synthetic):
    """If changing one region produced widespread failures the metrics
    would be useless for aiming a correction."""
    for name, result in synthetic["results"].items():
        unrelated = [e for e in result["misattributed"]
                     if e["verdict"] == "unrelated region"]
        assert len(unrelated) <= 1, (name, unrelated)


# ---------------------------------------------------------------------
# The ablations themselves
# ---------------------------------------------------------------------


def test_an_ablation_does_not_mutate_the_avatar(baseline):
    """A control specimen may not contaminate the champion."""
    before = [tuple(v) for v in baseline["verts"]]
    ab.apply_ablation(baseline, "NO_CHIN")
    assert [tuple(v) for v in baseline["verts"]] == before


def test_an_ablation_changes_only_its_own_region(baseline):
    groups = ab.region_indices(baseline)
    original = np.asarray(baseline["verts"], dtype=np.float64)
    mutated = ab.apply_ablation(baseline, "WRONG_EARS")
    moved = np.flatnonzero(
        np.abs(mutated - original).max(axis=1) > 1e-12)
    assert set(moved.tolist()) <= set(groups[C.Region.EARS])


def test_ablations_are_deterministic(baseline):
    first = ab.apply_ablation(baseline, "BIG_CRANIUM")
    second = ab.apply_ablation(baseline, "BIG_CRANIUM")
    assert np.array_equal(first, second)


def test_strength_scales_the_defect(baseline):
    original = np.asarray(baseline["verts"], dtype=np.float64)
    weak = ab.apply_ablation(baseline, "NO_CHIN", strength=0.5)
    strong = ab.apply_ablation(baseline, "NO_CHIN", strength=1.0)
    assert (np.abs(strong - original).max()
            > np.abs(weak - original).max())


def test_an_unknown_ablation_is_refused(baseline):
    with pytest.raises(ab.AblationError, match="unknown"):
        ab.apply_ablation(baseline, "MAKE_IT_BETTER")


def test_a_nonsense_strength_is_refused(baseline):
    for bad in (0.0, -1.0, 99.0):
        with pytest.raises(ab.AblationError):
            ab.apply_ablation(baseline, "NO_CHIN", strength=bad)


def test_every_ablation_names_what_it_reproduces():
    for name in ab.ABLATIONS:
        assert ab.describes(name)
        assert isinstance(ab.expected_region(name), C.Region)
        assert name in ab.NEIGHBOURS


def test_the_ablations_cover_every_recorded_rejection_reason():
    """The recorded verdicts name a capsule rear, a blunt muzzle, no
    chin, slit eyes, blocky ears and a cylindrical neck transition."""
    blamed = {ab.expected_region(n).value for n in ab.ABLATIONS}
    assert {"chin", "eyes", "ears", "cranium"} <= blamed


# ---------------------------------------------------------------------
# Determinism of the run
# ---------------------------------------------------------------------


def test_the_synthetic_run_is_deterministic(baseline):
    first = D.run_synthetic(baseline, names=["WRONG_EARS"])
    second = D.run_synthetic(baseline, names=["WRONG_EARS"])
    assert C.digest(first) == C.digest(second)


def test_the_report_digest_excludes_itself(synthetic):
    report = D.dry_run_report(synthetic)
    assert report["digest"] == C.digest(
        {k: v for k, v in report.items() if k != "digest"})


def test_masks_are_rasterised_in_one_shared_frame(baseline):
    """Two masks compared in different frames measure framing, not
    shape."""
    geometry = D.head_geometry(baseline)
    verts = np.asarray(baseline["verts"], dtype=np.float64)
    mutated = ab.apply_ablation(baseline, "BIG_CRANIUM")
    champion = D.render(geometry, verts, "front")
    candidate = D.render(geometry, mutated, "front")
    assert champion["mask"].shape == candidate["mask"].shape


# ---------------------------------------------------------------------
# The historical corpus
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def historical():
    from builder.v2 import (beeruz_assembly, feline_head, feline_head2,
                            head_presets)
    from factory.rc1 import targets as T

    corrected = dict(feline_head.PARAMS)
    corrected.update(head_presets.SHARED_CORRECTION)
    corpus = {
        "lb2-1.0.0": beeruz_assembly.build_beeruz_avatar(
            head_module=feline_head, with_weights=False),
        "lb2r1-1.1.0": beeruz_assembly.build_beeruz_avatar(
            head_module=feline_head, head_params=corrected,
            with_weights=False),
        "lb2r1-a": beeruz_assembly.build_beeruz_avatar(
            head_module=feline_head,
            head_params=head_presets.resolve(
                "lb2r1_a_balanced_sphynx"), with_weights=False),
        "lb2r2-baseline": beeruz_assembly.build_beeruz_avatar(
            head_module=feline_head2, with_weights=False),
    }
    return D.run_historical(corpus, T.build_target_spec())


def test_the_current_baseline_ranks_best_of_the_corpus(historical):
    assert historical["ranking"][0] == "lb2r2-baseline"


def test_every_rejected_head_scores_worse_than_the_baseline(
        historical):
    baseline = historical["heads"]["lb2r2-baseline"][
        "total_band_error"]
    for label, row in historical["heads"].items():
        if label == "lb2r2-baseline":
            continue
        assert row["total_band_error"] > baseline * 3.0, label


def test_the_capsule_head_fails_on_its_recorded_faults(historical):
    outside = set(historical["heads"]["lb2-1.0.0"]["outside_band"])
    assert "rear_front_ratio" in outside      # bulbous rear capsule
    assert "eye_slant_deg" in outside         # face pasted on


def test_the_corrected_heads_still_fail_on_their_recorded_faults(
        historical):
    for label in ("lb2r1-1.1.0", "lb2r1-a"):
        outside = set(historical["heads"][label]["outside_band"])
        assert "muzzle_width_mm" in outside    # blunt muzzle
        assert "eye_slant_deg" in outside      # slit eyes


def test_the_baseline_is_still_not_declared_good(historical):
    """It is the best of a bad corpus. It has not been approved."""
    assert historical["heads"]["lb2r2-baseline"]["outside_band"]


# ---------------------------------------------------------------------
# What a PASS does and does not mean
# ---------------------------------------------------------------------


def test_the_report_says_a_pass_is_not_an_approval(synthetic):
    report = D.dry_run_report(synthetic)
    assert "approval" in report["meaning"].lower()


def test_a_missed_defect_fails_the_gate_with_a_reason():
    broken = {
        "control_unchanged_rebuild_max_error": 0.0,
        "results": {"NO_CHIN": {"caught": False, "margin_ok": False,
                                "best_margin": 0.0,
                                "ears_falsely_blamed": []}},
        "caught": [], "missed": ["NO_CHIN"], "margin_ok": [],
        "ears_falsely_blamed": [], "worst_margin": 0.0,
        "passed": False,
    }
    report = D.dry_run_report(broken)
    assert report["passed"] is False
    assert any("NO_CHIN" in reason
               for reason in report["reasons_for_failure"])


def test_a_weak_margin_fails_the_gate():
    weak = {
        "control_unchanged_rebuild_max_error": 0.0,
        "results": {"NO_CHIN": {"caught": True, "margin_ok": False,
                                "best_margin": 1.01,
                                "ears_falsely_blamed": []}},
        "caught": ["NO_CHIN"], "missed": [], "margin_ok": [],
        "ears_falsely_blamed": [], "worst_margin": 1.01,
        "passed": False,
    }
    report = D.dry_run_report(weak)
    assert report["passed"] is False
    assert any("hair" in reason
               for reason in report["reasons_for_failure"])


def test_a_noisy_control_fails_the_gate():
    noisy = {
        "control_unchanged_rebuild_max_error": 0.004,
        "results": {}, "caught": [], "missed": [], "margin_ok": [],
        "ears_falsely_blamed": [], "worst_margin": 0.0,
        "passed": False,
    }
    report = D.dry_run_report(noisy)
    assert report["passed"] is False
    assert any("noise" in reason
               for reason in report["reasons_for_failure"])


def test_false_ear_blame_fails_the_gate():
    blamed = {
        "control_unchanged_rebuild_max_error": 0.0,
        "results": {"NO_CHIN": {"caught": True, "margin_ok": True,
                                "best_margin": 5.0,
                                "ears_falsely_blamed": ["front/depth"]}},
        "caught": ["NO_CHIN"], "missed": [], "margin_ok": ["NO_CHIN"],
        "ears_falsely_blamed": ["NO_CHIN"], "worst_margin": 5.0,
        "passed": False,
    }
    report = D.dry_run_report(blamed)
    assert report["passed"] is False
    assert any("ears" in reason
               for reason in report["reasons_for_failure"])


# ---------------------------------------------------------------------
# Speed — the fast loop has to actually be fast
# ---------------------------------------------------------------------


def test_the_fast_loop_raster_is_small_enough_to_iterate_on():
    assert D.FAST_SIZE <= 512


def test_one_defect_sweep_is_seconds_not_minutes(baseline):
    import time
    start = time.time()
    D.run_synthetic(baseline, names=["WRONG_EARS"])
    assert time.time() - start < 60.0
