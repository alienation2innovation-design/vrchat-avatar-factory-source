import pytest

from factory.supervisor import region_job


SHA = "a" * 64


def test_torso_is_the_only_registered_job_and_unknown_regions_fail_closed():
    assert region_job.implementation("torso-back-pelvis") == "factory.supervisor.torso_job"
    with pytest.raises(RuntimeError, match="no region job implementation"):
        region_job.implementation("hands")


def test_torso_has_no_incoming_shared_ring_dependency():
    assert region_job.shared_ring_problems({"shared_rings": {}}) == []
    region_job.require_shared_rings({"shared_rings": {}})


def test_dependent_region_refuses_unfrozen_or_unhashed_shared_ring():
    bad = {"shared_rings": {"upper-girdle": {"status": "PENDING", "owner_region": "torso-back-pelvis"}}}
    problems = region_job.shared_ring_problems(bad)
    assert any("need FROZEN_PIN" in p for p in problems)
    assert any("owner_candidate_sha256" in p for p in problems)
    assert any("vertices_sha256" in p for p in problems)
    with pytest.raises(RuntimeError, match="dependent region writer refused"):
        region_job.require_shared_rings(bad)


def test_frozen_shared_ring_passes():
    params = {"shared_rings": {"upper-girdle": {
        "status": "FROZEN_PIN", "owner_region": "torso-back-pelvis",
        "owner_candidate_sha256": SHA, "vertices_sha256": "b" * 64}}}
    assert region_job.shared_ring_problems(params) == []


def test_review_panel_explains_partial_region_without_chat_context():
    panel = region_job.what_you_are_looking_at(
        "torso-back-pelvis", missing=["head", "arms", "legs"],
        authored_zones=["skin under shorts"])
    assert panel["region"] == "torso-back-pelvis"
    assert set(panel["rows"]) == {"source", "candidate_geometry", "candidate_with_bake"}
    assert "Grey" in panel["grey_or_undefined"]
    assert "Red" in panel["red_silhouette"]
    assert panel["deliberately_missing"] == ["head", "arms", "legs"]
