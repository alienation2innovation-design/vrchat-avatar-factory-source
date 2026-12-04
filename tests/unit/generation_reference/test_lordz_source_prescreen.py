import pytest

from factory.generation import lordz_source_prescreen as P


def test_all_four_views_must_meet_frozen_plate_match_limits():
    passing = {"front": 0.94, "left": 0.79, "back": 0.93, "right": 0.79}
    assert P.classify(passing)["verdict"] == "PRESCREEN_PASS"
    for view in P.VIEWS:
        failed = dict(passing, **{view: P.MIN_IOU[view] - 0.001})
        result = P.classify(failed)
        assert result["verdict"] == "PRESCREEN_FAIL"
        assert view in result["failed_views"]


def test_missing_view_fails_closed():
    with pytest.raises(P.PrescreenRefused, match="missing"):
        P.classify({"front": 1.0, "left": 1.0, "back": 1.0})


def test_report_binds_generation_and_plate_bytes():
    metrics = {"front": 0.94, "left": 0.79, "back": 0.93, "right": 0.79}
    plates = {view: {"path": f"{view}.png", "sha256": view[0] * 64}
              for view in P.VIEWS}
    report = P.report(
        metrics=metrics, avatar_id="lord-z", campaign_id="body",
        slot_id="a", task_id="task", glb_sha256="3" * 64,
        blueprint_plates=plates)
    assert report["verdict"] == "PRESCREEN_PASS"
    assert report["blueprint_plate_sha256s"] == {
        view: plates[view]["sha256"] for view in P.VIEWS}
