"""The plan: the original is in every row, and exactly one pair certifies."""

from __future__ import annotations

import pytest

from factory.visualqa import cameraplan, plan as P
from factory.visualqa.contracts import (
    BRIEF_REGION_ORDER,
    CameraMode,
    Comparability,
    Leg,
    PanelKind,
    PanelState,
    PoseId,
    RULING_POSES,
)


@pytest.fixture(scope="module")
def body():
    return P.build()


def test_the_plan_covers_every_region_and_every_pose(body):
    assert len(body["regions"]) == 13
    assert len(body["poses"]) == 6
    assert body["counts"]["rows"] == 13 * 6
    assert {r.value for r in BRIEF_REGION_ORDER} == set(body["regions"])


def test_the_plan_renders_nothing(body):
    """Z3 holds the lease. Every candidate panel is PENDING_RENDER, and
    that is by design rather than by omission."""
    assert "PENDING_RENDER by design" in body["renders_nothing"]
    states = {p["state"] for row in body["rows"] for p in row["panels"]
              if p["leg"] in (Leg.REJECTED.value, Leg.NEW.value)}
    assert states <= {PanelState.PENDING_RENDER.value,
                      PanelState.IMPOSSIBLE.value}
    assert PanelState.RENDERED.value not in states


def test_the_original_appears_in_every_row(body):
    """The failure this lane exists to prevent is the approved character
    quietly disappearing from the boards Gary is asked to judge."""
    for row in body["rows"]:
        legs = [p["leg_id"] for p in row["panels"]]
        assert "approved_master" in legs, (row["region"], row["pose"])


def test_the_original_carries_its_own_pose_in_a_ruling_row(body):
    for row in body["rows"]:
        panel = next(p for p in row["panels"]
                     if p["leg_id"] == "approved_master")
        assert panel["pose"] == PoseId.AS_AUTHORED.value
        if row["pose"] == PoseId.AS_AUTHORED.value:
            assert panel["pose_mismatch"] is False
        else:
            assert panel["pose_mismatch"] is True
            detail = panel["pose_mismatch_detail"]
            assert detail["row_pose"] == row["pose"]
            assert detail["abduction_from_vertical_deg"]["L"] == \
                pytest.approx(44.433)
            assert "armatures: 0" in detail["why_it_cannot_be_fixed"]


def test_no_pair_involving_the_original_is_ever_certifiable(body):
    for row in body["rows"]:
        for pair in row["pairs"]:
            if "approved_master" in pair["between"]:
                assert pair["certifiable"] is False
                assert pair["intended_comparability"] in (
                    Comparability.POSE_CONFOUNDED.value,
                    Comparability.NOT_COMPARABLE.value)


def test_the_confounded_pair_quotes_the_measured_off_axis_angle(body):
    row = next(r for r in body["rows"]
               if r["region"] == "shoulder" and r["pose"] == "t_pose")
    pair = next(p for p in row["pairs"]
                if set(p["between"]) == {"approved_master", "low_shoulder"})
    assert pair["intended_comparability"] == \
        Comparability.POSE_CONFOUNDED.value
    assert pair["also"] == Comparability.FRAMING_INVALID.value
    off = cameraplan.angle_between_deg(cameraplan.arm_axis("L"), (1, 0, 0))
    assert f"{off:.4f}" in pair["also_why"]
    assert len(pair["normalisation_options"]) == 3


def test_exactly_one_pair_per_ruling_row_is_certifiable(body):
    """REJECTED vs NEW, and nothing else. Four panels, six pairs, one
    comparison a human may draw a conclusion from."""
    for row in body["rows"]:
        certifiable = [p for p in row["pairs"] if p["certifiable"]]
        if row["pose"] == PoseId.AS_AUTHORED.value:
            assert certifiable == []
            continue
        if row["region"] == "wrist":
            # no recorded rejection, so there is no matched pair at all
            assert certifiable == []
            continue
        assert len(certifiable) == 1, (row["region"], row["pose"])
        assert set(certifiable[0]["between"]) == {
            next(p["leg_id"] for p in row["panels"]
                 if p["leg"] == Leg.REJECTED.value),
            "z3_candidates"}


def test_the_certifiable_pair_states_its_render_time_conditions(body):
    row = next(r for r in body["rows"]
               if r["region"] == "deltoid" and r["pose"] == "abduction_90")
    pair = next(p for p in row["pairs"] if p["certifiable"])
    conditions = " ".join(pair["conditional_on"])
    assert "transfer_verdict" in conditions
    assert "2.0 deg" in conditions
    assert "assert_unmoved" in conditions
    assert "SAME Blender session" in conditions


def test_the_new_leg_is_world_locked_onto_the_rejected_leg(body):
    row = next(r for r in body["rows"]
               if r["region"] == "shoulder" and r["pose"] == "t_pose")
    new = next(p for p in row["panels"] if p["leg"] == Leg.NEW.value)
    rejected = next(p for p in row["panels"] if p["leg"] == Leg.REJECTED.value)
    assert new["camera_mode"] == CameraMode.WORLD_LOCKED.value
    assert new["camera_locked_to"] == Leg.REJECTED.value
    assert rejected["camera_mode"] == CameraMode.SUBJECT_RESOLVED.value
    assert rejected["is_camera_anchor"] is True
    assert row["camera_anchor"] == Leg.REJECTED.value


def test_matched_panels_in_a_row_share_one_camera_recipe(body):
    """Identical camera, scale, framing — the brief, made checkable."""
    for row in body["rows"]:
        recipes = [p["camera_recipe"] for p in row["panels"]
                   if p["kind"] == PanelKind.MATCHED.value
                   and "camera_recipe" in p]
        if len(recipes) < 2:
            continue
        assert all(r == recipes[0] for r in recipes), row["region"]
        assert set(recipes[0]) == set(cameraplan.RECIPE_FIELDS)


def test_the_authority_panel_is_never_camera_matched(body):
    for row in body["rows"]:
        sheet = next(p for p in row["panels"]
                     if p["kind"] == PanelKind.AUTHORITY.value)
        assert sheet["camera_mode"] is None
        assert "camera_recipe" not in sheet
        assert sheet["pose"] is None


def test_the_wrist_row_refuses_a_substitute_rejected_panel(body):
    row = next(r for r in body["rows"]
               if r["region"] == "wrist" and r["pose"] == "t_pose")
    rejected = next(p for p in row["panels"] if p["leg"] == Leg.REJECTED.value)
    assert rejected["leg_id"] is None
    assert rejected["state"] == PanelState.IMPOSSIBLE.value
    assert "no rejected artefact" in rejected["why_not"]


def test_the_axilla_row_has_no_usable_view_and_says_why(body):
    row = next(r for r in body["rows"]
               if r["region"] == "axilla" and r["pose"] == "t_pose")
    assert row["view"] is None
    assert "diagnostic-only" in row["view_choice"]["no_primary_view_why"]
    assert any(s["view"] == "axilla_apose_l"
               for s in row["view_choice"]["secondary_views"])


def test_body_contaminated_views_are_never_chosen_as_primary(body):
    for row in body["rows"]:
        assert row["view"] not in cameraplan.BODY_CONTAMINATED_ALPHA
        assert row["view"] not in cameraplan.DIAGNOSTIC_ONLY_VIEWS


def test_a_skipped_view_is_listed_with_its_reason(body):
    row = next(r for r in body["rows"]
               if r["region"] == "forearm" and r["pose"] == "t_pose")
    skipped = {s["view"]: s["why"] for s in row["view_choice"]["secondary_views"]}
    assert "forearm_lateral_l" in skipped
    assert "UNIONED WITH THE BODY" in skipped["forearm_lateral_l"]


def test_every_gap_row_carries_its_gap(body):
    for row in body["rows"]:
        if row["region"] in ("axilla", "wrist", "thumb", "index", "middle",
                             "little"):
            assert row["reference_gap"] is not None, row["region"]
            assert row["reference_gap"]["id"]
        else:
            assert row["reference_gap"] is None, row["region"]


def test_the_render_jobs_name_only_what_still_has_to_be_rendered(body):
    jobs = P.render_jobs(body)
    assert jobs["job_count"] == 20  # 4 rigged artefacts x 5 ruling poses
    for job in jobs["jobs"].values():
        assert job["pose"] in {p.value for p in RULING_POSES}
        assert job["views"]
        assert job["leg"] in (Leg.REJECTED.value, Leg.NEW.value)
    assert "Z3 holds it" in jobs["lease"]


def test_the_render_jobs_carry_the_pinned_render_settings(body):
    jobs = P.render_jobs(body)
    settings = jobs["render_settings"]
    assert settings["engine"] == "CYCLES"
    assert settings["samples"] == 128
    assert settings["denoise"] is False
    assert settings["film_transparent"] is True
    assert settings["view_transform"] == "Standard"
    assert jobs["blender"] == "4.5.12 LTS"


def test_the_plan_is_deterministic(body):
    assert P.build()["plan_digest"] == body["plan_digest"]


def test_a_narrowed_plan_stays_internally_consistent():
    small = P.build(poses=(PoseId.T_POSE,), region_order=("shoulder",))
    assert small["counts"]["rows"] == 1
    assert small["plan_digest"] != P.build()["plan_digest"]
