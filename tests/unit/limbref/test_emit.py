"""The committed JSON contracts must still match their generator.

A contract that has drifted from the module that produces it is a
contract nobody is maintaining, and the drift is invisible in review
because both sides look plausible. `emit --check` is the whole test.

Also asserted here: the render recipe is a SPECIFICATION. This lane
held no Blender lease, so the recipe must be complete enough for Z2 to
run without asking anybody anything, and must not itself run
anything.
"""

from __future__ import annotations

import json

from factory.limbref import emit
from factory.limbref import renderrecipe as R


def test_the_committed_contracts_match_the_modules():
    drift = emit.check()
    assert drift == [], (
        "regenerate with `python -m factory.limbref.emit`: " + str(drift))


def test_every_contract_is_valid_json_with_a_digest():
    for name in emit.CONTRACTS:
        path = emit.CONTRACT_DIR / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["schema"].startswith("af-limbref-")
        assert len(payload["contract_digest"]) == 64


def test_the_contracts_are_written_with_lf_endings():
    """This repository has lost a review to a whole-file CRLF
    rewrite."""
    for name in emit.CONTRACTS:
        raw = (emit.CONTRACT_DIR / name).read_bytes()
        assert b"\r\n" not in raw, name
        assert raw.endswith(b"\n"), name


def test_the_source_lock_is_authored_data_not_a_generated_file():
    """It must NOT be in CONTRACTS. If it were, `emit` would overwrite
    the hand-authored paths and digests with a projection of the
    module that read them — a file that always agrees with itself and
    proves nothing."""
    assert "zyvrax-limb-source-lock.json" not in emit.CONTRACTS
    assert "zyvrax-limb-source-lock.json" in emit.AUTHORED


def test_the_source_lock_contract_carries_every_entry():
    payload = json.loads(
        (emit.CONTRACT_DIR / "zyvrax-limb-source-lock.json")
        .read_text(encoding="utf-8"))
    from factory.limbref import sourcelock
    assert len(payload["entries"]) == len(sourcelock.SOURCE_LOCK)
    assert sourcelock.assert_no_unmapped_source()["unmapped"] == 0
    assert payload["authority_conflicts"]
    assert payload["authored"].startswith("HAND-AUTHORED DATA")


def test_no_factory_module_restates_an_artefact_path():
    """The reason the table is data: a limb module learns a path only
    through `sourcelock.path_of`, so exactly one string changes when a
    generation is re-cut — and no `factory/**/*.py` has to name a
    generation vendor to pin an artefact."""
    from factory.limbref import renderrecipe, sourcelock
    assert (renderrecipe.SUBJECT["path"]
            == sourcelock.path_of("master_blend_0_1_0"))
    assert (renderrecipe.SUBJECT["sha256"]
            == sourcelock.digest_of("master_blend_0_1_0"))
    assert renderrecipe.SUBJECT["path"].endswith(".blend")
    assert len(renderrecipe.SUBJECT["sha256"]) == 64


def test_the_coverage_contract_carries_the_verdict_table():
    payload = json.loads(
        (emit.CONTRACT_DIR / "zyvrax-limb-coverage.json")
        .read_text(encoding="utf-8"))
    from factory.limbref import features
    assert len(payload["verdicts"]) == len(features.LIMB_FEATURES)
    assert payload["register_summary"]["expected_first_run"]


# ---------------------------------------------------------------------
# The render recipe
# ---------------------------------------------------------------------


def test_the_recipe_pins_the_subject_by_hash():
    assert len(R.SUBJECT["sha256"]) == 64
    assert R.SUBJECT["object"] == "Mesh_0"
    assert "4.5.12" in R.SUBJECT["blender"]


def test_the_recipe_refuses_a_rigged_original():
    """The guard that makes 'never pose a design authority'
    enforceable instead of advisory."""
    check = next(p for p in R.PRECONDITIONS if p["id"] == "no_armature")
    assert "REFUSE" in check["on_fail"]
    assert "posed design" in check["on_fail"]


def test_the_recipe_refuses_to_write_to_the_master():
    check = next(p for p in R.PRECONDITIONS
                 if p["id"] == "nothing_is_written_to_the_master")
    assert "next_stage_must_not_overwrite" in check["on_fail"]


def test_the_recipe_verifies_the_blend_bytes_first():
    assert R.PRECONDITIONS[0]["id"] == "blend_bytes_match"


def test_the_recon_job_comes_before_any_framing():
    """The master is in an A-pose and the sheet's figure is not, so
    the sheet's landmark fractions do not transfer. Every camera is
    aimed off the recon, not off a hard-coded coordinate."""
    assert "a-pose" in R.__doc__.lower()
    assert "DO NOT TRANSFER" in R.__doc__
    assert R.RECON_JOB["id"] == "pose_recon"
    ids = {v["id"] for v in R.VIEWS}
    for view in R.VIEWS:
        scale = view["ortho_scale"]
        derived = "recon" in scale
        chained = any(other in scale for other in ids)
        world_span = " m," in scale or scale.endswith(" m")
        assert derived or chained or world_span, (
            f"{view['id']}'s ortho_scale is neither derived from the "
            f"recon, chained to another view, nor a stated world "
            f"span: {scale!r}")


def test_the_ortho_scale_trap_is_documented_on_the_settings():
    assert "LARGER pixel dimension" in \
        R.RENDER_SETTINGS["ortho_scale_trap"]


def test_render_settings_justify_every_determinism_choice():
    for key in ("device", "denoise", "film_transparent",
                "view_transform", "world"):
        assert R.RENDER_SETTINGS[key + "_why"], key


def test_every_view_declares_what_it_settles():
    for view in R.VIEWS:
        assert view["id"]
        assert view["camera"]
        assert view["resolution"]
        assert "settles" in view, view["id"]


def test_the_palmar_view_exists_because_no_artwork_has_one():
    view = next(v for v in R.VIEWS if v["id"] == "hand_palmar_l")
    assert "NO artwork" in view["note"]
    assert "palm_transverse_arch" in view["settles"]


def test_the_axilla_view_is_diagnostic_only():
    view = next(v for v in R.VIEWS if v["id"] == "axilla_apose_l")
    assert view["authority"].startswith("DIAGNOSTIC ONLY")
    assert view["settles"] == ()


def test_the_deltoid_measurement_reports_beside_the_sheet():
    job = next(j for j in R.MEASUREMENT_JOBS
               if j["id"] == "deltoid_circle_fit")
    assert "107.4 mm" in job["report_beside"]
    assert "does not decide" in job["outcome_is_not_a_verdict"]


def test_the_station_job_marks_the_welded_jewellery_occluded():
    job = next(j for j in R.MEASUREMENT_JOBS
               if j["id"] == "arm_station_profile")
    assert "WELDED INTO THE MESH" in job["caveat"]
    assert "OCCLUDED, not as values" in job["caveat"]


def test_the_output_says_builds_is_gitignored():
    assert "GITIGNORED" in R.OUTPUT["root_warning"]
    assert "DO NOT promote" in R.OUTPUT["then"]


def test_the_broken_board_builder_is_named_and_refused():
    assert "build_boards" in R.__doc__
    assert "off-by-one" in R.__doc__


def test_the_recipe_digest_is_stable():
    assert R.recipe_digest() == R.recipe_digest()
    assert len(R.recipe_digest()) == 64
