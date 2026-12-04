"""functional-eyes recipe + routing + the rejected Relay eye as a must-fail fixture."""
import hashlib
import json
from pathlib import Path

import pytest

from factory import recipes
from factory.qa import eye_routing as er

REPO = Path(__file__).resolve().parents[3]
FIX = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9b97fde0.json").read_text("utf-8"))
SOURCE = REPO / "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb"
REJECTED = REPO / FIX["candidate_path_local"]


def test_recipe_is_valid_and_resolves_for_eye_work():
    got = recipes.applicable(REPO, regions=["eyelids"], text="fix the eyelids and blink")
    assert any(r["recipe_id"] == "functional-eyes" for r in got)
    doc = recipes.load(REPO, "contracts/recipes/functional-eyes.json")
    assert {s["id"] for s in doc["steps"]} >= {"source-classification", "eyeballs-pivots-apertures",
                                               "clean-eye-textures", "blink-and-look-verification",
                                               "blender-live-inspection", "unity-live-inspection"}


def test_fixture_binds_the_rejected_candidate_and_every_class():
    assert FIX["candidate_sha256"] == er.REJECTED_CANDIDATE_SHA256
    assert {m["class"] for m in FIX["must_fail"]} == set(er.MUST_FAIL_CLASSES)


@pytest.mark.parametrize("method", er.FORBIDDEN_TEXTURE_METHODS)
@pytest.mark.parametrize("cls", [er.PAINTED, er.REAL])
def test_patch_projection_is_refused_for_every_classification(cls, method):
    with pytest.raises(er.RoutingRefused):
        er.require_clean_texture_method(cls, method)


def test_painted_source_must_use_the_clean_method():
    assert er.require_clean_texture_method(er.PAINTED, er.CLEAN_TEXTURE_METHOD) == er.CLEAN_TEXTURE_METHOD
    with pytest.raises(er.RoutingRefused):
        er.require_clean_texture_method(er.PAINTED, "something_else")
    with pytest.raises(er.RoutingRefused):
        er.route_for("MYSTERY")


def test_route_plans_differ():
    assert "author_clean_eyeballs" in er.route_for(er.PAINTED)["plan"]
    assert "preserve_eyeballs" in er.route_for(er.REAL)["plan"]


@pytest.mark.skipif(not SOURCE.is_file(), reason="Meshy source not on this host")
def test_relay_meshy_source_is_painted_eye_without_eyeball():
    assert er.classify_glb(SOURCE) == er.PAINTED


@pytest.mark.skipif(not REJECTED.is_file(), reason="rejected candidate not on this host")
def test_rejected_candidate_hash_still_binds():
    assert hashlib.sha256(REJECTED.read_bytes()).hexdigest() == FIX["candidate_sha256"]
    assert er.classify_glb(REJECTED) == er.REAL  # has eyeballs; the defect is their texture


FIX2 = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_610ff75a.json").read_text("utf-8"))


def test_candidate_610ff75a_is_preserved_as_a_must_fail_visual_fixture():
    assert FIX2["candidate_sha256"].startswith("610ff75a") and len(FIX2["candidate_sha256"]) == 64
    assert {m["class"] for m in FIX2["must_fail"]} >= {"blink100_solid_black_panel", "pale_lower_ring_seam",
                                                         "inverted_triangles_with_per_eye_pass", "angular_canthi"}
    assert (REPO / FIX2["evidence"]).is_file()
    local = REPO / FIX2["candidate_path_local"]
    if local.is_file():
        assert hashlib.sha256(local.read_bytes()).hexdigest() == FIX2["candidate_sha256"]


FIX3 = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_e243db57.json").read_text("utf-8"))


def test_candidate_e243db57_is_preserved_as_a_must_fail_visual_fixture():
    assert FIX3["candidate_sha256"].startswith("e243db57") and len(FIX3["candidate_sha256"]) == 64
    assert {m["class"] for m in FIX3["must_fail"]} >= {"liner_profile_lumpy", "canthus_artifact", "socket_halo",
                                                         "iris_edge_blurred", "closed_seam_blotchy", "unfrozen_output_parameter"}
    assert (REPO / FIX3["evidence"]).is_file()
    for key in ("candidate_path_local", "extra_undeclared_run_local"):
        assert FIX3[key]  # both dev runs are named; neither may be deleted
    local = REPO / FIX3["candidate_path_local"]
    if local.is_file():
        assert hashlib.sha256(local.read_bytes()).hexdigest() == FIX3["candidate_sha256"]


def test_recipe_names_the_real_texture_stage_and_records_the_paid_for_failures():
    doc = recipes.load(REPO, "contracts/recipes/functional-eyes.json")
    assert tuple(int(x) for x in doc["version"].split(".")) >= (1, 1, 0)
    step = next(s for s in doc["steps"] if s["id"] == "clean-eye-textures")
    assert step["executable"]["path"] == "factory/dcc/relay_eye_procedural.py"
    assert "frozen_parameter_coverage" in step["measure_per_candidate"]
    whats = " ".join(f["what"] for f in doc["known_failures"])
    for token in ("9b97fde0", "610ff75a", "e243db57"):
        assert token in whats
