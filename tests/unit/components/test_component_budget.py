"""The 70,000 as controlled targets.

Targets move; the ceiling does not. A transfer proves arithmetic and
provenance and never claims Gary approved anything, and the two closed
routes are functions that exist only to raise.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from factory.components import budget as B
from factory.qa import measuredfacts as M

OP = "lord-z-phase1-run-1"

TWELVE = ("head-face-ears", "neck-shoulders", "torso-back-pelvis",
          "upper-arms-elbows", "forearms-wrists", "hands-digits",
          "thighs-knees", "lower-legs-ankles-feet", "tail",
          "upper-garments", "trousers-sash-panels", "accessories")


def inventory(**over):
    inv = {c: {"surface_area_m2": 0.1, "mean_abs_curvature": 20.0,
               "silhouette_share": 1 / 12} for c in TWELVE}
    inv.update(over)
    return inv


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "review").mkdir()
    (tmp_path / "builds").mkdir()
    (tmp_path / "builds/c.blend").write_bytes(b"candidate")
    (tmp_path / "builds/m.blend").write_bytes(b"master")
    for name in ("t.png", "c.png"):
        (tmp_path / "review" / name).write_bytes(name.encode() * 50)
    return tmp_path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def good_fact(repo, name="tail-curvature.json"):
    _path, digest = M.write_receipt(
        repo / "docs" / name,
        measurement={"tail_curvature_p90": 0.4},
        instrument="master_regions", instrument_version="1",
        operation_id=OP)
    return M.envelope(
        receipt_path=f"docs/{name}", receipt_sha256=digest,
        candidate_path="builds/c.blend",
        candidate_sha256=sha(repo / "builds/c.blend"),
        input_geometry_path="builds/m.blend",
        input_geometry_sha256=sha(repo / "builds/m.blend"),
        instrument="master_regions", instrument_version="1",
        operation_id=OP)


def _camera():
    return {"location": [0.0, -4.18, 0.0],
            "rotation_euler": [1.5708, 0.0, 0.0],
            "target": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0],
            "framing": "full", "shading": "textured", "ortho_scale": 2.2,
            "resolution": [900, 900]}


def good_board(repo):
    from factory.qa import boardevidence
    return {
        "schema": boardevidence.MANIFEST_SCHEMA,
        "operation_id": OP,
        "candidate_sha256": sha(repo / "builds/c.blend"),
        "rows": [{
            "camera_id": "three-quarter-rear-left", "treatment": "textured",
            "scope": "whole-character",
            "subjects": {
                "meshy-target": {"path": "review/t.png", "camera": _camera()},
                "candidate": {"path": "review/c.png", "camera": _camera()}},
        }],
    }


def moved(repo, allocation, **over):
    kwargs = dict(frm="tail", to="head-face-ears", triangles=200,
                  board_evidence=good_board(repo),
                  measured_fact=good_fact(repo),
                  reason="the rear-left silhouette reads flat",
                  repo_root=repo, operation_id=OP,
                  candidate_sha256=sha(repo / "builds/c.blend"))
    kwargs.update(over)
    return B.transfer(allocation, **kwargs)


# --- the allocation ---------------------------------------------------

def test_the_ceiling_is_the_ratified_seventy_thousand():
    assert B.CEILING == 70000


def test_allocate_reads_only_the_three_measured_inputs():
    """Deformation demand is NOT measured in Phase 1 and is not a term."""
    assert B.ALLOCATION_INPUTS == ("surface_area_m2", "mean_abs_curvature",
                                   "silhouette_share")


def test_an_inventory_missing_a_measured_input_refuses():
    inv = inventory()
    del inv["tail"]["silhouette_share"]
    with pytest.raises(B.BudgetError):
        B.allocate(inv)


def test_every_component_gets_a_target_and_none_gets_a_hole():
    allocation = B.allocate(inventory())
    assert len(allocation) == 12
    assert all(v >= B.MINIMUM_PER_REGION for v in allocation.values())
    assert sum(allocation.values()) <= B.CEILING


def test_a_bigger_silhouette_share_earns_more_triangles():
    inv = inventory(**{"head-face-ears": {
        "surface_area_m2": 0.1, "mean_abs_curvature": 20.0,
        "silhouette_share": 0.5}})
    allocation = B.allocate(inv)
    assert allocation["head-face-ears"] > allocation["tail"]


def test_an_allocation_over_the_ceiling_refuses():
    assert B.refusals({"a": 40000, "b": 40000})


def test_an_allocation_at_exactly_the_ceiling_passes():
    assert B.refusals({"a": 35000, "b": 35000}) == []


def test_a_zero_allocation_is_a_hole_not_a_cheap_region():
    assert any("hole" in p for p in B.refusals({"a": 69000, "b": 0}))


# --- transfers --------------------------------------------------------

def test_a_transfer_preserves_the_total_exactly(repo):
    allocation = B.allocate(inventory())
    before = sum(allocation.values())
    after = moved(repo, allocation)
    assert sum(after.values()) == before
    assert after["tail"] == allocation["tail"] - 200
    assert after["head-face-ears"] == allocation["head-face-ears"] + 200


def test_a_transfer_with_a_free_form_visual_string_refuses(repo):
    """The shape this replaced: evidence={"visual": "board-3 looked thin"}."""
    allocation = B.allocate(inventory())
    with pytest.raises(B.BudgetError):
        moved(repo, allocation,
              board_evidence={"visual": "board-3 looked thin"})


def test_a_transfer_with_a_free_form_measured_string_refuses(repo):
    allocation = B.allocate(inventory())
    with pytest.raises(B.BudgetError):
        moved(repo, allocation,
              measured_fact={"measured": "tail curvature p90 0.4"})


def test_a_transfer_whose_images_do_not_exist_refuses(repo):
    allocation = B.allocate(inventory())
    (repo / "review/c.png").unlink()
    with pytest.raises(B.BudgetError):
        moved(repo, allocation)


def test_a_transfer_with_no_recorded_reason_refuses(repo):
    allocation = B.allocate(inventory())
    with pytest.raises(B.BudgetError):
        moved(repo, allocation, reason="")


def test_a_transfer_may_not_overdraw_the_source(repo):
    allocation = B.allocate(inventory())
    with pytest.raises(B.BudgetError):
        moved(repo, allocation, triangles=allocation["tail"])


def test_a_transfer_cannot_raise_the_ceiling(repo):
    allocation = B.allocate(inventory())
    after = moved(repo, allocation)
    assert sum(after.values()) <= B.CEILING


def test_a_transfer_record_never_claims_visual_approval(repo):
    allocation = B.allocate(inventory())
    record = B.transfer_record(
        allocation, frm="tail", to="head-face-ears", triangles=200,
        reason="the rear-left silhouette reads flat",
        board_evidence=good_board(repo), measured_fact=good_fact(repo),
        repo_root=repo, operation_id=OP,
        candidate_sha256=sha(repo / "builds/c.blend"))
    assert record["approves"] == "NOTHING"
    assert record["visual_sufficiency"] == "UNDECIDED_UNTIL_GARYS_REVIEW"
    blob = json.dumps(record).lower()
    for banned in ("shown_to_gary", "verdict", "accepted"):
        assert banned not in blob


# --- the document -----------------------------------------------------

def test_a_target_is_revisable_and_the_ceiling_is_not():
    doc = B.document(B.allocate(inventory()), inventory=inventory())
    assert doc["targets_are_revisable"] is True
    assert doc["ceiling_is_revisable"] is False
    assert "transfer" in doc["how_to_revise"]


def test_the_document_shows_the_arithmetic_per_region():
    doc = B.document(B.allocate(inventory()), inventory=inventory())
    assert len(doc["rows"]) == 12
    for row in doc["rows"]:
        assert set(row["measured"]) == set(B.ALLOCATION_INPUTS)
        assert row["weighted_score"] > 0


# --- the two closed routes --------------------------------------------

def test_additive_budgeting_is_a_closed_route():
    """The existing body is 69,686; the leftover 314 is not a budget."""
    with pytest.raises(B.BudgetError) as caught:
        B.allocate_additively(existing=69686)
    assert "314" in str(caught.value)


def test_a_global_decimation_ratio_is_a_closed_route():
    with pytest.raises(B.BudgetError) as caught:
        B.allocate_by_global_ratio(total=1959522)
    assert "GLOBAL-DECIMATION-CLOSED" in str(caught.value)


# --- the ruling of 2026-09-18: embedded features ----------------------

NINE = ("head-face-ears", "neck-shoulders", "torso-back-pelvis",
        "upper-arms-elbows", "forearms-wrists", "hands-digits",
        "thighs-knees", "lower-legs-ankles-feet", "tail")


def nine_region_inventory():
    return {c: {"surface_area_m2": 0.1, "mean_abs_curvature": 20.0,
                "silhouette_share": 1 / 9} for c in NINE}


def test_the_allocation_owners_are_the_nine_measured_regions():
    allocation = B.allocate(nine_region_inventory())
    assert set(allocation) == set(NINE)
    assert sum(allocation.values()) <= B.CEILING


def test_the_three_semantic_features_are_not_allocation_owners():
    allocation = B.allocate(nine_region_inventory())
    for feature in B.EMBEDDED_FEATURES:
        assert feature not in allocation


def test_every_embedded_feature_maps_to_regions_that_reproduce_it():
    rows = B.feature_ownership(B.allocate(nine_region_inventory()))
    assert {r["feature"] for r in rows} == set(B.EMBEDDED_FEATURES)
    for row in rows:
        assert row["geometric_allocation_owners"], row["feature"]
        assert all(o in NINE for o in row["geometric_allocation_owners"])


def test_an_embedded_feature_is_mandatory_not_discarded():
    for row in B.feature_ownership(B.allocate(nine_region_inventory())):
        assert row["status"] == "MANDATORY_APPEARANCE_OBLIGATION"
        assert row["surfaces_that_must_be_reproduced"]


def test_no_source_triangle_count_is_fabricated_for_a_fused_feature():
    """None was measured. Inventing one is the failure this avoids."""
    for row in B.feature_ownership(B.allocate(nine_region_inventory())):
        assert row["source_triangles"] is None
        assert row["reason"] == "FUSED_SOURCE_HAS_NO_GARMENT_BOUNDARY"


def test_no_separate_shell_is_justified_yet():
    for row in B.feature_ownership(B.allocate(nine_region_inventory())):
        assert row["separate_shell"] == "NOT_JUSTIFIED_BY_ANY_MEASUREMENT_YET"


def test_the_document_distinguishes_the_three_kinds():
    doc = B.document(B.allocate(nine_region_inventory()),
                     inventory=nine_region_inventory())
    kinds = doc["three_kinds_this_document_distinguishes"]
    assert set(kinds) == {"geometric allocation owner",
                          "embedded visual feature",
                          "genuinely separate shell"}
    assert doc["embedded_visual_features"]
    assert len(doc["geometric_allocation_owners"]) == 9
