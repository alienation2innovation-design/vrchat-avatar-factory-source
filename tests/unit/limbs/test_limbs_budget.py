"""The whole-file triangle budget (`factory.limbs.budget`): a sum of
MEASURED per-object counts against a ceiling, and the closed-form
projection of a one-cut subdivision. Nothing here reads a plan."""
from __future__ import annotations

import pytest

from factory.limbs import budget


def test_budget_sums_every_object_not_the_subject_alone():
    objs = [{"name": "Body", "triangles": 59_362}, {"name": "EyeL", "triangles": 624},
            {"name": "EyeR", "triangles": 624}, {"name": "TeethU", "triangles": 132},
            {"name": "TeethL", "triangles": 132}, {"name": "Tongue", "triangles": 288}]
    b = budget.triangle_budget(objs, 70_000)
    assert b["total"] == 61_162
    assert b["spare"] == 70_000 - 61_162
    assert b["within"] is True
    assert b["objects"] == 6
    assert list(b["by_object"]) == [o["name"] for o in objs]
    # the subject alone would have claimed 1,800 more spare than the file has
    assert budget.triangle_budget(objs[:1], 70_000)["spare"] - b["spare"] == 1_800


def test_budget_over_the_ceiling_is_negative_spare_not_an_exception():
    b = budget.triangle_budget([{"name": "a", "triangles": 5}], 4)
    assert b["spare"] == -1 and b["within"] is False


def test_budget_carries_extra_keys_and_refuses_bad_records():
    b = budget.triangle_budget([{"name": "a", "triangles": 1, "evaluated": True}], 10)
    assert b["by_object"]["a"] == {"triangles": 1, "evaluated": True}
    with pytest.raises(budget.BudgetError, match="counted twice"):
        budget.triangle_budget([{"name": "a", "triangles": 1}, {"name": "a", "triangles": 2}], 10)
    with pytest.raises(budget.BudgetError, match="negative"):
        budget.triangle_budget([{"name": "a", "triangles": -1}], 10)
    with pytest.raises(budget.BudgetError, match="lacks"):
        budget.triangle_budget([{"name": "a"}], 10)
    with pytest.raises(budget.BudgetError, match="positive"):
        budget.triangle_budget([], 0)
    with pytest.raises(budget.BudgetError, match="integer"):
        budget.triangle_budget([], "seventy thousand")


def test_one_cut_projection_on_triangles_is_plus_three_per_face_plus_one_per_adjacent_edge():
    # one core triangle inside a triangulated mesh of 10: the core becomes 4
    # (+3) and each of its 3 neighbours gains a corner (+1 each)
    p = budget.projected_triangles(10, {3: 1}, adjacent_cut_edges=3)
    assert p["added"] == 6
    assert p["projected_total"] == 16
    assert p["core_faces"] == 1
    # a quad with all four edges cut and grid fill: 2 -> 8 triangles
    q = budget.projected_triangles(2, {4: 1}, adjacent_cut_edges=0)
    assert q["projected_total"] == 8


def test_projection_refuses_what_it_has_no_closed_form_for():
    with pytest.raises(budget.BudgetError, match="corners"):
        budget.projected_triangles(10, {5: 1}, 0)
    with pytest.raises(budget.BudgetError, match="one-cut"):
        budget.projected_triangles(10, {3: 1}, 0, cuts=2)
    with pytest.raises(budget.BudgetError):
        budget.projected_triangles(-1, {3: 1}, 0)
    # a zero count of an unsupported size is not a refusal
    assert budget.projected_triangles(10, {3: 2, 7: 0}, 0)["added"] == 6
