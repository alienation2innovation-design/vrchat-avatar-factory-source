"""Batch contract for the read-only evaluated-skin Blender probe."""
from __future__ import annotations

import copy

import pytest

from factory.motion import probeconfig


def _pose(sign=1.0):
    return {
        "cmc_axis_palm": [0.0, 0.0, sign], "cmc_deg": 32.0,
        "mcp_axis_palm": [0.0, sign, 0.0], "mcp_deg": 24.0,
        "ip_axis_palm": [0.0, sign, 0.0], "ip_deg": 15.0,
    }


def _batch():
    return {
        "schema": "af-posed-hand-batch/1",
        "finger_table": {
            "axis_palm": [0.0, 1.0, 0.0], "sign": 1.0,
            "Proximal": 50.0, "Intermediate": 55.0, "Distal": 35.0,
        },
        "sides": {
            "Left": {"candidates": [
                {"id": "left-current", "pose": _pose(1.0),
                 "fractions": [0.0, 0.25, 1.0]},
            ]},
            "Right": {"candidates": [
                {"id": "right-current", "pose": _pose(-1.0),
                 "fractions": [0.0, 0.5, 1.0]},
            ]},
        },
    }


def test_batch_requires_independent_explicit_candidates_for_both_sides():
    normal = probeconfig.normalise(_batch())

    assert normal["mode"] == "batch"
    assert normal["sides"]["Left"][0]["id"] == "left-current"
    assert normal["sides"]["Right"][0]["id"] == "right-current"
    assert normal["sides"]["Left"][0]["fractions"] == [0.0, 0.25, 1.0]
    assert normal["sides"]["Right"][0]["fractions"] == [0.0, 0.5, 1.0]
    assert normal["bilateral_independence"] is True


@pytest.mark.parametrize("missing", ["Left", "Right"])
def test_batch_refuses_a_missing_side_instead_of_mirroring_it(missing):
    document = _batch()
    del document["sides"][missing]

    with pytest.raises(ValueError, match=missing):
        probeconfig.normalise(document)


@pytest.mark.parametrize(
    "fractions",
    [[], [0.0, 0.5, 0.5, 1.0], [0.0, 0.75, 0.5, 1.0],
     [-0.1, 1.0], [0.0, 1.1], [0.0, float("nan"), 1.0]],
)
def test_batch_fractions_are_explicit_sorted_unique_and_bounded(fractions):
    document = _batch()
    document["sides"]["Left"]["candidates"][0]["fractions"] = fractions

    with pytest.raises(ValueError, match="fractions"):
        probeconfig.normalise(document)


def test_candidate_ids_are_unique_within_each_independent_side():
    document = _batch()
    duplicate = copy.deepcopy(document["sides"]["Left"]["candidates"][0])
    document["sides"]["Left"]["candidates"].append(duplicate)

    with pytest.raises(ValueError, match="duplicate"):
        probeconfig.normalise(document)


def test_legacy_config_remains_reproducible_but_is_labelled_legacy():
    legacy = {"finger_table": _batch()["finger_table"],
              "Left": _pose(1.0), "Right": _pose(-1.0)}

    normal = probeconfig.normalise(legacy, legacy_samples=3)

    assert normal["mode"] == "legacy-uniform"
    assert normal["sides"]["Left"][0]["fractions"] == [0.0, 0.5, 1.0]
    assert normal["sides"]["Right"][0]["fractions"] == [0.0, 0.5, 1.0]


def test_new_batch_never_accepts_an_implicit_sample_count():
    with pytest.raises(ValueError, match="legacy_samples"):
        probeconfig.normalise(_batch(), legacy_samples=33)


def test_batch_has_an_explicit_per_candidate_fraction_cap():
    document = _batch()
    count = probeconfig.MAX_FRACTIONS_PER_CANDIDATE + 1
    document["sides"]["Left"]["candidates"][0]["fractions"] = [
        i / float(count - 1) for i in range(count)]

    with pytest.raises(ValueError, match="at most"):
        probeconfig.normalise(document)


def test_batch_has_an_explicit_candidate_cap_per_side():
    document = _batch()
    template = document["sides"]["Left"]["candidates"][0]
    document["sides"]["Left"]["candidates"] = [
        {**copy.deepcopy(template), "id": f"candidate-{i}"}
        for i in range(probeconfig.MAX_CANDIDATES_PER_SIDE + 1)]

    with pytest.raises(ValueError, match="at most"):
        probeconfig.normalise(document)
