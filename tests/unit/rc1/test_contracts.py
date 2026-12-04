"""The AF-RC1 frozen contract must enforce its five rules, not just
document them. Every test here is a rule the workers inherit."""

from __future__ import annotations

import math

import pytest

from factory.rc1 import contracts as C


# ---- rule 1: confidence is never invented ---------------------------


def test_unknown_measurement_may_not_carry_a_value():
    with pytest.raises(C.ConfidenceError):
        C.measurement("muzzle_width", 0.05, C.Basis.WORLD_M,
                      C.Confidence.UNKNOWN, source="s",
                      provenance="p")


def test_measured_measurement_must_carry_a_value():
    with pytest.raises(C.ConfidenceError):
        C.measurement("muzzle_width", None, C.Basis.WORLD_M,
                      C.Confidence.MEASURED, source="s",
                      provenance="p")


def test_unknown_measurement_is_not_usable_for_a_gate():
    record = C.measurement("muzzle_width", None, C.Basis.WORLD_M,
                           C.Confidence.UNKNOWN, source="sheet",
                           provenance="not visible in any view")
    assert record["value"] is None
    assert not C.usable(record)


def test_measurement_requires_source_and_provenance():
    for kwargs in ({"source": "", "provenance": "p"},
                   {"source": "s", "provenance": "  "}):
        with pytest.raises(C.RC1Error):
            C.measurement("chin_projection", 0.009, C.Basis.WORLD_M,
                          C.Confidence.MEASURED, **kwargs)


def test_non_finite_values_are_refused():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(C.RC1Error):
            C.measurement("eye_slant", bad, C.Basis.DEGREES,
                          C.Confidence.MEASURED, source="s",
                          provenance="p")


def test_measurement_name_must_be_snake_case():
    with pytest.raises(C.RC1Error):
        C.measurement("Muzzle Width", 1.0, C.Basis.RATIO,
                      C.Confidence.MEASURED, source="s", provenance="p")


# ---- rule 2: image and world space never mix ------------------------


def test_image_basis_measurement_must_name_its_view():
    with pytest.raises(C.BasisError):
        C.measurement("cheek_width", 220.0, C.Basis.IMAGE_PX,
                      C.Confidence.MEASURED, source="sheet",
                      provenance="read off the front view")


def test_image_basis_measurement_with_a_view_is_accepted():
    record = C.measurement("cheek_width", 220.0, C.Basis.IMAGE_PX,
                           C.Confidence.MEASURED, source="sheet",
                           provenance="read off the front view",
                           view=C.ViewRole.FRONT)
    assert record["view"] == "front"


def test_mixing_image_and_world_lengths_raises():
    with pytest.raises(C.BasisError):
        C.require_comparable(C.Basis.IMAGE_PX, C.Basis.WORLD_M,
                             "muzzle width error")


def test_mixing_two_image_bases_also_raises():
    # IMAGE_PX and IMAGE_NORM are both image space but not the same
    # unit; differencing them would be silently wrong
    with pytest.raises(C.BasisError):
        C.require_comparable(C.Basis.IMAGE_PX, C.Basis.IMAGE_NORM,
                             "silhouette deviation")


def test_same_basis_passes_through():
    assert C.require_comparable(
        C.Basis.WORLD_M, C.Basis.WORLD_M, "chin") is C.Basis.WORLD_M


# ---- rule 3: one canonicalisation -----------------------------------


def test_canonical_json_is_key_order_independent():
    assert (C.canonical_json({"b": 1, "a": 2})
            == C.canonical_json({"a": 2, "b": 1}))


def test_canonical_json_normalises_negative_zero():
    assert C.digest({"x": -0.0}) == C.digest({"x": 0.0})


def test_canonical_json_rounds_below_the_digest_resolution():
    assert C.digest({"x": 1.0}) == C.digest({"x": 1.0 + 1e-13})
    assert C.digest({"x": 1.0}) != C.digest({"x": 1.0 + 1e-6})


def test_canonical_json_accepts_enums_as_their_values():
    assert C.canonical_json(C.Region.CHIN) == '"chin"'
    assert C.canonical_json([C.Verdict.FAIL]) == '["FAIL"]'


def test_canonical_json_refuses_non_json_native_payloads():
    with pytest.raises(C.RC1Error):
        C.canonical_json({"x": object()})


def test_canonical_json_refuses_non_finite():
    with pytest.raises(C.RC1Error):
        C.canonical_json({"x": math.inf})


def test_tuples_and_lists_digest_identically():
    assert C.digest({"p": (1, 2, 3)}) == C.digest({"p": [1, 2, 3]})


def test_file_digest_matches_the_tracked_reference_hash(
        beeruz_reference_dir):
    primary = (beeruz_reference_dir
               / "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png")
    assert C.file_digest(primary) == (
        "a3fe17f08a18e0435b25213ff3daea7a81093d00"
        "acb8f43e66d8055406add27d")


# ---- rule 4: no hidden aggregate score ------------------------------


def test_region_order_covers_every_region_exactly_once():
    assert set(C.REGION_ORDER) == set(C.Region)
    assert len(C.REGION_ORDER) == len(set(C.REGION_ORDER))


def test_every_head_builder_region_maps_to_an_rc1_region():
    """A head vertex region with no mapping would silently vanish from
    every error map — the exact failure AF-RC1 exists to prevent."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "blender_scripts"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from builder.v2 import feline_head2

    emitted = {value for name, value in vars(feline_head2).items()
               if name.startswith("REGION_") and isinstance(value, str)}
    unmapped = sorted(emitted - set(C.HEAD_REGION_MAP))
    assert not unmapped, (
        f"feline_head2 emits region(s) {unmapped} with no "
        f"HEAD_REGION_MAP entry")


def test_unmapped_head_region_raises_rather_than_guessing():
    with pytest.raises(C.RC1Error):
        C.region_for_head_vertex("tail_fin")


def test_body_vertices_map_to_no_region():
    assert C.region_for_head_vertex("body") is None


# ---- rule 5: rights are fail-closed ---------------------------------


def test_likeness_convergence_is_refused_for_owned_original():
    with pytest.raises(C.RightsError):
        C.require_likeness_convergence(C.RightsMode.OWNED_ORIGINAL,
                                       exact_reproduction=True)


def test_likeness_convergence_is_refused_for_inspiration_only():
    with pytest.raises(C.RightsError):
        C.require_likeness_convergence(C.RightsMode.INSPIRATION_ONLY,
                                       exact_reproduction=True)


def test_licensed_mode_alone_does_not_grant_likeness_convergence():
    with pytest.raises(C.RightsError):
        C.require_likeness_convergence(
            C.RightsMode.LICENSED_EXACT_REPRODUCTION,
            exact_reproduction=False)


def test_licensed_mode_with_explicit_flag_grants_it():
    C.require_likeness_convergence(
        C.RightsMode.LICENSED_EXACT_REPRODUCTION,
        exact_reproduction=True)


def test_require_mode_names_the_permitted_modes_in_the_error():
    with pytest.raises(C.RightsError) as excinfo:
        C.require_mode(C.RightsMode.INSPIRATION_ONLY,
                       [C.RightsMode.OWNED_ORIGINAL], "converge")
    assert "OWNED_ORIGINAL" in str(excinfo.value)


def test_commercial_clearance_is_not_granted_by_fan_build_mode():
    assert not C.permits_commercial_use(C.RightsMode.PERSONAL_FAN_BUILD)
    assert not C.permits_commercial_use(C.RightsMode.INSPIRATION_ONLY)
    assert C.permits_commercial_use(C.RightsMode.OWNED_ORIGINAL)


# ---- algorithm versioning + gate dependencies -----------------------


def test_algorithm_requires_semver():
    with pytest.raises(C.RC1Error):
        C.algorithm("silhouette_iou", "1.0", {})
    record = C.algorithm("silhouette_iou", "1.0.0", {"threshold": 0.5})
    assert record["contract"] == C.CONTRACT_VERSION


def test_gate_dependencies_are_present_at_their_exact_pins():
    assert C.assert_gate_dependencies() == dict(C.GATE_DEPENDENCIES)
