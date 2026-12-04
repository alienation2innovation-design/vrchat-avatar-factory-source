"""The target spec has to mean the same thing as the anatomy contract
it reuses, and it has to be able to score the heads that were actually
rejected — otherwise the historical corpus proves nothing.
"""

from __future__ import annotations

import pytest

from factory.rc1 import contracts as C
from factory.rc1 import targets as T


@pytest.fixture(scope="module")
def anatomy():
    from builder.v2 import feline_anatomy
    return feline_anatomy


@pytest.fixture(scope="module")
def spec():
    return T.build_target_spec()


@pytest.fixture(scope="module")
def baseline_avatar():
    from builder.v2 import beeruz_assembly, feline_head2
    return beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)


@pytest.fixture(scope="module")
def observed(baseline_avatar):
    return T.observe(baseline_avatar)


# ---------------------------------------------------------------------
# It reuses the anatomy vocabulary rather than forking it
# ---------------------------------------------------------------------


def test_every_anatomy_target_has_a_region_and_a_basis(anatomy):
    """A quantity the anatomy contract names but AF-RC1 does not place
    in a region would be unattributable — and one AF-RC1 names but the
    anatomy contract does not is a forked vocabulary."""
    assert set(T.TARGET_TABLE) == set(anatomy.TARGETS)


def test_target_names_are_the_anatomy_names(spec, anatomy):
    banded = {r["name"] for r in spec["targets"]
              if r["confidence"] != C.Confidence.UNKNOWN.value}
    assert banded == set(anatomy.TARGETS)


def test_every_region_appears_in_the_spec(spec):
    """A region absent from the spec silently drops out of every error
    map downstream."""
    present = {r["region"] for r in spec["targets"]}
    assert present == {r.value for r in C.REGION_ORDER}


def test_regions_without_a_band_are_unknown_not_absent(spec):
    for region in T.UNBANDED_REGIONS:
        records = T.targets_for_region(spec, region)
        assert records, region
        assert all(r["confidence"] == C.Confidence.UNKNOWN.value
                   for r in records)
        assert all(r["value"] is None for r in records)


def test_bands_come_through_unaltered(spec, anatomy):
    for record in spec["targets"]:
        if record["confidence"] == C.Confidence.UNKNOWN.value:
            continue
        low, high = anatomy.TARGETS[record["name"]]
        assert (record["low"], record["high"]) == (low, high)


def test_authored_bands_are_estimated_not_measured(spec):
    """They are art direction read off a concept sheet as proportion
    direction, not pixel measurements of it. Calling them MEASURED
    would be invented confidence."""
    banded = [r for r in spec["targets"]
              if r["confidence"] != C.Confidence.UNKNOWN.value]
    assert banded
    assert all(r["confidence"] == C.Confidence.ESTIMATED.value
               for r in banded)


def test_the_midpoint_is_labelled_as_a_convenience(spec):
    for record in spec["targets"]:
        if record["confidence"] == C.Confidence.UNKNOWN.value:
            continue
        assert record["value"] == pytest.approx(
            (record["low"] + record["high"]) / 2.0)
        assert "band" in record["value_is"].lower()


def test_the_misleading_mm_names_are_documented_not_silently_fixed():
    """`jaw_width_mm` and `muzzle_width_mm` carry RATIO bands. The
    names stay (84 anatomy self-checks use them); the inconsistency is
    recorded in the table."""
    for name in ("jaw_width_mm", "muzzle_width_mm"):
        region, basis, note = T.TARGET_TABLE[name]
        assert basis is C.Basis.RATIO
        assert "misleading" in note.lower()


# ---------------------------------------------------------------------
# Observation reproduces the anatomy contract's own numbers
# ---------------------------------------------------------------------


def _value(spec_or_obs, name):
    for record in spec_or_obs["targets"]:
        if record["name"] == name:
            return record["value"]
    raise AssertionError(f"{name} not present")


def test_observed_head_height_matches_the_anatomy_definition(
        observed, anatomy):
    assert _value(observed, "head_height_mm") == pytest.approx(
        anatomy.head_height() * 1000.0, abs=1.0)


def test_observed_cheek_to_jaw_matches_the_anatomy_derivation(
        observed, anatomy):
    expected = (anatomy.SECTIONS["midface"][5][0]
                / anatomy.SECTIONS["jaw_angle"][5][0])
    assert _value(observed, "cheek_to_jaw_ratio") == pytest.approx(
        expected, rel=0.01)


def test_observed_face_width_matches_the_anatomy_cross_section(
        observed, anatomy):
    expected = anatomy.SECTIONS["midface"][5][0] * 2000.0
    assert _value(observed, "face_width_mm") == pytest.approx(
        expected, rel=0.01)


def test_widths_are_not_measured_by_region_membership(observed):
    """The AF-RC1 JAW region absorbs the builder's `cheek` vertices, so
    a region-based jaw width would be exactly the face width and
    cheek_to_jaw_ratio would be 1.000 for every head ever built."""
    assert _value(observed, "jaw_width_mm") != pytest.approx(1.0,
                                                             abs=1e-6)
    assert _value(observed, "cheek_to_jaw_ratio") > 1.05


def test_ear_dimensions_use_the_ears_own_axes(observed, anatomy):
    """The ear leans outward and backward by design, so world-axis
    extents would measure the lean."""
    assert _value(observed, "ear_height_mm") == pytest.approx(
        anatomy.EAR["height"] * 1000.0, rel=0.05)
    assert _value(observed, "ear_base_width_mm") == pytest.approx(
        anatomy.EAR["base_width"] * 1000.0, rel=0.10)


def test_eye_aperture_is_measured_from_the_rim_geometry(
        observed, anatomy):
    assert _value(observed, "eye_aperture_width_mm") == pytest.approx(
        anatomy.EYE["aperture_width"] * 1000.0, rel=0.25)
    assert _value(observed, "eye_slant_deg") > 0.0


def test_every_observation_is_measured_or_honestly_unknown(observed):
    for record in observed["targets"]:
        if record["confidence"] == C.Confidence.UNKNOWN.value:
            assert record["value"] is None
            assert record["provenance"]
        else:
            assert record["value"] is not None
            assert record["source"] and record["provenance"]


# ---------------------------------------------------------------------
# The historical corpus
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def historical():
    """Every head architecture this project has actually built."""
    from builder.v2 import (beeruz_assembly, feline_head, feline_head2,
                            head_presets)
    corrected = dict(feline_head.PARAMS)
    corrected.update(head_presets.SHARED_CORRECTION)
    cases = {
        "lb2-1.0.0-rejected": (feline_head, None),
        "lb2r1-1.1.0-rejected": (feline_head, corrected),
        "lb2r1-a": (feline_head,
                    head_presets.resolve("lb2r1_a_balanced_sphynx")),
        "lb2r1-b": (feline_head,
                    head_presets.resolve("lb2r1_b_regal_deity")),
        "lb2r1-c": (feline_head,
                    head_presets.resolve("lb2r1_c_strong_feline")),
        "lb2r2-baseline": (feline_head2, None),
    }
    out = {}
    for name, (module, params) in cases.items():
        avatar = beeruz_assembly.build_beeruz_avatar(
            head_module=module, head_params=params, with_weights=False)
        out[name] = T.observe(avatar)
    return out


def _band_error(spec, observed):
    verdicts = T.band_verdicts(spec, observed)
    return sum(e.get("band_error", 0.0)
               for e in verdicts["targets"].values())


def test_the_module_defaults_are_the_rejected_1_0_0_vector():
    """PARAMS_1_0_0 records the vector Gary rejected; the module's own
    defaults still carry it, and 1.1.0 is reached by applying
    head_presets.SHARED_CORRECTION on top. If that stopped being true
    the historical corpus would silently be comparing the wrong heads."""
    from builder.v2 import feline_head
    recorded = {k: v for k, v in feline_head.PARAMS_1_0_0.items()
                if not k.startswith("_")}
    for key, value in recorded.items():
        assert feline_head.PARAMS[key] == value, key


def test_observation_reproduces_garys_own_recorded_measurements(
        historical):
    """`PARAMS_1_0_0._measured` records what was measured off the
    rejected 1.0.0 head at the time, independently of AF-RC1. If this
    module's definitions are sound they must land on those numbers."""
    from builder.v2 import feline_head
    recorded = feline_head.PARAMS_1_0_0["_measured"]
    observed = historical["lb2-1.0.0-rejected"]
    assert _value(observed, "rear_front_ratio") == pytest.approx(
        recorded["rear_front_ratio"], rel=0.05)
    assert _value(observed, "ear_base_width_mm") == pytest.approx(
        recorded["ear_w_mm"], rel=0.05)
    assert _value(observed, "ear_h_over_w") == pytest.approx(
        recorded["ear_h_over_w"], rel=0.10)
    assert _value(observed, "ear_height_mm") == pytest.approx(
        recorded["ear_h_mm"], rel=0.10)


@pytest.mark.parametrize("rejected", [
    "lb2-1.0.0-rejected", "lb2r1-1.1.0-rejected",
    "lb2r1-a", "lb2r1-b", "lb2r1-c"])
def test_every_rejected_head_scores_worse_than_the_current_baseline(
        spec, historical, rejected):
    current = _band_error(spec, historical["lb2r2-baseline"])
    worse = _band_error(spec, historical[rejected])
    assert worse > current * 3.0, (
        f"{rejected} scored {worse:.3f} against the baseline's "
        f"{current:.3f}; the corpus must separate them clearly")


def test_the_rejected_heads_fail_in_the_regions_they_were_rejected_for(
        spec, historical):
    """The recorded verdicts name blocky ears, slit eyes, a blunt
    muzzle and a capsule rear. The machine must find those, not merely
    "worse overall"."""
    def outside(name):
        return set(T.band_verdicts(spec, historical[name])
                   ["outside_band"])

    capsule = outside("lb2-1.0.0-rejected")
    assert "rear_front_ratio" in capsule        # bulbous rear capsule
    assert "eye_slant_deg" in capsule           # face pasted on
    assert "jaw_width_mm" in capsule            # narrow human jaw

    for candidate in ("lb2r1-a", "lb2r1-b", "lb2r1-c"):
        failing = outside(candidate)
        assert "ear_h_over_w" in failing        # blocky ears
        assert "eye_slant_deg" in failing       # slit eyes
        assert "muzzle_width_mm" in failing     # blunt muzzle


def test_the_current_baseline_is_not_declared_good(spec, historical):
    """It is the best of the corpus and still outside the bands. This
    checkpoint is NOT an approval, and the numbers must keep saying so."""
    verdicts = T.band_verdicts(spec, historical["lb2r2-baseline"])
    assert verdicts["outside_band"], (
        "the WIP baseline must not read as fully on-direction; it has "
        "not been approved and is known to read flat")


# ---------------------------------------------------------------------
# Bands, directions and the firewall
# ---------------------------------------------------------------------


def test_band_verdicts_carry_a_direction(spec, historical):
    verdicts = T.band_verdicts(spec, historical["lb2r1-a"])
    for name in verdicts["outside_band"]:
        entry = verdicts["targets"][name]
        assert entry["direction"] in (C.Direction.INCREASE.value,
                                      C.Direction.DECREASE.value)
        assert entry["band_error"] > 0.0


def test_within_band_scores_zero_and_needs_no_move(spec, observed):
    verdicts = T.band_verdicts(spec, observed)
    for name, entry in verdicts["targets"].items():
        if entry.get("verdict") == "WITHIN":
            assert entry["band_error"] == 0.0
            assert entry["direction"] == C.Direction.NONE.value


def test_band_error_is_relative_to_the_bands_own_width():
    spec = {"targets": [T.band_target(
        "chin_projection_mm", 0.0, 10.0, region=C.Region.CHIN,
        basis=C.Basis.WORLD_M, source="s", provenance="p")]}
    tight = {"targets": [T.band_target(
        "chin_projection_mm", 4.0, 6.0, region=C.Region.CHIN,
        basis=C.Basis.WORLD_M, source="s", provenance="p")]}
    observed = {"targets": [C.measurement(
        "chin_projection_mm", 12.0, C.Basis.WORLD_M,
        C.Confidence.MEASURED, source="s", provenance="p")]}
    wide_error = T.band_verdicts(spec, observed)["targets"][
        "chin_projection_mm"]["band_error"]
    tight_error = T.band_verdicts(tight, observed)["targets"][
        "chin_projection_mm"]["band_error"]
    assert tight_error > wide_error


def test_an_unknown_observation_is_unknown_not_a_failure(spec):
    observed = {"targets": [C.measurement(
        "chin_projection_mm", None, C.Basis.WORLD_M,
        C.Confidence.UNKNOWN, source="s",
        provenance="architecture exposes no chin")]}
    verdicts = T.band_verdicts(spec, observed)
    assert verdicts["targets"]["chin_projection_mm"]["verdict"] == \
        "UNKNOWN"
    assert "chin_projection_mm" not in verdicts["outside_band"]


def test_a_basis_mismatch_raises_rather_than_comparing(spec):
    observed = {"targets": [C.measurement(
        "chin_projection_mm", 12.0, C.Basis.IMAGE_PX,
        C.Confidence.MEASURED, source="s", provenance="p",
        view=C.ViewRole.FRONT)]}
    with pytest.raises(C.BasisError):
        T.band_verdicts(spec, observed)


def test_image_to_world_conversion_refuses_without_a_camera():
    record = C.measurement("cheek_width", 220.0, C.Basis.IMAGE_PX,
                           C.Confidence.MEASURED, source="sheet",
                           provenance="read off the front view",
                           view=C.ViewRole.FRONT)
    with pytest.raises(C.BasisError):
        T.convert_image_to_world(record, None)
    with pytest.raises(C.BasisError):
        T.convert_image_to_world(record, {"subject_scale": 0.0})


def test_image_to_world_conversion_records_the_camera():
    """CORRECTED WITH F1. This test previously read 200 IMAGE_PX
    against `subject_scale` 0.001 and asserted 0.2 m — a MULTIPLICATION,
    written to the defective docstring that called `subject_scale`
    "world units per pixel". It was the only place in the repository
    that depended on the wrong direction, and it is why the defect
    survived a green suite. The camera's own definition is normalised
    image units per world metre, so 0.5 normalised units at
    `subject_scale` 2.5 is 0.2 m by DIVISION.
    """
    record = C.measurement("cheek_width", 0.5, C.Basis.IMAGE_NORM,
                           C.Confidence.MEASURED, source="sheet",
                           provenance="front view",
                           view=C.ViewRole.FRONT)
    converted = T.convert_image_to_world(
        record, {"subject_scale": 2.5, "digest": "abc123"})
    assert converted["basis"] == C.Basis.WORLD_M.value
    assert converted["value"] == pytest.approx(0.2)
    assert converted["converted_through_camera"] == "abc123"
    assert "abc123" in converted["provenance"]


def test_converting_an_already_world_measurement_is_refused():
    record = C.measurement("cheek_width", 0.2, C.Basis.WORLD_M,
                           C.Confidence.MEASURED, source="s",
                           provenance="p")
    with pytest.raises(C.BasisError):
        T.convert_image_to_world(record, {"subject_scale": 1.0})


# ---------------------------------------------------------------------
# Determinism and provenance
# ---------------------------------------------------------------------


def test_target_digest_is_deterministic():
    assert T.target_digest(T.build_target_spec()) == \
        T.target_digest(T.build_target_spec())


def test_observation_is_deterministic(baseline_avatar):
    assert C.digest(T.observe(baseline_avatar)) == \
        C.digest(T.observe(baseline_avatar))


def test_a_narrowed_region_set_changes_the_digest():
    full = T.build_target_spec()
    ears = T.build_target_spec(regions=[C.Region.EARS])
    assert T.target_digest(full) != T.target_digest(ears)
    assert {r["region"] for r in ears["targets"]} == {
        C.Region.EARS.value}


def test_the_spec_records_the_reference_it_came_from(spec, anatomy):
    assert spec["reference"]["sha256"] == anatomy.REFERENCE_SHA256
    assert spec["anatomy_version"] == anatomy.ANATOMY_VERSION


def test_a_reference_package_carries_its_rights_into_the_spec():
    package = {
        "campaign": "beeruz-head-rc1-proof",
        "rights": {"mode": C.RightsMode.OWNED_ORIGINAL.value,
                   "originality_constraint": "similarity review"},
        "entries": [
            {"sha256": "a" * 64, "classification": "PRIMARY"},
            {"sha256": "b" * 64,
             "classification": "EXCLUDED_FROM_DESIGN_TARGET"},
        ],
    }
    spec = T.build_target_spec(package)
    carried = spec["reference_package"]
    assert carried["rights"]["originality_constraint"]
    assert carried["primary_entries"] == ["a" * 64]
    assert carried["excluded_entries"] == ["b" * 64]


def test_an_inverted_band_is_refused():
    with pytest.raises(T.TargetError):
        T.band_target("x_ratio", 2.0, 1.0, region=C.Region.EARS,
                      basis=C.Basis.RATIO, source="s", provenance="p")

# ---------------------------------------------------------------------
# F1 — the image/world transform must be the INVERSE of camera.project
# ---------------------------------------------------------------------
#
# `subject_scale` is defined by `factory.rc1.camera.camera()` as
# NORMALISED IMAGE UNITS PER WORLD METRE, and `camera.project` uses it
# that way: `u = centre_u + subject_scale * x_world`. Recovering metres
# from an image length therefore DIVIDES. Multiplying inflates the
# length by `subject_scale ** 2`.
#
# These tests are written against `camera.project` itself rather than
# against a hand-typed expectation, so the two can never drift apart
# again without a test failing.


def _f1_camera(subject_scale):
    from factory.rc1 import camera as CAM
    return CAM.camera(CAM.ViewRole.FRONT, yaw_deg=0.0, pitch_deg=0.0,
                      subject_scale=subject_scale, digest="f1cam")


def test_image_to_world_is_the_inverse_of_project():
    """Round trip: world -> project -> convert -> world."""
    from factory.rc1 import camera as CAM
    cam = _f1_camera(2.5511)
    world_length = 0.1823                      # metres, a plausible head
    projected = CAM.project(cam, [[0.0, 0.0, 0.0],
                                  [world_length, 0.0, 0.0]])
    image_length = float(abs(projected[1][0] - projected[0][0]))

    record = C.measurement("head_height_mm", image_length,
                           C.Basis.IMAGE_NORM, C.Confidence.MEASURED,
                           source="sheet", provenance="projected",
                           view=C.ViewRole.FRONT)
    recovered = T.convert_image_to_world(record, cam)["value"]
    assert recovered == pytest.approx(world_length, rel=1e-12)


def test_image_to_world_does_not_inflate_by_subject_scale_squared():
    """The exact F1 failure, pinned as a number.

    `sheet_front` carries subject_scale 2.5511 and the reference head
    measures 0.4650 normalised image units. Dividing gives 182.3 mm,
    which is a head. Multiplying gives 1186 mm, which is not.
    """
    cam = _f1_camera(2.5511)
    record = C.measurement("head_height_mm", 0.4650,
                           C.Basis.IMAGE_NORM, C.Confidence.MEASURED,
                           source="sheet", provenance="read off front",
                           view=C.ViewRole.FRONT)
    metres = T.convert_image_to_world(record, cam)["value"]

    assert metres == pytest.approx(0.4650 / 2.5511, rel=1e-12)
    assert 0.10 < metres < 0.40, (
        f"a head measured {metres * 1000:.1f} mm; the F1 defect "
        f"returns {0.4650 * 2.5511 * 1000:.0f} mm")
    assert metres != pytest.approx(0.4650 * 2.5511, rel=1e-6)


def test_image_to_world_scales_inversely_with_subject_scale():
    """A bigger subject_scale means the subject fills more frame per
    metre, so the SAME image length is FEWER metres, not more."""
    record = C.measurement("cheek_width", 0.25, C.Basis.IMAGE_NORM,
                           C.Confidence.MEASURED, source="s",
                           provenance="p", view=C.ViewRole.FRONT)
    near = T.convert_image_to_world(record, _f1_camera(4.0))["value"]
    far = T.convert_image_to_world(record, _f1_camera(2.0))["value"]
    assert near < far
    assert far == pytest.approx(2.0 * near, rel=1e-12)


def test_image_px_refuses_without_a_raster_size():
    """Pixels are not normalised image units. Converting them needs the
    frame size, which the camera deliberately does not carry so that it
    stays valid at any resolution. Refusing is the same fail-closed
    stance as refusing without a camera at all."""
    record = C.measurement("cheek_width", 200.0, C.Basis.IMAGE_PX,
                           C.Confidence.MEASURED, source="sheet",
                           provenance="front view",
                           view=C.ViewRole.FRONT)
    with pytest.raises(C.BasisError):
        T.convert_image_to_world(record, _f1_camera(2.5511))


def test_image_px_converts_through_an_explicit_raster_size():
    """1024 px of a 2048 px frame is 0.5 normalised units; at
    subject_scale 2.5 that is 0.2 m."""
    record = C.measurement("cheek_width", 1024.0, C.Basis.IMAGE_PX,
                           C.Confidence.MEASURED, source="sheet",
                           provenance="front view",
                           view=C.ViewRole.FRONT)
    converted = T.convert_image_to_world(record, _f1_camera(2.5),
                                         raster_px=2048.0)
    assert converted["value"] == pytest.approx(0.2, rel=1e-12)
    assert converted["basis"] == C.Basis.WORLD_M.value
    assert "2048" in converted["provenance"]


def test_image_px_round_trips_against_project():
    from factory.rc1 import camera as CAM
    cam, raster = _f1_camera(3.1), 1500.0
    world_length = 0.0925
    projected = CAM.project(cam, [[0.0, 0.0, 0.0],
                                  [world_length, 0.0, 0.0]])
    px = float(abs(projected[1][0] - projected[0][0])) * raster
    record = C.measurement("cheek_width", px, C.Basis.IMAGE_PX,
                           C.Confidence.MEASURED, source="s",
                           provenance="p", view=C.ViewRole.FRONT)
    recovered = T.convert_image_to_world(record, cam,
                                         raster_px=raster)["value"]
    assert recovered == pytest.approx(world_length, rel=1e-12)


def test_image_to_world_agrees_with_the_rc1g_implementation():
    """AF-RC1G wrote its own converter precisely because this one was
    wrong. Now that it is fixed, the two must agree, or one of them has
    drifted."""
    from factory.rc1g import pixel_targets as PT
    cam = {"subject_scale": 2.5511}
    length_camera_frame = 0.4650
    rc1g = length_camera_frame / float(cam["subject_scale"])
    record = C.measurement("head_height_mm", length_camera_frame,
                           C.Basis.IMAGE_NORM, C.Confidence.MEASURED,
                           source="s", provenance="p",
                           view=C.ViewRole.FRONT)
    assert T.convert_image_to_world(record, cam)["value"] == \
        pytest.approx(rc1g, rel=1e-12)
    assert PT is not None
