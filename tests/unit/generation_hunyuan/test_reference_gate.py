"""The provider must refuse an excluded reference, not merely avoid it.

The EXCLUDED_FROM_DESIGN_TARGET image sits visibly closer to a protected
character. The reference lane's builder cannot return it -- but this
provider is handed a pack it did not build, so it checks again. A pack
that declares an exclusion and then feeds the excluded image is exactly
the failure this gate exists for, and nothing downstream of generation
could ever detect it.
"""

from __future__ import annotations

import json

import pytest

from factory.generation.providers.hunyuan import provider, reference_input


def test_a_clean_pack_produces_no_refusals(sample_pack):
    assert reference_input.pack_refusals(
        sample_pack["pack"], root=sample_pack["root"]) == []


def test_a_view_derived_from_the_excluded_image_is_refused(sample_pack):
    pack = sample_pack["pack"]
    excluded_hash = pack["excluded_views_proven_absent"][0]["sha256"]
    pack["views"]["front"]["source_sha256"] = excluded_hash

    reasons = reference_input.pack_refusals(pack, root=sample_pack["root"])
    assert any("EXCLUDED_FROM_DESIGN_TARGET" in r for r in reasons)
    assert any("front" in r for r in reasons)


def test_a_view_that_IS_the_excluded_image_is_refused(sample_pack):
    pack = sample_pack["pack"]
    excluded_hash = pack["excluded_views_proven_absent"][0]["sha256"]
    pack["views"]["left"]["sha256"] = excluded_hash

    reasons = reference_input.pack_refusals(pack, root=sample_pack["root"])
    assert any("IS the excluded image" in r for r in reasons)


def test_a_pack_that_proves_no_exclusion_is_refused(sample_pack):
    """Silence is not proof. A pack must show the exclusion held."""
    pack = sample_pack["pack"]
    pack["excluded_views_proven_absent"] = []

    reasons = reference_input.pack_refusals(pack, root=sample_pack["root"])
    assert any("does not prove any exclusion" in r for r in reasons)


def test_a_missing_exclusion_key_is_refused(sample_pack):
    pack = sample_pack["pack"]
    del pack["excluded_views_proven_absent"]
    reasons = reference_input.pack_refusals(pack, root=sample_pack["root"])
    assert any("excluded_views_proven_absent" in r for r in reasons)


def test_the_two_rights_gates_are_not_compressed_into_one(sample_pack):
    """Commercial clearance is a separate gate from authorisation."""
    block = reference_input.RIGHTS_BLOCK
    assert block["neural_reconstruction_authorization"] == (
        "allowed from owned project reference")
    assert block["commercial_clearance"].startswith("PENDING")
    assert block["exact_reproduction"] is False
    assert block["reference_ownership"] == "OWNED_ORIGINAL"


def test_a_reinterpreted_rights_block_is_refused(sample_pack):
    pack = sample_pack["pack"]
    pack["rights"]["commercial_clearance"] = "CLEARED"
    reasons = reference_input.pack_refusals(pack, root=sample_pack["root"])
    assert any("will not reinterpret a rights record" in r
               for r in reasons)


def test_a_missing_rights_block_is_refused(sample_pack):
    pack = sample_pack["pack"]
    del pack["rights"]
    reasons = reference_input.pack_refusals(pack, root=sample_pack["root"])
    assert any("no rights block" in r for r in reasons)


def test_a_missing_view_file_is_refused(sample_pack):
    (sample_pack["root"] / "front.png").unlink()
    reasons = reference_input.pack_refusals(
        sample_pack["pack"], root=sample_pack["root"])
    assert any("is missing at" in r for r in reasons)


def test_load_pack_raises_a_refusal_carrying_every_reason(sample_pack):
    pack = sample_pack["pack"]
    pack["excluded_views_proven_absent"] = []
    del pack["rights"]
    (sample_pack["root"] / "reference_pack.json").write_text(
        json.dumps(pack), encoding="utf-8")

    with pytest.raises(reference_input.ReferenceRefusal) as excinfo:
        reference_input.load_pack(
            sample_pack["root"] / "reference_pack.json",
            root=sample_pack["root"])
    assert len(excinfo.value.reasons) >= 2


def test_conditioning_prefers_a_ready_alpha_cut_image(sample_pack):
    """The reference lane's `_rgba.png` wins over a raw crop."""
    pack = sample_pack["pack"]
    pack["views"]["front"]["rgba_path"] = "front_rgba.png"
    paths = reference_input.conditioning_paths(
        pack, root=sample_pack["root"])
    assert paths["front"]["image"].name == "front_rgba.png"
    assert paths["front"]["mask"] is None
    assert paths["left"]["image"].name == "left.png"


def test_conditioning_carries_a_separate_mask_when_that_is_the_shape(
        sample_pack):
    pack = sample_pack["pack"]
    pack["views"]["left"]["mask_path"] = "left_mask.png"
    paths = reference_input.conditioning_paths(
        pack, root=sample_pack["root"])
    assert paths["left"]["image"].name == "left.png"
    assert paths["left"]["mask"].name == "left_mask.png"


def test_absent_roles_are_absent_and_never_invented(sample_pack):
    paths = reference_input.conditioning_paths(
        sample_pack["pack"], root=sample_pack["root"])
    assert set(paths) == {"front", "left"}
    assert "back" not in paths


def test_the_provider_refuses_an_excluded_reference(sample_pack):
    pack = sample_pack["pack"]
    pack["views"]["front"]["source_sha256"] = \
        pack["excluded_views_proven_absent"][0]["sha256"]

    reasons = provider.refusals(
        pack=pack, pack_root=sample_pack["root"], verify_weights=False)
    assert any("EXCLUDED_FROM_DESIGN_TARGET" in r for r in reasons)


def test_the_fallback_names_the_roles_it_does_not_have():
    """A smaller pack must say so rather than impersonate the real one.

    The back view is the one that stops the model inventing a back, so
    its absence has to travel with the candidate rather than being
    noticed later by whoever is puzzled by the result.
    """
    absent = reference_input.FALLBACK_ROLES_ABSENT
    assert set(absent) == {"back", "right"}
    assert "reference lane" in absent["back"]
    assert set(reference_input.FALLBACK_ROLE_VIEWS) == {"front", "left"}
    assert set(absent) & set(reference_input.FALLBACK_ROLE_VIEWS) == set()


def test_every_unfilled_conditioning_slot_carries_a_reason():
    """No slot is silently empty, whichever mapping is used."""
    for mapping in (reference_input.FALLBACK_ROLE_VIEWS,
                    reference_input.FALLBACK_ROLE_VIEWS_CLOSEUP):
        absent = reference_input._roles_absent(mapping)
        filled = set(mapping)
        assert filled | set(absent) == set(
            reference_input.CONDITIONING_ROLES)
        assert filled & set(absent) == set()
        assert all(reason for reason in absent.values())


def test_the_left_slot_is_anatomical_and_derived_from_upstream():
    """Sides are ANATOMICAL, and this one was read, not assumed.

    A mis-assigned slot produces a plausible mesh that is wrong in a way
    no metric catches, so the derivation is recorded and asserted.
    """
    convention = reference_input.SLOT_CONVENTION
    assert "clockwise 90" in convention["verbatim"]
    assert convention["confidence"].startswith("MEASURED")
    assert "LEFT" in convention["conclusion"]
    assert reference_input.FALLBACK_ROLE_VIEWS["left"] == "SHEET_PROFILE"


def test_the_single_view_mapping_drops_the_profile_deliberately():
    mapping = reference_input.FALLBACK_ROLE_VIEWS_CLOSEUP
    assert mapping == {"front": "SHEET_CLOSEUP"}
    assert "left" in reference_input._roles_absent(mapping)
