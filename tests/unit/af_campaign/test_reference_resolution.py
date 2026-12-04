"""Resolving a campaign's ordered references — and refusing to.

Each test here names a way the wrong pixels could reach a paid
generator. None of them is a warning.
"""

from __future__ import annotations

import copy

import pytest

from factory.generation import campaign_refs as REFS
from factory.generation.reference import EXCLUDED_SHA256

ORDER = ["figure_front", "figure_profile", "figure_three_quarter",
         "figure_back"]


def resolve(campaign, pack_dir, pack, **kw):
    return REFS.resolve_references(campaign, pack_dir, pack=pack, **kw)


# -- the happy path, measured -----------------------------------------


def test_the_committed_campaign_resolves(campaign, pack_dir, pack):
    resolved = resolve(campaign, pack_dir, pack)
    assert list(resolved.ordered_view_ids) == ORDER
    assert len(resolved.views) == 4
    assert all(v.alpha_cut for v in resolved.views)
    assert all(v.channels == 4 for v in resolved.views)


def test_the_rgba_variant_is_what_is_sent(campaign, pack_dir, pack):
    """The 3-channel crop carries the concept-sheet backdrop. Sending it
    teaches the generator that the character has a rectangle of paper
    welded to his shoulder."""
    resolved = resolve(campaign, pack_dir, pack)
    assert resolved.variant == "rgba"
    for view in resolved.views:
        assert view.path.name.endswith("_rgba.png")


def test_the_campaign_pins_match_the_rebuilt_crops(campaign, pack_dir, pack):
    """The pin is against the RGBA bytes, and it holds today."""
    resolved = resolve(campaign, pack_dir, pack)
    pinned = campaign["reference"]["expected_view_digests"]
    for view in resolved.views:
        assert pinned[view.view_id] == view.sha256


def test_the_measured_registration_matches_the_briefed_numbers(
        campaign, pack_dir, pack):
    """Asserted, not assumed. If a future pack breaks it, refuse."""
    resolved = resolve(campaign, pack_dir, pack)
    figure = resolved.registration["per_family"]["figure"]
    assert figure["shares_one_span"] is True
    assert (figure["y0"], figure["y1"]) == (109, 853)
    assert figure["heights"] == [744]
    assert sorted(figure["widths"]) == sorted([277, 257, 241, 266])
    assert resolved.registration["resampling"] == "none"


def test_the_payload_is_well_inside_our_own_caps(campaign, pack_dir, pack):
    resolved = resolve(campaign, pack_dir, pack)
    assert resolved.caps["source"] == "OURS"
    assert resolved.total_base64_bytes < resolved.caps[
        "max_request_base64_bytes"]
    assert 2_100_000 < resolved.total_base64_bytes < 2_250_000


# -- ordering ----------------------------------------------------------


def test_order_is_preserved_and_never_sorted(campaign, pack_dir, pack):
    """Alphabetical order would be back, front, profile, three_quarter.
    The campaign's order is front, profile, three_quarter, back."""
    resolved = resolve(campaign, pack_dir, pack)
    ids = list(resolved.ordered_view_ids)
    assert ids == ORDER
    assert ids != sorted(ids)
    digests = list(resolved.ordered_view_digests)
    assert digests == [campaign["reference"]["expected_view_digests"][v]
                       for v in ids]


def test_reordering_changes_the_reference_digest(campaign, pack_dir, pack):
    """A reordered pack is a genuinely different request. If it hashed
    the same, two different generations would share one slot."""
    first = resolve(campaign, pack_dir, pack).reference_digest()
    swapped = copy.deepcopy(campaign)
    swapped["reference"]["ordered_view_ids"] = [
        "figure_front", "figure_three_quarter", "figure_profile",
        "figure_back"]
    second = resolve(swapped, pack_dir, pack).reference_digest()
    assert first != second


def test_index_zero_must_be_a_front_view(campaign, pack_dir, pack):
    campaign["reference"]["ordered_view_ids"] = [
        "figure_profile", "figure_front", "figure_three_quarter",
        "figure_back"]
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack)
    assert any("AUTHORITATIVE front view" in r
               for r in excinfo.value.reasons), excinfo.value.reasons


def test_a_head_front_view_also_counts_as_front(campaign, pack_dir, pack):
    """Front-ness is read from the pack, not from a hardcoded name."""
    campaign["reference"]["ordered_view_ids"] = ["sheet_front",
                                                 "sheet_profile"]
    campaign["reference"]["expected_view_digests"] = {}
    resolved = resolve(campaign, pack_dir, pack)
    assert resolved.views[0].is_front is True


# -- the refusals ------------------------------------------------------


def test_an_unknown_view_is_refused_and_lists_what_exists(campaign, pack_dir,
                                                          pack):
    campaign["reference"]["ordered_view_ids"] = ["figure_frnot",
                                                 "figure_profile"]
    campaign["reference"]["expected_view_digests"] = {}
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack)
    reasons = " ".join(excinfo.value.reasons)
    assert "figure_frnot" in reasons and "figure_front" in reasons


@pytest.mark.parametrize("count", [0, 5])
def test_too_few_and_too_many_views_are_refused(campaign, pack_dir, pack,
                                                count):
    campaign["reference"]["ordered_view_ids"] = ORDER[:count] or []
    if count == 5:
        campaign["reference"]["ordered_view_ids"] = ORDER + ["sheet_front"]
    campaign["reference"]["expected_view_digests"] = {}
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack)
    assert any("between 1 and 4" in r for r in excinfo.value.reasons), \
        excinfo.value.reasons


def test_a_digest_mismatch_is_a_refusal_not_a_warning(campaign, pack_dir,
                                                      pack):
    campaign["reference"]["expected_view_digests"]["figure_front"] = "0" * 64
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack)
    reasons = " ".join(excinfo.value.reasons)
    assert "REFUSING" in reasons
    assert "approved" in reasons


def test_a_pin_on_a_view_that_is_never_sent_is_refused(campaign, pack_dir,
                                                       pack):
    """A pin protecting nothing hides the fact that the pinned view was
    dropped from the send order."""
    campaign["reference"]["expected_view_digests"]["sheet_closeup"] = "a" * 64
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack)
    assert any("protects nothing" in r for r in excinfo.value.reasons)


def test_alpha_cut_false_is_refused_when_required(campaign, pack_dir,
                                                  broken_pack):
    for entry in broken_pack["views"]:
        if entry["view"] == "figure_profile":
            entry["alpha_cut"] = False
            entry["alpha_cut_reason"] = "the cut did not hold across the band"
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, broken_pack)
    reasons = " ".join(excinfo.value.reasons)
    assert "figure_profile" in reasons
    assert "concept-sheet backdrop" in reasons


def test_alpha_cut_false_is_allowed_when_not_required(campaign, pack_dir,
                                                      broken_pack):
    """The flag has to actually gate something, or it means nothing."""
    campaign["reference"]["require_alpha_cut"] = False
    for entry in broken_pack["views"]:
        if entry["view"] == "figure_profile":
            entry["alpha_cut"] = False
    resolved = resolve(campaign, pack_dir, broken_pack)
    assert resolved.views[1].alpha_cut is False


def test_the_pack_and_its_own_outputs_must_agree(campaign, pack_dir,
                                                 broken_pack):
    for entry in broken_pack["views"]:
        if entry["view"] == "figure_back":
            entry["outputs"]["rgba"]["sha256"] = "b" * 64
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, broken_pack)
    assert any("disagree" in r for r in excinfo.value.reasons)


def test_a_missing_file_is_refused(campaign, pack_dir, broken_pack):
    for entry in broken_pack["views"]:
        if entry["view"] == "figure_back":
            entry["outputs"]["rgba"]["path"] = "not_written.png"
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, broken_pack)
    assert any("missing from the built pack" in r
               for r in excinfo.value.reasons)


# -- the excluded image ------------------------------------------------


def test_an_excluded_digest_matching_a_sent_image_is_refused(
        campaign, pack_dir, pack):
    """Declare a sent crop's own hash as excluded: it must refuse."""
    resolved = resolve(campaign, pack_dir, pack)
    victim = resolved.views[0].sha256
    campaign["rights"]["excluded_view_digests"] = [EXCLUDED_SHA256, victim]
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack)
    assert any("EXCLUDED image" in r for r in excinfo.value.reasons)


def test_a_pack_claiming_the_excluded_image_reached_it_is_refused(
        campaign, pack_dir, broken_pack):
    for entry in broken_pack["excluded_views_proven_absent"]:
        entry["appears_as_any_view_source"] = True
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, broken_pack)
    assert any("reached it" in r for r in excinfo.value.reasons)


def test_a_pack_that_simply_omits_the_proof_is_refused(campaign, pack_dir,
                                                       broken_pack):
    """A future builder must not pass by leaving the section out."""
    broken_pack["excluded_views_proven_absent"] = []
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, broken_pack)
    assert any("cannot be made" in r for r in excinfo.value.reasons)


def test_the_proof_is_carried_into_the_record(campaign, pack_dir, pack):
    resolved = resolve(campaign, pack_dir, pack)
    proof = resolved.excluded_proof
    assert EXCLUDED_SHA256 in proof["checked_digests"]
    assert proof["excluded_intersects_payload"] == []
    assert proof["sheet_sha256_is_excluded"] is False
    assert any(e["sha256"] == EXCLUDED_SHA256
               for e in proof["pack_proof_entries"])


# -- registration ------------------------------------------------------


def test_a_broken_vertical_registration_is_refused_not_stretched(
        campaign, pack_dir, broken_pack):
    for entry in broken_pack["views"]:
        if entry["view"] == "figure_profile":
            entry["crop"]["y0"] = 120
            entry["crop"]["y1"] = 860
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, broken_pack)
    reasons = " ".join(excinfo.value.reasons)
    assert "do not share one vertical span" in reasons
    assert "Refusing rather than resizing" in reasons


def test_registration_is_measured_per_family(campaign, pack_dir, pack):
    """Head crops and figure crops are not comparable to each other; a
    head campaign must not be refused because it is not a figure one."""
    campaign["reference"]["ordered_view_ids"] = ["sheet_front",
                                                 "sheet_profile",
                                                 "sheet_back"]
    campaign["reference"]["expected_view_digests"] = {}
    resolved = resolve(campaign, pack_dir, pack)
    head = resolved.registration["per_family"]["head"]
    assert head["shares_one_span"] is True
    assert (head["y0"], head["y1"]) == (118, 300)


# -- caps --------------------------------------------------------------


def test_a_per_image_cap_refuses(campaign, pack_dir, pack):
    caps = dict(REFS.DEFAULT_CAPS, max_image_base64_bytes=1000)
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack, caps=caps)
    assert any("per-image cap" in r for r in excinfo.value.reasons)
    assert len([r for r in excinfo.value.reasons
                if "per-image cap" in r]) == 4


def test_a_request_cap_refuses(campaign, pack_dir, pack):
    caps = dict(REFS.DEFAULT_CAPS, max_request_base64_bytes=1_000_000)
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        resolve(campaign, pack_dir, pack, caps=caps)
    assert any("per-request cap" in r for r in excinfo.value.reasons)


def test_our_caps_are_recorded_as_ours(campaign, pack_dir, pack):
    """A bound we invented must never be attributed to the vendor."""
    resolved = resolve(campaign, pack_dir, pack)
    assert resolved.caps["source"] == "OURS"
    assert "recorded as ours" in resolved.caps["note"]


# -- the portable digest ------------------------------------------------


def test_the_reference_digest_is_path_free(campaign, pack_dir, pack):
    """The pack's own content_digest is NOT portable: it includes a
    package digest computed over absolute filesystem paths. The digest
    a slot fingerprint uses must not move when the checkout moves."""
    import json as _json

    resolved = resolve(campaign, pack_dir, pack)
    moved = copy.deepcopy(pack)
    moved["content_digest"] = "f" * 64
    moved["reference_gate"]["package_digest"] = "e" * 64
    moved_resolved = resolve(campaign, pack_dir, moved)
    assert moved_resolved.reference_digest() == resolved.reference_digest()
    assert moved_resolved.pack_content_digest != resolved.pack_content_digest
    blob = _json.dumps(REFS.reference_order_record(resolved))
    assert str(pack_dir) not in blob


def test_the_reference_digest_moves_with_the_bytes(campaign, pack_dir,
                                                   broken_pack):
    """It must be sensitive to what it claims to identify."""
    baseline = resolve(campaign, pack_dir, broken_pack).reference_digest()
    broken_pack["sheet"]["sha256"] = "c" * 64
    assert resolve(campaign, pack_dir,
                   broken_pack).reference_digest() != baseline


def test_the_redacted_image_line_carries_no_bytes(campaign, pack_dir, pack):
    resolved = resolve(campaign, pack_dir, pack)
    line = REFS.redacted_image_line(resolved.views[0])
    assert "figure_front" in line
    assert resolved.views[0].sha256[:8] in line
    assert str(resolved.views[0].file_bytes) in line
    assert len(line) < 100


def test_the_order_record_states_the_caveat_rather_than_hiding_it(
        campaign, pack_dir, pack):
    record = REFS.reference_order_record(resolve(campaign, pack_dir, pack))
    assert "NOT portable" in record["pack_content_digest_caveat"]
    assert record["approves"].startswith("NOTHING")
    assert record["resizing"].startswith("none")
