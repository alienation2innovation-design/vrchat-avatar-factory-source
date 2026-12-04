"""The four negative fixtures Gary named, and the trap on either side.

Two levels. A render allow-list is ONE logical subject in ONE tile; a
board manifest pairs two separately rendered tiles. So this suite has to
prove both directions at once: a multi-object candidate character PASSES
(because "exactly one object" would have refused the real avatar), and
target-plus-candidate in one scene is REFUSED (because that is the thing
that actually breaks a comparison).
"""
from __future__ import annotations

import pytest

from factory.qa import allowlist as A

CANDIDATE = ("Beeruz_Body", "LeftEye", "RightEye",
             "Beeruz_TeethUpper", "Beeruz_TeethLower", "Beeruz_Tongue")

OWNER = dict.fromkeys(CANDIDATE, "candidate")
OWNER.update({
    "Mesh_0": "meshy-target",
    "meshy_target_Mesh_0": "meshy-target",
    "cand_hand_left": "candidate",
    "cand_hand_right": "candidate",
    "cand_claws": "candidate",
})


# --- a render cannot start without one -----------------------------------

def test_a_render_with_no_allow_list_is_refused():
    with pytest.raises(A.AllowListError):
        A.require(None, ["Beeruz_Body"], subject="candidate",
                  tile="whole-character", subject_of=OWNER)


def test_an_unknown_tile_or_subject_is_refused():
    assert A.refusals(["Beeruz_Body"], ["Beeruz_Body"], subject="candidate",
                      tile="left-nostril", subject_of=OWNER)
    assert A.refusals(["Beeruz_Body"], ["Beeruz_Body"], subject="reference",
                      tile="whole-character", subject_of=OWNER)


# --- a logical subject may hold many objects -----------------------------

def test_a_valid_multi_object_candidate_character_passes():
    """GARY'S THIRD NEGATIVE TEST, in the positive direction.

    The candidate is body + eyes + teeth + tongue. That is ONE subject,
    and a rule that refused it would be a rule against the avatar.
    """
    assert A.refusals(CANDIDATE, CANDIDATE, subject="candidate",
                      tile="whole-character", subject_of=OWNER) == []


def test_a_whole_character_tile_does_not_demand_a_single_object():
    problems = A.refusals(CANDIDATE, CANDIDATE, subject="candidate",
                          tile="whole-character", subject_of=OWNER)
    assert not any("exactly one" in p for p in problems)


def test_require_returns_the_visible_set_it_accepted():
    assert A.require(CANDIDATE, CANDIDATE, subject="candidate",
                     tile="whole-character",
                     subject_of=OWNER) == sorted(CANDIDATE)


# --- but never two subjects in one scene ---------------------------------

def test_target_plus_candidate_visible_together_is_refused():
    """GARY'S FIRST NEGATIVE TEST. A tile renders one subject; the board
    pairs two tiles rendered separately."""
    both = list(CANDIDATE) + ["meshy_target_Mesh_0"]
    problems = A.refusals(both, both, subject="candidate",
                          tile="whole-character", subject_of=OWNER)
    assert any("two subjects in one scene" in p for p in problems)


def test_the_other_subject_is_refused_even_when_it_is_allow_listed():
    """Declaring the contamination does not legalise it."""
    problems = A.refusals(["Mesh_0", "Beeruz_Body"], ["Mesh_0", "Beeruz_Body"],
                          subject="meshy-target", tile="whole-character",
                          subject_of=OWNER)
    assert any("two subjects in one scene" in p for p in problems)


def test_an_object_with_no_declared_owner_is_refused():
    """A deny-list-by-prefix selector un-hid two master instances and
    rendered four arms. Membership is declared."""
    problems = A.refusals(["Beeruz_Body", "af_tmp"], ["Beeruz_Body", "af_tmp"],
                          subject="candidate", tile="whole-character",
                          subject_of=OWNER)
    assert any("af_tmp" in p and "declared owner" in p for p in problems)


# --- hand tiles are single-object ----------------------------------------

def test_unrelated_body_eyes_and_tongue_in_a_hand_tile_are_refused():
    """GARY'S SECOND NEGATIVE TEST: the real contamination, replayed."""
    problems = A.refusals(
        ["cand_hand_left"],
        ["cand_hand_left", "Beeruz_Body", "LeftEye", "Beeruz_Tongue"],
        subject="candidate", tile="hand", subject_of=OWNER)
    assert any("Beeruz_Body" in p for p in problems)
    assert any("LeftEye" in p for p in problems)
    assert any("Beeruz_Tongue" in p for p in problems)


def test_a_hand_tile_holding_two_hands_is_refused():
    problems = A.refusals(["cand_hand_left", "cand_hand_right"],
                          ["cand_hand_left", "cand_hand_right"],
                          subject="candidate", tile="hand", subject_of=OWNER)
    assert any("exactly one object" in p for p in problems)


def test_a_clean_hand_tile_passes():
    assert A.refusals(["cand_hand_left"], ["cand_hand_left"],
                      subject="candidate", tile="hand", subject_of=OWNER) == []


def test_an_allow_listed_object_that_never_rendered_is_refused():
    """The other direction: a tile that silently lost a subject object is
    not the tile the manifest says it is."""
    problems = A.refusals(["cand_hand_left", "cand_claws"],
                          ["cand_hand_left"], subject="candidate",
                          tile="hand", subject_of=OWNER)
    assert any("did not render" in p for p in problems)


def test_an_empty_hand_tile_is_refused():
    problems = A.refusals(["cand_hand_left"], [], subject="candidate",
                          tile="hand", subject_of=OWNER)
    assert problems


# --- the module cannot be talked into anything ---------------------------

def test_this_module_has_no_way_to_say_anyone_saw_a_tile():
    text = (A.__doc__ or "") + " ".join(dir(A))
    for word in ("shown", "seen", "approve", "gary"):
        assert word not in [n.lower() for n in dir(A)], word
    assert "record_shown" not in text


# --- an annotation is not a second subject object ------------------------

def test_a_seam_curve_drawn_on_a_hand_does_not_make_it_two_hands():
    """A cross-section diagnostic draws the selected curve ON the surface
    it was cut from. That is one hand with a line on it."""
    owner = dict(OWNER, af_seam_wrist_left="candidate")
    assert A.refusals(["cand_hand_left", "af_seam_wrist_left"],
                      ["cand_hand_left", "af_seam_wrist_left"],
                      subject="candidate", tile="cross-section",
                      subject_of=owner,
                      annotations=("af_seam_wrist_left",)) == []


def test_the_exemption_is_from_the_count_and_from_nothing_else():
    """The contaminated board was real geometry from the same subject.
    Calling it an annotation must not excuse it being unlisted."""
    owner = dict(OWNER, af_seam_wrist_left="candidate")
    problems = A.refusals(["cand_hand_left"],
                          ["cand_hand_left", "af_seam_wrist_left"],
                          subject="candidate", tile="cross-section",
                          subject_of=owner,
                          annotations=("af_seam_wrist_left",))
    assert any("not on the allow-list" in p for p in problems)


def test_an_annotation_declared_but_never_allow_listed_is_refused():
    owner = dict(OWNER, af_seam_wrist_left="candidate")
    problems = A.refusals(["cand_hand_left"], ["cand_hand_left"],
                          subject="candidate", tile="cross-section",
                          subject_of=owner,
                          annotations=("af_seam_wrist_left",))
    assert any("not on the allow-list" in p for p in problems)


def test_an_annotation_does_not_excuse_a_second_real_object():
    """On a COUNTED tile. A cross-section is framing, not a count."""
    owner = dict(OWNER, af_seam_wrist_left="candidate")
    problems = A.refusals(
        ["cand_hand_left", "cand_hand_right", "af_seam_wrist_left"],
        ["cand_hand_left", "cand_hand_right", "af_seam_wrist_left"],
        subject="candidate", tile="hand", subject_of=owner,
        annotations=("af_seam_wrist_left",))
    assert any("shows exactly one object" in p for p in problems)
    assert any("annotations" in p for p in problems)


def test_a_cross_section_of_the_whole_candidate_is_one_subject():
    """A neck section shows body + eyes + teeth + tongue. Refusing that
    would be "exactly one object per tile" all over again."""
    owner = dict(OWNER, af_seam_neck="candidate")
    allowed = list(CANDIDATE) + ["af_seam_neck"]
    assert A.refusals(allowed, allowed, subject="candidate",
                      tile="cross-section", subject_of=owner,
                      annotations=("af_seam_neck",)) == []


def test_an_annotation_still_may_not_belong_to_the_other_subject():
    owner = dict(OWNER, af_seam_wrist_left="meshy-target")
    problems = A.refusals(["cand_hand_left", "af_seam_wrist_left"],
                          ["cand_hand_left", "af_seam_wrist_left"],
                          subject="candidate", tile="cross-section",
                          subject_of=owner,
                          annotations=("af_seam_wrist_left",))
    assert any("two subjects in one scene" in p for p in problems)
