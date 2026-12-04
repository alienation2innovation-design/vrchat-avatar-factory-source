"""Which side of the palm Lord Zyvrax's thumb is actually on.

`z22-o4-trajectory` noticed it and correctly said it was outside its
scope. It is not outside the campaign's: **the thumb sits on the same
side of the palm as the little finger**, so reaching the index means
crossing the whole palm — and every remaining piece of work is trying to
make that motion read as an opposition.

**The claim is a relationship, not a coordinate**, and that is
deliberate. `palm_frame` flips S and N together per side, so a claim
about the *sign* of S would be a claim about the frame. A claim that
Thumb and Little are on one side and Index on the other survives any
convention — and it is identical on both hands to three decimals, so it
is not a per-side artefact either.

**This does not say the rig is wrong.** Zyvrax is stylised and already
measures non-human in several ways: his thumb is longer than his index
and his index is his shortest digit. Whether an ulnar-side thumb is a
defect or a design decision is Gary's.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "z22-thumb-side"
            / "thumb-side.json")
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")


@pytest.fixture(scope="module")
def finding():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _heads(side):
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))
    chain = rows["sides"][side]["rest_chain_palm_mm"]
    return ({d: chain[d][0]["head_palm"] for d in
             ("Thumb", "Index", "Middle", "Little")},
            chain["Thumb"][-1]["tail_palm"])


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_thumb_base_is_nearer_the_little_finger_than_the_index(side):
    """Measured from the fixture, not read out of the evidence file.

    A test that only re-reads the record it is guarding proves nothing.
    """
    heads, _ = _heads(side)
    to_index = abs(heads["Thumb"]["S"] - heads["Index"]["S"])
    to_little = abs(heads["Thumb"]["S"] - heads["Little"]["S"])
    assert to_little < to_index, (side, to_little, to_index)
    assert to_index == pytest.approx(52.338, abs=1e-3)
    assert to_little == pytest.approx(21.903, abs=1e-3)


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_thumb_tip_is_further_from_the_index_than_the_whole_hand_is_wide(side):
    """105.451 mm of lateral separation at rest, against a palm whose
    index-to-little span is 74.241 mm. The tip is not merely on the wrong
    side; it is beyond the little finger."""
    heads, tip = _heads(side)
    span = abs(heads["Index"]["S"] - heads["Little"]["S"])
    to_index = abs(tip["S"] - heads["Index"]["S"])
    assert span == pytest.approx(74.241, abs=1e-3)
    assert to_index == pytest.approx(105.451, abs=1e-3)
    assert to_index > span
    # And beyond the little knuckle, not between the digits.
    assert abs(tip["S"]) > abs(heads["Little"]["S"])


def test_the_finding_is_identical_on_both_hands(finding):
    """A per-side frame artefact would not mirror this cleanly."""
    left, right = finding["sides"]["Left"], finding["sides"]["Right"]
    for key in ("abs_S_thumb_base_to_Index", "abs_S_thumb_base_to_Little",
                "abs_S_thumb_tip_to_Index", "abs_S_thumb_tip_to_Little"):
        assert left[key] == right[key], key


def test_the_record_does_not_call_the_rig_wrong(finding):
    """The measurement is the Lead's; the judgement is Gary's.

    Pinned because it would be very easy for a later reader to turn
    "the thumb is on the ulnar side" into "the thumb is misplaced".
    """
    note = finding["what_it_does_NOT_establish"]
    assert "does not establish that the rig is wrong" in note
    assert "is Gary's" in note
