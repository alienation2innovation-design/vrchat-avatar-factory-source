"""Lesson seq 65 (event 27da230b-33f2-5b48-83e4-412c868dd42f), negative.

Failure mode: a pinch search with tied and omitted controls, one start and
an unvalidated contact measure found a ~6 mm gap, and the Lead concluded
the approved hand "cannot pinch" and handed Gary the decision -- while
the same candidate reached 0.000 mm with complete controls.

`handprobe.evaluate` already refuses to judge contact when the measure's
controls failed (UNVALIDATED). What the existing citation does not pin is
the CONCLUSION: that the 6 mm figure is never stated as the hand's limit
while the measure is unvalidated, that a missing `validated` is not a
pass, and that nothing in the verdict is a decision somebody owes. The
multi-start requirement is not implemented and needs
`factory/motion/handprobe.py` (owned elsewhere): strict xfail.
"""
from __future__ import annotations

import pytest

from factory.motion import handprobe as H
from tests.unit.motion.test_hand_probe_plan import (FBX, REPO,
                                                    _replay_manifest, _report)

pytestmark = pytest.mark.record_not_live

#: The retracted reading, reduced: ~6 mm apart, nothing penetrating.
SIX_MM = {"gap_mm": 6.0, "penetration_mm": 0.0}


@pytest.fixture
def five():
    return H.hand_plan(REPO, _replay_manifest()), "a" * 64


def _six_mm_report(plan, sha, *, validated):
    r = _report(plan, sha)
    side = r["pinch"]["sides"]["Left"]
    side["best"].update(SIX_MM)
    for st in side["refined_starts"]:
        st.update(SIX_MM)
    if validated is None:
        side.pop("validated", None)
    else:
        side["validated"] = validated
    side["controls"] = {"passed": bool(validated),
                        "inside_ok": "41/77", "outside_ok": "77/77"}
    return r


@pytest.mark.parametrize("validated", [False, None, "true", 1])
def test_an_unvalidated_six_mm_search_is_not_stated_as_the_hands_limit(
        five, validated):
    """THE 2026-09-27 SHAPE. The measure failed its own known-answer
    controls, so the gap is not a fact about the hand."""
    plan, sha = five
    v = H.evaluate(_six_mm_report(plan, sha, validated=validated), plan, sha,
                   {"fbx_sha256": FBX})
    left = [f for f in v["failures"] if f.startswith("Left")]
    assert any("UNVALIDATED" in f for f in left), left
    assert not any("pads come within" in f for f in left), (
        "an unvalidated measure's gap was reported as the pinch distance")
    assert v["acceptance"] == "REJECTED"


def test_the_verdict_carries_no_decision_that_somebody_owes(five):
    plan, sha = five
    v = H.evaluate(_six_mm_report(plan, sha, validated=False), plan, sha,
                   {"fbx_sha256": FBX})
    keys = " ".join(v).lower()
    for word in ("gary", "decision", "owed", "ask", "human"):
        assert word not in keys, f"verdict grew a {word!r} field"
    text = " ".join(v["failures"]).lower()
    for claim in ("cannot pinch", "gary", "decide"):
        assert claim not in text


def test_positive_control_a_validated_six_mm_gap_is_reported(five):
    """So the absence above is the validation gate, not a silent reader."""
    plan, sha = five
    v = H.evaluate(_six_mm_report(plan, sha, validated=True), plan, sha,
                   {"fbx_sha256": FBX})
    assert any(f.startswith("Left pinch: pads come within 6.00")
               for f in v["failures"]), v["failures"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "needs factory/motion/handprobe.py (evaluate / pinch_selection): a "
    "single-start search is judged exactly like a multi-start one, so a "
    "negative result from one start is stated as the pinch distance; "
    "owned elsewhere (factory/motion/*)"))
def test_a_single_start_search_does_not_conclude_a_limit(five):
    plan, sha = five
    r = _six_mm_report(plan, sha, validated=True)
    assert len(r["pinch"]["sides"]["Left"]["refined_starts"]) == 1
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    left = [f for f in v["failures"] if f.startswith("Left")]
    assert not any("pads come within" in f for f in left), (
        "one start found 6 mm and the verdict states it as the distance")
    assert any("start" in f and ("multi" in f or "single" in f) for f in left)
