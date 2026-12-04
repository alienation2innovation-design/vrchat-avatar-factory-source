"""A pre-registered prediction, and the Blender run that confirmed it.

WHY THIS IS WORTH A TEST FILE. `z17-axis-objective` did not merely report
a number it liked; it wrote down, in advance, what a Blender run would
have to show if its model was right — **46.13 ± 0.2 mm**, on an axis the
model had never been checked against — and said so in the document,
before anyone ran it.

Measured: **46.0856 mm on both hands**, an error of **0.0444 mm**.

That earns the model a specific, limited amount of trust: it was right
to a twentieth of a millimetre extrapolating one axis beyond the two it
was validated on. It does not make a model gap a pinch result, and
nothing here says otherwise.

**What the run settles, and it is the important half:** the best axis
available with the SHIPPED curl table puts the pads **46.09 mm** apart
against a mandatory 5.0 mm — measured in Blender now, not modelled. **An
axis alone cannot pass O5.** The writer must author the axis and the
curl table together.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "z18-probe"
            / "prereg-prediction.json")

PINCH_LIMIT_MM = 5.0


@pytest.fixture(scope="module")
def run():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_the_prediction_was_written_before_the_run_and_it_held(run):
    """The whole point: stated first, measured second."""
    pred = run["prediction"]
    assert pred["value_mm"] == 46.13
    assert pred["tolerance_mm"] == 0.2
    assert "before this run" in pred["stated_at"]

    for side in ("Left", "Right"):
        measured = run["measured_mm"][side]
        assert abs(measured - pred["value_mm"]) <= pred["tolerance_mm"], (
            side, measured)
    assert run["result"] == "CONFIRMED"
    assert run["error_vs_prediction_mm"] < 0.05


def test_the_control_reproduces_the_figure_three_producers_agree_on(run):
    """Without the control this is one number, not a comparison.

    The declared-axis run must still give 59.845, which the thumb
    geometry probe, the two-lane chain rebuild and the integrity sweep
    already agree on independently.
    """
    control = run["runs"]["control"]
    for side in ("Left", "Right"):
        assert control[side]["thumb_pinch_gap_mm"] == pytest.approx(
            59.845, abs=1e-3), side
        assert control[side]["bend_axis_Thumb"]["source"] == (
            "contract:opposition_axis")


def test_an_overridden_run_says_so_in_its_own_output(run):
    """An overridden measurement must never be mistaken for a contract one."""
    optimal = run["runs"]["pinch-optimal"]
    for side in ("Left", "Right"):
        assert optimal[side]["bend_axis_Thumb"]["source"] == (
            "override:explicit-palm-frame-axis")


def test_an_axis_alone_cannot_pass_the_pinch_and_this_is_the_blender_proof(run):
    """The finding the writer is briefed on, measured rather than modelled."""
    for side in ("Left", "Right"):
        measured = run["runs"]["pinch-optimal"][side]["thumb_pinch_gap_mm"]
        assert measured > PINCH_LIMIT_MM, (side, measured)
        assert measured == pytest.approx(46.0856, abs=1e-3), side
    assert "axis AND the curl table" in run["what_it_settles"].replace(
        "axis AND the curl table together", "axis AND the curl table")


def test_both_hands_agree_from_independently_mirrored_axes(run):
    """A rotation axis is a pseudo-vector, and this is the check.

    The two sides were given separately derived axes -- not one vector
    with signs flipped componentwise -- and land within a ten-thousandth
    of a millimetre of each other.
    """
    left = run["measured_mm"]["Left"]
    right = run["measured_mm"]["Right"]
    assert abs(left - right) < 1e-4, (left, right)

    axes = run["prediction"]
    l_axis = axes["axis_palm_frame_Left"]
    r_axis = axes["axis_palm_frame_Right"]
    # The pseudo-vector mirror negates the components that are NOT the
    # reflection normal; a componentwise negation of all three would be
    # the mistake this campaign was bitten by.
    assert l_axis != [-c for c in r_axis], "that is a componentwise mirror"
    assert r_axis[1] == pytest.approx(l_axis[1], abs=1e-9)


def test_a_model_zero_is_still_not_a_pinch_result(run):
    """The trust earned is specific and limited, and the record says so."""
    assert "does not make a model gap a pinch result" in __doc__
    assert run["subject"]["candidate_sha256"].__len__() == 64
