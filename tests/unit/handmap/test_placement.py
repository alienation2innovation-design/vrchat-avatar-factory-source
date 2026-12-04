"""The replayed placement's two decisions, both of which were wrong.

Every fixture here is a NEGATIVE one in the `record_not_live` spirit:
the shapes below are the shapes that DID fool `lord_z_digit_rig`, held
against the functions that must no longer be fooled by them.
"""
import pytest

from factory.handmap import placement as pl


# --------------------------------------------------------------- sides
def test_a_capitalised_part_side_is_the_same_side_as_a_lowercase_connector():
    """The defect, stated as a test.

    `--part-side Right` against a connector whose `side` is `"right"`
    must NOT reflect. The stage compared the raw strings and mirrored
    hand4-a onto the right wrist, 53.878 mm from the hand on the body.
    """
    assert pl.reflection_required("Right", "right") is False
    assert pl.reflection_required("right", "right") is False
    assert pl.reflection_required("  RIGHT  ", "right") is False


def test_the_other_hand_is_still_reflected():
    assert pl.reflection_required("Right", "left") is True
    assert pl.reflection_required("Left", "right") is True


def test_a_value_that_is_not_a_side_raises_rather_than_comparing_unequal():
    """`"R"` must not quietly mean "the other hand"."""
    for bad in ("R", "", "rightish", None, 1, True):
        with pytest.raises(ValueError) as exc:
            pl.reflection_required(bad, "right")
        assert "side" in str(exc.value)


def test_the_connector_side_is_checked_too():
    with pytest.raises(ValueError) as exc:
        pl.reflection_required("Right", "starboard")
    assert "connector side" in str(exc.value)


# ---------------------------------------------------------- the band
def _connector(digest="cef21f4d"):
    return {"content_digest": digest, "side": "right",
            "collar": {"overlap_depth_mm": 46.0}}


def _correction(end_mm=72.0, digest="cef21f4d"):
    return ({"schema": "af-wrist-correction/1",
             "parameters": {"end_mm": end_mm, "peak_mm": 46.0, "flare": 0.08}},
            {"content_digest": digest, "side": "right"})


def test_the_band_is_the_one_the_approved_correction_actually_edited():
    """72.0 mm, not the 46.0 mm collar.

    These are the committed numbers from
    `0.4.3-left-correction/correction.json`.
    """
    correction, conn = _correction()
    assert pl.correction_band_m(correction, _connector(), conn) == 0.072


def test_a_band_from_the_other_wrist_is_refused():
    correction, conn = _correction(digest="bfb66f41")
    with pytest.raises(ValueError) as exc:
        pl.correction_band_m(correction, _connector(), conn)
    assert "not a band on the other" in str(exc.value)


def test_a_connector_with_no_digest_cannot_authorise_a_band():
    correction, conn = _correction()
    with pytest.raises(ValueError):
        pl.correction_band_m(correction, {"content_digest": None}, conn)


def test_only_a_wrist_correction_record_may_widen_the_exclusion():
    correction, conn = _correction()
    correction["schema"] = "af-region-assembly/1"
    with pytest.raises(ValueError) as exc:
        pl.correction_band_m(correction, _connector(), conn)
    assert "af-wrist-correction/1" in str(exc.value)


@pytest.mark.parametrize("end_mm", [None, "72", True, -1.0, 0.0])
def test_an_unusable_end_mm_raises_instead_of_excluding_nothing(end_mm):
    correction, conn = _correction()
    correction["parameters"]["end_mm"] = end_mm
    with pytest.raises(ValueError):
        pl.correction_band_m(correction, _connector(), conn)


# ------------------------------------------------------- the exclusion
def test_the_exclusion_clears_the_further_of_the_collar_and_the_correction():
    assert pl.excluded_station_m(0.046, 0.002, 0.072) == pytest.approx(0.074)


def test_a_correction_narrower_than_the_collar_does_not_shrink_it():
    assert pl.excluded_station_m(0.046, 0.002, 0.020) == pytest.approx(0.048)


def test_without_a_correction_the_exclusion_is_what_it_always_was():
    """The defaults must not move for a run that supplies no correction."""
    assert pl.excluded_station_m(0.046, 0.002) == pytest.approx(0.048)


def test_a_negative_distance_is_refused():
    with pytest.raises(ValueError):
        pl.excluded_station_m(-0.001, 0.002)
    with pytest.raises(ValueError):
        pl.excluded_station_m(0.046, 0.002, -0.001)
