"""The pad coordinates the pool rescore could not obtain.

`z23-pool-rescore` scored **zero** of 81,936 rows PASS or FAIL. Not
because the rig failed — because `endpoint_surface_gap_mm` is a REQUIRED
fact, it is a minimum over PAIRS of pad vertices, and the
`{side}IndexDistal` pad **coordinates do not exist outside Blender**.
`z22-pads` published the ids, the per-half counts and the rest-centroid
gap; everything except the positions. So every row carried
`provenance_incomplete` and the only available verdict was `STOP`.

One read-only Blender run closes it, and this file pins the result.

**THE CROSS-CHECK IS THE POINT.** The probe imports
`thumbprobe.choose_pads` rather than reimplementing pad membership, and
re-emits the ids next to the coordinates so the new extraction can be
compared with the published one instead of trusted. It reproduces it
exactly: same candidate sha256, byte-identical id lists, and the same
centroid gaps to four decimals — **109.9018 mm** and **110.185 mm**.

A reimplementation that agreed today and drifted later is precisely how
a pad set would quietly become a different pad set, so the agreement is
asserted here rather than assumed.

**And the coordinates say plainly what the campaign has been circling.**
On both hands the thumb pad sits at **42–59 mm** in N while the index
pad sits at **6.4–9.7 mm**. The thumb starts tens of millimetres volar
of the target it is supposed to oppose, which is the same fact
`z22-o4-calibration` reached from the trajectory side — "every feasible
configuration ENDS BELOW where it started in N" — and the thumb-side
measurement reached from the anatomy side.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
COORDS = (REPO_ROOT / "docs" / "r14" / "evidence" / "z24-pad-coordinates"
          / "pad-coordinates.json")
PUBLISHED = (REPO_ROOT / "docs" / "r14" / "evidence" / "z22-pads"
             / "pad-sets.json")
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")

SIDES = ("Left", "Right")


@pytest.fixture(scope="module")
def coords():
    return json.loads(COORDS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def published():
    return json.loads(PUBLISHED.read_text(encoding="utf-8"))


def test_it_is_the_same_candidate(coords, published):
    """A pad set from a different rig would be worse than none."""
    assert (coords["subject"]["candidate_sha256"]
            == published["subject"]["candidate_sha256"])
    assert coords["weight_floor"] == published["weight_floor"] == 0.5


@pytest.mark.parametrize("side", SIDES)
def test_the_counts_reproduce_the_published_record(coords, published,
                                                   side):
    """Not a new measurement of the pads — the SAME one, with positions."""
    new = coords["sides"][side]
    old = published["sides"][side]
    assert "STOP" not in new, new
    for digit, key in (("thumb", "thumb_half_counts"),
                       ("index", "index_half_counts")):
        entry = new["digits"][digit]
        half = entry["chosen_half"]
        assert half == old["chosen_halves"][digit]
        assert entry["count"] == old[key][half]
        assert len(entry["co_palm_mm"]) == entry["count"]
        assert len(entry["co_mesh"]) == entry["count"]


@pytest.mark.parametrize("side", SIDES)
def test_the_centroid_gap_reproduces_to_four_decimals(coords, published,
                                                      side):
    assert (coords["sides"][side]["chosen_centroid_gap_mm"]
            == published["sides"][side]["rest_centroid_gap_mm"])


@pytest.mark.parametrize("side", SIDES)
def test_the_thumb_pad_starts_far_volar_of_the_index_pad(coords, side):
    """The geometry, stated in coordinates rather than in prose.

    This is the same fact three instruments have now reached
    independently, and it is the reason an opposition on this rig has to
    DESCEND rather than rise.
    """
    digits = coords["sides"][side]["digits"]
    thumb_n = [c["N"] for c in digits["thumb"]["co_palm_mm"]]
    index_n = [c["N"] for c in digits["index"]["co_palm_mm"]]
    assert min(thumb_n) > max(index_n), (side, min(thumb_n), max(index_n))
    assert min(thumb_n) == pytest.approx(42.11, abs=0.05)
    assert max(index_n) < 10.0


def test_the_probe_does_not_define_a_pad_of_its_own(coords):
    """Pinned because a second pad definition is how they diverge."""
    assert "thumbprobe.choose_pads" in coords["pad_membership_from"]
    assert "imported rather" in coords["pad_membership_from"]


@pytest.mark.parametrize("side", SIDES)
def test_the_frame_is_canonical_and_right_handed_on_both_hands(coords,
                                                               side):
    """THE BUG THIS FILE ALMOST SHIPPED.

    The first version of the probe expressed coordinates in
    `thumbprobe.palm_frame_of`, reasoning that the frame should match
    the implementation that chose the pad vertices. That was wrong.

    `thumbprobe.palm_frame_of` -- faithfully reproducing
    `limb_shell_probe.palm_frame:394` -- builds `s` as Little - Index
    and then flips only `n` toward the wrist. Flipping ONE axis of a
    right-handed triple inverts its determinant, so the frame is
    **LEFT-handed on the Right hand**. `hand.palm_frame` flips S and N
    **together** and stays right-handed on both.

    It was not cosmetic: re-expressing the same vertices canonically
    moved the Right hand's pads by up to **137.6 mm**, and the Left's by
    **0.0** -- which is exactly why a Left-only check would have missed
    it entirely.
    """
    frame = coords["sides"][side]["palm_frame"]
    assert set(frame) >= {"F", "S", "N", "knuckle_centroid"}
    assert "CANONICAL" in frame["s_is"]
    assert "flip TOGETHER" in frame["s_is"]
    assert frame["handedness_F_cross_S_dot_N"] == pytest.approx(1.0,
                                                                abs=1e-6)


@pytest.mark.parametrize("side", SIDES)
def test_the_frame_matches_the_committed_fixture_exactly(coords, side):
    """The strongest available check: the pads and the pool are then in
    ONE frame, and no conversion sits between them to be got wrong."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    want = fixture["sides"][side]["opposition"]["palm_frame"]
    got = coords["sides"][side]["palm_frame"]
    for axis in ("F", "S", "N"):
        for a, b in zip(want[axis], got[axis]):
            assert a == pytest.approx(b, abs=1e-6), (side, axis)


def test_the_correction_records_what_it_changed_and_reproduces(coords):
    """A silent data fix is indistinguishable from a data corruption."""
    rec = coords["frame_correction_2026_09_05"]
    assert "LEFT-handed" in rec["what_was_wrong"]
    assert "limb_shell_probe" in rec["same_defect_in"]
    assert "MEMBERSHIP" in rec["what_is_unaffected"]
    assert rec["validation"]["Left"]["largest_coordinate_change_mm"] == 0.0
    assert (rec["validation"]["Right"]["largest_coordinate_change_mm"]
            == pytest.approx(137.596858, abs=1e-3))
    # and it was reproduced by a route that shares no code with the fix
    repro = rec["independently_reproduced"]
    assert repro["largest_disagreement_mm"] < 1e-6
    assert repro["handedness_both_sides"] == 1.0
