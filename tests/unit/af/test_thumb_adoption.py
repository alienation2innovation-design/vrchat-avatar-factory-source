"""Gary's five adoption conditions, driven to failure one at a time.

    "when the solver returns, verify exact candidate identity, pinch <= 5 mm,
    opposition/trajectory, preserved four-digit anatomy and deformation
    evidence before adopting it."   -- Gary, 2026-09-04

A gate that has only ever seen an empty namespace has not been tested. These
build a candidate that ADOPTS, then break exactly one condition at a time and
assert the verdict moves -- so each refusal is shown to be reachable, and shown
to be caused by the thing it names.

The controls that matter most are the two the campaign has actually been bitten
by: a `region_freeze` that SKIPS an object still reads UNEXPLAINED_TOTAL 0, and
a pinch gate written as a floor on the CHANGE passes a hand 47.7458 mm from a
pinch.
"""
from __future__ import annotations

import json

import pytest

from tools.af import thumb_adoption as TA


def _write(ns, result=None, freeze=None):
    ns.mkdir(parents=True, exist_ok=True)
    if result is not None:
        (ns / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if freeze is not None:
        (ns / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")


@pytest.fixture
def adopting(tmp_path, monkeypatch):
    """A candidate that satisfies all five, plus a way to break one."""
    monkeypatch.setattr(TA, "REPO", tmp_path)
    ns = tmp_path / "builds" / "_agents" / "z12-thumb-solver"

    deliverable = tmp_path / "docs" / "r14" / "ZYVRAX-THUMB-SOLVER.md"
    deliverable.parent.mkdir(parents=True, exist_ok=True)
    deliverable.write_text("report", encoding="utf-8")

    base_result = {
        "candidate": "t1-opposed",
        "deliverables": {"docs/r14/ZYVRAX-THUMB-SOLVER.md": "a" * 64},
        "vertex_count": 28718,
        "thumb_pinch_gap_mm": 4.2,
        "pad_gap_mm": 1.9,
        "opposition": {"declared_by": "hands.digits[].opposition_axis"},
        "trajectory_deg": 53.1,
        "digit_count": 4,
    }
    base_freeze = {
        "verdict": "PASS",
        "objects_skipped": [],
        "vertex_count": 28718,
        "key_blocks": 62,
        "base_vs_basis_mm": 0.0,
    }

    def build(result_patch=None, freeze_patch=None,
              drop_result=(), drop_freeze=()):
        r = dict(base_result)
        f = dict(base_freeze)
        r.update(result_patch or {})
        f.update(freeze_patch or {})
        for k in drop_result:
            r.pop(k, None)
        for k in drop_freeze:
            f.pop(k, None)
        _write(ns, r, f)
        return TA.evaluate("z12-thumb-solver")

    return build


def test_a_complete_candidate_adopts(adopting):
    """THE CONTROL. Without it every red below proves only that nothing passes."""
    out = adopting()
    assert out["verdict"] == TA.ADOPT, out["findings"]
    assert set(out["rows"].values()) == {TA.ADOPT}


def test_an_absent_namespace_stops_rather_than_passing(tmp_path, monkeypatch):
    """Absence is not a pass, which is the whole disease this campaign has."""
    monkeypatch.setattr(TA, "REPO", tmp_path)
    out = TA.evaluate("z12-thumb-solver")
    assert out["verdict"] == TA.STOP


# --- IDENTITY --------------------------------------------------------

def test_a_deliverable_that_does_not_exist_stops(adopting):
    out = adopting(result_patch={"deliverables": {"docs/nope.md": "b" * 64}})
    assert out["rows"]["IDENTITY"] == TA.STOP
    assert any("do not exist on disk" in f for f in out["findings"])


def test_a_census_disagreement_between_freeze_and_result_stops(adopting):
    """The thing measured must be the thing adopted.

    A .blend sha256 cannot carry this -- Blender does not write reproducible
    bytes -- so the census is what has to agree.
    """
    out = adopting(freeze_patch={"vertex_count": 28353})
    assert out["rows"]["IDENTITY"] == TA.STOP
    assert any("census disagrees" in f for f in out["findings"])


# --- PINCH -----------------------------------------------------------

def test_a_pinch_over_five_millimetres_stops(adopting):
    """Ruling 5 admits no waiver."""
    # The PAD gap is what the ceiling now governs -- it is the surface
    # pair Gary's ruling is about.
    out = adopting(result_patch={"pad_gap_mm": 5.0001})
    assert out["rows"]["PINCH"] == TA.STOP
    assert any("exceeds the 5.0 mm ceiling" in f for f in out["findings"])


def test_the_boundary_lands_on_the_correct_side_of_five(adopting):
    assert adopting(result_patch={"pad_gap_mm": 5.0}
                    )["rows"]["PINCH"] == TA.ADOPT
    assert adopting(result_patch={"pad_gap_mm": 5.0001}
                    )["rows"]["PINCH"] == TA.STOP


def test_the_hand_that_merely_shrank_by_five_is_not_adopted(adopting):
    """THE MEASURED DEFECT, kept executable.

    `z12-pinch-enforcement` found the ruling's 5.0 mm encoded as a floor on
    the CHANGE, so a gap walking 52.7458 -> 47.7458 mm shrank exactly 5 mm
    and took a clean PASS while the two tips were still 9.5x the limit
    apart. This gate reads the POSED VALUE, so that hand stops here.
    """
    out = adopting(result_patch={"pad_gap_mm": 47.7458})
    assert out["rows"]["PINCH"] == TA.STOP


def test_a_missing_pinch_measurement_stops_and_is_never_a_pass(adopting):
    # BOTH names must go. Dropping only `thumb_pinch_gap_mm` no longer
    # means unmeasured -- the gate reads `pad_gap_mm` too, and prefers
    # it, because the pads are the surfaces the ruling is about.
    out = adopting(drop_result=("thumb_pinch_gap_mm", "pad_gap_mm"))
    assert out["rows"]["PINCH"] == TA.STOP
    assert any("UNMEASURED, which is not a pass" in f for f in out["findings"])


def test_the_pad_gap_is_preferred_over_the_bone_tail_gap(adopting):
    """Gary's ruling is about two PADS meeting. The bone-tail number is
    the weaker proxy that existed only because no pad did, so where both
    are present the pad gap decides."""
    out = adopting(result_patch={"pad_gap_mm": 41.7006,
                                 "thumb_pinch_gap_mm": 4.0})
    assert out["rows"]["PINCH"] == TA.STOP
    assert any("pad_gap_mm = 41.7006" in f for f in out["findings"]), (
        out["findings"])


def test_a_bone_tail_gap_without_a_pad_measurement_is_only_PARTIAL(adopting):
    """Necessary and not sufficient: the tails may meet while the pads do not."""
    out = adopting(drop_result=("pad_gap_mm",))
    assert out["rows"]["PINCH"] == TA.PARTIAL
    assert out["verdict"] != TA.ADOPT


# --- OPPOSITION ------------------------------------------------------

def test_a_stored_axis_vector_stops(adopting):
    """reflect_X(axis_Right) == -axis_Left, so a literal vector mirrors to
    the wrong sign. The axis is a target plus a derivation or it is wrong."""
    out = adopting(result_patch={"axis_vector": [0.42, -0.53, 0.73]})
    assert out["rows"]["OPPOSITION"] == TA.STOP


def test_a_declared_but_unmeasured_trajectory_is_not_adopted(adopting):
    out = adopting(drop_result=("trajectory_deg",))
    assert out["rows"]["OPPOSITION"] == TA.PARTIAL


# --- ANATOMY ---------------------------------------------------------

def test_a_fifth_digit_stops(adopting):
    out = adopting(result_patch={"digit_count": 5})
    assert out["rows"]["ANATOMY"] == TA.STOP


def test_an_unrecorded_digit_count_cannot_adopt_silently(adopting):
    out = adopting(drop_result=("digit_count",))
    assert out["rows"]["ANATOMY"] == TA.PARTIAL


# --- DEFORMATION -----------------------------------------------------

def test_a_skipped_object_stops_even_when_the_verdict_says_pass(adopting):
    """THE OTHER MEASURED DEFECT, kept executable.

    `region_freeze` reported `objects_compared 5, objects_skipped 1, verdict
    PASS` on the one mesh a lane had actually changed, because a skipped
    object contributes 0 to UNEXPLAINED_TOTAL. PASS beside a skip is not a
    pass.
    """
    out = adopting(freeze_patch={"verdict": "PASS",
                                 "objects_skipped": ["Beeruz_Body"]})
    assert out["rows"]["DEFORMATION"] == TA.STOP
    assert any("SKIPPED" in f for f in out["findings"])


def test_a_lost_shape_key_block_stops(adopting):
    out = adopting(freeze_patch={"key_blocks": 61})
    assert out["rows"]["DEFORMATION"] == TA.STOP


def test_base_drifting_from_basis_stops(adopting):
    """The shape that DEFORMS is the Basis; the shape the gates measure is
    the base mesh. When they diverged by 13.388 mm over 3,059 vertices,
    c16's arm correction turned out to have never shipped."""
    out = adopting(freeze_patch={"base_vs_basis_mm": 13.388})
    assert out["rows"]["DEFORMATION"] == TA.STOP


def test_an_absent_freeze_stops(adopting):
    out = adopting()
    (TA.REPO / "builds" / "_agents" / "z12-thumb-solver"
     / "freeze.json").unlink()
    out = TA.evaluate("z12-thumb-solver")
    assert out["rows"]["DEFORMATION"] == TA.STOP


# --- the verdict is the WORST row, never an average ------------------

def test_one_stop_outranks_four_adopts(adopting):
    out = adopting(result_patch={"digit_count": 5})
    assert out["rows"]["IDENTITY"] == TA.ADOPT
    assert out["verdict"] == TA.STOP, (
        "a single refused condition must decide the verdict; averaging is "
        "how four green rows carry a red one through")


def test_a_thumb_with_no_pad_stops_however_good_the_gap_looks(adopting):
    """THE FINDING THE WHOLE LANE DESCENDS FROM, kept executable.

    `z12-thumb-solver` measured `{side}ThumbDistal` carrying ZERO
    vertices at the 0.5 pad weight floor, on EVERY build in the
    lineage -- so Gary's 5 mm pinch was UNMEASURABLE rather than
    failed. A pinch reported on a thumb with no pad is two bone tails
    meeting in empty space, and it must not adopt just because the
    number is small.
    """
    out = adopting(result_patch={"pad_vertices_at_floor": 0,
                                 "thumb_pinch_gap_mm": 1.2})
    assert out["rows"]["PINCH"] == TA.STOP
    assert any("NO PAD" in f for f in out["findings"]), out["findings"]


def test_a_thumb_that_grew_a_pad_is_not_blocked_by_that_check(adopting):
    """The control. A real pad count must not itself become a refusal."""
    out = adopting(result_patch={"pad_vertices_at_floor": 96})
    assert out["rows"]["PINCH"] == TA.ADOPT


def test_the_census_reads_the_spellings_lanes_actually_write(adopting):
    """`candidate_vertices` is what z12-thumb-flesh records.

    Looking only for my own preferred names is how this gate reported
    ABSENT on evidence that was fully present -- the exact false STOP
    it exists to prevent. Widening spellings weakens nothing: the
    census still has to AGREE.
    """
    out = adopting(result_patch={"candidate_vertices": 29522},
                   freeze_patch={"candidate_vertices": 29522},
                   drop_result=("vertex_count",),
                   drop_freeze=("vertex_count",))
    assert out["rows"]["IDENTITY"] == TA.ADOPT, out["findings"]

    disagree = adopting(result_patch={"candidate_vertices": 29522},
                        freeze_patch={"candidate_vertices": 28718},
                        drop_result=("vertex_count",),
                        drop_freeze=("vertex_count",))
    assert disagree["rows"]["IDENTITY"] == TA.STOP


def test_undeclared_moved_base_vertices_stop(adopting):
    """A graft may weld; it may not drag frozen geometry in silence.

    This gate checked base-vs-Basis, shape keys and skipped objects and
    would have adopted a candidate that quietly moved existing
    vertices -- the same "the freeze passed and something moved anyway"
    shape the campaign keeps meeting.
    """
    out = adopting(freeze_patch={"base_vertices_that_moved": 4})
    assert out["rows"]["DEFORMATION"] == TA.STOP
    assert any("no attachment footprint is declared" in f
               for f in out["findings"]), out["findings"]


def test_declared_moved_base_vertices_are_noted_not_refused(adopting):
    """z12-thumb-flesh is the model: 4 vertices moved, named, bounded to
    the adjacent digit's territory, and used to REJECT its own wider
    candidate that moved 14 at 25.28mm. Bounded and accounted is not a
    refusal -- but it must be VISIBLE at adoption."""
    out = adopting(freeze_patch={"base_vertices_that_moved": 4,
                                 "attachment_footprint_worst_mm": 14.63})
    assert out["rows"]["DEFORMATION"] == TA.ADOPT
    assert any(f.startswith("NOTE:") and "declared attachment footprint" in f
               for f in out["findings"]), out["findings"]


def test_zero_moved_base_vertices_needs_no_declaration(adopting):
    """The control: a candidate that moved nothing is not asked to
    explain a move it did not make."""
    out = adopting(freeze_patch={"base_vertices_that_moved": 0})
    assert out["rows"]["DEFORMATION"] == TA.ADOPT
    assert not [f for f in out["findings"] if "attachment footprint" in f]
