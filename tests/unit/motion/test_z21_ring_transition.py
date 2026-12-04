"""The z21 ring-transition correction may not quietly widen its scope.

Every one of these is a NEGATIVE fixture in the `record_not_live` spirit:
a thing that WOULD have let the correction edit more than it declared,
asserted to no longer do so. A positive test ("the smoother smooths")
passes just as happily against an operation that edits the whole hand.

The evidence these read is the z25 lead probe. Where it is absent the
module skips rather than inventing a subject.
"""
from __future__ import annotations

import pathlib

import pytest

pytestmark = pytest.mark.record_not_live

LEAD = pathlib.Path("C:/Projects/vrchat-avatar-factory/builds/_lead/z25")
_ABSENT = not (LEAD / "posed-hand.json").exists()

pytest.importorskip("factory.motion.pinchfeasibility")

rt = pytest.importorskip("tools.af.z21_ring_transition")

from factory.motion import pinchfeasibility as pf  # noqa: E402
from tools.af.z21_collar_override import CUT  # noqa: E402


@pytest.fixture(scope="module")
def prepared():
    if _ABSENT:
        pytest.skip("z25 lead probe absent; nothing to measure")
    from tools.af.z21_collar_override import _load
    loaded = _load()
    out = {}
    for side, hops in (("Left", 2), ("Right", 3)):
        out[side] = rt._prepare(loaded, side, hops)
    return out


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_editable_set_never_reaches_past_the_digit_cut(prepared, side):
    """The 0.35 cut is a PROTECTION, so it must bound the editable set."""
    subject = prepared[side][0]
    editable = prepared[side][5]
    fractions = {int(v): float(f)
                 for v, f in subject["vertex_fraction"].items()}
    pads = set(subject["thumb_pad_vertices"]) | set(
        subject["index_pad_vertices"])
    past_cut = sorted(v for v in editable
                      if v not in fractions or fractions[v] >= CUT)
    assert past_cut == [], (
        "editable vertices at or above the 0.35 digit cut: {0}. The cut is "
        "the protection the whole correction is bounded by; if it is "
        "crossed, the operation is editing protected geometry and calling "
        "it a transition repair.".format(past_cut))
    assert not (editable & pads), "a pad vertex became editable"


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_no_change_control_returns_the_baseline_bit_for_bit(
        prepared, side):
    """Strength zero must be an identity, or no control means anything.

    This caught a real defect: gratuitous renormalisation perturbed rows
    whose recorded sum is not bitwise 1.0, so a wider editable set
    reported spurious change and a real edit would have been
    indistinguishable from float noise.
    """
    _, _, _, _, p0, editable, nbrs = prepared[side]
    control = rt.smooth(p0, editable, nbrs, 0.0, 4)
    assert set(control) == set(p0)
    for vertex, row in control.items():
        assert row == p0[vertex], (
            "vertex {0} moved under a zero-strength control".format(vertex))


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_predicate_refuses_an_edit_outside_the_declared_set(
        prepared, side):
    """Inject a change the operation never makes, and require a refusal."""
    _, _, _, _, p0, editable, _ = prepared[side]
    victim = next(v for v in sorted(p0) if v not in editable)
    tampered = {v: dict(row) for v, row in p0.items()}
    bone = next(iter(tampered[victim]))
    tampered[victim][bone] = tampered[victim][bone] * 0.5 + 0.01
    problems = rt.check_protections(p0, tampered, editable)
    assert any(str(victim) in problem for problem in problems), (
        "check_protections accepted an edit to non-editable vertex "
        "{0}".format(victim))


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_a_smoothed_field_stays_non_negative_and_normalized(prepared, side):
    _, _, _, _, p0, editable, nbrs = prepared[side]
    after = rt.smooth(p0, editable, nbrs, 1.0, 8)
    assert rt.check_protections(p0, after, editable) == []


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_adjacent_ring_is_a_closed_loop_or_it_is_refused(prepared, side):
    """A ring is a loop. An arc or a fan must not pass as one."""
    subject, _, _, _, _, editable, nbrs = prepared[side]
    fraction, ring = rt.adjacent_ring(subject, editable, nbrs)
    assert len(ring) >= 3
    for vertex in ring:
        inside = [u for u in nbrs[vertex] if u in ring]
        assert len(inside) == 2, (
            "vertex {0} has {1} neighbours inside the ring; the set is not "
            "a closed loop".format(vertex, len(inside)))
    regions = {int(v): r for v, r in subject["vertex_region"].items()}
    assert {pf._DIGIT.get(regions.get(v)) for v in ring} == {"thumb"}
    assert fraction >= CUT, (
        "the adjacent ring is below the cut, so it needs no exception")


def test_the_exception_ring_is_reported_as_edited_never_as_unchanged(
        prepared):
    """The experimental exception must not disguise itself.

    Every formerly protected vertex it touches has to appear in the
    exception report with a non-zero delta.
    """
    subject, _, _, _, p0, editable, nbrs = prepared["Right"]
    _, ring = rt.adjacent_ring(subject, editable, nbrs)
    widened = set(editable) | set(ring)
    after = rt.smooth(p0, widened, nbrs, 1.0, 8)
    rows = rt.exception_report(p0, after, ring)
    assert {row["vertex"] for row in rows} == set(ring)
    moved = [row for row in rows if row["max_weight_delta"] > 1e-12]
    assert moved, "the exception edited nothing, so it is not an exception"
    # and the production predicate still refuses them under the NARROW set
    problems = rt.check_protections(p0, after, editable)
    assert problems, (
        "check_protections accepted the exception edits against the "
        "production editable set; the exception would then be invisible")


def test_the_frozen_controls_have_not_drifted(prepared):
    """The two proposed profiles are pinned by DIGEST, not by filename.

    A later edit that changes the produced weight field -- a different
    default, a reordered operation, an innocent-looking refactor -- must
    fail here rather than ship under the same profile name.
    """
    import json
    record = pathlib.Path(
        "docs/r14/evidence/z21-thumb-cause/g-frozen-controls.json")
    if not record.exists():
        pytest.skip("frozen control record absent")
    frozen = json.loads(record.read_bytes())
    for side in ("Left", "Right"):
        _, _, _, _, p0, editable, nbrs = prepared[side]
        spec = rt.PROPOSED[side]
        after = rt.smooth(p0, editable, nbrs, spec["strength"],
                          spec["iterations"])
        assert rt.weight_digest(after) == frozen[side]["weight_digest"], (
            "the {0} profile no longer reproduces its frozen weight "
            "digest".format(side))
