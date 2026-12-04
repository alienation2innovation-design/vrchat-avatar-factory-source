"""Z8 -- the producer and the consumer, run against each other at last.

`factory.motion.rigweights.assemble_mirror` is the only consumer of a
mirror record in this repository. There are TWO producers of one, and
until this lane the consumer read the shape of exactly one of them:

    `af-weight-mirror/1`     `blender_scripts/authoring/motion/
                             weight_mirror.py:mirror_report`, promoted
                             by `z7-weight-mirror`. FLAT.

    `af-clavicle-weights/1`  `blender_scripts/authoring/motion/
                             clavicle_weights.py:_mirror_job:1693`,
                             written by `z4-clavicle-weights`. NESTS
                             the count under
                             `weight_mirror_support_matched/mismatches`
                             and puts the threshold and the plane under
                             `method/`.

Feeding the nested shape to the consumer produced
`Unmeasurable UNREADABLE`. It failed CLOSED, so nothing was ever falsely
certified -- and that is exactly why it survived three lanes: a pipe
that refuses looks identical, from a report, to a pipe that is careful.

THE STRUCTURE OF THIS FILE IS THE POINT. Every test here reads a
producer's REAL shape out of the producer module rather than a
hand-copied literal, because a wiring test written against a copy of the
shape proves the copy and not the wiring. `test_the_nested_shape_is_the
_one_z4_actually_writes` reads `clavicle_weights.py`'s source and
asserts the key path this consumer now digs at is the key path that file
constructs; if Z4's writer is ever changed, that test goes red rather
than this file quietly testing a shape nobody emits.

NO BLENDER. `z6-shoulder-board` holds the capacity-1 lease. Nothing here
imports `bpy`, opens a `.blend`, or needs one: every record is either
constructed from a producer's declared return shape or read out of the
producer's source text.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import clavicle_weights as z4
from blender_scripts.authoring.motion import weight_mirror as wm
from factory.motion import rigweights


REPO_ROOT = Path(__file__).resolve().parents[3]

#: The residual every record below carries. Quoted from the shipped PC
#: master, `docs/r14/ZYVRAX-CLAVICLE-WEIGHTS.md` section 6. It is here
#: so that no test in this file accidentally proves `NO_RESIDUAL`
#: instead of the thing it is named after -- the residual refusal is
#: checked ONCE, deliberately, in
#: `test_the_residual_refusal_still_precedes_everything`.
MASTER_RESIDUAL = {
    "samples": 4783,
    "median_mm": 0.979,
    "p90_mm": 3.878,
    "p99_mm": 10.634,
    "max_mm": 26.125,
}


def z4_shaped(mismatches=131):
    """A record in `clavicle_weights._mirror_job`'s exact shape.

    Field for field with the `record = {...}` that function builds at
    `clavicle_weights.py:1672-1704`, minus the rows and the source
    block, which this consumer does not read.
    """
    return {
        "schema": z4.SCHEMA,
        "job": "mirror",
        "module_version": z4.MODULE_VERSION,
        "method": {
            "decision": "MIRROR BY SURFACE CORRESPONDENCE, NOT BY INDEX",
            "mirror_plane": "x = 0",
            "support_min": z4.SUPPORT_MIN,
            "support_min_from": "g2_weights.py:38 CLEAN_LIMIT",
        },
        "correspondence_residual": dict(MASTER_RESIDUAL),
        "weight_mirror_support_matched": {
            "name": "weight_mirror_support_matched",
            "verdict": "PASS" if not mismatches else "FAIL",
            "mismatches": mismatches,
            "limit": 0,
            "absolute": True,
            "samples": 4783,
            "vertices": []},
        "weight_mirror_worst": {"worst": 0.96601, "bone": "LeftShoulder",
                                "vertex": 12046, "limit": None,
                                "provisional": True},
        "bones": ["LeftShoulder", "RightShoulder"],
    }


def flat_shaped(mismatches=131, verdict="FAIL"):
    """A record in `weight_mirror.mirror_report`'s exact shape."""
    return {
        "schema": wm.SCHEMA,
        "module_version": wm.MODULE_VERSION,
        "verdict": verdict,
        "mismatches": mismatches,
        "support_threshold": wm.support_min(),
        "mirror_plane": wm.MIRROR_PLANE,
        "correspondence_residual": dict(MASTER_RESIDUAL),
        "weight_mirror_worst": {"worst": 0.96601, "bone": "LeftShoulder",
                                "vertex": 12046, "correspondence_mm": 1.2},
        "samples": 4783,
        "unseen_samples": 0,
        "correspondence_bound_mm": 7.412,
    }


# =====================================================================
# THE FINDING, CLOSED. This is the acceptance the brief names.
# =====================================================================


def test_the_z4_nested_record_now_assembles_to_a_verdict():
    """WAS `Unmeasurable UNREADABLE`. The whole lane is this line.

    Not `not is_unmeasurable` alone: a refusal and a number both FAIL an
    `eq 0` gate, so gate STATUS cannot tell them apart and only the
    measured value proves the pipe carries anything.
    """
    value, carried = rigweights.assemble_mirror(z4_shaped(131))

    assert not rigweights.is_unmeasurable(value)
    assert value == 131
    assert isinstance(value, int)
    assert carried["mirror_record_shape"] == "af-clavicle-weights/1"
    assert carried["mirror_record_is_canonical"] is False


def test_a_malformed_record_still_refuses():
    """The control. Reading a second shape must not read ANY shape.

    If closing the finding had been done by loosening the reader -- a
    recursive search, a `try` that shrugs -- this test would pass a
    string through as a verdict. It is the negative half of the
    acceptance and it exists because a consumer that never refuses is
    not a consumer that always works.
    """
    record = z4_shaped()
    record["weight_mirror_support_matched"]["mismatches"] = "one hundred"

    value, carried = rigweights.assemble_mirror(record)

    assert rigweights.is_unmeasurable(value)
    assert value.code == "UNREADABLE"
    assert carried == {}


def test_the_flat_record_is_unchanged_by_this_lane():
    """The canonical shape read exactly as it did before."""
    value, carried = rigweights.assemble_mirror(flat_shaped(131))

    assert value == 131
    assert carried["mirror_record_shape"] == "af-weight-mirror/1"
    assert carried["mirror_record_is_canonical"] is True
    assert carried["mirror_support_threshold"] == wm.support_min()
    assert carried["mirror_plane"] == wm.MIRROR_PLANE


def test_both_producers_reach_the_same_verdict_from_the_same_count():
    """Same number, two shapes, one answer -- and the shape recorded.

    This is what "the producer and its consumer have been run against
    each other" means as an assertion: the gate does not care which
    writer produced the record, and the report can still say which one
    did.
    """
    nested, nested_carried = rigweights.assemble_mirror(z4_shaped(2))
    flat, flat_carried = rigweights.assemble_mirror(flat_shaped(2))

    assert nested == flat == 2
    assert (nested_carried["mirror_record_shape"] !=
            flat_carried["mirror_record_shape"])
    assert nested_carried["mirror_correspondence_residual"] == (
        flat_carried["mirror_correspondence_residual"])


# =====================================================================
# THE SHAPE IS READ OUT OF THE PRODUCER, NOT COPIED FROM IT.
# =====================================================================


def _mirror_job_record_keys():
    """The keys `clavicle_weights._mirror_job` actually builds.

    Parsed from the source, because `_mirror_job` is `# pragma: no
    cover` end to end -- it needs the capacity-1 geometry lease -- so
    the only way to check its shape without Blender is to read the
    dict literal it assigns to `record`.
    """
    source = Path(inspect.getsourcefile(z4)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and
                node.name == "_mirror_job"):
            continue
        for statement in ast.walk(node):
            if (isinstance(statement, ast.Assign) and
                    isinstance(statement.value, ast.Dict) and
                    any(isinstance(t, ast.Name) and t.id == "record"
                        for t in statement.targets)):
                return {k.value for k in statement.value.keys
                        if isinstance(k, ast.Constant)}
    raise AssertionError("_mirror_job builds no `record` dict literal")


def test_the_nested_shape_is_the_one_z4_actually_writes():
    """The consumer digs where the producer puts it. Verified, not
    assumed.

    If Z4's writer is edited, this goes red -- which is the point.
    A wiring test written against a hand-copied literal proves the copy.
    """
    keys = _mirror_job_record_keys()

    assert "weight_mirror_support_matched" in keys
    # And NOT at the top level, which is the flat shape's key. If this
    # ever becomes false, `SHAPE_DISAGREEMENT` is reachable from a real
    # producer and not only from a synthetic control.
    assert "mismatches" not in keys
    assert "correspondence_residual" in keys

    nested = [entry for entry in rigweights.MIRROR_SHAPES
              if entry["shape"] == z4.SCHEMA]
    assert len(nested) == 1
    assert nested[0]["count"] == ("weight_mirror_support_matched",
                                  "mismatches")


def test_the_flat_shape_is_the_one_weight_mirror_actually_returns():
    """Same check on the canonical producer, and it needs no parsing --
    `mirror_report` is pure Python and runs here."""
    report = wm.mirror_report([], ["LeftShoulder", "RightShoulder"],
                              residual_bound_mm=1.0)

    canonical = [entry for entry in rigweights.MIRROR_SHAPES
                 if entry["shape"] == rigweights.CANONICAL_MIRROR_SHAPE]
    assert len(canonical) == 1
    assert report["schema"] == rigweights.CANONICAL_MIRROR_SHAPE
    for role in ("count", "threshold", "plane"):
        path = canonical[0][role]
        assert len(path) == 1 and path[0] in report, (role, path)


def test_exactly_one_declared_shape_is_canonical():
    canonical = [e for e in rigweights.MIRROR_SHAPES if e["canonical"]]
    assert len(canonical) == 1
    assert canonical[0]["shape"] == rigweights.CANONICAL_MIRROR_SHAPE
    assert rigweights.CANONICAL_MIRROR_SHAPE == wm.SCHEMA


# =====================================================================
# UNPROVEN IS NOT UNREADABLE. The second half of finding (1).
# =====================================================================


def test_unproven_refuses_with_its_own_code_and_says_what_was_unseen():
    """`mirror_report` sets `mismatches` to None under UNPROVEN ON
    PURPOSE, so an absence of evidence cannot read as a zero.

    Before this lane that landed on the same `UNREADABLE` branch as a
    corrupt record, and the message -- "the mirror probe did not report
    an integer mismatch count" -- described a broken producer. It is the
    opposite: a probe that knows what it did not see.
    """
    record = flat_shaped(mismatches=None, verdict="UNPROVEN")
    record["unseen_samples"] = 4783
    record["correspondence_bound_mm"] = 7.412

    value, carried = rigweights.assemble_mirror(record)

    assert rigweights.is_unmeasurable(value)
    assert value.code == "UNPROVEN"
    assert value.detail["unseen_samples"] == 4783
    assert value.detail["correspondence_bound_mm"] == 7.412
    # The distinction is legible in the text a report carries verbatim,
    # not only in a code an aggregator has to know to look up.
    assert "not seen by this instrument" in str(value)
    assert "NOT a malformed record" in str(value)
    assert carried == {}


def test_unproven_and_unreadable_are_not_the_same_code():
    unproven, _ = rigweights.assemble_mirror(
        flat_shaped(mismatches=None, verdict="UNPROVEN"))
    unreadable, _ = rigweights.assemble_mirror(
        flat_shaped(mismatches="one hundred and thirty one"))

    assert unproven.code != unreadable.code
    assert {unproven.code, unreadable.code} == {"UNPROVEN", "UNREADABLE"}


def test_an_empty_count_without_an_unproven_verdict_is_its_own_refusal():
    """`None` with no verdict explaining it is neither of the above."""
    record = flat_shaped(mismatches=None, verdict="FAIL")

    value, _carried = rigweights.assemble_mirror(record)

    assert value.code == "NO_COUNT"


def test_an_unproven_record_never_assembles_to_zero():
    """The failure this whole refusal exists to prevent."""
    value, _carried = rigweights.assemble_mirror(
        flat_shaped(mismatches=None, verdict="UNPROVEN"))

    assert value != 0
    assert not isinstance(value, int)


# =====================================================================
# THE READER IS NARROW. Reading two shapes must not read any shape.
# =====================================================================


def test_an_undeclared_shape_is_refused_by_name_not_read_as_absent():
    record = {
        "schema": "af-some-future-mirror/1",
        "correspondence_residual": dict(MASTER_RESIDUAL),
        "mirror": {"result": {"mismatches": 0}},
    }

    value, _carried = rigweights.assemble_mirror(record)

    assert value.code == "NO_MISMATCH_COUNT"
    # It names where it looked AND where the stray key actually is, so
    # the next producer author reads a map rather than a rejection.
    assert value.detail["undeclared_occurrences"] == [
        "/mirror/result/mismatches"]
    assert "/weight_mirror_support_matched/mismatches" in (
        value.detail["looked_at"])


def test_a_row_level_mismatches_key_is_not_mistaken_for_the_verdict():
    """Why the reader digs fixed paths instead of searching.

    A recursive search for `mismatches` would find a retained row's key
    and report a per-row number as the whole-subject verdict. This is
    the input that would have proved it.
    """
    record = {
        "schema": "af-some-future-mirror/1",
        "correspondence_residual": dict(MASTER_RESIDUAL),
        "vertices": [{"vertex": 12046, "mismatches": 3}],
    }

    value, _carried = rigweights.assemble_mirror(record)

    assert rigweights.is_unmeasurable(value)
    assert value.code == "NO_MISMATCH_COUNT"
    assert value != 3


def test_two_shapes_that_disagree_are_refused_rather_than_ranked():
    """Adding the flat key to Z4's writer is the obvious way to 'fix'
    this finding without reading it. The assembler must not silently
    prefer the canonical one."""
    record = z4_shaped(131)
    record["mismatches"] = 0

    value, _carried = rigweights.assemble_mirror(record)

    assert value.code == "SHAPE_DISAGREEMENT"
    assert value.detail["counts"] == {
        "/mismatches": 0,
        "/weight_mirror_support_matched/mismatches": 131}


def test_two_shapes_that_agree_are_read_without_complaint():
    record = z4_shaped(131)
    record["mismatches"] = 131

    value, carried = rigweights.assemble_mirror(record)

    assert value == 131
    # Canonical wins the tie, and the report says which was read.
    assert carried["mirror_record_shape"] == "af-weight-mirror/1"


# =====================================================================
# THE SILENT DEFAULT. Found while closing (1), not briefed.
# =====================================================================


def test_a_nested_record_reports_the_threshold_it_actually_stated():
    """Z4 puts `support_min` under `method/`, not at the top level.

    The old reader took `record.get("support_threshold", 0.0015)`, so a
    Z4 record reported the DEFAULT as though the probe had stated it.
    That the default equals Z4's `SUPPORT_MIN` is a coincidence: the
    same code would have reported 0.0015 for a probe that used 0.05.
    """
    record = z4_shaped()
    record["method"]["support_min"] = 0.05

    _value, carried = rigweights.assemble_mirror(record)

    assert carried["mirror_support_threshold"] == 0.05
    assert carried["mirror_support_threshold_source"] == (
        "/method/support_min")
    assert carried["mirror_plane"] == "x = 0"
    assert carried["mirror_plane_source"] == "/method/mirror_plane"


def test_a_defaulted_threshold_says_it_was_defaulted():
    """A number from a default and a number a probe reported are
    different facts even when the floats are equal."""
    record = z4_shaped()
    del record["method"]

    _value, carried = rigweights.assemble_mirror(record)

    assert carried["mirror_support_threshold"] == (
        rigweights.DEFAULT_SUPPORT_THRESHOLD)
    assert carried["mirror_support_threshold_source"].startswith("DEFAULT")
    assert carried["mirror_plane_source"].startswith("DEFAULT")


def test_the_plane_each_producer_spells_is_carried_verbatim():
    """Z4 writes `x = 0` and Z7 `x=0`. Neither is normalised: a report
    that rewrites what a producer said is not carrying evidence."""
    _v1, nested = rigweights.assemble_mirror(z4_shaped())
    _v2, flat = rigweights.assemble_mirror(flat_shaped())

    assert nested["mirror_plane"] == "x = 0"
    assert flat["mirror_plane"] == "x=0"


# =====================================================================
# THE ORDER OF REFUSALS, AND THE GATE THEY FEED.
# =====================================================================


def test_the_residual_refusal_still_precedes_everything():
    """The mandatory self-report is checked BEFORE the count, so a
    record with neither is reported as an instrument failure and not as
    a shape failure. Reading a second shape must not reorder that."""
    record = z4_shaped()
    del record["correspondence_residual"]

    value, _carried = rigweights.assemble_mirror(record)

    assert value.code == "NO_RESIDUAL"


def test_a_nested_record_drives_the_registered_gate_to_a_verdict():
    """End to end: the producer's shape, through `assemble`, into
    `weight_mirror_support_matched.evaluate`.

    `Gate.evaluate` returns UNMEASURED -- not FAIL -- for an ABSENT
    key, so a gate fed a shape its assembler cannot read looks live
    forever while never running. This is the assertion that the gate
    now RUNS.
    """
    facts = rigweights.assemble(mirror=z4_shaped(131))
    gate = rigweights.BY_NAME["weight_mirror_support_matched"]

    result = gate.evaluate(facts)

    assert result["status"] == "FAIL"
    assert result["measured"] == 131
    assert facts["rig_weights"]["mirror_record_shape"] == (
        "af-clavicle-weights/1")


def test_a_nested_record_of_zero_can_reach_pass():
    """A gate that can only FAIL is not a gate. No build in this
    lineage passes it -- the master scores 131 and Z4's corrected
    subject still scores 2 -- so this input is SYNTHETIC and is
    evidence about the gate, not about any avatar."""
    facts = rigweights.assemble(mirror=z4_shaped(0))
    gate = rigweights.BY_NAME["weight_mirror_support_matched"]

    assert gate.evaluate(facts)["status"] == "PASS"


# =====================================================================
# EVERY CONTROL IN THE MODULE, DRIVEN.
# =====================================================================


def test_every_declared_control_does_what_it_declares():
    """`run_controls` asserts nothing; this asserts on what it
    recorded. A control whose declaration and outcome disagree is the
    finding, and it must not be reported as a pass anywhere."""
    report = rigweights.run_controls()

    disagreed = [row for row in report["rows"] if row["problems"]]
    assert disagreed == []
    assert report["every_gate_has_both"] is True


@pytest.mark.parametrize("code", ["NO_RESIDUAL", "UNPROVEN", "UNREADABLE",
                                  "NO_MISMATCH_COUNT",
                                  "SHAPE_DISAGREEMENT"])
def test_every_mirror_refusal_code_is_reachable_from_a_control(code):
    """A refusal code no input can reach is a refusal that has stopped
    existing. Splitting UNPROVEN out of UNREADABLE is only safe if both
    still fire."""
    report = rigweights.run_controls()
    codes = {row["refusal_code"] for row in report["rows"]
             if row["gate"] == "weight_mirror_support_matched"}

    assert code in codes


def test_the_mirror_gate_has_a_measured_control_on_the_nested_shape():
    """The shape that had never been run needs a control quoting a real
    measurement, not only a synthetic one."""
    control = rigweights.CONTROLS["weight_mirror_support_matched"][
        "negative_z4_nested_shape_is_now_read"]

    assert control["provenance"] == "measured"
    # And it pins the VALUE, not just the status: a refusal and a 131
    # both FAIL, so status alone could not have caught the regression
    # this control exists to catch.
    assert control["expect_measured"] == 131
