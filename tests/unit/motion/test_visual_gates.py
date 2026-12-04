"""Four visual gates, and the one thing they must never do.

THE CLAIM UNDER TEST, in one line: a numeric anatomy PASS is not a
visual anatomy PASS, and no arrangement of green numbers may produce a
visual approval.

That claim is not rhetorical here. It is driven against a REAL
REJECTED CANDIDATE whose numbers were green, in section 7 below, and
the whole file is arranged so that the interesting failure -- a gate
quietly reading an absence as a pass -- cannot happen without a test
going red.

WHY THE NEGATIVE CONTROL IS A REAL ONE

`docs/r14/ZYVRAX-LIMB-CANDIDATE.md` section 5 records candidate R1,
"an isotropic ring". Its number IMPROVED -- `biceps_over_supracondylar`
1.049 -> 1.365 -- and it rendered as a sausage. It was "Rejected on
the picture, against a number that had improved."

So the fixture in section 7 is built from two committed, measured
halves and nothing invented:

  * the NUMERIC half is the real `pc_repaired` fact set out of
    `tests/fixtures/motion/zyvrax-gate-verdicts.json`, whose hand
    gates measure 6 PASS and ZERO FAIL -- a genuinely green numeric
    row on a real build in this lineage;
  * the VISUAL half is R1's recorded rejection.

If the visual gates could be satisfied by that combination, they would
be decorative and this lane would have to say so. They cannot, and
section 7 proves it four ways.

`-m "not blender"` safe: nothing here opens Blender or imports `bpy`.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import pytest

from factory.motion import gates as motion_gates
from factory.motion import visualgates
from factory.motion.gates import FAIL, PASS, UNMEASURED, ThresholdError
from factory.motion.visualgates import (
    BY_NAME,
    GATES,
    REGISTERED_GATE_NAMES,
    approves,
    evaluate_visual,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = (REPO_ROOT / "tests" / "fixtures" / "motion"
          / "zyvrax-gate-verdicts.json")
LIMB_CANDIDATE_DOC = REPO_ROOT / "docs" / "r14" / "ZYVRAX-LIMB-CANDIDATE.md"

#: The brief names these four and no others.
EXPECTED_GATES = (
    "visual_review_approved",
    "visual_matched_renders_present",
    "visual_runtime_screenshots_present",
    "visual_silhouette_deviation",
)

visual_review_approved = BY_NAME["visual_review_approved"]
visual_matched_renders_present = BY_NAME["visual_matched_renders_present"]
visual_runtime_screenshots_present = BY_NAME[
    "visual_runtime_screenshots_present"]
visual_silhouette_deviation = BY_NAME["visual_silhouette_deviation"]


@pytest.fixture
def library_restored():
    """`gates.register` mutates a process-wide dict.

    A test that registers and does not put it back changes what every
    later test in the session sees. The snapshot is restored whatever
    happens.
    """
    snapshot = dict(motion_gates.GATE_LIBRARY)
    try:
        yield motion_gates.GATE_LIBRARY
    finally:
        motion_gates.GATE_LIBRARY.clear()
        motion_gates.GATE_LIBRARY.update(snapshot)


def _squashed(text: str) -> str:
    """Whitespace-normalised, so a quote survives the doc rewrapping."""
    return re.sub(r"\s+", " ", text)


# =====================================================================
# 1. The two the brief names, verbatim
# =====================================================================

def test_missing_visual_fact_is_unmeasured():
    report = visual_review_approved.evaluate({})
    assert report["status"] == "UNMEASURED"


def test_visual_approval_is_absolute_true():
    assert visual_review_approved.kind == "eq"
    assert visual_review_approved.equals is True
    assert visual_review_approved.absolute is True


# =====================================================================
# 2. The premise, MEASURED rather than quoted
# =====================================================================

def test_the_library_had_no_visual_gate_at_all():
    """`CLAUDE.md`'s claim, checked against the library itself.

    If this ever goes red because somebody added a visual gate to
    `gates.py`, that is good news and this lane's module is the thing
    to delete -- but it must be NOTICED, not discovered later by two
    gates disagreeing.
    """
    visual = [name for name, gate in motion_gates.GATE_LIBRARY.items()
              if any(k.startswith("visual.") for k in gate.needs)]
    assert visual == [], (
        f"the base library now has visual gates: {visual}")


def test_the_library_count_is_the_documented_43():
    """The number `CLAUDE.md` and the brief both quote."""
    assert len(motion_gates.GATE_LIBRARY) == 43


def test_this_module_supplies_exactly_the_four_the_brief_named():
    assert REGISTERED_GATE_NAMES == EXPECTED_GATES
    assert tuple(g.name for g in GATES) == EXPECTED_GATES
    assert set(BY_NAME) == set(EXPECTED_GATES)


@pytest.mark.parametrize("name,fact", [
    ("visual_review_approved", "visual.review_approved"),
    ("visual_matched_renders_present", "visual.matched_renders_present"),
    ("visual_runtime_screenshots_present",
     "visual.runtime_screenshots_present"),
    ("visual_silhouette_deviation", "visual.silhouette_deviation"),
])
def test_each_gate_reads_the_fact_the_brief_assigned_it(name, fact):
    assert BY_NAME[name].needs == (fact,)


# =====================================================================
# 3. AN ABSENCE IS NEVER AN APPROVAL
# =====================================================================

@pytest.mark.parametrize("name", EXPECTED_GATES)
def test_no_visual_gate_passes_on_empty_facts(name):
    """The single property the module exists to hold."""
    report = BY_NAME[name].evaluate({})
    assert report["status"] == UNMEASURED
    assert report["status"] != PASS


@pytest.mark.parametrize("name", EXPECTED_GATES)
def test_no_visual_gate_passes_on_an_empty_visual_namespace(name):
    """`{"visual": {}}` is the shape a packet writes when it produced
    nothing. It is an absence wearing the right key, and it must not
    read differently from a total absence."""
    assert BY_NAME[name].evaluate({"visual": {}})["status"] == UNMEASURED


@pytest.mark.parametrize("name", EXPECTED_GATES)
def test_a_neighbouring_namespace_does_not_satisfy_a_visual_gate(name):
    """Green numbers everywhere else are still not a look."""
    facts = {"hands": {"stray_weight_vertices": 0},
             "arms": {"chain_breaks": 0},
             "derivative": {"visemes": 15}}
    assert BY_NAME[name].evaluate(facts)["status"] == UNMEASURED


def test_the_whole_visual_set_refuses_an_empty_candidate():
    reports = evaluate_visual({})
    assert set(reports) == set(EXPECTED_GATES)
    assert {r["status"] for r in reports.values()} == {UNMEASURED}
    assert approves({}) is False


def test_approves_is_all_pass_and_not_merely_no_fail():
    """THE DISTINCTION THAT MATTERS.

    A candidate nobody looked at has no FAILs either. If `approves`
    were written as "no FAIL", the empty candidate above would come
    back True, which is exactly the bug.
    """
    unlooked = evaluate_visual({})
    assert not any(r["status"] == FAIL for r in unlooked.values())
    assert approves({}) is False              # ... and still not approved

    looked_and_approved = {"visual": {
        "review_approved": True,
        "matched_renders_present": True,
        "runtime_screenshots_present": True,
        "silhouette_deviation": 0.01}}
    # Still False, because the silhouette gate has no contract limit.
    assert approves(looked_and_approved) is False


# =====================================================================
# 4. THE THRESHOLD IS THE CONTRACT'S, AND THERE IS NO DEFAULT
# =====================================================================

def test_the_silhouette_gate_ships_with_no_number_of_any_kind():
    gate = visual_silhouette_deviation
    assert gate.limit is None
    assert gate.low is None
    assert gate.high is None
    assert gate.equals is None


def test_a_silhouette_value_with_no_contract_limit_is_unmeasured():
    """THE POINT. The measurement is present and perfect; the gate
    still refuses, because nobody with authority said what passes.

    A gate that answered here would be answering against a number it
    chose for itself.
    """
    report = visual_silhouette_deviation.evaluate(
        {"visual": {"silhouette_deviation": 0.0}})
    assert report["status"] == UNMEASURED
    assert visualgates.MISSING_THRESHOLD in report["missing"]
    assert "pass mark nobody measured" in report["why_unmeasured"]


def test_the_module_source_authors_no_silhouette_threshold():
    """A guard against the number coming back as a constant.

    The gate's own attributes are checked above; this checks that no
    module-level name holds a bare float that a later edit could wire
    in as a default.
    """
    numeric = {name: value
               for name, value in vars(visualgates).items()
               if isinstance(value, float) and not name.startswith("__")}
    assert numeric == {}, numeric


def test_a_contract_limit_makes_the_gate_answer_both_ways():
    """And once a contract HAS spoken, the gate must actually work.

    A gate that stayed UNMEASURED forever would be as useless as one
    that invented a limit -- it would just fail safe while doing
    nothing.
    """
    bound = visual_silhouette_deviation.with_threshold({"limit": 0.05})
    assert bound.limit == 0.05
    assert bound.evaluate(
        {"visual": {"silhouette_deviation": 0.01}})["status"] == PASS
    assert bound.evaluate(
        {"visual": {"silhouette_deviation": 0.90}})["status"] == FAIL
    # ... and a bound gate with no measurement is still UNMEASURED.
    assert bound.evaluate({})["status"] == UNMEASURED


def test_a_contract_that_supplies_the_wrong_shape_is_refused():
    """`between` on a `le` gate is a contract bug, not a silent
    no-op."""
    with pytest.raises(ThresholdError):
        visual_silhouette_deviation.with_threshold({"low": 0, "high": 1})
    with pytest.raises(ThresholdError):
        visual_silhouette_deviation.with_threshold({})


def test_the_silhouette_gate_is_not_absolute_so_it_argues_nothing():
    """It carries no `absolute_why` because it carries no number. A
    justification written for a limit that does not exist would be a
    justification for whatever limit arrived later."""
    assert visual_silhouette_deviation.absolute is False
    assert visual_silhouette_deviation.anatomy_scaled is True


# =====================================================================
# 5. HUMAN APPROVAL IS SEPARATE FROM PACKET GENERATION
# =====================================================================

def test_renders_and_screenshots_do_not_add_up_to_an_approval():
    """A packet proving its own images exist is the exact forgery
    these gates are built to refuse.

    Both presence gates PASS. The approval is still UNMEASURED,
    because nobody looked.
    """
    packet_built = {"visual": {"matched_renders_present": True,
                               "runtime_screenshots_present": True}}
    reports = evaluate_visual(packet_built)
    assert reports["visual_matched_renders_present"]["status"] == PASS
    assert reports["visual_runtime_screenshots_present"]["status"] == PASS
    assert reports["visual_review_approved"]["status"] == UNMEASURED
    assert approves(packet_built) is False


def test_the_approval_fact_is_declared_human_originated():
    assert visualgates.HUMAN_ORIGINATED_FACTS == (
        "visual.review_approved",)


def test_nothing_in_this_module_can_set_the_approval_fact():
    """A source scan, because the guarantee is about what the module
    CANNOT do, and a behavioural test can only sample what it does.

    The fact name appears only inside the gate's `needs` and in the
    human-originated declaration -- never on the left of an
    assignment, and never in a dict literal this module builds.
    """
    source = inspect.getsource(visualgates)
    for forbidden in ("review_approved =", "review_approved=True",
                      '"review_approved": True',
                      "'review_approved': True"):
        assert forbidden not in source, forbidden


def test_an_explicit_rejection_fails_rather_than_unmeasures():
    """False is a verdict. It must be legible as one, not folded in
    with 'we did not look'."""
    report = visual_review_approved.evaluate(
        {"visual": {"review_approved": False}})
    assert report["status"] == FAIL
    assert report["status"] != UNMEASURED
    assert report["measured"] is False


def test_a_truthy_non_boolean_is_not_an_approval():
    """`equals is True` compares by value; a string, a 1 or a
    non-empty list must not be read as a human saying yes.

    Python's `1 == True`, so the integer case is the one that would
    actually slip through a looser check.
    """
    for impostor in ("yes", "true", "PASS", [1], {"ok": 1}):
        assert visual_review_approved.evaluate(
            {"visual": {"review_approved": impostor}})["status"] == FAIL


def test_the_gate_never_goes_looking_for_the_verdict_module():
    """It READS a fact. It does not import the verdict path, and it
    does not resolve an approval for itself.

    Checked against the IMPORTS rather than the text: the module
    docstring names `factory/chronicle/verdict.py` on purpose, to say
    where the flag legitimately comes from, and a substring scan would
    punish it for documenting the boundary it keeps.
    """
    tree = ast.parse(inspect.getsource(visualgates))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")

    assert imported == {"factory.motion.gates", "__future__"}, imported
    for reached in imported:
        assert "chronicle" not in reached
        assert "visualapproval" not in reached


# =====================================================================
# 6. REGISTRATION IS A CALL, NOT AN IMPORT SIDE EFFECT
# =====================================================================

def test_registration_is_a_call_and_not_an_import(library_restored):
    """The defect `test_gate_register.py` already caught once, for the
    rigweights gates, guarded again here for these four.

    If importing this module registered, `len(GATE_LIBRARY)` would be
    43 or 47 depending on who imported first, and a count guard that
    depends on test ORDER is not a guard.
    """
    for name in REGISTERED_GATE_NAMES:
        assert name not in library_restored, (
            f"{name} was registered merely by importing the module")

    visualgates.register_all()

    for name in REGISTERED_GATE_NAMES:
        assert library_restored[name] is BY_NAME[name]
    assert len(library_restored) == 47


def test_registering_twice_is_refused_unless_replace_is_meant(
        library_restored):
    visualgates.register_all()
    with pytest.raises(ValueError):
        visualgates.register_all()
    assert visualgates.register_all(replace=True)


def test_the_library_is_unchanged_after_the_registration_tests(
        library_restored):
    """The fixture's own guarantee, asserted rather than assumed."""
    assert len(motion_gates.GATE_LIBRARY) == 43


def test_no_visual_gate_is_required_by_any_motion_contract():
    """THIS LANE'S SCOPE BOUNDARY, ENFORCED.

    Step 4 of the plan -- flipping these to `required_gates` -- is a
    release-authority change and was explicitly out of scope. If a
    later wave makes that decision it will edit a contract, and this
    test is where it announces itself rather than arriving silently.
    """
    contracts = sorted((REPO_ROOT / "contracts" / "motion").glob("*.json"))
    assert contracts, "no motion contracts found; the guard is vacuous"
    for path in contracts:
        contract = json.loads(path.read_text(encoding="utf-8"))
        required = set(contract.get("required_gates") or [])
        overlap = required & set(EXPECTED_GATES)
        assert overlap == set(), (path.name, sorted(overlap))


# =====================================================================
# 7. THE REAL NEGATIVE -- the point of the lane
# =====================================================================
#
# R1, "an isotropic ring", from `docs/r14/ZYVRAX-LIMB-CANDIDATE.md` #5.
# Its number improved and it rendered as a sausage. Rejected on the
# picture.
#
# The numeric half of the fixture is not synthetic and not chosen to
# be flattering: it is the committed `pc_repaired` fact set, which is
# the repaired Zyvrax build in the shipped lineage, and its hand gates
# measure 6 PASS and ZERO FAIL.

@pytest.fixture(scope="module")
def golden():
    assert GOLDEN.is_file(), f"{GOLDEN} is missing"
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def r1_isotropic_ring(golden):
    """The rejected candidate, both halves, with provenance.

    NUMERIC: measured, `tests/fixtures/motion/
    zyvrax-gate-verdicts.json#/facts/pc_repaired`.
    VISUAL: recorded, `docs/r14/ZYVRAX-LIMB-CANDIDATE.md` #5 R1 --
    rejected on the picture, against a number that had improved.
    """
    facts = json.loads(json.dumps(golden["facts"]["pc_repaired"]))
    facts["visual"] = {"review_approved": False}
    return facts


def _hand_gate_names():
    return sorted(name for name, gate in motion_gates.GATE_LIBRARY.items()
                  if gate.needs[0].startswith("hands."))


def test_the_rejected_candidates_numeric_gates_are_genuinely_green(
        r1_isotropic_ring):
    """FIRST HALF OF THE NEGATIVE, and it must be true or the test
    proves nothing.

    If the numbers were red, "the visual gates caught it" would be an
    empty claim -- the numeric gates would have caught it too.
    """
    statuses = {name: motion_gates.GATE_LIBRARY[name].evaluate(
        r1_isotropic_ring)["status"] for name in _hand_gate_names()}
    failed = [n for n, s in statuses.items() if s == FAIL]
    passed = [n for n, s in statuses.items() if s == PASS]

    assert failed == [], failed
    assert len(passed) == 6, statuses


def test_the_visual_set_refuses_the_candidate_the_numbers_approved(
        r1_isotropic_ring):
    """SECOND HALF, AND THE WHOLE POINT.

    Zero numeric failures, and the visual set still does not pass.
    """
    reports = evaluate_visual(r1_isotropic_ring)

    assert approves(r1_isotropic_ring) is False
    assert reports["visual_review_approved"]["status"] == FAIL
    for name in ("visual_matched_renders_present",
                 "visual_runtime_screenshots_present",
                 "visual_silhouette_deviation"):
        assert reports[name]["status"] == UNMEASURED, name
    assert not any(r["status"] == PASS for r in reports.values())


def test_the_candidate_cannot_be_rescued_by_adding_more_green_numbers(
        r1_isotropic_ring, golden):
    """THE ADVERSARIAL VERSION.

    Every numeric fact the library knows how to read, at a value that
    passes, on the same rejected candidate. The visual verdict does
    not move, because it is not a function of any of them.
    """
    stacked = json.loads(json.dumps(r1_isotropic_ring))
    for build in golden["facts"].values():
        for namespace, values in build.items():
            if namespace == "visual":
                continue
            stacked.setdefault(namespace, {})
            if isinstance(values, dict):
                stacked[namespace].update(values)

    assert approves(stacked) is False
    assert evaluate_visual(stacked)[
        "visual_review_approved"]["status"] == FAIL


def test_the_gates_are_not_decorative_because_they_can_also_say_yes(
        r1_isotropic_ring):
    """The positive control the brief's standard demands.

    A gate that never passes is as useless as one that always does.
    Flip the one fact a human owns, supply the two presences and a
    contract limit, and the set goes green -- which also shows exactly
    how narrow the difference is: ONE human verdict.
    """
    approved = json.loads(json.dumps(r1_isotropic_ring))
    approved["visual"] = {"review_approved": True,
                          "matched_renders_present": True,
                          "runtime_screenshots_present": True,
                          "silhouette_deviation": 0.01}
    bound = [BY_NAME["visual_review_approved"],
             BY_NAME["visual_matched_renders_present"],
             BY_NAME["visual_runtime_screenshots_present"],
             visual_silhouette_deviation.with_threshold({"limit": 0.05})]

    assert approves(approved, library=bound) is True
    # ... and the ONLY thing that changed the verdict was the human.
    rejected_again = json.loads(json.dumps(approved))
    rejected_again["visual"]["review_approved"] = False
    assert approves(rejected_again, library=bound) is False


def test_every_gate_names_the_build_it_is_known_to_refuse():
    """`fails_on` is the record that a gate has actually fired. The
    silhouette gate names none, and that is argued: with no contract
    limit it has never returned FAIL on any build, so naming one would
    claim a failure that never happened."""
    for name in ("visual_review_approved",
                 "visual_matched_renders_present",
                 "visual_runtime_screenshots_present"):
        assert BY_NAME[name].fails_on == {"z10_r1_isotropic_ring": False}
    assert visual_silhouette_deviation.fails_on == {}


# =====================================================================
# 8. The fixture is bound to the committed record, not to my memory
# =====================================================================

def test_the_rejection_this_lane_cites_is_still_in_the_record():
    """A negative control against a document that moved is a control
    about nothing.

    If `ZYVRAX-LIMB-CANDIDATE.md` is ever rewritten so R1 is no longer
    recorded as rejected-on-the-picture-against-an-improved-number,
    this lane's whole argument needs re-reading, and this is where
    that gets noticed.
    """
    assert LIMB_CANDIDATE_DOC.is_file(), LIMB_CANDIDATE_DOC
    text = _squashed(LIMB_CANDIDATE_DOC.read_text(encoding="utf-8"))

    assert "Candidates this lane REJECTED" in text
    assert "an isotropic ring" in text
    assert "rendered as a sausage" in text
    assert ("Rejected on the picture, against a number that had "
            "improved.") in text
    # The number that improved while the picture got worse.
    assert "biceps_over_supracondylar" in text
    assert "1.049" in text and "1.365" in text


def test_the_improved_number_was_never_a_library_gate():
    """WHY NO EXISTING GATE COULD HAVE CAUGHT R1.

    `biceps_over_supracondylar` is a lane instrument, not a library
    gate -- so at the moment R1 was rejected there was no gate in the
    factory reading it, and no gate reading anything visual either.
    The rejection could only ever have come from a person.
    """
    assert "biceps_over_supracondylar" not in motion_gates.GATE_LIBRARY
    visual = [n for n, g in motion_gates.GATE_LIBRARY.items()
              if any(k.startswith("visual.") for k in g.needs)]
    assert visual == []
