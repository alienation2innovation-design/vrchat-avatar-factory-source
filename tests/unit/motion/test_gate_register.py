"""The three weight gates, and the two ways a number can lie.

Lane `z5-gate-register` owns no file under `factory/` or
`blender_scripts/`, so what it proposes is embedded VERBATIM in
`docs/r14/ZYVRAX-GATE-REGISTER.md` between machine-readable markers and
extracted here. That is not a trick to dodge ownership -- it is the
only way the proof survives. `builds/` is gitignored, so a namespace
copy is gone the moment the worktree is; the document is committed, so
this file runs from a fresh checkout with no `builds/` tree at all.

WHAT IS BEING PROVED, in three parts.

1. A GATE WIRED TO A MISSING KEY LOOKS ALIVE FOREVER. `Gate.evaluate`
   returns UNMEASURED -- not FAIL -- for an absent key. The fact
   `no_unweighted_vertices` reads has THREE producer spellings, so a
   naive single-key gate reports UNMEASURED against two of its three
   producers while appearing in every report to be a live check. That
   defect is demonstrated here against the real `Gate` class, and then
   the proposed assembler is shown to close it.

2. EVERY GATE FIRES BOTH WAYS. A gate that has never failed has never
   been tested, so every one of the eleven controls is driven and its
   verdict asserted -- including the three refusals that exist to stop
   a missing instrument reading as a pass.

3. A CEILING IS NOT A COUNT. `verify_freeze` reported the length of a
   list it had stopped filling at `max_identities`, so at the default
   64 the normals check reported exactly `64`. Z4 recorded 64 turned
   normals; the same subject at 4096 reported 82. Both the defect and
   the fix are exercised.

`-m "not blender"` safe: nothing here opens Blender or imports `bpy`.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

from factory.motion import gates as motion_gates
from factory.motion.gates import FAIL, PASS, UNMEASURED, Gate

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC = REPO_ROOT / "docs" / "r14" / "ZYVRAX-GATE-REGISTER.md"
NAMESPACE = REPO_ROOT / "builds" / "_agents" / "z5-gate-register"
COMMITTED_REGION_CONTRACT = (
    REPO_ROOT / "blender_scripts" / "authoring" / "motion" /
    "region_contract.py")


# =====================================================================
# Loading what the document carries
# =====================================================================

def embedded(label: str) -> str:
    """One embedded block out of the report, verbatim.

    Sliced by its own markers and not by line number, so a document
    that moved produces a clear failure rather than a wrong slice.
    """
    assert DOC.is_file(), (
        f"{DOC} is missing; it carries the proposed source this test "
        f"runs, and `builds/` is gitignored so there is no fallback")
    text = DOC.read_text(encoding="utf-8")
    begin = f"<!-- BEGIN EMBEDDED: {label} -->"
    end = f"<!-- END EMBEDDED: {label} -->"
    assert begin in text and end in text, (
        f"the report no longer carries an embedded block labelled "
        f"{label!r}")
    block = text[text.index(begin) + len(begin):text.index(end)]
    lines = block.strip("\n").split("\n")
    assert lines[0].startswith("```") and lines[-1] == "```", (
        f"the {label!r} block is not a fenced code block")
    return "\n".join(lines[1:-1]) + "\n"


def _exec_module(name: str, source: str, filename: str):
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = filename
    exec(compile(source, filename, "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def rigweights():
    """The proposed module: applied if the Lead applied it, else read
    out of the committed report."""
    try:                                    # pragma: no cover - after
        import factory.motion.rigweights as applied   # noqa: F401
        return applied
    except ImportError:
        return _exec_module(
            "_z5_rigweights", embedded("factory/motion/rigweights.py"),
            "docs/r14/ZYVRAX-GATE-REGISTER.md#rigweights")


@pytest.fixture
def library_restored():
    """`gates.register` mutates a process-wide dict.

    A test that registers and does not put it back changes what every
    later test in the session sees -- and one of them counts the
    library. So the snapshot is restored whatever happens.
    """
    snapshot = dict(motion_gates.GATE_LIBRARY)
    try:
        yield motion_gates.GATE_LIBRARY
    finally:
        motion_gates.GATE_LIBRARY.clear()
        motion_gates.GATE_LIBRARY.update(snapshot)


# =====================================================================
# 1. The defect: a gate wired to a missing key reports UNMEASURED
# =====================================================================

#: What `g2_weights.py:310` actually writes, in the shape it writes it.
G2_RECORD = {"shell_weights": {"vertices_with_zero_influence": 0}}
#: `g4_qa.py:197`.
G4_RECORD = {"qa": {"zero_influence_vertices": 0}}
#: `c1_tpose.py:219`.
C1_RECORD = {"meshes": [{"unweighted_vertices": 0}]}


def _naive_gate():
    """The gate a lane would write reading the contract's `needs`."""
    return Gate("no_unweighted_vertices_naive",
                "every vertex must carry at least one influence",
                ["rig_weights.unweighted_vertices"],
                kind="eq", equals=0, unit="vertices",
                absolute=True, absolute_why="a count of zero is zero")


def test_a_gate_wired_to_one_spelling_looks_alive_and_never_runs():
    """THE DEFECT, against the real `Gate` class.

    Two of the three producers write a number this gate cannot see, and
    the status it returns for them is UNMEASURED -- which is not FAIL,
    is not PASS, and in a report is indistinguishable from a gate that
    simply had no data this run.
    """
    gate = _naive_gate()

    # The one producer whose spelling happens to match.
    seen = gate.evaluate({"rig_weights": {"unweighted_vertices": 0}})
    assert seen["status"] == PASS

    # The other two. Same fact, same value, same avatar.
    for record, key in ((G2_RECORD, "vertices_with_zero_influence"),
                        (G4_RECORD, "zero_influence_vertices")):
        blind = gate.evaluate({"rig_weights": dict(
            list(record.values())[0])})
        assert blind["status"] == UNMEASURED, key
        assert blind["missing"] == ["rig_weights.unweighted_vertices"]
        # And nothing in the result says the gate did not run.
        assert "measured" not in blind


def test_the_assembler_reads_every_producer_spelling(rigweights):
    """The fix: all three names, at any nesting depth."""
    for record in (G2_RECORD, G4_RECORD, C1_RECORD):
        value, sources = rigweights.assemble_unweighted(record)
        assert value == 0, record
        assert sources, "the assembler must say where it read from"
    value, sources = rigweights.assemble_unweighted(
        G2_RECORD, G4_RECORD, C1_RECORD)
    assert value == 0
    assert len(sources) == 3, sources


def test_the_three_spellings_are_the_three_real_producers(rigweights):
    """Guard against the tuple being tidied down to one name."""
    assert set(rigweights.UNWEIGHTED_KEYS) == {
        "vertices_with_zero_influence",   # g2_weights.py:310
        "zero_influence_vertices",        # g4_qa.py:197
        "unweighted_vertices",            # c1_tpose.py:219
    }


# =====================================================================
# 2. Absence FAILS. It does not UNMEASURE, and it is not a number.
# =====================================================================

def test_an_absent_fact_fails_rather_than_reporting_unmeasured(
        rigweights):
    """An absent fact here is not an absent risk."""
    facts = rigweights.assemble(
        unweighted_records=[{"shell_weights": {"bones": 48}}])
    gate = rigweights.BY_NAME["no_unweighted_vertices"]
    result = gate.evaluate(facts)

    assert result["status"] == FAIL
    assert result["status"] != UNMEASURED
    measured = result["measured"]
    assert rigweights.is_unmeasurable(measured)
    assert measured.code == "ABSENT"
    # It must never be a number, and never be zero.
    assert measured != 0
    assert not isinstance(measured, int)
    # And every spelling it looked for is named in the reason.
    for key in rigweights.UNWEIGHTED_KEYS:
        assert key in str(measured)


def test_an_unmeasurable_survives_json_with_no_encoder_change(
        rigweights):
    """A certificate carries the reason verbatim or it carries
    nothing."""
    facts = rigweights.assemble(unweighted_records=[{}])
    result = rigweights.BY_NAME["no_unweighted_vertices"].evaluate(facts)
    text = json.dumps(result)                # no `default=` anywhere
    assert "ABSENT" in json.loads(text)["measured"]


def test_producers_that_disagree_fail_instead_of_picking_a_side(
        rigweights):
    facts = rigweights.assemble(unweighted_records=[
        {"shell_weights": {"vertices_with_zero_influence": 0}},
        {"qa": {"zero_influence_vertices": 3}}])
    result = rigweights.BY_NAME["no_unweighted_vertices"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"].code == "DISAGREEMENT"
    # Both values are named. A disagreement nobody can see is a
    # disagreement nobody fixes.
    assert "0" in str(result["measured"])
    assert "3" in str(result["measured"])


def test_a_real_measured_zero_still_passes(rigweights):
    """Z4 measured 0 on the master, all three spellings agreeing.

    Source: `builds/_agents/z4-clavicle-weights/probe/
    survey_master.json#/unweighted`. The failure modes above must not
    have cost the gate its ability to say PASS.
    """
    facts = rigweights.assemble(unweighted_records=[{"unweighted": {
        "vertices_with_zero_influence": 0,
        "zero_influence_vertices": 0,
        "unweighted_vertices": 0}}])
    result = rigweights.BY_NAME["no_unweighted_vertices"].evaluate(facts)
    assert result["status"] == PASS
    assert result["measured"] == 0


# =====================================================================
# 3. The envelope gate refuses a total with no breakdown
# =====================================================================

Z4_BEFORE = {
    "violations": 2112, "max_weight_outside": 0.89187717,
    "by_region": {
        "ZYVRAX_LIMB_MUTABLE_REGION": {"violations": 0,
                                       "max_weight_outside": 0.0},
        "ZYVRAX_LIMB_TRANSITION_BUFFER": {"violations": 2027,
                                          "max_weight_outside": 0.89187717},
        "ZYVRAX_IMMUTABLE_REGION": {"violations": 85,
                                    "max_weight_outside": 0.01966503}}}


def test_the_envelope_gate_fails_the_master_at_its_measured_value(
        rigweights):
    facts = rigweights.assemble(envelope=Z4_BEFORE)
    result = rigweights.BY_NAME[
        "no_limb_weight_outside_envelope"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"] == 2112
    assert result["limit"] == 0
    # The 85 immutable violations must be visible, not summed away.
    carried = facts["rig_weights"]["violations_by_region"]
    assert carried["ZYVRAX_IMMUTABLE_REGION"] == 85


def test_a_bare_total_with_no_breakdown_is_refused(rigweights):
    """The Z2-A reporting shape, which lost 85 immutable violations off
    the end of a globally-sorted list. A total of ZERO is the dangerous
    case, because it is the one that would read as a pass."""
    facts = rigweights.assemble(
        envelope={"violations": 0, "max_weight_outside": 0.0})
    result = rigweights.BY_NAME[
        "no_limb_weight_outside_envelope"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"].code == "NO_PER_REGION_BREAKDOWN"


def test_a_total_that_contradicts_its_own_breakdown_is_refused(
        rigweights):
    lying = copy.deepcopy(Z4_BEFORE)
    lying["violations"] = 0
    facts = rigweights.assemble(envelope=lying)
    result = rigweights.BY_NAME[
        "no_limb_weight_outside_envelope"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"].code == "TOTAL_DISAGREES_WITH_BREAKDOWN"


def test_the_envelope_limit_is_zero_and_absolute_and_says_why(
        rigweights):
    """Z4's `why_zero_and_not_a_tolerance` is binding, so it is carried
    and not paraphrased. A tolerance between CLEAN_LIMIT 0.0015 and the
    house 0.05 idiom is a number fitted to the one failure on
    record."""
    gate = rigweights.BY_NAME["no_limb_weight_outside_envelope"]
    assert gate.equals == 0
    assert gate.absolute is True
    assert "0.0015" in gate.absolute_why
    assert "0.05" in gate.absolute_why
    assert "0.0197" in gate.absolute_why


# =====================================================================
# 4. The mirror gate refuses a count with no self-report
# =====================================================================

MASTER_MIRROR = {
    "mismatches": 131, "support_threshold": 0.0015, "mirror_plane": "x=0",
    "weight_mirror_worst": 0.96601,
    "correspondence_residual": {"samples": 4783, "median_mm": 0.979,
                                "p90_mm": 3.878, "p99_mm": 10.634,
                                "max_mm": 26.125}}


def test_the_mirror_gate_carries_the_residual_beside_the_verdict(
        rigweights):
    """Without it, an asymmetric SURFACE and an asymmetric WEIGHT FIELD
    are the same reading."""
    facts = rigweights.assemble(mirror=MASTER_MIRROR)
    result = rigweights.BY_NAME[
        "weight_mirror_support_matched"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"] == 131
    residual = facts["rig_weights"]["mirror_correspondence_residual"]
    assert residual["p99_mm"] == 10.634
    assert residual["max_mm"] == 26.125
    assert residual["samples"] == 4783


def test_a_mirror_count_without_a_residual_is_refused(rigweights):
    """0 mismatches and no self-report would otherwise be the only PASS
    this gate has ever returned."""
    facts = rigweights.assemble(mirror={"mismatches": 0})
    result = rigweights.BY_NAME[
        "weight_mirror_support_matched"].evaluate(facts)
    assert result["status"] == FAIL
    measured = result["measured"]
    assert measured.code == "NO_RESIDUAL"
    # It must be legible as an instrument problem, not a weight defect.
    assert "instrument" in str(measured)


def test_a_truncated_residual_is_refused(rigweights):
    """A residual without its tail says nothing about the worst
    correspondence, which is the one that matters."""
    partial = copy.deepcopy(MASTER_MIRROR)
    del partial["correspondence_residual"]["max_mm"]
    facts = rigweights.assemble(mirror=partial)
    result = rigweights.BY_NAME[
        "weight_mirror_support_matched"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"].code == "INCOMPLETE_RESIDUAL"


def test_z4s_corrected_subject_still_fails_the_mirror_gate(rigweights):
    """131 -> 2 is an improvement and 2 is not zero.

    Recording this stops the corrected subject being read later as
    mirror-certified. Z4 did not claim it was.
    """
    corrected = copy.deepcopy(MASTER_MIRROR)
    corrected["mismatches"] = 2
    facts = rigweights.assemble(mirror=corrected)
    result = rigweights.BY_NAME[
        "weight_mirror_support_matched"].evaluate(facts)
    assert result["status"] == FAIL
    assert result["measured"] == 2


# =====================================================================
# 5. Every gate fires both ways
# =====================================================================

def test_every_control_reaches_the_verdict_it_declares(rigweights):
    """A gate that has never failed has never been tested."""
    report = rigweights.run_controls()
    disagreed = [row for row in report["rows"] if row["problems"]]
    assert disagreed == [], disagreed
    assert report["every_gate_has_both"] is True
    for name in rigweights.REGISTERED_GATE_NAMES:
        counts = report["by_gate"][name]
        assert counts["positive"] >= 1, name
        assert counts["negative"] >= 1, name


def test_every_control_declares_whether_it_is_measured_or_synthetic(
        rigweights):
    """A synthetic input proves the gate fires and proves nothing at
    all about a build, so it may never be quoted as evidence about
    one. A control that cannot say which it is could be either."""
    for gate_name, controls in rigweights.CONTROLS.items():
        for control_name, control in controls.items():
            where = f"{gate_name}/{control_name}"
            assert control["provenance"] in ("measured", "synthetic"), where
            if control["provenance"] == "measured":
                assert control.get("source"), where
            else:
                assert len(control.get("why_synthetic", "")) > 40, where


def test_no_gate_names_a_known_bad_build_it_does_not_have(rigweights):
    """`no_webbing`'s argument. `no_unweighted_vertices` has never been
    measured nonzero on any build in this lineage, so `fails_on` is
    empty rather than naming a build that does not fail."""
    assert rigweights.BY_NAME["no_unweighted_vertices"].fails_on == {}
    assert rigweights.BY_NAME[
        "no_limb_weight_outside_envelope"].fails_on == {
            "pc_master_before_z4": 2112}
    assert rigweights.BY_NAME[
        "weight_mirror_support_matched"].fails_on == {
            "pc_master_before_z4": 131, "z4_corrected_subject": 2}


def test_registration_is_a_call_and_not_an_import(rigweights,
                                                  library_restored):
    """Importing the definitions must not mutate a process-wide dict.

    Then registering must actually put all three in the library, under
    the names a motion contract will require.
    """
    for name in rigweights.REGISTERED_GATE_NAMES:
        assert name not in library_restored, (
            f"{name} was registered merely by importing the module")
    rigweights.register_all()
    for name in rigweights.REGISTERED_GATE_NAMES:
        assert library_restored[name] is rigweights.BY_NAME[name]


def test_no_provisional_gate_was_registered_with_an_invented_limit(
        rigweights):
    """`weight_mirror_worst`, `deltoid_cap_volume_retained` and
    `elbow_volume_retained` carry `limit: null` in the contract. A
    number authored for any of them would be a pass mark nobody
    measured."""
    registered = set(rigweights.REGISTERED_GATE_NAMES)
    assert registered == {"no_unweighted_vertices",
                          "no_limb_weight_outside_envelope",
                          "weight_mirror_support_matched"}
    for absent in ("weight_mirror_worst", "deltoid_cap_volume_retained",
                   "elbow_volume_retained"):
        assert absent not in registered


# =====================================================================
# 6. A ceiling is not a count
# =====================================================================

@pytest.fixture(scope="module")
def tally_class():
    module = _exec_module("_z5_tally", embedded("region_contract.Tally"),
                          "docs/r14/ZYVRAX-GATE-REGISTER.md#tally")
    return module.Tally


def test_a_tally_counts_past_the_identity_cap(tally_class):
    tally = tally_class(4)
    for i in range(10):
        tally.add({"vertex": i})
    report = tally.report()
    assert report["violations"] == 10           # the count is exact
    assert report["identities_reported"] == 4   # the list is capped
    assert report["identities_limit"] == 4
    assert report["identities_truncated"] is True
    assert report["scan_complete"] is True
    assert report["pass"] is False


def test_a_tally_that_found_nothing_passes_and_says_it_is_complete(
        tally_class):
    report = tally_class(64).report()
    assert report["pass"] is True
    assert report["violations"] == 0
    assert report["identities_truncated"] is False
    assert report["scan_complete"] is True


def test_a_bounded_scan_emits_no_violations_key_at_all(tally_class):
    """THE POINT OF THE WHOLE CHANGE.

    A scan that stopped early has no count to report and must not
    appear to have one. Reading `["violations"]` on it raises rather
    than handing back a bound -- which is how `64` was read as 64
    turned normals when the real number was 82.
    """
    tally = tally_class(4)
    for i in range(4):
        tally.add({"vertex": i})
    tally.stop_early("a bounded scan, on purpose")
    report = tally.report()
    assert "violations" not in report
    assert report["violations_at_least"] == 4
    assert report["scan_complete"] is False
    assert report["why_incomplete"] == "a bounded scan, on purpose"
    with pytest.raises(KeyError):
        report["violations"]


# ---- the same thing, end to end -------------------------------------

def _capture(n, seed=1):
    rnd = random.Random(seed)
    return {"vertices": n, "edges": n, "polygons": n,
            "positions": [(rnd.random(), rnd.random(), rnd.random())
                          for _ in range(n)],
            "normals": [(0.0, 0.0, 1.0)] * n,
            "uv_layers": ["UVMap"],
            "uvs": {"UVMap": [(0.1 * i, 0.2 * i) for i in range(n)]},
            "materials": ["m"],
            "vertex_groups": {"Chest": [1.0] * n},
            "shape_keys": {}}


def _turned(n, how_many):
    before = _capture(n)
    after = copy.deepcopy(before)
    for i in range(how_many):
        after["normals"][i] = (0.0, 0.0, -1.0)
    return before, after


def _load_region_contract(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_committed_normals_count_is_a_ceiling_or_has_been_fixed():
    """A characterisation, true on both sides of the Lead applying it.

    Before: 100 turned normals report as exactly `max_identities`, and
    nothing in the result says so. After: the count is 100 and
    `scan_complete` is present. There is no third possibility, and the
    conditional is what lets this assertion survive the fix instead of
    turning red on the day the defect is cured.
    """
    module = _load_region_contract(
        COMMITTED_REGION_CONTRACT, "_z5_committed_region_contract")
    n = 300
    before, after = _turned(n, 100)
    regions = [module.IMMUTABLE] * n
    result = module.verify_freeze(before, after, regions, [0.0] * n,
                                  max_identities=64)
    normals = result["checks"]["normals"]
    assert normals["pass"] is False
    if normals.get("scan_complete"):
        assert normals["violations"] == 100
        assert normals["identities_truncated"] is True
    else:
        # THE DEFECT, still present.
        assert normals["violations"] == 64, (
            "the normals count no longer saturates at max_identities "
            "and does not declare itself complete either; something "
            "changed that this test cannot classify")
        assert len(normals["violating_vertices"]) == 64


@pytest.mark.parametrize("turned", [1, 63, 64, 65, 100])
def test_the_ceiling_can_corrupt_a_magnitude_but_never_a_verdict(turned):
    """THE BLAST RADIUS, pinned.

    Two committed artefacts carry a `violations: 64` that is a bound --
    `z2a-shoulder-root/probe/freeze_master_vs_cand.json` (normals) and
    `z4-clavicle-weights/probe/author.json` (vertex groups, where Z4's
    own prose says 3 171). Before anyone re-reads either record, the
    question that matters is whether the defect could ever have turned
    a FAIL into a PASS.

    It could not, and the reason is structural: every affected loop
    APPENDED before it broke, so the list is non-empty exactly when the
    true count is non-zero, and `pass` is `not list`. A ceiling can
    only under-report a number that was already non-zero. Zero is never
    a ceiling.
    """
    module = _load_region_contract(
        COMMITTED_REGION_CONTRACT, "_z5_committed_region_contract")
    n = 300
    before, after = _turned(n, turned)
    regions = [module.IMMUTABLE] * n
    result = module.verify_freeze(before, after, regions, [0.0] * n,
                                  max_identities=64)
    normals = result["checks"]["normals"]
    assert normals["pass"] is False
    assert result["verdict"] == "FAIL"
    # The magnitude may be wrong; it may never be zero while the
    # verdict is FAIL, and it may never exceed the truth.
    assert 0 < normals["violations"] <= turned


def test_a_clean_subject_reports_zero_and_zero_is_never_a_ceiling():
    module = _load_region_contract(
        COMMITTED_REGION_CONTRACT, "_z5_committed_region_contract")
    n = 300
    before, after = _turned(n, 0)
    regions = [module.IMMUTABLE] * n
    result = module.verify_freeze(before, after, regions, [0.0] * n,
                                  max_identities=64)
    assert result["checks"]["normals"]["violations"] == 0
    assert result["checks"]["normals"]["pass"] is True


@pytest.mark.skipif(
    not (NAMESPACE / "proposed" / "region_contract.py").is_file(),
    reason="the proposed replacement lives in the gitignored lane "
           "namespace; the Tally tests above prove the same fix from "
           "the committed document")
def test_the_proposed_verify_freeze_counts_the_whole_immutable_set():
    module = _load_region_contract(
        NAMESPACE / "proposed" / "region_contract.py",
        "_z5_proposed_region_contract")
    n = 300
    before, after = _turned(n, 100)
    regions = [module.IMMUTABLE] * n
    result = module.verify_freeze(before, after, regions, [0.0] * n,
                                  max_identities=64)
    normals = result["checks"]["normals"]
    assert normals["violations"] == 100
    assert normals["scan_complete"] is True
    assert normals["identities_reported"] == 64
    assert normals["identities_truncated"] is True
    assert normals["scope"] == module.IMMUTABLE
    assert normals["scope_size"] == n


# =====================================================================
# 7. The 420 mm ruling, as an arithmetic invariant
# =====================================================================

def test_the_far_from_shoulder_threshold_cannot_separate_its_classes():
    """A greater-than rule cannot catch a class that lies NEARER.

    The numbers are read from the ruling embedded in the report, which
    was computed from Z3's committed probe for `c2-crest`, so this
    check is the arithmetic and not a restatement of the conclusion.
    """
    ruling = json.loads(embedded("far-from-shoulder-ruling.json"))
    sep = ruling["separability"]
    threshold = ruling["threshold_mm"]
    defect = ruling["defect_population"]
    legit = ruling["legitimate_population"]

    assert threshold == 420.0
    # The class the rule must catch lies nearer than the class it must
    # ignore, so ordering by distance orders them backwards.
    assert sep["defect_max_mm"] < sep["legitimate_min_mm"]
    assert sep["defect_is_nearer_than_legitimate"] is True
    assert sep["verdict"] == "INVERTED"

    # At 420 the rule catches none of the defect and all of the arm.
    assert defect["caught_by_420mm"] == 0
    assert legit["counted_by_420mm"] == legit["n_rows"]

    # And the half of the argument that needs no sample: two inputs
    # differing by the entire defect, one output.
    discrimination = sep["discrimination"]
    assert discrimination["master"] == discrimination[
        "z4_corrected_subject"]
    assert discrimination["distinct_outputs"] == 1
    assert discrimination["distinct_inputs"] == 2
    assert discrimination["demonstrated"] is False


def test_the_constant_the_ruling_is_about_still_reads_420():
    """A ruling against a number that moved is a ruling about
    nothing."""
    source = (REPO_ROOT / "blender_scripts" / "authoring" / "motion" /
              "shoulder_candidates.py").read_text(encoding="utf-8")
    assert "FAR_FROM_SHOULDER_MM = 420.0" in source
    # And the band metric this lane rules SHOULD replace it is real.
    assert "ARM_BAND_HALF_MM = 120.0" in source
