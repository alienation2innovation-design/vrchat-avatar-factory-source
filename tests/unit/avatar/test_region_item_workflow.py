"""The region-and-item stage contract, and what compiling it measures.

`tools/af/region_workflow.py` declares the stages of
`docs/REGION-AUTHORING-STANDARD.md` as an `af-pipeline-graph/1`
document. These tests do two jobs:

1. keep the committed JSON and the module from drifting apart, the way
   `test_limb_pipeline_graph.py` does for the limb pipeline;
2. PIN THE MEASUREMENT. `factory/workflow/compile.py` reports that 0 of
   10 stages compile. That number is the honest state of the standard
   and it is asserted here so that improving it is a visible change and
   losing ground is a failing test.

Every assertion about "what is missing" is a NEGATIVE fixture in the
sense this repository means: a claim that WOULD have been believed --
that the standard is enforced because it is written down -- asserted to
be false until something actually changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import depgraph as D
from factory.workflow import compile as C
from tools.af import region_workflow as RW

REPO = Path(__file__).resolve().parents[3]


# =====================================================================
# the document and the committed bytes
# =====================================================================

def test_the_document_is_a_valid_graph():
    """It loads on the SAME engine as the other three pipelines."""
    graph = RW.graph()
    assert graph["pipeline_id"] == RW.PIPELINE_ID
    assert len(graph["nodes"]) == len(RW.NODES) == 12


def test_the_committed_contract_matches_the_document():
    """Editing the JSON alone names its own drift.

    The limb pipeline learned this the expensive way: its contract is a
    GENERATED projection, and editing the file without its generator
    turned 25 passed into 1 failed with no other clue.

        python -m tools.af.region_workflow --write
    """
    committed = RW.contract_file().read_text(encoding="utf-8")
    assert committed == RW.render(), (
        "contracts/pipeline/region-item-workflow.json has drifted from "
        "tools/af/region_workflow.py. Regenerate with "
        "`python -m tools.af.region_workflow --write`.")


def test_the_contract_is_written_with_lf():
    """Path.write_text emits CRLF on Windows; this file must not."""
    raw = RW.contract_file().read_bytes()
    assert b"\r\n" not in raw


def test_the_contract_loads_from_disk_to_the_same_graph():
    from_file = D.load_graph(RW.PIPELINE_ID, REPO)
    from_module = RW.graph()
    assert sorted(from_file["nodes"]) == sorted(from_module["nodes"])


def test_the_chain_is_linear_and_complete():
    """A to J, each depending on the one before it.

    Not decoration: the ordering is what makes 'the corrective is hiding
    an earlier defect' something the graph reports rather than something
    a reviewer has to notice.
    """
    ids = [n["node_id"] for n in RW.NODES]
    for previous, node in zip(ids, ids[1:]):
        row = next(n for n in RW.NODES if n["node_id"] == node)
        assert row["depends_on"] == [previous], (
            f"{node} must depend on exactly {previous}")
    assert RW.NODES[0]["depends_on"] == []


def test_every_stage_declares_a_rule_and_a_blind_spot():
    """A stage with no blind spot has not been thought about.

    Every entry in `digest_blind_spots` is drawn from a failure this
    repository actually had. A stage that cannot name one is a stage
    nobody has yet been fooled at -- which on this evidence means it has
    not been looked at, not that it is safe.
    """
    for node in RW.NODES:
        assert node["the_rule"].strip(), node["node_id"]
        assert node["digest_blind_spots"], node["node_id"]
        assert node["domain_gates"], node["node_id"]


# =====================================================================
# the measurement
# =====================================================================

#: The stages whose declared gates ALL resolve in some registry today.
#: Both joined 2026-09-15 with the registries that answer them; every
#: other stage still names at least one gate nobody implements.
GATES_ALL_RESOLVE = {"generate_authoritative_part", "real_vrchat_runtime_test"}


@pytest.fixture(scope="module")
def compiled():
    return C.compile_workflow(REPO, pipeline_id=RW.PIPELINE_ID)


def test_the_standard_compiles_zero_of_twelve_stages_today(compiled):
    """THE NUMBER, PINNED. Was zero of TEN; it is now zero of TWELVE.

    `docs/REGION-AUTHORING-STANDARD.md` says seven of its ten stages are
    enforced by nobody. Compiled, the answer is worse and more precise:
    ZERO. Every stage's implementation resolves and is reachable -- the
    code is real -- and every stage fails on gates that no adapter
    registers, on a round trip nothing proves, or on both.

    TWO STAGES JOINED ON 2026-09-15, after candidate 4.11 was worn in
    VRChat and rejected on sight:

      * `generate_authoritative_part` (B2). Paid part generation existed
        in this document only as a clause inside stage C's prose. The
        hand had a dedicated generated part and was approved; the arm
        never had one, and every arm candidate from 4.2 to 4.11 was
        correction layered on inherited surface. A missing stage is what
        that is.
      * `real_vrchat_runtime_test` (I2). `factory/avatar/humantest.py`
        appeared NOWHERE in the ten. 4.11's bundle was written at
        18:09:59Z and its HUMAN_TEST_NOT_READY receipt at 18:10:01Z --
        eight seconds LATER -- because the builder never consults the
        gate.

    THE DENOMINATOR GOING UP IS NOT A REGRESSION. It is the two holes
    becoming countable. Raising the NUMERATOR still means registering a
    gate that measures the thing, never deleting a declaration.
    """
    assert compiled["stage_count"] == 12
    assert compiled["compiled_count"] == 0, (
        "the count went up, which is good -- update this test and say "
        "which gate was registered")


def test_every_stages_implementation_exists_and_is_reached(compiled):
    """The gap is ENFORCEMENT, not missing code.

    Distinguishing these two matters: 'the stage has no implementation'
    and 'the implementation is not gated' need different work, and the
    second is the one this factory keeps mistaking for the first.
    """
    for stage in compiled["stages"]:
        proofs = {p["proof"]: p for p in stage["proofs"]}
        assert proofs["entrypoint_resolves"]["ok"], stage["node_id"]
        assert proofs["reachable"]["ok"], stage["node_id"]


def test_the_two_universal_failures_are_named(compiled):
    """Named, so a NEW kind of failure cannot hide inside the zero.

    Every stage fails exactly these two, and they are different facts:

    * UNREGISTERED_GATE -- the gate that would measure this stage does
      not exist (and see the registry caveat below);
    * UNPROVEN_ROUND_TRIP -- for the four stages that name a real
      committed `produces_paths`, the artefact EXISTS and does not name
      the stage back. Nothing ties the evidence to the node.

    The second one earned its precision. Before `produces_paths` it read
    "the node names no concrete produced path", which was a defect in
    the DOCUMENT. Now it reads "1 produced artefact(s) exist but none
    names the stage", which is a true statement about this TREE: the
    artefacts predate the stage declarations.

    It is NOT closed by editing those artefacts to name a pipeline node.
    `contracts/reference/zyvrax-limb-source-lock.json` is a product
    contract; adding a back-pointer to make a proof pass is gaming the
    instrument, which is the one thing this whole file exists against.
    """
    for stage in compiled["stages"]:
        failed = set(stage["failed_proofs"])
        # UNPROVEN_ROUND_TRIP IS STILL UNIVERSAL. Nothing ties a produced
        # artefact back to the stage that produced it, on any of the
        # twelve.
        assert "UNPROVEN_ROUND_TRIP" in failed, (stage["node_id"], failed)
        # UNREGISTERED_GATE IS NO LONGER UNIVERSAL, and that is the one
        # piece of ground gained on 2026-09-15. The two stages added that
        # day declare gates that all resolve, because the registries that
        # answer them were added to the compiler in the same change:
        # `factory.qa.armgates.BY_NAME` (15), `factory.motion.visualgates
        # .BY_NAME` (4) and `factory.generation.spendgates.BY_NAME` (2)
        # were all invisible to proof 4 before it.
        #
        # `visual_runtime_screenshots_present` is the sharpest case. It
        # was written for exactly the failure that shipped -- its own
        # describe reads "An offline render agreeing with itself is the
        # loop that shipped an arm nobody had seen in VRChat" -- and it
        # sat two imports away from a compiler that could not see it.
        if stage["node_id"] in GATES_ALL_RESOLVE:
            assert "UNREGISTERED_GATE" not in failed, (
                stage["node_id"], failed,
                "this stage's gates all resolve; if that regressed, a "
                "registry was dropped from _gate_registries()")
        else:
            assert "UNREGISTERED_GATE" in failed, (stage["node_id"], failed)


def test_produces_paths_are_only_committed_artefacts_that_exist(compiled):
    """No placeholder paths. Six stages have none and that is honest.

    A `produces_paths` naming a file that is not there would turn proof
    8 into a lie in the other direction -- and most of these stages
    genuinely write into the gitignored `builds/` tree or do not exist
    yet.
    """
    named = 0
    for node in RW.NODES:
        for rel in node.get("produces_paths", ()):
            assert (REPO / rel).is_file(), (node["node_id"], rel)
            named += 1
    assert named == 6, (
        "six committed artefacts. The sixth is "
        "docs/references/headset-captures/lord-z/MANIFEST.json, named by "
        "the runtime-test stage added 2026-09-15. Its OTHER artefacts -- "
        "the human-test receipts -- live in the gitignored builds/ tree "
        "and are deliberately not named, exactly as the generation "
        "stage names none for its ledger slot")


def test_the_compiler_asks_eight_registries_and_says_which_answered(compiled):
    """CORRECTED 2026-09-08 by lane w1-gate-registry, which measured it.

    This test used to be called "the compiler asks one registry and
    there are two", and both halves of that were wrong. Proof 4 asked
    `factory.motion.gates.GATE_LIBRARY` alone -- that part was right --
    but the census found **FIVE** registries holding 59 unique gates,
    not two:

        factory.motion.gates.GATE_LIBRARY        43
        factory.qa.zyvrax_gates.GATES            23
        factory.avatar.limbadapters.adapters      7
        factory.avatar.depgraph.DOMAIN_GATES      6
        factory.motion.rigweights.BY_NAME         3

    The witness that started this resolves now: `no_unweighted_vertices`
    is answered by `factory.motion.rigweights.BY_NAME`, which is where
    ZH7 said it was registered and which proof 4 could not see.

    AND IT DID NOT WIDEN. `region_override_authored_where_needed` is
    registered NOWHERE and still refuses proof 4, and the failure now
    lists every registry searched. `compiled_count` is still 0 of 10.
    """
    census = compiled.get("gate_registry_census")
    assert census, "the census is part of the deliverable"
    # FIVE BECAME EIGHT on 2026-09-15. armgates, visualgates and
    # spendgates all existed and none was searched: each registers into
    # GATE_LIBRARY only through an opt-in register_all() that nothing
    # calls at import, so proof 4 could not see a single one of their 21
    # gates. They are read BY NAME here, never by calling register_all(),
    # so this stays a question about what exists and never a mutation of
    # a shared dict.
    #
    # EIGHT BECAME NINE on 2026-09-17: `factory.qa.replacementgates`, the
    # ten Replacement Contract rules. Those did not exist in any registry
    # because the pipeline had no field in which a stage could say what
    # it REMOVES, so four successive Lord Z cuff rebuilds appended beside
    # the original and the fourth reached a visual review carrying two
    # cuff bands per forearm.
    # NINE BECAME TEN on 2026-09-18: `factory.qa.wholecharacter`, the
    # seven whole-character architecture gates. They differ from every
    # registry above in what they CONSUME -- each reads a bound measured
    # fact whose receipt this process re-reads and re-hashes, rather than
    # a number the caller supplied, and joins candidate status against
    # the current mission and lineage rather than a surviving record.
    assert census["registry_count"] == 10
    by_name = {row["registry"]: row["count"] for row in census["registries"]}
    assert by_name["factory.motion.gates.GATE_LIBRARY"] == 43
    assert by_name["factory.motion.rigweights.BY_NAME"] == 3
    assert by_name["factory.qa.armgates.BY_NAME"] == 15
    assert by_name["factory.motion.visualgates.BY_NAME"] == 4
    assert by_name["factory.generation.spendgates.BY_NAME"] == 2
    assert by_name["factory.qa.replacementgates.BY_NAME"] == 10
    assert by_name["factory.qa.wholecharacter.BY_NAME"] == 7

    stage = next(s for s in compiled["stages"]
                 if s["node_id"] == "fit_and_weight")
    proof = next(p for p in stage["proofs"]
                 if p["proof"] == "UNREGISTERED_GATE")
    assert proof["ok"] is False
    # the one that genuinely does not exist, still refused
    assert proof["gates"] == ["region_override_authored_where_needed"]
    # and the one that does, resolved and ATTRIBUTED
    assert proof["resolved_by"]["no_unweighted_vertices"] == [
        "factory.motion.rigweights.BY_NAME"]
    assert len(proof["searched_registries"]) == 10


def test_declaring_a_stage_does_not_ratify_the_standard():
    """The document must keep saying so, in its own bytes.

    A pipeline contract that quietly read as ratification would be the
    second authority the audit forbids.
    """
    doc = json.loads(RW.contract_file().read_text(encoding="utf-8"))
    assert "RATIFIES NOTHING" in doc["how_to_read_this"]
    assert "PROPOSED_NOT_RATIFIED" in doc["how_to_read_this"]
    standard = (REPO / "docs" / "REGION-AUTHORING-STANDARD.md").read_text(
        encoding="utf-8")
    assert "status: PROPOSED_NOT_RATIFIED" in standard


def test_the_scope_is_regions_and_items_not_only_regions():
    """The audit widened this and the widening must not quietly lapse.

    Garments and items were never in the ten stages, and there is no
    Lord Z garment workflow to replay -- PC1 delivered six meshes and
    not one garment. If the word disappears from the document, the
    clothing specialisation goes back to being nobody's stage.
    """
    doc = json.loads(RW.contract_file().read_text(encoding="utf-8"))
    note = doc["note"]
    assert "garment" in note and "item" in note
    standard = (REPO / "docs" / "REGION-AUTHORING-STANDARD.md").read_text(
        encoding="utf-8")
    assert "every region, every garment, every item" in standard
