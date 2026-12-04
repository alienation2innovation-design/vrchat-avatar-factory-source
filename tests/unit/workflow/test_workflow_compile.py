"""A stage is not accepted because its entrypoint exists.

That is the requirement this compiler is built around, and it is the
difference between a workflow document and a workflow. This repository
is full of things that exist and do nothing: three contracts parsed by
no code, a contract declaring three gates that were hand-transcribed and
never registered, a scheduling loop that has never run, a driver every
caller bypasses. Every one of those passes "the file is there".

So each of the eight proofs gets a test that makes it fail.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from factory.workflow import compile as W

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    (tmp_path / "contracts" / "pipeline").mkdir(parents=True)
    (tmp_path / "blender_scripts").mkdir()
    return tmp_path


def write_graph(repo, node, extra_files=None):
    (repo / "contracts" / "pipeline" / "p.json").write_text(json.dumps({
        "schema": W.GRAPH_SCHEMA, "pipeline_id": "test-pipeline",
        "nodes": [node]}), encoding="utf-8")
    for rel, body in (extra_files or {}).items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True,
                   capture_output=True)


def only(report):
    return report["stages"][0]


# ---------------------------------------------------------------------
# 1 - backward compatibility with the schema it generalises
# ---------------------------------------------------------------------

def test_a_node_without_an_entrypoint_does_not_crash(repo):
    """Every one of the 18 live nodes lacks the field. Adding it must be
    optional or the compiler is a breaking change to a consumed schema."""
    write_graph(repo, {"node_id": "n1", "stage": "does something"})
    assert only(W.compile_workflow(repo))["verdict"] == \
        W.UNDECLARED_ENTRYPOINT


def test_the_live_pipeline_graphs_are_still_readable_by_depgraph():
    """`factory/avatar/depgraph.py` consumes af-pipeline-graph/1 for
    staleness reasoning. The compiler must not have disturbed it."""
    from factory.avatar import depgraph
    graph = depgraph.load_graph("lord-zyvrax-limb", REPO_ROOT)
    nodes = graph.get("nodes") if isinstance(graph, dict) else graph
    assert len(nodes) == 18


def test_the_live_tree_compiles_only_the_wired_route_and_says_why():
    """The honest current state, and it is no longer one reason.

    WHEN THIS WAS WRITTEN every declared stage failed the SAME way:
    `UNDECLARED_ENTRYPOINT`, 37 stages bound to nothing executable. That
    assertion is what this test was for.

    `region-item-workflow` (2026-09-08) declares ten stages that DO name
    an entrypoint, and every one of them resolves and is reachable. They
    fail further down the list instead -- on the gate proof -- so the
    all-one-verdict assertion is no longer true and pinning it would
    force the next pipeline to be as unbound as the first three.

    AND ON 2026-09-17 IT STOPPED BEING ZERO. `cuff-replacement` declares
    one stage -- `cuff_replace_transaction`, the canonical entrypoint for
    the Lord Z cuff REPLACE -- and it satisfies all nine proofs including
    round-trip reachability. Pinning `compiled_count == 0` from here on
    would forbid the factory from ever wiring anything, which is the
    opposite of what this test is for.

    What the test is actually protecting is unchanged and is asserted
    below: the report is NOT authoritative while any stage is unwired,
    only genuinely wired stages compile, and every stage that does not
    fails for a NAMED reason from the compiler's own vocabulary rather
    than an unclassified one.
    """
    report = W.compile_workflow(REPO_ROOT)
    assert report["stage_count"] >= 18
    assert report["authoritative"] is False

    # a stage compiles only by passing all nine proofs; none may compile
    # with a failure recorded beside it
    compiled = [s for s in report["stages"] if s["verdict"] == W.COMPILED]
    for stage in compiled:
        assert stage["failed_proofs"] == [], stage["node_id"]
        assert len(stage["proofs"]) == 9
        assert all(p["ok"] for p in stage["proofs"]), stage["node_id"]
    # and the one that does is the wired cuff replacement route
    assert [s["node_id"] for s in compiled] == ["cuff_replace_transaction"]
    assert report["compiled_count"] < report["stage_count"], (
        "authoritative would then be True, and most of the factory is "
        "still unwired")

    named = {W.UNDECLARED_ENTRYPOINT, W.DISCONNECTED_IMPLEMENTATION,
             W.UNREACHABLE_IMPLEMENTATION, W.UNPARSED_CONTRACT,
             W.UNREGISTERED_GATE, W.UNENFORCED_RESOURCE,
             W.UNPRODUCIBLE_EVIDENCE, W.UNRATIFIED_AUTHORITY,
             W.SUPERSEDED_SOURCE, W.UNPROVEN_ROUND_TRIP}
    for stage in report["stages"]:
        assert stage["verdict"] in named | {W.COMPILED}, (
            stage["node_id"], stage["verdict"])

    # And the original claim, kept where it is still true: the three
    # pipelines that predate region-item-workflow declare no entrypoint
    # at all, and that has not quietly been fixed by someone adding one.
    #
    # NAMED, not "everything that is not region-item-workflow". The
    # negative form meant every pipeline added afterwards inherited the
    # claim, so wiring `cuff-replacement` broke an assertion about three
    # older pipelines it has nothing to do with.
    older = [s for s in report["stages"]
             if s["pipeline"] in ("bone-move-intention", "lord-zyvrax-limb",
                                  "lord-zyvrax-parity")]
    assert older, "the older pipelines must still be compiled here"
    assert all(s["verdict"] == W.UNDECLARED_ENTRYPOINT for s in older)


# ---------------------------------------------------------------------
# 2 - each proof can fail
# ---------------------------------------------------------------------

def test_an_entrypoint_that_is_not_there_fails_as_disconnected(repo):
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/ghost.py"})
    stage = only(W.compile_workflow(repo))
    assert stage["verdict"] == W.DISCONNECTED_IMPLEMENTATION
    assert "only in schema" in stage["proofs"][0]["why"]


def test_an_entrypoint_nothing_calls_fails_as_unreachable(repo):
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/lonely.py"},
                {"blender_scripts/lonely.py": "x = 1\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNREACHABLE_IMPLEMENTATION in stage["failed_proofs"]


def test_an_unregistered_gate_fails_the_stage(repo):
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/a.py",
                       "domain_gates": ["a_gate_nobody_registered"]},
                {"blender_scripts/a.py": "x = 1\n",
                 "blender_scripts/b.py": "import a\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNREGISTERED_GATE in stage["failed_proofs"]


def test_a_stage_naming_no_output_cannot_prove_evidence(repo):
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/a.py"},
                {"blender_scripts/a.py": "x = 1\n",
                 "blender_scripts/b.py": "import a\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNPRODUCIBLE_EVIDENCE in stage["failed_proofs"]


def test_a_stage_claiming_blender_without_the_lease_is_unenforced(repo):
    """The declaration and the enforcement must agree."""
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/w.py",
                       "resource": "blender", "produces": "a candidate"},
                {"blender_scripts/w.py":
                     "bpy.ops.wm.save_as_mainfile(filepath='x')\n",
                 "blender_scripts/caller.py": "import w\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNENFORCED_RESOURCE in stage["failed_proofs"]


def test_taking_the_lease_satisfies_the_resource_proof(repo):
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/w.py",
                       "resource": "blender", "produces": "a candidate"},
                {"blender_scripts/w.py":
                     "from factory.supervisor.blendwriter import BlendWriter\n"
                     "with BlendWriter('.', stage='w') as writer:\n"
                     "    bpy.ops.wm.save_as_mainfile(filepath='x')\n",
                 "blender_scripts/caller.py": "import w\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNENFORCED_RESOURCE not in stage["failed_proofs"]


def test_an_unratified_authority_fails_the_stage(repo):
    (repo / "contracts" / "rigging").mkdir(parents=True)
    (repo / "contracts" / "rigging" / "plan.json").write_text(
        json.dumps({"schema": "af-rigging-contract/1",
                    "status": "AUTHORED_NOT_RATIFIED"}), encoding="utf-8")
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/a.py",
                       "produces": "x",
                       "requires_contracts":
                           ["contracts/rigging/plan.json"]},
                {"blender_scripts/a.py": "x = 1\n",
                 "blender_scripts/b.py": "import a\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNRATIFIED_AUTHORITY in stage["failed_proofs"] or \
        W.UNPARSED_CONTRACT in stage["failed_proofs"]


# ---------------------------------------------------------------------
# 3 - a stage CAN compile
# ---------------------------------------------------------------------

def test_what_used_to_be_enough_is_no_longer_enough(repo):
    """THE STANDARD GOT STRICTER, and this test records that rather than
    being deleted.

    Under the original eight proofs this node compiled: a resolvable
    entrypoint, a real caller, no unregistered gate, a named output. It
    no longer does, because the ninth proof asks what the other eight
    never did -- did this stage ever actually PRODUCE something that
    points back at it? A caller proves somebody COULD run it. Only
    evidence proves somebody DID.
    """
    write_graph(repo, {
        "node_id": "n", "stage": "measure something",
        "entrypoint": "blender_scripts/probe.py",
        "produces": "a measurement JSON",
        "owned_blender_data": "none. This stage opens no .blend"},
        {"blender_scripts/probe.py": "x = 1\n",
         "blender_scripts/driver.py": "import probe\n"})
    stage = only(W.compile_workflow(repo))
    assert stage["failed_proofs"] == [W.UNPROVEN_ROUND_TRIP]
    assert W.compile_workflow(repo)["authoritative"] is False


# ---------------------------------------------------------------------
# 4 - the inverse: capability that vanished from the workflow
# ---------------------------------------------------------------------

def test_an_implementation_with_no_stage_surfaces_as_undeclared(repo):
    write_graph(repo, {"node_id": "n", "stage": "s",
                       "entrypoint": "blender_scripts/declared.py",
                       "produces": "x"},
                {"blender_scripts/declared.py": "x = 1\n",
                 "blender_scripts/orphan.py":
                     "bpy.ops.wm.save_as_mainfile(filepath='y')\n"})
    report = W.compile_workflow(repo)
    paths = {row["path"] for row in report["undeclared_capabilities"]}
    assert "blender_scripts/orphan.py" in paths


#: Modules that genuinely mutate Blender and are declared by no stage in
#: the production graph. NAMED, because the count they used to be
#: asserted with was `> 50` -- chosen when the census reported 77, and
#: the census now reports 50 exactly, so the old form failed by one on a
#: correction. `>= 50` was considered and refused: it would preserve the
#: same bad invariant one number lower, and the next honest
#: reclassification breaks it again.
#:
#: Each of these calls a mutation API in its own body. If the workflow
#: graph ever declares one, DELETE it from this tuple in the same change
#: that declares it -- that is a real improvement and should be a
#: deliberate edit, not a total quietly drifting down.
UNDECLARED_WRITER_SENTINELS = (
    "blender_scripts/entry.py",
    "blender_scripts/authoring/beeruz_prerig_audit.py",
)

#: DECLARED since this list was written, and removed from it in the same
#: change, exactly as the failure message below instructs.
#:
#: `u0_export.py` is the entrypoint of `region-item-workflow`'s stage I,
#: `integrate_exact_candidate` (2026-09-08). The census is right that it
#: is no longer undeclared. It is emphatically NOT verified: that stage
#: compiles to UNREGISTERED_GATE like the other nine, and being named by
#: a pipeline document is not being gated by one.
NOW_DECLARED = (
    "blender_scripts/authoring/lb_unity/u0_export.py",
)


def test_the_live_tree_has_undeclared_blender_writers():
    """A FLOOR ON HOW BAD THE TREE IS, stated as which modules rather
    than how many.

    The claim being refused is "there are no undeclared writers", and a
    count was a poor way to refuse it: it moved whenever the detector
    got more accurate, which has nothing to do with whether the workflow
    graph declares anything. These three are undeclared today and each
    is an unambiguous writer -- entry.py and beeruz_prerig_audit.py call
    save_as_mainfile, u0_export.py produces the FBX that becomes the
    Unity avatar.
    """
    report = W.compile_workflow(REPO_ROOT)
    undeclared = {row["path"] for row in report["undeclared_capabilities"]}
    missing = [rel for rel in UNDECLARED_WRITER_SENTINELS
               if rel not in undeclared]
    assert missing == [], {
        "no_longer_reported_as_undeclared": missing,
        "what_to_do": (
            "either the workflow graph now declares these -- in which "
            "case delete them from UNDECLARED_WRITER_SENTINELS in the "
            "same change -- or the census stopped seeing a writer it "
            "must see."),
    }
    assert all(row["kind"] == W.UNDECLARED_CAPABILITY
               for row in report["undeclared_capabilities"])


def test_undeclared_is_reported_but_not_called_an_error():
    report = W.compile_workflow(REPO_ROOT)
    assert "not an error" in report["why_undeclared_is_reported"]
    assert "never silent" in report["why_undeclared_is_reported"]


def test_the_rule_is_stated_in_the_output():
    report = W.compile_workflow(REPO_ROOT)
    assert "NOT accepted because its declared entrypoint exists" in \
        report["the_rule"]


# ---------------------------------------------------------------------
# 5 - ROUND-TRIP REACHABILITY
# ---------------------------------------------------------------------

def _round_trip_node(**over):
    node = {"node_id": "measure_arm", "stage": "measure the arm",
            "entrypoint": "blender_scripts/probe.py",
            "produces": "a measurement",
            "produces_paths": ["builds/out/measure_arm.json"],
            "owned_blender_data": "none. This stage opens no .blend"}
    node.update(over)
    return node


def test_a_caller_alone_does_not_close_the_loop(repo):
    """The loop needs evidence pointing BACK. A stage with a caller and
    nothing produced has not run."""
    write_graph(repo, _round_trip_node(),
                {"blender_scripts/probe.py": "x = 1\n",
                 "blender_scripts/driver.py": "import probe\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNPROVEN_ROUND_TRIP in stage["failed_proofs"]
    proof = [p for p in stage["proofs"]
             if p["proof"] == W.UNPROVEN_ROUND_TRIP][0]
    assert "has never run cannot round-trip" in proof["why"]


def test_a_node_naming_no_produced_path_cannot_round_trip(repo):
    write_graph(repo, _round_trip_node(produces_paths=[]),
                {"blender_scripts/probe.py": "x = 1\n",
                 "blender_scripts/driver.py": "import probe\n"})
    proof = [p for p in only(W.compile_workflow(repo))["proofs"]
             if p["proof"] == W.UNPROVEN_ROUND_TRIP][0]
    assert "names no concrete produced path" in proof["why"]


def test_evidence_that_does_not_name_the_stage_does_not_attribute(repo):
    """Anyone could have written those files."""
    write_graph(repo, _round_trip_node(),
                {"blender_scripts/probe.py": "x = 1\n",
                 "blender_scripts/driver.py": "import probe\n",
                 "builds/out/measure_arm.json": '{"unrelated": true}\n'})
    proof = [p for p in only(W.compile_workflow(repo))["proofs"]
             if p["proof"] == W.UNPROVEN_ROUND_TRIP][0]
    assert "none names the stage" in proof["why"]


def test_the_loop_closes_when_the_artefact_names_the_stage(repo):
    write_graph(repo, _round_trip_node(),
                {"blender_scripts/probe.py": "x = 1\n",
                 "blender_scripts/driver.py": "import probe\n",
                 "builds/out/measure_arm.json":
                     '{"node_id": "measure_arm", "value": 1}\n'})
    stage = only(W.compile_workflow(repo))
    assert W.UNPROVEN_ROUND_TRIP not in stage["failed_proofs"]
    assert stage["verdict"] == W.COMPILED, stage["failed_proofs"]


def test_a_declaration_can_never_close_its_own_loop(repo):
    """THE circularity guard. The pipeline contract names the entrypoint;
    counting that as a caller made every declared stage reachable BY
    VIRTUE OF BEING DECLARED."""
    write_graph(repo, _round_trip_node(),
                {"blender_scripts/probe.py": "x = 1\n"})
    stage = only(W.compile_workflow(repo))
    assert W.UNREACHABLE_IMPLEMENTATION in stage["failed_proofs"] or \
        W.UNPROVEN_ROUND_TRIP in stage["failed_proofs"]


def test_the_rule_names_round_trip_reachability():
    rule = W.compile_workflow(REPO_ROOT)["the_rule"]
    assert "ROUND-TRIP REACHABILITY" in rule
    assert "never evidence" in rule


# =====================================================================
# 6 - THE Z32 SLICE: `reference_authority`, wired and MEASURED, and the
#     two reasons the wiring is not committed to the contract
# =====================================================================
#
# THE SLICE. `lord-zyvrax-limb` node `reference_authority` -- the root
# of the limb pipeline, the only limb stage that opens no .blend, and
# the one whose declared output already exists on disk with a real
# loader/validator behind it. It was chosen because it is the only node
# of the eighteen where all four easy-to-fake proofs can be answered
# from artefacts that already exist, so nothing has to be manufactured
# to make it true.
#
# THE WIRING IS NOT WRITTEN INTO contracts/pipeline/lord-zyvrax-limb.json
# AND MUST NOT BE. That file declares
#
#     "generated_by": "tests/unit/avatar/test_limb_pipeline_graph.py --write"
#
# and `tests/unit/avatar/test_limb_pipeline_graph.py
# ::test_the_committed_contract_matches_the_document` compares it BYTE
# FOR BYTE against `LIMB_PIPELINE_DOCUMENT`. Measured: adding the two
# fields below to the JSON alone turns that test from `25 passed` to
# `1 failed, 24 passed`, and the only non-drifting way to add them is
# to edit `_NODES` in that test module -- which this lane does not own.
# So the wiring is exercised here, against the LIVE tree, through the
# compiler's own proof functions, and the patch is handed to the Lead
# in docs/r14/ZYVRAX-WORKFLOW-SLICE.md.

#: The entrypoint the stage should declare. `factory/limbref/emit.py`
#: is the module that LOADS AND VALIDATES the source lock
#: (`sourcelock.assert_no_unmapped_source()`) and emits the three
#: generated reference contracts beside it.
WIRED_ENTRYPOINT = "factory/limbref/emit.py"

#: What the node already says it produces, as a concrete path.
#: `expected_output` names it in prose; `produces_paths` is the form
#: the round-trip proof can glob.
WIRED_PRODUCES = ["contracts/reference/zyvrax-limb-source-lock.json"]

#: The two gates `reference_authority` declares. Both are DOMAIN gates.
LIMB_DOMAIN_GATES = ("authority_resolved_per_feature",
                     "reference_gaps_declared")


def find_stage(report, pipeline, node_id):
    for stage in report["stages"]:
        if stage["pipeline"] == pipeline and stage["node_id"] == node_id:
            return stage
    raise AssertionError(
        f"no stage {node_id!r} in pipeline {pipeline!r}; the report "
        f"carries {report['stage_count']} stages")


@pytest.fixture(scope="module")
def live_report():
    return W.compile_workflow(REPO_ROOT)


@pytest.fixture(scope="module")
def live_inputs():
    """Exactly the inputs `compile_workflow` hands its nine proofs.

    Built once. `_invocation_index` reads every tracked text file in the
    repository, so computing it per test would put minutes into the
    unit suite for no extra information.
    """
    from factory.motion import gates as gates_mod
    from factory.supervisor import lease
    parsed, statuses = W._contract_facts(REPO_ROOT)
    return {
        "library": set(getattr(gates_mod, "GATE_LIBRARY", {})),
        "unleased": set(lease.unleased_blend_writers(REPO_ROOT)),
        "invoked": W._invocation_index(REPO_ROOT),
        "evidence": W._evidence_index(REPO_ROOT),
        "parsed": parsed,
        "statuses": statuses,
        "superseded": W._superseded_paths(REPO_ROOT),
    }


def wired_reference_authority():
    """The live node, plus the two fields the slice would add."""
    path = (REPO_ROOT / "contracts" / "pipeline" /
            "lord-zyvrax-limb.json")
    graph = json.loads(path.read_text(encoding="utf-8"))
    node = [n for n in graph["nodes"]
            if n["node_id"] == "reference_authority"][0]
    node["entrypoint"] = WIRED_ENTRYPOINT
    node["produces_paths"] = list(WIRED_PRODUCES)
    return node


def run_nine_proofs(node, inputs):
    """The nine proofs, in `compile_workflow`'s own order."""
    return [
        W._prove_entrypoint_resolves(REPO_ROOT, node),
        W._prove_reachable(REPO_ROOT, node, inputs["invoked"]),
        W._prove_contracts_parsed(REPO_ROOT, node, inputs["parsed"]),
        W._prove_gates_registered(node, inputs["library"]),
        W._prove_resource_enforced(REPO_ROOT, node, inputs["unleased"]),
        W._prove_evidence_producible(REPO_ROOT, node),
        W._prove_authority_ratified(REPO_ROOT, node, inputs["statuses"]),
        W._prove_not_superseded(node, inputs["superseded"]),
        W._prove_round_trip(REPO_ROOT, node, inputs["invoked"],
                            inputs["evidence"]),
    ]


# ---------------------------------------------------------------------
# 6a - the brief's assertion, failing, with the failure text recorded
# ---------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason=(
    "MEASURED 2026-09-05 on the live tree at base 7e25673. With the "
    "slice wired, `reference_authority` fails exactly one of nine "
    "proofs, verbatim: UNREGISTERED_GATE -- '2 required gate(s) are "
    "not in GATE_LIBRARY. A gate that is defined and never registered "
    "never runs', naming ['authority_resolved_per_feature', "
    "'reference_gaps_declared']. Both of those gates ARE registered "
    "and DO run -- in `factory.avatar.limbadapters`, which is the "
    "registry `domain_gates` is resolved against, and which shares "
    "ZERO names with `factory.motion.gates.GATE_LIBRARY`. Unwired, as "
    "the contract stands today, it fails first as "
    "UNDECLARED_ENTRYPOINT. STRICT: the day this passes, the marker "
    "must come off rather than the test being left as decoration."))
def test_reference_authority_stage_compiles_on_live_tree(live_report):
    stage = find_stage(live_report, "lord-zyvrax-limb",
                       "reference_authority")
    assert stage["verdict"] == W.COMPILED, stage["failed_proofs"]


def test_the_unwired_stage_still_fails_as_undeclared_entrypoint(
        live_report):
    """The committed contract is UNCHANGED by this lane, so the honest
    baseline is preserved: all 37 stages, this one included, still name
    the same failure they named before the lane ran."""
    stage = find_stage(live_report, "lord-zyvrax-limb",
                       "reference_authority")
    assert stage["verdict"] == W.UNDECLARED_ENTRYPOINT
    assert stage["entrypoint"] is None
    # THE BASELINE THIS PROTECTS IS "reference_authority IS STILL
    # UNWIRED", not "nothing anywhere compiles". `compiled_count == 0`
    # was a fair proxy for that until 2026-09-17, when the
    # `cuff-replacement` route was wired and compiled; keeping the proxy
    # would have made wiring any stage break a test about a different
    # stage entirely.
    assert stage["node_id"] not in [
        s["node_id"] for s in live_report["stages"]
        if s["verdict"] == W.COMPILED]


# ---------------------------------------------------------------------
# 6b - the wiring is real: eight of the nine proofs hold
# ---------------------------------------------------------------------

def test_the_wired_slice_holds_eight_of_the_nine_proofs(live_inputs):
    """Not a hypothetical. Every one of these is answered against the
    LIVE tree, from artefacts that already exist."""
    proofs = run_nine_proofs(wired_reference_authority(), live_inputs)
    failed = [p["proof"] for p in proofs if not p["ok"]]
    assert len(proofs) == 9
    assert failed == [W.UNREGISTERED_GATE], failed


def test_the_wired_entrypoint_resolves_and_has_real_callers(live_inputs):
    """REACHABILITY, and the declaration is not its own caller: the
    pipeline contract is excluded from the invocation index, so every
    caller counted here is a genuine one."""
    node = wired_reference_authority()
    resolves = W._prove_entrypoint_resolves(REPO_ROOT, node)
    reachable = W._prove_reachable(REPO_ROOT, node, live_inputs["invoked"])
    assert resolves["ok"], resolves
    assert reachable["ok"], reachable
    callers = set(reachable["by"])
    assert "tests/unit/limbref/test_emit.py" in callers
    assert not any(c.startswith("contracts/pipeline/") for c in callers)


def test_the_wired_slice_closes_the_round_trip(live_inputs):
    """node -> entrypoint -> caller -> produced artefact -> node."""
    proof = W._prove_round_trip(REPO_ROOT, wired_reference_authority(),
                                live_inputs["invoked"],
                                live_inputs["evidence"])
    assert proof["ok"], proof
    assert proof["attributed"] == WIRED_PRODUCES


def test_the_round_trip_attribution_here_is_a_prose_mention():
    """SAID OUT LOUD RATHER THAN DRESSED UP.

    `_prove_round_trip` attributes an artefact to a stage when the
    evidence index maps it OR when the stage id appears in the file's
    first 8 KB. This slice attributes on the SECOND route: the source
    lock names `reference_authority` in `why_this_edit_exists` prose,
    left there by lane z5-limb-adapters. That is a real mention by the
    stage's own declared output, not a coincidence -- but it is a
    substring, not a structured receipt, and a reader is entitled to
    know which of the two routes carried the proof.
    """
    path = (REPO_ROOT / "contracts" / "reference" /
            "zyvrax-limb-source-lock.json")
    head = W._peek(path)
    assert "reference_authority" in head
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "stage" not in payload


# ---------------------------------------------------------------------
# 6c - the blocking proof asks the wrong registry
# ---------------------------------------------------------------------

def test_the_declared_domain_gates_are_registered_and_do_run():
    """THE DEMONSTRATION.

    The compiler's fourth proof says of these two names: 'A gate that
    is defined and never registered never runs.' Both are registered,
    and both run, and both return a real verdict with a reason. What
    they are not in is `factory.motion.gates.GATE_LIBRARY` -- a
    different registry, holding a different vocabulary, for a different
    field.
    """
    from factory.avatar import limbadapters

    registered = limbadapters.adapters()
    for gate in LIMB_DOMAIN_GATES:
        assert gate in registered, sorted(registered)
        row = registered[gate](REPO_ROOT)
        assert row["gate"] == gate
        assert row["status"] in limbadapters.GATE_STATUSES
        assert len(row["why"]) > 10


def test_domain_gates_are_adapter_vocabulary(live_inputs):
    """`domain_gates` in af-pipeline-graph/1 is the DOMAIN-ADAPTER
    vocabulary, resolved by `factory.avatar.depgraph.gates_for` and
    answered by `factory.avatar.limbadapters`. Every gate the adapter
    layer registers is a gate the limb graph declares -- which is what
    makes it the right registry for the field."""
    from factory.avatar import limbadapters

    graph = json.loads((REPO_ROOT / "contracts" / "pipeline" /
                        "lord-zyvrax-limb.json").read_text(
                            encoding="utf-8"))
    declared = set()
    for node in graph["nodes"]:
        declared |= set(node.get("domain_gates") or ())
    assert set(limbadapters.adapters()) <= declared
    assert set(LIMB_DOMAIN_GATES) <= declared


def test_no_limb_node_can_satisfy_the_gate_proof_as_it_stands(
        live_inputs):
    """THE SCOPE OF THE BLOCKER, stated as a number rather than a
    worry: it is not that this one stage is under-declared. Every one
    of the eighteen limb nodes declares at least one `domain_gates`
    name, and not one of those names is in `GATE_LIBRARY`, so proof
    four refuses all eighteen no matter what else is wired."""
    graph = json.loads((REPO_ROOT / "contracts" / "pipeline" /
                        "lord-zyvrax-limb.json").read_text(
                            encoding="utf-8"))
    refused = [n["node_id"] for n in graph["nodes"]
               if not W._prove_gates_registered(
                   n, live_inputs["library"])["ok"]]
    assert len(graph["nodes"]) == 18
    assert len(refused) == 18, refused


# ---------------------------------------------------------------------
# 6d - the contract is a projection, not a source
# ---------------------------------------------------------------------

def test_the_limb_contract_declares_its_own_generator():
    """WHY THIS LANE DID NOT EDIT THE FILE IT OWNS. The JSON is a
    rendered projection of `_NODES` in a test module, guarded byte for
    byte. Editing the projection alone is drift, and the guard is
    right to say so."""
    graph = json.loads((REPO_ROOT / "contracts" / "pipeline" /
                        "lord-zyvrax-limb.json").read_text(
                            encoding="utf-8"))
    generator = graph["generated_by"]
    assert generator == ("tests/unit/avatar/test_limb_pipeline_graph"
                         ".py --write")
    assert (REPO_ROOT / "tests" / "unit" / "avatar" /
            "test_limb_pipeline_graph.py").is_file()
