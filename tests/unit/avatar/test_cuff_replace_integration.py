"""The cuff REPLACE transaction, on the real production route.

The Replacement Contract existed as tested code and evidence and was not
on the production route, so nothing stopped the next cuff rebuild
appending beside the original exactly as the last four did. These tests
pin the route itself: the binding, the one property the transaction
enforces, and the fact that the Blender writer is launched from the
transaction and from nowhere else.
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

from tools.af import cuff_replace
from tools.af import replacement_contract as RC

REPO = pathlib.Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.record_not_live


@pytest.fixture(scope="module")
def graph():
    return json.loads(
        (REPO / cuff_replace.PIPELINE_CONTRACT).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# the binding
# ---------------------------------------------------------------------

def test_the_binding_matches_the_bytes_it_names():
    """Every bound subject is re-checked against disk, every run.

    A binding is a claim about specific bytes. Re-reading it is the whole
    difference between this and the records that were read as
    present-tense truth.
    """
    ok, findings = cuff_replace.verify_binding(REPO)
    assert ok, [f for f in findings if not f["ok"]]
    by = {f["subject"]: f for f in findings}
    assert by["foundation B"]["actual"] == (
        "7f33522a3c39dc79cce999443ac8ba5dff86516263aa6b5595b4a53537b0e0ed")
    assert by["Meshy master visual target"]["actual"] == (
        "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f")
    assert by["Left ownership mask"]["faces"] == 801
    assert by["Right ownership mask"]["faces"] == 902
    assert by["operation"]["actual"] == "REPLACE"
    assert by["expected visible multiplicity per wrist"]["actual"] == 1


def test_a_binding_that_no_longer_matches_is_refused(tmp_path, monkeypatch):
    """A changed subject stops the transaction at `open`, not at review."""
    bound = cuff_replace.binding(REPO)
    broken = json.loads(json.dumps(bound))
    broken["ownership_mask"]["Left"]["face_index_sha256"] = "0" * 64
    monkeypatch.setattr(cuff_replace, "binding", lambda root=REPO: broken)
    with pytest.raises(cuff_replace.ReplacementRefused) as caught:
        cuff_replace.CuffReplaceTransaction.open(REPO)
    assert caught.value.stage == "open"
    assert "no longer matches" in caught.value.refusals[0]


# ---------------------------------------------------------------------
# the one property
# ---------------------------------------------------------------------

def test_a_component_cannot_be_authorised_before_the_removal():
    """THE enforcement. Four rebuilds would have stopped here.

    `cuff_refit.py` computed no old-face set at all and appended a second
    cuff. Through this route it cannot: permission to add a cuff
    component does not exist until the bound mask has been removed in the
    same transaction object.
    """
    tx = cuff_replace.CuffReplaceTransaction.open(REPO)
    with pytest.raises(cuff_replace.AppendWithoutRemoval) as caught:
        tx.authorise_component("Beeruz_ArmCuff_Left")
    assert caught.value.stage == "authorise_component"
    assert "may not be added beside the one it replaces" in \
        caught.value.refusals[0]
    assert tx.components == []


def test_the_removal_must_name_the_bound_digest_not_merely_claim_one():
    """A removal is a digest, not an intention."""
    tx = cuff_replace.CuffReplaceTransaction.open(REPO)
    with pytest.raises(cuff_replace.ReplacementRefused) as caught:
        tx.declare_removal({"Left": "0" * 64, "Right": "0" * 64})
    assert caught.value.refusals[0].startswith("rule 2:")
    with pytest.raises(cuff_replace.AppendWithoutRemoval):
        tx.authorise_component("Beeruz_ArmCuff_Left")


def test_a_removal_may_be_superseded_by_a_named_upstream_stage():
    """Gary's "removed OR superseded", with the name recorded."""
    tx = cuff_replace.CuffReplaceTransaction.open(REPO)
    digests = {s: spec["face_index_sha256"]
               for s, spec in tx.binding["ownership_mask"].items()}
    tx.declare_removal(digests, superseded_by="lord_z_arm_region_cut")
    assert tx.superseded == {"Left": "lord_z_arm_region_cut",
                             "Right": "lord_z_arm_region_cut"}
    tx.authorise_component("Beeruz_ArmCuff_Left")
    assert tx.components == ["Beeruz_ArmCuff_Left"]


# ---------------------------------------------------------------------
# the two runs, against the REAL measured census
# ---------------------------------------------------------------------

def _rejected_census():
    return json.loads(
        (REPO / "docs" / "r14" / "evidence" / "replacement-contract"
         / "rejected-candidate-layer-census.json").read_text(
             encoding="utf-8"))


def test_the_rejected_stacked_cuff_candidate_is_refused_by_the_real_gate():
    """Not a fixture: the census measured off `cuffs-retextured.blend`.

    It refuses at the earliest possible point and for the right reason --
    a separate cuff was requested while the fused one is still on the
    body.
    """
    ok, result = cuff_replace.gate(
        _rejected_census(), REPO,
        components=["Beeruz_ArmCuff_Left", "Beeruz_ArmCuff_Right"])
    assert ok is False
    assert result["refused_at"] == "authorise_component"
    assert "still on the body" in result["refusals"][0]
    # and the post-state gates agree, independently of where it stopped
    assert "exactly_one_visible_feature_instance" in result["gates_failed"]
    assert "fused_feature_counted_as_an_instance" in result["gates_failed"]
    assert "no_nested_or_stacked_feature_surfaces" in result["gates_failed"]


def test_claiming_the_removal_does_not_get_the_candidate_through():
    """The second layer: commit judges the measured post-state.

    A stage that lies about having removed the mask passes authorisation
    and is refused at commit, because the census still shows the fused
    instance.
    """
    tx = cuff_replace.CuffReplaceTransaction.open(REPO)
    digests = {s: spec["face_index_sha256"]
               for s, spec in tx.binding["ownership_mask"].items()}
    ok, result = cuff_replace.gate(
        _rejected_census(), REPO, removal_digests=digests,
        components=["Beeruz_ArmCuff_Left", "Beeruz_ArmCuff_Right"])
    assert ok is False
    assert result["refused_at"] == "commit"
    rules = {int(r.split(":")[0].split()[1]) for r in result["refusals"]}
    assert {4, 5, 6, 8, 10} <= rules, sorted(rules)


def test_the_bounded_positive_control_passes_through_the_same_entrypoint():
    """A refusal-only gate is not a gate.

    The control is the real rejected census with the fused instance
    removed -- the post-state a correct REPLACE produces -- and it is
    labelled in its own payload as not being a measurement of a candidate
    that exists, because none does yet.
    """
    census = cuff_replace.positive_control_census(REPO)
    assert census["derived_from"][
        "is_a_measurement_of_an_existing_candidate"] is False
    own = json.loads((REPO / cuff_replace.OWNERSHIP).read_text(
        encoding="utf-8"))
    digests = {s: own["sides"][s]["ownership_mask"]["face_index_sha256"]
               for s in own["sides"]}
    ok, result = cuff_replace.gate(
        census, REPO, removal_digests=digests,
        components=["Beeruz_ArmCuff_Left", "Beeruz_ArmCuff_Right"])
    assert ok is True, result.get("refusals")
    assert result["gates_failed"] == []
    assert {v["status"] for v in result["gates"]} == {"PASS"}


# ---------------------------------------------------------------------
# the route is the only route
# ---------------------------------------------------------------------

def test_the_blender_writer_is_launched_from_this_entrypoint_alone():
    """A guard nothing has to go through guards nothing.

    Any tracked launcher that runs `cuff_rebuild.py` outside this
    transaction is a route around the contract, which is how four
    rebuilds appended.
    """
    import subprocess

    writer = pathlib.Path(cuff_replace.WRITER).name
    done = subprocess.run(["git", "ls-files"], cwd=str(REPO),
                          capture_output=True, text=True)
    allowed = {"tools/af/cuff_replace.py",
               "contracts/pipeline/cuff-replacement.json",
               "tests/unit/avatar/test_cuff_replace_integration.py",
               cuff_replace.WRITER}
    # NAMING THE WRITER IS NOT LAUNCHING IT. The audit tables and the
    # replacement contract both carry `blender_scripts/qa/cuff_rebuild.py`
    # as DATA, and a first version of this test convicted them because
    # the path itself begins with "blender". A launch hands the file to
    # Blender's --python flag or to a subprocess; a citation does not.
    verbs = ("--python", "subprocess", "popen", "blender.exe",
             "check_call", "check_output")
    offenders = []
    for rel in [f for f in done.stdout.split() if f]:
        if rel in allowed or rel.rsplit(".", 1)[-1] not in ("py", "cmd",
                                                            "sh", "ps1"):
            continue
        try:
            body = (REPO / rel).read_text(encoding="utf-8",
                                          errors="replace")
        except OSError:                            # pragma: no cover
            continue
        for line in body.split("\n"):
            low = line.lower()
            if writer in line and any(v in low for v in verbs):
                offenders.append(rel)
                break
    assert offenders == [], (
        "these tracked launchers run the cuff writer outside the "
        "replacement transaction: %s" % offenders)


def test_the_execute_route_is_wired_and_refused_under_the_production_stop():
    """Refused, not silently absent. The route exists and says no."""
    body = (REPO / "tools" / "af" / "cuff_replace.py").read_text(
        encoding="utf-8")
    assert cuff_replace.WRITER in body, (
        "the transaction does not name the writer it owns")
    assert "production stop" in body


# ---------------------------------------------------------------------
# the stage compiles
# ---------------------------------------------------------------------

def test_the_stage_declares_all_ten_gates_and_they_resolve(graph):
    from factory.workflow.compile import _gate_registries

    node = graph["nodes"][0]
    assert node["node_id"] == cuff_replace.NODE_ID
    assert node["entrypoint"] == "tools/af/cuff_replace.py"
    assert set(node["domain_gates"]) == set(RC.document()["gates"])
    known = set()
    for row in _gate_registries(str(REPO)):
        known |= set(row["gates"])
    assert not [g for g in node["domain_gates"] if g not in known]


def test_the_cuff_replacement_stage_compiles(graph):
    """The boundary Gary set: this stage must be COMPILED, not declared.

    Nine proofs, ending in round-trip reachability. `compiled_count` for
    the whole factory stays low and that is honest; what may not stay
    true is that the cuff replacement route is among the uncompiled.
    """
    from factory.workflow.compile import compile_workflow

    report = compile_workflow(str(REPO))
    rows = [s for s in report["stages"]
            if s["node_id"] == cuff_replace.NODE_ID]
    assert rows, "the cuff replacement stage is not in the compiled graph"
    stage = rows[0]
    assert stage["verdict"] == "COMPILED", stage["failed_proofs"]
    assert stage["entrypoint"] == "tools/af/cuff_replace.py"
    assert report["compiled_count"] >= 1
