"""Authority is what the graph DECLARES, never what a run has done to it.

THE CLASS OF LIE THIS FILE PREVENTS. `agents/dag/af-r14.json` carries 136
distinct node keys. Six of them are topology. The rest are the diary of
an execution: `state`, `blocked_by`, `outcome_note`, `idle_reason`,
`verdict`, `verdict_history`, `delivered_by`, `evidence`,
`state_derived_from`, `state_derived_why`. Hash that file and you have a
number that changes every time somebody edits a note -- so it cannot
identify the mission, and a pre-run context bound to it is invalidated
by a sibling lane finishing. Worse, the same field set means a mission
can be advanced by TYPING: set `state` to `DELIVERED` and the frontier
believes it.

`CLAUDE.md` already names this class: "Records are evidence. Live state
is always DERIVED", regression category `record_not_live`. This module
is the structural half of that rule -- it makes the authority digest
physically incapable of seeing execution state, rather than asking
readers to remember not to look.

AN ALLOWLIST, NOT A DENYLIST. A denylist is a list of the mistakes
somebody thought of. The 60 singleton keys in the live DAG are the
evidence: `state_was`, `outcome`, `verdict_history`, `prepared_attempt`,
`executed`, `measured` all exist, and a 137th key added next week would
join the authority digest by default under a denylist. Under an
allowlist it is dropped, and the drop is reported.

Nothing here reads a path under `builds/`. The fixtures are synthetic;
where a real DAG is read it is read READ-ONLY and never modified.
"""
from __future__ import annotations

import json

import pytest

from factory.fidelity import dagprojection as P
from factory.fidelity.identity import FidelityRefused


def _dag(**over):
    doc = {
        "schema_version": "af-dag-0.1.0",
        "milestone": "AF-SYNTHETIC",
        "resource_classes": {"blender": {"capacity": 1,
                                         "why": "one writer, measured"}},
        "nodes": [
            {"task_id": "alpha", "resource": "host", "writes": True,
             "weight": "small", "depends_on": [], "unlocks": ["beta"],
             "acceptance": ["the module exists"],
             "state": "DELIVERED", "delivered_by": "lead",
             "outcome_note": "DELIVERED (looked fine)",
             "state_derived_from": "builds/_agents/alpha/result.json",
             "evidence": ["docs/whatever.md"]},
            {"task_id": "beta", "resource": "blender", "writes": True,
             "weight": "large", "depends_on": ["alpha"], "unlocks": [],
             "acceptance": ["the surface is authored"],
             "state": "READY", "blocked_by": "the blender lease",
             "verdict": "ACCEPT", "verdict_history": ["HOLD", "ACCEPT"]},
        ],
        # Document-level execution state, every bit as mutable as a node's.
        "mode": {"name": "BUILD", "since_utc": "2026-09-01"},
        "human_decisions_outstanding": ["something Gary has not answered"],
        "mission_status": {"state": "PARTIALLY_ACTIVE"},
    }
    doc.update(over)
    return doc


# --- the allowlist -----------------------------------------------------

def test_the_projection_is_an_allowlist_not_a_denylist():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: a field nobody has seen.

    Under a denylist a new key joins the authority digest by default and
    the mistake is invisible until it moves a number. Under an allowlist
    it is dropped, and `dropped_fields` says so out loud.
    """
    dag = _dag()
    dag["nodes"][0]["a_field_invented_next_week"] = "RUNNING"
    projected = P.project(dag)
    assert "a_field_invented_next_week" not in projected["nodes"][0]
    assert "a_field_invented_next_week" in P.dropped_fields(dag)["alpha"]


def test_every_execution_field_in_the_live_dag_is_dropped():
    """Named one by one, because a set comprehension hides a gap."""
    projected = P.project(_dag())
    seen = set()
    for node in projected["nodes"]:
        seen.update(node)
    for forbidden in ("state", "blocked_by", "measured", "state_derived_from",
                      "state_derived_why", "outcome_note", "idle_reason",
                      "verdict", "verdict_history", "delivered_by",
                      "evidence"):
        assert forbidden not in seen, (
            "%r reached the projection; an authority digest that can see "
            "execution state is advanced by typing" % forbidden)


def test_the_topology_the_allowlist_keeps_is_actually_kept():
    """BOUNDARY. An allowlist that dropped everything would pass every
    test above and describe nothing."""
    projected = P.project(_dag())
    alpha = projected["nodes"][0]
    assert alpha["task_id"] == "alpha"
    assert alpha["resource"] == "host"
    assert alpha["writes"] is True
    assert alpha["depends_on"] == []
    assert alpha["unlocks"] == ["beta"]
    assert alpha["acceptance"] == ["the module exists"]
    assert projected["resource_classes"]["blender"]["capacity"] == 1


def test_document_level_execution_state_is_dropped_too():
    """`mode`, `mission_status` and the outstanding-decision list all move
    without the graph moving. r14 and r15 disagree on the very TYPE of
    `mode` and `scheduling_policy`, which is the tell."""
    projected = P.project(_dag())
    for forbidden in ("mode", "mission_status", "human_decisions_outstanding",
                      "scheduling_policy", "idle_reasons"):
        assert forbidden not in projected


# --- the digest is blind to state -------------------------------------

def test_a_state_edit_does_not_change_the_projection_digest():
    before = P.projection_digest(P.project(_dag()))
    edited = _dag()
    edited["nodes"][0]["state"] = "REJECTED"
    edited["nodes"][1]["state"] = "DELIVERED"
    edited["nodes"][1]["outcome_note"] = "typed in by hand"
    edited["mode"] = {"name": "SOMETHING ELSE"}
    assert P.projection_digest(P.project(edited)) == before


def test_a_topology_edit_does_change_the_projection_digest():
    """BOUNDARY, or the digest could be a constant."""
    before = P.projection_digest(P.project(_dag()))
    edited = _dag()
    edited["nodes"][1]["depends_on"] = []
    assert P.projection_digest(P.project(edited)) != before


def test_node_order_does_not_change_the_digest():
    """The graph is a set of nodes; a reordered file is the same graph."""
    before = P.projection_digest(P.project(_dag()))
    shuffled = _dag()
    shuffled["nodes"] = list(reversed(shuffled["nodes"]))
    assert P.projection_digest(P.project(shuffled)) == before


def test_whitespace_and_key_order_do_not_change_the_digest():
    dag = _dag()
    reserialised = json.loads(json.dumps(dag, indent=4, sort_keys=True))
    assert (P.projection_digest(P.project(reserialised))
            == P.projection_digest(P.project(dag)))


# --- the raw hash is provenance, never authority ----------------------

def test_a_raw_dag_hash_is_never_read_as_authority(tmp_path):
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(_dag()), encoding="utf-8")
    loaded = P.load_projection(path)
    assert "provenance_only_raw_dag_sha256" in loaded
    assert loaded["provenance_only_raw_dag_sha256"]
    assert "dag_sha256" not in loaded and "dag_sha" not in loaded
    # And it is not an input to the digest.
    assert (P.projection_digest(loaded)
            == P.projection_digest(P.project(_dag())))


def test_the_raw_hash_moves_when_a_note_moves_and_the_digest_does_not():
    """Both halves in one test, because the point is the CONTRAST."""
    dag = _dag()
    noted = _dag()
    noted["nodes"][0]["outcome_note"] = "a different note"
    assert P.raw_dag_sha256(dag) != P.raw_dag_sha256(noted)
    assert (P.projection_digest(P.project(dag))
            == P.projection_digest(P.project(noted)))


def test_reading_the_raw_hash_as_authority_refuses():
    """It is not enough to leave it unused; a caller must be stopped."""
    dag = _dag()
    with pytest.raises(FidelityRefused, match="provenance"):
        P.require_authority_digest({"provenance_only_raw_dag_sha256":
                                    P.raw_dag_sha256(dag)})


# --- a frontier change needs a real basis ------------------------------

# The POSITIVE cases moved to `test_frontier_authority.py`, because they
# now need real sealed records to exercise at all. Three tests used to
# live here asserting that the STRINGS "validated_receipt", "ruling" and
# "lease" were accepted -- they passed, and what they were pinning was
# the defect: the function advertised "a frontier change must derive from
# a validated receipt" while testing whether the caller had typed one of
# three words. Typing a word is what a hand-edited `state` field IS.
# They are deleted rather than adjusted; a test that asserts a bug is not
# coverage.

@pytest.mark.parametrize("basis", [
    "state", "node_state", "state_derived_from", "outcome_note", "verdict",
    "delivered_by", "the_dag_says_so", "", None,
    # The three words that used to be ACCEPTED, now in the refusal list
    # where they belong.
    "validated_receipt", "ruling", "lease",
])
def test_a_frontier_change_requires_a_validated_receipt(basis):
    """A hand-edited `state` is the exact mechanism `record_not_live`
    exists to refuse, and `af-lead` once reported the board finished
    because of it."""
    with pytest.raises(FidelityRefused, match="frontier"):
        P.require_frontier_authority(basis)


def test_the_refusal_names_what_would_have_been_acceptable():
    """A refusal that does not say what to do instead gets worked around."""
    with pytest.raises(FidelityRefused) as caught:
        P.require_frontier_authority("state")
    text = str(caught.value)
    for schema in (P.RECEIPT_SCHEMA, P.RULING_SCHEMA, P.LEASE_SCHEMA):
        assert schema in text, (
            "the refusal must name the SCHEMAS a caller needs, not the "
            "words it used to accept")


# --- the isolation property this whole milestone exists for ------------

def test_sibling_completion_via_a_new_receipt_leaves_a_running_prerun_valid():
    """THE CORE PROPERTY.

    Lane A is running and admitted itself against the mission's authority
    digest. Lane B finishes, and its receipt is recorded in the DAG the
    only way the DAG can record anything: by moving `state` and adding an
    `outcome_note`. If the authority digest were the file's hash, lane A's
    admission would now be stale -- and the honest options would be to
    kill a healthy lane or to stop checking. Neither is acceptable, so the
    digest must not move.
    """
    dag = _dag()
    admitted_against = P.projection_digest(P.project(dag))

    after_sibling = _dag()
    after_sibling["nodes"][0]["state"] = "DELIVERED"
    after_sibling["nodes"][0]["outcome_note"] = "lane B finished while A ran"
    after_sibling["nodes"][0]["evidence"] = ["builds/_agents/alpha/result.json"]

    assert P.projection_digest(P.project(after_sibling)) == admitted_against
    assert P.raw_dag_sha256(after_sibling) != P.raw_dag_sha256(dag), (
        "the file really did change; if it had not, this test would be "
        "proving nothing at all")


# --- refusals ----------------------------------------------------------

def test_a_dag_with_no_nodes_is_refused():
    with pytest.raises(FidelityRefused, match="no nodes"):
        P.project(_dag(nodes=[]))


def test_a_node_with_no_task_id_is_refused():
    dag = _dag()
    del dag["nodes"][0]["task_id"]
    with pytest.raises(FidelityRefused, match="task_id"):
        P.project(dag)


def test_duplicate_task_ids_are_refused():
    dag = _dag()
    dag["nodes"][1]["task_id"] = "alpha"
    with pytest.raises(FidelityRefused, match="more than once"):
        P.project(dag)


def test_a_dependency_on_a_node_that_does_not_exist_is_reported():
    """Not refused -- the live r14 graph really does depend on ids outside
    itself -- but it must be VISIBLE in the projection rather than
    silently resolving to nothing."""
    dag = _dag()
    dag["nodes"][1]["depends_on"] = ["alpha", "a-node-in-another-milestone"]
    projected = P.project(dag)
    assert projected["dangling_dependencies"] == ["a-node-in-another-milestone"]


def test_a_bare_digest_with_no_scope_beside_it_refuses():
    """The house rule from `factory/fidelity/identity.py`, applied here."""
    projected = P.project(_dag())
    assert projected["projection_scope"]["excludes"]
    assert "execution state" in json.dumps(projected["projection_scope"])


# --- the real graphs, read only ---------------------------------------

@pytest.mark.parametrize("milestone", ["af-r14", "af-r15"])
def test_the_live_graphs_project_without_refusing(milestone):
    """Read-only. The live DAGs disagree with each other on the type of
    `mode`, `scheduling_policy` and `idle_reasons`; a projection that
    could not survive both would be a projection of one of them.
    """
    from pathlib import Path
    path = (Path(__file__).resolve().parents[3] / "agents" / "dag"
            / f"{milestone}.json")
    if not path.is_file():
        pytest.skip("%s is not present in this checkout" % path)
    loaded = P.load_projection(path)
    assert loaded["nodes"]
    assert P.projection_digest(loaded)
    seen = set()
    for node in loaded["nodes"]:
        seen.update(node)
    assert "state" not in seen


# --- the schema and the module must not drift apart --------------------

def _schema():
    from pathlib import Path
    path = (Path(__file__).resolve().parents[3] / "schema"
            / "af-static-dag-projection-1.schema.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_projection_validates_against_its_schema():
    import jsonschema
    schema = _schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(P.project(_dag()))


def test_the_schema_node_allowlist_equals_the_module_allowlist():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: a field added to the module
    and not the schema, or the reverse. Two allowlists that disagree are
    one allowlist and one decoration, and the decoration is the one a
    reviewer reads."""
    declared = set(_schema()["properties"]["nodes"]["items"]["properties"])
    assert declared == set(P.ALLOWED_NODE_FIELDS)


def test_the_schema_forbids_additional_node_properties():
    """`additionalProperties: false` is what makes the schema an allowlist
    too, rather than a list of suggestions."""
    schema = _schema()
    assert schema["additionalProperties"] is False
    assert schema["properties"]["nodes"]["items"]["additionalProperties"] is False


def test_a_projection_carrying_execution_state_fails_the_schema():
    """Belt and braces: even if `project()` were bypassed, the schema
    refuses a node that carries `state`."""
    import jsonschema
    forged = P.project(_dag())
    forged["nodes"][0]["state"] = "DELIVERED"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(_schema()).validate(forged)


@pytest.mark.parametrize("milestone", ["af-r14", "af-r15"])
def test_the_live_graphs_validate_against_the_schema(milestone):
    import jsonschema
    from pathlib import Path
    path = (Path(__file__).resolve().parents[3] / "agents" / "dag"
            / f"{milestone}.json")
    if not path.is_file():
        pytest.skip("%s is not present in this checkout" % path)
    jsonschema.Draft202012Validator(_schema()).validate(P.load_projection(path))
