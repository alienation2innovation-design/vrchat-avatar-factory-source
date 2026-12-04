"""The immutable half of a mission graph, separated from its diary.

WHY A PROJECTION AND NOT A HASH OF THE FILE. `agents/dag/af-r14.json`
carries 136 distinct keys across its 126 nodes. Six of them describe the
graph. The rest describe what has HAPPENED to the graph: `state` on
every node, plus `blocked_by`, `outcome_note`, `idle_reason`, `verdict`,
`verdict_history`, `delivered_by`, `evidence`, `state_derived_from`,
`state_derived_why`, and sixty singleton keys with names like
`prepared_attempt`, `state_was` and `executed`.

That mixture makes the file's sha256 useless as an identity in both
directions at once. It moves when nothing structural moved -- so a lane
that admitted itself against it becomes "stale" the moment a sibling
lane finishes, and the only ways out are to kill a healthy lane or to
stop checking. And it does NOT distinguish a graph from a graph that
somebody advanced by typing: editing `state` to `DELIVERED` is a valid
edit to that file and the frontier believes it.

`CLAUDE.md` states the rule -- "Records are evidence. Live state is
always DERIVED", regression category `record_not_live` -- and this
module is its structural half. Rather than asking every reader to
remember which fields not to trust, the authority digest is computed
over a projection that cannot see them.

THE ALLOWLIST IS THE WHOLE MECHANISM. A denylist is a list of the
mistakes somebody already thought of; the sixty singleton keys in the
live graph are proof that nobody thinks of them all, and the 137th key
added next week would join the authority digest by default. Fields are
therefore included BY NAME and everything else is dropped -- visibly,
via `dropped_fields`, so the drop is a fact rather than a silence.

WHAT IS DELIBERATELY NOT HERE. Rulings and standing rules are authority,
but they are not graph topology; they belong to the mission authority
context, which cites this digest rather than containing it. Keeping them
out means a new ruling does not invalidate a running lane's admission,
for the same reason a sibling's completion does not.

Pure: stdlib only. No `bpy`, no `jsonschema` -- this module must stay
importable anywhere, including inside the pinned Blender interpreter.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

SCHEMA = "af-static-dag-projection/1"

#: The three record kinds that may move a frontier. They are SCHEMA IDS,
#: not words: `require_frontier_authority` used to accept the literal
#: string "validated_receipt", which asked "did the caller type one of
#: three words?" while claiming to ask "is there a validated receipt?".
#: Typing a word is the exact mechanism `record_not_live` exists to
#: refuse, so the check written to stop it contained it.
RECEIPT_SCHEMA = "af-post-run-receipt/1"
RULING_SCHEMA = "af-human-ruling/1"
LEASE_SCHEMA = "af-resource-lease/1"

AUTHORITY_KINDS = {
    RECEIPT_SCHEMA: "validated_receipt",
    RULING_SCHEMA: "ruling",
    LEASE_SCHEMA: "lease",
}

#: Included BY NAME. Anything absent from this set is dropped, whether or
#: not anyone has thought of it yet. Every entry here is either graph
#: topology (who depends on whom), a declared and immutable property of
#: the work (what resource it needs, whether it writes), or a declared
#: constraint on it (what it may touch, what would count as done).
ALLOWED_NODE_FIELDS = frozenset({
    "task_id",
    "resource",
    "writes",
    "weight",
    "depends_on",
    "unlocks",
    "owner",
    "lineage",
    "acceptance",
    "owned_paths",
    "forbidden_paths",
    "supersedes",
    "superseded_by",
    "deferred",
    "question",
})

#: The document-level equivalent. `resource_classes` is here because a
#: declared capacity is a structural constraint on the graph, and because
#: `factory/supervisor/lease.py` must read it from a projection rather
#: than from a file whose absence currently means "capacity 1".
ALLOWED_DOCUMENT_FIELDS = frozenset({
    "schema_version",
    "milestone",
    "lineage",
    "resource_classes",
})

#: Named individually in the scope, because "everything else" is not a
#: statement a reader can check. These are the execution-state fields
#: observed in the live graphs; the allowlist drops any others too.
KNOWN_EXECUTION_FIELDS = (
    "state", "blocked_by", "measured", "state_derived_from",
    "state_derived_why", "outcome_note", "idle_reason", "verdict",
    "verdict_history", "delivered_by", "evidence", "closed_why",
    "delivered_note", "partial_evidence", "prepared_attempt", "executed",
    "state_was", "outcome", "measured_facts", "mode", "mission_status",
    "human_decisions_outstanding", "idle_reasons", "scheduling_policy",
)

#: The NAMES of the three things that may move a frontier -- derived from
#: AUTHORITY_KINDS so the two cannot drift apart.
#:
#: THESE ARE LABELS, NOT ACCEPTED INPUTS. `require_frontier_authority`
#: refuses all three of these strings, and refuses them by name in its
#: own test, because an earlier version accepted them: it advertised "a
#: frontier change must derive from a validated receipt" while testing
#: whether the caller had typed one of three words. The tuple survives
#: only so a reader can see what a kind is called; the thing that moves a
#: frontier is a SEALED RECORD carrying one of the schemas above.
FRONTIER_AUTHORITIES = tuple(sorted(AUTHORITY_KINDS.values()))

PROJECTION_SCOPE = {
    "name": SCHEMA,
    "covers": [
        "node identity and the dependency edges between nodes",
        "the resource each node needs and whether it writes",
        "declared acceptance, ownership and forbidden paths",
        "declared supersession, deferral and open questions",
        "declared resource-class capacities",
    ],
    "excludes": [
        "execution state, in every field that carries it: " + ", ".join(
            KNOWN_EXECUTION_FIELDS),
        "the raw bytes of the DAG file",
        "rulings and standing rules, which are authority but not topology",
        "anything not named in ALLOWED_NODE_FIELDS or "
        "ALLOWED_DOCUMENT_FIELDS, including fields invented later",
    ],
    "warning": (
        "This answers 'is this the same GRAPH?'. It deliberately cannot "
        "answer 'what has happened to it', and a caller that wants that "
        "must read a validated receipt, not this digest."
    ),
}


def _canonical(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def raw_dag_sha256(dag) -> str:
    """Provenance only. Never authority; `require_authority_digest` refuses it.

    Taken over the canonical serialisation rather than the file bytes so
    that reformatting the file does not look like a different mission --
    it is still a hash of everything, execution state included, which is
    exactly why it may not be read as an identity.
    """
    return hashlib.sha256(_canonical(dag).encode("utf-8")).hexdigest()


def _project_node(node) -> dict:
    if not isinstance(node, dict):
        raise FidelityRefused("a DAG node is not an object: %r" % (node,))
    task_id = node.get("task_id")
    if not task_id or not isinstance(task_id, str):
        raise FidelityRefused(
            "a DAG node has no usable task_id (%r). A node that cannot be "
            "named cannot be depended on, and cannot be projected."
            % (task_id,))
    return {key: node[key] for key in sorted(node) if key in ALLOWED_NODE_FIELDS}


def project(dag) -> dict:
    """The immutable graph, and nothing else, plus its own scope.

    Refuses rather than guessing on the three things that would make the
    result meaningless: no nodes, a node with no id, and two nodes
    claiming the same id.
    """
    if not isinstance(dag, dict):
        raise FidelityRefused("the DAG document is not an object")
    nodes = dag.get("nodes")
    if not nodes:
        raise FidelityRefused(
            "the DAG declares no nodes; there is no graph to project and "
            "an empty projection would hash to a stable, meaningless value")

    projected, seen = [], {}
    for node in nodes:
        row = _project_node(node)
        task_id = row["task_id"]
        if task_id in seen:
            raise FidelityRefused(
                "task_id %r appears more than once. Two nodes with one name "
                "make every dependency edge on that name ambiguous, and the "
                "ambiguity resolves differently depending on file order."
                % task_id)
        seen[task_id] = row
        projected.append(row)

    dangling = set()
    for row in projected:
        for dep in (row.get("depends_on") or []):
            if isinstance(dep, str) and dep not in seen:
                dangling.add(dep)

    out = {key: dag[key] for key in sorted(dag)
           if key in ALLOWED_DOCUMENT_FIELDS}
    out["schema"] = SCHEMA
    out["nodes"] = sorted(projected, key=lambda r: r["task_id"])
    out["dangling_dependencies"] = sorted(dangling)
    out["projection_scope"] = dict(PROJECTION_SCOPE)
    return out


def resource_classes(dag) -> dict:
    """Declared capacities, read through the DOCUMENT allowlist.

    Deliberately does not require the node list. A capacity is a
    document-level declaration, and `factory/supervisor/lease.py` asking
    for it should not be made to depend on the whole graph being
    projectable -- but it goes through the same allowlist constant as
    everything else, so a future mutable field cannot become a capacity
    input by being added next to one.
    """
    if "resource_classes" not in ALLOWED_DOCUMENT_FIELDS:  # pragma: no cover
        raise FidelityRefused(
            "resource_classes left the document allowlist; the lease would "
            "silently stop seeing capacities")
    if not isinstance(dag, dict):
        raise FidelityRefused("the DAG document is not an object")
    declared = dag.get("resource_classes")
    if not isinstance(declared, dict):
        return {}
    return dict(declared)


def dropped_fields(dag) -> dict:
    """What the allowlist removed, per node, so the drop is visible.

    A projection that silently discarded a field somebody was relying on
    would be indistinguishable from one that never saw it.
    """
    out = {}
    for node in (dag.get("nodes") or []):
        if not isinstance(node, dict):
            continue
        task_id = node.get("task_id")
        dropped = sorted(k for k in node if k not in ALLOWED_NODE_FIELDS)
        if dropped:
            out[task_id] = dropped
    document = sorted(k for k in dag
                      if k not in ALLOWED_DOCUMENT_FIELDS and k != "nodes")
    if document:
        out["<document>"] = document
    return out


def projection_digest(projection) -> str:
    """The authority digest: over the projection, never over the file.

    The scope object and the provenance hash are excluded from the digest
    itself -- the scope because it is a constant description rather than
    a fact about this graph, and the provenance hash because including it
    would smuggle execution state back in through the side door this
    module exists to close. The source PATH goes too: the same graph read
    from a worktree copy is the same graph, and a digest that disagreed
    would fail every lane that runs outside the main checkout.
    """
    if not isinstance(projection, dict) or projection.get("schema") != SCHEMA:
        raise FidelityRefused(
            "not a %s projection; refusing to digest an object whose shape "
            "nobody has checked" % SCHEMA)
    payload = {key: value for key, value in projection.items()
               if key not in ("projection_scope",
                              "provenance_only_raw_dag_sha256",
                              "provenance_only_source_path")}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def load_projection(path) -> dict:
    """Read a DAG file and return its projection, with provenance attached."""
    path = Path(path)
    if not path.is_file():
        raise FidelityRefused(
            "no DAG at %s. A missing graph is refused rather than treated as "
            "an empty one, because an empty graph blocks nothing." % path)
    dag = json.loads(path.read_text(encoding="utf-8"))
    out = project(dag)
    out["provenance_only_raw_dag_sha256"] = raw_dag_sha256(dag)
    out["provenance_only_source_path"] = path.as_posix()
    return out


def require_authority_digest(record) -> str:
    """Pull the authority digest out of a record, refusing the wrong one.

    Leaving the raw hash unused is not enough: the field is right there,
    it looks like an identity, and the next reader will use it. So asking
    this function for an authority digest and offering only provenance is
    an error with a name.
    """
    if not isinstance(record, dict):
        raise FidelityRefused("cannot read an authority digest from %r"
                              % (record,))
    digest = record.get("mission_authority_digest") or record.get(
        "projection_digest")
    if digest:
        return digest
    if "provenance_only_raw_dag_sha256" in record:
        raise FidelityRefused(
            "this record carries only provenance_only_raw_dag_sha256, which "
            "is a hash of the whole DAG file INCLUDING every execution-state "
            "field. It moves when a sibling lane finishes and it does not "
            "move when somebody edits `state` to advance the mission by "
            "typing. It is not an authority digest and may not be read as "
            "one; compute projection_digest(project(dag)) instead.")
    raise FidelityRefused(
        "no authority digest in this record, and none may be invented. "
        "Expected mission_authority_digest or projection_digest.")


def require_frontier_authority(evidence) -> dict:
    """A frontier only moves on a receipt, a ruling, or a lease -- the OBJECT.

    THE PREVIOUS VERSION OF THIS FUNCTION WAS THE DEFECT IT WAS WRITTEN
    TO PREVENT. It accepted the literal string "validated_receipt", so
    the check advertised "a frontier change must derive from a validated
    receipt" while actually testing whether the caller had typed one of
    three words. Typing a word is exactly what a hand-edited `state`
    field is, and `record_not_live` exists because words in files were
    repeatedly read as facts about the world.

    So the argument is now a SEALED RECORD whose digest is recomputed
    here, and the word comes out as a consequence of the evidence rather
    than standing in for it.

    `af-lead` once reported "the board is finished; nothing is left to
    do" while the entire limb pipeline waited on a ruling sitting,
    correctly written, in a delivered lane's `result.json` that nothing
    read. That is the same defect facing the other way: authority that
    exists and is not looked at, versus authority that does not exist
    and is asserted.
    """
    schema = evidence.get("schema") if isinstance(evidence, dict) else None
    kind = AUTHORITY_KINDS.get(schema)
    if kind is None:
        raise FidelityRefused(
            "%r is not an authority record and cannot move a frontier. A "
            "frontier change must be justified by a SEALED RECORD of one of "
            "these kinds -- %s -- not by a string naming one. Naming an "
            "authority has never been the same as having it, and a "
            "hand-edited node field is a RECORD: this repository's "
            "`record_not_live` category exists because records were "
            "repeatedly read as live state."
            % (evidence,
               ", ".join(sorted(AUTHORITY_KINDS))))

    # Integrity, recomputed here rather than taken on trust. A sealed
    # record whose digest nobody rechecked is a record that says it was
    # not edited.
    sealed.verify_digest(evidence)

    if kind == "validated_receipt" and not evidence.get("outcome"):
        raise FidelityRefused(
            "a receipt with no outcome cannot move a frontier; there is "
            "nothing in it to act on")

    return {"kind": kind, "schema": schema, "digest": evidence["digest"],
            "record": evidence}
