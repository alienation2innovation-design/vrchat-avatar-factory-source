"""The declared dependency graph, and what a change to it invalidates.

WHY THIS MODULE EXISTS. Searched and confirmed before a line was
written: this repository had no dependency graph. No `depends_on`, no
topological sort, no cache key, no mtime comparison, no incremental
build anywhere. `factory build` does not decide staleness -- it refuses
to reuse (`mkdir(exist_ok=False)`, artifacts opened `"xb"`), which is a
correct and deliberate answer to a question this module now asks
properly.

Staleness was four separate ad-hoc mechanisms:

  1. generation stamping -- a generation IS `master_sha256[:12]`, and
     `certificate._check_generation` refuses evidence stamped with
     another;
  2. pairwise digest comparison, hand-written per link inside
     `parity.check_source / check_fbx / check_unity_import /
     check_build`;
  3. `fingerprint.may_carry_forward`, the only mechanical "does this
     change invalidate downstream evidence" predicate that existed;
  4. `base_sha_status` in the agent lane.

So the sentence "a bone moved, therefore the rig certificate, the reach
certificate, the export, both Unity imports, both builds, local
physical QA, the server row and live physical QA are all stale" was a
documented INTENTION. Nothing computed it. This module computes it.

WHAT IS REUSED RATHER THAN REPLACED, deliberately and by import:

  * The five statuses come from `factory.avatar.parity` by import, not
    by copy. A rename there cannot half-land here.
  * `SATISFIED = (CURRENT,)`. ABSENCE OF EVIDENCE IS FAILURE. A node
    the fact set says nothing about is ABSENT, never assumed-good.
  * `fingerprint.may_carry_forward` stays THE discriminator for whether
    an attestation survives a change. This module CALLS it. It does not
    reimplement it, and it does not second-guess it.
  * Canonical JSON is `fingerprint.canonical`, so an identity digest
    computed here and a motion fingerprint computed there are
    serialised by the same rule.

WHAT THIS MODULE IS NOT, IN THIS WAVE. It is a REPORTER. `parity.py`
does not delegate to it and must not until a later wave: the parity
chain is load-bearing for publishing, and swapping the engine of a
green chain on the day the engine is written is how a green chain
starts lying. `agreement()` exists to earn that later move by
demonstrating, on the live tree, that the graph's verdicts for the six
parity nodes match `parity.chain()`'s link for link -- and by naming,
rather than smoothing, the two nodes where the agreement is
tautological and the places where the two vocabularies genuinely
differ.

THE ONE RULE THAT MAY NEVER BE SOFTENED. A `human_test_result` binds a
`candidate_id` and a `receipt_sha256`, and that receipt is a digest
over a body that includes the source generation
(`humantest.candidate_facts` -> `body["candidate_sha256"] =
digest(body)`). A newer generation therefore has a different receipt
and does NOT inherit the older PASS. A node marked `human_result` can
never carry forward, whatever a fingerprint says -- refused at load
time so no contract can express the softening, and refused again at
evaluate time so a hand-built graph cannot smuggle it past.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from factory.motion import fingerprint as fingerprint_mod

# THE STATUSES, BY IMPORT. Carried over verbatim is not a comment here;
# it is the import statement. `SATISFIED` comes with them, because the
# rule "only CURRENT satisfies anything" is the half people drop.
from factory.avatar.parity import (  # noqa: F401  (re-exported on purpose)
    ABSENT,
    BROKEN,
    CURRENT,
    SATISFIED,
    STALE,
    UNPROVEN,
)

GRAPH_SCHEMA = "af-pipeline-graph/1"
REPORT_SCHEMA = "af-staleness-report/1"
AGREEMENT_SCHEMA = "af-parity-agreement/1"
INVALIDATION_SCHEMA = "af-invalidation-proof/1"

#: Where a Lead-authored pipeline contract lives. `contracts/` is the
#: Lead's to write; this module only ever reads it.
CONTRACT_DIR = Path("contracts") / "pipeline"

STATUSES = (CURRENT, STALE, BROKEN, UNPROVEN, ABSENT)

_NODE_ID = re.compile(r"^[a-z][a-z0-9_]{0,62}$")

#: An edge may name a node in this graph, or a NAMESPACED EXTERNAL
#: REFERENCE -- `instrument:arm.range` in the brief's own example. An
#: external is not a node: it has no `produces` and nothing here builds
#: it, so its status must arrive in the fact set. A reference the fact
#: set says nothing about is UNPROVEN, not absent-and-therefore-fine.
_EXTERNAL_REF = re.compile(
    r"^[a-z][a-z0-9_]*:[A-Za-z0-9][A-Za-z0-9._\-]*$")

#: A behavioural gate's name. Same shape as a node id, because a gate
#: is looked up, printed and compared as a bare identifier and a gate
#: called "Floor Placement " would silently never match "floor_placement".
_GATE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")

#: The only carry-forward discriminator there is. Named as a value so a
#: contract cannot invent a second, weaker one by writing a string.
MOTION_FINGERPRINT = "motion_fingerprint"
CARRY_FORWARD_KINDS = (MOTION_FINGERPRINT,)


class GraphError(Exception):
    """A pipeline contract or a fact set that cannot be trusted.

    Carries `problems` because this repository reports every violation
    in one pass. A validator that stops at the first fault costs the
    author one round trip per fault.
    """

    def __init__(self, message, path=None, problems=None) -> None:
        self.path = str(path) if path else None
        self.problems = list(problems or [])
        super().__init__(
            f"{message}: " + "; ".join(self.problems)
            if self.problems else message)


def _problem(where: str, message: str) -> str:
    return f"{where}: {message}"


# --------------------------------------------------------------------
# identity
# --------------------------------------------------------------------

def identity_digest(values: dict) -> str:
    """The canonical-JSON sha256 of a node's declared identity inputs.

    The SAME canonicalisation as the motion fingerprint, by import, so
    two digests in the same report were never produced by two different
    serialisers. Key order cannot matter; a dict is sorted by
    `fingerprint.canonical`.
    """
    return hashlib.sha256(
        fingerprint_mod.canonical(values).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------

def _check_node(index: int, raw, seen: dict, problems: list):
    where = f"nodes[{index}]"
    if not isinstance(raw, dict):
        problems.append(_problem(where, "a node must be an object"))
        return None
    node_id = raw.get("node_id")
    where = f"nodes[{index}]" + (
        f" ({node_id})" if isinstance(node_id, str) else "")
    if not isinstance(node_id, str) or not _NODE_ID.match(node_id):
        problems.append(_problem(
            where, f"node_id {node_id!r} must match {_NODE_ID.pattern}"))
        node_id = None
    elif node_id in seen:
        problems.append(_problem(
            where,
            f"node_id {node_id!r} is declared twice; two nodes with one "
            f"name make every edge to it ambiguous"))
        node_id = None

    produces = raw.get("produces")
    if not isinstance(produces, str) or not produces.strip():
        problems.append(_problem(
            where,
            "produces must name the artefact this node makes; a node "
            "that produces nothing cannot be current or stale"))

    depends_on = raw.get("depends_on", [])
    if not isinstance(depends_on, list):
        problems.append(_problem(where, "depends_on must be a list"))
        depends_on = []
    else:
        for entry in depends_on:
            if not isinstance(entry, str) or not entry.strip():
                problems.append(_problem(
                    where, f"depends_on entry {entry!r} must be a "
                           f"non-empty string"))
            elif entry == node_id:
                problems.append(_problem(
                    where, f"{node_id!r} depends on itself"))
        if len(set(depends_on)) != len(depends_on):
            problems.append(_problem(
                where, "depends_on repeats an entry"))

    identity_inputs = raw.get("identity_inputs", [])
    if not isinstance(identity_inputs, list):
        problems.append(_problem(
            where, "identity_inputs must be a list"))
        identity_inputs = []
    else:
        for entry in identity_inputs:
            if not isinstance(entry, str) or not entry.strip():
                problems.append(_problem(
                    where, f"identity_inputs entry {entry!r} must be a "
                           f"non-empty string"))
        if len(set(identity_inputs)) != len(identity_inputs):
            problems.append(_problem(
                where,
                "identity_inputs repeats an input; a digest over a "
                "repeated key is not the digest the author meant"))

    carry_forward = raw.get("carry_forward")
    if carry_forward is not None and carry_forward not in \
            CARRY_FORWARD_KINDS:
        problems.append(_problem(
            where,
            f"carry_forward {carry_forward!r} is not a discriminator "
            f"this factory has; known: {list(CARRY_FORWARD_KINDS)}"))

    human_result = raw.get("human_result", False)
    if not isinstance(human_result, bool):
        problems.append(_problem(
            where, "human_result must be true or false"))
        human_result = bool(human_result)

    # THE GUARD THAT CANNOT BE ARGUED WITH. A human result is bound to a
    # candidate_id and a receipt_sha256, and the receipt is a digest
    # over a body that carries the source generation. A new generation
    # is a new receipt, so there is nothing for a fingerprint to carry
    # forward -- and a contract that declared both would be a written
    # softening of the one rule that sent a person to a headset.
    if human_result and carry_forward is not None:
        problems.append(_problem(
            where,
            "a human_result node declares carry_forward. A "
            "human_test_result is bound to a candidate_id and a "
            "receipt_sha256; a newer generation has a different "
            "receipt and therefore does not inherit the older PASS. "
            "No fingerprint may carry it forward"))

    # THE ANNOTATIONS ARE LOAD-BEARING NOW.
    #
    # Both keys were previously written into `contracts/pipeline/*.json`
    # by tools/af/pipelinecontracts.py and then DROPPED here, so the
    # loaded graph could not see them and `evaluate_composed` fell back
    # to a global registry keyed by node_id. Every node of
    # lord-zyvrax-limb declares `domain_gates`; the registry knew none
    # of them; all eighteen composed CURRENT with their gates
    # unmeasured. Carrying the declaration through is the fix.
    #
    # ABSENT AND EMPTY ARE DIFFERENT and stay different. `None` means
    # the contract said nothing, which `gate_coverage` reports as a
    # silence an operator should look at. `[]` means the author looked
    # and declared there is nothing here a digest cannot see.
    domain_gates = raw.get("domain_gates")
    if domain_gates is not None:
        if not isinstance(domain_gates, list):
            problems.append(_problem(
                where, "domain_gates must be a list of gate names"))
            domain_gates = None
        else:
            for entry in domain_gates:
                if not isinstance(entry, str) or \
                        not _GATE_NAME.match(entry):
                    problems.append(_problem(
                        where,
                        f"domain_gates entry {entry!r} must match "
                        f"{_GATE_NAME.pattern}; a gate is matched by "
                        f"name and a name that cannot match is a gate "
                        f"that can never be measured"))
            if len(set(domain_gates)) != len(domain_gates):
                problems.append(_problem(
                    where,
                    "domain_gates repeats a gate; a gate listed twice "
                    "is still one gate and reads as two"))
            domain_gates = [e for e in domain_gates
                            if isinstance(e, str)]

    blind_spots = raw.get("digest_blind_spots")
    if blind_spots is not None:
        if not isinstance(blind_spots, list):
            problems.append(_problem(
                where,
                "digest_blind_spots must be a list of statements about "
                "what a digest cannot see at this node"))
            blind_spots = None
        else:
            for entry in blind_spots:
                if not isinstance(entry, str) or not entry.strip():
                    problems.append(_problem(
                        where,
                        f"digest_blind_spots entry {entry!r} must be a "
                        f"non-empty string"))
            blind_spots = [e for e in blind_spots
                           if isinstance(e, str) and e.strip()]

    if node_id is None:
        return None
    node = {
        "node_id": node_id,
        "produces": produces if isinstance(produces, str) else None,
        "depends_on": [e for e in depends_on if isinstance(e, str)],
        "identity_inputs": [e for e in identity_inputs
                            if isinstance(e, str)],
        "carry_forward": carry_forward,
        "human_result": human_result,
        "domain_gates": domain_gates,
        "digest_blind_spots": blind_spots,
    }
    seen[node_id] = node
    return node


def _check_edges(nodes: dict, problems: list) -> list:
    """Every edge target is a declared node or a namespaced external."""
    externals = set()
    for node_id, node in nodes.items():
        for entry in node["depends_on"]:
            if entry in nodes:
                continue
            if ":" in entry:
                if _EXTERNAL_REF.match(entry):
                    externals.add(entry)
                else:
                    problems.append(_problem(
                        f"nodes ({node_id})",
                        f"external reference {entry!r} is malformed; "
                        f"the form is <kind>:<id>, as in "
                        f"'instrument:arm.range'"))
                continue
            problems.append(_problem(
                f"nodes ({node_id})",
                f"depends_on {entry!r}, which no node declares. An "
                f"edge to an undeclared node is a dependency nothing "
                f"can ever satisfy"))
    return sorted(externals)


def _topological_order(nodes: dict, problems: list) -> list:
    """Kahn, and on failure NAME THE CYCLE rather than the count.

    A reader told "there is a cycle" goes hunting; a reader handed the
    node ids in it does not.
    """
    incoming = {nid: 0 for nid in nodes}
    children: dict = {nid: [] for nid in nodes}
    for node_id, node in nodes.items():
        for dep in node["depends_on"]:
            if dep in nodes:
                incoming[node_id] += 1
                children[dep].append(node_id)

    ready = sorted(nid for nid, n in incoming.items() if n == 0)
    order = []
    while ready:
        node_id = ready.pop(0)
        order.append(node_id)
        for child in sorted(children[node_id]):
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
        ready.sort()

    if len(order) != len(nodes):
        stuck = sorted(set(nodes) - set(order))
        problems.append(_problem(
            "nodes",
            f"the graph contains a cycle among {stuck}; a dependency "
            f"graph with a cycle has no node that can be evaluated "
            f"first, so nothing in it can ever be shown current"))
    return order


def graph_from_document(document, pipeline_id=None, source=None) -> dict:
    """Validate a pipeline contract and return the graph.

    Every problem at once. A plain dict, so a graph serialises into the
    evidence that used it rather than being described in prose beside
    it.
    """
    problems: list = []
    if not isinstance(document, dict):
        raise GraphError("pipeline contract is not an object", source,
                         ["$: the contract must be a JSON object"])

    schema = document.get("schema")
    if schema != GRAPH_SCHEMA:
        problems.append(_problem(
            "$.schema",
            f"declares {schema!r}, not {GRAPH_SCHEMA!r}"))

    declared_id = document.get("pipeline_id")
    if not isinstance(declared_id, str) or not declared_id.strip():
        problems.append(_problem(
            "$.pipeline_id", "must name the pipeline"))
    elif pipeline_id is not None and declared_id != pipeline_id:
        problems.append(_problem(
            "$.pipeline_id",
            f"the contract calls itself {declared_id!r} and was loaded "
            f"as {pipeline_id!r}; a contract filed under another name "
            f"is a filing error, not a rename"))

    raw_nodes = document.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        problems.append(_problem(
            "$.nodes", "must be a non-empty list of nodes"))
        raise GraphError("pipeline contract is not usable", source,
                         problems)

    nodes: dict = {}
    for index, raw in enumerate(raw_nodes):
        _check_node(index, raw, nodes, problems)

    externals = _check_edges(nodes, problems)
    order = _topological_order(nodes, problems)

    if problems:
        raise GraphError("pipeline contract is not usable", source,
                         problems)

    return {
        "schema": GRAPH_SCHEMA,
        "pipeline_id": declared_id,
        "source": str(source) if source else None,
        "nodes": nodes,
        "order": order,
        "externals": externals,
        "note": document.get("note"),
    }


def contract_path(pipeline_id: str, repo_root) -> Path:
    return Path(repo_root) / CONTRACT_DIR / f"{pipeline_id}.json"


def load_graph(pipeline_id: str, repo_root) -> dict:
    """Read `contracts/pipeline/<pipeline-id>.json` and validate it."""
    path = contract_path(pipeline_id, repo_root)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GraphError(
            f"no pipeline contract for {pipeline_id!r}", path,
            [_problem(str(path), f"unreadable: {exc}")]) from exc
    try:
        document = json.loads(text)
    except ValueError as exc:
        raise GraphError(
            f"pipeline contract for {pipeline_id!r} is not JSON", path,
            [_problem(str(path), f"not valid JSON: {exc}")]) from exc
    return graph_from_document(document, pipeline_id, path)


def descendants(graph: dict, node_id: str) -> list:
    """Everything downstream of one node, in topological order."""
    nodes = graph["nodes"]
    reached = {node_id}
    for candidate in graph["order"]:
        if any(dep in reached
               for dep in nodes[candidate]["depends_on"]):
            reached.add(candidate)
    return [nid for nid in graph["order"]
            if nid in reached and nid != node_id]


# --------------------------------------------------------------------
# the facts
# --------------------------------------------------------------------
#
# A fact set is data, never a file this module writes:
#
#   {"values":   {"<identity input>": <current value>},
#    "nodes":    {"<node_id>": {"exists": bool,
#                               "input_digest": "<sha256>",
#                               "recorded_inputs": {...},   # optional
#                               "status": "<status>",       # optional
#                               "why": "...",               # with status
#                               ...any facts a reader wants}},
#    "external": {"instrument:arm.range": {"status": ..., "why": ...}},
#    "carry_forward": {"<node_id>": {"before": ..., "after": ...,
#                                    "viewpoint_before": ...,
#                                    "viewpoint_after": ...}}}
#
# `status` is the ESCAPE HATCH FOR EVIDENCE A DIGEST CANNOT SEE, and it
# is deliberately narrow. VRChat publishes no bundle hash, and an
# attestation is a ledger row rather than bytes, so links 5 and 6 can
# only ever be adapter-supplied. Everything a digest CAN decide is
# decided here, by digest, and `agreement()` says per node which of the
# two happened so a reader is never told a tautology is a check.


def _check_facts(graph: dict, facts) -> list:
    problems: list = []
    if not isinstance(facts, dict):
        return ["$: the fact set must be an object"]
    for key in ("values", "nodes", "external", "carry_forward"):
        block = facts.get(key)
        if block is not None and not isinstance(block, dict):
            problems.append(_problem(f"$.{key}", "must be an object"))
    for node_id, row in (facts.get("nodes") or {}).items():
        if not isinstance(row, dict):
            problems.append(_problem(
                f"$.nodes.{node_id}", "must be an object"))
            continue
        if node_id not in graph["nodes"]:
            problems.append(_problem(
                f"$.nodes.{node_id}",
                f"the fact set carries evidence for {node_id!r}, which "
                f"this pipeline does not declare"))
        status = row.get("status")
        if status is not None and status not in STATUSES:
            problems.append(_problem(
                f"$.nodes.{node_id}.status",
                f"{status!r} is not one of {list(STATUSES)}; a status "
                f"this engine does not know would be silently treated "
                f"as not-current, which hides a typo as a failure"))
    for ref, row in (facts.get("external") or {}).items():
        if not isinstance(row, dict):
            problems.append(_problem(
                f"$.external.{ref}", "must be an object"))
            continue
        status = row.get("status")
        if status is not None and status not in STATUSES:
            problems.append(_problem(
                f"$.external.{ref}.status",
                f"{status!r} is not one of {list(STATUSES)}"))
    return problems


def _own_status(node: dict, facts: dict) -> dict:
    """What this node's OWN evidence justifies, ancestors ignored."""
    node_id = node["node_id"]
    row = (facts.get("nodes") or {}).get(node_id)
    if row is None:
        return {"status": ABSENT,
                "why": f"the fact set carries no evidence for "
                       f"{node_id!r}, and absence of evidence is not "
                       f"currency",
                "basis": "no_evidence"}
    if row.get("exists") is False:
        return {"status": ABSENT,
                "why": row.get("why")
                       or f"{node['produces']} does not exist",
                "basis": "adapter_supplied"}
    if row.get("status") is not None:
        return {"status": row["status"],
                "why": row.get("why")
                       or "supplied by the evidence adapter",
                "basis": "adapter_supplied"}

    inputs = node["identity_inputs"]
    if not inputs:
        # NOT current. A node that declares no identity inputs and whose
        # adapter supplies no status is bound to nothing, and a thing
        # bound to nothing cannot be shown to be of this generation.
        return {"status": UNPROVEN,
                "why": f"{node_id!r} declares no identity_inputs and "
                       f"the fact set supplies no status, so nothing "
                       f"binds it to any generation",
                "basis": "unbound"}

    values = facts.get("values") or {}
    missing = [name for name in inputs if name not in values]
    if missing:
        return {"status": UNPROVEN,
                "why": f"the fact set carries no current value for "
                       f"{missing}, so this node's identity cannot be "
                       f"recomputed; an unmeasured input is not an "
                       f"unchanged one",
                "basis": "identity_digest",
                "missing_inputs": missing}

    wanted = {name: values[name] for name in inputs}
    recomputed = identity_digest(wanted)
    recorded = row.get("input_digest")
    if not recorded:
        return {"status": UNPROVEN,
                "why": f"{node['produces']} records no input_digest, "
                       f"so it cannot prove which inputs made it",
                "basis": "identity_digest",
                "recomputed_input_digest": recomputed}

    if recorded != recomputed:
        moved = _moved_inputs(row.get("recorded_inputs"), wanted)
        why = (f"the recorded input_digest {recorded[:12]} is not the "
               f"digest of the inputs as they stand now "
               f"({recomputed[:12]})")
        if moved:
            why += "; moved: " + ", ".join(
                f"{name} {str(before)[:12]} -> {str(after)[:12]}"
                for name, before, after in moved)
        else:
            why += ("; the node records no per-input values, so WHICH "
                    "input moved cannot be named from a digest alone")
        return {"status": STALE, "why": why,
                "basis": "identity_digest",
                "recorded_input_digest": recorded,
                "recomputed_input_digest": recomputed,
                "moved_inputs": [
                    {"input": name, "recorded": before, "now": after}
                    for name, before, after in moved]}

    return {"status": CURRENT,
            "why": f"{node['produces']} records the digest of exactly "
                   f"the inputs it declares, and they have not moved",
            "basis": "identity_digest",
            "input_digest": recorded}


def _moved_inputs(recorded_inputs, wanted: dict) -> list:
    """WHICH declared input moved, when the node wrote them down.

    A digest says only THAT something moved. A node that recorded its
    per-input values as well says which, and that is the difference
    between a report a reader can act on and one that sends them
    hunting.
    """
    if not isinstance(recorded_inputs, dict):
        return []
    moved = []
    for name, now in sorted(wanted.items()):
        before = recorded_inputs.get(name)
        if before != now:
            moved.append((name, before, now))
    return moved


def _carry_forward(node: dict, facts: dict, blocker: dict) -> dict:
    """May this node's attestation survive the ancestor that moved?

    THE DISCRIMINATOR IS `fingerprint.may_carry_forward`, called, not
    reimplemented and not second-guessed. This function decides only
    whether it is ENTITLED to be asked.
    """
    node_id = node["node_id"]
    if node["human_result"]:
        # Refused again here, and not only at load time, so a graph
        # built by hand cannot smuggle the softening past the contract
        # validator.
        return {"carried": False,
                "why": f"{node_id!r} is a human result. It is bound to "
                       f"a candidate_id and a receipt_sha256, and a "
                       f"newer generation has a different receipt, so "
                       f"the older PASS is not inherited. No "
                       f"fingerprint may carry it forward",
                "asked": False}
    if node["carry_forward"] != MOTION_FINGERPRINT:
        return {"carried": False,
                "why": f"{node_id!r} declares no carry-forward "
                       f"discriminator",
                "asked": False}
    evidence = (facts.get("carry_forward") or {}).get(node_id)
    if not isinstance(evidence, dict):
        return {"carried": False,
                "why": f"{node_id!r} declares carry_forward and the "
                       f"fact set carries no before/after fingerprint "
                       f"for it, so nothing can be shown unchanged",
                "asked": False}
    verdict = fingerprint_mod.may_carry_forward(
        evidence.get("before"), evidence.get("after"),
        evidence.get("viewpoint_before"),
        evidence.get("viewpoint_after"))
    return {"carried": bool(verdict["may_carry_forward"]),
            "why": (f"the motion fingerprint is unchanged across the "
                    f"change to {blocker['node_id']!r} and the "
                    f"viewpoint is unchanged, so this attestation "
                    f"carries forward"
                    if verdict["may_carry_forward"]
                    else "; ".join(verdict["reasons"])),
            "asked": True,
            "verdict": verdict}


def evaluate(graph: dict, facts: dict) -> dict:
    """Per-node status, and for every non-CURRENT node WHY.

    A node is CURRENT iff it exists, its recorded `input_digest` equals
    the recomputed canonical-JSON digest of its declared
    `identity_inputs`, AND every ancestor is CURRENT. Otherwise it takes
    the status its own evidence justifies.

    PROPAGATION IS THE WHOLE POINT. A STALE ancestor makes a descendant
    STALE even when the descendant's own bytes are perfectly intact --
    that is the case nothing in this repository computed, and the case
    that lets a green report describe an avatar four generations old.

    OWN EVIDENCE OUTRANKS PROPAGATION when it is not CURRENT, because a
    node that is ABSENT is not made more informative by being called
    STALE. The report says which of the two decided, every time.
    """
    problems = _check_facts(graph, facts)
    if problems:
        raise GraphError("fact set is not usable", None, problems)

    nodes = graph["nodes"]
    external_facts = facts.get("external") or {}
    rows: dict = {}

    external_rows = {}
    for ref in graph["externals"]:
        supplied = external_facts.get(ref)
        if not isinstance(supplied, dict) or \
                supplied.get("status") is None:
            external_rows[ref] = {
                "node_id": ref, "external": True, "status": UNPROVEN,
                "why": f"the fact set carries no status for external "
                       f"reference {ref!r}; an unanswered dependency "
                       f"is not a satisfied one",
                "origin": ref, "self_caused": True, "because": None}
        else:
            external_rows[ref] = {
                "node_id": ref, "external": True,
                "status": supplied["status"],
                "why": supplied.get("why")
                       or "supplied by the evidence adapter",
                "origin": ref,
                "self_caused": supplied["status"] not in SATISFIED,
                "because": None}

    for node_id in graph["order"]:
        node = nodes[node_id]
        own = _own_status(node, facts)
        row = {
            "node_id": node_id,
            "produces": node["produces"],
            "depends_on": list(node["depends_on"]),
            "identity_inputs": list(node["identity_inputs"]),
            "human_result": node["human_result"],
            "carry_forward_declared": node["carry_forward"],
            "own_status": own["status"],
            "own_why": own["why"],
            "decided_by": own["basis"],
            "external": False,
        }
        for key in ("moved_inputs", "missing_inputs",
                    "recorded_input_digest", "recomputed_input_digest",
                    "input_digest"):
            if key in own:
                row[key] = own[key]

        blockers = []
        for dep in node["depends_on"]:
            dep_row = rows.get(dep) or external_rows.get(dep)
            if dep_row is None:            # unreachable after validation
                continue
            if dep_row["status"] not in SATISFIED:
                blockers.append(dep_row)

        if own["status"] not in SATISFIED:
            # Its own evidence already justifies a verdict. Say so, and
            # still record that ancestors had moved as well -- a reader
            # fixing this node needs to know the fix will not be enough.
            row.update({
                "status": own["status"], "why": own["why"],
                "self_caused": True, "origin": node_id,
                "decided_by": own["basis"],
                "because": {"node": node_id,
                            "status": own["status"],
                            "why": own["why"],
                            "self_caused": True,
                            "origin": node_id},
                "also_not_current": [b["node_id"] for b in blockers],
            })
        elif not blockers:
            row.update({"status": CURRENT, "why": own["why"],
                        "self_caused": False, "origin": None,
                        "because": None, "also_not_current": []})
        else:
            blocker = blockers[0]
            carry = _carry_forward(node, facts, blocker)
            row["carry_forward"] = carry
            if carry["carried"]:
                row.update({
                    "status": CURRENT,
                    "why": (f"this node's own evidence is intact and "
                            f"{blocker['node_id']!r} is "
                            f"{blocker['status']}, but "
                            f"{carry['why']}"),
                    "self_caused": False, "origin": None,
                    "because": None,
                    "carried_forward_over": [b["node_id"]
                                             for b in blockers],
                    "also_not_current": [b["node_id"]
                                         for b in blockers],
                    "decided_by": "carry_forward",
                })
            else:
                row.update({
                    "status": STALE,
                    "why": (f"this node's own evidence is intact, and "
                            f"it is not current because "
                            f"{blocker['node_id']!r} is "
                            f"{blocker['status']}: {blocker['why']}"
                            + (f". Carry-forward was refused: "
                               f"{carry['why']}"
                               if node["carry_forward"]
                               or node["human_result"] else "")),
                    "self_caused": False,
                    "origin": blocker["origin"] or blocker["node_id"],
                    "because": {
                        "node": blocker["node_id"],
                        "status": blocker["status"],
                        "why": blocker["why"],
                        "self_caused": False,
                        "origin": blocker["origin"]
                                  or blocker["node_id"]},
                    "also_not_current": [b["node_id"]
                                         for b in blockers],
                    "decided_by": "propagation",
                })
        rows[node_id] = row

    not_current = [nid for nid in graph["order"]
                   if rows[nid]["status"] not in SATISFIED]
    return {
        "schema": REPORT_SCHEMA,
        "pipeline_id": graph["pipeline_id"],
        "order": list(graph["order"]),
        "nodes": rows,
        "externals": external_rows,
        "current": [nid for nid in graph["order"]
                    if rows[nid]["status"] in SATISFIED],
        "not_current": not_current,
        "all_current": not not_current,
        "statuses": {nid: rows[nid]["status"] for nid in graph["order"]},
        "note": ("Only CURRENT satisfies anything. A node with no "
                 "evidence is ABSENT, never assumed-good, and a node "
                 "whose ancestor moved is STALE however intact its own "
                 "bytes are."),
    }


def explain(report: dict, node_id: str) -> dict:
    """The path from the ancestor that moved, down to this node."""
    rows = report["nodes"]
    if node_id not in rows and node_id in report.get("externals", {}):
        row = report["externals"][node_id]
        return {"node_id": node_id, "status": row["status"],
                "self_caused": True,
                "path": [{"node_id": node_id, "status": row["status"],
                          "why": row["why"]}],
                "sentence": f"{node_id} is {row['status']}: "
                            f"{row['why']}"}
    if node_id not in rows:
        raise GraphError(
            f"no node {node_id!r} in this report", None,
            [_problem("$", f"the report covers {sorted(rows)}")])

    chain = []
    seen = set()
    cursor = node_id
    while cursor is not None and cursor not in seen:
        seen.add(cursor)
        row = rows.get(cursor) or report["externals"].get(cursor)
        if row is None:
            break
        chain.append({"node_id": cursor, "status": row["status"],
                      "why": row["why"],
                      "self_caused": bool(row.get("self_caused")),
                      "decided_by": row.get("decided_by"),
                      "moved_inputs": row.get("moved_inputs")})
        because = row.get("because")
        if because and not because.get("self_caused"):
            cursor = because["node"]
        elif row.get("also_not_current"):
            # SELF-CAUSED IS NOT THE SAME AS ROOT. `fbx` records the
            # master it came from, so a moved master makes it stale on
            # its OWN identity -- and `source` is stale too, upstream of
            # it. Stopping here would hand the reader `fbx` as the root
            # cause of a change that actually happened in the .blend, so
            # the walk keeps going while there is still something above
            # that is not current.
            cursor = row["also_not_current"][0]
        else:
            break

    path = list(reversed(chain))
    head = rows[node_id]
    if head["status"] in SATISFIED:
        sentence = f"{node_id} is CURRENT: {head['why']}"
    elif len(path) == 1:
        sentence = f"{node_id} is {head['status']}: {head['why']}"
    else:
        sentence = (
            f"{path[0]['node_id']} is {path[0]['status']}, and that "
            "propagates down " +
            " -> ".join(row["node_id"] for row in path) +
            f", so {node_id} is {head['status']}")
    return {"node_id": node_id, "status": head["status"],
            "self_caused": bool(head.get("self_caused")),
            # The NEAREST cause -- what this node's own report names --
            # and the ROOT, at the top of the walk. They differ exactly
            # when an intermediate node records the moved input itself,
            # and a reader needs both: the root says what changed, the
            # nearest says what to rebuild first.
            "origin": head.get("origin") or node_id,
            "root_origin": path[0]["node_id"] if path else node_id,
            "path": path, "sentence": sentence}


def invalidate(facts: dict, values=None, carry_forward=None) -> dict:
    """A COPY of the fact set with one or more input values moved.

    PURE. It deep-copies, so a caller demonstrating "what would a bone
    move invalidate" cannot touch the live fact set it was handed --
    and cannot touch a file, because a fact set is not one.

    Recorded `input_digest`s are deliberately LEFT ALONE. That is the
    whole mechanism: the artefact still records the digest of the
    inputs that made it, the inputs have moved, and the mismatch is the
    staleness.
    """
    copied = copy.deepcopy(facts)
    copied.setdefault("values", {}).update(values or {})
    for node_id, block in (carry_forward or {}).items():
        copied.setdefault("carry_forward", {}).setdefault(
            node_id, {}).update(block)
    return copied


def compare(before: dict, after: dict) -> dict:
    """Which nodes changed status between two evaluations, and why."""
    changed = []
    for node_id in after["order"]:
        was = before["nodes"][node_id]["status"]
        now = after["nodes"][node_id]["status"]
        if was == now:
            continue
        row = after["nodes"][node_id]
        changed.append({
            "node_id": node_id, "was": was, "now": now,
            "why": row["why"],
            "because": (row.get("because") or {}).get("node"),
            "origin": row.get("origin"),
            "decided_by": row.get("decided_by"),
            "self_caused": bool(row.get("self_caused")),
            "path": [step["node_id"]
                     for step in explain(after, node_id)["path"]],
        })
    return {
        "changed": changed,
        "changed_ids": [row["node_id"] for row in changed],
        "unchanged_ids": [nid for nid in after["order"]
                          if before["nodes"][nid]["status"]
                          == after["nodes"][nid]["status"]],
        "became_stale": [row["node_id"] for row in changed
                         if row["now"] == STALE],
        "still_current": [nid for nid in after["order"]
                          if after["nodes"][nid]["status"] in SATISFIED],
    }


# ====================================================================
# THE REPORTER: the six parity nodes, on the live tree
# ====================================================================
#
# `parity.py` does NOT delegate to this module and must not in this
# wave. What follows exists to EARN that later move by demonstrating
# agreement first, and by naming what a generic graph engine cannot see.

#: The six parity links as a pipeline contract. This lives here, in
#: code, and NOT in `contracts/pipeline/`, because `contracts/` is the
#: Lead's to author and this lane may not write there. It is the
#: reporter's transcription of the chain `parity.LINKS` already
#: hardcodes; when the Lead authors the real contract, `load_graph`
#: reads it and this constant becomes the test fixture it always was.
# =====================================================================
# IDENTITY IS NOT VALIDITY
#
# This engine answers exactly one question: has the IDENTITY of a node's
# declared inputs moved. That is a real question and it is the one the
# repository could not previously compute. It is also not the question
# an operator is actually asking, which is "may this be shipped".
#
# `parity.check_build` refuses a build whose floor placement is
# unmeasured (UNPROVEN) or not standing (BROKEN), and separately checks
# that assemble returned PASS and that a bundle exists. NONE of that is
# derivable from a digest of declared inputs. So a `build` node that
# this engine calls CURRENT is current IN IDENTITY ONLY -- and on the
# live tree the agreement with parity holds only because those gates
# happen to pass today. That is precisely the shape of the defect that
# once cost a physical test: nothing compared the thing under test with
# the thing being certified, and every local report was green.
#
# THE FIX IS COMPOSITION, NOT CLEVERNESS. The digest layer is not taught
# to infer semantic breakage it cannot observe. Domain adapters -- which
# CAN observe it -- supply a verdict per node, and the two states are
# composed. An unmeasured gate is not a passed gate.
# =====================================================================

#: Behavioural gates a digest cannot see, per node, AS THE ENGINE
#: KNOWS THEM. This is a FLOOR, not the source of truth: it is keyed by
#: bare node_id and therefore only ever describes the pipelines whose
#: node ids it happens to have been written against.
#:
#: WHY IT IS A FLOOR AND NOT AN OVERRIDE. A contract may ADD gates and
#: may never REMOVE one named here. If a contract could override, a
#: pipeline that declared `build: ["bundle_present"]` would silently
#: drop `floor_placement` -- a written softening of the gate that
#: exists because an avatar once shipped without anyone measuring
#: whether it stood on the floor. `gates_for` unions the two, so the
#: only direction a contract can move a node is stricter.
DOMAIN_GATES = {
    "unity_import": ("sdk_valid",),
    "build": ("floor_placement", "assemble_result", "bundle_present"),
    "server": ("server_verified",),
    "physical_qa": ("physical_attested",),
}

#: What a domain adapter is allowed to say. It may contribute BROKEN --
#: which the digest layer can never emit -- because it has measured
#: something that contradicts a required invariant.
DOMAIN_STATUSES = (CURRENT, BROKEN, UNPROVEN, ABSENT)

#: The composed verdict is reported with WHICH layer decided it, so a
#: reader is never left guessing whether a refusal came from a moved
#: digest or a failed gate.
IDENTITY_LAYER = "identity"
DOMAIN_LAYER = "domain"


def compose_status(identity_status: str, domain_status: str | None,
                   *, gated: bool) -> dict:
    """Compose one node's identity state with its domain state.

    The rules, in order, and each for a stated reason:

    1. A domain BROKEN wins outright. Measured evidence contradicting a
       required invariant is the most informative thing anyone knows
       about the node, and a current digest does not soften it.
    2. Otherwise a non-CURRENT identity wins. If the bytes moved, the
       node is stale no matter how well it behaved when last measured --
       the behaviour was measured on different bytes.
    3. A CURRENT identity is only CURRENT if the domain agrees.
    4. A GATED node with NO domain verdict is UNPROVEN, never CURRENT.
       This is the whole point: "nobody measured the floor" and "the
       floor is fine" must not produce the same answer.
    """
    if domain_status == BROKEN:
        return {"status": BROKEN, "decided_by": DOMAIN_LAYER,
                "why": "a domain adapter measured evidence that "
                       "contradicts a required invariant; a current "
                       "identity digest does not soften it"}
    if identity_status != CURRENT:
        return {"status": identity_status, "decided_by": IDENTITY_LAYER,
                "why": "the identity of this node's declared inputs is "
                       "not current, so any behaviour recorded for it "
                       "was measured on different bytes"}
    if domain_status is None:
        if gated:
            return {"status": UNPROVEN, "decided_by": DOMAIN_LAYER,
                    "why": "the identity digest is current, but this "
                           "node carries behavioural gates a digest "
                           "cannot see and no adapter supplied a "
                           "verdict; an unmeasured gate is not a "
                           "passed gate"}
        return {"status": CURRENT, "decided_by": IDENTITY_LAYER,
                "why": "the identity is current and this node declares "
                       "no gate a digest cannot see"}
    if domain_status != CURRENT:
        return {"status": domain_status, "decided_by": DOMAIN_LAYER,
                "why": f"the identity is current but a domain adapter "
                       f"reports {domain_status}; identity-currentness "
                       f"is not permission to ship"}
    return {"status": CURRENT, "decided_by": f"{IDENTITY_LAYER}+{DOMAIN_LAYER}",
            "why": "the identity is current and every declared domain "
                   "gate was measured and satisfied"}


def registry_gates(node_id: str) -> tuple:
    """What `DOMAIN_GATES` alone knows about one node id.

    Named so that the old, insufficient lookup is still callable and is
    unmistakably NOT the answer to "what gates this node". Kept because
    the registry is a real floor and a caller sometimes wants to ask
    exactly that question.
    """
    return tuple(DOMAIN_GATES.get(node_id, ()))


def gates_for(node) -> tuple:
    """The behavioural gates a digest cannot see for one NODE.

    Takes the node MAPPING, not a node_id, and that is deliberate.

    THE DEFECT THIS SIGNATURE EXISTS TO PREVENT. The previous
    `gates_for(node_id)` consulted a global registry and nothing else.
    Every one of the eighteen nodes of `lord-zyvrax-limb` declares
    `domain_gates` in its contract; the registry contained four parity
    node ids and knew none of them; so `gates_for` returned `()`,
    `evaluate_composed` composed each node as UNGATED, and
    `compose_status` returned CURRENT for a node whose behavioural
    gates nobody had measured. A report generated on that code called
    `rig_landmarks` CURRENT with `shoulder_root_placement` unmeasured.

    A bare node_id cannot answer this question, so it is refused rather
    than quietly answered from the registry: a lookup that returns a
    plausible wrong answer is how the defect survived review.

    The result is the UNION of the registry floor and the contract's
    declaration, registry first, order-preserving and deduplicated.
    """
    if isinstance(node, str):
        raise TypeError(
            "gates_for() takes the node mapping, not a node_id. A bare "
            "id can only be answered from the global DOMAIN_GATES "
            "registry, which knows four parity node ids and nothing "
            "else -- that lookup is what reported eighteen limb nodes "
            "CURRENT with their gates unmeasured. Pass "
            "graph['nodes'][node_id], or call registry_gates(node_id) "
            "if the registry floor really is the question.")
    if not isinstance(node, dict):
        raise TypeError(
            f"gates_for() takes a node mapping; got {type(node).__name__}")
    ordered = list(registry_gates(node.get("node_id")))
    for gate in node.get("domain_gates") or ():
        if gate not in ordered:
            ordered.append(gate)
    return tuple(ordered)


def blind_spots_for(node) -> tuple:
    """What a digest cannot see at this node, registry then contract.

    The same union as `gates_for`, for the same reason: the limb
    contract carries eighteen nodes of hand-written prose about exactly
    what this engine is blind to, and the report was printing an empty
    list beside every one of them. "The digest sees everything here"
    and "nobody wrote down what it misses" must not read alike.
    """
    if not isinstance(node, dict):
        raise TypeError(
            f"blind_spots_for() takes a node mapping; "
            f"got {type(node).__name__}")
    ordered = list(DIGEST_BLIND_SPOTS.get(node.get("node_id"), ()))
    for spot in node.get("digest_blind_spots") or ():
        if spot not in ordered:
            ordered.append(spot)
    return tuple(ordered)


def is_gated(node) -> bool:
    """Whether this node may ever be CURRENT on its digest alone.

    Declared gates, OR `human_result`. A human result is by
    construction a fact no digest can observe -- someone either looked
    or they did not -- so a human_result node that declares no gate is
    still gated. Without this, `local_human_test_pc` and
    `live_human_test_pc` of `bone-move-intention` compose CURRENT with
    nobody having tested anything, which is the precise shape of the
    failure that once put Gary in a headset wearing a package seven
    hours older than the fix it was supposed to carry.
    """
    return bool(gates_for(node)) or bool(node.get("human_result"))


def gate_coverage(graph: dict) -> dict:
    """Which nodes are gated, which are not, and which never said.

    Absence made VISIBLE. The engine cannot infer that an undeclared
    node ought to have gates, so it does not pretend to -- it names the
    silence instead, per graph, so a reader of a green report can see
    at once which rows were green because they were measured and which
    were green because nobody wrote down what to measure.
    """
    gated, ungated, undeclared, implicit = {}, [], [], []
    for node_id in graph["order"]:
        node = graph["nodes"][node_id]
        gates = gates_for(node)
        if gates:
            gated[node_id] = list(gates)
        elif node.get("human_result"):
            implicit.append(node_id)
        else:
            ungated.append(node_id)
        if node.get("domain_gates") is None and \
                not registry_gates(node_id):
            undeclared.append(node_id)
    return {
        "gated": gated,
        "implicitly_gated_human_results": implicit,
        "ungated": ungated,
        "undeclared": undeclared,
        "note": ("`undeclared` names nodes whose contract said nothing "
                 "about domain_gates and which the engine's registry "
                 "does not know either. They compose on their digest "
                 "alone. That is not proof they are safe; it is proof "
                 "nobody has said what would make them unsafe."),
    }


def evaluate_composed(graph: dict, facts: dict, domain=None) -> dict:
    """`evaluate`, then composed with adapter-supplied domain verdicts.

    ADDITIVE AND OPT-IN. `evaluate` is untouched and still answers the
    identity question alone, because that is what `agreement()` compares
    against `parity.chain()` and changing it would move a number the
    lane's evidence already recorded. This is the surface a later wave
    points a gate at.

    `domain` maps node_id -> {"status": ..., "why": ..., "gates": {...}}.
    An unrecognised status is REFUSED rather than treated as
    not-current: silently downgrading a typo hides it as a failure,
    which reads as a working check for as long as nobody looks.
    """
    report = evaluate(graph, facts)
    domain = domain or {}

    unknown = sorted(
        f"{node_id}:{entry.get('status')!r}"
        for node_id, entry in domain.items()
        if isinstance(entry, dict)
        and entry.get("status") not in DOMAIN_STATUSES)
    if unknown:
        raise GraphError(
            "domain verdicts carry statuses this engine does not know",
            None, [f"domain status not in {list(DOMAIN_STATUSES)}: {u}"
                   for u in unknown])

    strangers = sorted(set(domain) - set(report["nodes"]))
    if strangers:
        raise GraphError(
            "domain verdicts name nodes that are not in this graph",
            None, [f"no node {s!r} in the graph" for s in strangers])

    composed = {}
    for node_id, row in report["nodes"].items():
        node = graph["nodes"][node_id]
        gates = gates_for(node)
        entry = domain.get(node_id) or {}
        supplied = entry.get("status") if isinstance(entry, dict) else None
        verdict = compose_status(row["status"], supplied,
                                 gated=is_gated(node))
        # WHICH gate nobody measured, not merely that one exists. An
        # adapter reports a status for the node as a whole, so an
        # unmeasured node's gates are all unmeasured; naming them is
        # what lets a reader act on the refusal instead of rerunning
        # everything to find out what was missing.
        measured = (entry.get("gates") or {}) \
            if isinstance(entry, dict) else {}
        composed[node_id] = {
            **row,
            "identity_status": row["status"],
            "domain_status": supplied,
            "domain_why": (entry.get("why")
                           if isinstance(entry, dict) else None),
            "domain_gates": list(gates),
            "unmeasured_gates": [g for g in gates if g not in measured],
            "gated": is_gated(node),
            "digest_blind_spots": list(blind_spots_for(node)),
            "status": verdict["status"],
            "composed_by": verdict["decided_by"],
            "composed_why": verdict["why"],
        }

    return {
        "schema": REPORT_SCHEMA,
        "pipeline_id": report["pipeline_id"],
        "composed": True,
        "note": ("Identity state composed with adapter-supplied domain "
                 "state. A node is CURRENT only when its declared "
                 "inputs are unmoved AND every behavioural gate a "
                 "digest cannot see was measured and satisfied."),
        "nodes": composed,
        "identity_only": report["nodes"],
        # DERIVED FROM THIS GRAPH, not from the global registry. The
        # registry is keyed by bare node_id and describes the parity
        # pipeline, so a composed report for ANY other pipeline used to
        # publish parity's four node ids under a heading that read as
        # its own -- a report about the limb graph announcing
        # `build`, `server` and `physical_qa`, none of which are in it.
        "gated_nodes": {node_id: row["domain_gates"]
                        for node_id, row in composed.items()
                        if row["domain_gates"]},
        "gate_coverage": gate_coverage(graph),
        "current": sorted(n for n, r in composed.items()
                          if r["status"] == CURRENT),
        "not_current": sorted(n for n, r in composed.items()
                              if r["status"] != CURRENT),
    }


PARITY_PIPELINE_ID = "lord-zyvrax-parity"

PARITY_PIPELINE_DOCUMENT = {
    "schema": GRAPH_SCHEMA,
    "pipeline_id": PARITY_PIPELINE_ID,
    "note": ("A transcription of parity.LINKS as a declared graph. The "
             "edges are the chain SOURCE -> FBX -> UNITY IMPORT -> "
             "BUILD -> SERVER -> PHYSICAL QA, which parity.chain() "
             "walks by calling six functions in order."),
    "nodes": [
        {"node_id": "source",
         "produces": "the promoted master .blend named by "
                     "provenance.master_pointer",
         "depends_on": [],
         "identity_inputs": ["master.sha256"]},
        {"node_id": "fbx",
         "produces": "source_assets.fbx",
         "depends_on": ["source"],
         "identity_inputs": ["master.sha256", "fbx.sha256"]},
        {"node_id": "unity_import",
         "produces": "the model imported under unity.import_root",
         "depends_on": ["fbx"],
         "identity_inputs": ["fbx.sha256", "textures.digest"]},
        {"node_id": "build",
         "produces": "the built asset bundle for this platform",
         "depends_on": ["unity_import"],
         "identity_inputs": ["unity_import.sha256"]},
        {"node_id": "server",
         "produces": "the VRChat unity package for this platform",
         "depends_on": ["build"],
         "identity_inputs": []},
        {"node_id": "physical_qa",
         "produces": "a physical attestation of the LIVE package",
         "depends_on": ["server"],
         "identity_inputs": [],
         # AN ATTESTATION, and therefore carry-forward-eligible. This is
         # `ledger.attestation` -- a `platform_attested` row, scoped to
         # a generation -- and `may_carry_forward` is exactly the rule
         # for whether it survives a change. It is NOT a
         # `human_test_result`: that row is bound to a candidate_id and
         # a receipt_sha256, is strictly stricter, and is modelled by a
         # `human_result` node which can never carry forward at all.
         # Marking this one `human_result` would conflate the two and
         # make `may_carry_forward` unreachable.
         "carry_forward": MOTION_FINGERPRINT},
    ],
}


def parity_graph() -> dict:
    return graph_from_document(PARITY_PIPELINE_DOCUMENT,
                               PARITY_PIPELINE_ID,
                               source="factory/avatar/depgraph.py"
                                      "::PARITY_PIPELINE_DOCUMENT")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pointer(document, pointer: str):
    if document is None or not pointer:
        return None
    node = document
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and token in node:
            node = node[token]
        else:
            return None
    return node


def parity_facts(repo_root, manifest: dict, advertised: str,
                 ledger=None) -> dict:
    """Build the fact set for one platform FROM THE LIVE EVIDENCE.

    Links 1-4 are measured here, independently: the files are hashed
    and the records are read by this function, not copied out of
    `parity.chain()`'s verdicts. If the two agree it is because two
    pieces of code looked at the same bytes.

    Links 5 and 6 CANNOT be measured this way and are not pretended to
    be. VRChat publishes no bundle hash -- `ledger.py` says so at
    length -- and an attestation is a ledger row rather than bytes. Both
    are therefore adapter-supplied, from `parity.check_server` and
    `parity.check_physical`, and `agreement()` marks their comparison
    as tautological rather than letting it read as a check.
    """
    from factory.avatar import bridge as bridge_mod
    from factory.avatar import ledger as ledger_mod
    from factory.avatar import manifest as manifest_mod
    from factory.avatar import parity as parity_mod

    repo_root = Path(repo_root)
    platform = parity_mod.build_platform(advertised)
    resolved = manifest_mod.for_platform(manifest, platform)
    provenance = dict(resolved.get("provenance") or {})
    avatar_id = manifest["avatar"]["id"]
    ledger = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)

    values: dict = {}
    nodes: dict = {}

    # -- 1. source ----------------------------------------------------
    pointer_path = provenance.get("master_pointer")
    record = _read_json(repo_root / pointer_path) if pointer_path \
        else None
    declared = (record or {}).get("current")
    claimed = (record or {}).get("current_sha256")
    measured_master = (parity_mod.sha256_file(repo_root / declared)
                       if declared else None)
    values["master.sha256"] = measured_master
    if record is None or not declared or not claimed:
        nodes["source"] = {
            "exists": False,
            "why": f"no usable master pointer at {pointer_path!r}",
            "master_pointer": pointer_path}
    elif measured_master is None:
        nodes["source"] = {
            "exists": False,
            "why": f"the declared master is not on disk: {declared}",
            "master_pointer": pointer_path, "declared": declared}
    else:
        nodes["source"] = {
            "exists": True,
            "input_digest": identity_digest(
                {"master.sha256": claimed}),
            "recorded_inputs": {"master.sha256": claimed},
            "master_pointer": pointer_path, "declared": declared,
            "measured_sha256": measured_master,
            "generation": ledger_mod.generation_id(measured_master),
            "measured_by": "depgraph.parity_facts"}

    # -- 2. fbx -------------------------------------------------------
    fbx_relative = (resolved.get("source_assets") or {}).get("fbx")
    measured_fbx = (parity_mod.sha256_file(repo_root / fbx_relative)
                    if fbx_relative else None)
    values["fbx.sha256"] = measured_fbx
    export_path = provenance.get("export_record")
    export = _read_json(repo_root / export_path) if export_path else None
    recorded_fbx = _pointer(
        export, provenance.get("export_fbx_sha_pointer")
        or "/export/sha256")
    source_pointer = provenance.get("export_source_sha_pointer")
    recorded_source = _pointer(export, source_pointer) \
        if source_pointer else None
    if not fbx_relative or measured_fbx is None:
        nodes["fbx"] = {"exists": False,
                        "why": f"the declared FBX is not on disk: "
                               f"{fbx_relative}",
                        "fbx": fbx_relative}
    elif export is None:
        nodes["fbx"] = {
            "exists": True, "status": UNPROVEN,
            "why": f"no export record at {export_path!r}, so this FBX "
                   f"cannot be bound to any master",
            "fbx": fbx_relative, "fbx_sha256": measured_fbx}
    elif not recorded_source:
        nodes["fbx"] = {
            "exists": True, "status": UNPROVEN,
            "why": "the export record does not say which master this "
                   "FBX came from, so it cannot be bound to a "
                   "generation",
            "fbx": fbx_relative, "fbx_sha256": measured_fbx}
    else:
        nodes["fbx"] = {
            "exists": True,
            "input_digest": identity_digest(
                {"master.sha256": recorded_source,
                 "fbx.sha256": recorded_fbx}),
            "recorded_inputs": {"master.sha256": recorded_source,
                                "fbx.sha256": recorded_fbx},
            "fbx": fbx_relative, "measured_sha256": measured_fbx,
            "export_record": export_path,
            "measured_by": "depgraph.parity_facts"}

    # -- 3. unity import ----------------------------------------------
    unity = resolved.get("unity") or {}
    sources = resolved.get("source_assets") or {}
    project = unity.get("project")
    import_root = unity.get("import_root")
    fbx_as = sources.get("fbx_as") or (
        Path(fbx_relative).name if fbx_relative else None)
    imported_path = (repo_root / project / import_root / fbx_as
                     if project and import_root and fbx_as else None)
    measured_import = (parity_mod.sha256_file(imported_path)
                       if imported_path else None)
    values["unity_import.sha256"] = measured_import

    source_textures = {}
    imported_textures = {}
    for relative in sources.get("textures") or []:
        name = Path(relative).name
        source_textures[name] = parity_mod.sha256_file(
            repo_root / relative)
        imported_textures[name] = (
            parity_mod.sha256_file(
                repo_root / project / import_root / name)
            if project and import_root else None)
    values["textures.digest"] = identity_digest(source_textures)

    if measured_import is None:
        nodes["unity_import"] = {
            "exists": False,
            "why": f"nothing is imported at "
                   f"{import_root}/{fbx_as}",
            "asset_path": f"{import_root}/{fbx_as}"}
    else:
        nodes["unity_import"] = {
            "exists": True,
            "input_digest": identity_digest(
                {"fbx.sha256": measured_import,
                 "textures.digest": identity_digest(imported_textures)}),
            "recorded_inputs": {
                "fbx.sha256": measured_import,
                "textures.digest": identity_digest(imported_textures)},
            "asset_path": f"{import_root}/{fbx_as}",
            "imported_sha256": measured_import,
            "imported_textures": imported_textures,
            "source_textures": source_textures,
            "measured_by": "depgraph.parity_facts"}

    # -- 4. build -----------------------------------------------------
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")
    evidence = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
    assemble = _read_json(evidence / f"assemble{suffix}-report.json")
    asset_path = f"{import_root}/{fbx_as}"
    staged = ((assemble or {}).get("import") or {}).get("digests") or {}
    if assemble is None:
        nodes["build"] = {
            "exists": False,
            "why": f"no assemble{suffix}-report.json; this platform has "
                   f"not been assembled"}
    elif not staged.get(asset_path):
        nodes["build"] = {
            "exists": True, "status": UNPROVEN,
            "why": f"the assemble report records no digest for "
                   f"{asset_path}, so this build cannot prove which "
                   f"bytes it used",
            "assemble_report": f"assemble{suffix}-report.json"}
    else:
        nodes["build"] = {
            "exists": True,
            "input_digest": identity_digest(
                {"unity_import.sha256": staged[asset_path]}),
            "recorded_inputs": {
                "unity_import.sha256": staged[asset_path]},
            "assemble_report": f"assemble{suffix}-report.json",
            "assembled_utc": assemble.get("generated_utc"),
            "assemble_result": assemble.get("result"),
            # RECORDED AND NOT JUDGED HERE. A digest engine cannot see
            # a floor gate; `agreement()` names this as the reason the
            # build node's comparison is only partly independent.
            "placement": assemble.get("placement"),
            "measured_by": "depgraph.parity_facts"}

    # -- 5/6. adapter-supplied ----------------------------------------
    parity_source = parity_mod.check_source(repo_root, provenance)
    parity_fbx = parity_mod.check_fbx(repo_root, resolved, provenance,
                                      parity_source)
    parity_import = parity_mod.check_unity_import(
        repo_root, resolved, parity_fbx)
    parity_build = parity_mod.check_build(repo_root, avatar_id,
                                          platform, parity_import)
    server = parity_mod.check_server(repo_root, avatar_id, advertised,
                                     platform, ledger, parity_build)
    generation = (server.get("generation")
                  or ledger.platform_generation(advertised))
    physical = parity_mod.check_physical(advertised, generation, ledger)

    nodes["server"] = {
        "exists": server["status"] != ABSENT,
        "status": server["status"], "why": server["why"],
        "supplied_by": "parity.check_server",
        "not_digest_comparable":
            "VRChat publishes no bundle hash, so nothing this graph "
            "can hash binds a server package to a generation; the "
            "binding is timestamp_correlation and it lives in the "
            "ledger",
        "server_binding": server.get("server_binding"),
        "generation": server.get("generation")}
    nodes["physical_qa"] = {
        "exists": physical["status"] != ABSENT,
        "status": physical["status"], "why": physical["why"],
        "supplied_by": "parity.check_physical",
        "not_digest_comparable":
            "an attestation is a ledger row written by a person, not "
            "bytes this graph can hash",
        "generation": physical.get("generation")}

    return {
        "schema": "af-pipeline-facts/1",
        "avatar_id": avatar_id,
        "advertised_platform": advertised,
        "build_platform": platform,
        "values": values,
        "nodes": nodes,
        "external": {},
        "carry_forward": {},
        "note": ("Links 1-4 were measured by depgraph.parity_facts "
                 "directly from the files on disk. Links 5 and 6 are "
                 "adapter-supplied from parity, because neither is "
                 "digest-comparable."),
    }


#: What the graph's digest engine STRUCTURALLY CANNOT SEE, per node.
#: Written down because an agreement that holds today while these gates
#: happen to pass is not an agreement that survives them failing -- and
#: a later wave moving parity onto this engine has to carry them across
#: as adapter-supplied evidence rather than drop them.
DIGEST_BLIND_SPOTS = {
    "source": [
        "parity calls a pointer/disk mismatch BROKEN ('measured, and it "
        "contradicts itself'); a digest engine can only say the "
        "identity moved, which it reports as STALE"],
    "fbx": [
        "parity calls an FBX that disagrees with its own export record "
        "BROKEN and an FBX exported from an older master STALE; this "
        "engine reports both as STALE and distinguishes them by naming "
        "WHICH declared input moved"],
    "unity_import": [
        "parity reports texture drift with a count; this engine folds "
        "the textures into one identity input, so a moved texture is "
        "named as textures.digest rather than per file"],
    "build": [
        "the FLOOR GATE. parity refuses a build whose placement is "
        "unmeasured (UNPROVEN) or not standing (BROKEN). No digest of "
        "declared inputs can see either, so a build node that is "
        "CURRENT here is current in identity ONLY",
        "assemble result != PASS is BROKEN in parity and invisible to a "
        "digest",
        "a missing bundle is UNPROVEN in parity and invisible to a "
        "digest"],
    "server": [
        "not digest-comparable at all: VRChat exposes no bundle hash"],
    "physical_qa": [
        "not digest-comparable at all: an attestation is a ledger row"],
}


def agreement(repo_root, manifest: dict, ledger=None) -> dict:
    """The graph's six verdicts beside `parity.chain()`'s, per platform.

    DISAGREEMENT IS STATED, NOT SMOOTHED, and so is the weaker fact
    that two of the six rows compare a number with itself.
    """
    from factory.avatar import ledger as ledger_mod
    from factory.avatar import parity as parity_mod

    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    ledger = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)
    graph = parity_graph()

    platforms = {}
    disagreements = []
    for advertised in parity_mod.advertised_platforms(manifest):
        facts = parity_facts(repo_root, manifest, advertised, ledger)
        report = evaluate(graph, facts)
        chain = parity_mod.chain(repo_root, manifest, advertised,
                                 ledger)
        rows = []
        for name in parity_mod.LINKS:
            mine = report["nodes"][name]
            theirs = chain["links"][name]
            independent = mine["decided_by"] in (
                "identity_digest", "propagation", "carry_forward")
            row = {
                "node": name,
                "depgraph_status": mine["status"],
                "parity_status": theirs["status"],
                "agrees": mine["status"] == theirs["status"],
                "basis": ("independently_recomputed" if independent
                          else "adapter_supplied"),
                "meaningful_comparison": independent,
                "depgraph_why": mine["why"],
                "parity_why": theirs["why"],
                "decided_by": mine["decided_by"],
                "blind_spots": DIGEST_BLIND_SPOTS.get(name, []),
            }
            if not row["agrees"]:
                disagreements.append(
                    dict(row, advertised_platform=advertised))
            rows.append(row)
        platforms[advertised] = {
            "rows": rows,
            "depgraph_statuses": report["statuses"],
            "parity_statuses": {n: chain["links"][n]["status"]
                                for n in parity_mod.LINKS},
            "agrees_link_for_link": all(r["agrees"] for r in rows),
            "meaningful_rows": [r["node"] for r in rows
                                if r["meaningful_comparison"]],
            "tautological_rows": [r["node"] for r in rows
                                  if not r["meaningful_comparison"]],
            "chain_current_parity": chain["chain_current"],
            "chain_current_depgraph": report["all_current"],
            "facts": facts,
            "report": report,
        }
    return {
        "schema": AGREEMENT_SCHEMA,
        "avatar_id": avatar_id,
        "pipeline_id": graph["pipeline_id"],
        "graph": {"order": graph["order"],
                  "nodes": graph["nodes"],
                  "source": graph["source"]},
        "platforms": platforms,
        "agrees_everywhere": all(
            block["agrees_link_for_link"]
            for block in platforms.values()),
        "disagreements": disagreements,
        "parity_delegates_to_depgraph": False,
        "note": ("parity.py does NOT call this module and must not "
                 "until a later wave. This document is the evidence "
                 "for that later move, not the move. Rows marked "
                 "adapter_supplied compare a status with itself and "
                 "prove only that it was carried through unchanged."),
    }


# ====================================================================
# THE INVALIDATION PROOF
# ====================================================================
#
# "A bone moved, therefore the rig certificate, the reach certificate,
# the export, both Unity imports, both builds, local physical QA, the
# server row and live physical QA are all stale."
#
# That sentence was a documented intention. What follows COMPUTES it,
# on a fact set that is deep-copied first: nothing under
# `builds/_avatar/` and no canonical datum is touched, because a fact
# set is data in memory and `invalidate` copies before it changes
# anything.

#: The bone move, standing in for a real one. A master .blend whose
#: rest pose changed is a different file, so its sha256 -- which IS the
#: generation -- is different. The VALUE here is arbitrary and the
#: mechanism is not: any different digest produces the same cascade,
#: which is the point of a graph over a hand-written comparison.
MOVED_MASTER_SHA256 = "b0" * 32

#: The sentence above, as a graph. Two platforms, both certificates,
#: both human-result rows and the live attestation, so the cascade is
#: visible end to end rather than stopping where the live tree happens
#: to already be not-current.
INTENTION_PIPELINE_ID = "bone-move-intention"

INTENTION_PIPELINE_DOCUMENT = {
    "schema": GRAPH_SCHEMA,
    "pipeline_id": INTENTION_PIPELINE_ID,
    "note": ("The documented intention 'a bone moved, therefore ... "
             "are all stale', written as a declared graph so it can be "
             "computed instead of asserted."),
    "nodes": [
        {"node_id": "source",
         "produces": "the promoted master .blend",
         "depends_on": [],
         "identity_inputs": ["master.sha256"]},
        {"node_id": "rig_certificate",
         "produces": "builds/_avatar/<id>/rig/master-<gen>.json",
         "depends_on": ["source"],
         "identity_inputs": ["master.sha256",
                             "anatomy_contract.sha256"]},
        {"node_id": "reach_certificate",
         "produces": "builds/_avatar/<id>/motion/master-<gen>.json",
         "depends_on": ["source", "rig_certificate",
                        "instrument:arm.range"],
         "identity_inputs": ["master.sha256",
                             "motion_contract.sha256"]},
        {"node_id": "export_fbx_pc",
         "produces": "the PC FBX",
         "depends_on": ["source"],
         "identity_inputs": ["master.sha256"]},
        {"node_id": "export_fbx_android",
         "produces": "the Quest FBX",
         "depends_on": ["source"],
         "identity_inputs": ["master.sha256"]},
        {"node_id": "unity_import_pc",
         "produces": "Assets/.../Source/<pc fbx>",
         "depends_on": ["export_fbx_pc"],
         "identity_inputs": ["fbx_pc.sha256", "textures_pc.digest"]},
        {"node_id": "unity_import_android",
         "produces": "Assets/.../SourceQuest/<quest fbx>",
         "depends_on": ["export_fbx_android"],
         "identity_inputs": ["fbx_android.sha256",
                             "textures_android.digest"]},
        {"node_id": "build_pc",
         "produces": "the PC asset bundle",
         "depends_on": ["unity_import_pc"],
         "identity_inputs": ["unity_import_pc.sha256"]},
        {"node_id": "build_android",
         "produces": "the Quest asset bundle",
         "depends_on": ["unity_import_android"],
         "identity_inputs": ["unity_import_android.sha256"]},
        {"node_id": "local_human_test_pc",
         "produces": "a human_test_result row for a LOCAL_BUILD_TEST "
                     "candidate",
         "depends_on": ["build_pc"],
         "identity_inputs": ["candidate_pc.receipt_sha256"],
         "human_result": True},
        {"node_id": "server_pc",
         "produces": "the standalonewindows package VRChat holds",
         "depends_on": ["build_pc"],
         "identity_inputs": []},
        {"node_id": "live_attestation_pc",
         "produces": "a platform_attested row for the LIVE package",
         "depends_on": ["server_pc"],
         "identity_inputs": [],
         "carry_forward": MOTION_FINGERPRINT},
        {"node_id": "live_human_test_pc",
         "produces": "a human_test_result row for the LIVE package",
         "depends_on": ["server_pc", "live_attestation_pc"],
         "identity_inputs": ["live_candidate_pc.receipt_sha256"],
         "human_result": True},
    ],
}


def _stamp_annotations(document: dict) -> dict:
    """Give a module-held document the annotations the CONTRACT carries.

    `tools/af/pipelinecontracts.py` derives `contracts/pipeline/*.json`
    from these constants and stamps `domain_gates` and
    `digest_blind_spots` onto each node on the way out. While the
    loader dropped both keys, that asymmetry was invisible: the drift
    guard compares the LOADED graph, and the loaded graph had no such
    fields to disagree about. Now that the loader carries them, the
    constant must say what the file says -- so it is stamped from the
    same registries, at import, once.

    This is not a second source of truth. The registries above remain
    the module's statement; this only stops the constant from being a
    quieter version of the file it generates. A node that already
    declares a key keeps its own value: an explicit declaration always
    outranks the registry floor, and `gates_for` unions them anyway so
    the floor cannot be lost.
    """
    for node in document["nodes"]:
        gates = registry_gates(node["node_id"])
        if gates and "domain_gates" not in node:
            node["domain_gates"] = list(gates)
        blind = DIGEST_BLIND_SPOTS.get(node["node_id"])
        if blind and "digest_blind_spots" not in node:
            node["digest_blind_spots"] = list(blind)
    return document


for _document in (PARITY_PIPELINE_DOCUMENT, INTENTION_PIPELINE_DOCUMENT):
    _stamp_annotations(_document)
del _document


def intention_graph() -> dict:
    return graph_from_document(
        INTENTION_PIPELINE_DOCUMENT, INTENTION_PIPELINE_ID,
        source="factory/avatar/depgraph.py"
               "::INTENTION_PIPELINE_DOCUMENT")


def all_current_facts(graph: dict, values: dict,
                      fingerprint_before=None) -> dict:
    """A fact set in which every declared node is CURRENT.

    A control, and named as one. It is SYNTHETIC: it exists so the
    cascade can be watched from a fully-green start, which the live
    tree is not and has never been.
    """
    nodes = {}
    for node_id, node in graph["nodes"].items():
        inputs = node["identity_inputs"]
        if inputs:
            wanted = {name: values[name] for name in inputs}
            nodes[node_id] = {"exists": True,
                              "input_digest": identity_digest(wanted),
                              "recorded_inputs": dict(wanted)}
        else:
            nodes[node_id] = {
                "exists": True, "status": CURRENT,
                "why": "adapter-supplied CURRENT in the synthetic "
                       "control"}
    facts = {
        "schema": "af-pipeline-facts/1",
        "synthetic": True,
        "values": dict(values),
        "nodes": nodes,
        "external": {ref: {"status": CURRENT,
                           "why": "synthetic control: the instrument "
                                  "answered and agreed"}
                     for ref in graph["externals"]},
        "carry_forward": {},
    }
    for node_id, node in graph["nodes"].items():
        if node["carry_forward"] == MOTION_FINGERPRINT:
            facts["carry_forward"][node_id] = {
                "before": {"motion_fingerprint": fingerprint_before},
                "after": {"motion_fingerprint": fingerprint_before},
                "viewpoint_before": [0.0, 1.6, 0.1],
                "viewpoint_after": [0.0, 1.6, 0.1]}
    return facts


def proof_case(graph: dict, before_facts: dict, title: str,
               what_moved: str, values=None, carry_forward=None,
               expectation=None) -> dict:
    """One change, computed: before, after, and what moved between them.

    The `fact_set_untouched` field is not decoration. `invalidate`
    deep-copies, and this re-evaluates the ORIGINAL fact set afterwards
    to show the demonstration did not mutate the thing it measured --
    which is the whole reason this proof may run against live evidence
    at all.
    """
    before = evaluate(graph, before_facts)
    after_facts = invalidate(before_facts, values=values,
                             carry_forward=carry_forward)
    after = evaluate(graph, after_facts)
    delta = compare(before, after)
    re_evaluated = evaluate(graph, before_facts)
    return {
        "title": title,
        "what_moved": what_moved,
        "changed_values": dict(values or {}),
        "changed_carry_forward": {
            node_id: sorted(block)
            for node_id, block in (carry_forward or {}).items()},
        "expectation": expectation,
        "statuses_before": before["statuses"],
        "statuses_after": after["statuses"],
        "became_not_current": [
            {"node_id": row["node_id"], "was": row["was"],
             "now": row["now"],
             "because_ancestor": row["because"],
             "origin": row["origin"],
             "decided_by": row["decided_by"],
             "path": row["path"],
             "why": row["why"],
             "sentence": explain(after, row["node_id"])["sentence"]}
            for row in delta["changed"]],
        "became_stale": delta["became_stale"],
        "unchanged": delta["unchanged_ids"],
        "still_current_after": delta["still_current"],
        "fact_set_untouched":
            re_evaluated["statuses"] == before["statuses"],
    }


def invalidation_proof(repo_root, manifest: dict, ledger=None) -> dict:
    """The load-bearing demonstration, in two halves.

    LIVE, as the brief requires: the real fact set for every advertised
    platform, one input digest moved (the master, standing in for a
    bone), recomputed, and every node that changed recorded with the
    ancestor it names.

    CONTROL, marked synthetic: the same move on a fully-CURRENT fact
    set, because the live tree is already not-current at links 5 and 6
    and a cascade cannot be watched past a node that had already
    stopped. The control is where the carry-forward rule and the
    human-result rule are shown FIRING.
    """
    from factory.avatar import ledger as ledger_mod
    from factory.avatar import parity as parity_mod

    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    ledger = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)
    graph = parity_graph()

    live = {}
    for advertised in parity_mod.advertised_platforms(manifest):
        facts = parity_facts(repo_root, manifest, advertised, ledger)
        live[advertised] = proof_case(
            graph, facts,
            title=f"the live {advertised} fact set, one bone moved",
            what_moved=(
                "master.sha256, the promoted .blend's own digest. A "
                "bone move rewrites the master, and the master's "
                "sha256 IS the generation"),
            values={"master.sha256": MOVED_MASTER_SHA256},
            expectation=(
                "every node whose identity declares master.sha256 goes "
                "STALE, and every node downstream of one goes STALE by "
                "propagation with the moved ancestor named"))

    intention = intention_graph()
    base_values = {
        "master.sha256": "a" * 64,
        "anatomy_contract.sha256": "c1" * 32,
        "motion_contract.sha256": "c2" * 32,
        "fbx_pc.sha256": "f1" * 32,
        "fbx_android.sha256": "f2" * 32,
        "textures_pc.digest": "t1" * 32,
        "textures_android.digest": "t2" * 32,
        "unity_import_pc.sha256": "u1" * 32,
        "unity_import_android.sha256": "u2" * 32,
        "candidate_pc.receipt_sha256": "r1" * 32,
        "live_candidate_pc.receipt_sha256": "r2" * 32,
    }
    unchanged_fingerprint = "fp" * 32
    green = all_current_facts(intention, base_values,
                              unchanged_fingerprint)

    # -- the intention itself -----------------------------------------
    bone_move = proof_case(
        intention, green,
        title="the documented intention, computed",
        what_moved=("master.sha256 alone. NOTHING ELSE in the fact set "
                    "was touched: every FBX, import, bundle and "
                    "receipt still records exactly the digest it "
                    "recorded before"),
        values={"master.sha256": MOVED_MASTER_SHA256},
        carry_forward={"live_attestation_pc": {
            "after": {"motion_fingerprint": "moved!" * 8}}},
        expectation=(
            "the rig certificate, the reach certificate, both exports, "
            "both Unity imports, both builds, local physical QA, the "
            "server row and live physical QA are all not-current, from "
            "ONE moved digest"))

    texture_only = proof_case(
        intention, green,
        title="a texture swap, which articulation does not feel",
        what_moved="textures_pc.digest alone",
        values={"textures_pc.digest": "77" * 32},
        expectation=(
            "the PC import and everything under it goes STALE; the "
            "Android half and both certificates are untouched, because "
            "nothing they declare moved"))

    # -- carry-forward, with the blocker forced ------------------------
    # A fact-level change rather than a value-level one, so it is built
    # explicitly instead of through `invalidate`.
    blocked = copy.deepcopy(green)
    blocked["nodes"]["server_pc"] = {
        "exists": True, "status": UNPROVEN,
        "why": "forced UNPROVEN for the control, so the nodes under it "
               "have an ancestor that moved to carry forward over"}
    carried = evaluate(intention, blocked)
    attestation_row = carried["nodes"]["live_attestation_pc"]
    human_row = carried["nodes"]["live_human_test_pc"]
    carry_case = {
        "title": "an attestation over an unchanged fingerprint",
        "what_moved": ("server_pc forced UNPROVEN. The motion "
                       "fingerprint and the viewpoint are identical "
                       "across the change"),
        "expectation": (
            "live_attestation_pc carries forward and stays CURRENT, "
            "because fingerprint.may_carry_forward says articulation "
            "did not move. live_human_test_pc does NOT, because a "
            "human result is bound to a receipt and is strictly "
            "stricter than a fingerprint"),
        "statuses_after": carried["statuses"],
        "live_attestation_pc": attestation_row,
        "live_human_test_pc": human_row,
        "may_carry_forward_was_called": bool(
            (attestation_row.get("carry_forward") or {}).get("asked")),
        "human_result_was_never_asked": (
            (human_row.get("carry_forward") or {}).get("asked")
            is False),
        "human_test_sentence": explain(
            carried, "live_human_test_pc")["sentence"],
    }

    # -- THE RULE THAT MAY NOT BE SOFTENED ----------------------------
    # Demonstrated rather than asserted: an IDENTICAL fingerprint, and
    # the human result still does not survive a new receipt.
    new_receipt = invalidate(
        green,
        values={"live_candidate_pc.receipt_sha256": "99" * 32},
        carry_forward={"live_attestation_pc": {
            "after": {"motion_fingerprint": unchanged_fingerprint}}})
    after_receipt = evaluate(intention, new_receipt)
    human_rule = {
        "title": "a new receipt at an unchanged fingerprint",
        "what_moved": "live_candidate_pc.receipt_sha256 only",
        "rule": ("a human_test_result binds candidate_id + "
                 "receipt_sha256; a newer generation has a different "
                 "receipt and therefore does not inherit the older "
                 "PASS"),
        "fingerprint_identical": True,
        "live_human_test_pc":
            after_receipt["nodes"]["live_human_test_pc"],
        "status": after_receipt["nodes"]["live_human_test_pc"]["status"],
        "carried_forward": False,
        "sentence": explain(after_receipt,
                            "live_human_test_pc")["sentence"],
    }

    return {
        "schema": INVALIDATION_SCHEMA,
        "avatar_id": avatar_id,
        "wrote_nothing": (
            "This proof is computed on deep copies of in-memory fact "
            "dicts. No file under builds/_avatar/ and no canonical "
            "datum was written, and `fact_set_untouched` records that "
            "the original fact set still evaluates the same way "
            "afterwards."),
        "live": live,
        "control": {
            "synthetic": True,
            "bone_move": bone_move,
            "texture_only_change": texture_only,
            "attestation_carries_forward": carry_case,
        },
        "human_result_rule": human_rule,
        "graphs": {
            PARITY_PIPELINE_ID: {"order": graph["order"],
                                 "nodes": graph["nodes"]},
            INTENTION_PIPELINE_ID: {"order": intention["order"],
                                    "nodes": intention["nodes"],
                                    "externals": intention["externals"]},
        },
        "note": ("`live` is the required demonstration on the real "
                 "fact set. `control` is SYNTHETIC and marked so: the "
                 "live tree is already not-current at links 5 and 6, "
                 "so a cascade cannot be watched past them there."),
    }


def write_reports(repo_root, out_dir, manifest_path=None) -> dict:
    """Regenerate the two evidence documents from committed code.

    Deliberately a function in this module rather than a script under
    the output namespace: `builds/` is gitignored, so a generator that
    lived there would not survive the commit that ships the evidence it
    produced.
    """
    from factory.avatar import manifest as manifest_mod

    repo_root = Path(repo_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = Path(manifest_path) if manifest_path else (
        repo_root / "manifests" / "lord-zyvrax.json")
    manifest = manifest_mod.load(path, repo_root)

    written = {}
    for name, document in (
            ("parity_agreement.json", agreement(repo_root, manifest)),
            ("invalidation_proof.json",
             invalidation_proof(repo_root, manifest))):
        text = json.dumps(document, indent=2, sort_keys=True,
                          ensure_ascii=False) + "\n"
        (out_dir / name).write_text(text, encoding="utf-8",
                                    newline="\n")
        written[name] = hashlib.sha256(
            text.encode("utf-8")).hexdigest()
    return written


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m factory.avatar.depgraph",
        description="Regenerate the AF-F1 depgraph evidence documents.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args(argv)
    for name, digest in sorted(
            write_reports(args.repo_root, args.out_dir,
                          args.manifest).items()):
        print(f"{digest}  {name}")
    return 0


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
