"""Emit the pipeline contracts that were living as module constants.

AF-F1 Lane D's fifth open item, verbatim:

    "contracts/pipeline/<pipeline-id>.json does not exist and only the
     Lead may create it. The brief specifies the contract path and the
     node shape, but contracts/ is forbidden to this lane and the
     directory is absent at base. Until the Lead authors it, the graphs
     live as module constants, which makes them testable but not
     operator-editable."

That is the whole reason this file exists. `factory/avatar/depgraph.py`
already carries `contract_path()` and `load_graph()` -- the loader was
built for a file nobody was allowed to write. This writes it.

THE DERIVATION IS ONE-WAY AND CHECKED, the same discipline the
technology-registry schema uses. The module constant is authoritative;
this emits the contract; `tests/unit/avatar/test_pipeline_contracts.py`
asserts the committed file loads to a graph identical to the module's.
Edit the constant without regenerating and the test names the drift.

WHAT THE FILE ADDS OVER THE CONSTANT. Each node carries `domain_gates`
-- the behavioural checks a digest cannot see -- and
`digest_blind_spots`, the prose Lane D wrote about exactly what this
engine cannot observe at that node.

BOTH ARE NOW READ BACK (lane z-domain-gates). They used to be
annotations only, and the consequence was not cosmetic: because
`graph_from_document` dropped them, `evaluate_composed` had nothing but
the global `DOMAIN_GATES` registry to consult, that registry is keyed by
bare node_id, and it knew none of the eighteen nodes of
`lord-zyvrax-limb`. All eighteen composed CURRENT with their declared
gates unmeasured. The loader now carries both keys and `gates_for`
unions the contract's declaration with the registry floor, so this
generator stamps values the loader will actually honour rather than
prose for a human to notice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.avatar import depgraph as D                   # noqa: E402

CONTRACT_DIR = REPO_ROOT / "contracts" / "pipeline"

_WHY = {
    D.PARITY_PIPELINE_ID: (
        "THE PRODUCTION PROMOTION CHAIN. This is the graph "
        "parity.chain() walks by calling six functions in order, "
        "written down as a declared dependency graph so that "
        "'a bone moved, therefore everything downstream is stale' is a "
        "COMPUTATION rather than an intention. Moving one master digest "
        "with every other value untouched leaves nothing current: all "
        "13 nodes of the live fact set go STALE and every one traces to "
        "`source`."),
    D.INTENTION_PIPELINE_ID: (
        "The bone-move cascade, as its own graph: both platforms' "
        "certificates, exports, imports and builds, plus the local "
        "human test, the server row, the live attestation and the live "
        "human test. It exists to make the invalidation proof "
        "reproducible."),
}


def annotate(document: dict) -> dict:
    """The module document plus the operator-facing annotations."""
    out = json.loads(json.dumps(document))
    out["authored_by"] = "Lead (AF-F1 integration)"
    out["generated_by"] = "tools/af/pipelinecontracts.py"
    out["why"] = _WHY.get(out["pipeline_id"], "")
    out["how_to_read_this"] = (
        "`identity_inputs` are what a DIGEST can compare: if their "
        "canonical-JSON digest moves, the node is STALE and the report "
        "names which input moved. `domain_gates` are what a digest "
        "CANNOT see -- behavioural facts an adapter must measure. A "
        "node with domain_gates may never be reported CURRENT on its "
        "digest alone: depgraph.compose_status returns UNPROVEN when a "
        "gated node has no adapter verdict, because 'nobody measured "
        "the floor' and 'the floor is fine' must not produce the same "
        "answer.")
    for node in out["nodes"]:
        # `gates_for`/`blind_spots_for` take the NODE, not a node_id.
        # The bare-id lookup is refused by the engine now, because it
        # can only ever answer from the registry -- which is exactly
        # the lookup that reported eighteen gated limb nodes as
        # ungated. Passing the node unions the registry floor with
        # whatever this node already declares, so a document that
        # states its own gates keeps them.
        gates = D.gates_for(node)
        if gates:
            node["domain_gates"] = list(gates)
        blind = D.blind_spots_for(node)
        if blind:
            node["digest_blind_spots"] = list(blind)
    return out


def render(document: dict) -> str:
    return json.dumps(annotate(document), indent=2) + "\n"


def write_all(directory: Path = CONTRACT_DIR) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for document in (D.PARITY_PIPELINE_DOCUMENT, D.INTENTION_PIPELINE_DOCUMENT):
        path = directory / f"{document['pipeline_id']}.json"
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(render(document))
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--check":
        bad = []
        for document in (D.PARITY_PIPELINE_DOCUMENT,
                         D.INTENTION_PIPELINE_DOCUMENT):
            path = CONTRACT_DIR / f"{document['pipeline_id']}.json"
            if not path.is_file():
                bad.append(f"MISSING: {path}")
            elif path.read_text(encoding="utf-8") != render(document):
                bad.append(f"DRIFTED: {path}")
        for line in bad:
            print(line)
        if not bad:
            print("CURRENT: every pipeline contract matches its module "
                  "document")
        return 1 if bad else 0
    for path in write_all():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
