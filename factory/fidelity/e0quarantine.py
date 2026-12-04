"""E0 has no durable approval, so it authorizes nothing.

Spec A5 required the E0 current-context resolver -- mission revision and
state, authority event and digest, DAG hash, active node set, avatar,
lineage, and exact source/candidate hashes -- to be "presented separately
for approval before it is implemented". It was implemented first. This
module does not undo that: the code, the commits and the evidence all
stay, because deleting them would destroy the record of what happened.
What it does is make every E0 AUTHORITY path fail closed.

EVIDENCE IS NOT AUTHORITY, AND ONLY AUTHORITY IS QUARANTINED.

Reading a `/2` document, recording what a run did, sealing the receipt
anchor as an integrity fact, and archiving evidence durably all keep
working. An earlier revision of this repair gated `_collect_evidence` and
`finish`, and that was wrong in the most damaging available way: a lane's
evidence lives in its worktree until something copies it out, and
`broker.cleanup` removes worktrees, so "refuse to collect it" and "delete
it" are the same instruction with different wording. Refusing to record
would destroy the record, which is the precise failure quarantine exists
to prevent.

So the split is between what HAPPENED and what may be USED:

    preserved   finish, receipt anchoring, collection, durable archival
    refused     SPAWN, ADOPT, MAKE_CURRENT, PROMOTE, CLOSE_DEPENDENCY,
                INTEGRATION_READY

THE OBLIGATION IS NOT READ FROM THE RESULT.

`result.json` is written by the worker, inside a worktree the worker
owns, so the `schema_version` there is a claim and not provenance. A lane
that could relabel itself `af-lane-result/1` would relabel itself out of
the quarantine and nothing would have noticed. The obligation is derived
from the COMMITTED manifest in `agents/tasks/`, which lives in the
tracked tree the worker's worktree does not own.

LEGACY COMPATIBILITY IS BOUND TO A FROZEN SET, NOT TO A VERSION STRING.

`af-task-0.1.0` is not a licence. Two hundred and thirty-nine manifests
existed at the base commit and none of them are being rewritten, so they
keep EXACTLY the behaviour they already had -- no new right is inferred
for them here. A manifest written after that commit does not get the old
behaviour by declaring the old version, because that would be a downgrade
path with extra steps.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NoReturn

from factory.fidelity.identity import FidelityRefused

#: The acts E0 may not authorize while it has no durable approval.
#: COLLECT, COMPLETE and FINISH are deliberately absent: see the module
#: docstring. They are how the record survives.
QUARANTINED_ACTS = ("SPAWN", "ADOPT", "MAKE_CURRENT", "PROMOTE",
                    "CLOSE_DEPENDENCY", "INTEGRATION_READY")

V1_RESULT = "af-lane-result/1"
V2_RESULT = "af-lane-result/2"
V1_MANIFEST = "af-task-0.1.0"
V2_MANIFEST = "af-task-0.2.0"

#: The four evidence classes. Every consumer branches on these and on
#: nothing else, so there is one place to read the rules from.
LEGACY_CUTOFF = "LEGACY_CUTOFF"
LEGACY_UNBOUND_NEW = "LEGACY_UNBOUND_NEW"
E0_QUARANTINED = "E0_QUARANTINED"
MIXED_DOWNGRADED = "MIXED_DOWNGRADED"

CLASSES = (LEGACY_CUTOFF, LEGACY_UNBOUND_NEW, E0_QUARANTINED,
           MIXED_DOWNGRADED)

CUTOFF_PATH = Path("contracts") / "legacy" / "tranche-1-cutoff.json"


def e0_authority_available() -> bool:
    """False. No parameter, no module flag, no environment read.

    A flag is a switch and a switch is a bypass: it makes the refusal
    advisory, and anything that can set it becomes an authority path of
    its own. Lifting this quarantine means editing this function and
    committing that edit under a durable ruling -- which is exactly the
    visibility A5 asked for in the first place.
    """
    return False


def refuse_e0(act: str, detail: str = "") -> NoReturn:
    """Refuse one act, and say why in terms a reader can act on."""
    raise FidelityRefused(
        "E0 cannot authorize %s: the E0 current-context resolver has no "
        "durable approval. Spec A5 requires it to be presented separately "
        "for approval before implementation; it was implemented first, so "
        "until a durable ruling exists mission_context stays UNRESOLVED and "
        "E0 authorizes none of %s. The evidence is preserved and readable; "
        "it grants nothing.%s"
        % (act, ", ".join(QUARANTINED_ACTS), (" " + detail) if detail else ""))


def guard(act: str, detail: str = "") -> None:
    """Refuse `act` unless E0 authority is available. It is not."""
    if not e0_authority_available():
        refuse_e0(act, detail)


def load_cutoff(repo_root: Any) -> dict:
    """The frozen set of tasks that existed at the base commit.

    Refuses when absent rather than returning an empty mapping: an empty
    cutoff and a missing cutoff differ at exactly the moment it matters,
    and reading a missing file as "no task is legacy" would silently
    revoke compatibility from every historical lane.
    """
    path = Path(repo_root) / CUTOFF_PATH
    if not path.is_file():
        raise FidelityRefused(
            "no legacy cutoff at %s. Legacy compatibility is bound to the "
            "exact set of tasks that existed at the base commit; without "
            "that set, every new lane could claim to be historical simply "
            "by declaring the old schema version." % path)
    return json.loads(path.read_text(encoding="utf-8")).get("tasks") or {}


def manifest_version(repo_root: Any, task_id: Any) -> str:
    """This lane's task schema, from the COMMITTED manifest.

    Never from the worker's result. See the module docstring: the result
    is a claim, and a claim cannot decide which rules apply to it.
    """
    path = Path(repo_root) / "agents" / "tasks" / ("%s.json" % task_id)
    if not path.is_file():
        raise FidelityRefused(
            "no committed manifest for %r at %s, so this lane's E0 "
            "obligation cannot be derived from anything a worker does not "
            "control" % (task_id, path))
    declared = json.loads(
        path.read_text(encoding="utf-8")).get("schema_version")
    if declared not in (V1_MANIFEST, V2_MANIFEST):
        raise FidelityRefused(
            "the manifest for %r declares schema_version %r, which is not a "
            "known task schema (%s or %s). Refusing rather than guessing: a "
            "guess here decides whether the quarantine applies."
            % (task_id, declared, V1_MANIFEST, V2_MANIFEST))
    return declared


def classify(repo_root: Any, task_id: Any, lane_result: Any) -> str:
    """This lane's evidence class, derived from admitted provenance.

    A disagreement between the committed manifest and the result's own
    claim is MIXED_DOWNGRADED: it is either a relabelled result or a lane
    running against the wrong manifest, and both are worse than a plain
    refusal, so neither is resolved in favour of the lane.
    """
    manifest = manifest_version(repo_root, task_id)
    claimed = (lane_result or {}).get("schema_version")
    if manifest == V2_MANIFEST:
        if claimed is not None and claimed != V2_RESULT:
            return MIXED_DOWNGRADED
        return E0_QUARANTINED
    if claimed is not None and claimed != V1_RESULT:
        return MIXED_DOWNGRADED
    return (LEGACY_CUTOFF if str(task_id) in load_cutoff(repo_root)
            else LEGACY_UNBOUND_NEW)
