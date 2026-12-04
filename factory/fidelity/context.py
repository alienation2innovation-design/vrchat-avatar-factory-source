"""What the mission is, what an attempt was admitted against, what it produced.

THREE OBJECTS, NOT ONE, AND THE SEPARATION IS THE DESIGN.

    MissionAuthorityContext   what the mission IS: the projected graph,
                              the rulings in force, the lineage
    PreRunContext             what ONE attempt was ADMITTED against
    PostRunReceipt            what that attempt actually PRODUCED

An earlier draft of this design used a single context digest and mixed
board-level state with worker-attempt data. That shape has a fatal
property: any of the three moving forces the other two to be rewritten,
so a running lane's admission is invalidated whenever a sibling lane
finishes, and the only remaining choices are to kill a healthy lane or
to stop checking. Separating them means the mission digest is stable
across the whole wave, an admission is a fact about one attempt, and a
receipt answers exactly one admission.

BINDING TO A STRING IS NOT BINDING. Today `dag_sha`, `mission_revision`,
`authority_event` and `lineage_id` return zero matches repository-wide,
so "this lane ran against the mission" means a sentence in a prompt.
Every record here carries a canonical digest over its own content and
`verify_digest` recomputes it, so an edited record is an error rather
than a better-looking record.

A MISSING DIGEST IS NEVER RECOMPUTED. `verify_digest` refuses a record
that arrives without one, because recomputing would MINT authority for a
record that never had any -- the same move as writing a receipt for a
run nobody witnessed.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

from factory.fidelity import dagprojection, e0quarantine, sealed
from factory.fidelity.identity import FidelityRefused

MISSION_SCHEMA = "af-mission-authority-context/1"
PRERUN_SCHEMA = "af-pre-run-context/1"
RECEIPT_SCHEMA = "af-post-run-receipt/1"

SCHEMAS = (MISSION_SCHEMA, PRERUN_SCHEMA, RECEIPT_SCHEMA)

#: The v1 lane-result vocabulary, retained EXACTLY. `af-lane-result/1`
#: declares `DELIVERED | PARTIAL | BLOCKED | REFUSED` and none of them is
#: replaced here; `QUARANTINED_UNMEASURED` is the one addition, defined
#: in `factory/fidelity/collectability.py`. `FAILED` is deliberately not
#: a member: an earlier draft invented it and silently dropped BLOCKED
#: and REFUSED, which are not the same statement as "it failed".
OUTCOMES = ("DELIVERED", "PARTIAL", "BLOCKED", "REFUSED",
            "QUARANTINED_UNMEASURED")

#: What a receipt says a collector may do with the artefacts. The values
#: themselves are owned by `collectability.py`; they are listed here so a
#: receipt cannot carry a disposition nobody defined.
DISPOSITIONS = ("ADOPTABLE", "NON_ADOPTABLE", "QUARANTINED", "UNKNOWN")


#: Sealing lives in `factory/fidelity/sealed.py` so that this module and
#: `dagprojection` -- which must VERIFY records handed to it as frontier
#: authority -- share one implementation of the number instead of closing
#: an import cycle or keeping two copies that drift.
_canonical = sealed.canonical
digest_of = sealed.digest_of
verify_digest = sealed.verify_digest
_seal = sealed.seal


def _require_utc(utc):
    if not utc or not isinstance(utc, str):
        raise FidelityRefused("a context needs a UTC timestamp; %r is not one"
                              % (utc,))
    return utc


# --- the mission -------------------------------------------------------

def mission_authority_context(*, avatar, milestone, lineage, projection,
                              ruling_digests, authority_events, utc) -> dict:
    """What the mission IS. Stable across a whole wave.

    Takes the PROJECTION, never the raw DAG. Handing the DAG itself is
    the exact mistake `factory/fidelity/dagprojection.py` exists to
    prevent -- the resulting digest would move whenever anyone edited a
    note -- so it is refused by name rather than quietly accepted.
    """
    # E0 HAS NO DURABLE APPROVAL, SO NO MISSION CONTEXT MAY BE MINTED.
    # Spec A5 required this resolver to be presented separately for
    # approval BEFORE it was implemented; it was implemented first. The
    # object built here IS the authority, so building one is the act
    # being quarantined rather than a step towards it.
    e0quarantine.guard("SPAWN",
                       "no mission authority context may be minted")
    if not isinstance(projection, dict) or \
            projection.get("schema") != dagprojection.SCHEMA:
        raise FidelityRefused(
            "a mission authority context must be built on a %s projection, "
            "not on a raw DAG document. A digest over the raw graph carries "
            "every execution-state field with it, so it moves when a sibling "
            "lane finishes and does not move when somebody edits `state`. "
            "Call dagprojection.project(dag) first." % dagprojection.SCHEMA)
    if not avatar or not milestone:
        raise FidelityRefused("a mission context needs an avatar and a "
                             "milestone; got %r and %r" % (avatar, milestone))
    return _seal({
        "schema": MISSION_SCHEMA,
        "avatar": avatar,
        "milestone": milestone,
        "lineage": lineage,
        "projection_digest": dagprojection.projection_digest(projection),
        "projection_scope": dict(projection.get("projection_scope") or {}),
        "ruling_digests": sorted(ruling_digests or []),
        "authority_events": sorted(
            (dict(e) for e in (authority_events or [])),
            key=_canonical),
        "utc": _require_utc(utc),
        "makes_no_claim_about": (
            "what any lane has done. This is the graph and the authority in "
            "force over it; execution state is measured from validated "
            "receipts, never read from the graph."),
    })


# --- one attempt's admission ------------------------------------------

def pre_run_context(*, mission, task_id, attempt_id, dependency_claims,
                    base_sha, input_artifact_hashes, owned_paths,
                    forbidden_paths, utc) -> dict:
    """What ONE attempt was admitted against, before it ran.

    Carries no result data at all. If it could, it would have to be
    rewritten when the run ended, and a rewritten admission proves
    nothing about what was admitted.
    """
    # An admission is authority to RUN, so it is minted only under a
    # resolved mission. Recording what a run DID is a different act and
    # is deliberately NOT guarded -- see post_run_receipt below.
    e0quarantine.guard("SPAWN",
                       "no pre-run admission may be minted")
    if not isinstance(mission, dict) or mission.get("schema") != MISSION_SCHEMA:
        raise FidelityRefused(
            "no resolved mission authority context; an attempt cannot be "
            "admitted against a mission nobody resolved. Expected a %s."
            % MISSION_SCHEMA)
    verify_digest(mission)
    if not task_id or not attempt_id:
        raise FidelityRefused(
            "an admission needs a task_id and an attempt_id; got %r and %r"
            % (task_id, attempt_id))

    claims = []
    for claim in (dependency_claims or []):
        if not isinstance(claim, dict) or not claim.get("task_id"):
            raise FidelityRefused("a dependency claim has no task_id: %r"
                                  % (claim,))
        if not claim.get("receipt_digest"):
            raise FidelityRefused(
                "the dependency claim on %r has no receipt digest behind it. "
                "A claim that a dependency is satisfied, with nothing behind "
                "it, is how a PARTIAL lane once closed its successors' edges."
                % claim.get("task_id"))
        claims.append({"task_id": claim["task_id"],
                       "receipt_digest": claim["receipt_digest"]})

    return _seal({
        "schema": PRERUN_SCHEMA,
        "mission_authority_digest": mission["digest"],
        "avatar": mission["avatar"],
        "milestone": mission["milestone"],
        "lineage": mission.get("lineage"),
        "task_id": task_id,
        "attempt_id": attempt_id,
        "dependency_claims": sorted(claims, key=_canonical),
        "base_sha": base_sha,
        "input_artifact_hashes": dict(input_artifact_hashes or {}),
        "owned_paths": sorted(owned_paths or []),
        "forbidden_paths": sorted(forbidden_paths or []),
        "utc": _require_utc(utc),
    })


# --- what the attempt produced ----------------------------------------

def post_run_receipt(*, pre_run, run_id, outcome, certificate_digest,
                     artifact_ids, artifact_byte_hashes,
                     artifact_disposition, utc) -> dict:
    """The whole evidence chain, bound inside ONE digest.

    certificate, admission, task, attempt, run, artefact ids, artefact
    byte hashes and disposition are all inside the digest, so none of
    them can be swapped without breaking it. That matters because
    `broker.finish` records this digest independently in the broker
    state, which is what makes replacing the receipt AND the lane result
    together still fail.
    """
    if not isinstance(pre_run, dict) or pre_run.get("schema") != PRERUN_SCHEMA:
        raise FidelityRefused(
            "a receipt must answer a %s admission; there is no such thing as "
            "a result that was never admitted" % PRERUN_SCHEMA)
    verify_digest(pre_run)
    if outcome not in OUTCOMES:
        raise FidelityRefused(
            "%r is not a lane outcome. The vocabulary is %s -- and it is "
            "closed on purpose: an earlier draft invented FAILED and "
            "silently dropped BLOCKED and REFUSED, which do not mean the "
            "same thing." % (outcome, " | ".join(OUTCOMES)))
    if artifact_disposition not in DISPOSITIONS:
        raise FidelityRefused(
            "%r is not an artefact disposition; expected one of %s"
            % (artifact_disposition, " | ".join(DISPOSITIONS)))
    if not run_id:
        raise FidelityRefused("a receipt needs a run_id")

    ids = sorted(artifact_ids or [])
    hashes = dict(artifact_byte_hashes or {})
    missing = [a for a in ids if a not in hashes]
    if missing:
        raise FidelityRefused(
            "these artefacts are declared with no byte hash beside them: %s. "
            "An artefact nobody hashed is an artefact nobody can prove was "
            "the one produced." % ", ".join(missing))
    undeclared = sorted(set(hashes) - set(ids))
    if undeclared:
        raise FidelityRefused(
            "these byte hashes name artefacts the receipt does not declare: "
            "%s. A hash for something outside the declared set is either a "
            "typo or a smuggled deliverable." % ", ".join(undeclared))

    return _seal({
        "schema": RECEIPT_SCHEMA,
        "pre_run_digest": pre_run["digest"],
        "mission_authority_digest": pre_run["mission_authority_digest"],
        "task_id": pre_run["task_id"],
        "attempt_id": pre_run["attempt_id"],
        "run_id": run_id,
        "outcome": outcome,
        "certificate_digest": certificate_digest,
        "artifact_ids": ids,
        "artifact_byte_hashes": hashes,
        "artifact_disposition": artifact_disposition,
        "utc": _require_utc(utc),
    })
