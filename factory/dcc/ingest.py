"""Host-side ingest authorization, and the evaluation boundary.

A SEALED RETURN IS A RECORD, AND RECORDS ARE NOT LIVE STATE. `return.json`
says an operator did the work, names its parent exchange by digest, and
binds every returned byte. It says NOTHING about whether the mission it
was made for is still the live one, whether the candidate it branched
from is still the parent, or whether the tool that produced it is
cleared today. Those are derivations, and this module is where the
receipt is JOINED against them instead of being read as the answer.

WHERE EACH FACT COMES FROM, and why not from the return:

  * mission, lineage, operation, parent candidate -- from the VERIFIED
    EXCHANGE. The return carries none of these on purpose. A return
    that could state its own mission would be re-parenting itself, and
    re-parenting is the failure `attempts.seal_return` already refuses
    one level down.
  * the capability -- from the ATTEMPT the Lead opened. The operator
    does not get to name the tool their own output is checked against.
  * the use scope -- from the PROBE, which reads the pin file and the
    technology registry. A return declaring `CANONICAL_COMMERCIAL`
    would be granting itself the right to sell what came out.

WHAT AN ABSENT PRODUCER MEANS. `UNMEASURED`, and `UNMEASURED` refuses.
There is no path on which a missing mission producer, a missing probe
or an absent ownership declaration is read as clearance -- the whole
`record_not_live` category exists because absences were being read as
answers in the permissive direction.

THE PRODUCTION ENTRY POINT FAILS CLOSED. `authorize_ingest` takes an
explicit `LiveState` so the joins can be tested; `live_state_from_repository`
is the only producer that derives one from this repository, and today it
reports `mission_authority` straight off `factory.components.mission`,
which the plan loader pins at `UNRESOLVED`. `authorize_production_ingest`
takes no `LiveState` parameter at all, so there is no seam through which
a caller hands it a RESOLVED one.

Nothing here imports `bpy`, opens a `.blend`, or launches Blender.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from factory.dcc.attempts import RETURN_MANIFEST, read_attempt, verify_return
from factory.dcc.exchange import sha256_file, verify_exchange
from factory.dcc.model import Artifact, DccContractError, ToolState

#: The honest answer when no producer exists. Never a synonym for "fine".
UNMEASURED = "UNMEASURED"

RESOLVED = "RESOLVED"
UNRESOLVED = "UNRESOLVED"

EVALUATION_ONLY = "EVALUATION_ONLY"

#: What an EVALUATION_ONLY authorization may never reach. These are the
#: three Gary named, and they are carried on the authorization rather
#: than written in a report, so a downstream stage reads the boundary
#: off the object it was handed.
FORBIDDEN_DOWNSTREAM = ("unity", "publish", "human_test")


class IngestRefused(DccContractError):
    """Every reason this return may not enter, reported at once.

    All of them, not the first: a caller fixing one wall at a time
    never learns how many walls there are.
    """

    def __init__(self, refusals: Sequence[str]):
        self.refusals = tuple(str(reason) for reason in refusals)
        super().__init__("; ".join(self.refusals))


@dataclass(frozen=True)
class LiveState:
    """Current truth, DERIVED. Never lifted off a record.

    `derived_from` is required and non-empty by construction discipline:
    a LiveState that cannot say where it came from is the thing this
    module exists to refuse, and an empty one is caught by the
    repository producer's own test.
    """

    mission_id: str | None
    lineage_id: str | None
    parent_candidate_sha256: str | None
    active_operation_ids: frozenset
    mission_authority: str
    probe: Callable | None
    derived_from: tuple


@dataclass(frozen=True)
class IngestAuthorization:
    """Permission to import ONE return, with its boundary attached."""

    operation_id: str
    attempt_id: str
    return_sha256: str
    source_candidate_sha256: str
    topology_mode: str
    use_scope: str
    technology_id: str
    forbidden_downstream: tuple
    expected_artifacts: tuple
    surface_owners: tuple

    def as_evaluation_only(self, *, forbids: tuple):
        return replace(self, use_scope=EVALUATION_ONLY,
                       forbidden_downstream=tuple(forbids))


# ---------------------------------------------------------------- checks
#
# Each returns `(ok, why)`. None of them raises, because the caller
# collects every reason before refusing.

def same(label: str, actual, expected):
    """Equality, with an absent expectation reported as UNMEASURED."""
    if expected is None:
        return False, (
            f"{label} is {UNMEASURED}: no live producer supplied one, and "
            f"an absent derivation is refused rather than matched")
    ok = actual == expected
    return ok, "" if ok else (
        f"{label} mismatch: return {actual!r}, live {expected!r}")


def operation_is_live(operation_id: str, live_state: LiveState):
    ok = operation_id in live_state.active_operation_ids
    return ok, "" if ok else (
        f"operation is not live: {operation_id!r} is not among "
        f"{sorted(live_state.active_operation_ids) or f'({UNMEASURED})'}")


def authority_is_resolved(live_state: LiveState):
    """Gary's constraint, as a check rather than a promise."""
    authority = live_state.mission_authority
    ok = authority == RESOLVED
    return ok, "" if ok else (
        f"mission authority is {authority}; production ingest fails "
        f"closed while it is not {RESOLVED}, because an unresolved "
        f"scheduler authority means nothing can say which operation "
        f"this repository is currently executing")


def technology_is_ready(capability: str, live_state: LiveState):
    """Observe the tool. A missing probe is UNMEASURED, never READY."""
    if live_state.probe is None:
        return False, (
            f"the readiness of {capability!r} is {UNMEASURED}: no probe "
            f"was supplied, and a tool nobody looked at is refused")
    observed = live_state.probe(capability)
    ok = observed.state is ToolState.READY or (
        getattr(observed.state, "value", observed.state) ==
        ToolState.READY.value)
    if ok:
        return True, ""
    reasons = "; ".join(observed.reasons) or "no reason recorded"
    return False, (
        f"{capability} is {getattr(observed.state, 'value', observed.state)}"
        f", not READY: {reasons}")


def ownership_is_unique(owners):
    """Exactly one owner per visible feature.

    Gary's correction, and the reason this is a NAME check rather than a
    component count: one avatar instance does not require one connected
    mesh component. A blade, a rim and a bead chain are three objects
    and one ear. Two objects both called `cuff_l` are one feature with
    two owners, which is how a forearm acquires a second cuff band.
    """
    if owners is None:
        return False, (
            f"surface ownership is {UNMEASURED}: the return declares no "
            f"`surface_owners`, and an absent declaration is refused "
            f"rather than read as 'nothing is duplicated'")
    names = list(owners)
    if not names:
        return False, (
            f"surface ownership is {UNMEASURED}: `surface_owners` is "
            f"empty, and a return that owns nothing delivers nothing")
    duplicates = sorted({n for n in names if names.count(n) != 1})
    return (not duplicates), "" if not duplicates else (
        f"every surface requires exactly one owner: {duplicates}")


# ----------------------------------------------------------- the join

def _attempt_beside(repo_root: Path, return_path: Path):
    """The attempt this return was sealed into. Its sibling, always."""
    try:
        return read_attempt(repo_root, return_path.parent)
    except (OSError, ValueError, KeyError) as exc:
        raise IngestRefused([
            f"no attempt record sits beside this return at "
            f"{return_path.parent}; a return whose attempt cannot be read "
            f"names no capability and no exchange ({type(exc).__name__})"
        ]) from None


def authorize_ingest(repo_root, return_path, live_state: LiveState
                     ) -> IngestAuthorization:
    """Join one verified return against live state, or refuse.

    The bytes are re-read first -- both the return's and the exchange's
    -- because a stored digest is a claim and only the files say what
    they are.
    """
    root = Path(repo_root).resolve()
    path = Path(return_path).resolve()
    returned = verify_return(root, path)

    attempt = _attempt_beside(root, path)
    if returned["exchange_sha256"] != attempt.exchange_sha256:
        raise IngestRefused([
            f"this return names exchange {returned['exchange_sha256']} and "
            f"its attempt was opened against {attempt.exchange_sha256}"])

    exchange = verify_exchange(root, root / attempt.exchange_path)

    checks = (
        same("mission", exchange["mission_id"], live_state.mission_id),
        same("lineage", exchange["lineage_id"], live_state.lineage_id),
        same("parent", exchange["parent_candidate_sha256"],
             live_state.parent_candidate_sha256),
        operation_is_live(exchange["operation_id"], live_state),
        authority_is_resolved(live_state),
        technology_is_ready(attempt.capability, live_state),
        ownership_is_unique(returned.get("surface_owners")),
    )
    refusals = [reason for ok, reason in checks if not ok]
    if refusals:
        raise IngestRefused(refusals)

    observed = live_state.probe(attempt.capability)
    authorization = IngestAuthorization(
        operation_id=exchange["operation_id"],
        attempt_id=returned["attempt_id"],
        return_sha256=sha256_file(path),
        source_candidate_sha256=exchange["parent_candidate_sha256"],
        topology_mode=returned["topology_mode"],
        use_scope=observed.use_scope,
        technology_id=observed.technology_id,
        forbidden_downstream=(),
        expected_artifacts=tuple(
            Artifact(**row) for row in returned["artifacts"]),
        surface_owners=tuple(returned["surface_owners"]),
    )
    if observed.use_scope == EVALUATION_ONLY:
        authorization = authorization.as_evaluation_only(
            forbids=FORBIDDEN_DOWNSTREAM)
    return authorization


# ------------------------------------------------- the only live producer

def _repository_probe(repo_root: Path):
    """A read-only probe bound to this repository's pins.

    It starts nothing: `probe_one` is called without a version runner,
    so its best possible answer is INSTALLED_UNVERIFIED. First launch is
    where an installer asks to accept terms or sign in, and a probe does
    not buy that on anyone's behalf.
    """
    from factory.dcc import capabilities

    def probe(capability: str):
        pins = capabilities.load_pins()
        pin = pins.get(capability)
        if pin is None:
            raise IngestRefused([
                f"capability {capability!r} is not pinned in "
                f"{capabilities.DEFAULT_CONFIG_PATH}; an unpinned tool is "
                f"refused, never skipped"])
        return capabilities.probe_one(pin)

    return probe


def live_state_from_repository(repo_root) -> LiveState:
    """Derive current truth from this repository. The ONLY producer.

    Three of the five facts have no live producer today and are reported
    as `UNMEASURED` rather than filled in: there is no mission-side
    statement of which DCC operations are open, and no live parent
    candidate for the pilot. Writing plausible values here is exactly
    the trap -- a guess in a producer is indistinguishable from a
    measurement once something downstream reads it.
    """
    from factory.components import mission

    root = Path(repo_root).resolve()
    derived_from = []

    plan_path = root.joinpath(*mission.PLAN_PATH.parts)
    try:
        plan = mission.load_direct_plan(plan_path, repo_root=root)
        authority = plan.scheduler_authority
        mission_id = plan.milestone
        lineage_id = plan.lineage_id
        derived_from.append(
            f"{mission.PLAN_PATH} -> scheduler_authority={authority}")
    except (mission.DirectMissionError, OSError) as exc:
        authority, mission_id, lineage_id = UNMEASURED, None, None
        derived_from.append(
            f"{mission.PLAN_PATH} could not be loaded ({exc}); authority "
            f"is {UNMEASURED}")

    derived_from.append(
        f"active DCC operations are {UNMEASURED}: no mission-side "
        f"producer enumerates open external-authoring operations")
    derived_from.append(
        f"parent candidate is {UNMEASURED}: the pilot has no promoted "
        f"parent, and a candidate id is not a digest")

    return LiveState(
        mission_id=mission_id,
        lineage_id=lineage_id,
        parent_candidate_sha256=None,
        active_operation_ids=frozenset(),
        mission_authority=authority,
        probe=_repository_probe(root),
        derived_from=tuple(derived_from),
    )


def authorize_production_ingest(repo_root, return_path
                                ) -> IngestAuthorization:
    """The production path. It takes no LiveState, and it fails closed.

    While `factory.components.mission` pins `SCHEDULER_AUTHORITY` at
    `UNRESOLVED`, this function cannot return an authorization at all.
    That is the intended behaviour and not a defect to work around: the
    evaluation loop runs through `authorize_ingest` with a LiveState a
    caller built and can be held to, and nothing reaches production
    until the authority is actually resolved.
    """
    return authorize_ingest(repo_root, return_path,
                            live_state_from_repository(repo_root))


__all__ = [
    "FORBIDDEN_DOWNSTREAM", "IngestAuthorization", "IngestRefused",
    "LiveState", "RESOLVED", "RETURN_MANIFEST", "UNMEASURED", "UNRESOLVED",
    "authority_is_resolved", "authorize_ingest",
    "authorize_production_ingest", "live_state_from_repository",
    "operation_is_live", "ownership_is_unique", "same",
    "technology_is_ready",
]
