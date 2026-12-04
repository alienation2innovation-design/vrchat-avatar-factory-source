"""Preserving evidence and adopting a candidate are different acts.

THE MISTAKE THIS MODULE WAS BUILT TO CORRECT WAS MINE. A draft of this
design made `QUARANTINED_UNMEASURED` non-collectable -- and that would
have destroyed the only record of what happened, because `broker.cleanup`
removes worktrees and a lane's evidence lives inside one until something
copies it out. Quarantine exists to KEEP evidence. What it may never do
is let that evidence be mistaken for a deliverable.

So the outcome is:

    terminal
    durably COLLECTABLE into its quarantine namespace
    NON-delivered, NON-adoptable, NON-current
    NON-integration-ready, and it cannot close a dependency

and the API is deliberately TWO functions rather than one, because those
are two different questions asked by different callers:

    validate_evidence_binding(...)   is this evidence intact and whose is
                                     it? Asked by EVERY collection route,
                                     for EVERY terminal outcome, including
                                     quarantine.

    assert_adoptable(...)            may this be used as a deliverable?
                                     Asked only where something is about
                                     to be adopted, made current, called
                                     integration-ready, or used to close
                                     a dependency edge.

One function would have forced every collector to choose between
refusing quarantine (losing the evidence) and admitting it (losing the
distinction). Two functions let a collector preserve what it must not
adopt.

THE CHAIN IS ANCHORED IN THREE PLACES, and that is what makes tampering
detectable rather than merely inconvenient. A certificate digests to a
number. The receipt names that number and its own digest covers it. The
lane result names the receipt digest. And `broker.finish` writes the
expected receipt digest into `<output_namespace>/task.state.json`
INDEPENDENTLY of both. Swap the receipt and the lane result together --
an attacker's obvious move -- and the broker-state anchor still
disagrees.

A MISSING ANCHOR IS TAMPERING, NOT A MISMATCH. If the expected digest is
absent the answer is not "then anything matches"; it is that the record
which was supposed to pin this one is gone.

THE ANCHOR IS SEALED ONCE, BY FINISH, AND NEVER BY THE RECEIPT ITSELF.
`seal_receipt_anchor` writes it if the state carries none, is idempotent
if the state carries the same one, and REFUSES if the state carries a
different one. Handing a receipt's own digest back as its alleged
pre-existing anchor is circular and proves nothing, which is what an
earlier version of the tests did.

AND THE CERTIFICATE IS READ, NOT MERELY HASHED. An earlier version of
this module verified a certificate's self-digest and stopped, so a
document whose verdict read `UNMEASURED` came back adoptable, current,
integration-ready and dependency-closing -- and so did the literal
object `{"literally": "anything"}` once it had been hashed. A digest
answers "was this edited?"; `factory/fidelity/certificate.py` answers
"what does it say?", and BOTH have to be asked.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from factory.fidelity import certificate as _certificate
from factory.fidelity import e0quarantine as _e0q
from factory.fidelity import context as _context
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

V1_SCHEMA_VERSION = "af-lane-result/1"
V2_SCHEMA_VERSION = "af-lane-result/2"

QUARANTINED = "QUARANTINED_UNMEASURED"

#: v1's four, retained exactly, plus the one addition. `FAILED` is not
#: here and must not be added to this tuple: BLOCKED means somebody else
#: has to move first and REFUSED means the lane declined on principle,
#: and neither is "it failed".
OUTCOMES = ("DELIVERED", "PARTIAL", "BLOCKED", "REFUSED", QUARANTINED)

V1_OUTCOMES = ("DELIVERED", "PARTIAL", "BLOCKED", "REFUSED")

#: Which receipt disposition each outcome is allowed to carry. A receipt
#: whose outcome and disposition disagree is refused rather than resolved
#: in either direction, because whichever one you believe you are
#: guessing.
_EXPECTED_DISPOSITION = {
    "DELIVERED": "ADOPTABLE",
    "PARTIAL": "NON_ADOPTABLE",
    "BLOCKED": "NON_ADOPTABLE",
    "REFUSED": "NON_ADOPTABLE",
    QUARANTINED: "QUARANTINED",
}

#: Set once, here, so no route re-derives it and gets it subtly different.
#: Only DELIVERED is adoptable. PARTIAL is deliberately NOT: a PARTIAL
#: lane once satisfied its successors' dependency edges in this
#: repository, and adjudicating a partial is a Lead decision with its own
#: record, not a property of the result document.
_RIGHTS = {
    "DELIVERED": dict(adoptable=True, current=True, integration_ready=True,
                      closes_dependency=True),
    "PARTIAL": dict(adoptable=False, current=False, integration_ready=False,
                    closes_dependency=False),
    "BLOCKED": dict(adoptable=False, current=False, integration_ready=False,
                    closes_dependency=False),
    "REFUSED": dict(adoptable=False, current=False, integration_ready=False,
                    closes_dependency=False),
    QUARANTINED: dict(adoptable=False, current=False, integration_ready=False,
                      closes_dependency=False),
}


#: Every right withheld. Used for E0_QUARANTINED, LEGACY_UNBOUND_NEW
#: and UNCLASSIFIED alike: none of the three has an approved authority
#: behind it, and the reasons differ while the answer does not.
_NO_RIGHTS = dict(adoptable=False, current=False, integration_ready=False,
                  closes_dependency=False)

#: No repository was supplied, so the committed manifest could not be
#: located and the obligation could not be derived. Not an error -- the
#: integrity answer is still real and still useful -- but not a licence
#: either: an unclassified right is not a granted one.
UNCLASSIFIED = "UNCLASSIFIED"


@dataclass(frozen=True)
class Disposition:
    """What one terminal result may and may not be used for.

    `collectable` is True for every terminal outcome without exception.
    It is a field rather than a constant so a reader of a stored
    disposition can see the answer rather than having to know it.
    """

    outcome: str
    task_id: str
    attempt_id: str
    run_id: str
    receipt_digest: str
    collectable: bool
    #: THREE FACTS, KEPT APART. A single "is this good?" boolean cannot
    #: say that a chain verified perfectly AND that nothing may be done
    #: with it, so a reader gets one answer and infers the other. The E0
    #: chains here are intact and authorise nothing.
    integrity_valid: bool
    mission_context: str
    evidence_class: str
    adoptable: bool
    current: bool
    integration_ready: bool
    closes_dependency: bool
    evidence_chain: str
    bound: bool
    why: str = ""
    quarantine_namespace: str | None = field(default=None)

    def to_dict(self) -> dict:
        return {
            "schema": "af-lane-disposition/1",
            "outcome": self.outcome,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "run_id": self.run_id,
            "receipt_digest": self.receipt_digest,
            "collectable": self.collectable,
            "integrity_valid": self.integrity_valid,
            "mission_context": self.mission_context,
            "evidence_class": self.evidence_class,
            "adoptable": self.adoptable,
            "current": self.current,
            "integration_ready": self.integration_ready,
            "closes_dependency": self.closes_dependency,
            "evidence_chain": self.evidence_chain,
            "bound": self.bound,
            "why": self.why,
            "quarantine_namespace": self.quarantine_namespace,
        }


#: The agent namespaces this repository actually uses. `builds/_review/`
#: is as real as `builds/_agents/`: `tools/af/manifest.py` declares both
#: (`AGENT_NAMESPACE_ROOT`, `REVIEW_NAMESPACE_ROOT`), and a qa-auditor or
#: render-review lane lives in the second one.
NAMESPACE_ROOTS = ("builds/_agents/", "builds/_review/")

RECEIPT_ANCHOR_KEY = "expected_receipt_digest"


def require_output_namespace(manifest) -> str:
    """The lane's own namespace, from its manifest. Never hard-coded.

    An earlier version of this module built `builds/_agents/<task>/` out
    of the task id, which cannot express a `builds/_review/` lane at all
    -- so a review lane's evidence would have been written into a
    namespace it does not own, outside every guard-write and cleanup rule
    that protects it. That is how evidence ends up somewhere nothing
    looks after.
    """
    if not isinstance(manifest, dict):
        raise FidelityRefused(
            "a durable path is derived from a validated task manifest, not "
            "from %r" % type(manifest).__name__)
    namespace = manifest.get("output_namespace")
    if not namespace:
        raise FidelityRefused(
            "this manifest declares no output_namespace, so there is nowhere "
            "this lane is entitled to write. Refusing rather than picking a "
            "path: a guessed namespace is a path nothing protects.")
    namespace = str(namespace).replace("\\", "/").rstrip("/") + "/"
    if not any(namespace.startswith(root) for root in NAMESPACE_ROOTS):
        raise FidelityRefused(
            "%r is not inside an agent namespace (%s). Durable evidence "
            "written outside one is outside every ownership, guard-write and "
            "cleanup rule the broker enforces."
            % (namespace, ", ".join(NAMESPACE_ROOTS)))
    return namespace


def quarantine_namespace(manifest, run_id: str) -> str:
    """Inside the lane's OWN namespace, so broker rules still apply."""
    if not run_id:
        raise FidelityRefused("a quarantine namespace needs a run_id")
    return "%squarantine/%s/" % (require_output_namespace(manifest), run_id)


def receipts_namespace(manifest, run_id: str) -> str:
    if not run_id:
        raise FidelityRefused("a receipt namespace needs a run_id")
    return "%sreceipts/%s/" % (require_output_namespace(manifest), run_id)


# --- the receipt anchor's lifecycle -----------------------------------

def seal_receipt_anchor(state, receipt_digest: str) -> dict:
    """FIRST SEAL WINS. Idempotent on a repeat; refuses on a change.

    Returns a NEW state mapping. Sealing must not mutate the caller's
    state in place: a broker that had not yet decided to write would
    already have written.
    """
    if not isinstance(state, dict):
        raise FidelityRefused("broker state is an object, not %r"
                              % type(state).__name__)
    if not receipt_digest:
        raise FidelityRefused(
            "there is no receipt digest to seal; an empty anchor is an "
            "anchor that matches whatever arrives next")
    existing = state.get(RECEIPT_ANCHOR_KEY)
    if existing and existing != receipt_digest:
        raise FidelityRefused(
            "the receipt anchor for this run is already sealed to %s and "
            "cannot be resealed to %s. Once finish has recorded which "
            "receipt a run produced, a later write cannot change the answer "
            "-- that independence is the entire reason the anchor exists."
            % (existing, receipt_digest))
    return dict(state, **{RECEIPT_ANCHOR_KEY: receipt_digest})


def read_receipt_anchor(state):
    """The sealed anchor, or None. None is 'never sealed', not 'anything'."""
    if not isinstance(state, dict):
        return None
    return state.get(RECEIPT_ANCHOR_KEY) or None


# --- the shared validator ---------------------------------------------

def validate_evidence_binding(certificate, receipt, lane_result,
                              expected_receipt_digest,
                              manifest=None, repo_root=None) -> Disposition:
    """Verify the COMPLETE chain, for EVERY terminal outcome.

    Called by every collection route, quarantine included. It answers
    "is this evidence intact and whose is it?" and NOT "may this be
    adopted?" -- that second question is `assert_adoptable`, and keeping
    them apart is what lets a collector preserve what it must not adopt.
    """
    if not isinstance(receipt, dict) or \
            receipt.get("schema") != _context.RECEIPT_SCHEMA:
        raise FidelityRefused(
            "no %s receipt to validate. A result with no receipt behind it "
            "is a claim, and this repository has already shipped a receipt "
            "that certified a run nobody witnessed."
            % _context.RECEIPT_SCHEMA)
    _context.verify_digest(receipt)

    # 1. the independent broker-state anchor
    if not expected_receipt_digest:
        raise FidelityRefused(
            "TAMPERING: there is no expected receipt digest to check this "
            "against. The broker records one at finish, independently of the "
            "receipt and of the lane result, precisely so that replacing "
            "both together still fails. Its absence is not 'then anything "
            "matches' -- it means the record that was supposed to pin this "
            "one is gone.")
    if receipt["digest"] != expected_receipt_digest:
        raise FidelityRefused(
            "TAMPERING: the receipt digests to %s but the broker state "
            "expects %s. Either this is not the receipt that run produced, "
            "or it was edited after finish."
            % (receipt["digest"], expected_receipt_digest))

    # 2. the certificate the receipt names
    claimed_certificate = receipt.get("certificate_digest")
    if certificate is None:
        if claimed_certificate:
            raise FidelityRefused(
                "TAMPERING: the receipt names certificate %s but no "
                "certificate was supplied. A named certificate that nobody "
                "produced is worse than none, because the name reads as "
                "evidence." % claimed_certificate)
        if receipt["artifact_disposition"] == "ADOPTABLE":
            raise FidelityRefused(
                "this receipt claims disposition ADOPTABLE with no "
                "certificate behind it at all. That is the same "
                "contradiction as a receipt whose certificate denies the "
                "right, one step further along: there is nothing to deny it "
                "with. A lane that produced artefacts it could not measure "
                "files %s, which is terminal, durably collectable, and "
                "adoptable by nobody -- that outcome exists so this case has "
                "an honest filing rather than a quiet one." % QUARANTINED)
        certificate_state = "NO_CERTIFICATE"
    else:
        # TWO QUESTIONS, BOTH ASKED. `validate_certificate` dispatches on
        # the declared schema, checks the verdict vocabulary, the
        # refusals list, the scope and the subject, and only then
        # verifies the digest. An earlier version asked the second
        # question alone, which is how `{"literally": "anything"}` and an
        # `UNMEASURED` verdict both passed a branch named "verified".
        _certificate.validate_certificate(certificate)
        actual = sealed.digest_of(certificate)
        if actual != claimed_certificate:
            raise FidelityRefused(
                "TAMPERING: the certificate digests to %s and the receipt "
                "names %s. The receipt is answering a different certificate."
                % (actual, claimed_certificate))
        # AND the certificate has to authorise what the receipt claims.
        # A DELIVERED/ADOPTABLE receipt whose certificate says UNMEASURED
        # is a contradiction, not a close call, and believing the receipt
        # is believing the party with the motive.
        if not _certificate.authorizes(certificate,
                                       receipt["artifact_disposition"]):
            raise FidelityRefused(
                "the certificate does not authorise disposition %r: %s. A "
                "receipt asserting a right its own evidence denies is "
                "refused rather than downgraded, because a downgrade would "
                "leave the false claim on the record."
                % (receipt["artifact_disposition"],
                   _certificate.why_not(certificate,
                                        receipt["artifact_disposition"])))
        certificate_state = ("CERTIFICATE_SUPPORTS"
                             if _certificate.supports_adoption(certificate)
                             else "CERTIFICATE_VERIFIED")

    # 3. the lane result
    if not isinstance(lane_result, dict):
        raise FidelityRefused("no lane result to validate")
    version = lane_result.get("schema_version")
    if version == V2_SCHEMA_VERSION:
        bound = True
        declared = lane_result.get("receipt_digest")
        if not declared:
            raise FidelityRefused(
                "a %s result must name its receipt_digest; the field is "
                "required precisely so the chain cannot be broken by "
                "omission" % V2_SCHEMA_VERSION)
        if declared != receipt["digest"]:
            raise FidelityRefused(
                "TAMPERING: the lane result names receipt %s and the receipt "
                "digests to %s" % (declared, receipt["digest"]))
    elif version == V1_SCHEMA_VERSION:
        bound = False
        if receipt["outcome"] == QUARANTINED:
            raise FidelityRefused(
                "a %s result cannot represent %s: v1's outcome vocabulary is "
                "%s and has no word for it. An E0 run may not be recorded in "
                "a schema that cannot say what happened, so this refuses "
                "rather than degrading the outcome to the nearest v1 value."
                % (V1_SCHEMA_VERSION, QUARANTINED, " | ".join(V1_OUTCOMES)))
    else:
        raise FidelityRefused(
            "unknown lane-result schema_version %r; expected %s or %s"
            % (version, V1_SCHEMA_VERSION, V2_SCHEMA_VERSION))

    outcome = receipt["outcome"]
    if lane_result.get("outcome") != outcome:
        raise FidelityRefused(
            "TAMPERING: the receipt says the outcome was %r and the lane "
            "result says %r. They describe the same run."
            % (outcome, lane_result.get("outcome")))
    if lane_result.get("task_id") != receipt["task_id"]:
        raise FidelityRefused(
            "TAMPERING: the lane result is filed under %r and the receipt "
            "under %r" % (lane_result.get("task_id"), receipt["task_id"]))

    if manifest is not None:
        declared_task = manifest.get("task_id")
        if declared_task and declared_task != receipt["task_id"]:
            raise FidelityRefused(
                "TAMPERING: the manifest is for task %r and the receipt is "
                "for %r" % (declared_task, receipt["task_id"]))

    expected_disposition = _EXPECTED_DISPOSITION[outcome]
    if receipt["artifact_disposition"] != expected_disposition:
        raise FidelityRefused(
            "the receipt's outcome %r requires disposition %r and it carries "
            "%r. This refuses rather than resolving in either direction, "
            "because whichever one you believe you are guessing."
            % (outcome, expected_disposition,
               receipt["artifact_disposition"]))

    # Two independent facts, kept independent. An earlier draft collapsed
    # them into one string and a v1 result with a verified certificate
    # reported LEGACY_UNBOUND -- losing the certificate fact entirely.
    chain = "%s/%s" % (certificate_state,
                       "BOUND" if bound else "LEGACY_UNBOUND")

    # ---- WHOSE RULES GOVERN THIS LANE ------------------------------
    #
    # Derived from the COMMITTED manifest, never from `lane_result`. The
    # result is written by the worker inside a worktree the worker owns,
    # so a lane able to relabel itself would relabel itself out of the
    # quarantine and nothing would notice.
    if repo_root is None:
        evidence_class = UNCLASSIFIED
    else:
        evidence_class = _e0q.classify(
            repo_root, (manifest or {}).get("task_id") or receipt["task_id"],
            lane_result)
        if evidence_class == _e0q.MIXED_DOWNGRADED:
            raise FidelityRefused(
                "MIXED_DOWNGRADED: the committed manifest and the lane "
                "result disagree about which schema governs %r. That is "
                "either a relabelled result or a lane running against the "
                "wrong manifest, and both are worse than a refusal -- so "
                "this refuses rather than resolving it in the lane's "
                "favour." % receipt["task_id"])

    rights = dict(_RIGHTS[outcome])
    if evidence_class != _e0q.LEGACY_CUTOFF:
        # E0_QUARANTINED, LEGACY_UNBOUND_NEW and UNCLASSIFIED all land
        # here. The reasons differ; the answer does not, because none of
        # them has an approved authority behind it. LEGACY_CUTOFF is the
        # sole exception and it gains nothing -- it KEEPS what it had,
        # because 239 manifests predate this repair and breaking them
        # would turn a quarantine into a migration.
        rights = dict(_NO_RIGHTS)
    if outcome == "DELIVERED" and certificate_state != "CERTIFICATE_SUPPORTS":
        rights.update(adoptable=False, current=False, integration_ready=False,
                      closes_dependency=False)
        why = ("DELIVERED, but nothing behind it supports adoption "
               "(certificate state %s). UNMEASURED IS NEVER PASS -- "
               "`tools/lb_retopo.py` states that rule and "
               "`tools/lb_deliver.py` did not inherit it, which is how a "
               "delivery record whose entire quality block was null went "
               "out as a delivery. Preserved, not adopted."
               % certificate_state)
    elif outcome == QUARANTINED:
        why = ("quarantined: terminal, durably collectable, and adoptable by "
               "nobody. Preserving the evidence is the whole point; using it "
               "is the thing that is refused.")
    else:
        why = "outcome %s under %s" % (outcome, chain)

    return Disposition(
        outcome=outcome,
        task_id=receipt["task_id"],
        attempt_id=receipt["attempt_id"],
        run_id=receipt["run_id"],
        receipt_digest=receipt["digest"],
        collectable=True,
        integrity_valid=True,
        mission_context="UNRESOLVED",
        evidence_class=evidence_class,
        evidence_chain=chain,
        bound=bound,
        why=why,
        quarantine_namespace=(
            quarantine_namespace(manifest, receipt["run_id"])
            if outcome == QUARANTINED and manifest is not None else None),
        **rights)


# --- the adoption gate -------------------------------------------------

def _refuse_if_unauthorised(disposition, act: str) -> None:
    """Refuse on the CLASS, before anything looks at the rights.

    Setting the rights to False alone would make each gate emit its
    ordinary "outcome DELIVERED is not adoptable" message -- which does
    not mention E0, is confusing where the outcome is genuinely fine,
    and sends the reader to repair the wrong thing.
    """
    if disposition.evidence_class == UNCLASSIFIED:
        raise FidelityRefused(
            "the disposition for %r could not be classified: no repository "
            "was supplied to validate_evidence_binding, so its committed "
            "manifest could not be located and the rules governing it could "
            "not be derived. An unclassified right is not a granted one."
            % disposition.task_id)
    if disposition.evidence_class in (_e0q.E0_QUARANTINED,
                                      _e0q.LEGACY_UNBOUND_NEW):
        _e0q.refuse_e0(act, "task %r is %s"
                       % (disposition.task_id, disposition.evidence_class))


def assert_adoptable(disposition, *, require_bound: bool | None = None,
                     what: str = "adopt") -> Disposition:
    """Succeeds ONLY for a genuinely DELIVERED, evidence-backed result.

    `require_bound` defaults to whatever the disposition itself says: a
    v2 result is checked as bound, a v1 legacy one is not. Passing True
    explicitly is how an E0 route refuses legacy evidence outright.
    """
    if not isinstance(disposition, Disposition):
        raise FidelityRefused(
            "assert_adoptable needs a Disposition from "
            "validate_evidence_binding, not %r. Deciding adoptability from a "
            "raw result document is the bypass this function exists to close."
            % type(disposition).__name__)
    _refuse_if_unauthorised(disposition, "ADOPT")
    if require_bound is None:
        require_bound = False
    if require_bound and not disposition.bound:
        raise FidelityRefused(
            "cannot %s %r: its evidence chain is %s, which means nothing "
            "verified that this result belongs to the run it names. Under E0 "
            "a lane result must be %s."
            % (what, disposition.task_id, disposition.evidence_chain,
               V2_SCHEMA_VERSION))
    if not disposition.adoptable:
        raise FidelityRefused(
            "cannot %s %r: outcome %s. %s"
            % (what, disposition.task_id, disposition.outcome,
               disposition.why))
    if disposition.evidence_chain.split("/")[0] != "CERTIFICATE_SUPPORTS":
        raise FidelityRefused(  # pragma: no cover - belt and braces
            "cannot %s %r: its evidence chain is %s, and only a certificate "
            "whose verdict SUPPORTS adoption may authorise one"
            % (what, disposition.task_id, disposition.evidence_chain))
    return disposition


def assert_can_close_dependency(disposition) -> Disposition:
    _refuse_if_unauthorised(disposition, "CLOSE_DEPENDENCY")
    return _assert_right(disposition, "closes_dependency",
                         "close a dependency edge with")


def assert_can_be_current(disposition) -> Disposition:
    _refuse_if_unauthorised(disposition, "MAKE_CURRENT")
    return _assert_right(disposition, "current", "make current")


def assert_integration_ready(disposition) -> Disposition:
    _refuse_if_unauthorised(disposition, "INTEGRATION_READY")
    return _assert_right(disposition, "integration_ready",
                         "call integration-ready")


def _assert_right(disposition, attribute, what) -> Disposition:
    if not isinstance(disposition, Disposition):
        raise FidelityRefused(
            "this check needs a Disposition from validate_evidence_binding, "
            "not %r" % type(disposition).__name__)
    if not getattr(disposition, attribute):
        raise FidelityRefused(
            "cannot %s %r: outcome %s. %s"
            % (what, disposition.task_id, disposition.outcome,
               disposition.why))
    return disposition
