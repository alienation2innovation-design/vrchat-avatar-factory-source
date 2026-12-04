"""Admitting an artefact whose run left no evidence, without inventing any.

THE SITUATION, COUNTED. Ten producer nodes in this repository have zero
task manifests and zero receipts. Their artefacts exist and are on disk;
the runs that made them left nothing a validator can check. That leaves
three moves and only one of them is honest:

  fabricate a receipt for the historical run   easy, and indistinguish-
                                               able from a real one,
                                               which is exactly what
                                               makes it unforgivable
  refuse the artefacts entirely                honest, and it throws away
                                               work that is genuinely
                                               fine
  admit the ARTEFACT on a claim you RE-MEASURE what this module does

So an admission says: this file, at this hash, supports this specific
claim, and that was checked WITH THIS TOOL AT THIS TIME -- now, by the
admitting process, not by whoever ran the producer. It says nothing at
all about the historical execution, and `makes_no_claim_about` puts that
sentence inside the record so a later reader cannot upgrade it quietly.

THE SUBTLE REFUSAL IS THE PREDICATE ONE. A remeasurement can be entirely
real, genuinely performed, correctly recorded -- and be a measurement of
something ELSE. The record is then wholly truthful and still supports
the wrong claim, which is the hardest kind of false evidence to see
because nothing in it is a lie. So the remeasurement's predicate must BE
the claim, and a mismatch refuses rather than being reconciled by a
reader's charity.

CLAIMS ARE ENUMERATED AND BOUNDED. An admission covers what it says and
nothing adjacent to it. "The geometry digest is unchanged" is not "the
component is fit for use", and an unbounded claim list is an unbounded
admission.

TRANCHE 1 ISSUES NOTHING REAL. There is no registry here, no default
producer, no path constant pointing at a lineage, and no mention of one.
The machinery exists and is exercised on synthetic producers.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

SCHEMA = "af-imported-artifact-admission/1"

#: What a remeasurement is allowed to have concluded. `HOLDS` is the only
#: one that can carry an admission; the other two exist so that a failed
#: or impossible check has somewhere honest to be recorded instead of
#: being left out.
HOLDS = "HOLDS"
DOES_NOT_HOLD = "DOES_NOT_HOLD"
UNMEASURED = "UNMEASURED"
REMEASUREMENT_RESULTS = (HOLDS, DOES_NOT_HOLD, UNMEASURED)

_REQUIRED_REMEASUREMENT_FIELDS = ("tool", "predicate", "utc", "result")

MAKES_NO_CLAIM_ABOUT = (
    "the historical execution that produced these artefacts. Ten producer "
    "nodes in this repository have no task manifest and no receipt, and "
    "writing one for them now would manufacture evidence that reads exactly "
    "like the real thing. This record covers the ARTEFACT, at the hash "
    "below, against the single claim below, re-measured at the time below "
    "-- and nothing else, and nothing adjacent."
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_artifacts(artifacts, repo_root) -> list:
    if not artifacts:
        raise FidelityRefused(
            "this admission names no artefact. An admission of nothing is a "
            "sentence, and it would sit in the store looking like evidence.")
    root = Path(repo_root)
    checked = []
    for entry in artifacts:
        if not isinstance(entry, dict):
            raise FidelityRefused("an artefact entry is not an object: %r"
                                  % (entry,))
        rel, claimed = entry.get("path"), entry.get("sha256")
        if not rel or not claimed:
            raise FidelityRefused(
                "an artefact entry needs both a path and a sha256; got %r"
                % (entry,))
        path = root / rel
        if not path.is_file():
            raise FidelityRefused(
                "the artefact %s does not exist under %s. An admission of a "
                "file nobody can open is a record about a hope." % (rel, root))
        actual = _sha256_file(path)
        if actual != claimed:
            raise FidelityRefused(
                "the artefact %s hashes to sha256 %s and this admission "
                "claims %s. The bytes on disk are not the bytes that were "
                "checked." % (rel, actual, claimed))
        checked.append({"path": rel, "sha256": actual})
    return sorted(checked, key=lambda row: row["path"])


def _check_remeasurement(remeasurement, claim) -> dict:
    if not isinstance(remeasurement, dict):
        raise FidelityRefused(
            "this admission carries no remeasurement. That is the failure "
            "this module exists to prevent: an admission that merely repeats "
            "what a historical record said IS that record with a new "
            "filename, and it validates.")
    for field in _REQUIRED_REMEASUREMENT_FIELDS:
        if not remeasurement.get(field):
            raise FidelityRefused(
                "the remeasurement has no %s. All of %s are required, "
                "because a measurement nobody can reproduce is an assertion."
                % (field, ", ".join(_REQUIRED_REMEASUREMENT_FIELDS)))
    result = remeasurement["result"]
    if result not in REMEASUREMENT_RESULTS:
        raise FidelityRefused(
            "%r is not a remeasurement result; expected one of %s"
            % (result, ", ".join(REMEASUREMENT_RESULTS)))
    if result == UNMEASURED:
        raise FidelityRefused(
            "the remeasurement is UNMEASURED, so nothing was established. "
            "UNMEASURED IS NEVER PASS, and an admission issued on it would "
            "read like every admission that was.")
    if result != HOLDS:
        raise FidelityRefused(
            "the remeasurement did not hold (%s). Admitting on a failed "
            "check is worse than not admitting: the record then exists, and "
            "it looks like all the others." % result)
    if remeasurement["predicate"] != claim:
        raise FidelityRefused(
            "the remeasurement does not measure the claim. It measured %r "
            "and the claim is %r. A real measurement of something ELSE is "
            "the hardest false evidence to see, because nothing in the "
            "record is untrue."
            % (remeasurement["predicate"], claim))
    return {field: remeasurement[field]
            for field in _REQUIRED_REMEASUREMENT_FIELDS}


def issue(*, admission_id, claim_id, producer_node, component_id, lineage_id,
          artifacts, claim, enumerated_claims, remeasurement,
          authority_set_digest, current_authority_set_digest, graph_digest,
          repo_root, utc) -> dict:
    """Admit ONE claim about specific artefacts, re-measured now.

    Every refusal below is a way this record could have looked complete
    while resting on nothing.
    """
    if not isinstance(producer_node, str) or not producer_node:
        raise FidelityRefused(
            "the producer node is %r. Exactly one producer, named: two "
            "producers means the provenance question has two answers and a "
            "reader will pick whichever suits." % (producer_node,))
    for name, value in (("admission_id", admission_id),
                        ("claim_id", claim_id),
                        ("component_id", component_id),
                        ("lineage_id", lineage_id)):
        if not value or not isinstance(value, str):
            raise FidelityRefused("%s must be a non-empty string; got %r"
                                  % (name, value))

    if not claim or not isinstance(claim, str):
        raise FidelityRefused(
            "an admission needs a claim, stated in words a later reader can "
            "check; got %r" % (claim,))
    enumerated = list(enumerated_claims or [])
    if not enumerated:
        raise FidelityRefused(
            "this producer enumerates no claims, so there is no bound on "
            "what the admission covers. An unbounded claim list is an "
            "unbounded admission.")
    if claim not in enumerated:
        raise FidelityRefused(
            "the producer's record does not enumerate the claim %r. It "
            "enumerates: %s. An admission covers what it says and nothing "
            "adjacent to it." % (claim, "; ".join(enumerated)))

    if not authority_set_digest:
        raise FidelityRefused(
            "no authority set digest: nothing says which rulings were in "
            "force when this was checked")
    if not graph_digest:
        raise FidelityRefused(
            "no graph digest: nothing says which mission graph this claim "
            "was checked against")
    if authority_set_digest != current_authority_set_digest:
        raise FidelityRefused(
            "stale authority: this admission was checked against authority "
            "set %s and the current set is %s. The claim may still be true; "
            "nobody has checked it against what is in force now."
            % (authority_set_digest, current_authority_set_digest))

    checked_artifacts = _check_artifacts(artifacts, repo_root)
    checked_remeasurement = _check_remeasurement(remeasurement, claim)

    if not utc or not isinstance(utc, str):
        raise FidelityRefused("an admission needs a UTC timestamp")

    return sealed.seal({
        "schema": SCHEMA,
        "admission_id": admission_id,
        "claim_id": claim_id,
        "producer_node": producer_node,
        "component_id": component_id,
        "lineage_id": lineage_id,
        "artifacts": checked_artifacts,
        "claim": claim,
        "remeasurement": checked_remeasurement,
        "authority_set_digest": authority_set_digest,
        "graph_digest": graph_digest,
        "makes_no_claim_about": MAKES_NO_CLAIM_ABOUT,
        "utc": utc,
    })


def verify(admission, repo_root):
    """Re-check a stored admission: its seal AND its artefacts on disk.

    The seal alone would only prove the record has not been edited. The
    artefacts are re-hashed because a file can change underneath a record
    that is still perfectly intact -- which is the ordinary case, not the
    adversarial one.
    """
    if not isinstance(admission, dict) or admission.get("schema") != SCHEMA:
        raise FidelityRefused("not a %s record" % SCHEMA)
    sealed.verify_digest(admission)
    _check_artifacts(admission.get("artifacts"), repo_root)
    return admission
