"""What a certificate SAYS, which is a different question from whether it hashed.

THE DEFECT THIS MODULE EXISTS TO CLOSE WAS A FALSE GREEN OF THE EXACT
KIND THIS TRANCHE IS ABOUT. `validate_evidence_binding` verified a
certificate by recomputing its self-digest and stopping there. So any
dictionary that hashed to its own `digest` field satisfied a branch
literally named "certificate verified" -- including one whose verdict
read `UNMEASURED`, and including `{"literally": "anything"}`. Measured,
not argued: an UNMEASURED certificate came back
`adoptable=True current=True integration_ready=True
closes_dependency=True`.

A DIGEST ANSWERS "WAS THIS EDITED?" AND NOTHING ELSE. Merit is a
separate question and needs a separate validator, which is this one.
`tools/lb_retopo.py` already states the rule -- "UNMEASURED is NEVER
PASS" -- and `tools/lb_deliver.py:88-96` is the proof that stating it is
not enough: a missing `qa_FINAL.json` yielded a delivery record whose
entire quality block was null, and delivery proceeded.

THREE THINGS ARE CHECKED, IN ORDER, AND ALL THREE ARE NECESSARY.

  dispatch   the certificate must declare a schema this module knows.
             An unknown schema is refused rather than validated against
             the nearest one that looks similar.
  semantics  the verdict must come from a closed vocabulary; a
             supporting verdict must carry no refusals; the scope must
             say what it EXCLUDES; the subject must name what is being
             certified. A verdict about nothing in particular attaches
             to whatever the reader happens to be holding.
  integrity  the digest must verify.

ONE VERDICT AUTHORISES ADOPTION. The others exist so that preservation
has a vocabulary -- an `UNMEASURED` certificate is a perfectly good
reason to KEEP something and never a reason to use it -- and the
authorisation table is written out per verdict rather than derived, so
a verdict added later cannot join the adopting set by resembling one
that is already in it.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

CERTIFICATE_SCHEMA = "af-fidelity-import-certificate/1"

#: Schema dispatch. A certificate declaring anything not in here is
#: refused; there is no "unknown means the default one".
KNOWN_SCHEMAS = (CERTIFICATE_SCHEMA,)

SUPPORTED = "SUPPORTED"
PRESERVED_UNMEASURED = "PRESERVED_UNMEASURED"
UNMEASURED = "UNMEASURED"
UNKNOWN = "UNKNOWN"
REFUSED = "REFUSED"

VERDICTS = (SUPPORTED, PRESERVED_UNMEASURED, UNMEASURED, UNKNOWN, REFUSED)

#: Which artefact dispositions each verdict authorises, written out in
#: full rather than derived from a rule. A rule would have to be read
#: correctly by whoever adds the next verdict; a table has to be edited
#: on purpose, and the edit is visible in a diff.
AUTHORIZES = {
    SUPPORTED: ("ADOPTABLE", "NON_ADOPTABLE", "QUARANTINED"),
    PRESERVED_UNMEASURED: ("NON_ADOPTABLE", "QUARANTINED"),
    UNMEASURED: ("NON_ADOPTABLE", "QUARANTINED"),
    UNKNOWN: ("NON_ADOPTABLE", "QUARANTINED"),
    REFUSED: ("NON_ADOPTABLE", "QUARANTINED"),
}

#: Stated once, so the meaning of each word cannot drift between the
#: module that writes a verdict and the module that reads one.
MEANINGS = {
    SUPPORTED: ("measured, and every check the scope claims to cover was "
                "performed and held. The ONLY verdict that authorises "
                "adoption."),
    PRESERVED_UNMEASURED: ("the artefact is preserved deliberately and its "
                           "fidelity was not measured. Keep it; never use "
                           "it."),
    UNMEASURED: ("no measurement was possible. Not a failure and not a "
                 "pass -- and never a pass."),
    UNKNOWN: "the measurement ran and its result cannot be interpreted.",
    REFUSED: "the measurement was attempted and the artefact failed it.",
}


def validate_certificate(certificate) -> dict:
    """Dispatch, then semantics, then integrity. All three, in that order.

    Returns the certificate. Raises `FidelityRefused` naming the first
    reason it cannot be read -- the errors are ordered rather than
    collected, because a certificate whose schema is unknown cannot have
    its semantics checked at all.
    """
    if not isinstance(certificate, dict):
        raise FidelityRefused(
            "a certificate is a record, not %r" % type(certificate).__name__)

    schema = certificate.get("schema")
    if not schema:
        raise FidelityRefused(
            "this record declares no schema, so nothing knows how to read "
            "it. A self-hashed dictionary with no schema is not a "
            "certificate; it is a dictionary that hashed.")
    if schema not in KNOWN_SCHEMAS:
        raise FidelityRefused(
            "unknown certificate schema %r. This refuses rather than "
            "validating against the nearest schema that looks similar, "
            "because 'looks similar' is how a document gets read as one it "
            "is not. Known: %s" % (schema, ", ".join(KNOWN_SCHEMAS)))

    _validate_import_certificate_v1(certificate)

    # Integrity LAST, and separately, so the two questions stay visibly
    # distinct: this one is "was it edited", not "does it say enough".
    sealed.verify_digest(certificate)
    return certificate


def _validate_import_certificate_v1(certificate) -> None:
    verdict = certificate.get("verdict")
    if verdict not in VERDICTS:
        raise FidelityRefused(
            "%r is not a certificate verdict. The vocabulary is closed on "
            "purpose -- an invented verdict would be interpreted by whoever "
            "read it next, and the friendly reading always wins. Known: %s"
            % (verdict, ", ".join(VERDICTS)))

    if "refusals" not in certificate:
        raise FidelityRefused(
            "this certificate does not say whether it found anything wrong. "
            "An absent list is not an empty one: `[]` is a statement that "
            "nothing was found, and a missing key is a statement that "
            "nobody looked.")
    refusals = certificate["refusals"]
    if not isinstance(refusals, list):
        raise FidelityRefused("refusals must be a list; got %r"
                              % type(refusals).__name__)
    if verdict == SUPPORTED and refusals:
        raise FidelityRefused(
            "a %s verdict cannot carry %d refusals. If something was "
            "refused, the verdict is not that everything held: %r"
            % (SUPPORTED, len(refusals), refusals[:3]))

    scope = certificate.get("scope")
    if not isinstance(scope, dict):
        raise FidelityRefused(
            "this certificate carries no scope. The house rule from "
            "factory/fidelity/identity.py applies to a verdict exactly as it "
            "applies to a digest: a word with no statement of what it covers "
            "is a word every reader interprets differently, and one of them "
            "is wrong.")
    if not scope.get("covers"):
        raise FidelityRefused(
            "the certificate's scope covers nothing, so the verdict beside "
            "it is about nothing")
    if "excludes" not in scope:
        raise FidelityRefused(
            "the certificate's scope does not say what it EXCLUDES, which is "
            "the half a reader gets wrong")

    subject = certificate.get("subject")
    if not isinstance(subject, dict) or not subject:
        raise FidelityRefused(
            "this certificate names no subject. A verdict about nothing in "
            "particular attaches to whatever the reader happens to be "
            "holding.")


def supports_adoption(certificate) -> bool:
    """Does this certificate authorise a candidate being USED?

    Validates first. A caller that asked this question about an
    unvalidated document would get an answer derived from fields nobody
    had checked.
    """
    validate_certificate(certificate)
    return certificate["verdict"] == SUPPORTED and not certificate["refusals"]


def authorizes(certificate, disposition) -> bool:
    """May a receipt carrying `disposition` cite this certificate?"""
    validate_certificate(certificate)
    return disposition in AUTHORIZES[certificate["verdict"]]


def why_not(certificate, disposition) -> str:
    """A sentence a refusal can quote, so it says what was wrong."""
    verdict = certificate.get("verdict")
    return ("the certificate's verdict is %s -- %s -- which authorises %s "
            "and not %r"
            % (verdict, MEANINGS.get(verdict, "an unknown verdict"),
               " or ".join(AUTHORIZES.get(verdict, ())) or "nothing",
               disposition))
