"""The vendor's terms as this wave actually read them — and the gaps.

Two rules, inherited from the local provider's licence record and not
negotiable here either.

**The ledger never invents a right.** ``commercial_use_cleared`` is
False and stays False. A paid plan authorises *running* the generator
over our own art; it says nothing about whether the produced character
may be sold. Two gates, never compressed into one.

**Clauses are quoted, not paraphrased.** Everything in
:data:`VERBATIM_CLAUSES` is copied word for word from
``docs/afgen/C1-API-EVIDENCE.md``, the frozen evidence artifact that
records what the vendor's official documentation said on the day the
request policy was frozen.

THE GAP, STATED PLAINLY RATHER THAN FILLED IN
---------------------------------------------
This lane read the vendor's **API documentation**. It did not read the
vendor's **Terms of Service**. So the three clauses that decide rights
in generated output — who owns it, whether it may be sold, whether it
may train a future model — have **no verbatim quote here**, and none
has been invented to fill the hole.

The consequences are recorded as consequences of an UNREAD licence, not
as findings:

  * ``usable_as_training_data`` is ``False`` **because an unread
    licence grants nothing**, not because a clause was read that
    forbids it. Those are different facts and only one of them is
    established. :data:`TRAINING_DATA_SOURCE` says which.
  * ``commercial_use_cleared`` is ``False`` for the ordinary reason it
    is always False here: Beeruz is a protected character under an
    active originality constraint, and clearance is a separate gate.

Closing the gap means somebody reading the vendor's ToS and adding the
quotes. That is an OPEN ITEM, and it is deliberately visible in every
record this module produces rather than buried.

PLAN CONTEXT IS A DECLARATION, NOT A FACT
-----------------------------------------
The vendor exposes a credit balance and **no plan or tier endpoint**.
So the plan is a durable operator declaration with
``plan_context_source: "user_declaration"`` — never ``"api"``.
Conflating the two is exactly how a declaration becomes a fact three
documents later.
"""

from __future__ import annotations

from typing import Any, Mapping

from .endpoints import DOCS_VERSION

LICENCE_KEY = "meshy-hosted-api-terms"

LICENCE_NAME = "Meshy hosted generation API — vendor terms as documented"

#: The evidence artifact every quote below is copied from. It is a
#: repository path on purpose: a quote whose source is a URL somebody
#: visited once is a recollection.
EVIDENCE_FILE = "docs/afgen/C1-API-EVIDENCE.md"

#: Quoted, not paraphrased. Each entry changes what we may do or what
#: we must plan for, in the vendor's own words as recorded in the
#: frozen evidence file.
VERBATIM_CLAUSES: Mapping[str, str] = {
    "asset_retention": (
        "any models generated through our API will only be retained for "
        "a maximum of 3 days"
    ),
    "api_key_requires_plan": (
        "An API key requires a Pro plan or above"
    ),
    "primary_view_ordering": (
        "For `meshy-7` (or `latest`), the first image is used as the "
        "primary (front) view."
    ),
    "insufficient_funds": (
        "Insufficient funds in the account associated with the provided "
        "API key"
    ),
    "ultra_mode_scope": (
        "Enables Ultra generation for higher-fidelity geometry with finer "
        "surface detail. Only supported when `ai_model` is `meshy-7` (or "
        "`latest`)."
    ),
}

#: Clauses that MATTER and that this wave did not read. Present so the
#: hole is a listed item rather than an absence nobody notices.
UNREAD_CLAUSES: Mapping[str, str] = {
    "output_ownership": "who owns a mesh generated from our own source "
                        "art through this API",
    "commercial_use": "whether a generated asset may be sold, and under "
                      "what conditions",
    "training_data_use": "whether generated output may be used to train "
                         "or improve another model — ours or anyone's",
    "vendor_use_of_our_inputs": "whether the vendor may retain or train "
                                "on the reference images we upload",
    "redistribution": "whether a generated asset may be redistributed",
}

#: FAIL CLOSED. False because the clause was never read.
USABLE_AS_TRAINING_DATA = False

TRAINING_DATA_SOURCE = (
    "NOT READ. No verbatim clause from the vendor's Terms of Service was "
    "available to this lane, which read the API documentation only. The "
    "value is false because an unread licence grants nothing — NOT "
    "because a clause was read that forbids it. Recording the difference "
    "is the whole point: 'we checked and it is forbidden' and 'we never "
    "checked' are different facts and only one of them is established."
)

#: Never True here, and not for a licence reason: Beeruz is a protected
#: character under an active originality constraint, and clearance is a
#: separate gate that this module cannot reach.
COMMERCIAL_USE_CLEARED = False

#: The operator's own statement about the account. NOT an API fact.
PLAN_CONTEXT = "paid_subscription_user_declared"
PLAN_CONTEXT_SOURCE = "user_declaration"

REQUIRED_LEDGER_FIELDS = (
    "creator", "source", "service_terms", "commercial_use",
    "hosted_service", "redistribution", "generated_output_rights",
    "asset_retention", "plan_context", "usable_as_training_data",
    "attribution", "record", "date", "verified_from", "unread_clauses",
)

__all__ = [
    "LICENCE_KEY", "LICENCE_NAME", "EVIDENCE_FILE",
    "VERBATIM_CLAUSES", "UNREAD_CLAUSES",
    "USABLE_AS_TRAINING_DATA", "TRAINING_DATA_SOURCE",
    "COMMERCIAL_USE_CLEARED", "PLAN_CONTEXT", "PLAN_CONTEXT_SOURCE",
    "REQUIRED_LEDGER_FIELDS", "ledger_entry", "missing_ledger_fields",
    "verify_against", "plan_context_record",
]


def _normalise(text: str) -> str:
    """Compare the WORDS, not the markdown around them.

    The evidence file is Markdown, so the vendor's sentences arrive
    inside blockquotes, wrapped across lines, with ``**`` and backticks
    around the parts the document emphasises. None of that is the
    vendor's text. Both sides of every comparison get the same
    treatment — blockquote markers dropped, emphasis markers dropped,
    whitespace collapsed — so a quote fails verification when the WORDS
    changed and not when somebody re-wrapped a paragraph.
    """
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        while stripped.startswith(">"):
            stripped = stripped[1:].strip()
        lines.append(stripped)
    joined = " ".join(" ".join(lines).split())
    for marker in ("**", "*", "`"):
        joined = joined.replace(marker, "")
    return joined


def verify_against(evidence_path) -> dict[str, Any]:
    """Check every quoted clause is present in the evidence file on disk.

    The record's whole claim to authority is that it quotes rather than
    remembers, so the quotes are checked against the committed text and
    the result travels with the record. A clause that has MOVED is the
    interesting case: it means the evidence changed under us.
    """
    from pathlib import Path

    path = Path(evidence_path)
    if not path.exists():
        return {"verified": False,
                "reason": f"no evidence text at {path}",
                "present": {}, "missing": sorted(VERBATIM_CLAUSES)}
    haystack = _normalise(path.read_text(encoding="utf-8", errors="replace"))
    present, missing = {}, []
    for key, clause in VERBATIM_CLAUSES.items():
        if _normalise(clause) in haystack:
            present[key] = True
        else:
            missing.append(key)
    return {
        "verified": not missing,
        "reason": ("every quoted clause is present in the evidence file"
                   if not missing else
                   f"clauses not found verbatim: {sorted(missing)}"),
        "evidence_path": str(path),
        "present": present,
        "missing": sorted(missing),
    }


def plan_context_record() -> dict[str, Any]:
    """What we know about the account, and how we know it."""
    return {
        "plan_context": PLAN_CONTEXT,
        "plan_context_source": PLAN_CONTEXT_SOURCE,
        "why_not_api": "the vendor exposes a credit balance and no plan "
                       "or tier endpoint. There is nothing to read, so "
                       "this is a durable operator declaration and is "
                       "recorded as one. It is never 'api'.",
        "what_the_declaration_authorises": "running the generator over "
                                           "our own source art",
        "what_it_does_not_authorise": "selling the produced character. "
                                      "That is a separate gate and this "
                                      "field does not touch it.",
        "vendor_statement_about_keys": VERBATIM_CLAUSES[
            "api_key_requires_plan"],
    }


def ledger_entry(*, date: str, verified_from, clause_verification:
                 dict | None = None) -> dict[str, Any]:
    """The full rights record for this hosted provider.

    Unlike a weights-based provider there is nothing to hash: the model
    runs on the vendor's machines and we never hold it. What binds this
    record instead is ``docs_version`` plus the evidence file the quotes
    were copied from.
    """
    return {
        "creator": "the hosted generation vendor named only inside this "
                   "provider package",
        "source": "the vendor's official API documentation, as recorded "
                  f"in {EVIDENCE_FILE}",
        "docs_version": DOCS_VERSION,
        "service_terms": {
            "licence_key": LICENCE_KEY,
            "licence_name": LICENCE_NAME,
            "terms_of_service_read": False,
            "note": "this wave read the API documentation, not the Terms "
                    "of Service. Every rights question below that the "
                    "ToS would answer is listed under unread_clauses and "
                    "is UNKNOWN.",
        },
        "commercial_use": {
            "permitted_by_vendor": None,
            "cleared_for_this_project": COMMERCIAL_USE_CLEARED,
            "blocking": "Beeruz protected-character + naming review. A "
                        "paid plan authorises RUNNING the generator over "
                        "our own art; it says nothing about whether the "
                        "produced character may be sold. Two gates, "
                        "never compressed into one.",
        },
        "hosted_service": {
            "is_hosted": True,
            "weights_held_locally": False,
            "note": "there are no weights to hash. Provenance is pinned "
                    "by artifact hash + task id + policy digest, and "
                    "hosted generation is NOT deterministic.",
        },
        "redistribution": {
            "permitted_by_vendor": None,
            "note": "UNREAD. See unread_clauses.redistribution.",
        },
        "generated_output_rights": {
            "creator_claims_rights_in_outputs": None,
            "note": "UNREAD. No verbatim clause was available to this "
                    "lane. UNKNOWN is not 'we own it'.",
        },
        "asset_retention": {
            "max_days": 3,
            "verbatim": VERBATIM_CLAUSES["asset_retention"],
            "consequence": "SUCCEEDED_REMOTE is not VAULTED. The vendor "
                           "holds a mesh for at most three days behind "
                           "signed, expiring URLs; only a downloaded, "
                           "hashed artifact on our disk is ours.",
            "enterprise_excepted": True,
        },
        "plan_context": plan_context_record(),
        "usable_as_training_data": USABLE_AS_TRAINING_DATA,
        "usable_as_training_data_source": TRAINING_DATA_SOURCE,
        "attribution": {
            "required": None,
            "note": "UNREAD. Whether attribution is required is a ToS "
                    "question this lane did not read.",
        },
        "unread_clauses": dict(sorted(UNREAD_CLAUSES.items())),
        "open_item": "read the vendor's Terms of Service and add the "
                     "verbatim clauses for output ownership, commercial "
                     "use, training-data use, vendor use of our uploaded "
                     "references, and redistribution. Until then those "
                     "five answers are UNKNOWN and everything derived "
                     "from them fails closed.",
        "record": "AF-C1, lane afgen-c1-transport. Recorded from the "
                  "frozen API evidence file, not from a live call.",
        "date": date,
        "verified_from": list(verified_from),
        "clause_verification": clause_verification or {
            "verified": False,
            "reason": "not checked against the evidence file; these "
                      "quotes are unverified in this record",
        },
    }


def missing_ledger_fields(entry: Mapping[str, Any]) -> list[str]:
    """Which required fields a ledger entry lacks. All at once."""
    return [name for name in REQUIRED_LEDGER_FIELDS if name not in entry]
