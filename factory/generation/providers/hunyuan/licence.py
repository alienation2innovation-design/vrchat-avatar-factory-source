"""The licence record for this provider's weights.

Two rules govern this module and neither is negotiable.

**The ledger never invents a right.** `commercial_use_cleared` is False
and stays False. Authorisation to run a generator on our own source art
is a different question from whether the produced character may be sold,
and this file answers only the first.

**Clauses are recorded, not summarised away.** The territory exclusion
and the training-data prohibition are quoted verbatim, because a
paraphrase of "DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND
SOUTH KOREA" is the kind of thing that becomes "some regional limits"
three documents later.

The training-data prohibition is why every candidate this provider emits
carries `usable_as_training_data = false`. That flag is cheap to record
now and impossible to reconstruct later -- once a mesh is sitting in a
folder with no provenance, nobody can tell whether it may be fed to a
future Avatar Factory model. It is also the reason a permissively
licensed model is the long-term commercial target and this one is the
R&D/proof provider.

Read against the actual text, that clause is BROADER than the usual
summary of it. It forbids improving **"any other AI model"**, not merely
a competing one -- so a future Avatar Factory model is squarely inside
the prohibition, not arguably outside it. This is exactly what quoting
rather than paraphrasing is for.

The Lead merges `ledger_entry()` into `assets/REGISTRY.json`.
`assets/` is forbidden to this lane; this module only produces the
record.
"""

from __future__ import annotations

LICENCE_KEY = "tencent-hunyuan3d-community-license"

LICENCE_NAME = "TENCENT HUNYUAN 3D 2.0 COMMUNITY LICENSE AGREEMENT"

LICENCE_URL = (
    "https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE")

#: Quoted, not paraphrased. Each entry is a clause that changes what we
#: may do, in the licence's own words, copied from the LICENSE file that
#: ships beside the weights. `verify_against()` proves they are still
#: there; a quote nobody checked is a recollection.
VERBATIM_CLAUSES = {
    "territory": (
        "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, "
        "UNITED KINGDOM AND SOUTH KOREA AND IS EXPRESSLY LIMITED TO THE "
        "TERRITORY, AS DEFINED BELOW."
    ),
    "territory_definition": (
        "“Territory” shall mean the worldwide territory, "
        "excluding the territory of the European Union, United Kingdom "
        "and South Korea."
    ),
    "scale_limit": (
        "If, on the Tencent Hunyuan 3D 2.0 version release date, the "
        "monthly active users of all products or services made available "
        "by or for Licensee is greater than 1 million monthly active "
        "users in the preceding calendar month, You must request a "
        "license from Tencent, which Tencent may grant to You in its sole "
        "discretion, and You are not authorized to exercise any of the "
        "rights under this Agreement unless or until Tencent otherwise "
        "expressly grants You such rights."
    ),
    "output_rights": (
        "Tencent claims no rights in Outputs You generate. You and Your "
        "users are solely responsible for Outputs and their subsequent "
        "uses."
    ),
    "training_prohibition": (
        "You must not use the Tencent Hunyuan 3D 2.0 Works or any Output "
        "or results of the Tencent Hunyuan 3D 2.0 Works to improve any "
        "other AI model (other than Tencent Hunyuan 3D 2.0 or Model "
        "Derivatives thereof)."
    ),
}


def _normalise(text: str) -> str:
    """Collapse whitespace so a line wrap is not a mismatch."""
    return " ".join(text.split())


def verify_against(licence_path) -> dict:
    """Check every quoted clause is present in the licence on disk.

    The ledger's whole claim to authority is that it quotes rather than
    remembers, so the quotes are checked against the vendored text and
    the result travels with the record. A clause that has MOVED is the
    interesting case: it means the licence changed under us.
    """
    from pathlib import Path

    path = Path(licence_path)
    if not path.exists():
        return {"verified": False, "reason": f"no licence text at {path}",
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
        "reason": ("every quoted clause is present in the licence text"
                   if not missing else
                   f"clauses not found verbatim: {sorted(missing)}"),
        "licence_path": str(path),
        "present": present,
        "missing": sorted(missing),
    }

#: Territories in which this licence is stated not to apply. A user in
#: one of these has no licence from this agreement at all -- which is a
#: harder fact than a restriction, and must not be softened into one.
EXCLUDED_TERRITORIES = ("European Union", "United Kingdom", "South Korea")

#: The consequence of `training_prohibition`, applied to every candidate.
USABLE_AS_TRAINING_DATA = False

#: This ledger does not clear commerce and cannot. LB-17 does.
COMMERCIAL_USE_CLEARED = False

REQUIRED_LEDGER_FIELDS = (
    "creator", "source", "code_license", "weights_license",
    "commercial_use", "hosted_service", "redistribution",
    "generated_output_rights", "revenue_or_scale_limit", "territory",
    "usable_as_training_data", "attribution", "weights_digests",
    "record", "date", "verified_from",
)


def ledger_entry(*, weights_digests: dict, date: str,
                 verified_from, revision: str | None = None,
                 clause_verification: dict | None = None) -> dict:
    """The full licence record for the weights actually on this machine.

    `weights_digests` binds the record to specific files: a ledger entry
    that names a model but not its bytes cannot prove which weights it
    describes.

    `verified_from` is the list of sources the claims were read from --
    the record is only as good as what was actually read, and saying so
    is what distinguishes it from a recollection.
    """
    return {
        "creator": "Tencent",
        "source": "https://huggingface.co/tencent/Hunyuan3D-2mv",
        "revision": revision,
        "code_license": "Tencent Hunyuan 3D Community License "
                        "(github.com/Tencent-Hunyuan/Hunyuan3D-2)",
        "weights_license": LICENCE_NAME,
        "license_key": LICENCE_KEY,
        "license_url": LICENCE_URL,
        "commercial_use": {
            "permitted_by_licence": True,
            "cleared_for_this_project": COMMERCIAL_USE_CLEARED,
            "blocking": "Beeruz protected-character + naming review "
                        "(LB-17). Licence permission and project "
                        "clearance are two different gates; this record "
                        "answers only the first.",
        },
        "hosted_service": {
            "permitted": True,
            "note": "Permitted subject to the scale limit and the "
                    "territory exclusion below.",
        },
        "redistribution": {
            "weights_may_enter_this_repository": False,
            "note": "Redistribution is permitted by the licence with "
                    "attribution and the licence text attached. This "
                    "project does not redistribute: weights live "
                    "outside the git tree and the repository carries "
                    "MODELS.lock.json only.",
        },
        "generated_output_rights": {
            "creator_claims_rights_in_outputs": False,
            "verbatim": VERBATIM_CLAUSES["output_rights"],
        },
        "revenue_or_scale_limit": {
            "monthly_active_users": 1000000,
            "consequence": "above this, a separate licence must be "
                           "requested from Tencent",
            "verbatim": VERBATIM_CLAUSES["scale_limit"],
        },
        "territory": {
            "excluded": list(EXCLUDED_TERRITORIES),
            "verbatim": VERBATIM_CLAUSES["territory"],
            "note": "In an excluded territory this agreement grants "
                    "nothing at all. That is a stronger fact than a "
                    "restriction and must not be recorded as one.",
        },
        "usable_as_training_data": USABLE_AS_TRAINING_DATA,
        "usable_as_training_data_reason": VERBATIM_CLAUSES[
            "training_prohibition"],
        "attribution": {
            "required": True,
            "text": "3D generation by Tencent Hunyuan3D-2mv, used under "
                    "the Tencent Hunyuan 3D 2.0 Community License.",
        },
        "weights_digests": dict(weights_digests),
        "record": "AF-NEURAL WAVE N1, lane afgen-runtime-hunyuan. "
                  "Recorded at generation time by the provider that "
                  "loaded these weights.",
        "date": date,
        "verified_from": list(verified_from),
        "clause_verification": clause_verification or {
            "verified": False,
            "reason": "not checked against a licence file; these quotes "
                      "are unverified in this record",
        },
    }


def missing_ledger_fields(entry: dict) -> list[str]:
    """Which required fields a ledger entry lacks. All at once."""
    return [field for field in REQUIRED_LEDGER_FIELDS if field not in entry]
