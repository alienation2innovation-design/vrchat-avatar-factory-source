"""Technology registry — the licensing gate, generalised from assets to tools.

WHY THIS EXISTS. A research report proposed roughly a dozen third-party
technologies (libigl bounded biharmonic weights, geodesic binding,
Instant Meshes, AutoRemesher, corrective shape keys, OpenSim, ANSUR-style
anthropometry, OpenVR/OpenXR pose references, LPIPS, Rigify, XPBD,
Parger/VRArmIK). Nothing in this repo could say what any of them is
licensed under, whether it may touch commercial avatar output, or what
had already been evaluated and rejected.

`assets/REGISTRY.json` + `factory/licensing.py` already apply exactly
that discipline to ASSETS, fail-closed: an unregistered reference is
REFUSED, never skipped. This module is the same discipline applied to
TECHNOLOGIES. It is deliberately the same shape as `factory/licensing.py`
— `load_registry` / `check_*` / an error carrying every violation at once
— rather than a parallel framework.

THE ENFORCEMENT RULE, and it is the point of the module:

    Any licence field UNKNOWN or UNVERIFIED caps `adoption_status` at
    RESEARCH and forces `canonical_output_dependency` false.

    A repository's top-level licence NEVER satisfies a model or dataset
    field.

That is not hypothetical. The hosted generation provider's vendor terms
were never read, so five rights clauses in `factory/generation` fail
closed to this day. A registry that permits an ACCEPTED entry with an
unread licence is the failure this prevents.

The provider is deliberately NOT named here. `tests/unit/generation/
test_neutrality.py` forbids a provider name anywhere under `factory/`
outside `factory/generation/providers/`, and it is right to: the whole
point of this module is that the vendor lives in the REGISTRY RECORD
(`assets/TECHNOLOGY.json`) and never in the engine that judges it. This
paragraph named the vendor when the lane wrote it, which is how the
Lead found the leak at integration.

TWO VERIFIED FINDINGS ARE ENCODED AS RULES, both of which contradict a
casual reading of the research report:

  * libigl is MPL-2.0 — but its bounded-biharmonic-weights path is not.
    BBW needs a tetrahedralisation, and `include/igl/copyleft/tetgen`
    requires accepting AGPLv3; TetGen is dual-licensed and commercial use
    otherwise needs a paid WIAS licence. So an entry whose `code_license`
    says MPL-2.0 while a dependency is AGPL must not read as clear:
    `COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY` and
    `COPYLEFT_DEPENDENCY_NOT_CLEARED` refuse it.

  * AutoRemesher relicensed GPL -> MIT at 1.0, with MIT-incompatible
    dependencies reimplemented. Any note still calling it GPL is stale,
    so `NOTE_LICENCE_NOT_IN_RECORD` refuses a note naming a licence
    family the structured record does not carry unless the note marks it
    as historical, and `retrieved_utc` is mandatory so staleness is
    visible at all.

WHAT THIS MODULE DOES NOT DO. It evaluates the RECORD, not the software.
Nothing here installs, downloads, fetches or imports a third-party
technology; there is no network and no new dependency. It also does not
decide how old a licence review may be before it stops counting —
`review_age_days` reports the age and `max_review_age_days` is an
explicit caller-supplied policy, because a staleness horizon is not
derivable from anything measured here and inventing a plausible number is
the exact failure this repo already refused once.

THE REGISTRY DATA IS NOT OWNED BY THIS MODULE. `assets/` is
NEVER_OWNABLE in `tools/af/manifest.py` — no task, no role, no override —
because it is the licensing and provenance registry. The Lead authors
`assets/TECHNOLOGY.json` directly, exactly as it does
`assets/REGISTRY.json`. This module is the loader, the validator and the
enforcement point that registry plugs into. Until that file exists every
call fails closed, which is the correct posture and not a bug.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Authored by the Lead, alongside assets/REGISTRY.json. Not writable by
#: any lane. Absent means every check fails closed.
DEFAULT_REGISTRY_PATH = REPO_ROOT / "assets" / "TECHNOLOGY.json"

SCHEMA_VERSION = "af-technology-registry/1"

#: Same id discipline as every other identifier in the repo.
TECHNOLOGY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")

# ---------------------------------------------------------------------------
# Enumerations. These are the vocabulary the brief names; the schema that
# will pin them (schema/af-technology-registry-1.schema.json) is
# Lead-authored and absent at this base, so the enumerations live here and
# the module validates natively rather than against a file that does not
# exist. See `open_for_the_lead` in this lane's result.json.
# ---------------------------------------------------------------------------

CLASSIFICATIONS = (
    "SOURCE_AUTHORING",     # authors geometry offline; its OUTPUT may ship
    "OFFLINE_VALIDATOR",    # measures; never ships
    "AUTOMATED_TEST",       # test-time only
    "RESEARCH_REFERENCE",   # read, not run; never adopted as-is
    "UNITY_EDITOR_TOOL",    # editor-side; not in the avatar payload
    "SHIPPED_COMPONENT",    # WE put it in the package the buyer downloads
    "PLATFORM_REQUIRED_COMPONENT",
)

#: TWO DIFFERENT MEANINGS WERE SHARING ONE WORD, and the licensing lane
#: found it by trying to file an honest record and being unable to.
#:
#: `SHIPPED_COMPONENT` was documented as "ends up inside the avatar",
#: and the canonical rules below were written for a stricter reading:
#: "ends up inside the ZIP WE hand the buyer". For the VRChat SDK those
#: are opposite answers. Its components are serialized into the avatar
#: we upload -- so it "ships" -- but its licence grant is expressly
#: "non-commercial", "non-sublicensable", and forbids transferring "any
#: portion" to a third party, and the buyer obtains it themselves
#: through the Creator Companion. We may not redistribute it and do not.
#:
#: Under the old single meaning the record was UNFILEABLE:
#: SHIPPED_COMPONENT_MUST_BE_CANONICAL demanded
#: canonical_output_dependency true, CANONICAL_REQUIRES_COMMERCIAL_
#: CLEARANCE demanded an unqualified commercial_use "yes", and the grant
#: says the opposite word. The two rules were jointly unsatisfiable, so
#: `factory tech check` would have sat at exit 1 for ever on a record
#: that was correct. That is a model defect, not a licensing outcome.
#:
#: PLATFORM_REQUIRED_COMPONENT is the missing third answer: it travels
#: inside what we upload, we never redistribute it, and each party
#: obtains it from the platform under their own acceptance of the
#: platform's terms. It carries its own obligation instead --
#: `redistributed_by_us` must be explicitly false -- so the exemption is
#: a positive claim somebody made rather than a gap.
PLATFORM_REQUIRED_CLASSIFICATIONS = ("PLATFORM_REQUIRED_COMPONENT",)

#: Only a SHIPPED_COMPONENT actually travels inside an avatar. Note that
#: this is NOT the same question as `canonical_output_dependency`: the
#: pinned Blender is SOURCE_AUTHORING and never ships, yet canonical
#: output depends on it entirely.
SHIPPING_CLASSIFICATIONS = ("SHIPPED_COMPONENT",)

#: A classification that cannot coherently be a canonical output
#: dependency. A RESEARCH_REFERENCE has by definition not been adopted,
#: and an AUTOMATED_TEST dependency does not shape canonical output.
NEVER_CANONICAL_CLASSIFICATIONS = ("RESEARCH_REFERENCE", "AUTOMATED_TEST")

LICENCE_STATUSES = (
    "VERIFIED_PRIMARY_SOURCE",
    "UNVERIFIED",
    "UNKNOWN",
    "NOT_APPLICABLE",
)

#: The two that trip the enforcement rule. NOT_APPLICABLE is a positive,
#: reviewed claim that no such artifact exists and does not cap adoption —
#: but it still requires a reviewer and a retrieval date, so that "there
#: is no model here" is somebody's signed statement rather than a blank.
UNCLEAR_STATUSES = ("UNVERIFIED", "UNKNOWN")

#: Ordered. `adoption_status` is capped by rank when a licence is unclear.
ADOPTION_LADDER = ("RESEARCH", "EVALUATING", "ACCEPTED")
#: REJECTED is terminal and off the ladder: refusing a technology whose
#: licence is unknown is always permitted and is the desired outcome.
ADOPTION_STATUSES = ADOPTION_LADDER + ("REJECTED",)
ADOPTION_CAP_WHEN_UNCLEAR = "RESEARCH"

CONTAMINATION_RISKS = ("NONE", "LOW", "MEDIUM", "HIGH", "UNKNOWN")
#: Fail closed: an unquantified or high contamination risk cannot be a
#: canonical output dependency.
CONTAMINATION_BLOCKS_CANONICAL = ("HIGH", "UNKNOWN")

COMMERCIAL_USE_VALUES = ("yes", "no", "QUALIFIED", "UNKNOWN")

#: The three named licence blocks. `dependency_licenses` is a list of the
#: same shape plus a `component`.
NAMED_LICENCE_BLOCKS = ("code_license", "model_license", "dataset_license")

#: The blocks a repository's top-level licence can never satisfy.
DERIVED_ARTIFACT_BLOCKS = ("model_license", "dataset_license")

LICENCE_BLOCK_REQUIRED_FIELDS = ("license", "status", "reviewed_by", "retrieved_utc")

REQUIRED_RECORD_FIELDS = (
    "name",
    "source_url",
    "pinned_version",
    "classification",
    "code_license",
    "model_license",
    "dataset_license",
    "dependency_licenses",
    "commercial_use",
    "redistribution",
    "attribution",
    "contamination_risk",
    "supported_os",
    "role_in_factory",
    "canonical_output_dependency",
    "adoption_status",
    "evidence",
    "last_license_review",
)

#: A file named like a repository's top-level licence. Pointing a MODEL or
#: DATASET evidence_url at one of these is the single most common way an
#: unread licence reads as verified.
_TOP_LEVEL_LICENCE_FILE = re.compile(
    r"^(LICEN[CS]E|COPYING|LICEN[CS]E-MIT|NOTICE)(\.(md|txt|rst))?$", re.IGNORECASE)

#: Evidence kinds this module understands mechanically. Anything else is
#: prose and satisfies nothing.
EVIDENCE_VENDOR_PIN = "VENDOR_PIN"
EVIDENCE_COMMERCIAL_GRANT = "COMMERCIAL_LICENSE_GRANT"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# --- licence families -------------------------------------------------------
# Deliberately coarse. The module does not attempt to be a licence
# compatibility engine; it recognises the families whose presence in a
# DEPENDENCY contradicts an unqualified commercial claim in the parent.

_NETWORK_COPYLEFT_RE = re.compile(r"^AGPL", re.IGNORECASE)
_STRONG_COPYLEFT_RE = re.compile(r"^GPL", re.IGNORECASE)

_LICENCE_FAMILY_RE = re.compile(
    r"\b(AGPL|LGPL|GPL|MPL|MIT|BSD|Apache|CC0|CC[\s-]?BY[\w\s-]*|Unlicense|"
    r"Proprietary|Commercial)\b", re.IGNORECASE)

#: Words that mark a licence mention in prose as HISTORICAL. AutoRemesher
#: is the reason: "relicensed from GPL to MIT at 1.0" is a correct note,
#: while "AutoRemesher is GPL" is a stale one, and the difference is
#: exactly this vocabulary.
_HISTORICAL_QUALIFIER_RE = re.compile(
    r"\b(formerly|previously|relicen[cs]ed|re-licen[cs]ed|was|until|"
    r"prior to|before|historical(?:ly)?|no longer|used to|migrated from|"
    r"switched from|superseded|stale)\b", re.IGNORECASE)

# --- standing exclusions ----------------------------------------------------
# Policy that predates any individual registry entry. Encoded here so a
# future entry cannot quietly adopt one of them.

#: MANO / SMPL / SMPL-X and derivatives are excluded from commercial
#: avatar output. The pattern is deliberately broad enough to catch
#: derivatives (smplx, smpl-x, manopth); narrowing it is a Lead decision,
#: and the failure direction is refusal, which is safe.
EXCLUDED_TECHNOLOGY_RE = re.compile(r"\b(smpl[a-z0-9_-]*|mano[a-z0-9_-]*)\b", re.IGNORECASE)
EXCLUDED_TECHNOLOGY_REASON = (
    "MANO / SMPL / SMPL-X and derivatives are excluded from commercial "
    "avatar output by standing policy; the body-model licences are "
    "research-only and do not grant commercial redistribution")

#: LPIPS weights derive from ImageNet-trained backbones, whose rights
#: posture is not settled. The model licence stays UNKNOWN; it may not be
#: claimed as verified.
IMAGENET_DERIVED_RE = re.compile(r"\blpips\b", re.IGNORECASE)
IMAGENET_DERIVED_REASON = (
    "LPIPS weights derive from ImageNet-trained backbones, so the model "
    "licence stays UNKNOWN and may not be claimed VERIFIED_PRIMARY_SOURCE")

#: Anthropometric datasets need primary-source rights verification before
#: they can become a dependency at all — so the record must at minimum
#: carry a dataset licence block rather than declaring it inapplicable.
ANTHROPOMETRIC_RE = re.compile(r"\b(ansur|anthropometr[a-z]*|caesar)\b", re.IGNORECASE)
ANTHROPOMETRIC_REASON = (
    "an anthropometric dataset needs primary-source rights verification; "
    "its dataset_license cannot be NOT_APPLICABLE")


class TechnologyRegistryError(Exception):
    """One or more technology records failed the registry gate.

    Carries `errors` so every violation is reported at once — the
    factory's standing discipline, and the same shape as
    `factory.licensing.LicensingError`.
    """

    def __init__(self, errors: Iterable[Any]):
        self.errors = list(errors)
        super().__init__("; ".join(
            e["message"] if isinstance(e, dict) else str(e) for e in self.errors))


# ---------------------------------------------------------------------------
# violations
# ---------------------------------------------------------------------------

def _violation(technology_id: str | None, rule: str, field: str,
               message: str) -> dict[str, str]:
    return {
        "technology_id": technology_id,
        "rule": rule,
        "field": field,
        "message": message,
    }


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_registry(registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict:
    """Read the registry, or refuse. Absent is a refusal, not an empty pass.

    Mirrors `factory.licensing.load_registry`. Accepts both the mapping
    form (`{"technologies": {"<id>": {...}}}`, which is how
    assets/REGISTRY.json is shaped) and the list form
    (`{"technologies": [{"technology_id": ..., ...}]}`), because the
    registry file is Lead-authored and this module must not dictate which
    of the two it picked.
    """
    path = Path(registry_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise TechnologyRegistryError([_violation(
            None, "REGISTRY_ABSENT", "$",
            f"technology registry not found at {path}; every technology "
            f"reference is refused until it is registered")]) from None
    except json.JSONDecodeError as exc:
        raise TechnologyRegistryError([_violation(
            None, "REGISTRY_MALFORMED", "$",
            f"technology registry at {path} is not valid JSON: {exc}")]) from None
    if not isinstance(data, dict):
        raise TechnologyRegistryError([_violation(
            None, "REGISTRY_MALFORMED", "$",
            f"technology registry at {path} must be a JSON object")])
    if not isinstance(data.get("technologies"), (dict, list)):
        raise TechnologyRegistryError([_violation(
            None, "REGISTRY_MALFORMED", "$.technologies",
            f"technology registry at {path} must carry a 'technologies' "
            f"object or array")])
    return data


def normalise(registry: dict) -> dict[str, dict]:
    """Both accepted registry shapes -> `{technology_id: record}`.

    A record in the mapping form may also carry `technology_id`; a
    disagreement between the key and the field is a filing error and is
    reported by `check`, not silently resolved here (the key wins for
    lookup so that the rest of the checks still run and every violation is
    reported in one pass).
    """
    technologies = registry.get("technologies")
    out: dict[str, dict] = {}
    if isinstance(technologies, dict):
        for tech_id, record in technologies.items():
            out[str(tech_id)] = record
        return out
    for index, record in enumerate(technologies or []):
        if isinstance(record, dict) and record.get("technology_id"):
            tech_id = str(record["technology_id"])
        else:
            tech_id = f"$.technologies[{index}]"
        out.setdefault(tech_id, record)
    return out


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _parse_utc(value: Any) -> datetime | None:
    """An aware UTC timestamp, or None. A naive string is not accepted:
    'when was this retrieved' with no zone is not an answer."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _parse_date_or_utc(value: Any) -> datetime | None:
    """`last_license_review` may be a plain date; `retrieved_utc` may not."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _normalise_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().rstrip("/").lower()


def _url_basename(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    return Path(urlsplit(value.strip()).path).name


def _licence_family(value: Any) -> str | None:
    """'AGPL-3.0-or-later' -> 'AGPL'. Coarse on purpose."""
    if not isinstance(value, str):
        return None
    match = _LICENCE_FAMILY_RE.search(value)
    if not match:
        return None
    family = match.group(1).upper()
    return re.sub(r"[\s-]+", "-", family)


def _is_network_copyleft(value: Any) -> bool:
    return bool(isinstance(value, str) and _NETWORK_COPYLEFT_RE.match(value.strip()))


def _is_strong_copyleft(value: Any) -> bool:
    text = value.strip() if isinstance(value, str) else ""
    if text.upper().startswith("LGPL"):
        # Weak copyleft. Whether dynamic linking clears it for a shipped
        # avatar component is a licence judgement this module is not
        # entitled to make; it is raised for the Lead instead of guessed.
        return False
    return bool(_STRONG_COPYLEFT_RE.match(text) or _NETWORK_COPYLEFT_RE.match(text))


def _adoption_rank(value: Any) -> int | None:
    if value in ADOPTION_LADDER:
        return ADOPTION_LADDER.index(value)
    return None


def review_age_days(record: dict, now: datetime | None = None) -> float | None:
    """How old the licence review is, in days, or None if undatable.

    Reported, never enforced here. What horizon makes a review stale is a
    policy value that is not derivable from anything this module can
    measure, so it is a caller-supplied `max_review_age_days` and its
    default is None (no expiry rule).
    """
    reviewed = _parse_date_or_utc(record.get("last_license_review"))
    if reviewed is None:
        return None
    moment = now or datetime.now(timezone.utc)
    return (moment - reviewed).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# licence block checks
# ---------------------------------------------------------------------------

def _check_licence_block(tech_id: str, field: str, block: Any,
                         code_evidence_url: str | None) -> list[dict]:
    problems: list[dict] = []
    if block is None:
        problems.append(_violation(
            tech_id, "LICENCE_BLOCK_MISSING", field,
            f"{field} is absent; a licence that was never looked at is "
            f"recorded as status UNKNOWN, not omitted"))
        return problems
    if not isinstance(block, dict):
        problems.append(_violation(
            tech_id, "LICENCE_BLOCK_MALFORMED", field,
            f"{field} must be an object with "
            f"{', '.join(LICENCE_BLOCK_REQUIRED_FIELDS)}"))
        return problems

    status_value = block.get("status")
    for key in LICENCE_BLOCK_REQUIRED_FIELDS:
        if block.get(key):
            continue
        # NOT_APPLICABLE IS AN ANSWER, AND ITS ANSWER IS "there is none".
        #
        # This status was introduced as "a positive, reviewed claim that
        # no such artifact exists" -- Blender ships no trained weights,
        # and saying so is a finding. But the required-field loop still
        # demanded a non-empty `license` string, so the only way to
        # record it was to invent a licence name for a licence that does
        # not exist. A reviewer and a retrieval date are still required,
        # so "there is no model here" remains somebody's signed
        # statement rather than a blank; only the licence NAME may be
        # null, and only under this one status.
        # UNKNOWN means we have no name to write down. UNVERIFIED is the
        # status that DOES require one: it means somebody wrote a
        # licence down and nobody confirmed it, so the claim has to be
        # visible in order to be checkable later. The ladder is:
        #
        #   VERIFIED_PRIMARY_SOURCE  name + re-openable evidence
        #   UNVERIFIED               name, unconfirmed
        #   UNKNOWN                  no name -- we claim nothing
        #   NOT_APPLICABLE           no name -- there is none
        #
        # Both no-name statuses still require a reviewer and a retrieval
        # date, so each remains somebody's signed statement rather than
        # a blank, and both cap adoption exactly as before.
        if key == "license" and status_value in ("NOT_APPLICABLE", "UNKNOWN"):
            continue
        problems.append(_violation(
            tech_id, "LICENCE_FIELD_MISSING", f"{field}.{key}",
            f"{field}.{key} is empty; every licence block records what "
            f"the licence is, how sure we are, who checked and when"))

    status = block.get("status")
    if status is not None and status not in LICENCE_STATUSES:
        problems.append(_violation(
            tech_id, "LICENCE_STATUS_UNKNOWN_VALUE", f"{field}.status",
            f"{field}.status is {status!r}; expected one of "
            f"{', '.join(LICENCE_STATUSES)}"))

    if block.get("retrieved_utc") and _parse_utc(block.get("retrieved_utc")) is None:
        problems.append(_violation(
            tech_id, "RETRIEVED_UTC_UNPARSEABLE", f"{field}.retrieved_utc",
            f"{field}.retrieved_utc is {block.get('retrieved_utc')!r}; an "
            f"ISO-8601 timestamp WITH a timezone is required, because a "
            f"retrieval date is the only thing that makes a stale licence "
            f"note visible (AutoRemesher relicensed GPL -> MIT at 1.0)"))

    if status == "VERIFIED_PRIMARY_SOURCE":
        # A LICENCE READ OFF DISK IS STILL A PRIMARY SOURCE -- often a
        # better one. Blender's licence was read from `license/license.md`
        # SHIPPED INSIDE the pinned 4.5.12 build, and its 25 bundled
        # dependency families from the `licenses.json` beside it. That is
        # stronger evidence about THIS build than blender.org, which in
        # any case returned HTTP 403 to the session that tried it.
        #
        # The rule stands -- a verification nobody can re-open is an
        # assertion -- so exactly one of the two must be present, and
        # `evidence_path` has to be re-openable in the same way a URL is.
        if not block.get("evidence_url") and not block.get("evidence_path"):
            problems.append(_violation(
                tech_id, "VERIFIED_WITHOUT_EVIDENCE", f"{field}.evidence_url",
                f"{field} claims VERIFIED_PRIMARY_SOURCE with neither an "
                f"evidence_url nor an evidence_path; a verification nobody "
                f"can re-open is an assertion, not evidence"))
        if field in DERIVED_ARTIFACT_BLOCKS:
            problems.extend(_check_top_level_licence_misuse(
                tech_id, field, block, code_evidence_url))
    return problems


def _check_top_level_licence_misuse(tech_id: str, field: str, block: dict,
                                    code_evidence_url: str | None) -> list[dict]:
    """A repository's top-level licence never satisfies a model or dataset
    field. Two mechanical detections, because either alone is evadable."""
    problems: list[dict] = []
    evidence_url = _normalise_url(block.get("evidence_url"))

    if evidence_url and code_evidence_url and evidence_url == code_evidence_url:
        problems.append(_violation(
            tech_id, "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY", f"{field}.evidence_url",
            f"{field} is VERIFIED_PRIMARY_SOURCE against the SAME evidence "
            f"as code_license; a repository's top-level licence never "
            f"covers the weights or the training data, which are separately "
            f"licensed artifacts"))

    # `evidence_path` is checked with exactly the same suspicion as
    # `evidence_url`. Allowing a licence to be verified from disk must
    # not open a second door to the substitution this function exists to
    # catch -- pointing a MODEL or DATASET block at a repository's
    # top-level licence file is the commonest way an unread licence
    # reads as verified, and a local path is not less capable of it.
    if _TOP_LEVEL_LICENCE_FILE.match(_url_basename(block.get("evidence_path"))):
        problems.append(_violation(
            tech_id, "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY",
            f"{field}.evidence_path",
            f"{field} is VERIFIED_PRIMARY_SOURCE against "
            f"{block.get('evidence_path')!r}, which is a repository's "
            f"top-level licence file; it never covers separately licensed "
            f"weights or training data"))

    if _TOP_LEVEL_LICENCE_FILE.match(_url_basename(block.get("evidence_url"))):
        problems.append(_violation(
            tech_id, "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY", f"{field}.evidence_url",
            f"{field} is verified against {_url_basename(block.get('evidence_url'))!r}, "
            f"a repository top-level licence file; the model or dataset "
            f"licence must come from its own primary source"))

    satisfied_by = str(block.get("satisfied_by") or "").strip().lower()
    if satisfied_by in ("repository_license", "repository_licence",
                        "code_license", "code_licence", "top_level_license",
                        "top_level_licence"):
        problems.append(_violation(
            tech_id, "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY", f"{field}.satisfied_by",
            f"{field}.satisfied_by names the repository licence; that is "
            f"exactly the substitution this rule refuses"))
    return problems


# ---------------------------------------------------------------------------
# record check
# ---------------------------------------------------------------------------

def _licence_blocks(record: dict) -> list[tuple[str, Any]]:
    """Every licence block in the record, named by its field path."""
    blocks: list[tuple[str, Any]] = [(f, record.get(f)) for f in NAMED_LICENCE_BLOCKS]
    deps = record.get("dependency_licenses")
    if isinstance(deps, list):
        for i, dep in enumerate(deps):
            blocks.append((f"dependency_licenses[{i}]", dep))
    return blocks


def _unclear_blocks(record: dict) -> list[str]:
    """The field paths whose licence status is UNKNOWN or UNVERIFIED."""
    return [field for field, block in _licence_blocks(record)
            if isinstance(block, dict) and block.get("status") in UNCLEAR_STATUSES]


def check_record(tech_id: str, record: Any) -> list[dict]:
    """Every violation in one record, all at once."""
    problems: list[dict] = []

    if not isinstance(record, dict):
        return [_violation(tech_id, "RECORD_MALFORMED", "$",
                           f"technology {tech_id!r} record must be a JSON object")]

    if not TECHNOLOGY_ID_RE.match(tech_id):
        problems.append(_violation(
            tech_id, "TECHNOLOGY_ID_MALFORMED", "$.technology_id",
            f"technology id {tech_id!r} must match {TECHNOLOGY_ID_RE.pattern}"))
    declared_id = record.get("technology_id")
    if declared_id is not None and str(declared_id) != tech_id:
        problems.append(_violation(
            tech_id, "TECHNOLOGY_ID_MISMATCH", "$.technology_id",
            f"record is filed under {tech_id!r} but declares "
            f"{declared_id!r}; that is a filing error, not a rename"))

    for field in REQUIRED_RECORD_FIELDS:
        if field not in record:
            problems.append(_violation(
                tech_id, "FIELD_MISSING", f"$.{field}",
                f"{field} is absent; the registry answers this question for "
                f"every technology or it answers it for none"))

    classification = record.get("classification")
    if classification is not None and classification not in CLASSIFICATIONS:
        problems.append(_violation(
            tech_id, "CLASSIFICATION_UNKNOWN_VALUE", "$.classification",
            f"classification is {classification!r}; expected one of "
            f"{', '.join(CLASSIFICATIONS)}"))

    adoption = record.get("adoption_status")
    if adoption is not None and adoption not in ADOPTION_STATUSES:
        problems.append(_violation(
            tech_id, "ADOPTION_STATUS_UNKNOWN_VALUE", "$.adoption_status",
            f"adoption_status is {adoption!r}; expected one of "
            f"{', '.join(ADOPTION_STATUSES)}"))

    contamination = record.get("contamination_risk")
    if contamination is not None and contamination not in CONTAMINATION_RISKS:
        problems.append(_violation(
            tech_id, "CONTAMINATION_RISK_UNKNOWN_VALUE", "$.contamination_risk",
            f"contamination_risk is {contamination!r}; expected one of "
            f"{', '.join(CONTAMINATION_RISKS)}"))

    commercial = record.get("commercial_use")
    if commercial is not None and commercial not in COMMERCIAL_USE_VALUES:
        problems.append(_violation(
            tech_id, "COMMERCIAL_USE_UNKNOWN_VALUE", "$.commercial_use",
            f"commercial_use is {commercial!r}; expected one of "
            f"{', '.join(COMMERCIAL_USE_VALUES)}"))

    canonical = record.get("canonical_output_dependency")
    if canonical is not None and not isinstance(canonical, bool):
        problems.append(_violation(
            tech_id, "CANONICAL_FLAG_NOT_BOOLEAN", "$.canonical_output_dependency",
            f"canonical_output_dependency is {canonical!r}; it is a boolean, "
            f"and a truthy string is not a decision"))
        canonical = None

    supported_os = record.get("supported_os")
    if supported_os is not None and (not isinstance(supported_os, list) or not supported_os):
        problems.append(_violation(
            tech_id, "SUPPORTED_OS_MALFORMED", "$.supported_os",
            "supported_os must be a non-empty array"))

    deps = record.get("dependency_licenses")
    if deps is not None and not isinstance(deps, list):
        problems.append(_violation(
            tech_id, "DEPENDENCY_LICENSES_MALFORMED", "$.dependency_licenses",
            "dependency_licenses must be an array (empty means 'checked, "
            "none', which is a different claim from absent)"))

    if record.get("last_license_review") and \
            _parse_date_or_utc(record.get("last_license_review")) is None:
        problems.append(_violation(
            tech_id, "LAST_REVIEW_UNPARSEABLE", "$.last_license_review",
            f"last_license_review is {record.get('last_license_review')!r}; "
            f"an ISO-8601 date or timestamp is required"))

    code_block = record.get("code_license")
    code_evidence_url = _normalise_url(
        code_block.get("evidence_url") if isinstance(code_block, dict) else None)

    for field, block in _licence_blocks(record):
        if field.startswith("dependency_licenses") and isinstance(block, dict) \
                and not block.get("component"):
            problems.append(_violation(
                tech_id, "DEPENDENCY_COMPONENT_MISSING", f"$.{field}.component",
                f"{field} does not name the component it covers; 'a "
                f"dependency' is not identifiable and libigl's AGPL exposure "
                f"is exactly one named path (include/igl/copyleft/tetgen)"))
        problems.extend(_check_licence_block(tech_id, field, block, code_evidence_url))

    problems.extend(_check_enforcement_rule(tech_id, record, canonical, adoption))
    problems.extend(_check_classification_coherence(tech_id, record, canonical,
                                                    classification))
    problems.extend(_check_dependency_dominance(tech_id, record, canonical))
    problems.extend(_check_canonical_requirements(tech_id, record, canonical))
    problems.extend(_check_standing_exclusions(tech_id, record, canonical, adoption))
    problems.extend(_check_note_staleness(tech_id, record))
    return problems


def _check_enforcement_rule(tech_id: str, record: dict, canonical: Any,
                            adoption: Any) -> list[dict]:
    """THE RULE. Any licence field UNKNOWN or UNVERIFIED caps
    adoption_status at RESEARCH and forces canonical_output_dependency
    false."""
    unclear = _unclear_blocks(record)
    if not unclear:
        return []
    problems: list[dict] = []
    named = ", ".join(unclear)
    cap_rank = ADOPTION_LADDER.index(ADOPTION_CAP_WHEN_UNCLEAR)
    rank = _adoption_rank(adoption)
    if rank is not None and rank > cap_rank:
        problems.append(_violation(
            tech_id, "UNCLEAR_LICENCE_CAPS_ADOPTION", "$.adoption_status",
            f"adoption_status is {adoption!r} while {named} is unclear; an "
            f"unread licence caps adoption at "
            f"{ADOPTION_CAP_WHEN_UNCLEAR}. The hosted generation provider's "
            f"vendor terms were never read and five rights clauses fail "
            f"closed to this day"))
    if canonical is True:
        problems.append(_violation(
            tech_id, "UNCLEAR_LICENCE_FORBIDS_CANONICAL",
            "$.canonical_output_dependency",
            f"canonical_output_dependency is true while {named} is unclear; "
            f"canonical output may not depend on a licence nobody has read"))
    return problems


def _check_classification_coherence(tech_id: str, record: dict, canonical: Any,
                                    classification: Any) -> list[dict]:
    problems: list[dict] = []
    if classification in SHIPPING_CLASSIFICATIONS and canonical is False:
        problems.append(_violation(
            tech_id, "SHIPPED_COMPONENT_MUST_BE_CANONICAL",
            "$.canonical_output_dependency",
            f"classification is {classification} — it travels inside the "
            f"avatar — yet canonical_output_dependency is false; that "
            f"combination exempts a shipped component from the commercial "
            f"clearance and vendor-pin rules, which is the hole, not an "
            f"exception"))
    if classification in PLATFORM_REQUIRED_CLASSIFICATIONS:
        # THE EXEMPTION IS A POSITIVE CLAIM, NOT A GAP. A platform
        # component escapes the canonical clearance and vendor-pin rules
        # only by asserting, in the record, that we never redistribute
        # it -- which is the whole reason those rules do not apply.
        if record.get("redistributed_by_us") is not False:
            problems.append(_violation(
                tech_id, "PLATFORM_COMPONENT_MUST_DISCLAIM_REDISTRIBUTION",
                "$.redistributed_by_us",
                f"classification is {classification}, which exempts this "
                f"record from the commercial-clearance and vendor-pin "
                f"rules on the grounds that we never hand it to a buyer "
                f"-- so it must say so: redistributed_by_us must be "
                f"explicitly false. An exemption nobody asserted is a "
                f"hole"))
        if canonical is True:
            problems.append(_violation(
                tech_id, "PLATFORM_COMPONENT_IS_NOT_OURS_TO_CLEAR",
                "$.canonical_output_dependency",
                f"classification is {classification} and "
                f"canonical_output_dependency is true; canonical "
                f"clearance is a claim about what WE are entitled to "
                f"ship, and a component each party obtains from the "
                f"platform under their own acceptance of its terms is "
                f"not ours to clear"))

    if classification in NEVER_CANONICAL_CLASSIFICATIONS and canonical is True:
        problems.append(_violation(
            tech_id, "CLASSIFICATION_CANNOT_BE_CANONICAL",
            "$.canonical_output_dependency",
            f"classification {classification} cannot be a canonical output "
            f"dependency; a reference that has not been adopted and a "
            f"test-only dependency do not shape canonical output"))
    return problems


def _check_dependency_dominance(tech_id: str, record: dict,
                                canonical: Any) -> list[dict]:
    """The libigl finding. libigl is MPL-2.0, but bounded biharmonic
    weights need a tetrahedralisation and include/igl/copyleft/tetgen
    requires accepting AGPLv3 — TetGen is dual-licensed and commercial use
    otherwise needs a paid WIAS licence. So a record whose code_license
    reads clear while a dependency is AGPL must NOT read as clear."""
    deps = record.get("dependency_licenses")
    if not isinstance(deps, list):
        return []
    copyleft: list[str] = []
    for i, dep in enumerate(deps):
        if not isinstance(dep, dict):
            continue
        if _is_strong_copyleft(dep.get("license")):
            component = dep.get("component") or f"dependency_licenses[{i}]"
            copyleft.append(f"{component} ({dep.get('license')})")
    if not copyleft:
        return []

    problems: list[dict] = []
    named = ", ".join(copyleft)
    network = any(_is_network_copyleft(dep.get("license"))
                  for dep in deps if isinstance(dep, dict))

    if record.get("commercial_use") == "yes":
        problems.append(_violation(
            tech_id, "COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY",
            "$.commercial_use",
            f"commercial_use is an unqualified 'yes' while a dependency is "
            f"copyleft: {named}. The parent's own licence does not clear the "
            f"dependency's — record QUALIFIED and say what the qualification "
            f"is (for libigl's BBW path that is a paid WIAS licence for "
            f"TetGen, or accepting "
            f"{'AGPLv3' if network else 'the GPL'})"))

    if canonical is True and not _has_evidence_kind(record, EVIDENCE_COMMERCIAL_GRANT):
        problems.append(_violation(
            tech_id, "COPYLEFT_DEPENDENCY_NOT_CLEARED",
            "$.canonical_output_dependency",
            f"canonical_output_dependency is true with a copyleft "
            f"dependency ({named}) and no evidence entry of kind "
            f"{EVIDENCE_COMMERCIAL_GRANT}; a purchased commercial grant is "
            f"the only thing that clears this and it has to be on file"))
    return problems


def _has_evidence_kind(record: dict, kind: str) -> bool:
    evidence = record.get("evidence")
    if not isinstance(evidence, list):
        return False
    return any(isinstance(e, dict) and e.get("kind") == kind for e in evidence)


def _check_canonical_requirements(tech_id: str, record: dict,
                                  canonical: Any) -> list[dict]:
    """canonical_output_dependency true means the licence must be
    commercially clear AND the technology must be vendored and hash-pinned
    the way vendor/blender-mcp/ is."""
    if canonical is not True:
        return []
    problems: list[dict] = []

    if record.get("commercial_use") != "yes":
        problems.append(_violation(
            tech_id, "CANONICAL_REQUIRES_COMMERCIAL_CLEARANCE", "$.commercial_use",
            f"canonical_output_dependency is true while commercial_use is "
            f"{record.get('commercial_use')!r}; canonical output is sold, so "
            f"only an unqualified 'yes' supports it"))

    if not record.get("pinned_version"):
        problems.append(_violation(
            tech_id, "CANONICAL_REQUIRES_PIN", "$.pinned_version",
            "canonical_output_dependency is true with no pinned_version; "
            "an unpinned dependency makes canonical output irreproducible"))

    vendor_pins = [e for e in (record.get("evidence") or [])
                   if isinstance(e, dict) and e.get("kind") == EVIDENCE_VENDOR_PIN]
    if not vendor_pins:
        problems.append(_violation(
            tech_id, "CANONICAL_REQUIRES_VENDOR_PIN", "$.evidence",
            f"canonical_output_dependency is true with no evidence entry of "
            f"kind {EVIDENCE_VENDOR_PIN}; it must be vendored and "
            f"hash-pinned the way vendor/blender-mcp/ is, and prose does not "
            f"substitute for a hash"))
    for i, pin in enumerate(vendor_pins):
        if not _SHA256_RE.match(str(pin.get("sha256") or "")):
            problems.append(_violation(
                tech_id, "VENDOR_PIN_NOT_HASHED", f"$.evidence[{i}].sha256",
                f"the {EVIDENCE_VENDOR_PIN} evidence carries no 64-hex "
                f"sha256; an unhashed pin is a filename"))
        path = str(pin.get("path") or "")
        if not path.replace("\\", "/").startswith("vendor/"):
            problems.append(_violation(
                tech_id, "VENDOR_PIN_NOT_VENDORED", f"$.evidence[{i}].path",
                f"the {EVIDENCE_VENDOR_PIN} evidence path {path!r} is not "
                f"under vendor/; a canonical dependency lives in the tree at "
                f"an immutable pin, not wherever it was installed"))

    if record.get("contamination_risk") in CONTAMINATION_BLOCKS_CANONICAL:
        problems.append(_violation(
            tech_id, "CONTAMINATION_RISK_BLOCKS_CANONICAL", "$.contamination_risk",
            f"contamination_risk is "
            f"{record.get('contamination_risk')!r} and "
            f"canonical_output_dependency is true; an unquantified or high "
            f"contamination risk fails closed"))
    return problems


def _check_standing_exclusions(tech_id: str, record: dict, canonical: Any,
                               adoption: Any) -> list[dict]:
    """Policy that predates any individual entry."""
    problems: list[dict] = []
    haystack = " ".join(str(record.get(k) or "") for k in
                        ("name", "source_url", "role_in_factory", "notes"))
    haystack = f"{tech_id} {haystack}"

    if EXCLUDED_TECHNOLOGY_RE.search(haystack):
        if canonical is True:
            problems.append(_violation(
                tech_id, "STANDING_EXCLUSION_NOT_CANONICAL",
                "$.canonical_output_dependency",
                f"{EXCLUDED_TECHNOLOGY_REASON}; canonical_output_dependency "
                f"must be false"))
        if adoption == "ACCEPTED":
            problems.append(_violation(
                tech_id, "STANDING_EXCLUSION_NOT_ACCEPTED", "$.adoption_status",
                f"{EXCLUDED_TECHNOLOGY_REASON}; adoption_status ACCEPTED is "
                f"refused — RESEARCH or REJECTED are the available answers"))

    if IMAGENET_DERIVED_RE.search(haystack):
        model = record.get("model_license")
        status = model.get("status") if isinstance(model, dict) else None
        if status != "UNKNOWN":
            problems.append(_violation(
                tech_id, "IMAGENET_DERIVED_MODEL_STAYS_UNKNOWN",
                "$.model_license.status",
                f"model_license.status is {status!r}; "
                f"{IMAGENET_DERIVED_REASON}"))

    if ANTHROPOMETRIC_RE.search(haystack):
        dataset = record.get("dataset_license")
        status = dataset.get("status") if isinstance(dataset, dict) else None
        if status == "NOT_APPLICABLE":
            problems.append(_violation(
                tech_id, "ANTHROPOMETRIC_DATASET_LICENCE_REQUIRED",
                "$.dataset_license.status",
                ANTHROPOMETRIC_REASON))
    return problems


def _check_note_staleness(tech_id: str, record: dict) -> list[dict]:
    """The AutoRemesher finding. It relicensed GPL -> MIT at 1.0 with the
    MIT-incompatible dependencies reimplemented, so a note still calling it
    GPL is stale. A note naming a licence family the structured record does
    not carry is refused unless the note marks that mention as historical."""
    notes = record.get("notes")
    if not isinstance(notes, str) or not notes.strip():
        return []
    if _HISTORICAL_QUALIFIER_RE.search(notes):
        return []

    declared: set[str] = set()
    for _field, block in _licence_blocks(record):
        if isinstance(block, dict):
            family = _licence_family(block.get("license"))
            if family:
                declared.add(family)

    problems: list[dict] = []
    seen: set[str] = set()
    for match in _LICENCE_FAMILY_RE.finditer(notes):
        family = re.sub(r"[\s-]+", "-", match.group(1).upper())
        if family in declared or family in seen:
            continue
        seen.add(family)
        problems.append(_violation(
            tech_id, "NOTE_LICENCE_NOT_IN_RECORD", "$.notes",
            f"notes name {match.group(1)!r} but no licence block in this "
            f"record carries that family ({', '.join(sorted(declared)) or 'none'}); "
            f"either the record is wrong or the note is stale. AutoRemesher "
            f"relicensed GPL -> MIT at 1.0, so a note calling it GPL is "
            f"stale — mark a historical mention as such"))
    return problems


# ---------------------------------------------------------------------------
# registry-level checks
# ---------------------------------------------------------------------------

def check(registry: dict) -> list[dict]:
    """Every violation in the whole registry, all at once. `[]` is the
    only pass."""
    problems: list[dict] = []
    if not isinstance(registry, dict):
        return [_violation(None, "REGISTRY_MALFORMED", "$",
                           "a technology registry must be a JSON object")]

    version = registry.get("schema_version")
    if version != SCHEMA_VERSION:
        problems.append(_violation(
            None, "REGISTRY_SCHEMA_VERSION", "$.schema_version",
            f"registry schema_version is {version!r}; expected "
            f"{SCHEMA_VERSION!r}"))

    raw = registry.get("technologies")
    # `load_registry` refuses this shape on the way in, but `check` is also
    # called on registries built in memory, and there it returned a silent
    # empty pass -- an absent container reading as "nothing to refuse" is
    # the precise failure this module exists to prevent. Found by the
    # hostile fixture, not by review.
    if not isinstance(raw, (dict, list)):
        problems.append(_violation(
            None, "REGISTRY_MALFORMED", "$.technologies",
            f"'technologies' is {type(raw).__name__}; it must be an object "
            f"or an array. An absent container is a refusal, never an "
            f"empty pass"))
        return problems

    if isinstance(raw, list):
        seen: set[str] = set()
        for i, record in enumerate(raw):
            if not isinstance(record, dict):
                continue
            tech_id = record.get("technology_id")
            if not tech_id:
                problems.append(_violation(
                    None, "TECHNOLOGY_ID_MISSING", f"$.technologies[{i}]",
                    "an array-form registry entry carries no technology_id"))
                continue
            if tech_id in seen:
                problems.append(_violation(
                    str(tech_id), "TECHNOLOGY_ID_DUPLICATE",
                    f"$.technologies[{i}].technology_id",
                    f"technology id {tech_id!r} appears more than once; the "
                    f"later record would silently shadow the earlier one"))
            seen.add(str(tech_id))

    for tech_id, record in normalise(registry).items():
        problems.extend(check_record(tech_id, record))
    return problems


def check_registry_file(registry_path: str | Path = DEFAULT_REGISTRY_PATH
                        ) -> list[dict]:
    """Load and check. A missing registry is a violation, not an empty pass."""
    try:
        registry = load_registry(registry_path)
    except TechnologyRegistryError as exc:
        return list(exc.errors)
    return check(registry)


def require_clean(registry: dict) -> None:
    """Raise TechnologyRegistryError carrying every violation, or return."""
    problems = check(registry)
    if problems:
        raise TechnologyRegistryError(problems)


# ---------------------------------------------------------------------------
# the enforcement point
# ---------------------------------------------------------------------------

def check_technology_references(
    technology_ids: Iterable[str],
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    *,
    for_canonical_output: bool = False,
) -> None:
    """Refuse any technology reference that is not registered and clear.

    The direct counterpart of `factory.licensing.check_asset_references`,
    and the reason this module exists rather than a document: an
    unregistered technology is REFUSED, never skipped. With
    `for_canonical_output=True` the reference must additionally be an
    adopted, commercially clear, hash-pinned canonical dependency.

    Returns None when every reference clears (the empty case passes
    trivially). Raises TechnologyRegistryError naming every offending
    reference otherwise.
    """
    path = Path(registry_path)
    try:
        registry = load_registry(path)
    except TechnologyRegistryError as exc:
        raise TechnologyRegistryError(exc.errors) from None
    records = normalise(registry)

    errors: list[dict] = []
    for tech_id in technology_ids:
        record = records.get(tech_id)
        if record is None:
            errors.append(_violation(
                tech_id, "TECHNOLOGY_UNREGISTERED", "$",
                f"technology {tech_id!r} has no record in {path}; "
                f"third-party technologies are refused until registered"))
            continue
        if not isinstance(record, dict):
            errors.append(_violation(
                tech_id, "RECORD_MALFORMED", "$",
                f"technology {tech_id!r} record in {path} must be an object"))
            continue

        record_problems = check_record(tech_id, record)
        if record_problems:
            errors.extend(record_problems)
            continue

        if record.get("adoption_status") == "REJECTED":
            errors.append(_violation(
                tech_id, "TECHNOLOGY_REJECTED", "$.adoption_status",
                f"technology {tech_id!r} was evaluated and REJECTED; "
                f"referencing it again does not re-open that decision"))
        if for_canonical_output and record.get("canonical_output_dependency") is not True:
            errors.append(_violation(
                tech_id, "NOT_A_CANONICAL_DEPENDENCY",
                "$.canonical_output_dependency",
                f"technology {tech_id!r} is referenced by canonical output "
                f"but is not declared a canonical_output_dependency"))
    if errors:
        raise TechnologyRegistryError(errors)


# ---------------------------------------------------------------------------
# the refusal matrix — evidence that each guard has been seen to fire
# ---------------------------------------------------------------------------

def build_refusal_matrix(fixtures: Iterable[tuple[str, dict]],
                         *, generated_by: str = "factory.techreg") -> dict:
    """Run `check` over named hostile fixtures and record what each one
    was refused for. A guard nobody has seen fire is a guard nobody should
    trust, so this is a produced artifact and not a claim in prose."""
    rows = []
    for name, registry in fixtures:
        problems = check(registry)
        rows.append({
            "fixture": name,
            "refused": bool(problems),
            "rules": sorted({p["rule"] for p in problems}),
            "violations": problems,
        })
    return {
        "schema_version": "af-technology-refusal-matrix/1",
        "generated_by": generated_by,
        "enforcement_rule": (
            "any licence field UNKNOWN or UNVERIFIED caps adoption_status at "
            f"{ADOPTION_CAP_WHEN_UNCLEAR} and forces "
            "canonical_output_dependency false; a repository's top-level "
            "licence never satisfies a model or dataset field"),
        "fixtures_refused": sum(1 for r in rows if r["refused"]),
        "fixtures_total": len(rows),
        "rules_exercised": sorted({rule for r in rows for rule in r["rules"]}),
        "matrix": rows,
    }


# ---------------------------------------------------------------------------
# CLI: check | show | list
# ---------------------------------------------------------------------------

def _summarise(tech_id: str, record: Any) -> dict:
    if not isinstance(record, dict):
        return {"technology_id": tech_id, "malformed": True}
    return {
        "technology_id": tech_id,
        "name": record.get("name"),
        "classification": record.get("classification"),
        "adoption_status": record.get("adoption_status"),
        "canonical_output_dependency": record.get("canonical_output_dependency"),
        "commercial_use": record.get("commercial_use"),
        "unclear_licence_fields": _unclear_blocks(record),
        "review_age_days": review_age_days(record),
        "clean": not check_record(tech_id, record),
    }


def main(argv: list[str] | None = None) -> int:
    """`check | show | list`. JSON on stdout. Exit 0 clean / 1 refused /
    2 usage or internal error — the factory CLI's convention."""
    parser = argparse.ArgumentParser(
        prog="factory tech",
        description="third-party technology registry: licence and adoption gate")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH),
                        help="path to the technology registry JSON")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="report every registry violation at once")
    p_show = sub.add_parser("show", help="print one technology's record")
    p_show.add_argument("technology_id")
    sub.add_parser("list", help="summarise every registered technology")

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:            # argparse already printed usage
        return 2 if exc.code else 0

    if args.command == "check":
        problems = check_registry_file(args.registry)
        print(json.dumps({
            "status": "clean" if not problems else "refused",
            "registry": args.registry,
            "violation_count": len(problems),
            "violations": problems,
        }, indent=2))
        return 0 if not problems else 1

    try:
        registry = load_registry(args.registry)
    except TechnologyRegistryError as exc:
        print(json.dumps({"status": "refused", "registry": args.registry,
                          "violations": exc.errors}, indent=2))
        return 1
    records = normalise(registry)

    if args.command == "show":
        record = records.get(args.technology_id)
        if record is None:
            print(json.dumps({
                "status": "refused",
                "registry": args.registry,
                "violations": [_violation(
                    args.technology_id, "TECHNOLOGY_UNREGISTERED", "$",
                    f"technology {args.technology_id!r} has no record in "
                    f"{args.registry}")]}, indent=2))
            return 1
        problems = check_record(args.technology_id, record)
        print(json.dumps({
            "status": "clean" if not problems else "refused",
            "technology_id": args.technology_id,
            "record": record,
            "violations": problems,
        }, indent=2))
        return 0 if not problems else 1

    if args.command == "list":
        rows = [_summarise(tech_id, record) for tech_id, record in
                sorted(records.items())]
        print(json.dumps({
            "status": "clean" if all(r.get("clean") for r in rows) else "refused",
            "registry": args.registry,
            "count": len(rows),
            "technologies": rows,
        }, indent=2))
        return 0 if all(r.get("clean") for r in rows) else 1

    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
