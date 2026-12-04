"""AF-R14 REFERENCE_COVERAGE — the gate that stops the compression.

The failure this gate exists to prevent, in one sentence from the
brief: the Factory compresses beautiful artwork into a handful of
measurements at intake, and from then on every Blender stage optimises
numbers because numbers are all it can still see. `scale_arm(1.327)`
cannot notice the deltoid died.

So the gate asks a stage two questions, at two moments.

BEFORE A STAGE STARTS — `before_stage`

    Is 100% of the applicable canonical reference mapped to at least
    one design feature, or explicitly NOT_APPLICABLE with a reason?

    An image nothing points at is how a reference silently
    disappears. `docs/r13/ZYVRAX-VISUAL-PACKET.md` — the deliverable
    of the one lane commissioned to put the sheet beside the result —
    does not exist, and nothing noticed, because nothing was checking.

BEFORE A STAGE PASSES — `before_pass`

    Does every feature the stage CLAIMS TO AUTHOR cite the references
    controlling it, and carry matching visual evidence?

    `agents/tasks/z-blender-1.json` — the manifest for the lane that
    moved about 5,000 vertices — pins seven markdown files and ZERO
    images, and its `required_outputs` are two JSON files and no PNG.
    It finished green while citing no picture, and its own report
    records the deltoid cap getting worse. Under this gate it could
    not have finished at all.

A FAIL sends the stage back around in Blender. Never onward to Unity,
never to Gary. A gate that has never failed has never been tested, and
this one is EXPECTED to fail its first run: `features.py` records nine
reference-grounded features out of thirty-two.

WHAT THE GATE WILL NOT DO

It will not accept an origin a claimant asserts. A claim naming
`REFERENCE_PIXEL` for a feature the register grades `ANATOMY_PRIOR` is
a FAIL with the register's verdict quoted back — the same stance
criterion 7 takes. Nothing here upgrades a prior to make a total look
better, and nothing here is relaxed to let a stage through.
"""

from __future__ import annotations

from enum import Enum

from factory.limbref import features as feat
from factory.limbref import sourcelock
from factory.limbref.authority import regions_with_no_primary_view
from factory.limbref.contracts import (
    CoverageState,
    LimbRefError,
    Origin,
    digest,
)

COVERAGE_VERSION = "af-limbref-coverage-0.1.0"

__all__ = [
    "COVERAGE_VERSION", "Verdict", "CoverageError", "claim",
    "before_stage", "before_pass", "FAIL_ROUTING",
]


class CoverageError(LimbRefError):
    """A coverage claim is malformed."""


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


FAIL_ROUTING: dict = {
    "on_fail": "the stage goes BACK AROUND IN BLENDER.",
    "never": [
        "never onward to Unity",
        "never to Gary for a visual test",
        "never 'pass with a note'",
    ],
    "why": "a stage that cannot cite the reference controlling a "
           "feature it authored has authored it from something else, "
           "and the something else is a number. That is the "
           "compression this gate exists to interrupt.",
    "unevaluable_is_fail": "a criterion that could not be evaluated "
                           "counts as FAIL, never as a pass — the "
                           "same rule the reference-grounding gate's "
                           "verdict section states and the QA lanes "
                           "take.",
}


def claim(feature_id: str, *, cites, visual_evidence,
          asserted_origin=None) -> dict:
    """One stage's claim that it authored a feature.

    `cites` are source-lock ids. `visual_evidence` are (label, sha256)
    pairs for images the stage PRODUCED showing the feature it
    authored — a render, a comparison board, a crop. Digests, not
    paths: `builds/` is gitignored and a path proves nothing survived.
    """
    cites = tuple(cites)
    evidence = tuple((str(a), str(b)) for a, b in visual_evidence)
    if not feature_id:
        raise CoverageError("a claim must name a feature")
    for label, sha in evidence:
        if len(sha) != 64 or not all(c in "0123456789abcdef"
                                     for c in sha.lower()):
            raise CoverageError(
                f"visual evidence {label!r} carries {sha!r}, which is "
                f"not a sha256. A path is not evidence: builds/ is "
                f"gitignored and a path can outlive its file.")
    return {
        "feature": feature_id,
        "cites": cites,
        "visual_evidence": evidence,
        "asserted_origin": (Origin(asserted_origin).value
                            if asserted_origin else None),
    }


def _verdict(state: Verdict, reasons, **extra) -> dict:
    record = {
        "coverage_version": COVERAGE_VERSION,
        "verdict": state.value,
        "reasons": list(reasons),
        **extra,
    }
    if state is Verdict.FAIL:
        record["routing"] = FAIL_ROUTING
    record["digest"] = digest({k: v for k, v in record.items()
                               if k != "digest"})
    return record


# ---------------------------------------------------------------------
# Before a stage starts
# ---------------------------------------------------------------------


def before_stage(stage: str, *, will_author=()) -> dict:
    """Refuse to let a stage begin against an unmapped reference set.

    Checks, in order:
      1. every canonical source is MAPPED or NOT_APPLICABLE-with-a-
         reason;
      2. every feature the stage says it will author is registered;
      3. no feature it will author sits in a region NO VIEW is
         PRIMARY for without the stage having been told so.

    (3) is a WARNING rather than a refusal, deliberately. A stage is
    allowed to author the thumb — somebody has to — but it must be
    told, before it starts, that it is authoring rather than
    reproducing. Refusing would only mean the thumb never gets built.
    """
    reasons: list[str] = []
    warnings: list[str] = []

    unmapped = sourcelock.unmapped_sources()
    if unmapped:
        reasons.append(
            "these canonical sources are UNMAPPED: "
            + ", ".join(s["id"] for s in unmapped))

    for s in sourcelock.SOURCE_LOCK:
        if (s["coverage"] is CoverageState.NOT_APPLICABLE
                and not s.get("na_reason")):
            reasons.append(
                f"{s['id']} is NOT_APPLICABLE with no reason")

    unknown = [f for f in will_author
               if f not in {x["id"] for x in feat.LIMB_FEATURES}]
    if unknown:
        reasons.append(
            "these features are not in the limb feature register, so "
            "nothing knows what controls them: " + ", ".join(unknown))

    ungoverned = {r.value for r in regions_with_no_primary_view()}
    for f in will_author:
        if f in unknown:
            continue
        record = feat.feature(f)
        if record["region"].value in ungoverned:
            warnings.append(
                f"{f} is in region {record['region'].value}, which NO "
                f"view is PRIMARY for. Authoring it is a DESIGN "
                f"DECISION, not a reproduction, and must be recorded "
                f"as ANATOMY_PRIOR. Grounding: "
                f"{record['grounding'].value}.")
        if record["grounding"].value == "CONFLICTED":
            warnings.append(
                f"{f} is CONFLICTED between two design authorities "
                f"({record.get('conflict')}). Authoring it commits to "
                f"one of them, which is Gary's call and not the "
                f"stage's.")

    state = Verdict.FAIL if reasons else Verdict.PASS
    return _verdict(
        state, reasons, phase="before_stage", stage=stage,
        warnings=warnings,
        source_summary=(sourcelock.assert_no_unmapped_source()
                        if not unmapped else None),
        will_author=list(will_author))


# ---------------------------------------------------------------------
# Before a stage passes
# ---------------------------------------------------------------------


def before_pass(stage: str, *, claims) -> dict:
    """Refuse to let a stage pass on numbers alone.

    Every claimed feature must:
      1. be registered;
      2. cite at least one source-lock id that the register agrees
         controls it;
      3. carry at least one piece of visual evidence, by digest;
      4. not assert an origin stronger than the register's verdict.

    (4) is criterion 7, applied below the neck.
    """
    # Materialised once: a generator would be emptied by the loop
    # below and then report zero claims evaluated, which is the
    # false-green shape this whole gate exists to refuse.
    claims = list(claims)
    reasons: list[str] = []
    warnings: list[str] = []
    per: list[dict] = []

    if not claims:
        reasons.append(
            "the stage claims no features at all. A stage that "
            "authored nothing does not need this gate; a stage that "
            "authored something and claims nothing is the "
            "z-blender-1 failure exactly — 5,000 vertices moved, "
            "seven markdown files pinned, zero images.")

    known = {x["id"] for x in feat.LIMB_FEATURES}
    for c in claims:
        fid = c["feature"]
        entry = {"feature": fid, "ok": True, "reasons": []}

        if fid not in known:
            entry["ok"] = False
            entry["reasons"].append("not in the limb feature register")
            per.append(entry)
            reasons.append(f"{fid}: not in the limb feature register")
            continue

        record = feat.feature(fid)
        controlling = set(record.get("sources", ()))
        cited = set(c["cites"])

        if not cited:
            entry["ok"] = False
            entry["reasons"].append("cites no reference")
        elif controlling and not (cited & controlling):
            entry["ok"] = False
            entry["reasons"].append(
                "cites %s but the register says this feature is "
                "controlled by %s" % (sorted(cited),
                                      sorted(controlling)))
        for cid in sorted(cited):
            try:
                sourcelock.by_id(cid)
            except LimbRefError:
                entry["ok"] = False
                entry["reasons"].append(
                    f"cites {cid!r}, which is not in the source lock")

        if not c["visual_evidence"]:
            entry["ok"] = False
            entry["reasons"].append(
                "carries no visual evidence. A feature authored "
                "without a picture of it is the compression this "
                "gate exists to interrupt.")

        asserted = c.get("asserted_origin")
        if asserted:
            actual = record["origin"]
            rank = {Origin.ANATOMY_PRIOR: 0, Origin.DERIVED: 1,
                    Origin.REFERENCE_PIXEL: 2}
            if rank[Origin(asserted)] > rank[actual]:
                entry["ok"] = False
                entry["reasons"].append(
                    "asserts origin %s; the register grades it %s. "
                    "A REFERENCE_PIXEL value that actually came from "
                    "a prior is a gate failure, not a detail."
                    % (asserted, actual.value))

        if record["sole_supporting_source"]:
            warnings.append(
                f"{fid} is sourced only by SUPPORTING views. It may "
                f"corroborate but may not SOLELY source a gate "
                f"target; a second, PRIMARY source is wanted.")
        if record["grounding"].value == "MEASURABLE_UNMEASURED":
            warnings.append(
                f"{fid} is MEASURABLE_UNMEASURED: a PRIMARY view "
                f"shows it and nobody has measured it. Authoring it "
                f"before measuring it is authoring blind.")

        if not entry["ok"]:
            reasons.extend(f"{fid}: {r}" for r in entry["reasons"])
        per.append(entry)

    state = Verdict.FAIL if reasons else Verdict.PASS
    return _verdict(
        state, reasons, phase="before_pass", stage=stage,
        warnings=warnings, per_feature=per,
        claims_evaluated=len(claims))


def register_summary() -> dict:
    """What the gate would say about the register as it stands today.

    Reported so the FIRST run of this gate is a known quantity rather
    than a surprise: it is expected to refuse most of the limb spec,
    and that refusal is the correct outcome.
    """
    from collections import Counter
    counts = Counter(f["grounding"].value for f in feat.LIMB_FEATURES)
    return {
        "features": len(feat.LIMB_FEATURES),
        "by_grounding": dict(sorted(counts.items())),
        "reference_grounded": list(feat.REFERENCE_GROUNDED_FEATURES),
        "no_authority_exists": list(feat.NO_AUTHORITY_EXISTS),
        "sole_supporting_source": list(
            feat.SOLE_SUPPORTING_SOURCE_FEATURES),
        "regions_with_no_primary_view": [
            r.value for r in regions_with_no_primary_view()],
        "expected_first_run": "FAIL for most of the limb spec. That "
                              "is the correct result, not a defect in "
                              "the gate.",
    }
