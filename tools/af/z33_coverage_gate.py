"""A coverage refusal must PREVENT PASS where PASS is actually decided.

WHAT Z31 ESTABLISHED, AND WHAT IT LEFT OPEN. z31 proved the defect
against production: `factory.motion.pinchfeasibility._validate_subject`
opens with `known = set(vertex_ids)` and checks pads, frames, faces and
the region map against the subject's OWN declared set, so a subject that
lost 20 vertices per hand to the 0.5 dominant-influence floor is
perfectly self-consistent and draws not one complaint. z31 then built
`tools/af/z31_coverage.py`, which certifies coverage correctly.

IT IS NOT WIRED. Measured on this base, `subject_from_probe_documents`
-- z31's production seam -- has ZERO callers outside
`tests/unit/motion/test_z31_coverage.py`. The only module that calls the
real acceptance entrypoint `pinchfeasibility.evaluate_side` is
`tools/af/z25_evaluated_feasibility.py`, at two sites, and it calls it
directly. A safeguard nothing calls protects nothing.

FIVE THINGS THIS MODULE MEASURED BEFORE IT CHANGED ANYTHING. Each is
reproduced by a negative fixture in
`tests/unit/motion/test_z33_coverage_gate.py`, against the real reader.

  1. `evaluate_side` returns `status: STOP` with `stop_reasons: []`
     when the only defect is unmeasured crossings. `analyse_collisions`
     counted 2, `classify_frames_against_collar` counted 2, both
     STOPped -- and the summary a caller reads carries no reason at
     all, because `stop_reasons` is assembled from `measurement_stops`
     and `classify_collision_trajectory`, and neither knows about
     unmeasured crossings. A summary that drops them reports a cleaner
     hand than exists.
  2. `evaluate_bilateral` hardcodes top-level `"stop_reasons": []` on
     its success path, so both sides' reasons are discarded from the
     bilateral summary even when a side STOPs.
  3. `z31_coverage.certify` CERTIFIES against a reference carrying an
     EMPTY `faces` list, and reports `faces.identity_is_equal: true`.
     An empty list silently disables the whole face half of z31's own
     rule 2. Face coverage must be ESTABLISHED, never merely compared.
  4. `z31_coverage.audit_probe_side` computes
     `self_sufficient = bool(present)`, so ONE of its three census
     fields makes a document self-sufficient. A record can be present
     and still not say enough to certify anything.
  5. Neither a candidate compared with ITSELF, nor an expectation
     derived from the candidate's CURRENT WEIGHTS, establishes
     coverage. Both are circular: a candidate that lost 20 vertices
     agrees with itself perfectly, and weights that fell under the
     floor generate an expectation that matches the loss exactly.

THE RULE THIS MODULE ENFORCES, on top of z31's four.

  5. An expectation is LINEAGE-BOUND or it does not exist. It names the
     hash-bound chain that established it, it declares what it was
     derived FROM, and a derivation that reads the candidate under test
     -- its weights, its labels, its own probe -- is REFUSED as
     circular rather than trusted.
  6. Vertices AND faces must each be ESTABLISHED. An expectation that
     establishes one and is silent about the other REFUSES; it does not
     certify the half it can see. Absent evidence is a refusal.
  7. A refusal may not be swallowed. `guard_result` returns a result
     whose `status` is ALREADY downgraded, so a caller that reads only
     `status` -- which is every caller -- cannot report PASS over a
     refusal it ignored. Raising alone was not enough, because an
     `except` swallows it.
  8. Unmeasured crossings are PROPAGATED into the summary, never
     discarded. A crossing that could not be measured is not a crossing
     that did not happen.

WHAT THIS MODULE MAY NOT DO, and does not. It does not enlarge `keep`.
It does not relabel, adjust weights, or re-baseline the campaign: Gary
set the ADDITIVE CENSUS order, because enlarging the scored subject
moves every collision count this campaign has recorded and that is a
separate decision. `test_a_certified_subject_scores_exactly_as_production_does`
asserts the collision counts, the pad gap and the status are identical
to `pf.evaluate_side` on a certified subject. It changes no threshold --
the 0.5 floor, the 0.35 cut, `ring_k`, the 5 mm requirement and O4 are
untouched, asserted from this module's AST rather than from this
docstring.

THE SEAM. `blender_scripts/qa/posed_hand_probe.py` and
`factory/motion/pinchfeasibility.py` are shared producers this lane may
not edit, and `tools/af/z25_evaluated_feasibility.py` is outside this
lane's owned paths. So the gate ships here in two forms:

  * `certified_evaluate_side` / `certified_evaluate_bilateral`, which
    call the REAL entrypoints and then refuse -- what a caller should
    be changed to call; and
  * `enforce()`, which binds the refusal INTO the live
    `factory.motion.pinchfeasibility` module object, so every existing
    caller of `evaluate_side` is gated without any forbidden path being
    edited. `evaluate_bilateral` resolves `evaluate_side` as a module
    global, so it is gated by the same bind.

`enforce()` binds within one process. The DURABLE wiring is a hunk in
`evaluate_side` itself, proposed verbatim in
`docs/r14/Z33-COVERAGE-PRODUCTION.md` for the Lead to apply, alongside
z31's behaviour-preserving probe census hunk which this module's census
reader is already written against.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re

from tools.af import z31_coverage as z31

SCHEMA = "af-z33-coverage-gate/1"
LINEAGE_SCHEMA = "af-z33-lineage-expectation/1"

#: Reused verbatim from z31 rather than redeclared, so the two modules
#: cannot drift into two different words for one verdict.
CERTIFIED = z31.CERTIFIED
REFUSED = z31.REFUSED
CoverageRefused = z31.CoverageRefused

#: The acceptance statuses. Spelled here only so this module can order
#: them; the values that DECIDE anything are still the real module's.
PASS = "PASS"
STOP = "STOP"
FAIL = "FAIL"

#: Worst-wins ordering. A guard may only move a status DOWN this list.
_SEVERITY = {PASS: 0, STOP: 1, FAIL: 2}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Refusal reasons this module adds. Each is a distinct question, so a
# caller can tell "the lineage says nothing about faces" from "the
# lineage was never supplied" from "the lineage is the candidate".
NO_LINEAGE = "NO_LINEAGE_EXPECTATION"
UNUSABLE_LINEAGE = "UNUSABLE_LINEAGE_EXPECTATION"
NOT_HASH_BOUND = "LINEAGE_EXPECTATION_IS_NOT_HASH_BOUND"
SELF_REFERENCE = "EXPECTATION_IS_THE_CANDIDATE_ITSELF"
CIRCULAR_DERIVATION = "EXPECTATION_DERIVED_FROM_THE_CANDIDATE"
UNESTABLISHED_VERTICES = "NO_LINEAGE_VERTEX_EXPECTATION"
UNESTABLISHED_FACES = "NO_LINEAGE_FACE_EXPECTATION"
ABSENT_CENSUS = "ABSENT_CENSUS_EVIDENCE"
INCOMPLETE_CENSUS = "INCOMPLETE_CENSUS_EVIDENCE"
INCOHERENT_CENSUS = "INCOHERENT_CENSUS_EVIDENCE"
UNMEASURED_CROSSINGS = "UNMEASURED_CROSSINGS_IN_THE_SCORED_SUBJECT"
SWALLOWED = "A_COVERAGE_REFUSAL_WAS_REPORTED_AS_PASS"

#: A derivation that reads the candidate under test. Naming any of
#: these as `derived_from` is refused rather than trusted, because the
#: expectation would then agree with whatever the candidate happens to
#: contain -- which is the exact circularity this lane exists to close.
CIRCULAR_SOURCES = frozenset({
    "candidate", "self", "the_candidate",
    "candidate_weights", "candidate_region_labels", "candidate_probe",
    "candidate_vertex_region", "the_subject_under_test",
})

#: The three fields z31 named, and the fourth its proposed probe hunk
#: adds. A census is self-sufficient only when it carries ALL of the
#: first three -- one present field was never enough.
CENSUS_FIELDS = ("mesh_vertex_total", "expected_vertex_ids",
                 "unlabelled_vertices")
CENSUS_FACE_FIELD = "faces_dropped_count"

_NO_REASON = "no reason was recorded"


# ---------------------------------------------------------------------
# canonical digests
# ---------------------------------------------------------------------

def _digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def expectation_digest(document):
    """The expectation's content digest, excluding its own digest field.

    Hash-binding is what makes the expectation an EXPECTATION rather
    than a suggestion: an editor who widens `establishes` to match a
    candidate that shrank breaks this digest and the gate refuses.
    """
    body = {key: value for key, value in (document or {}).items()
            if key != "expectation_sha256"}
    return _digest(body)


# ---------------------------------------------------------------------
# B -- the lineage-bound expectation
# ---------------------------------------------------------------------

def read_expectation(document, side, *, subject=None):
    """Read a lineage expectation, or say exactly why it is unusable.

    Returns `{"established": bool, "vertex_ids": [...], "faces": [...],
    "reasons": [...], ...}`. It NEVER falls back to the candidate, and
    it never reports `established` true on a half-established
    expectation -- that is rule 6.
    """
    reasons = []
    empty = {"established": False, "vertex_ids": [], "faces": [],
             "reasons": reasons, "lineage": [], "side": side,
             "derived_from": None}

    if document is None:
        reasons.append({
            "reason": NO_LINEAGE,
            "what": ("no lineage expectation was supplied, so what the "
                     "subject SHOULD cover was never established; a "
                     "candidate compared with itself establishes nothing")})
        return empty
    if not isinstance(document, dict):
        reasons.append({"reason": UNUSABLE_LINEAGE,
                        "what": "the lineage expectation is not a mapping"})
        return empty
    if document.get("schema") != LINEAGE_SCHEMA:
        reasons.append({"reason": UNUSABLE_LINEAGE,
                        "what": f"schema must be {LINEAGE_SCHEMA}"})
        return empty

    declared = str(document.get("expectation_sha256") or "")
    recomputed = expectation_digest(document)
    if not _SHA256_RE.fullmatch(declared):
        reasons.append({
            "reason": NOT_HASH_BOUND,
            "what": "expectation_sha256 must be a full lowercase SHA-256"})
    elif declared != recomputed:
        reasons.append({
            "reason": NOT_HASH_BOUND,
            "what": (f"expectation_sha256 {declared} does not match its "
                     f"content digest {recomputed}; the document was "
                     f"edited after it was established")})

    lineage = document.get("lineage")
    if not isinstance(lineage, list) or not lineage:
        reasons.append({
            "reason": UNUSABLE_LINEAGE,
            "what": ("lineage must be a non-empty chain of hash-bound "
                     "steps; an expectation with no lineage is an opinion")})
        lineage = []
    else:
        for index, step in enumerate(lineage):
            if not isinstance(step, dict):
                reasons.append({"reason": UNUSABLE_LINEAGE,
                                "what": f"lineage[{index}] is not a mapping"})
                continue
            if not _SHA256_RE.fullmatch(str(step.get("sha256") or "")):
                reasons.append({
                    "reason": UNUSABLE_LINEAGE,
                    "what": (f"lineage[{index}] ({step.get('path')!r}) "
                             f"carries no full lowercase SHA-256")})

    derived_from = document.get("derived_from")
    if not derived_from:
        reasons.append({
            "reason": UNUSABLE_LINEAGE,
            "what": ("derived_from is required; an expectation that will "
                     "not say what produced it cannot be checked for "
                     "circularity")})
    elif str(derived_from) in CIRCULAR_SOURCES:
        reasons.append({
            "reason": CIRCULAR_DERIVATION,
            "what": (f"derived_from is {derived_from!r}: the expectation "
                     f"was derived from the candidate under test, so it "
                     f"agrees with whatever that candidate contains")})

    reasons.extend(_self_reference_reasons(document, subject))

    establishes = (document.get("establishes") or {}).get(side)
    if not isinstance(establishes, dict):
        reasons.append({
            "reason": UNESTABLISHED_VERTICES,
            "what": f"the expectation establishes nothing for side {side!r}"})
        reasons.append({
            "reason": UNESTABLISHED_FACES,
            "what": f"the expectation establishes no faces for side {side!r}"})
        return empty

    vertex_ids, faces = [], []
    raw_vertices = establishes.get("vertex_ids")
    if not raw_vertices:
        why = establishes.get("vertices_unestablished_because") or _NO_REASON
        reasons.append({
            "reason": UNESTABLISHED_VERTICES,
            "what": (f"{side}: no lineage-bound vertex expectation exists, "
                     f"so a dropped vertex has nothing to be missing "
                     f"FROM -- {why}")})
    else:
        try:
            vertex_ids = sorted(z31._id_set(
                raw_vertices, f"{side} expectation vertex_ids"))
        except ValueError as exc:
            reasons.append({"reason": UNUSABLE_LINEAGE, "what": str(exc)})

    raw_faces = establishes.get("faces")
    if not raw_faces:
        # Rule 6, and finding 3: an empty face list is not "no faces
        # were lost", it is "face coverage was never established", and
        # z31.certify cannot tell those apart on its own.
        why = establishes.get("faces_unestablished_because") or _NO_REASON
        reasons.append({
            "reason": UNESTABLISHED_FACES,
            "what": (f"{side}: no lineage-bound FACE expectation exists. An "
                     f"empty face list certifies clean face coverage in "
                     f"z31.certify, which is why it is refused here rather "
                     f"than passed through -- {why}")})
    else:
        for face in raw_faces:
            if not isinstance(face, (list, tuple)) or len(face) < 3:
                reasons.append({
                    "reason": UNUSABLE_LINEAGE,
                    "what": f"{side}: a face with fewer than 3 corners"})
                faces = []
                break
            faces.append([int(vertex) for vertex in face])

    established = not reasons and bool(vertex_ids) and bool(faces)
    return {"established": established, "vertex_ids": vertex_ids,
            "faces": faces, "reasons": reasons, "side": side,
            "lineage": lineage, "derived_from": derived_from}


def _self_reference_reasons(document, subject):
    """Is this expectation just the candidate, wearing a lineage?

    Three ways it can be, all of a shape this campaign has produced:
    the expectation names the candidate as the thing that established
    it; it carries the candidate's evidence digest, meaning it came out
    of the same probe run; or its producer is the reader that produced
    the subject.
    """
    if not isinstance(subject, dict):
        return []
    established_by = document.get("established_by") or {}
    if not isinstance(established_by, dict):
        return [{"reason": UNUSABLE_LINEAGE,
                 "what": "established_by is not a mapping"}]
    found = []
    candidate = subject.get("candidate_sha256")
    if candidate and established_by.get("candidate_sha256") == candidate:
        found.append({
            "reason": SELF_REFERENCE,
            "what": (f"the expectation was established BY the candidate "
                     f"under test ({str(candidate)[:12]}...); a candidate "
                     f"that lost 20 vertices agrees with itself perfectly")})
    evidence = subject.get("evidence_digest")
    if evidence and established_by.get("evidence_digest") == evidence:
        found.append({
            "reason": SELF_REFERENCE,
            "what": ("the expectation carries the subject's own "
                     "evidence_digest, so it came out of the same probe "
                     "run and cannot be exogenous to it")})
    if (established_by.get("producer")
            and established_by.get("producer") == subject.get("producer")):
        found.append({
            "reason": SELF_REFERENCE,
            "what": (f"the expectation's producer is the subject's own "
                     f"producer ({subject.get('producer')})")})
    return found


# ---------------------------------------------------------------------
# C -- census evidence
# ---------------------------------------------------------------------

def audit_probe_side(side_doc):
    """Does this probe side document carry a census that COVERS?

    z31's version returned `self_sufficient = bool(present)`, so ONE of
    the three fields sufficed. Presence is not sufficiency: a document
    that reports `mesh_vertex_total` and nothing else cannot say which
    vertices were expected, and a document that lists
    `expected_vertex_ids` without `unlabelled_vertices` cannot say the
    gap between expected and kept was accounted for rather than lost.

    So `self_sufficient` requires ALL THREE fields AND internal
    coherence, and `partial` distinguishes "present but not enough"
    from "absent" -- two different repairs.
    """
    side_doc = side_doc if isinstance(side_doc, dict) else {}
    present = [name for name in CENSUS_FIELDS
               if side_doc.get(name) is not None]
    absent = [name for name in CENSUS_FIELDS if name not in present]

    kept = list(side_doc.get("vertex_ids") or [])
    incoherent = []
    if not absent:
        total = side_doc.get("mesh_vertex_total")
        try:
            total = int(total)
        except (TypeError, ValueError):
            incoherent.append("mesh_vertex_total is not an integer")
            total = None
        try:
            expected_set = {int(v) for v in
                            side_doc.get("expected_vertex_ids") or []}
            unlabelled_set = {int(v) for v in
                              side_doc.get("unlabelled_vertices") or []}
            kept_set = {int(v) for v in kept}
        except (TypeError, ValueError):
            incoherent.append("a census field carries a non-integer "
                              "vertex id")
            expected_set = unlabelled_set = kept_set = set()
        if not expected_set:
            incoherent.append("expected_vertex_ids is empty, so nothing "
                              "was expected and no loss can be detected")
        if total is not None and len(expected_set) > total:
            incoherent.append(
                f"expected_vertex_ids ({len(expected_set)}) exceeds "
                f"mesh_vertex_total ({total})")
        if not kept_set <= expected_set:
            incoherent.append(
                f"{len(kept_set - expected_set)} kept vertices are not in "
                f"expected_vertex_ids, so the census does not cover the "
                f"subject it ships with")
        if not unlabelled_set <= expected_set:
            incoherent.append("unlabelled_vertices names vertices that "
                              "were never expected")
        # The census must ACCOUNT for the whole expected set: every
        # expected vertex is either kept or explicitly unlabelled.
        unaccounted = expected_set - kept_set - unlabelled_set
        if unaccounted:
            incoherent.append(
                f"{len(unaccounted)} expected vertices are neither kept "
                f"nor carried as unlabelled; they are absent by omission")

    return {
        "schema": SCHEMA,
        "self_sufficient": not absent and not incoherent,
        "partial": bool(present) and bool(absent),
        "census_fields_present": present,
        "census_fields_absent": absent,
        "face_census_present": side_doc.get(CENSUS_FACE_FIELD) is not None,
        "incoherent": incoherent,
        "vertex_ids": len(kept),
        "why": ("a probe side document reports only the vertices that "
                "SURVIVED labelling; a census is self-sufficient only when "
                "it says how many were expected AND accounts for every "
                "expected vertex as kept or explicitly unlabelled"),
    }


def census_reasons(side_doc):
    """Census evidence turned into refusal reasons. Absence refuses."""
    if side_doc is None:
        return [{"reason": ABSENT_CENSUS,
                 "what": ("no probe census evidence was supplied; absent "
                          "evidence is a refusal, never a pass")}]
    audit = audit_probe_side(side_doc)
    if audit["self_sufficient"]:
        return []
    if audit["census_fields_absent"] and not audit["census_fields_present"]:
        return [{"reason": ABSENT_CENSUS,
                 "what": ("the probe side document carries no census field "
                          "at all, so it cannot say how many vertices were "
                          "expected"),
                 "census_fields_absent": audit["census_fields_absent"]}]
    reasons = []
    if audit["census_fields_absent"]:
        reasons.append({
            "reason": INCOMPLETE_CENSUS,
            "what": (f"the census carries "
                     f"{len(audit['census_fields_present'])} of "
                     f"{len(CENSUS_FIELDS)} fields; a record can be present "
                     f"and still not say enough to certify anything"),
            "census_fields_present": audit["census_fields_present"],
            "census_fields_absent": audit["census_fields_absent"]})
    if audit["incoherent"]:
        reasons.append({"reason": INCOHERENT_CENSUS,
                        "what": "; ".join(audit["incoherent"])})
    return reasons


# ---------------------------------------------------------------------
# the certificate
# ---------------------------------------------------------------------

def certify_subject(subject, expectation_document, *, probe_side_doc=None,
                    require_census=False, side=None):
    """CERTIFIED only when a LINEAGE says what should be there, and it is.

    Delegates the actual set comparison to `z31_coverage.certify` rather
    than re-deriving it -- identity not counts, faces keyed by original
    vertex id, unlabelled carried never omitted. What this adds is where
    the reference comes FROM: an exogenous, hash-bound, non-circular
    lineage, refused when it is absent, partial, edited, or is the
    candidate itself.
    """
    side = side or (subject or {}).get("side")
    declared_digest = None
    if isinstance(expectation_document, dict):
        declared_digest = expectation_document.get("expectation_sha256")

    certificate = {
        "schema": SCHEMA,
        "side": side,
        "status": REFUSED,
        "reasons": [],
        "expectation": None,
        "census": None,
        "delta": None,
        "reference_supplies": "COVERAGE ONLY, never a region label",
        "subject": z31._subject_identity(subject),
    }

    expectation = read_expectation(expectation_document, side,
                                   subject=subject)
    certificate["expectation"] = {
        "established": expectation["established"],
        "derived_from": expectation["derived_from"],
        "lineage": expectation["lineage"],
        "expectation_sha256": declared_digest,
        "vertices_expected": len(expectation["vertex_ids"]),
        "faces_expected": len(expectation["faces"]),
    }
    certificate["reasons"].extend(expectation["reasons"])

    if probe_side_doc is not None or require_census:
        certificate["census"] = audit_probe_side(probe_side_doc or {})
        certificate["reasons"].extend(census_reasons(probe_side_doc))

    # Measure whatever the lineage DID establish, even when the rest of
    # it is missing. A refusal that will not say which vertices left is
    # a claim, not evidence -- and refusing without measuring is how the
    # 20 vertices per hand stayed anonymous. Partial establishment never
    # certifies: the UNESTABLISHED_* reasons are already in the list, so
    # `status` cannot come back CERTIFIED on the strength of this.
    if expectation["vertex_ids"]:
        reference = {"vertex_ids": expectation["vertex_ids"],
                     "faces": expectation["faces"]}
        inner = z31.certify(reference, subject, side=side)
        # z31 now refuses a faceless reference itself (B1b) and
        # writes the UNESTABLISHED block, so this layer no longer
        # rewrites it. Removing the copy is what closes the drift;
        # keeping both would double it.
        delta = inner.get("delta")
        certificate["delta"] = delta
        certificate["z31_certificate_sha256"] = inner.get(
            "certificate_sha256")
        certificate["reasons"].extend(inner.get("reasons") or [])

    if not certificate["reasons"]:
        certificate["status"] = CERTIFIED
    certificate["certificate_sha256"] = _digest(
        {"status": certificate["status"],
         "reasons": certificate["reasons"],
         "delta": certificate["delta"]})
    return certificate


def require_certified_subject(subject, expectation_document, **kwargs):
    """`certify_subject`, but a refusal STOPS the caller.

    Raising is necessary and NOT sufficient -- an `except` swallows it,
    which is negative fixture 6. `guard_result` is what makes the
    refusal survive being ignored.
    """
    certificate = certify_subject(subject, expectation_document, **kwargs)
    if certificate["status"] != CERTIFIED:
        raise CoverageRefused(certificate)
    return certificate


# ---------------------------------------------------------------------
# A -- the refusal, at the point PASS is decided
# ---------------------------------------------------------------------

def _worse(left, right):
    """Worst wins. A guard may never move a status UP this ordering."""
    if _SEVERITY.get(right, 1) > _SEVERITY.get(left, 1):
        return right
    return left


def unmeasured_reasons(result):
    """Rule 8. Unmeasured crossings, carried into the summary.

    `evaluate_side` counts them in three places and mentions them in
    none: `collision.unmeasured_intersections`,
    `collision.allowance.unmeasured` and the per-frame collar rows. The
    status goes STOP and `stop_reasons` stays EMPTY, so a caller
    summarising by reason reports a cleaner hand than exists.
    """
    collision = (result or {}).get("collision")
    if not isinstance(collision, dict):
        return []
    try:
        intersections = int(collision.get("unmeasured_intersections") or 0)
    except (TypeError, ValueError):
        intersections = 0
    allowance = collision.get("allowance")
    if not isinstance(allowance, dict):
        allowance = {}
    try:
        collar = int(allowance.get("unmeasured") or 0)
    except (TypeError, ValueError):
        collar = 0
    if not intersections and not collar:
        return []
    frames = [row.get("frac") for row in (collision.get("frames") or [])
              if (row.get("unmeasured_intersections") or 0)]
    return [{
        "reason": UNMEASURED_CROSSINGS,
        "what": (f"{intersections} crossing(s) could not be measured and "
                 f"{collar} were classified UNMEASURED against the collar. "
                 f"A crossing that could not be measured is not a crossing "
                 f"that did not happen, and this side's stop_reasons did "
                 f"not name them"),
        "unmeasured_intersections": intersections,
        "collar_unmeasured": collar,
        "frames": frames,
    }]


def guard_result(result, certificate):
    """Make the refusal un-ignorable at the point PASS is decided.

    The guarded result's `status` is ALREADY downgraded, so a caller
    that reads only `status` -- which is every caller in this repo --
    cannot report PASS over a refusal. Reasons are only ever ADDED:
    nothing here removes a stop reason production produced, and
    `_worse` cannot raise a status.
    """
    guarded = dict(result or {})
    reasons = list(guarded.get("stop_reasons") or [])
    added = []

    if certificate is None:
        certificate = {
            "schema": SCHEMA, "status": REFUSED,
            "reasons": [{"reason": NO_LINEAGE,
                         "what": "no coverage certificate was supplied"}]}

    if certificate.get("status") != CERTIFIED:
        for row in certificate.get("reasons") or []:
            added.append(f"COVERAGE {row.get('reason')}: {row.get('what')}")
        if not added:
            added.append("COVERAGE REFUSED with no reason recorded")
        guarded["status"] = _worse(guarded.get("status", STOP), STOP)
        guarded["gate_eligible"] = False

    for row in unmeasured_reasons(guarded):
        added.append(f"UNMEASURED {row['reason']}: {row['what']}")
        guarded["status"] = _worse(guarded.get("status", PASS), STOP)

    guarded["stop_reasons"] = reasons + [row for row in added
                                         if row not in reasons]
    guarded["coverage_certificate"] = certificate
    guarded["coverage_status"] = certificate.get("status")
    guarded["coverage_guarded_by"] = SCHEMA
    return guarded


def certified_evaluate_side(subject, expectation_document, *,
                            probe_side_doc=None, require_census=False):
    """The REAL acceptance entrypoint, with the refusal in front of PASS.

    Calls `factory.motion.pinchfeasibility.evaluate_side` unchanged --
    every measurement, threshold and collar decision is still that
    function's -- and then guarantees an unestablished coverage cannot
    come back PASS.
    """
    pf = importlib.import_module("factory.motion.pinchfeasibility")
    certificate = certify_subject(subject, expectation_document,
                                  probe_side_doc=probe_side_doc,
                                  require_census=require_census)
    return guard_result(_original(pf, "evaluate_side")(subject), certificate)


def guard_bilateral(result, certificates):
    """Finding 2: the bilateral summary may not discard its sides' reasons.

    `evaluate_bilateral` hardcodes top-level `"stop_reasons": []` on its
    success path, so a side that STOPs contributes nothing a reader of
    the summary can see. This lifts every side reason into the summary,
    tagged with the side it came from, and takes the worst status.
    """
    guarded = dict(result or {})
    sides = dict(guarded.get("sides") or {})
    reasons = list(guarded.get("stop_reasons") or [])
    status = guarded.get("status", PASS)

    for side in sorted(sides):
        sides[side] = guard_result(sides[side],
                                   (certificates or {}).get(side))
        status = _worse(status, sides[side].get("status", PASS))
        for row in sides[side].get("stop_reasons") or []:
            tagged = f"{side}: {row}"
            if tagged not in reasons:
                reasons.append(tagged)

    guarded["sides"] = sides
    guarded["status"] = status
    guarded["stop_reasons"] = reasons
    guarded["gate_eligible"] = False
    guarded["coverage_guarded_by"] = SCHEMA
    guarded["coverage_status"] = {
        side: sides[side].get("coverage_status") for side in sorted(sides)}
    return guarded


def certified_evaluate_bilateral(subjects, expectation_documents, *,
                                 probe_sides=None, require_census=False):
    """Both sides through the real reader, both gated, nothing discarded."""
    pf = importlib.import_module("factory.motion.pinchfeasibility")
    certificates = {}
    for side in ("Left", "Right"):
        subject = (subjects or {}).get(side)
        if subject is None:
            continue
        certificates[side] = certify_subject(
            subject, (expectation_documents or {}).get(side), side=side,
            probe_side_doc=(probe_sides or {}).get(side),
            require_census=require_census)
    result = _original(pf, "evaluate_bilateral")(subjects)
    return guard_bilateral(result, certificates)


# ---------------------------------------------------------------------
# D6 -- a refusal that a caller swallows
# ---------------------------------------------------------------------

def reported_status_is_honest(guarded, reported):
    """Did the caller report a status the guarded result supports?

    A caller may catch `CoverageRefused` and carry on; it may not then
    report PASS. This names that specific lie, so a swallowed refusal
    is detectable in the record rather than only at the moment it was
    ignored.
    """
    actual = (guarded or {}).get("status")
    if _SEVERITY.get(reported, 0) < _SEVERITY.get(actual, 0):
        return {"honest": False, "reason": SWALLOWED,
                "what": (f"the caller reported {reported!r} over a guarded "
                         f"result whose status is {actual!r}"),
                "guarded_status": actual, "reported": reported,
                "coverage_status": (guarded or {}).get("coverage_status")}
    return {"honest": True, "guarded_status": actual, "reported": reported}


# ---------------------------------------------------------------------
# the production bind
# ---------------------------------------------------------------------

_ORIGINALS = {}

#: What `synthetic_control` stamps on the subjects it builds. It is "a
#: tiny auditable control, never evidence about the real avatar", and it
#: has no lineage because there is no avatar for it to descend from.
SYNTHETIC_PRODUCER = "factory.motion.pinchfeasibility.synthetic_control"


def is_synthetic_control(subject):
    """Is this one of the repository's own auditable controls?

    MEASURED, and it matters for wiring: a blanket `enforce` turns
    `synthetic_control("positive", "Left")` from PASS to STOP, and
    `z25_evaluated_feasibility._control_results` raises `ValueError` when
    a control does not return its expected status. So a caller that
    binds the gate over the whole module must decide what to do about
    the controls.

    This module deliberately does NOT act on this predicate. The gate
    exempts nothing: `certify_subject` refuses a synthetic control with
    no lineage exactly as it refuses anything else. The predicate exists
    so a CALLER's resolver can declare the exemption in one visible
    place, rather than the gate growing a hole nobody can see.
    """
    subject = subject if isinstance(subject, dict) else {}
    return (subject.get("producer") == SYNTHETIC_PRODUCER
            and str(subject.get("candidate_sha256") or "") == "0" * 64)


def _original(module, name):
    """The unguarded function, even while `enforce` is installed."""
    return _ORIGINALS.get((module.__name__, name)) or getattr(module, name)


def enforce(resolve_expectation, *, module=None, resolve_probe_side=None):
    """Bind the refusal INTO the live acceptance module.

    `resolve_expectation(subject)` returns the lineage expectation
    document for that subject, or None. None is NOT permissive: it is
    refused loudly, because a default reference is exactly how a
    safeguard becomes decorative.

    `evaluate_bilateral` calls `evaluate_side` through a module-global
    lookup, so this single bind gates both entrypoints and every caller
    of either -- including `tools/af/z25_evaluated_feasibility.py`,
    which is the only production caller and is outside this lane's
    owned paths.

    This binds for the life of one process. The durable wiring is the
    hunk proposed in `docs/r14/Z33-COVERAGE-PRODUCTION.md`.
    """
    if not callable(resolve_expectation):
        raise TypeError("resolve_expectation must be callable; a default "
                        "expectation would make the unestablished case "
                        "silently permissive")
    module = module or importlib.import_module(
        "factory.motion.pinchfeasibility")
    key = module.__name__
    if (key, "evaluate_side") in _ORIGINALS:
        raise RuntimeError(f"{key} is already enforced; call release() first")

    original_side = module.evaluate_side
    _ORIGINALS[(key, "evaluate_side")] = original_side

    def evaluate_side(subject):
        certificate = certify_subject(
            subject, resolve_expectation(subject),
            probe_side_doc=(resolve_probe_side(subject)
                            if resolve_probe_side else None))
        return guard_result(original_side(subject), certificate)

    evaluate_side.__doc__ = original_side.__doc__
    evaluate_side.__name__ = original_side.__name__
    evaluate_side.z33_enforced = True
    module.evaluate_side = evaluate_side
    return module


def release(module=None):
    """Restore the unguarded entrypoints. Idempotent."""
    module = module or importlib.import_module(
        "factory.motion.pinchfeasibility")
    original = _ORIGINALS.pop((module.__name__, "evaluate_side"), None)
    if original is not None:
        module.evaluate_side = original
    return module


def is_enforced(module=None):
    module = module or importlib.import_module(
        "factory.motion.pinchfeasibility")
    return getattr(module.evaluate_side, "z33_enforced", False)
