"""The collision subject may not shrink in silence.

WHAT THIS EXISTS TO STOP. `vertex_region` is a DOMINANT-influence label
at floor 0.5 on a SINGLE bone. `blender_scripts/qa/posed_hand_probe.py`
builds its region map with

    for index, weighted in enumerate(weights):
        if index not in region_of and any(
                weighted.get(name, 0.0) >= floor for name in names):
            region_of[index] = region
    keep = sorted(region_of)

so a vertex that clears the floor on NO single bone is simply absent
from `keep`. Not an error, not a sentinel, not a warning. The very next
statement drops every face that is not wholly inside `keep`:

    faces = [... for polygon in mesh_obj.data.polygons
             if all(vertex in local for vertex in polygon.vertices)]

z29 authored an even thumb ramp and left two rings at 0.4655 and 0.4999
-- just under the floor. Re-probing the saved candidate returned 20
FEWER vertices per hand, every one inside the declared edit domain.
Score that candidate against its own probe and the crossing count falls
because THE SUBJECT GOT SMALLER. It reads as a repair. It is not one.

WHY THE ACCEPTANCE READER CANNOT SEE IT EITHER.
`factory.motion.pinchfeasibility._validate_subject` opens with

    known = set(vertex_ids)

and then checks pads, frames, faces and the region map against `known`.
Every check is against the subject's OWN declared vertex set, so a
shrunken subject is perfectly self-consistent and passes all of them.
The blindness is structural, not an oversight: there is no exogenous
reference anywhere in that function to be smaller *than*.

THE RULE THIS MODULE ENFORCES.

  1. Coverage is verified by IDENTITY, never by counts. Equal counts
     prove nothing, because one vertex can drop out as another drops
     in -- so `certify` compares vertex id SETS, and an introduced
     vertex never offsets a dropped one.
  2. FACE coverage is verified too. A face whose vertices are no longer
     all present has silently left the collision subject, and a
     vertex-only check that happened to tolerate a drop would still
     miss it. Faces are keyed by ORIGINAL vertex id, because the probe
     indexes faces into the per-side `vertex_ids` ORDER -- drop 20
     vertices and every later index shifts, so an index-wise comparison
     reports total churn and means nothing.
  3. An unlabelled vertex is carried with an explicit `unlabelled`
     marker or reported as a coverage loss. It may never be
     absent-by-omission. Absence with no error IS the defect.
  4. Where coverage cannot be ESTABLISHED -- no reference, an unusable
     reference, a document that carries no census -- certification is
     REFUSED explicitly. There is no fallback to scoring the smaller
     subject and no warn-and-continue path in this module.

WHAT THIS MODULE MAY NOT DO. It does not relabel, does not adjust
weights, does not lower the 0.5 floor or move the 0.35 cut, and it
never copies a region label from the reference into the candidate. The
fixed-subject historical comparison is retained as COMPARISON EVIDENCE
-- the reference supplies COVERAGE ONLY. Substituting old labels for
candidate verification would replace one blindness with another, so
`certify` returns no labels at all and `test_z31_coverage.py` asserts
that.

THE SEAM. `blender_scripts/qa/posed_hand_probe.py` and
`factory/motion/pinchfeasibility.py` are shared producers this lane may
not edit, so the gate ships here and is composed by the caller through
`subject_from_probe_documents`, which calls the REAL reader and then
refuses. `docs/r14/evidence/z31-coverage/REPORT.md` carries the exact
hunk proposed for the probe, which is the only place the census in rule
3 can ultimately come from.
"""
from __future__ import annotations

import hashlib
import json

#: The gate's two verdicts. There is deliberately no third value: a
#: "WARN" here would be the warn-and-continue the brief forbids.
CERTIFIED = "CERTIFIED"
REFUSED = "REFUSED"

#: What an unlabelled vertex BECOMES. Never omission.
UNLABELLED = "unlabelled"

SCHEMA = "af-z31-coverage/1"

#: Refusal reasons. Each is a distinct question, so a caller can tell
#: "the subject shrank" from "I could not tell whether it shrank".
NO_REFERENCE = "NO_REFERENCE_COVERAGE"
UNUSABLE_REFERENCE = "UNUSABLE_REFERENCE_COVERAGE"
UNUSABLE_CANDIDATE = "UNUSABLE_CANDIDATE_COVERAGE"
VERTICES_LEFT = "VERTICES_LEFT_THE_SUBJECT"
FACES_LEFT_BY_VERTEX = "FACES_LEFT_THE_SUBJECT_BY_VERTEX_ABSENCE"
FACES_LEFT_BY_TOPOLOGY = "FACES_LEFT_THE_SUBJECT_BY_TOPOLOGY"
UNLABELLED_BY_OMISSION = "UNLABELLED_VERTEX_ABSENT_BY_OMISSION"
#: Rule 2 cannot be applied to a reference that declares no
#: faces. An empty list is NOT "no face was lost", it is "face
#: coverage was never established", and `coverage_delta` cannot
#: tell those apart -- it compares an empty set with an empty
#: set and reports `identity_is_equal: true`.
FACES_UNESTABLISHED = "FACE_COVERAGE_WAS_NEVER_ESTABLISHED"


class CoverageRefused(Exception):
    """Raised where coverage cannot be established, or was lost.

    Carries the whole certificate, because a refusal that does not say
    WHICH vertices and WHICH faces left is a claim, not evidence.
    """

    def __init__(self, certificate):
        self.certificate = certificate
        reasons = ", ".join(row["reason"] for row in certificate["reasons"])
        super().__init__(
            f"coverage certification REFUSED for "
            f"{certificate.get('side') or 'subject'}: {reasons}")


# ---------------------------------------------------------------------
# vertex and face identity
# ---------------------------------------------------------------------

def face_key(face):
    """A face's identity, independent of winding and start vertex.

    Keyed by ORIGINAL vertex ids. `posed_hand_probe` emits faces as
    indices into the per-side `vertex_ids` order, so if the subject
    shrinks every later index shifts and an index-wise comparison is
    meaningless -- normalize through the reader first.
    """
    return tuple(sorted(int(vertex) for vertex in face))


def _id_set(values, what):
    ids = []
    for value in values or []:
        try:
            ids.append(int(value))
        except (TypeError, ValueError):
            raise ValueError(f"{what} contains a non-integer vertex id")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{what} contains duplicate vertex ids")
    return set(ids)


def carry_unlabelled(vertex_ids, region_map):
    """Every expected vertex gets a label; absence becomes `unlabelled`.

    This is rule 3. A vertex the labeller could not place is CARRIED
    with an explicit marker so a downstream reader meets it and can
    decide, rather than never learning it existed.

    The marker is applied ONLY where `vertex_ids` says the vertex is
    expected. This function invents no vertices and overwrites no label
    that the labeller actually produced.
    """
    carried = {}
    for vertex in vertex_ids or []:
        key = int(vertex)
        value = region_map.get(key, region_map.get(str(key)))
        carried[key] = UNLABELLED if value is None else str(value)
    return carried


def unlabelled_vertices(region_map):
    """The vertices explicitly carried as unlabelled."""
    return sorted(vertex for vertex, region in (region_map or {}).items()
                  if region == UNLABELLED)


# ---------------------------------------------------------------------
# the coverage comparison
# ---------------------------------------------------------------------

def _coverage_of(subject, what):
    """The (vertex ids, face keys, labelled ids) a subject actually covers."""
    if not isinstance(subject, dict):
        raise ValueError(f"{what} coverage must be a mapping")
    ids = _id_set(subject.get("vertex_ids"), f"{what} vertex_ids")
    if not ids:
        raise ValueError(f"{what} declares no vertex_ids")
    faces = {}
    for face in subject.get("faces") or []:
        if len(face) < 3:
            raise ValueError(f"{what} carries a face with fewer than 3 corners")
        key = face_key(face)
        if not set(key) <= ids:
            raise ValueError(
                f"{what} carries a face naming vertices outside vertex_ids")
        faces[key] = None
    region_map = subject.get("vertex_region") or {}
    labelled = set()
    for vertex in ids:
        value = region_map.get(vertex, region_map.get(str(vertex)))
        if value is not None and value != UNLABELLED:
            labelled.add(vertex)
    return ids, set(faces), labelled


def coverage_delta(reference, candidate):
    """What the candidate covers that the reference did, and did not.

    Pure measurement, no verdict. Both arguments must already be
    normalized to ORIGINAL vertex ids -- `from_probe_documents` does
    that, a raw probe side document does not.
    """
    ref_ids, ref_faces, _ = _coverage_of(reference, "reference")
    cand_ids, cand_faces, cand_labelled = _coverage_of(candidate, "candidate")

    dropped = ref_ids - cand_ids
    introduced = cand_ids - ref_ids
    retained = ref_ids & cand_ids

    # A reference face has left the subject in one of two distinct ways.
    faces_lost_by_vertex = {key for key in ref_faces - cand_faces
                            if not set(key) <= cand_ids}
    # ...and this is the one a vertex-only check misses entirely: every
    # corner is still present, and the face is gone anyway.
    faces_lost_by_topology = (ref_faces - cand_faces) - faces_lost_by_vertex

    return {
        "vertices": {
            "reference": len(ref_ids),
            "candidate": len(cand_ids),
            "retained": len(retained),
            "dropped": sorted(dropped),
            "introduced": sorted(introduced),
            # Recorded so nobody can read equal counts as agreement.
            "counts_are_equal": len(ref_ids) == len(cand_ids),
            "identity_is_equal": ref_ids == cand_ids,
        },
        "faces": {
            "reference": len(ref_faces),
            "candidate": len(cand_faces),
            "retained": len(ref_faces & cand_faces),
            "lost_by_vertex_absence": sorted(faces_lost_by_vertex),
            "lost_by_topology": sorted(faces_lost_by_topology),
            "introduced": len(cand_faces - ref_faces),
            "counts_are_equal": len(ref_faces) == len(cand_faces),
            "identity_is_equal": ref_faces == cand_faces,
        },
        "labels": {
            # Candidate labels only. The reference NEVER supplies a label.
            "candidate_labelled": len(cand_labelled),
            "candidate_unlabelled_carried": sorted(cand_ids - cand_labelled),
        },
    }


def _digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def certify(reference, candidate, *, side=None, allow_introduced=True):
    """CERTIFIED only when the candidate covers all the reference did.

    Refuses -- explicitly, with the losses itemised -- when a vertex or
    a face left the subject, when a vertex is absent-by-omission from
    the region map, or when coverage cannot be ESTABLISHED at all. There
    is no path through this function that certifies a smaller subject.

    `allow_introduced` governs GROWTH only. A candidate covering more
    than the reference is not the defect this gate exists for, but it is
    always recorded, and it never offsets a drop in either mode.
    """
    certificate = {
        "schema": SCHEMA,
        "side": side,
        "status": REFUSED,
        "reasons": [],
        "compared": {
            "reference": _subject_identity(reference),
            "candidate": _subject_identity(candidate),
        },
        "reference_supplies": "COVERAGE ONLY, never a region label",
    }

    if reference is None:
        certificate["reasons"].append({
            "reason": NO_REFERENCE,
            "what": ("no reference coverage was supplied, so whether the "
                     "candidate subject shrank cannot be established"),
        })
        certificate["delta"] = None
        certificate["certificate_sha256"] = _digest(certificate["reasons"])
        return certificate

    try:
        delta = coverage_delta(reference, candidate)
    except ValueError as exc:
        which = (UNUSABLE_CANDIDATE if "candidate" in str(exc)
                 else UNUSABLE_REFERENCE)
        certificate["reasons"].append({"reason": which, "what": str(exc)})
        certificate["delta"] = None
        certificate["certificate_sha256"] = _digest(certificate["reasons"])
        return certificate

    certificate["delta"] = delta

    dropped = delta["vertices"]["dropped"]
    if dropped:
        certificate["reasons"].append({
            "reason": VERTICES_LEFT,
            "what": (f"{len(dropped)} vertices the reference covered are "
                     f"absent from the candidate subject"),
            "vertices": dropped,
        })

    by_vertex = delta["faces"]["lost_by_vertex_absence"]
    if by_vertex:
        certificate["reasons"].append({
            "reason": FACES_LEFT_BY_VERTEX,
            "what": (f"{len(by_vertex)} faces lost a corner, so they left "
                     f"the collision subject with them"),
            "faces": [list(key) for key in by_vertex],
        })

    by_topology = delta["faces"]["lost_by_topology"]
    if by_topology:
        certificate["reasons"].append({
            "reason": FACES_LEFT_BY_TOPOLOGY,
            "what": (f"{len(by_topology)} faces are gone while every corner "
                     f"is still present -- invisible to a vertex-only check"),
            "faces": [list(key) for key in by_topology],
        })

    # A reference that declares NO faces disables the whole face
    # half of rule 2. `coverage_delta` compares an empty set with
    # an empty set, so it reports `identity_is_equal: true` and a
    # reader takes that as evidence that no face was lost. Refuse,
    # and overwrite the block that would have been misread.
    #
    # This runs AFTER the two face-loss blocks above on purpose:
    # they read `delta["faces"]["lost_by_..."]`, and replacing the
    # mapping before them would make those a KeyError.
    if not delta["faces"]["reference"]:
        certificate["reasons"].append({
            "reason": FACES_UNESTABLISHED,
            "what": ("the reference declares no faces, so face "
                     "coverage was never established and may not "
                     "be reported as clean"),
        })
        delta["faces"] = {
            "UNESTABLISHED": True,
            "why": ("the reference declares no faces, so face "
                    "coverage was not measured and may not be "
                    "reported as clean"),
        }

    omitted = _omitted_from_region_map(candidate)
    if omitted:
        certificate["reasons"].append({
            "reason": UNLABELLED_BY_OMISSION,
            "what": (f"{len(omitted)} candidate vertices carry no region "
                     f"entry at all; an unlabelled vertex must be carried "
                     f"as {UNLABELLED!r}, never absent by omission"),
            "vertices": omitted,
        })

    introduced = delta["vertices"]["introduced"]
    if introduced and not allow_introduced:
        certificate["reasons"].append({
            "reason": VERTICES_LEFT,
            "what": (f"{len(introduced)} vertices appear that the reference "
                     f"did not cover, and growth was not permitted here"),
            "vertices": introduced,
        })

    if not certificate["reasons"]:
        certificate["status"] = CERTIFIED
    certificate["certificate_sha256"] = _digest(
        {"status": certificate["status"], "delta": delta,
         "reasons": certificate["reasons"]})
    return certificate


def _omitted_from_region_map(subject):
    """Vertices in the subject with NO region entry whatsoever."""
    region_map = subject.get("vertex_region") or {}
    missing = []
    for vertex in subject.get("vertex_ids") or []:
        key = int(vertex)
        if (key not in region_map) and (str(key) not in region_map):
            missing.append(key)
    return sorted(missing)


def _subject_identity(subject):
    """Provenance of a compared subject, never its labels."""
    if not isinstance(subject, dict):
        return None
    return {
        "candidate_sha256": subject.get("candidate_sha256"),
        "evidence_digest": subject.get("evidence_digest"),
        "producer": subject.get("producer"),
        "probe_candidate_id": subject.get("probe_candidate_id"),
    }


def require_certified(reference, candidate, *, side=None,
                      allow_introduced=True):
    """`certify`, but a refusal STOPS the caller instead of informing it.

    This is the call an acceptance path makes. Returning a refusal that
    a caller may ignore is how warn-and-continue gets built by accident.
    """
    certificate = certify(reference, candidate, side=side,
                          allow_introduced=allow_introduced)
    if certificate["status"] != CERTIFIED:
        raise CoverageRefused(certificate)
    return certificate


# ---------------------------------------------------------------------
# the production seam
# ---------------------------------------------------------------------

def subject_from_probe_documents(probe, pads, side, vertex_fraction, *,
                                 reference_subject, **kwargs):
    """The real reader, then the gate. Refuses before anything is scored.

    Calls `factory.motion.pinchfeasibility.from_probe_documents`
    unchanged -- the normalization, the digest checks and the pad
    binding are all still that function's -- and then certifies the
    subject it returned against `reference_subject`.

    `reference_subject` has NO default. A default would make the
    unestablished case silently permissive, which is the exact failure
    mode this lane was opened for; passing None is allowed and is
    REFUSED loudly.
    """
    from factory.motion import pinchfeasibility as pf

    subject = pf.from_probe_documents(probe, pads, side, vertex_fraction,
                                      **kwargs)
    certificate = require_certified(reference_subject, subject, side=side)
    subject = dict(subject)
    subject["coverage_certificate"] = certificate
    return subject


def audit_probe_side(side_doc):
    """Can this raw probe side document support a coverage claim ALONE?

    Today: no, and that is the finding rather than a bug in this
    function. `posed_hand_probe` emits only the vertices that survived
    labelling, so the document cannot distinguish "the mesh has 1756
    vertices here" from "1776 were expected and 20 vanished". Until the
    probe carries a census, coverage can only be established by
    comparison against a reference -- which is why `certify` demands
    one.
    """
    fields = ("mesh_vertex_total", "expected_vertex_ids", "unlabelled_vertices")
    present = [name for name in fields if side_doc.get(name) is not None]
    absent = [n for n in fields if n not in present]
    return {
        "schema": SCHEMA,
        # PRESENCE IS NOT SUFFICIENCY. `bool(present)` made ONE
        # field enough. A document carrying `mesh_vertex_total`
        # alone cannot say WHICH vertices were expected, and one
        # carrying `expected_vertex_ids` without
        # `unlabelled_vertices` cannot say the gap between
        # expected and kept was ACCOUNTED FOR rather than lost.
        # All three, or the document certifies nothing.
        "self_sufficient": not absent,
        # "present but not enough" and "absent" are two different
        # repairs and must not read the same.
        "partial": bool(present) and bool(absent),
        "census_fields_present": present,
        "census_fields_absent": absent,
        "vertex_ids": len(side_doc.get("vertex_ids") or []),
        "why": ("a probe side document reports only the vertices that "
                "SURVIVED labelling, so on its own it cannot say how many "
                "were expected; without a census, coverage requires an "
                "exogenous reference"),
    }
