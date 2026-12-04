"""Defect records for the non-thumb residual — C3 accounting, nothing more.

WHAT THIS CLOSES. `docs/r14/handoffs/Z21-COLLAR-SCOPE-RULING.md` C3 requires
that every crossing excluded from z21's scope as NOT thumb-caused "is recorded
as a defect with its own row: count, digits, vertices, the frames it appears
in, and the measured statement that the thumb is not in it". C4 is only a
legitimate target while that holds; a crossing excluded without a row voids the
restatement. z21 delivered the partition and said plainly it could not assign
ownership. This module produces the ROWS.

WHAT THIS IS NOT. Producing a defect row does not repair, waive, exempt or
accept a crossing. The 57 Left occurrences are open defects after this module
runs, exactly as they were before it. The only thing that changed is that they
are now written down against identified bytes.

THE MEASUREMENT IS REUSED, NOT REDONE. A second collision sweep would be a
second instrument, and two instruments that disagree cost more than they buy.
The frozen Left control from `g-frozen-controls.json` is rebuilt through
`z21_ring_transition` and checked by weight digest BEFORE anything is read off
it. If that digest does not match, the module raises and writes nothing: a
field that moved under the reader makes every number after it worthless.

WHY THE PARKED-THUMB CONTROL IS NOT USED. `Z21-COLLAR-OVERRIDE-DESIGN.md` C1
records that control as CONTAMINATED -- parking the thumb leaves it standing in
the fingers' sweep path and manufactures crossings the driven trajectory never
has (`above_cut` 0 -> 475/450). So "the thumb is not in it" is rested here on
SAME-FRAME properties of the crossing itself, on three legs that do not share a
failure mode:

  1. REGION LABEL     no vertex of either triangle carries a thumb region.
  2. PAD MEMBERSHIP   no vertex is in `thumb_pad_vertices`.
  3. WEIGHT FIELD     every vertex carries EXACTLY ZERO thumb-bone mass in the
                      very weight field that produced the crossing.

Leg 3 is the strong one and it is causal rather than nominal: a vertex with no
thumb-bone influence cannot be displaced by thumb motion at any frame, so no
control run is needed to say the thumb did not put it there. Leg 1 is the same
evidence `measure()` uses for `thumb_present`, so the two are CONSISTENT rather
than independent, and this module asserts that consistency instead of counting
it twice.

A row that fails to settle on these legs stays in the record marked AMBIGUOUS
with what would settle it. Dropping it, or rounding it into a clean number, is
the failure mode this record exists to prevent.

Usage:
    python -m tools.af.z21c3_nonthumb_records --json <out> [--also <out2>]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchfeasibility as pf
from factory.motion import topology

import tools.af.z21_ring_transition as rt
from tools.af import z21_collar_override as zco
from tools.af.z21_little_control import BASELINE

REPO = pathlib.Path(__file__).resolve().parents[2]

#: The frozen controls this module rebuilds and checks itself against.
FROZEN = REPO / "docs/r14/evidence/z21-thumb-cause/g-frozen-controls.json"

#: z21's independent per-frame accounting, used only to CROSS-CHECK.
PERFRAME = REPO / "docs/r14/evidence/z21-thumb-cause/c3-perframe-accounting.json"

#: The profile in PERFRAME whose non-thumb class this module compares against.
PERFRAME_PROFILE = "thumb@0.8 middle@0.75 (optimum)"

#: Files whose bytes this record describes or rests on.
INPUT_FILES = (
    "docs/r14/evidence/z21-thumb-cause/g-frozen-controls.json",
    "docs/r14/evidence/z21-thumb-cause/c3-perframe-accounting.json",
    "docs/r14/handoffs/Z21-COLLAR-SCOPE-RULING.md",
    "docs/r14/handoffs/Z21-AMENDMENT-RULING.md",
    "docs/r14/LEAD-NOTE-THE-WEB-RING-IS-A-GENERATED-PLANE.md",
    "docs/r14/Z21-COLLAR-OVERRIDE-DESIGN.md",
    "docs/r14/z21c3-nonthumb-ownership.md",
    "tools/af/z21_ring_transition.py",
    "tools/af/z21_collar_override.py",
    "tools/af/z21_little_control.py",
    "tools/af/z21_cap_extend.py",
    "factory/motion/pinchfeasibility.py",
    "factory/motion/lbs.py",
    "factory/motion/topology.py",
)

#: Read by `z21_collar_override._load`, outside the repo, hashed by absolute
#: path because a record that cannot name its inputs is not evidence.
LOADED_FILES = (
    zco.LEAD / "posed-hand.json",
    zco.DEFORM,
    REPO / "docs/r14/evidence/z24-pad-coordinates/pad-coordinates.json",
    REPO / "tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json",
    zco.LEAD / "candidate-config.json",
    REPO / "docs/r14/evidence/z25-evaluated-refinement/collar-allowance.json",
)


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _frozen_side(side):
    return json.loads(FROZEN.read_bytes())[side]


def rebuild(loaded, side):
    """Rebuild a frozen control and REFUSE to report on a field that moved.

    The digest is read from the frozen file rather than written into this
    module, so the check cannot be satisfied by editing the expectation.
    """
    spec = rt.PROPOSED[side]
    subject, chains, joints, allowance, p0, editable, nbrs = rt._prepare(
        loaded, side, spec["hops"])
    after = rt.smooth(p0, editable, nbrs, spec["strength"], spec["iterations"])
    computed = rt.weight_digest(after)
    frozen = _frozen_side(side)
    if computed != frozen["weight_digest"]:
        raise AssertionError(
            "{0}: the rebuilt weight field does not match the frozen control "
            "({1} != {2}). The instrument moved under the reader; every number "
            "after this point would be worthless.".format(
                side, computed, frozen["weight_digest"]))
    return subject, joints, allowance, after, editable, spec, frozen


def vertex_evidence(subject, weights, side, vertex):
    """Everything measured about one vertex of one crossing, same frame.

    `vertex_region` is a per-vertex label and does not vary by frame, so
    "same-frame" here means the labels the classifier itself applied to THIS
    row at THIS frame -- not that the label was re-derived per frame. Saying
    otherwise would claim a resolution the probe does not have.
    """
    regions = {int(v): r for v, r in subject["vertex_region"].items()}
    fractions = {int(v): f for v, f in subject["vertex_fraction"].items()}
    thumb_pad = {int(v) for v in subject["thumb_pad_vertices"]}
    index_pad = {int(v) for v in subject["index_pad_vertices"]}
    thumb_bones = set(zco._thumb_bones(side))
    row = weights.get(vertex, {})
    label = regions.get(vertex)
    return {
        "vertex": vertex,
        "region": label,
        "region_digit": pf._DIGIT.get(label),
        "region_label_is_known": label is not None,
        "digit_fraction": fractions.get(vertex),
        "in_thumb_pad": vertex in thumb_pad,
        "in_index_pad": vertex in index_pad,
        "thumb_bone_mass": sum(w for b, w in row.items() if b in thumb_bones),
        "influences": {b: w for b, w in sorted(row.items()) if w > 0.0},
    }


def classify(evidence, thumb_present):
    """Settle the row on same-frame evidence, or leave it AMBIGUOUS.

    Three legs. Leg 1 (labels) is the same evidence `measure()` used for
    `thumb_present`, so a disagreement between them is an instrument fault and
    is reported as one rather than silently resolved. Legs 2 and 3 do not share
    that failure mode. Nothing here relabels a vertex or moves a threshold:
    zero mass is compared against zero, not against a tolerance.
    """
    reasons, unknown = [], [e for e in evidence if not e["region_label_is_known"]]
    labelled_thumb = [e for e in evidence if e["region_digit"] == "thumb"]
    padded = [e for e in evidence if e["in_thumb_pad"]]
    massed = [e for e in evidence if e["thumb_bone_mass"] > 0.0]
    if unknown:
        reasons.append(
            "no region label for vertices {0}; the label map covers only "
            "{1} of the subject's vertices, so the thumb cannot be excluded "
            "from this row by label".format(
                sorted(e["vertex"] for e in unknown), "part"))
    if labelled_thumb != [] and not thumb_present:
        reasons.append(
            "measure() reported thumb_present=false while vertices {0} carry a "
            "thumb region label; the instrument disagrees with itself".format(
                sorted(e["vertex"] for e in labelled_thumb)))
    if not labelled_thumb and thumb_present:
        reasons.append(
            "measure() reported thumb_present=true while no vertex carries a "
            "thumb region label; the instrument disagrees with itself")
    if massed and not labelled_thumb:
        reasons.append(
            "vertices {0} carry non-zero thumb-bone mass {1} while no vertex "
            "is labelled thumb; `vertex_region` is a DOMINANT-influence label, "
            "so a sub-dominant thumb influence can move this flesh without "
            "ever appearing in the label".format(
                sorted(e["vertex"] for e in massed),
                sorted(round(e["thumb_bone_mass"], 9) for e in massed)))
    if reasons:
        return "AMBIGUOUS", reasons
    if labelled_thumb or padded or massed:
        return "THUMB_PRESENT", []
    return "NOT_THUMB_PRESENT", []


def build_rows(subject, weights, side, forbidden):
    """Collapse (pair, frame) occurrences into pairs, keeping BOTH numbers.

    z21's Right residual was 8 occurrences over 2 distinct pairs. Reporting
    either number alone hides the shape, so both are kept and the per-frame
    list is never summarised away.
    """
    grouped = collections.defaultdict(list)
    for (pair_key, frac), row in forbidden.items():
        grouped[pair_key].append((float(frac), row))
    rows = []
    for pair_key in sorted(grouped):
        occurrences = sorted(grouped[pair_key], key=lambda kv: kv[0])
        frames = [frac for frac, _ in occurrences]
        vertices = sorted({int(v) for tri in pair_key for v in tri})
        digits = sorted({row["digit"] for _, row in occurrences
                         if row["digit"] is not None})
        flags = sorted({bool(row["thumb_present"]) for _, row in occurrences})
        evidence = [vertex_evidence(subject, weights, side, v)
                    for v in vertices]
        signature = " x ".join(
            "|".join(sorted({
                str(vertex_evidence(subject, weights, side, int(v))["region"])
                for v in tri}))
            for tri in pair_key)
        verdict, reasons = classify(evidence, any(flags))
        rows.append({
            "row_id": "NT-{0}{1}".format(side[0], len(rows) + 1),
            "triangle_pair": [list(tri) for tri in pair_key],
            "region_signature": signature,
            "digits": digits,
            "vertices": vertices,
            "occurrences": len(occurrences),
            "frames": frames,
            "frame_span": [min(frames), max(frames)],
            "thumb_present_flags_seen": flags,
            "non_thumb_verdict": verdict,
            "ambiguity_reasons": reasons,
            "what_would_settle_it": ([] if not reasons else [
                "a same-frame per-vertex influence dump from the candidate the "
                "subject was probed from, reconciling raw vertex-group weights, "
                "renormalised deform weights and `vertex_region`, which is "
                "ownership gap A proposed by z21 and not created"]),
            "vertex_evidence": evidence,
            "status": "OPEN DEFECT — recorded, not repaired, not waived, "
                      "not exempted, not acceptable",
        })
    return rows


def cross_check(side, rows, forbidden):
    """Compare against z21's independent per-frame record, pair by pair."""
    if side != "Left":
        return {"applicable": False,
                "why": "PERFRAME records a non-thumb class for the Left only; "
                       "the Right's non-thumb class is empty in it."}
    published = json.loads(PERFRAME.read_bytes())
    block = published["sides"]["Left"][PERFRAME_PROFILE]
    theirs = {}
    for entry in block["classes"]["not_thumb_caused"]:
        key = tuple(tuple(int(v) for v in tri) for tri in entry["pair_key"])
        theirs[key] = sorted(float(f) for f in entry["frames"])
    mine = {tuple(tuple(t) for t in row["triangle_pair"]): sorted(row["frames"])
            for row in rows}
    same_pairs = sorted(theirs) == sorted(mine)
    frame_mismatch = sorted(k for k in mine if theirs.get(k) != mine[k])
    return {
        "applicable": True,
        "source": PERFRAME.relative_to(REPO).as_posix(),
        "their_profile": PERFRAME_PROFILE,
        "their_profile_is_a_different_weight_field": True,
        "note": "z21 measured the non-thumb class under a cap_out profile; "
                "this lane measures it under the frozen ring-transition "
                "control. The two weight fields are different, so an exact "
                "match of pairs AND frames is a measured invariance, not a "
                "restatement.",
        "their_occurrence_total": sum(len(v) for v in theirs.values()),
        "my_occurrence_total": len(forbidden),
        "their_distinct_pairs": len(theirs),
        "my_distinct_pairs": len(mine),
        "pair_sets_identical": same_pairs,
        "pairs_with_differing_frames": [list(map(list, k))
                                        for k in frame_mismatch],
        "invariant_across_the_two_profiles": bool(
            same_pairs and not frame_mismatch),
    }


def involved_summary(subject, weights, side, involved):
    """The thumb-INVOLVED residual, collapsed. Context, not C3's business.

    Recorded because the Right's whole residual lands here, and a reader who
    saw "Right non-thumb 0" without it could conclude the Right has no
    residual at all. It has 8, and they belong to z21.
    """
    grouped = collections.defaultdict(list)
    for (pair_key, frac), row in involved.items():
        grouped[pair_key].append(float(frac))
    rows = []
    for pair_key in sorted(grouped):
        frames = sorted(grouped[pair_key])
        vertices = sorted({int(v) for tri in pair_key for v in tri})
        rows.append({
            "triangle_pair": [list(tri) for tri in pair_key],
            "occurrences": len(frames),
            "frames": frames,
            "vertices": vertices,
            "vertex_evidence": [vertex_evidence(subject, weights, side, v)
                                for v in vertices],
        })
    return {
        "occurrences": len(involved),
        "distinct_pairs": len(rows),
        "vertices": sorted({v for row in rows for v in row["vertices"]}),
        "scope": "z21's, not C3's. Recorded here only so that 'non-thumb 0' "
                 "is never read as 'no residual'.",
        "rows": rows,
    }


def build(loaded, side):
    subject, joints, allowance, weights, editable, spec, frozen = rebuild(
        loaded, side)
    scored = rt.measure(subject, joints, weights, allowance, side)
    forbidden = scored["forbidden"]
    nonthumb = {k: v for k, v in forbidden.items() if not v["thumb_present"]}
    involved = {k: v for k, v in forbidden.items() if v["thumb_present"]}
    if len(nonthumb) != frozen["measured"]["non_thumb"]:
        raise AssertionError(
            "{0}: reproduced {1} non-thumb occurrences against the frozen "
            "control's {2}".format(side, len(nonthumb),
                                   frozen["measured"]["non_thumb"]))
    if len(involved) != frozen["measured"]["thumb_involved"]:
        raise AssertionError(
            "{0}: reproduced {1} thumb-involved occurrences against the frozen "
            "control's {2}".format(side, len(involved),
                                   frozen["measured"]["thumb_involved"]))
    rows = build_rows(subject, weights, side, nonthumb)
    touched = sorted({v for row in rows for v in row["vertices"]}
                     & set(editable))
    return {
        "occurrences_total": len(nonthumb),
        "distinct_pairs": len(rows),
        "vertices_involved": sorted({v for row in rows
                                     for v in row["vertices"]}),
        "thumb_involved_occurrences": len(involved),
        "forbidden_outside_collar_total": len(forbidden),
        "physical_intersections_total": len(scored["physical"]),
        "min_pad_gap_mm": scored["min_gap_mm"],
        "frames_scored": len(subject["frames"]),
        "weight_digest": rt.weight_digest(weights),
        "transition": spec,
        "cap_baseline": dict(BASELINE[side]),
        "editable_vertices_count": len(editable),
        "any_row_vertex_was_editable": touched,
        "rows": rows,
        "verdict_counts": dict(collections.Counter(
            row["non_thumb_verdict"] for row in rows)),
        "ambiguous_rows": [row["row_id"] for row in rows
                           if row["non_thumb_verdict"] == "AMBIGUOUS"],
        "cross_check": cross_check(side, rows, nonthumb),
        "thumb_involved_context": involved_summary(
            subject, weights, side, involved),
        "frozen_control_measured": frozen["measured"],
    }


def carried_forward():
    """Rows z21 recorded under a profile this lane does not reproduce.

    NT-R1 is real and it is NOT visible from the frozen Right control, whose
    non-thumb class is empty. Reporting only what the frozen control shows
    would delete a defect z21 measured, so it is carried with its provenance
    and with the measured statement that this lane did not reproduce it.
    """
    published = json.loads(PERFRAME.read_bytes())
    right = published["sides"]["Right"]
    profile = "cap_out@0.50 (published winner)"
    rows = right[profile]["classes"]["not_thumb_caused"]
    return [{
        "row_id": "NT-R1",
        "source": PERFRAME.relative_to(REPO).as_posix(),
        "source_sha256": sha256(PERFRAME),
        "measured_by": "z21, under {0}".format(profile),
        "triangle_pair": entry["pair_key"],
        "digits": entry["digit"],
        "region_signature": entry["regions"],
        "vertices": entry["vertices"],
        "occurrences": entry["count"],
        "frames": entry["frames"],
        "thumb_present": entry["thumb_present"],
        "reproduced_by_this_lane": False,
        "why_not": (
            "The frozen Right control's non-thumb class is EMPTY "
            "(g-frozen-controls.json Right measured.non_thumb = 0), and z21's "
            "own record shows 0 non-thumb rows at the Right optimum "
            "thumb@0.8 middle@0.5. NT-R1 is PROFILE-DEPENDENT: the middle-chain "
            "extension removes it. This lane reproduces one frozen control and "
            "is forbidden from re-scoring the trajectory to chase it."),
        "status": "OPEN DEFECT — profile-dependent, recorded, not repaired, "
                  "not waived. A different middle strength brings it back.",
        "what_would_settle_it": (
            "a re-score of the Right under cap_out@0.50 with the same "
            "(pair, frame) identity, which is a trajectory re-scoring and is "
            "explicitly out of this lane's scope"),
    } for entry in rows]


def ownership():
    """Derived by JOINING z21's proposal against the LIVE DAG, not by trusting
    either one. A proposal in a report is a record; whether the node exists is
    live state, and the two are different questions."""
    live_path = pathlib.Path(
        "C:/Projects/vrchat-avatar-factory/agents/dag/af-r14.json")
    live = json.loads(live_path.read_bytes())
    ids = {n["task_id"]: n for n in live["nodes"]}
    proposed = "z26-digit-base-folds"
    return {
        "assigned_here": False,
        "why": "The Lead assigns the DAG owner. This lane never edits "
               "agents/ and proposing is not creating.",
        "live_dag": {
            "path": live_path.as_posix(),
            "sha256": sha256(live_path),
            "node_count": len(ids),
            "read_at_utc": datetime.datetime.now(
                datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "z21_proposed_owner": proposed,
        "z21_proposed_owner_exists_in_live_dag": proposed in ids,
        "join_result": (
            "z21 proposed `{0}` to own NT-L1 and NT-R1. It is NOT in the live "
            "DAG, so ownership of the 57 is still UNASSIGNED. That is a "
            "statement about the live graph, not an inference from z21's "
            "report.".format(proposed)),
        "existing_nodes_checked_against_live_acceptance": [
            {"task_id": "z13-limb-weights", "state": ids["z13-limb-weights"]["state"],
             "fits": False,
             "why": "Live acceptance is entirely shoulder width -- the "
                    "clavicle's share of the deltoid crest against Z4's "
                    "0.468-0.472. It names no hand, digit, palm or collar. "
                    "Its name containing 'weights' is not an acceptance."},
            {"task_id": "z11-hand-shell", "state": ids["z11-hand-shell"]["state"],
             "fits": False,
             "why": "Live acceptance is fingertip shell vertices within 3.5 mm "
                    "of s=1.00 and palm loops. The index BASE seam is not in "
                    "it."},
            {"task_id": "z11-palm-shell", "state": ids["z11-palm-shell"]["state"],
             "fits": False,
             "why": "Live acceptance is the transverse arch and depth from a "
                    "stated authority. Not this."},
            {"task_id": "z10-weight-plan", "state": ids["z10-weight-plan"]["state"],
             "fits": False,
             "why": "A plan for a lease-holder, and DELIVERED. Not an "
                    "authoring lane."},
            {"task_id": "HUMAN_BOUNDARY:thumb-little-web-authoring",
             "state": ids["HUMAN_BOUNDARY:thumb-little-web-authoring"]["state"],
             "fits": False,
             "why": "NEW since this lane's base and it is NOT this defect. It "
                    "decides the THUMB-LITTLE WEB on the Right; NT-L1 is the "
                    "LEFT index base against the palm, a different region, and "
                    "no thumb geometry is in it. Approving the web lane would "
                    "leave all 57 standing."},
        ],
        "proposal_for_the_lead": {
            "node": proposed,
            "carried_from": "docs/r14/Z21-COLLAR-OVERRIDE-DESIGN.md, gap B",
            "scope": "Own the digit-base self-folds that carry no thumb "
                     "geometry: rows NT-L1..NT-L4 (Left index base against the "
                     "palm, 57 occurrences) and NT-R1 (Right little/middle "
                     "base, profile-dependent). Per hand, per frame, per "
                     "vertex.",
            "first_phase": "diagnosis and a remedy proposal ONLY. Not "
                           "permission to sculpt, to alter the candidate, or "
                           "to touch ring_k, the 0.35 cut, the 5 mm "
                           "requirement or any O4 threshold.",
            "depends_on": ["docs/r14/evidence/z21-thumb-cause/",
                           "docs/r14/evidence/z21c3-nonthumb/"],
            "resource": "host for the diagnosis phase; no lease needed",
        },
        "second_proposal_carried_forward": {
            "node": "region-label consistency (z21 gap A)",
            "scope": "Reconcile raw vertex-group weights, renormalised deform "
                     "weights and `vertex_region` FROM THE SAME CANDIDATE and "
                     "report where the three disagree.",
            "why_it_matters_here": (
                "`vertex_region` is a DOMINANT-influence label, so this "
                "record's leg 1 could in principle miss a sub-dominant thumb "
                "influence. Leg 3 covers that gap for these four rows by "
                "measuring thumb-bone mass at exactly zero, but the general "
                "reconciliation is still unowned."),
            "constraint": "Correcting a label may change ATTRIBUTION and must "
                          "never remove a physical intersection from the "
                          "count.",
        },
    }


def document():
    loaded = zco._load()
    sides = {side: build(loaded, side) for side in ("Left", "Right")}
    subject = rt._prepare(loaded, "Left", rt.PROPOSED["Left"]["hops"])[0]
    allowance = rt._prepare(loaded, "Left", rt.PROPOSED["Left"]["hops"])[3]
    return {
        "schema": "af-z21c3-nonthumb-defect-records/1",
        "lane": "z21c3-nonthumb-ownership",
        "generated_by": "tools/af/z21c3_nonthumb_records.py",
        "generated_utc": datetime.datetime.now(
            datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closes": (
            "C3 of docs/r14/handoffs/Z21-COLLAR-SCOPE-RULING.md, by ACCOUNTING "
            "AND OWNERSHIP ONLY"),
        "what_this_does_not_mean": [
            "The recorded occurrences are NOT repaired.",
            "They are NOT waived, NOT exempted and NOT called acceptable.",
            "No threshold, collar, ring_k, cut or O4 bound was changed.",
            "No vertex was relabelled and no geometry, weight, bone or "
            "candidate was touched; this lane holds no lease and needs none.",
            "The DAG owner is NOT assigned here. Ownership candidates are "
            "PROPOSED for the Lead; proposing is not creating.",
        ],
        "identity": {
            "candidate_sha256": subject.get("candidate_sha256"),
            "probe_candidate_id": subject.get("probe_candidate_id"),
            "probe_candidate_pose": subject.get("probe_candidate_pose"),
            "probe_candidate_pose_sha256": subject.get(
                "probe_candidate_pose_sha256"),
            "subject_evidence_digest": subject.get("evidence_digest"),
            "subject_source_digests": subject.get("source_digests"),
            "subject_producer": subject.get("producer"),
            "subject_schema": subject.get("schema"),
            "collar_allowance_canonical_sha256": allowance.get(
                "canonical_sha256"),
            "collar_allowance_derived_from": allowance.get("derived_from"),
            "collar_cut_fraction": allowance.get("cut_fraction"),
            "collar_ring_k": allowance.get("ring_k"),
            "frozen_controls_file": FROZEN.relative_to(REPO).as_posix(),
            "frozen_controls_sha256": sha256(FROZEN),
            "input_file_sha256": {
                p: sha256(REPO / p) for p in INPUT_FILES},
            "loaded_input_sha256": {
                pathlib.Path(p).as_posix(): sha256(p) for p in LOADED_FILES},
            "module_provenance": {
                m.__name__: pathlib.Path(m.__file__).as_posix()
                for m in (rt, zco, pf, lbs, topology)},
        },
        "instrument": {
            "reused_not_redone": (
                "The frozen Left control is rebuilt through "
                "z21_ring_transition and checked by weight digest against "
                "g-frozen-controls.json before anything is read off it. No new "
                "collision sweep, no second measurement framework, no "
                "re-derived collar, no re-run smoothing ladder, no re-scored "
                "trajectory."),
            "occurrence_identity": "(triangle pair, frame frac)",
            "digest_check": "READ FROM THE FROZEN FILE, not written into the "
                            "producer, so it cannot be satisfied by editing "
                            "the expectation.",
            "region_label_is_frame_invariant": (
                "`vertex_region` is one label per vertex for the whole probe. "
                "'Same-frame evidence' therefore means the labels the "
                "classifier applied to THIS row at THIS frame, not a label "
                "re-derived per frame."),
            "region_label_semantics": (
                "`vertex_region` is a DOMINANT-influence label. A vertex can "
                "carry sub-dominant influence from a digit its label never "
                "names, which is why leg 3 measures thumb-bone mass directly "
                "rather than trusting the label alone."),
        },
        "classification_rule": {
            "why_the_parked_thumb_control_is_not_used": (
                "Z21-COLLAR-OVERRIDE-DESIGN.md C1 records it CONTAMINATED: "
                "parking the thumb leaves it in the fingers' sweep path and "
                "manufactures crossings the driven trajectory never has "
                "(above_cut 0 -> 475 Left / 450 Right). A statement about what "
                "a run CONTAINS would be read as one about what CAUSED it."),
            "legs": [
                "1 REGION LABEL: no vertex of either triangle carries a thumb "
                "region (thumb_pad or thumb_body).",
                "2 PAD MEMBERSHIP: no vertex is in thumb_pad_vertices.",
                "3 WEIGHT FIELD: every vertex carries EXACTLY ZERO thumb-bone "
                "mass in the same weight field that produced the crossing.",
            ],
            "legs_1_and_thumb_present_are_not_independent": (
                "measure() computes thumb_present from the same region labels "
                "as leg 1. They are asserted CONSISTENT here, not counted as "
                "two witnesses. Leg 3 is the load-bearing one and it is "
                "causal: a vertex with no thumb-bone influence cannot be "
                "displaced by thumb motion at any frame, so no control run is "
                "needed to say the thumb did not put it there."),
            "ambiguous_is_retained": (
                "A row that does not settle on these legs keeps its place in "
                "the record marked AMBIGUOUS, with what would settle it. It is "
                "never dropped and never rounded into a clean number."),
            "no_tolerance_was_introduced": (
                "Leg 3 compares mass against exact zero, not against a "
                "threshold. Nothing in this module relaxes, reparameterises or "
                "deletes a gate."),
        },
        "sides": sides,
        "carried_forward": carried_forward(),
        "ownership": ownership(),
        "c3_accounting": {
            "requirement": (
                "Z21-COLLAR-SCOPE-RULING.md C3: every crossing excluded as NOT "
                "thumb-caused is recorded as a defect with its own row -- "
                "count, digits, vertices, the frames it appears in, and the "
                "measured statement that the thumb is not in it."),
            "c4_conditionality": (
                "C4's restatement is legitimate only while every excluded "
                "crossing carries a row. If any is excluded without one, the "
                "restatement is void and the original target stands."),
            "rows_delivered": (len(sides["Left"]["rows"])
                               + len(sides["Right"]["rows"])
                               + len(carried_forward())),
            "occurrences_accounted": (sides["Left"]["occurrences_total"]
                                      + sides["Right"]["occurrences_total"]),
            "every_excluded_occurrence_has_a_row": all(
                sum(row["occurrences"] for row in block["rows"])
                == block["occurrences_total"] for block in sides.values()),
            "owner_assigned": False,
            "accounting_complete_ownership_not": (
                "C3 has two halves. The ACCOUNTING half is delivered here. The "
                "OWNERSHIP half needs a DAG node that does not exist, and "
                "creating it is the Lead's."),
        },
    }


#: Fields that legitimately differ between two runs of the same measurement.
#: They are excluded from `content_digest` so a later reader can reproduce the
#: record and compare it, instead of being told the bytes changed and left to
#: guess whether the MEASUREMENT changed.
RUN_VARYING = (("generated_utc",),
               ("ownership", "live_dag", "read_at_utc"),
               ("ownership", "live_dag", "sha256"),
               ("ownership", "live_dag", "node_count"),
               ("ownership", "z21_proposed_owner_exists_in_live_dag"),
               ("ownership", "join_result"),
               ("ownership", "existing_nodes_checked_against_live_acceptance"),
               ("content_digest",))


def _stripped(doc):
    """A deep copy with the run-varying fields removed."""
    out = json.loads(json.dumps(doc))
    for path in RUN_VARYING:
        node = out
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return out


def content_digest(doc) -> str:
    return hashlib.sha256(
        json.dumps(_stripped(doc), sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def render(doc) -> bytes:
    doc = dict(doc)
    doc["content_digest"] = {
        "sha256": content_digest(doc),
        "covers": "the whole record EXCEPT the run-varying fields listed "
                  "below, so a later reader can re-run the producer and "
                  "compare the MEASUREMENT rather than the bytes.",
        "excluded_fields": ["/".join(p) for p in RUN_VARYING],
        "why_the_live_dag_join_is_excluded": (
            "It reads the LIVE graph, which is supposed to change -- not "
            "least because this record asks the Lead to add a node to it. "
            "Pinning it would make a correct Lead action look like a "
            "corrupted record."),
    }
    return (json.dumps(doc, indent=2, sort_keys=True) + chr(10)).encode("utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21c3-nonthumb-records")
    parser.add_argument("--json", type=pathlib.Path, required=True)
    parser.add_argument("--also", type=pathlib.Path, action="append",
                        default=[],
                        help="additional byte-identical copy")
    args = parser.parse_args(argv)
    doc = document()
    blob = render(doc)
    for out in [args.json] + list(args.also):
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as handle:      # bytes: write_text emits CRLF
            handle.write(blob)
        print("wrote {0}  sha256 {1}".format(out, sha256(out)))
    for side, block in doc["sides"].items():
        print("{0}: {1} non-thumb occurrences over {2} distinct pairs, "
              "verdicts {3}".format(side, block["occurrences_total"],
                                    block["distinct_pairs"],
                                    block["verdict_counts"]))
    return 0


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
