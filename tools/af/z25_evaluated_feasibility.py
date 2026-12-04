"""Reproducible host orchestration for z25 evaluated-skin evidence.

This tool never opens Blender.  Its first phase consumes the existing
evaluated coarse receipt and emits the bounded explicit fraction plan
that the separately attested probe may run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from factory.motion import lbs as lbs_mod
from factory.motion import pinchcontinuity as continuity
from factory.motion import pinchfeasibility as pinch
from factory.motion import thumbsolve
from factory.supervisor import attest

PLAN_SCHEMA = "af-z25-refinement-fractions/1"
EVIDENCE_SCHEMA = "af-z25-evaluated-feasibility/2"
MANIFEST_SCHEMA = "af-z25-evidence-manifest/1"

#: SOURCES A MANIFEST MAY PIN BY DIGEST, and the list is short on
#: purpose.
#:
#: A pin says "this evidence was produced by exactly this content",
#: which is what lets an INSTRUMENT be superseded without retroactively
#: invalidating finished evidence. It is only sound for things that
#: PRODUCED the evidence.
#:
#: `candidate` is deliberately absent. It is the SUBJECT, and its
#: digest is what `bound_candidates` compares every document against.
#: Pinning it would let the manifest supply the very number the
#: identity check is made against, so a manifest could point
#: `files.candidate` at one .blend and assert the digest of another --
#: the check would pass and the evidence would be about neither. The
#: subject is hashed live, always.
PINNABLE = frozenset({"probe_script", "evidence_tool", "host_evaluator"})
REANALYSIS_SCHEMA = "af-z25-refinement-reanalysis/1"
COLLAR_SCHEMA = "af-z25-collar-allowance/1"
CONTINUITY_SCHEMA = "af-z25-continuity-certificate/1"

#: Gary's ruling of 2026-09-06 on the S4-A stop, verbatim. A
#: clearance certificate cannot pass on a candidate that already
#: interpenetrates in the forbidden class, so requiring it before
#: the collar is repaired requires the impossible. z25 was asked
#: WHAT MUST CHANGE, and that is answered.
ROUTE_C_SCOPE = (
    "<= 5 mm real pad reach and an executable trajectory on the u"
    "nchanged 8.4.0 geometry; collision validity requires the thumb-collar "
    "weight override, located by the k = 1 collar allowance; the clearance "
    "certificate transfers to z21's acceptance on the corrected candidate; "
    "orientation diagnostic only")
SIDES = ("Left", "Right")
LIMIT_IDS = (
    "REST_POSE_LIMIT",
    "CMC_MCP_IP_DOF_LIMIT",
    "JOINT_RANGE_LIMIT",
    "THUMB_ROOT_METACARPAL_PLACEMENT",
    "PALM_THENAR_GEOMETRY_LIMIT",
    "INDEX_PAD_POSITION",
    "THUMB_PAD_POSITION",
    "CHAIN_LENGTH_SEGMENT_PROPORTION",
    "COLLISION_SURFACE_THICKNESS",
    "FIXTURE_SOLVER_SEARCH_SPACE_LIMIT",
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load(path):
    path = Path(path)
    payload = path.read_bytes()
    return json.loads(payload), _sha256(payload)


def _finite_float(value, *, name, positive=False):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        qualification = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualification}") from exc
    if not math.isfinite(number) or (positive and number <= 0.0):
        qualification = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualification}")
    return number


def _distance(left, right):
    try:
        left_point = tuple(float(left[index]) for index in range(3))
        right_point = tuple(float(right[index]) for index in range(3))
    except (IndexError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("distance points must be finite 3D coordinates") from exc
    if not all(math.isfinite(value) for value in (*left_point, *right_point)):
        raise ValueError("distance points must be finite 3D coordinates")
    distance = math.dist(left_point, right_point)
    if not math.isfinite(distance):
        raise ValueError("distance must be finite")
    return distance


def _point(value):
    try:
        point = tuple(float(value[key]) for key in "FSN")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("point must carry finite F, S and N") from exc
    if not all(math.isfinite(component) for component in point):
        raise ValueError("point must carry finite F, S and N")
    return point


def uniform_trajectory_subject(merged, coarse):
    """Select the original equally spaced trajectory from a merged receipt.

    Adaptive fractions improve local gap and collision coverage, but their
    unequal time steps are not comparable to O4's pre-registered continuity
    statistic.  Endpoint controls recovered by the refinement receipt remain
    attached because frames come from the validated merge.
    """
    try:
        wanted = [float(row["frac"])
                  for row in coarse.get("frames") or []]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("coarse trajectory fractions must be finite") from exc
    if len(wanted) < 2:
        raise ValueError("the coarse trajectory needs at least two frames")
    if not all(math.isfinite(value) for value in wanted):
        raise ValueError("coarse trajectory fractions must be finite")
    intervals = [wanted[index + 1] - wanted[index]
                 for index in range(len(wanted) - 1)]
    if (min(intervals) <= 0.0 or
            max(intervals) - min(intervals) > 1.0e-9):
        raise ValueError("the coarse trajectory is not uniformly spaced")
    available = {float(row["frac"]): row
                 for row in merged.get("frames") or []}
    missing = [fraction for fraction in wanted if fraction not in available]
    if missing:
        raise ValueError(
            f"merged receipt misses coarse fractions {missing}")
    subject = copy.deepcopy(merged)
    subject["frames"] = [copy.deepcopy(available[fraction])
                         for fraction in wanted]
    subject["opposition_facts"] = {}
    subject["trajectory_subset"] = {
        "source": "original uniformly spaced coarse evaluated probe",
        "sample_count": len(wanted),
        "adaptive_samples_excluded_from_continuity": True,
        "why": ("O4 max-step/median-step compares equal-time samples; "
                "adaptive collision fractions have unequal time steps."),
    }
    return subject


def compact_collision(collision):
    """Keep every pair occurrence without quadratic delta duplication.

    Each occurrence now carries the topology-bound collar verdict that
    decides it, and -- as a DIAGNOSTIC that decides nothing -- whether its
    exact pair identity existed at frac=0. Both are recorded per
    occurrence rather than summarised, because the aggregate counts are
    exactly what could not tell a migrating seam from a fold.
    """
    allowance = collision.get("allowance_document")
    rest_index = collision.get("rest_frame_index")
    rest_keys = set()
    frames_in = collision.get("frames") or []
    if rest_index is not None and 0 <= rest_index < len(frames_in):
        rest_keys = {
            tuple(tuple(int(vertex) for vertex in triangle)
                  for triangle in row["pair_key"])
            for row in frames_in[rest_index].get("intersections") or []
        }
    frame_fields = (
        "frac", "status", "above_fraction", "intersection_eps_mm",
        "by_classification", "candidate_pairs",
        "tested_nonadjacent_pairs", "shared_vertex_pairs_excluded",
        "forbidden_intersections", "attachment_intersections",
        "unmeasured_intersections", "measurement", "coplanar_blind_spot",
    )
    frames = []
    catalog = {}
    for frame_index, frame in enumerate(collision.get("frames") or []):
        row = {key: copy.deepcopy(frame.get(key)) for key in frame_fields
               if key in frame}
        frames.append(row)
        for item in frame.get("intersections") or []:
            pair_key = tuple(tuple(int(vertex) for vertex in triangle)
                             for triangle in item["pair_key"])
            entry = catalog.setdefault(pair_key, {
                "pair_key": pair_key,
                "surface_regions": copy.deepcopy(
                    item.get("surface_regions")),
                "attachment_digit": copy.deepcopy(
                    item.get("attachment_digit")),
                "attachment_fraction_range": copy.deepcopy(
                    item.get("attachment_fraction_range")),
                "thumb_fraction_range": copy.deepcopy(
                    item.get("thumb_fraction_range")),
                "occurrences": [],
            })
            entry["occurrences"].append({
                "frame_index": frame_index,
                "classification": item.get("classification"),
                "intersection_above_fraction": item.get(
                    "intersection_above_fraction"),
                "intersection_segment_mm": _finite_float(
                    item.get("intersection_segment_mm"),
                    name="intersection_segment_mm"),
                "collar_verdict": pinch.classify_against_collar(
                    item, allowance)["verdict"],
                "in_rest_whitelist": pair_key in rest_keys,
            })
    delta_fields = (
        "rest_count", "posed_count", "persistent_count",
        "introduced_count", "resolved_count",
        "counts_alone_are_insufficient", "frame_status",
        "pair_delta_status", "introduced_by_classification",
    )
    pair_deltas = [
        {key: copy.deepcopy(row.get(key)) for key in delta_fields
         if key in row}
        for row in collision.get("pair_deltas") or []
    ]
    return {
        "status": collision.get("status"),
        "allowance": copy.deepcopy(collision.get("allowance")),
        "authority": collision.get("authority"),
        "forbidden_intersections": collision.get(
            "forbidden_intersections"),
        "unmeasured_intersections": collision.get(
            "unmeasured_intersections"),
        "rest_frame_index": collision.get("rest_frame_index"),
        "pair_delta_status": collision.get("pair_delta_status"),
        "rest_whitelist_pair_count": collision.get(
            "rest_whitelist_pair_count"),
        "rest_whitelist_method": collision.get(
            "rest_whitelist_method"),
        "rest_whitelist_is_diagnostic_only": True,
        "introduced_pair_count": collision.get("introduced_pair_count"),
        "introduced_pair_occurrences": collision.get(
            "introduced_pair_occurrences"),
        "stop_reasons": copy.deepcopy(collision.get("stop_reasons") or []),
        "frames": frames,
        "pair_deltas": pair_deltas,
        "pair_catalog": [catalog[key] for key in sorted(catalog)],
        "pair_identities_preserved": True,
        "identity_encoding": {
            "pair_key_stored_once": True,
            "occurrence_references_frame_index": True,
            "lossless_pair_occurrences": True,
            "delta_pair_lists_omitted_as_derivable": True,
        },
        "continuous_swept_proof": False,
    }


def classify_limits(side_records, candidate_config, old_pool, geometry=None):
    """Separate the ten z25 limits after bilateral evaluated proof.

    The result is intentionally scoped to mathematical/sampled feasibility.
    It does not claim that the pose has been authored into the production rig,
    that Humanoid retargeting preserves it, or that unsampled instants are a
    continuous collision proof.
    """
    directional = (
        "across_palm_progress", "volar_excursion", "target_approach",
        "bilateral_handedness",
    )
    sampled_conditions = (*directional, "executable_trajectory")
    def tri_state(statuses):
        statuses = list(statuses)
        if statuses and all(status == pinch.PASS for status in statuses):
            return True
        if pinch.FAIL in statuses:
            return False
        return None

    pinch_statuses = [
        side_records.get(side, {}).get("pinch", {}).get("status")
        for side in SIDES]
    directional_statuses = [
        side_records.get(side, {}).get("opposition", {}).get(
            "conditions", {}).get(name, {}).get("verdict")
        for side in SIDES for name in directional]
    collision_statuses = [
        side_records.get(side, {}).get("collision", {}).get("status")
        for side in SIDES]
    executable_statuses = [
        side_records.get(side, {}).get("opposition", {}).get(
            "conditions", {}).get("executable_trajectory", {}).get("verdict")
        for side in SIDES]
    real_pad_gap_reachable = tri_state(pinch_statuses)
    sampled_reach_feasible = tri_state([
        *pinch_statuses, *directional_statuses])
    sampled_geometry_feasible = tri_state([
        *pinch_statuses, *directional_statuses,
        *collision_statuses, *executable_statuses,
    ])

    unresolved_conditions = []
    if not all(side_records.get(side, {}).get("collision", {}).get(
            "status") == pinch.PASS for side in SIDES):
        unresolved_conditions.append("collision_pair_identity")
    for name in sampled_conditions:
        if not all(side_records.get(side, {}).get("opposition", {}).get(
                "conditions", {}).get(name, {}).get("verdict") == pinch.PASS
                for side in SIDES):
            unresolved_conditions.append(name)
    if not all(side_records.get(side, {}).get("pinch", {}).get(
            "status") == pinch.PASS for side in SIDES):
        unresolved_conditions.append("real_pad_gap")
    # No finite sample set proves collision absence at every real-valued
    # instant.  Keep that boundary explicit even for a fully green sampled
    # fixture.
    unresolved_conditions.append("continuous_swept_collision")

    bands = thumbsolve.DEFAULT_THUMB_LIMITS.bands
    joint_rows = {}
    for side in SIDES:
        pose = candidate_config.get(side) or {}
        angles = [abs(_finite_float(
            pose[key], name=f"{side} {key}"))
            for key in ("cmc_deg", "mcp_deg", "ip_deg")]
        inside = [lo <= angle <= hi
                  for angle, (lo, hi) in zip(angles, bands)]
        if not all(inside):
            raise ValueError(
                f"{side} candidate is outside the supporting joint bands")
        joint_rows[side] = {
            "magnitudes_deg": dict(zip(("CMC", "MCP", "IP"), angles)),
            "inside_supporting_bands": True,
        }

    prior_rows = {}
    for side in SIDES:
        prior = ((old_pool.get("sides") or {}).get(side) or {}).get(
            "endpoint_surface_gap_mm") or {}
        if int(prior.get("under_5mm", -1)) != 0:
            raise ValueError(
                f"old pool does not establish zero under-5mm rows for {side}")
        prior_rows[side] = {
            "minimum_real_pad_gap_mm": _finite_float(
                prior["min"], name=f"{side} old pool minimum"),
            "under_5mm": 0,
            "evaluated_candidate_endpoint_mm": _finite_float(
                side_records[side]["endpoint_pad_vertex_gap_mm"],
                name=f"{side} evaluated endpoint gap"),
        }

    reach_verdict = ("NOT_BINDING" if sampled_reach_feasible
                     else "UNRESOLVED")
    common_scope = (
        f"{reach_verdict} for bilateral sampled real-pad reach on the "
        "hash-bound 8.4.0 geometry; collision validity, continuous motion, "
        "production authoring, and Unity/VRChat retargeting are separate")
    collision_pass = all(
        side_records.get(side, {}).get("collision", {}).get("status")
        == pinch.PASS for side in SIDES)
    allowances = [
        (side_records.get(side, {}).get("collision", {}).get("allowance")
         or {}) for side in SIDES]
    outside_collar = sum(int(row.get("forbidden_outside_collar") or 0)
                         for row in allowances)
    above_cut = sum(int(row.get("forbidden_above_cut") or 0)
                    for row in allowances)
    unmeasured = sum(int(row.get("unmeasured") or 0) for row in allowances)
    if collision_pass:
        collision_verdict = "NOT_BINDING"
        collision_scope = (
            "NOT_BINDING at the measured samples only; triangle "
            "intersection has a declared coplanar blind spot and this is "
            "not a continuous swept-collision proof")
    elif outside_collar and not above_cut and not unmeasured:
        # THE CAUSE IS LOCATED. Zero crossings reach above the digit cut
        # and none is unmeasured, so nothing is interpenetrating where it
        # would be anatomically wrong; what fails is that the collar the
        # rest pose authored does not contain where the seam travels to.
        # That is a weighting defect at the thumb collar -- class C --
        # and naming it is the answer z25 was asked for.
        collision_verdict = "BINDING_AT_COLLAR_WEIGHTS"
        collision_scope = (
            f"BINDING at the thumb collar: {outside_collar} sampled "
            "below-cut crossings lie outside the k=1 rest-frame collar of "
            "every digit they name, with ZERO crossings above the digit "
            "cut and ZERO unmeasured. The repair is a region-specific "
            "weight override at the collar, authored by the Blender "
            "writer; it is NOT surface sculpting and NOT a threshold "
            "change")
    else:
        collision_verdict = "UNRESOLVED"
        collision_scope = (
            f"UNRESOLVED: {above_cut} crossing(s) reach above the digit "
            f"cut and {unmeasured} could not be measured, so the failure "
            "is not localized to the attachment collar")
    limits = [
        {"id": "REST_POSE_LIMIT", "verdict": reach_verdict,
         "scope": common_scope,
         "measured": "the reaching trajectory starts at the unchanged frac=0 rest pose"},
        {"id": "CMC_MCP_IP_DOF_LIMIT", "verdict": reach_verdict,
         "scope": common_scope,
         "measured": ("one rotation at each existing CMC/MCP/IP joint, with "
                      "independently selected axes, produced both reaching poses")},
        {"id": "JOINT_RANGE_LIMIT", "verdict": reach_verdict,
         "scope": ("inside the repository's SUPPORTING/ESTIMATED bands; the "
                   "bands themselves may not drive a release gate; this is "
                   "gross sampled reach only"),
         "measured": joint_rows,
         "bands": thumbsolve.limits_authority()},
        {"id": "THUMB_ROOT_METACARPAL_PLACEMENT",
         "verdict": reach_verdict, "scope": common_scope,
         "measured": "the candidate .blend and its rest skeleton were not edited"},
        {"id": "PALM_THENAR_GEOMETRY_LIMIT", "verdict": collision_verdict,
         "scope": collision_scope,
         "measured": ("sampled collision validity is evaluated against exact "
                      "frac=0 triangle-pair identity, not aggregate counts")},
        {"id": "INDEX_PAD_POSITION", "verdict": reach_verdict,
         "scope": common_scope,
         "measured": "evaluated IndexDistal pad vertices form the opposing surface"},
        {"id": "THUMB_PAD_POSITION", "verdict": reach_verdict,
         "scope": common_scope,
         "measured": "evaluated ThumbDistal pad vertices reach the real <=5mm surface gap"},
        {"id": "CHAIN_LENGTH_SEGMENT_PROPORTION",
         "verdict": ("NOT_BINDING" if sampled_reach_feasible
                     else "UNRESOLVED"), "scope": "GLOBAL FOR REACH",
         "measured": ("the existing 112mm thumb chain reaches the opposing "
                      "surface without any segment or mesh edit")},
        {"id": "COLLISION_SURFACE_THICKNESS", "verdict": collision_verdict,
         "scope": collision_scope,
         "measured": ("all measured pair identities are retained; a newly "
                      "introduced below-cut pair is not auto-waived")},
        {"id": "FIXTURE_SOLVER_SEARCH_SPACE_LIMIT",
         "verdict": ("BINDING" if sampled_reach_feasible else "SUSPECT"),
         "scope": "ROOT CAUSE OF THE REPORTED 14-15mm POOL FLOOR",
         "measured": prior_rows},
    ]
    return {
        "current_geometry_feasible": "UNRESOLVED_CONTINUOUS",
        "real_pad_gap_reachable": real_pad_gap_reachable,
        "sampled_signed_reach_feasible": sampled_reach_feasible,
        "sampled_geometry_feasible": sampled_geometry_feasible,
        "unresolved_conditions": list(dict.fromkeys(unresolved_conditions)),
        "feasibility_scope": (
            "real evaluated pad gap, exact-pair sampled collision, and all five "
            "signed trajectory conditions; never production rig authoring, "
            "visual approval, or a continuous swept-volume proof"),
        "limits": limits,
        "minimum_change": {
            "classification": (
                "A" if sampled_geometry_feasible is True else
                "C" if collision_verdict == "BINDING_AT_COLLAR_WEIGHTS"
                and sampled_reach_feasible else "UNRESOLVED"),
            "classification_scope": ROUTE_C_SCOPE if (
                collision_verdict == "BINDING_AT_COLLAR_WEIGHTS"
                and sampled_reach_feasible) else None,
            "terminal_for_full_validity": False,
            "A_solver_search_only": (
                "REQUIRED_AND_SUFFICIENT_FOR_SAMPLED_REACH" if
                sampled_reach_feasible else "UNRESOLVED"),
            "B_rest_pose": ("NOT_REQUIRED_FOR_SAMPLED_REACH" if
                            sampled_reach_feasible else "UNRESOLVED"),
            "C_rig_dof_range": (
                "NOT_REQUIRED_FOR_SAMPLED_REACH; EXECUTABILITY_UNRESOLVED"
                if sampled_reach_feasible else "UNRESOLVED"),
            "D_surface_geometry": (
                "UNRESOLVED_FOR_COLLISION_VALIDITY" if not collision_pass
                else "NOT_REQUIRED_AT_MEASURED_SAMPLES"),
            "E_combination": (
                "UNRESOLVED_FOR_FULL_VALIDITY" if not sampled_geometry_feasible
                else "NOT_REQUIRED_AT_MEASURED_SAMPLES"),
            "production_boundary": (
                "z21 must still author and verify the pose through the runtime "
                "rig; A, when present, classifies sampled reach rather than "
                "the remaining release pipeline or continuous validity."),
        },
        "old_pool_comparison": prior_rows,
    }


def _subject(probe, pads, geometry, side, *, probe_sha256, pads_sha256,
             candidate_id=None):
    _require_schema(geometry, "af-thumb-pinch-geometry/1", "geometry")
    subject = pinch.from_probe_documents(
        probe, pads, side, {}, probe_sha256=probe_sha256,
        pads_sha256=pads_sha256, opposition_facts={},
        opposition_thresholds={"gate_eligible": False},
        candidate_id=candidate_id)
    geometry_candidate = str((geometry.get("provenance") or {}).get(
        "source_blend_sha256") or "")
    if geometry_candidate != subject.get("candidate_sha256"):
        raise ValueError(
            "geometry candidate does not match the evaluated probe candidate")
    chains = (geometry.get("sides") or {}).get(side, {}).get(
        "rest_chain_palm_mm")
    subject["vertex_fraction"] = pinch.derive_vertex_fractions(
        subject, chains)
    return subject


def make_refinement_plan(probe, pads, geometry, *, probe_sha256,
                         pads_sha256, geometry_sha256,
                         max_new_samples=16):
    """Derive independent, bounded sample requests from coarse evidence."""
    sides = {}
    details = {}
    for side in SIDES:
        subject = _subject(
            probe, pads, geometry, side, probe_sha256=probe_sha256,
            pads_sha256=pads_sha256)
        measured = pinch.measure_refinement_samples(subject)
        adaptive = pinch.plan_refinement(
            measured, max_new_samples=max_new_samples)
        # The old v1 receipt has only the thumb-tail control.  Repeating
        # the two endpoints in the v2 run is necessary to acquire the
        # thumb/index head+tail controls and bind the fixed final O4
        # target; it is not a duplicate coarse trajectory run.
        requested = sorted(set([0.0, 1.0, *adaptive["fractions"]]))
        sides[side] = requested
        details[side] = {
            "adaptive": adaptive,
            "requested_fractions": requested,
            "anchors": {
                "fractions": [0.0, 1.0],
                "reason": ("the v1 coarse receipt lacks the evaluated "
                           "IndexDistal head/tail control added by probe v2; "
                           "both endpoints are required to bind neutral and "
                           "opposition without rerunning the coarse interior"),
            },
            "coarse_samples": measured,
        }
    return {
        "schema": PLAN_SCHEMA,
        "source": {
            "coarse_probe_sha256": probe_sha256,
            "pads_sha256": pads_sha256,
            "geometry_sha256": geometry_sha256,
        },
        "sides": sides,
        "details": details,
        "bilateral_derivation": "INDEPENDENT",
        "bounded_sampled_evidence_only": True,
        "continuous_swept_proof": False,
    }


def summarise_refinement_reanalysis(plan, *, executed_plan,
                                    executed_plan_sha256):
    """Compress the corrected planner result without dropping its decision."""
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("current refinement plan schema is not recognized")
    if (not isinstance(executed_plan_sha256, str)
            or len(executed_plan_sha256) != 64):
        raise ValueError("executed plan needs a full SHA-256")
    canonical = json.dumps(
        plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sides = {}
    for side in SIDES:
        details = (plan.get("details") or {}).get(side) or {}
        adaptive = details.get("adaptive") or {}
        samples = details.get("coarse_samples") or []
        introduced = set()
        for row in samples:
            introduced.update(
                tuple(tuple(int(vertex) for vertex in triangle)
                      for triangle in key)
                for key in row.get("introduced_pair_keys") or [])
        endpoint = max(samples, key=lambda row: float(row["frac"])) \
            if samples else {}
        sides[side] = {
            "coarse_sample_count": len(samples),
            "frames_with_collision_stop": sum(
                row.get("collision_status") == pinch.STOP for row in samples),
            "unique_non_rest_intersection_pairs": len(introduced),
            "endpoint_non_rest_intersection_pairs": len(
                endpoint.get("introduced_pair_keys") or []),
            "candidate_interval_count": int(
                adaptive.get("candidate_count") or 0),
            "truncated_by_cap": bool(adaptive.get("truncated_by_cap")),
            "selected_fractions": copy.deepcopy(
                adaptive.get("fractions") or []),
            "selected_reasons": copy.deepcopy(
                adaptive.get("reasons") or {}),
        }
    stopped = any(
        row["frames_with_collision_stop"] or row["truncated_by_cap"]
        for row in sides.values())
    return {
        "schema": REANALYSIS_SCHEMA,
        "status": "STOP" if stopped else "PASS",
        "source": copy.deepcopy(plan.get("source") or {}),
        "current_plan_canonical_sha256": _sha256(canonical),
        "executed_plan_sha256": executed_plan_sha256,
        "current_plan_matches_executed": plan == executed_plan,
        "sides": sides,
        "bilateral_derivation": plan.get("bilateral_derivation"),
        "bounded_sampled_evidence_only": True,
        "continuous_swept_proof": False,
        "disposition": (
            "Do not spend another Blender lease merely to subdivide every "
            "interval. New non-rest triangle-pair intersections need a "
            "topology-bound allowance or geometry correction; extra samples "
            "cannot turn them into neutral-pose attachment seams." if stopped
            else "The executed refinement remains consistent with the current "
                 "host planner."),
    }


def make_collar_allowance(probe, pads, geometry, *, probe_sha256,
                          pads_sha256, geometry_sha256):
    """Author the bilateral attachment collar from the REST frame alone.

    The rest frame comes from the coarse evaluated probe, and both sides
    are derived independently -- neither is mirrored from the other, so a
    collar defect on one hand can never be hidden by the other.
    """
    sides = {}
    for side in SIDES:
        subject = _subject(
            probe, pads, geometry, side, probe_sha256=probe_sha256,
            pads_sha256=pads_sha256)
        rest = [row for row in subject["frames"]
                if float(row["frac"]) == 0.0]
        if len(rest) != 1:
            raise ValueError(
                f"{side} needs exactly one exact frac=0 rest frame")
        measured = pinch.analyse_collisions(
            subject.get("faces") or [], rest[0]["positions_mm"],
            subject.get("vertex_region") or {},
            subject.get("vertex_fraction") or {})
        measured["frac"] = 0.0
        sides[side] = pinch.build_collar_allowance(
            measured, subject.get("faces") or [],
            subject.get("vertex_region") or {},
            subject.get("vertex_fraction") or {})
    return {
        "schema": COLLAR_SCHEMA,
        "candidate_sha256": _candidate_hash(probe),
        "rest_source_sha256": probe_sha256,
        "pads_sha256": pads_sha256,
        "geometry_sha256": geometry_sha256,
        "cut_fraction": pinch.DISTAL_FRACTION,
        "ring_k": pinch.COLLAR_RING_K,
        "ring_k_is_pre_registered": (
            "k = 1 was fixed before the posed frames were scored. A seam "
            "may migrate into its immediately adjacent faces and still be "
            "the same authored seam; migration beyond one ring is the "
            "collar folding into the palm, which is a weighting defect and "
            "is reported as one. k is never tuned after measurement."),
        "bilateral_derivation": "INDEPENDENT",
        "generated_by": "tools.af.z25_evaluated_feasibility.make_collar_allowance",
        "sides": sides,
    }


def make_continuity_certificate(probe, refined, pads, geometry, config,
                                *, probe_sha256, refined_sha256,
                                pads_sha256, geometry_sha256,
                                allowance, agreement_mm,
                                candidate_id_for=None, deform=None,
                                deform_sha256=None):
    """Certify, interval by interval, that no forbidden pair can meet.

    The pivots are reconstructed host-side and falsified against the
    probe's OWN recorded bone endpoints before any bound is built on
    them, because a displacement bound resting on invented radii would
    certify whatever it was pointed at.
    """
    sides = {}
    for side in SIDES:
        coarse_subject = _subject(
            probe, pads, geometry, side, probe_sha256=probe_sha256,
            pads_sha256=pads_sha256)
        subject = coarse_subject
        if refined is not None:
            refined_subject = _subject(
                refined, pads, geometry, side,
                probe_sha256=refined_sha256, pads_sha256=pads_sha256,
                candidate_id=(candidate_id_for or {}).get(side))
            subject = pinch.merge_evaluated_subjects(
                coarse_subject, refined_subject)
        chains = (geometry.get("sides") or {})[side]["rest_chain_palm_mm"]
        joints = continuity.hand_joints(
            chains, config[side], config["finger_table"])
        pivot_check = continuity.verify_pivot_reconstruction(
            joints, subject["frames"], tolerance_mm=agreement_mm,
            rest_chains=chains)

        # MEASURED WEIGHTS, OR NONE AT ALL. Where the probe recorded the
        # per-vertex deform weights, the bound is charged only to the
        # chains that actually carry a vertex -- but only after the host
        # re-skinner has reproduced every recorded frame. A weighted
        # bound from a re-skinner that cannot rebuild the mesh would be
        # a tighter number about a different hand.
        bounds_provider = None
        reskin_check = None
        if deform is not None:
            side_deform = (deform.get("sides") or {}).get(side) or {}
            ids = [int(value) for value in side_deform.get("vertex_ids") or []]
            rows = side_deform.get("deform_weights") or []
            if len(ids) != len(rows):
                raise ValueError(
                    f"{side} deform_weights do not align with vertex_ids")
            weights = dict(zip(ids, rows))
            reskin_check = lbs_mod.falsify(
                subject, weights, joints, side, tolerance_mm=agreement_mm,
                deformation_facts=deform.get("deformation_facts"))
            if reskin_check["status"] == lbs_mod.PASS:
                def bounds_provider(positions, start, end, _w=weights,
                                    _j=joints, _s=side):
                    return lbs_mod.weighted_displacement_bounds(
                        positions, _w, _j, start, end, _s)

        sides[side] = continuity.certify_trajectory(
            subject, joints, (allowance.get("sides") or {}).get(side),
            pivot_check=pivot_check, bounds_provider=bounds_provider,
            reskin_check=reskin_check)
    statuses = [sides[side]["status"] for side in SIDES]
    status = (continuity.STOP if continuity.STOP in statuses else
              continuity.FAIL if continuity.FAIL in statuses else
              continuity.PASS)
    return {
        "schema": CONTINUITY_SCHEMA,
        "status": status,
        "candidate_sha256": _candidate_hash(probe),
        "coarse_probe_sha256": probe_sha256,
        "refined_probe_sha256": refined_sha256,
        "pads_sha256": pads_sha256,
        "geometry_sha256": geometry_sha256,
        "collar_allowance_sha256": allowance.get("sides", {}).get(
            "Left", {}).get("canonical_sha256"),
        "bilateral_derivation": "INDEPENDENT",
        "arc_margin": continuity.ARC_MARGIN,
        "bound_model": (continuity.MAX_OVER_CHAINS if deform is None
                        else "weighted_max_over_carrying_chains"),
        "deform_probe_sha256": deform_sha256,
        "deformation_facts": (deform or {}).get("deformation_facts"),
        "assumptions": [
            ("linear blend skinning: a vertex is a convex combination of "
             "rigid bone images, so its displacement is bounded by the "
             "largest of them"),
            ("the armature modifier's settings, the whole modifier stack "
             "and the per-vertex deform weights are now RECORDED by the "
             "probe, and the host re-skinner that uses them is falsified "
             "frame by frame against the evaluated mesh before any bound "
             "rests on it"),
            ("the joint angles are linear in the trajectory fraction, per "
             "candidate-config and the finger table"),
        ],
        "not_a_swept_proof": (
            "intersection-method swept proof: not produced. This bounds "
            "the forbidden class by distance and travel over each "
            "interval and does not replace a swept proof for any other "
            "class."),
        "coplanar_blind_spot": False,
        "sides": sides,
    }


def _fixture_control_subject(fixture, fixture_sha256, case, side):
    raw = copy.deepcopy((fixture.get("sides") or {}).get(side) or {})
    if not raw:
        raise ValueError(f"control fixture is missing {side}")
    raw["vertex_region"] = {
        int(key): value for key, value in
        (raw.get("vertex_region") or {}).items()}
    raw["vertex_fraction"] = {
        int(key): value for key, value in
        (raw.get("vertex_fraction") or {}).items()}
    for frame in raw.get("frames") or []:
        frame["positions_mm"] = {
            int(key): value for key, value in
            (frame.get("positions_mm") or {}).items()}
    expected_gap = raw.pop("expected_gap_mm")
    controls = (fixture.get("controls") or {}).get(case) or {}
    facts = copy.deepcopy(controls.get(side) or {})
    facts.update({
        "sample_count": 3,
        "handedness": {
            "declared_side": side, "measured_side": side,
            "target_across_mm": 10.0 if side == "Left" else -11.0,
        },
        "candidate": raw.get("candidate_sha256"),
        "evidence_digest": fixture_sha256,
        "producer": "tests/fixtures/motion/zyvrax-thumb-pinch-feasibility-1.json",
        "coordinate_frame": {"name": "authored palm frame", "units": "mm"},
        "pose": {"start": "neutral", "end": "opposition",
                 "samples_requested": 3},
        "endpoint_surface_gap_mm": expected_gap,
        "stop_reasons": [],
    })
    raw.update({
        "schema": "af-pinch-feasibility-side/1",
        "side": side,
        "units": "mm",
        "evidence_digest": fixture_sha256,
        "producer": facts["producer"],
        "opposition_facts": facts,
        "opposition_thresholds": copy.deepcopy(
            fixture.get("thresholds") or {}),
    })
    return raw, controls.get("expected_status")


def _control_results(fixture, fixture_sha256):
    if fixture.get("schema") != "af-pinch-feasibility-controls/1":
        raise ValueError("control fixture schema is not recognized")
    output = {}
    for case in ("positive", "planar"):
        output[case] = {}
        for side in SIDES:
            subject, expected = _fixture_control_subject(
                fixture, fixture_sha256, case, side)
            result = pinch.evaluate_side(subject)
            if result["status"] != expected:
                raise ValueError(
                    f"{case} {side} control returned {result['status']}, "
                    f"expected {expected}")
            output[case][side] = {
                "status": result["status"],
                "expected_status": expected,
                "endpoint_pad_vertex_gap_mm": result[
                    "endpoint_pad_vertex_gap_mm"],
                "pinch": copy.deepcopy(result["pinch"]),
                "collision_status": result["collision"]["status"],
                "opposition_verdict": result["opposition"]["verdict"],
                "opposition_conditions": copy.deepcopy(
                    result["opposition"]["conditions"]),
            }
    return output


def _require_schema(document, schema, name):
    if document.get("schema") != schema:
        raise ValueError(
            f"{name} schema must be {schema}, got {document.get('schema')!r}")


def _candidate_hash(document):
    return str((document.get("subject") or {}).get("candidate_sha256") or "")


def _identity_palm_frame(side_geometry):
    palm_length = _finite_float(
        side_geometry.get("palm_length_mm"), name="palm_length_mm",
        positive=True)
    return {
        "name": "canonical palm coordinates already emitted by Blender",
        "F": [1.0, 0.0, 0.0],
        "S": [0.0, 1.0, 0.0],
        "N": [0.0, 0.0, 1.0],
        "knuckle_centroid": [0.0, 0.0, 0.0],
        "palm_length_mm": palm_length,
        "units": "mm",
    }


def _validate_evidence_inputs(documents, digests, transaction):
    required = {
        "coarse", "refined", "pads", "geometry", "thresholds",
        "controls", "plan", "batch", "candidate_config", "old_pool",
        "search_evidence", "classification_evidence",
        "feasibility_evidence",
    }
    missing = sorted(required - set(documents))
    if missing:
        raise ValueError(f"evidence documents missing {missing}")
    missing_digests = sorted(
        (required | {"candidate", "probe_script", "parent_attestation",
                     "child_attestation"}) - set(digests))
    if missing_digests:
        raise ValueError(f"evidence digests missing {missing_digests}")
    for name, digest in digests.items():
        if (not isinstance(digest, str) or len(digest) != 64 or
                any(character not in "0123456789abcdef"
                    for character in digest)):
            raise ValueError(f"{name} digest is not a full lowercase SHA-256")

    _require_schema(documents["coarse"], "af-posed-hand/1", "coarse")
    _require_schema(documents["refined"], "af-posed-hand/2", "refined")
    _require_schema(documents["pads"], "af-pad-coordinates/1", "pads")
    _require_schema(documents["geometry"], "af-thumb-pinch-geometry/1",
                    "geometry")
    _require_schema(documents["thresholds"], "af-o4-thresholds/1",
                    "thresholds")
    _require_schema(documents["controls"],
                    "af-pinch-feasibility-controls/1", "controls")
    _require_schema(documents["plan"], PLAN_SCHEMA, "plan")
    _require_schema(documents["batch"], "af-posed-hand-batch/1", "batch")
    _require_schema(documents["old_pool"],
                    "af-pool-rescore-real-pads/1", "old_pool")
    _require_schema(documents["search_evidence"],
                    "af-z25-valid-pinch/1", "search_evidence")
    _require_schema(documents["classification_evidence"],
                    "af-z25-classification/1", "classification_evidence")
    _require_schema(documents["feasibility_evidence"],
                    "af-z25-feasibility/1", "feasibility_evidence")
    if "collar_allowance" in documents:
        _require_schema(documents["collar_allowance"], COLLAR_SCHEMA,
                        "collar_allowance")
        allowance = documents["collar_allowance"]
        if allowance.get("rest_source_sha256") != digests["coarse"]:
            raise ValueError(
                "the collar allowance was not built from this coarse probe")
        if allowance.get("ring_k") != pinch.COLLAR_RING_K:
            raise ValueError("the collar allowance ring_k is not the "
                             "pre-registered value")
    if "continuity_certificate" in documents:
        _require_schema(documents["continuity_certificate"],
                        CONTINUITY_SCHEMA, "continuity_certificate")
        certificate = documents["continuity_certificate"]
        if certificate.get("coarse_probe_sha256") != digests["coarse"]:
            raise ValueError(
                "the continuity certificate binds another coarse probe")
        if certificate.get("candidate_sha256") != digests["candidate"]:
            raise ValueError(
                "the continuity certificate binds another candidate")
    if "reanalysis" in documents:
        _require_schema(documents["reanalysis"], REANALYSIS_SCHEMA,
                        "reanalysis")
        reanalysis = documents["reanalysis"]
        if reanalysis.get("executed_plan_sha256") != digests["plan"]:
            raise ValueError("reanalysis does not bind the executed plan")
        for field, digest_name in (
                ("coarse_probe_sha256", "coarse"),
                ("pads_sha256", "pads"),
                ("geometry_sha256", "geometry")):
            if (reanalysis.get("source") or {}).get(field) != digests[
                    digest_name]:
                raise ValueError(
                    f"reanalysis {field} does not match {digest_name}")

    candidate = digests["candidate"]
    bound_candidates = {
        _candidate_hash(documents["coarse"]),
        _candidate_hash(documents["refined"]),
        _candidate_hash(documents["pads"]),
        str((documents["geometry"].get("provenance") or {}).get(
            "source_blend_sha256") or ""),
    }
    if bound_candidates != {candidate}:
        raise ValueError(
            f"candidate identity disagreement: {sorted(bound_candidates)}")
    if documents["thresholds"].get("gate_eligible") is not False:
        raise ValueError("z25 may not use a gate-eligible O4 threshold set")

    plan_source = documents["plan"].get("source") or {}
    for field, digest_name in (
            ("coarse_probe_sha256", "coarse"),
            ("pads_sha256", "pads"),
            ("geometry_sha256", "geometry")):
        if plan_source.get(field) != digests[digest_name]:
            raise ValueError(f"plan {field} does not match {digest_name}")
    batch = documents["batch"]
    if batch.get("refinement") != documents["plan"]:
        raise ValueError("probe batch does not embed the exact refinement plan")
    if (batch.get("provenance") or {}).get(
            "source_config_sha256") != digests["candidate_config"]:
        raise ValueError("probe batch does not bind candidate-config")
    refined = documents["refined"]
    if (refined.get("config") or {}).get("config_sha256") != digests["batch"]:
        raise ValueError("refined probe does not bind the exact batch")
    if (refined.get("probe") or {}).get(
            "probe_sha256") != digests["probe_script"]:
        raise ValueError("refined probe script hash does not match source")
    if refined.get("bilateral_independence") is not True:
        raise ValueError("refined probe does not declare bilateral independence")

    if transaction.get("transaction_attestation") != "PASS":
        raise ValueError("refinement transaction attestation did not pass")
    if transaction.get("stage_outcome") != "PASS":
        raise ValueError("refinement Blender stage did not pass")
    if transaction.get("source_sha256") != candidate:
        raise ValueError("refinement attestation binds another candidate")
    if transaction.get("lease_held_across_subprocess") is not True:
        raise ValueError("Blender lease was not held across the refinement run")


def make_evidence(documents, digests, transaction, attestation_records,
                  source_paths=None, superseded=None):
    """Build the durable, machine-readable z25 evaluated conclusion."""
    _validate_evidence_inputs(documents, digests, transaction)
    coarse = documents["coarse"]
    refined = documents["refined"]
    pads = documents["pads"]
    geometry = documents["geometry"]
    thresholds = documents["thresholds"]
    plan = documents["plan"]
    batch = documents["batch"]
    candidate_config = documents["candidate_config"]
    agreement = _finite_float(
        documents["feasibility_evidence"]["established"]
        ["pipeline_cross_check"]["agreement_mm"],
        name="pose-control agreement tolerance", positive=True)

    side_records = {}
    for side in SIDES:
        candidate_id = f"{side.lower()}-current"
        coarse_subject = _subject(
            coarse, pads, geometry, side,
            probe_sha256=digests["coarse"],
            pads_sha256=digests["pads"])
        refined_subject = _subject(
            refined, pads, geometry, side,
            probe_sha256=digests["refined"],
            pads_sha256=digests["pads"], candidate_id=candidate_id)
        requested = [float(value) for value in
                     (plan.get("sides") or {}).get(side, [])]
        measured = [float(row["frac"])
                    for row in refined_subject.get("frames") or []]
        if requested != measured:
            raise ValueError(
                f"{side} refined fractions do not equal the plan")
        batch_candidates = ((batch.get("sides") or {}).get(side) or {}).get(
            "candidates") or []
        if len(batch_candidates) != 1 or batch_candidates[0].get(
                "id") != candidate_id:
            raise ValueError(f"batch does not select exactly one {side} candidate")
        expected_pose = {
            key: copy.deepcopy(candidate_config[side][key])
            for key in ("cmc_axis_palm", "cmc_deg", "mcp_axis_palm",
                        "mcp_deg", "ip_axis_palm", "ip_deg")}
        if (refined_subject.get("probe_candidate_pose") != expected_pose or
                batch_candidates[0].get("pose") != expected_pose):
            raise ValueError(f"{side} evaluated pose does not match candidate-config")

        merged = pinch.merge_evaluated_subjects(
            coarse_subject, refined_subject)
        trajectory_subject = uniform_trajectory_subject(
            merged, coarse_subject)
        side_geometry = (geometry.get("sides") or {})[side]
        frame = _identity_palm_frame(side_geometry)
        facts = pinch.observed_opposition_facts(
            trajectory_subject, frame,
            palm_length_mm=side_geometry["palm_length_mm"])
        merged["opposition_facts"] = facts
        merged["opposition_thresholds"] = copy.deepcopy(thresholds)
        evaluated = pinch.evaluate_side(merged)

        final_controls = (merged["frames"][-1].get("controls") or {})
        actual_tail = final_controls.get("thumb_distal_tail_palm_mm")
        predicted_tail = candidate_config[side].get(
            "predicted_thumb_distal_tail_palm_mm")
        if actual_tail is None or predicted_tail is None:
            raise ValueError(f"{side} thumb-tail pose control is missing")
        control_error = _distance(_point(actual_tail), _point(predicted_tail))
        if control_error > agreement:
            raise ValueError(
                f"{side} pose control error {control_error} exceeds the "
                f"pre-existing {agreement} mm agreement bound")

        collision = compact_collision(evaluated["collision"])
        orientation = {
            "neutral": pinch.pad_orientation_diagnostic(
                merged, frame_index=0),
            "opposition": pinch.pad_orientation_diagnostic(
                merged, frame_index=-1),
            "host_model_prediction_deg": candidate_config[side].get(
                "facing_deg"),
            "standing": (
                "DIAGNOSTIC_ONLY_UNRESOLVED: no orientation threshold exists; "
                "the evaluated face-normal reading may not be replaced by the "
                "host model prediction"),
        }
        signed_conditions = {
            name: copy.deepcopy(evaluated["opposition"]["conditions"][name])
            for name in ("across_palm_progress", "volar_excursion",
                         "target_approach", "bilateral_handedness",
                         "executable_trajectory")}
        sampled_components = [
            evaluated["pinch"]["status"], collision["status"],
            *(row["verdict"] for row in signed_conditions.values()),
        ]
        sampled_status = (
            pinch.FAIL if pinch.FAIL in sampled_components else
            pinch.STOP if pinch.STOP in sampled_components else pinch.PASS)
        side_records[side] = {
            "status": sampled_status,
            "combined_advisory_status": evaluated["status"],
            "sample_counts": {
                "coarse_uniform_o4": len(coarse_subject["frames"]),
                "targeted_refinement": len(refined_subject["frames"]),
                "merged_unique_collision": len(merged["frames"]),
            },
            "sample_fractions": {
                "coarse_uniform_o4": [row["frac"]
                                       for row in coarse_subject["frames"]],
                "targeted_refinement": measured,
                "merged_unique_collision": [row["frac"]
                                             for row in merged["frames"]],
            },
            "min_pad_vertex_gap_mm": evaluated["min_pad_vertex_gap_mm"],
            "endpoint_pad_vertex_gap_mm": evaluated[
                "endpoint_pad_vertex_gap_mm"],
            "pad_gap_trajectory": copy.deepcopy(
                evaluated["pad_gap_trajectory"]),
            "pinch": copy.deepcopy(evaluated["pinch"]),
            "collision": collision,
            "orientation": orientation,
            "opposition_facts": facts,
            "opposition": copy.deepcopy(evaluated["opposition"]),
            "signed_conditions": signed_conditions,
            "pose": expected_pose,
            "pose_sha256": refined_subject.get(
                "probe_candidate_pose_sha256"),
            "pose_control_error_mm": control_error,
            "pose_control": {
                "predicted_thumb_distal_tail_palm_mm": predicted_tail,
                "evaluated_thumb_distal_tail_palm_mm": actual_tail,
                "pre_existing_agreement_bound_mm": agreement,
                "status": pinch.PASS,
            },
            "merge": copy.deepcopy(merged["merge"]),
        }

    classification = classify_limits(
        side_records, candidate_config, documents["old_pool"], geometry)
    controls = _control_results(documents["controls"], digests["controls"])
    side_statuses = [side_records[side]["status"] for side in SIDES]
    # ROUTE C IS A DELIVERY, NOT A NEAR MISS. Every component except
    # collision passes on both hands, and the collision failure is
    # LOCATED: below-cut crossings outside the authored collar, with zero
    # above the digit cut and zero unmeasured. That is an answer to the
    # question z25 was asked -- what must change -- so it is recorded as
    # a delivery whose minimum change is C, not as an unresolved PARTIAL.
    # It is derived from the measured verdict; it is never asserted.
    route_c = (
        classification["limits"] is not None
        and any(row["id"] == "COLLISION_SURFACE_THICKNESS"
                and row["verdict"] == "BINDING_AT_COLLAR_WEIGHTS"
                for row in classification["limits"])
        and classification["real_pad_gap_reachable"] is True
        and classification["sampled_signed_reach_feasible"] is True
        and all(row["verdict"] == pinch.PASS
                for side in SIDES
                for row in side_records[side]["signed_conditions"].values())
        and all(side_records[side]["pinch"]["status"] == pinch.PASS
                for side in SIDES))
    evidence_status = (
        "FAIL" if pinch.FAIL in side_statuses else
        "DELIVERED_ROUTE_C" if route_c else
        "PARTIAL" if pinch.STOP in side_statuses else "PASS")

    source_rows = {
        name: {"sha256": digests[name]}
        for name in sorted(documents)
    }
    for name, path in (source_paths or {}).items():
        source_rows.setdefault(name, {"sha256": digests.get(name)})
        source_rows[name]["path"] = str(path).replace("\\", "/")
    source_rows["candidate"] = {
        "sha256": digests["candidate"],
        **({"path": str((source_paths or {}).get("candidate")).replace(
            "\\", "/")} if (source_paths or {}).get("candidate") else {}),
    }
    source_rows["probe_script"] = {
        "sha256": digests["probe_script"],
        **({"path": str((source_paths or {}).get("probe_script")).replace(
            "\\", "/")} if (source_paths or {}).get("probe_script") else {}),
    }

    return {
        "schema": EVIDENCE_SCHEMA,
        "status": evidence_status,
        "finding": (
            "The unchanged 8.4.0 evaluated skin reaches a bilateral real "
            "pad-to-pad gap below 5mm, proving that the prior 14-15mm floor "
            "belongs to the old fixture/search objective for reach. Full "
            "pinch feasibility remains unresolved when sampled collision "
            "or executable-trajectory evidence STOPs."),
        "candidate_sha256": digests["candidate"],
        "current_geometry_feasible": classification[
            "current_geometry_feasible"],
        "real_pad_gap_reachable": classification[
            "real_pad_gap_reachable"],
        "sampled_signed_reach_feasible": classification[
            "sampled_signed_reach_feasible"],
        "sampled_geometry_feasible": classification[
            "sampled_geometry_feasible"],
        "unresolved_conditions": classification[
            "unresolved_conditions"],
        "feasibility_scope": classification["feasibility_scope"],
        "requirement_mm": pinch.PINCH_CEILING_MM,
        "sides": side_records,
        "limits": classification["limits"],
        "minimum_change": classification["minimum_change"],
        "old_pool_comparison": classification["old_pool_comparison"],
        "root_cause": {
            "prior_classification": copy.deepcopy(
                documents["classification_evidence"].get("root_cause")),
            "closed_by": (
                "Blender evaluated the thumb and posed index in the same "
                "armature state and measured their real pad surfaces."),
            "exact_reason_for_old_floor": (
                "the old fixture pinned MCP/IP while aiming a thumb-tail "
                "proxy through a single-pose pad allowance, then scored that "
                "thumb against index pad coordinates from another pose"),
        },
        "controls": controls,
        "attestation": {
            "verification": copy.deepcopy(transaction),
            "record_sha256": {
                "parent": digests["parent_attestation"],
                "child": digests["child_attestation"],
            },
            "records": copy.deepcopy(attestation_records),
        },
        "sources": source_rows,
        "superseded": copy.deepcopy(superseded or []),
        **({"refinement_reanalysis": copy.deepcopy(
            documents["reanalysis"])} if "reanalysis" in documents else {}),
        "o4": {
            "gate_eligible": False,
            "authority": "ADVISORY_NOT_GATE_ELIGIBLE",
            "uniform_sample_source": "the original 33-frame evaluated probe",
            "adaptive_samples_used_for": "gap and collision only",
            "thresholds_version": thresholds.get("version"),
            "closed_threshold_seam": (
                "o4traj.evaluate asks for step_ratio_max, a dimensionless "
                "max-step-over-median-step, while the pre-registered "
                "document carried only max_step_mm and max_step_over_scale, "
                "both lengths. executable_trajectory therefore STOPped on "
                "every row. The key is now registered in raw_mm at "
                "0.1.1-prereg by the calibration lane's OWN unchanged rule "
                "-- the designated pool as positives, the ruling's "
                "continuity negatives, and the same reflected upper bound "
                "at a separation fraction of 0.25. No existing value moved "
                "and nothing was widened."),
            "remaining_threshold_seams": (
                "the normalized half of the document is STILL unreachable: "
                "o4traj looks a threshold up by the fact's own name while "
                "the lane wrote *_over_scale, and scale.basis names a "
                "quantity o4traj does not emit. Registering one key "
                "repaired one seam, not three; the other two are z22's."),
        },
        "gate_eligible": False,
        "bounded_sampled_evidence_only": True,
        "continuous_swept_proof": False,
        "continuous_swept_proof_meaning": (
            "intersection-method swept proof: NOT PRODUCED. For the "
            "forbidden class it is superseded by the clearance "
            "certificate, which is distance-based and does not share the "
            "coplanar blind spot. For every other class nothing replaces "
            "it."),
        "continuous_forbidden_clearance_certificate": (
            (documents.get("continuity_certificate") or {}).get("status")
            if "continuity_certificate" in documents else None),
        "collar_allowance_sha256": (
            digests.get("collar_allowance")),
        "continuity_certificate_sha256": (
            digests.get("continuity_certificate")),
        "limitations": [
            "triangle intersection reports a declared coplanar blind spot",
            ("a posed crossing is inherited only when both its triangles "
             "lie in the rest-frame collar of a digit it names, closed by "
             "one shared-edge ring; below-cut location alone is not an "
             "authored-seam proof and exact frac=0 identity is retained "
             "only as a diagnostic"),
            "collision absence is established at measured samples, not every real-valued instant",
            "pad orientation is diagnostic because no threshold is registered",
            "no production rig, Unity package, upload, visual approval, or headset result was produced",
        ],
    }


def write_new(path, document):
    """Write one immutable host receipt and refuse replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return path


def _manifest_path(base, value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"manifest path {name} is missing")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"manifest path {name} does not exist: {path}")
    return path


def make_evidence_from_manifest(manifest_path):
    """Load, hash, and evaluate every source named by one manifest."""
    manifest_path = Path(manifest_path).resolve()
    manifest, manifest_sha256 = _load(manifest_path)
    _require_schema(manifest, MANIFEST_SCHEMA, "manifest")
    base = manifest_path.parent
    raw_documents = manifest.get("documents") or {}
    raw_files = manifest.get("files") or {}
    documents = {}
    digests = {}
    source_paths = {}
    for name, value in raw_documents.items():
        path = _manifest_path(base, value, f"documents.{name}")
        documents[name], digests[name] = _load(path)
        source_paths[name] = path
    binary_names = [
        name for name in raw_files
        if name not in ("parent_attestation", "child_attestation")]
    for required in ("candidate", "probe_script"):
        if required not in binary_names:
            raise ValueError(f"manifest files.{required} is missing")
    # PINS: the digest a source HAD when it produced this evidence.
    #
    # `files.*` names a live PATH, and hashing it answers "what is on
    # disk now" -- which is not the question. The chain check below
    # compares the refined probe document's declared `probe_sha256`
    # against this, so an authorised edit to a shared instrument
    # RETROACTIVELY invalidated finished evidence, reporting a
    # legitimate change as a broken chain. That is the same conflation
    # the campaign keeps meeting: a record about the past verified
    # against live state.
    #
    # A pin makes the manifest name the VERSION rather than the path.
    # It is STRICTER, not looser -- "produced by exactly this content"
    # instead of "by whatever the path holds today" -- and the live
    # digest is still measured and still reported, so a reader is told
    # the instrument has moved rather than being allowed to assume the
    # evidence is reproducible from today's tree.
    pins = manifest.get("pins") or {}
    for name, value in pins.items():
        if (not isinstance(value, str) or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError(
                f"pins.{name} is not a full lowercase SHA-256. A pin "
                f"maps a source name to a digest and nothing else; "
                f"prose belongs in pins_note")
        if name not in PINNABLE:
            raise ValueError(
                f"pins.{name} is not pinnable. Only {sorted(PINNABLE)} "
                f"may be pinned -- an INSTRUMENT may be superseded "
                f"while the evidence it produced stands. THE SUBJECT "
                f"MAY NOT: pinning `candidate` would let a manifest "
                f"assert the digest that every identity check is then "
                f"compared against, so evidence could claim to be "
                f"about a .blend that is not the one on disk.")
    on_disk = {}
    for name in binary_names:
        path = _manifest_path(base, raw_files.get(name), f"files.{name}")
        measured = _sha256(path.read_bytes())
        on_disk[name] = measured
        # ALWAYS, pinned or not. Skipping this on the unpinned branch
        # dropped `sources.candidate.path` from the durable evidence --
        # the document kept saying WHAT the candidate hashed to and
        # stopped saying WHERE it came from.
        source_paths[name] = path
        pinned = pins.get(name)
        digests[name] = measured if pinned is None else pinned
    attestation_records = {}
    for name, half in (("parent_attestation", "parent"),
                       ("child_attestation", "child")):
        path = _manifest_path(base, raw_files.get(name), f"files.{name}")
        attestation_records[half], digests[name] = _load(path)
        source_paths[name] = path
    transaction = attest.verify(
        attestation_records["parent"], attestation_records["child"])
    result = make_evidence(
        documents, digests, transaction, attestation_records,
        source_paths=source_paths,
        superseded=copy.deepcopy(manifest.get("superseded") or []))
    result["manifest"] = {
        "schema": MANIFEST_SCHEMA,
        "path": manifest_path.as_posix(),
        "sha256": manifest_sha256,
    }
    # REPORTED, NEVER SWALLOWED. Every pinned source whose live file
    # has since moved is named here, with both digests, so "this
    # evidence is not reproducible from the current tree" is a
    # statement the document makes rather than one a reader has to
    # notice.
    drifted = sorted(name for name, pinned in pins.items()
                     if name in on_disk and on_disk[name] != pinned)
    result["pins"] = {
        "pinned": {name: pins[name] for name in sorted(pins)},
        "note": manifest.get("pins_note"),
        "on_disk": {name: on_disk[name] for name in sorted(on_disk)},
        "moved_since_this_evidence_was_produced": drifted,
        "reproducible_from_the_current_tree": not drifted,
        "why": ("a pinned source names the CONTENT that produced this "
                "evidence. Where the live file has moved, the evidence "
                "still verifies against what made it, and this list "
                "says the instrument is no longer the one on disk."),
    }
    return result


def _plan(args):
    probe, probe_sha = _load(args.probe)
    pads, pads_sha = _load(args.pads)
    geometry, geometry_sha = _load(args.geometry)
    document = make_refinement_plan(
        probe, pads, geometry, probe_sha256=probe_sha,
        pads_sha256=pads_sha, geometry_sha256=geometry_sha,
        max_new_samples=args.max_new_samples)
    output = write_new(args.out, document)
    print(json.dumps({
        "schema": PLAN_SCHEMA,
        "out": output.as_posix(),
        "sha256": _sha256(output.read_bytes()),
        "sides": document["sides"],
    }, sort_keys=True))
    return 0


def _evidence(args):
    document = make_evidence_from_manifest(args.manifest)
    output = write_new(args.out, document)
    print(json.dumps({
        "schema": EVIDENCE_SCHEMA,
        "status": document["status"],
        "out": output.as_posix(),
        "sha256": _sha256(output.read_bytes()),
        "real_pad_gap_reachable": document["real_pad_gap_reachable"],
        "sampled_geometry_feasible": document["sampled_geometry_feasible"],
    }, sort_keys=True))
    return 0 if document["status"] in (
        "PASS", "PARTIAL", "DELIVERED_ROUTE_C") else 1


def _collar(args):
    probe, probe_sha = _load(args.probe)
    pads, pads_sha = _load(args.pads)
    geometry, geometry_sha = _load(args.geometry)
    document = make_collar_allowance(
        probe, pads, geometry, probe_sha256=probe_sha,
        pads_sha256=pads_sha, geometry_sha256=geometry_sha)
    output = write_new(args.out, document)
    print(json.dumps({
        "schema": COLLAR_SCHEMA,
        "out": output.as_posix(),
        "sha256": _sha256(output.read_bytes()),
        "ring_k": document["ring_k"],
        "counts": {side: document["sides"][side]["counts"]
                   for side in SIDES},
    }, sort_keys=True))
    return 0


def _continuity(args):
    probe, probe_sha = _load(args.probe)
    refined, refined_sha = (_load(args.refined) if args.refined
                            else (None, None))
    pads, pads_sha = _load(args.pads)
    geometry, geometry_sha = _load(args.geometry)
    config, _config_sha = _load(args.config)
    allowance, _allowance_sha = _load(args.allowance)
    _require_schema(allowance, COLLAR_SCHEMA, "allowance")
    deform, deform_sha = (_load(args.deform) if args.deform
                          else (None, None))
    document = make_continuity_certificate(
        probe, refined, pads, geometry, config,
        probe_sha256=probe_sha, refined_sha256=refined_sha,
        pads_sha256=pads_sha, geometry_sha256=geometry_sha,
        allowance=allowance, agreement_mm=args.agreement_mm,
        candidate_id_for={side: f"{side.lower()}-current"
                          for side in SIDES},
        deform=deform, deform_sha256=deform_sha)
    output = write_new(args.out, document)
    print(json.dumps({
        "schema": CONTINUITY_SCHEMA,
        "status": document["status"],
        "out": output.as_posix(),
        "sha256": _sha256(output.read_bytes()),
        "sides": {side: {key: document["sides"][side][key]
                         for key in ("status", "interval_count",
                                     "certified", "uncertified")}
                  for side in SIDES},
    }, sort_keys=True))
    return 0 if document["status"] == continuity.PASS else 1


def _reanalyze(args):
    probe, probe_sha = _load(args.probe)
    pads, pads_sha = _load(args.pads)
    geometry, geometry_sha = _load(args.geometry)
    executed, executed_sha = _load(args.executed_plan)
    plan = make_refinement_plan(
        probe, pads, geometry, probe_sha256=probe_sha,
        pads_sha256=pads_sha, geometry_sha256=geometry_sha,
        max_new_samples=args.max_new_samples)
    document = summarise_refinement_reanalysis(
        plan, executed_plan=executed,
        executed_plan_sha256=executed_sha)
    output = write_new(args.out, document)
    print(json.dumps({
        "schema": REANALYSIS_SCHEMA,
        "status": document["status"],
        "out": output.as_posix(),
        "sha256": _sha256(output.read_bytes()),
        "sides": document["sides"],
    }, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="z25-evaluated-feasibility")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--probe", required=True)
    plan.add_argument("--pads", required=True)
    plan.add_argument("--geometry", required=True)
    plan.add_argument("--out", required=True)
    plan.add_argument("--max-new-samples", type=int, default=16)
    plan.set_defaults(handler=_plan)
    evidence = sub.add_parser("evidence")
    evidence.add_argument("--manifest", required=True)
    evidence.add_argument("--out", required=True)
    evidence.set_defaults(handler=_evidence)
    collar = sub.add_parser("collar")
    collar.add_argument("--probe", required=True)
    collar.add_argument("--pads", required=True)
    collar.add_argument("--geometry", required=True)
    collar.add_argument("--out", required=True)
    collar.set_defaults(handler=_collar)
    cert = sub.add_parser("continuity")
    cert.add_argument("--probe", required=True)
    cert.add_argument("--refined")
    cert.add_argument("--pads", required=True)
    cert.add_argument("--geometry", required=True)
    cert.add_argument("--config", required=True)
    cert.add_argument("--allowance", required=True)
    cert.add_argument("--deform",
                      help="af-posed-hand/2 receipt carrying deform_weights "
                           "and deformation_facts")
    cert.add_argument("--agreement-mm", type=float, default=0.001418)
    cert.add_argument("--out", required=True)
    cert.set_defaults(handler=_continuity)
    reanalyze = sub.add_parser("reanalyze")
    reanalyze.add_argument("--probe", required=True)
    reanalyze.add_argument("--pads", required=True)
    reanalyze.add_argument("--geometry", required=True)
    reanalyze.add_argument("--executed-plan", required=True)
    reanalyze.add_argument("--out", required=True)
    reanalyze.add_argument("--max-new-samples", type=int, default=16)
    reanalyze.set_defaults(handler=_reanalyze)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
