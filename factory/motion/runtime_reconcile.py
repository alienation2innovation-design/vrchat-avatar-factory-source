"""Reconcile a replay verification's findings with its RUNTIME evidence. Pure.

Three readers over records a `tools/af/lord_z_replay_verify.py` run already
wrote; nothing here measures a mesh, launches anything or decides a verdict.

  * `oracle_readings(mech_oracle)` -- every UNDEFINED reading and every
    RESIDUAL failure of the mechanics oracle (factory/limbs/mechruntime.py),
    listed explicitly, residuals grouped by the driver's SWING (elbow
    flexion) so how each scales is visible. Neither kind is discharged.

  * `classify_deformation(failures, replay, oracle, board)` -- each Blender
    deformation finding (verify.json acceptance.deformation_failures) against
    the Unity-pose replay (unity_pose_replay.py on the Play-Mode transforms)
    at the nearest corresponding runtime pose, into:

        CONFIRMED_AT_RUNTIME       the same measure shows the defect there
        NOT_REPRODUCED_AT_RUNTIME  the same measure at a corresponding pose
                                   reads clean (the number is given)
        NO_RUNTIME_COUNTERPART     no runtime pose realises the Blender pose,
                                   or no runtime measure has its definition
        REST_STATE                 a rest-face flag: posing and constraints
                                   are irrelevant, so neither can discharge it

    A Blender instrument not running the VRChat constraints is NEVER a
    reason for any class: it is why a runtime comparison is needed at all.

  * `certificate_requirements(certificate, evidence_files, unity_samples)` --
    every requirement the Motion Certificate refused on (gates UNMEASURED,
    required sweeps, the fingerprint, IK cells), each as

        MISSING       a producer exists and did not run for this candidate
        DISCONNECTED  a producer ran and its output (same quantity) exists
                      in the certificate's own evidence, but nothing maps it
                      to what the certificate reads
        NO_PRODUCER   nothing in the repo produces it

    The fact each gate reads comes from the certificate's own `gates[*].
    missing`; which code produces each fact is the registry below, compiled
    from factory/avatar/certify.py, factory/motion/sweep.py and
    blender_scripts/authoring/motion/*.py (file references in each row).
"""
from __future__ import annotations

import re

SCHEMA = "af-runtime-reconcile/1"

CONFIRMED = "CONFIRMED_AT_RUNTIME"
NOT_REPRODUCED = "NOT_REPRODUCED_AT_RUNTIME"
NO_COUNTERPART = "NO_RUNTIME_COUNTERPART"
REST_STATE = "REST_STATE"

MISSING = "MISSING"
DISCONNECTED = "DISCONNECTED"
NO_PRODUCER = "NO_PRODUCER"


# ====================================================== 1. mechanics oracle

def oracle_readings(mech_oracle: dict) -> dict:
    """UNDEFINED readings and RESIDUAL failures, per helper, explicit."""
    oracle = mech_oracle.get("oracle") or {}
    undefined, residual = [], {}
    for h in oracle.get("helpers") or []:
        name = h.get("bone")
        fails = []
        for p in h.get("poses") or []:
            if p.get("validity") == "UNDEFINED":
                why = p.get("why_undefined") or ""
                m = re.search(r"twist projection norm ([0-9.eE+-]+)", why)
                undefined.append({
                    "helper": name, "side": h.get("side"), "pose": p.get("sweep"),
                    "driver_swing_deg": p.get("driver_swing_deg"),
                    "actual_response_deg": p.get("actual_response_deg"),
                    "twist_projection_norm": float(m.group(1)) if m else None,
                    "reason": why})
            elif p.get("pass") is False:
                fails.append(p)
        by_swing = {}
        for p in fails:
            key = round(float(p["driver_swing_deg"]), 1)
            by_swing.setdefault(key, []).append(p)
        worst = max(fails, key=lambda p: abs(p["residual_deg"])) if fails else None
        residual[name] = {
            "side": h.get("side"),
            "signed_gain": h.get("signed_gain"),
            "verdict": h.get("verdict"),
            "fail_count": len(fails),
            "valid_pass_count": sum(1 for p in h.get("poses") or [] if p.get("pass") is True),
            "max_abs_residual_deg": round(abs(worst["residual_deg"]), 4) if worst else 0.0,
            "max_at": worst["sweep"] if worst else None,
            "max_at_swing_deg": round(worst["driver_swing_deg"], 3) if worst else None,
            "tolerance_deg_range": ([round(min(p["residual_tolerance_deg"] for p in fails), 5),
                                     round(max(p["residual_tolerance_deg"] for p in fails), 5)]
                                    if fails else None),
            "by_swing": [{"driver_swing_deg": k,
                          "poses": sorted(p["sweep"] for p in v),
                          "residual_deg": [round(p["residual_deg"], 4) for p in v],
                          "spread_across_twist_deg": round(max(p["residual_deg"] for p in v)
                                                           - min(p["residual_deg"] for p in v), 4)}
                         for k, v in sorted(by_swing.items())],
            "fit": h.get("fit"),
            "diagnosis": h.get("diagnosis"),
        }
    # the node's residual against its aim helper's, pose by pose: the
    # design predicts -(i/k) of the helper's (i=1, k=2 -> -0.5)
    ratios = {}
    for side in ("Left", "Right"):
        aim = next((h for h in oracle.get("helpers") or []
                    if h.get("side") == side and re.fullmatch(r"Z\w+Twist", h.get("bone") or "")), None)
        node = next((h for h in oracle.get("helpers") or []
                     if h.get("side") == side and re.fullmatch(r"Z\w+Twist\d+", h.get("bone") or "")), None)
        if not aim or not node:
            continue
        a = {p["sweep"]: p for p in aim["poses"] if p.get("pass") is False}
        n = {p["sweep"]: p for p in node["poses"] if p.get("pass") is False}
        r = [n[k]["residual_deg"] / a[k]["residual_deg"] for k in a if k in n and a[k]["residual_deg"]]
        if r:
            ratios[side] = {"node": node["bone"], "aim": aim["bone"],
                            "min": round(min(r), 4), "max": round(max(r), 4), "n": len(r)}
    return {"status": mech_oracle.get("status"), "undefined": undefined,
            "undefined_count": len(undefined), "residual": residual,
            "node_over_aim_residual_ratio": ratios}


# ====================================================== 2. deformation

#: Blender pose -> what it does, and the runtime pose(s) that realise it.
#: `joint_twist` names the relative joint a runtime pose must twist for the
#: Blender pose to have a counterpart (the Blender pose twists the HAND about
#: its own axis with the forearm still; the humanoid's forearm twist muscles
#: put the twist on LowerArm-in-UpperArm).
POSE_MAP = {
    ("lord_z_digit_deform", "fist"): {
        "motion": "digit curl, all digits (Blender Proximal -80 / Intermediate -95 / Distal -70)",
        "runtime": ["hand.fist"]},
    ("lord_z_digit_deform", "wrist_flex"): {
        "motion": "Hand flexion 50 deg about the wrist", "runtime": ["angle.wrist_flex_60"]},
    ("lord_z_digit_deform", "wrist_extend"): {
        "motion": "Hand extension 50 deg about the wrist", "runtime": ["angle.wrist_extend_60"]},
    ("lord_z_digit_deform", "wrist_rotate"): {
        "motion": "Hand twisted +80 deg about its own axis, forearm and helpers still",
        "joint_twist": ("Hand|LowerArm", 80.0), "nearest": ["angle.pronate_90", "angle.supinate_90"]},
    ("lord_z_digit_deform", "wrist_rotate_back"): {
        "motion": "Hand twisted -80 deg about its own axis, forearm and helpers still",
        "joint_twist": ("Hand|LowerArm", 80.0), "nearest": ["angle.pronate_90", "angle.supinate_90"]},
    ("arm_deformation_board", "hand_roll_in"): {
        "motion": "Hand rolled +75 deg about the forearm axis, forearm and helpers still",
        "joint_twist": ("Hand|LowerArm", 75.0), "nearest": ["angle.pronate_90", "angle.supinate_90"]},
    ("arm_deformation_board", "hand_roll_out"): {
        "motion": "Hand rolled -75 deg about the forearm axis, forearm and helpers still",
        "joint_twist": ("Hand|LowerArm", 75.0), "nearest": ["angle.pronate_90", "angle.supinate_90"]},
    ("arm_deformation_board", "roll_in"): {
        "motion": "LowerArm rolled +75 deg (helpers not driven in Blender)",
        "runtime": ["angle.pronate_90", "angle.supinate_90"]},
    ("arm_deformation_board", "roll_out"): {
        "motion": "LowerArm rolled -75 deg (helpers not driven in Blender)",
        "runtime": ["angle.pronate_90", "angle.supinate_90"]},
}
#: a runtime pose realises a joint twist when it reaches at least this
#: fraction of the Blender pose's
JOINT_TWIST_FRACTION = 0.5
#: a clipping region pair is present at runtime above this length (mm)
CLIP_PRESENT_MM = 0.0


def _split_at(at: str):
    parts = (at or "").rsplit(" ", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (at, None)


def _coarse(bone: str, side: str):
    """unity_pose_replay's region (dominant bone) -> lord_z_digit_deform's
    coarse region ({side}Hand = palm, {side}LowerArm = cuff, a digit)."""
    if bone == side + "Hand":
        return "palm"
    if bone == side + "LowerArm":
        return "cuff"
    for d in ("Thumb", "Index", "Middle", "Ring", "Little"):
        if bone.startswith(side + d):
            return d
    return None


def runtime_clip_mm(replay_side: dict, pair: str, side: str) -> float:
    """Total runtime hand-intersection length for a coarse pair 'A/B'."""
    want = sorted(pair.split("/"))
    total = 0.0
    for key, mm in (replay_side.get("hand_intersection_by_region") or {}).items():
        a, _, b = key.partition("|")
        got = sorted([_coarse(a, side) or a, _coarse(b, side) or b])
        if got == want:
            total += float(mm)
    return round(total, 2)


def max_joint_twist(oracle: dict, joint: str, side: str):
    """Largest |twist| of a relative joint over every runtime pose the oracle
    decomposed (VALID readings only), and where."""
    best = (0.0, None)
    for row in (oracle.get("oracle") or {}).get("joint_twists") or []:
        cell = ((row.get("sides") or {}).get(side) or {}).get(joint) or {}
        if cell.get("valid") and cell.get("twist_deg") is not None:
            v = abs(float(cell["twist_deg"]))
            if v > best[0]:
                best = (v, row.get("sweep"))
    return {"max_abs_twist_deg": round(best[0], 4), "at": best[1]}


def _nearest_readings(replay: dict, poses, side: str) -> dict:
    out = {}
    for pose in poses:
        entry = (replay.get("poses") or {}).get(pose) or {}
        s = (entry.get("sides") or {}).get(side)
        if not s:
            out[pose] = "not in the replay"
            continue
        coll = (((entry.get("collision") or {}).get("sides") or {}).get(side) or {})
        cuff = (entry.get("garments") or {}).get(side + "ForearmCuff") or {}
        out[pose] = {"wrist_min_girth_ratio": s.get("wrist_min_girth_ratio"),
                     "edges_stretched_over_3x_rest": s.get("edges_stretched_over_3x_rest"),
                     "hand_intersection_length_mm": s.get("hand_intersection_length_mm"),
                     "cuff_new_crossings_vs_bind": cuff.get("new_vs_bind"),
                     "collision_exposed_mm": coll.get("exposed_mm")}
    return out


def _flip_sets(board: dict, pose: str, side: str):
    if not board:
        return None
    try:
        rest = board["poses"]["neutral"]["sides"][side]["hard"]
        posed = board["poses"][pose]["sides"][side]["hard"]
    except (KeyError, TypeError):
        return None
    r, p = set(rest.get("flipped_face_index") or []), set(posed.get("flipped_face_index") or [])
    capped = len(rest.get("flipped_face_index") or []) < rest.get("flipped_faces", 0) or \
        len(posed.get("flipped_face_index") or []) < posed.get("flipped_faces", 0)
    return {"new_faces": sorted(p - r), "unflipped_rest_faces": sorted(r - p),
            "count_delta": posed.get("flipped_faces", 0) - rest.get("flipped_faces", 0),
            "index_lists_complete": not capped}


def classify_one(row: dict, replay: dict, oracle: dict, board=None) -> dict:
    inst, failure = row.get("instrument"), row.get("failure")
    pose, side = _split_at(row.get("at"))
    facts = row.get("facts") or {}
    out = {"instrument": inst, "failure": failure, "at": row.get("at"),
           "blender": facts, "blender_pose": pose, "side": side}
    if failure == "rest_state_defects" or pose in ("neutral", "rest"):
        out.update({"class": REST_STATE,
                    "why": "flagged on the unposed rest surface: a face whose normal opposes its "
                           "neighbours' at rest is a property of the mesh, independent of any bone, "
                           "helper or constraint; no runtime pose can discharge it"})
        return out
    spec = POSE_MAP.get((inst, pose))
    if spec is None:
        out.update({"class": NO_COUNTERPART, "why": "no runtime pose is mapped to %r" % pose})
        return out
    out["blender_motion"] = spec["motion"]
    if "joint_twist" in spec:
        joint, applied = spec["joint_twist"]
        seen = max_joint_twist(oracle, joint, side)
        out["runtime_joint_twist"] = dict(seen, joint=joint, blender_applied_deg=applied)
        if seen["max_abs_twist_deg"] < JOINT_TWIST_FRACTION * applied:
            out.update({
                "class": NO_COUNTERPART,
                "runtime_nearest": _nearest_readings(replay, spec["nearest"], side),
                "why": ("the Blender pose twists %s by %g deg; no runtime pose twists it more than "
                        "%.3f deg (at %s) -- the humanoid's forearm twist lands on LowerArm-in-UpperArm "
                        "and the helpers, not across the wrist. The nearest runtime poses (forearm "
                        "twist 90) are listed, and they are a different motion, so they discharge "
                        "nothing. VRChat IK-driven hand rotation was not captured by this run."
                        % (joint, applied, seen["max_abs_twist_deg"], seen["at"]))})
            if board and inst == "arm_deformation_board":
                out["flipped_faces_set"] = _flip_sets(board, pose, side)
            return out
    rposes = spec.get("runtime") or []
    readings = {}
    for rp in rposes:
        entry = (replay.get("poses") or {}).get(rp) or {}
        readings[rp] = (entry.get("sides") or {}).get(side)
    out["runtime_poses"] = rposes
    if failure in ("clipping", "clipping_by_side"):
        pairs = facts.get("region_pairs") or []
        if failure == "clipping" and not pairs:
            # the summary row names no pair: the per-side row of the same pose does
            pairs = []
        per = {}
        for rp, s in readings.items():
            if not s:
                continue
            if pairs:
                per[rp] = {p: runtime_clip_mm(s, p, side) for p in pairs}
            else:
                per[rp] = {"any_hand_pair": s.get("hand_intersection_length_mm"),
                           "by_region": s.get("hand_intersection_by_region"),
                           "visible_mm": s.get("hand_intersection_visible_mm"),
                           "covered_by_garment_mm": s.get("hand_intersection_covered_by_garment_mm")}
        out["runtime"] = per
        present = any((v > CLIP_PRESENT_MM) for d in per.values() for k, v in d.items()
                      if isinstance(v, (int, float)))
        out["class"] = CONFIRMED if present else NOT_REPRODUCED
        out["why"] = ("the same region pair intersects in the Unity-pose replay (a total curve length, "
                      "where Blender reports the longest single segment)" if present else
                      "the runtime replay records no intersection for the pair at the matched pose")
        return out
    if failure == "hard_defects_added_by_pose":
        sub = {}
        for key, val in facts.items():
            if key == "labels":
                continue
            if key == "edges_stretched_over_3x_rest":
                rt = {rp: (s or {}).get("edges_stretched_over_3x_rest") for rp, s in readings.items()}
                sub[key] = {"blender_added": (val or {}).get("added"), "runtime": rt,
                            "class": CONFIRMED if any((v or 0) > 0 for v in rt.values()) else NOT_REPRODUCED}
            else:
                sub[key] = {"blender_added": (val or {}).get("added"), "class": NO_COUNTERPART,
                            "why": "the Unity-pose replay has no %s measure" % key}
        classes = [v["class"] for v in sub.values()]
        out["per_fact"] = sub
        out["class"] = (CONFIRMED if CONFIRMED in classes else
                        NO_COUNTERPART if NO_COUNTERPART in classes else NOT_REPRODUCED)
        out["runtime_nearest"] = _nearest_readings(replay, rposes, side)
        if board:
            out["flipped_faces_set"] = _flip_sets(board, pose, side)
        out["why"] = ("per fact: a flip count has no runtime measure, so it cannot be discharged; "
                      "the >3x stretch count is the replay's own measure")
        return out
    if failure == "broken_wrist_seam":
        rt = {rp: (s or {}).get("wrist_min_girth_ratio") for rp, s in readings.items()}
        floor = facts.get("floor", 0.85)
        out["runtime"] = rt
        out["class"] = CONFIRMED if any(v is not None and v < floor for v in rt.values()) else NOT_REPRODUCED
        return out
    out.update({"class": NO_COUNTERPART,
                "runtime_nearest": _nearest_readings(replay, rposes, side),
                "why": "the Unity-pose replay has no measure with this finding's definition (%s)" % failure})
    return out


def classify_deformation(failures, replay: dict, oracle: dict, board=None) -> list:
    rows = []
    for i, row in enumerate(failures or []):
        c = classify_one(row, replay, oracle, board)
        c["index"] = i + 1
        rows.append(c)
    return rows


# ====================================================== 3. certificate

#: The ONE producer the Blender-side facts have. `tools/lb_motion.py measure
#: <avatar> --blend <candidate>` runs run_sweeps.py, which writes the sweep
#: reports, facts.json, articulation.json and negative-controls.json into
#: the candidate evidence dir `certify-motion --candidate` reads
#: (factory/avatar/certify.py:63-117, 265-271).
LB_MOTION = "tools/lb_motion.py measure -> blender_scripts/authoring/motion/run_sweeps.py"

#: fact -> (Blender producer, output file in the evidence dir, Unity sample
#: fields that measure THE SAME QUANTITY, or None)
FACTS = {
    "arms.mirror_worst_mm": ("arm_sweep.py mirror_report (rest bone mirror)", "arm_sweep_summary.json", None),
    "arms.chain_breaks": ("arm_sweep.py samples chain_intact -> sweep.analyse_arm_sweep",
                          "arm_sweep_summary.json", None),
    "arms.worst_backward_elbow_deg": (
        "arm_sweep.py samples elbow_bend_sign/deg -> sweep.analyse_arm_sweep", "arm_sweep_summary.json",
        {"fields": ["achieved.<side>.elbow_bend_sign", "achieved.<side>.elbow_backward_bend_deg"],
         "note": "Unity samples carry the raw C# value; factory/motion/achieved.py re-derives it with "
                 "validity (AMBIGUOUS at the fold) and only the validated value may be wired"}),
    "arms.elbow_fraction": ("arm_sweep.py proportions (upper / chain)", "arm_sweep_summary.json", None),
    "arms.segment_difference_fraction": ("arm_sweep.py proportions", "arm_sweep_summary.json", None),
    "arms.biacromial_over_crown": ("arm_sweep.py proportions biacromial_mm (certify.py:236 divides by "
                                   "the contract crown)", "arm_sweep_summary.json", None),
    "arms.sweep_mirror_worst_mm": (
        "arm_sweep.py samples wrist -> sweep._mirror_worst", "arm_sweep_summary.json",
        {"fields": ["mirror_delta_m"],
         "note": "MotionProbe.cs MirrorDelta per pose; unity_parity only compares it against a "
                 "source sweep, no gate reads it"}),
    "hands.curl_hysteresis_mm": ("hand_sweep.py hand.curl_graded (out/back legs)", "hand_curl_graded.json", None),
    "hands.min_distal_gap_mm": ("hand_sweep.py hand.opposition distal_gap_mm", "hand_opposition.json", None),
    "hands.non_manifold_edges": ("deform.HandSkin.static_facts", "facts.json", None),
    "hands.max_cross_digit_weight": ("deform.HandSkin.static_facts", "facts.json", None),
    "hands.worst_cross_hand_weight": ("deform.HandSkin.static_facts", "facts.json", None),
    "hands.distal_cross_digit_self_intersections": ("deform.HandSkin.measure over hand sweeps",
                                                    "hand_gestures.json", None),
    "hands.stray_worst_incident_edge_mm": ("deform.HandSkin.static_facts", "facts.json", None),
    "hands.stray_weight_vertices": ("deform.HandSkin.static_facts", "facts.json", None),
    "hands.unexpected_bridges": ("run_sweeps.py sweep.new_bridges(articulation digit_adjacency)",
                                 "facts.json", None),
    "hands.worst_bridge_signed_fraction": ("deform.HandSkin.measure", "hand_gestures.json", None),
    "hands.fist_worst_cross_digit_aspect": ("deform.HandSkin.measure(is_fist)", "hand_gestures.json", None),
    "hands.worst_posed_spike_mm": ("deform.HandSkin.measure spike_mm", "hand_gestures.json", None),
    "hands.thumb_opposition_deg": ("hand_sweep.py run_opposition (factory/motion/hand.py)",
                                   "hand_opposition.json", None),
    "derivative.min_digit_vertex_fraction": ("run_sweeps.py sweep.compare_to_reference", "facts.json", None),
    "derivative.protected_triangles_kept_fraction": ("run_sweeps.py sweep.compare_to_reference",
                                                     "facts.json", None),
    "derivative.visemes": ("run_sweeps.py sweep.compare_to_reference (deform.viseme_count)", "facts.json", None),
    "derivative.triangles": ("run_sweeps.py deform.platform_budget (mobile derivative only)", "facts.json", None),
    "derivative.skinned_meshes": ("run_sweeps.py deform.platform_budget (mobile derivative only)", "facts.json", None),
    "derivative.materials": ("run_sweeps.py deform.platform_budget (mobile derivative only)", "facts.json", None),
    "derivative.bones": ("run_sweeps.py deform.platform_budget (mobile derivative only)", "facts.json", None),
    "ik.failed_cell_count": ("certify.py:241-263 ik_matrix.build over facts.arms.reach (arm_sweep.py)",
                             "arm_sweep_summary.json",
                             {"fields": ["shoulder_left", "shoulder_right", "wrist_left", "wrist_right"],
                              "note": "4 of 5 directions (arm.forward/lateral/overhead/cross_body); to_chest "
                                      "is the |upper - lower| floor, and the Unity poses are muscle=1 swings "
                                      "at the rig's ~20 deg rest elbow, not arm_sweep's poses"}),
}
for _k in ("eyes.inner_gaze_deg", "eyes.max_pivot_off_centre_mm", "eyes.worst_recession_mm",
           "eyes.max_rest_outward_deg", "eyes.bone_head_mirror_mm", "eyes.rest_outward_delta_deg",
           "eyes.worst_outward_deg", "eyes.min_lid_follow_fraction"):
    FACTS[_k] = ("eye_sweep.py (c6_eye_probe survey) -> sweep.analyse_eye_survey", "eye_rest_and_limits.json", None)

#: sweep id -> Blender harness that writes its report
SWEEP_PRODUCERS = {**{s: "arm_sweep.py" for s in (
    "arm.rest", "arm.tpose", "arm.forward", "arm.lateral", "arm.overhead", "arm.cross_body",
    "arm.elbow_15", "arm.elbow_45", "arm.elbow_90", "arm.elbow_135", "arm.pronation",
    "arm.supination", "wrist.flex", "wrist.extend", "wrist.lateral", "wrist.rotate")},
    "hand.curl_graded": "hand_sweep.py run", "hand.gestures": "hand_sweep.py run_gestures",
    "hand.opposition": "hand_sweep.py run_opposition", "eye.rest_and_limits": "eye_sweep.py"}


def _unity_has(samples, fields) -> bool:
    if not samples:
        return False
    for f in fields:
        if f.startswith("achieved.<side>."):
            leaf = f.split(".", 2)[2]
            ok = all(leaf in ((s.get("achieved") or {}).get(side) or {})
                     for s in samples for side in ("Left", "Right"))
        else:
            ok = all(f in s for s in samples)
        if not ok:
            return False
    return True


def _fact_row(fact, evidence_files, unity_samples):
    prod = FACTS.get(fact)
    if prod is None:
        return {"fact": fact, "class": NO_PRODUCER, "producer": None,
                "why": "no code in factory/, tools/ or blender_scripts/ writes this fact"}
    harness, out_file, unity = prod
    row = {"fact": fact, "producer": "%s (%s)" % (LB_MOTION, harness), "producer_output": out_file}
    if out_file in evidence_files and out_file != "facts.json":
        row.update({"class": DISCONNECTED,
                    "why": "%s exists in the evidence dir but the fact is absent" % out_file})
    elif unity and _unity_has(unity_samples, unity["fields"]):
        row.update({"class": DISCONNECTED,
                    "disconnected_ends": {"producer_end": "unity/bridge/MotionProbe.cs sweep samples in "
                                                          "unity_humanoid_sweep.json: " + ", ".join(unity["fields"]),
                                          "consumer_end": "gate fact " + fact +
                                                          " (factory/motion/gates.py), read by certify.load_facts "
                                                          "only from report['facts'] blocks; "
                                                          "unity_parity.humanoid_sweep_facts files only unity.*"},
                    "note": unity["note"],
                    "primary_producer_status": MISSING})
    else:
        row.update({"class": MISSING,
                    "why": "the producer did not run for this candidate (no %s in the evidence dir)" % out_file})
    return row


def certificate_requirements(certificate: dict, evidence_files, unity_samples=None,
                             unity_labels=None) -> dict:
    """Every refused requirement of a Motion Certificate, classified.

    `unity_samples` are the unity.humanoid_sweep report's samples (their
    fields decide DISCONNECTED); `unity_labels` are that report's sweep
    labels when the samples given are a subset.
    """
    evidence_files = set(evidence_files or ())
    unity_samples = unity_samples or []
    gates = []
    tolerated = set(certificate.get("tolerated_unmeasured") or [])
    for name, g in sorted((certificate.get("gates") or {}).items()):
        if g.get("status") != "UNMEASURED":
            continue
        facts = [_fact_row(f, evidence_files, unity_samples) for f in g.get("missing") or []]
        classes = {f["class"] for f in facts}
        cls = (NO_PRODUCER if NO_PRODUCER in classes else
               DISCONNECTED if classes == {DISCONNECTED} else
               MISSING if MISSING in classes else DISCONNECTED)
        gates.append({"gate": name, "required": name not in tolerated, "reads": g.get("missing"),
                      "class": cls, "facts": facts})
    sweeps_block = certificate.get("sweeps") or {}
    unity_labels = sorted(set(unity_labels or ())
                          | {s.get("sweep") for s in unity_samples if s.get("sweep")})
    sweeps = []
    for s in sweeps_block.get("missing") or []:
        prod = SWEEP_PRODUCERS.get(s)
        row = {"sweep": s, "class": MISSING if prod else NO_PRODUCER,
               "producer": "%s (%s)" % (LB_MOTION, prod) if prod else None,
               "why": "no report whose `sweep` is %r in the evidence dir (sweep.which_ran keys on it)" % s}
        if s in unity_labels:
            row["same_label_unity_samples"] = (
                "unity_humanoid_sweep.json has samples labelled %r, but they are a different pose "
                "definition (humanoid muscle drive, edit mode) inside another report; a label is not "
                "the harness sweep" % s)
        sweeps.append(row)
    fp = None
    if certificate.get("motion_fingerprint") is None:
        fp = {"requirement": "motion_fingerprint",
              "class": MISSING if "articulation.json" not in evidence_files else DISCONNECTED,
              "producer": LB_MOTION + " (run_sweeps.articulation_input -> articulation.json)",
              "consumer": "factory/avatar/certify.py:265-269 fingerprint.motion_fingerprint(articulation.json)"}
    ik = certificate.get("ik_check") or {}
    ik_rows = []
    reach_fact = _fact_row("ik.failed_cell_count", evidence_files, unity_samples)
    for cell in ik.get("unmeasured_cells") or []:
        direction = cell.split("/", 1)[1]
        cls = reach_fact["class"]
        if direction == "to_chest" and cls == DISCONNECTED and "arm_sweep_summary.json" not in evidence_files:
            cls = MISSING
        ik_rows.append({"cell": cell, "class": cls,
                        "producer": LB_MOTION + " (arm_sweep.py -> facts.arms.reach)",
                        "consumer": "factory/avatar/certify.py:241-250 ik_matrix.build"})
    counts = {}
    for r in gates + sweeps + ([fp] if fp else []) + ik_rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    return {"schema": SCHEMA, "gates": gates, "sweeps": sweeps, "fingerprint": fp,
            "ik_cells": ik_rows, "class_counts": counts,
            "required_unmeasured": certificate.get("required_unmeasured"),
            "tolerated_unmeasured": sorted(tolerated)}
