"""The Unity hand probe's PLAN and its ACCEPTANCE, both derived from anatomy.

`unity/bridge/MotionProbe.cs` used to carry its own digit list,
`FourDigits = {Thumb, Index, Middle, Little}` -- Lord Zyvrax's paw -- and
drove every hand pose from it. On the five-digit Lord Z (Replay R1
attempt 8, Codex 2026-09-26) Unity mapped both Ring chains and the probe
never drove or read them: a whole digit per hand was outside the
instrument, and the run said PASS.

So the digits are no longer the probe's to decide:

  * `hand_plan()` resolves the avatar's ANATOMY CONTRACT
    (`contracts/anatomy/`, via the manifest's `rig.anatomy_contract` or the
    avatar id -- never a default hand) and writes the digits every side
    must have, the Humanoid slots each maps to, and the pinch pair. It
    cross-checks the manifest: a required slot the manifest does not map,
    or a finger slot the manifest maps for a digit the anatomy does not
    declare, refuses before Unity starts. A four-digit anatomy is a
    four-digit plan: legitimate, and nothing is invented.
  * the probe drives and measures exactly the planned digits, and reports
    the plan's sha256, its own version and the digests of the assets it
    actually read;
  * `evaluate()` decides FUNCTIONAL ACCEPTANCE from that report, separately
    from whether the run EXECUTED. A run can complete and still reject.

WHY FIST AND PINCH READ THE SAME thumb-index figure on attempt 8. The old
metric was the distance between the Thumb Distal and Index Distal BONE
HEADS, which depends only on the Thumb and Index muscles. The old pinch
step drove exactly the fist's Thumb and Index values (every `Stretched`
muscle at -1) and differed only in Middle and Little, which cannot move
either bone. It was a fist with two fingers opened, not a pinch, and a
bone-head distance is not contact in any case. The pinch is now SEARCHED
over thumb spread/curl and index curl and judged on the SKINNED SURFACE:
the gap between the thumb and index pad regions of the baked mesh.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.motion import contracts

SCHEMA = "af-hand-plan/1"
#: Must equal `MotionProbe.cs` `ProbeVersion`; `evaluate` refuses a report
#: from any other probe, so a stale compiled bridge cannot pass for this one.
PROBE_VERSION = "2026-09-29.twist-helpers-3"
HUMANOID_DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: limb-runtime-1. The limb surface is every vertex whose DOMINANT bone is one
#: of these Humanoid slots per side, plus every planned digit slot and every
#: declared helper; the probe records Unity's own skinned bake of it beside
#: its linear-blend control (`<report>-runtime-mesh.json`).
LIMB_SEGMENTS = ("UpperArm", "LowerArm", "Hand")
#: The elbow steps: nominal flexion angles, each at every forearm twist. The
#: angle is a LABEL. Unity's default LowerArm stretch range is assumed to be
#: 80 degrees at a muscle value of -1 only to turn the label into a fraction;
#: what the elbow actually reached is measured from the transforms dump
#: (LowerArm vs UpperArm world rotation) and never from this table. A
#: fraction past 1.0 is emitted as-is and flagged: whether Unity clamps it or
#: extrapolates is itself a measurement the dump answers.
ELBOW_NOMINAL_DEG = (30.0, 60.0, 90.0, 120.0)
FOREARM_STRETCH_UNIT_DEG = 80.0
FOREARM_TWIST_VALUES = (-1.0, 0.0, 1.0)

#: twist-helpers-1. The helper kinds the probe reads (the plan's copy of
#: MotionProbe.cs `DeclaredHelpers`).
HELPER_KINDS = ("rotation", "aim")
#: twist-helpers-1. The probe's ANGLE-TARGETED steps (MotionProbe.cs
#: `AngleSweepSteps`): each muscle is SOLVED by bisection against the
#: achieved-angle definitions of `factory.motion.achieved`, both sides, and a
#: target outside the muscle range is UNREACHED -- never clamped. Listed here
#: so the plan writer and the reader name the same steps.
ANGLE_STEPS = (
    ("angle.elbow_30", (("Forearm Stretch", "elbow_flexion_deg", 30.0),)),
    ("angle.elbow_60", (("Forearm Stretch", "elbow_flexion_deg", 60.0),)),
    ("angle.elbow_90", (("Forearm Stretch", "elbow_flexion_deg", 90.0),)),
    ("angle.elbow_120", (("Forearm Stretch", "elbow_flexion_deg", 120.0),)),
    ("angle.pronate_45", (("Forearm Twist In-Out", "forearm_roll_deg", 45.0),)),
    ("angle.pronate_90", (("Forearm Twist In-Out", "forearm_roll_deg", 90.0),)),
    ("angle.supinate_45", (("Forearm Twist In-Out", "forearm_roll_deg", -45.0),)),
    ("angle.supinate_90", (("Forearm Twist In-Out", "forearm_roll_deg", -90.0),)),
    ("angle.elbow_90+pronate_90", (("Forearm Stretch", "elbow_flexion_deg", 90.0),
                                   ("Forearm Twist In-Out", "forearm_roll_deg", 90.0))),
    ("angle.elbow_90+supinate_90", (("Forearm Stretch", "elbow_flexion_deg", 90.0),
                                    ("Forearm Twist In-Out", "forearm_roll_deg", -90.0))),
    ("angle.wrist_flex_60", (("Hand Down-Up", "wrist_flex_deg", 60.0),)),
    ("angle.wrist_extend_60", (("Hand Down-Up", "wrist_flex_deg", -60.0),)),
    ("angle.upperarm_twist_in_45", (("Arm Twist In-Out", "upperarm_roll_deg", 45.0),)),
    ("angle.upperarm_twist_out_45", (("Arm Twist In-Out", "upperarm_roll_deg", -45.0),)),
)
#: B13: the elbow flexion LADDER (MotionProbe.cs `AngleSweepSteps`), bind-relative
#: degrees. Kept apart from ANGLE_STEPS so that tuple (and the file:line citations
#: of it) is unchanged. 140 is the muscle's own maximum end.
ELBOW_LADDER_DEGREES = (15, 45, 75, 105, 135, 140)
ELBOW_LADDER_STEPS = tuple(("angle.elbow_ladder_%d" % d, (("Forearm Stretch", "elbow_flexion_deg", float(d)),))
                           for d in ELBOW_LADDER_DEGREES)
#: twist-helpers-1. The last sweep step: commanded exactly like `unity.rest`,
#: compared against it in the report's `sweep.reset_check`.
RESET_AFTER_SWEEP = "unity.rest.after"

#: Functional thresholds. Declared here, reported with every verdict.
ACCEPTANCE = {
    # summed rotation of a digit's three joints, fist relative to rest
    "min_fist_curl_deg": 30.0,
    # summed rotation of a digit's three joints when it ALONE is curled
    "min_isolated_curl_deg": 30.0,
    # an OPEN hand moves every digit off the rest pose, and opens it well
    # away from the fist -- a digit that sits still in `hand.open` is a digit
    # the open pose never reached
    "min_open_from_rest_deg": 10.0,
    # measured on the Distal head's POSITION: fist and open lie on opposite
    # sides of the rest pose, so their rotation magnitudes from rest cannot be
    # subtracted (the first version of this rule failed both thumbs on that)
    "min_open_fist_separation_mm": 10.0,
    # a usable pinch: the thumb pad reaches the partner pad's surface. The
    # probe SELECTS its pinch among refined starts within this gap (hand-plan-4),
    # reading it from the plan, so selection and acceptance share one threshold
    "pinch_contact_mm": 3.0,
    # FRAME CHECK: a pad region's centroid must lie near its own Distal
    # bone, or the baked surface is not in the bones' space and every gap
    # is meaningless (the first surface run read ~1,050 mm and passed).
    # Also read by the probe's pinch selection.
    "pad_to_bone_max_mm": 40.0,
    # ... without passing through it by more than this
    "pinch_max_penetration_mm": 2.0,
}


class HandPlanError(Exception):
    pass


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def anatomy_for(repo_root, manifest: dict):
    """The anatomy contract that governs this manifest's avatar. Explicit
    (`rig.anatomy_contract`) wins; otherwise the avatar id. No default."""
    repo_root = Path(repo_root)
    declared = (manifest.get("rig") or {}).get("anatomy_contract")
    avatar_id = (manifest.get("avatar") or {}).get("id")
    path = repo_root / declared if declared else contracts.anatomy_path(repo_root, avatar_id)
    try:
        return contracts.load_anatomy(repo_root, path=path), path
    except contracts.ContractError as exc:
        raise HandPlanError(
            "no usable anatomy contract for %r (%s): the hand probe will not "
            "assume a hand" % (avatar_id, exc)) from exc


def hand_plan(repo_root, manifest: dict) -> dict:
    anatomy, path = anatomy_for(repo_root, manifest)
    rig = manifest.get("rig") or {}
    mapped = {b.get("human") for b in rig.get("human_bones") or []}
    unmapped = set(rig.get("unmapped_bones") or [])
    problems, hands = [], []
    for side in anatomy.sides:
        required = list(anatomy.digits(side))
        digits = []
        for name in required:
            slots = [s for s in anatomy.humanoid_slots(side)
                     if s.startswith(side + name) and s[len(side + name):] in JOINTS]
            if not slots:
                continue          # physical but deliberately not Humanoid-driven
            for s in slots:
                if s not in mapped:
                    problems.append("%s is required by the anatomy and not mapped by the manifest" % s)
            digits.append({"name": name, "slots": slots,
                           "opposable": bool(anatomy.digit_spec(name).get("opposable"))})
        for name in HUMANOID_DIGITS:
            if name in required:
                continue
            for j in JOINTS:
                slot = side + name + j
                if slot in mapped:
                    problems.append("%s is mapped by the manifest but %s declares no %s digit"
                                    % (slot, anatomy.contract_id, name))
        hands.append({"side": side, "digits": digits})
    if problems:
        raise HandPlanError("the manifest and the anatomy disagree: " + "; ".join(problems))
    names = {d["name"] for h in hands for d in h["digits"]}
    thumb = next((d["name"] for h in hands for d in h["digits"] if d["opposable"]), None)
    partner = "Index" if "Index" in names else None
    pinch = ({"enabled": True, "thumb": thumb, "partner": partner} if thumb and partner
             else {"enabled": False, "thumb": thumb or "", "partner": partner or "",
                   "why": "the anatomy declares no opposable thumb and Index pair"})
    return {"schema": SCHEMA, "probe_version": PROBE_VERSION,
            "anatomy": {"path": Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix(),
                        "sha256": _sha(path), "contract_id": anatomy.contract_id,
                        "version": anatomy.version, "digest": anatomy.digest},
            "hands": hands, "pinch": pinch, "acceptance": dict(ACCEPTANCE),
            "limb": limb_plan(anatomy, manifest, hands),
            "limb_steps": limb_steps(hands)}


# --------------------------------------------------------------------------
# the limb (limb-runtime-1)
# --------------------------------------------------------------------------

def _stretch(deg: float) -> float:
    return round(-float(deg) / FOREARM_STRETCH_UNIT_DEG, 6)


def _twist_label(value: float) -> str:
    return "0" if value == 0 else ("+1" if value > 0 else "-1")


def limb_plan(anatomy, manifest: dict, hands) -> dict:
    """The limb surface the probe records and the helpers it reads, derived
    from the anatomy (sides, digits, arm chains) and the manifest (helper
    constraints). Nothing here is a verdict; the arm chain's Blender-local
    elbow axis is carried as information, because Unity's Forearm Stretch axis
    is the retargeter's own and is measured, not mapped from it."""
    slots, chains = [], {}
    for hand in hands:
        side = hand["side"]
        slots.extend(side + seg for seg in LIMB_SEGMENTS)
        slots.extend(s for d in hand["digits"] for s in d["slots"])
        try:
            chain = anatomy.arm_chain(side)
            chains[side] = {"declared": True, "elbow_bend_axis_blender_local": chain.get("elbow_bend_axis")}
        except contracts.ContractError:
            chains[side] = {"declared": False, "elbow_bend_axis_blender_local": None}
    helpers = []
    for h in ((manifest.get("rig") or {}).get("helper_constraints") or []):
        if h.get("kind") not in HELPER_KINDS or not h.get("bone"):
            continue
        row = {"bone": h["bone"], "source": h.get("source") or "",
               "weight": float(h.get("weight") or 1.0), "axes": (h.get("axes") or "xyz").lower(),
               "local": bool(h.get("local"))}
        if h.get("kind") == "aim":
            # twist-helpers-1: the probe reads aim helpers too; the kind is
            # written only for them, so a rotation-only plan is byte-identical
            row.update({"kind": "aim", "up_object": h.get("up_object") or "",
                        "world_up": h.get("world_up") or "object_up", "axes": "xyz", "local": False})
        helpers.append(row)
    return {"humanoid_slots": slots, "helpers": helpers, "vertex_stride": 1,
            "arm_chains": chains,
            "elbow_fraction_basis": {
                "forearm_stretch_unit_deg": FOREARM_STRETCH_UNIT_DEG, "assumed": True,
                "measured_by": "the LowerArm's rotation from rest in <report>-pose-transforms.json and the "
                               "limb_joints rows of <report>-runtime-mesh.json; nominal_elbow_deg is a label"},
            "what_the_probe_records": "SkinnedMeshRenderer.BakeMesh(mesh, true) and (mesh, false) of every "
                                      "limb-dominated vertex at rest and after every pose, beside the "
                                      "linear-blend control in world space and the renderer/root/root-bone "
                                      "matrices; helper rotations READ after SetHumanPose, never set"}


def limb_steps(hands) -> list:
    """The limb sweep the probe appends after its fixed arm table. `muscles`
    is a LIST of {name, value} with EXACT HumanTrait names, not a dict:
    JsonUtility cannot deserialise a dictionary (the manifest's human_bones is
    an array for the same reason)."""
    sides = [h["side"] for h in hands]
    steps = []
    for deg in ELBOW_NOMINAL_DEG:
        for tw in FOREARM_TWIST_VALUES:
            muscles = []
            for side in sides:
                muscles.append({"name": "%s Forearm Stretch" % side, "value": _stretch(deg)})
                muscles.append({"name": "%s Forearm Twist In-Out" % side, "value": float(tw)})
            steps.append({"sweep": "elbow_%d+twist_%s" % (int(deg), _twist_label(tw)),
                          "nominal_elbow_deg": float(deg), "forearm_twist": float(tw),
                          "beyond_unit_range": abs(_stretch(deg)) > 1.0, "muscles": muscles})
    elbow90 = [{"name": "%s Forearm Stretch" % s, "value": _stretch(90.0)} for s in sides]
    fist = [{"name": "%s %s %d Stretched" % (h["side"], d["name"], n), "value": -1.0}
            for h in hands for d in h["digits"] for n in (1, 2, 3)]
    for name, extra in (("wrist.flex+elbow_90", [{"name": "%s Hand Down-Up" % s, "value": -1.0} for s in sides]),
                        ("hand.fist+elbow_90", fist),
                        ("arm.overhead+elbow_90", [{"name": "%s Arm Down-Up" % s, "value": 1.0} for s in sides])):
        steps.append({"sweep": name, "nominal_elbow_deg": 90.0, "forearm_twist": None,
                      "beyond_unit_range": abs(_stretch(90.0)) > 1.0, "muscles": extra + elbow90})
    return steps


def write_plan(repo_root, manifest: dict, path) -> dict:
    plan = hand_plan(repo_root, manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {"path": str(path), "sha256": _sha(path), "plan": plan}


# --------------------------------------------------------------------------
# acceptance
# --------------------------------------------------------------------------

def _pose(report, name):
    for p in ((report.get("sweep") or {}).get("poses") or []):
        if p.get("sweep") == name:
            return p
    return None


def _head_distance_mm(pose_a, pose_b, key):
    try:
        pa = [float(x) for x in ((pose_a or {}).get("digits") or {})[key]["distal_head"].split(",")]
        pb = [float(x) for x in ((pose_b or {}).get("digits") or {})[key]["distal_head"].split(",")]
    except (KeyError, ValueError, AttributeError):
        return None
    return 1000.0 * sum((x - y) ** 2 for x, y in zip(pa, pb)) ** 0.5


def _eligible(start: dict, th: dict) -> bool:
    """A refined start ACHIEVES CONTACT in frame within the penetration limit:
    the probe's own eligibility (`MotionProbe.cs` RankPinchStarts), re-derived
    from the reported figures. A start past the limit is one acceptance would
    reject, so it can never make a passing selection look worse."""
    try:
        return (float(start["gap_mm"]) <= th["pinch_contact_mm"]
                and float(start["penetration_mm"]) <= th["pinch_max_penetration_mm"]
                and float(start["thumb_pad_to_distal_head_mm"]) <= th["pad_to_bone_max_mm"]
                and float(start["partner_pad_to_distal_head_mm"]) <= th["pad_to_bone_max_mm"])
    except (KeyError, TypeError, ValueError):
        return False


def _crossings(rec: dict):
    cc = (rec or {}).get("chain_cross_check")
    n = cc.get("edge_triangle_crossings") if isinstance(cc, dict) else None
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None


def pinch_selection(side_facts: dict, th: dict) -> dict:
    """The WHOLE-CHAIN half of pinch acceptance for one side (hand-plan-4).

    Codex/Gary 2026-09-27: acceptance read only the pads. On e98e90a6 the Left
    winner touched at gap 0 with 0.224 mm penetration and 23 chain edges
    crossing the partner chain, while another refined start touched at
    0.003 mm with none -- and the old acceptance could see neither.

    Refuses (1) a best with no chain_cross_check: UNMEASURED is not a pass;
    (2) a contact-achieving, in-frame refined start with no chain check, which
    leaves the selection unverifiable; (3) a contact-achieving, in-frame start
    with strictly fewer crossings than the best, or equal crossings and less
    penetration -- a selection that is visibly worse. There is deliberately NO
    absolute crossing threshold: the numbers are reported, not judged.
    """
    best = side_facts.get("best") or {}
    cc = best.get("chain_cross_check") if isinstance(best.get("chain_cross_check"), dict) else {}
    facts = {"gap_mm": best.get("gap_mm"), "penetration_mm": best.get("penetration_mm"),
             "edge_triangle_crossings": cc.get("edge_triangle_crossings"),
             "thumb_chain_to_partner_chain_mm": cc.get("thumb_chain_to_partner_chain_mm"),
             "start": best.get("start"), "selection_rule": side_facts.get("selection_rule"),
             "ranked_starts": side_facts.get("ranked_starts")}
    failures = []
    best_n = _crossings(best)
    if best_n is None:
        failures.append("best pinch carries no whole-chain cross-check (edge_triangle_crossings "
                        "UNMEASURED); an unmeasured collision is not a pass")
        return {"facts": facts, "failures": failures}
    starts = side_facts.get("refined_starts")
    if not isinstance(starts, list) or not starts:
        failures.append("no refined starts are reported, so the pinch selection cannot be verified")
        return {"facts": facts, "failures": failures}
    best_pen = best.get("penetration_mm")
    for i, st in enumerate(starts):
        if not isinstance(st, dict) or not _eligible(st, th):
            continue
        idx = st.get("start", i)
        n = _crossings(st)
        if n is None:
            failures.append("refined start %s achieves contact but carries no whole-chain cross-check; "
                            "the selection is UNVERIFIED" % idx)
            continue
        pen = st.get("penetration_mm")
        fewer = n < best_n
        cleaner = (n == best_n and isinstance(pen, (int, float)) and isinstance(best_pen, (int, float))
                   and pen < best_pen)
        if fewer or cleaner:
            failures.append("the selected pinch is visibly worse than refined start %s: best has %d chain "
                            "crossings / %s mm penetration, start %s has %d / %s mm, both in contact"
                            % (idx, best_n, best_pen, idx, n, pen))
    return {"facts": facts, "failures": failures}


def evaluate(report: dict, plan: dict, plan_sha256: str, expected_assets=None) -> dict:
    """{execution, acceptance, failures, checked} for one probe report.

    `expected_assets`: {"fbx_sha256": ...} -- the bytes the candidate chain
    exported; the report must have read exactly those.
    """
    out = {"schema": "af-hand-acceptance/1", "thresholds": dict(plan.get("acceptance") or ACCEPTANCE),
           "failures": [], "checked": []}
    th = out["thresholds"]
    if not isinstance(report, dict) or not report.get("schema"):
        out.update(execution="NOT_RUN", acceptance="UNMEASURED")
        out["failures"].append("no probe report")
        return out
    executed = report.get("result") == "PASS" and not report.get("errors")
    out["execution"] = "COMPLETED" if executed else "FAILED"
    if not executed:
        out["failures"].append("the probe did not complete: %s" % (report.get("errors") or report.get("result")))

    # --- binding ----------------------------------------------------------
    bind = report.get("binding") or {}
    if report.get("probe_version") != plan.get("probe_version"):
        out["failures"].append("probe version %r is not the plan's %r"
                               % (report.get("probe_version"), plan.get("probe_version")))
    if (bind.get("hand_plan") or {}).get("sha256") != plan_sha256:
        out["failures"].append("the report was not produced from this hand plan")
    if expected_assets and expected_assets.get("fbx_sha256"):
        read = [a.get("sha256") for a in bind.get("model_assets") or []]
        if expected_assets["fbx_sha256"] not in read:
            out["failures"].append("the probe read model assets %s, not the exported FBX %s"
                                   % (read, expected_assets["fbx_sha256"][:12]))
    out["checked"].append("binding")

    # --- mapping ------------------------------------------------------------
    mapping = report.get("digit_mapping") or {}
    for slot in mapping.get("unexpected_mapped") or []:
        out["failures"].append("%s is mapped by Unity but not declared by the anatomy" % slot)
    for slot in mapping.get("required_unmapped") or []:
        out["failures"].append("%s is required by the anatomy and Unity did not map it" % slot)
    out["checked"].append("mapping")

    # --- every required digit is driven and moves ---------------------------
    fist, opened = _pose(report, "hand.fist"), _pose(report, "hand.open")
    for hand in plan.get("hands") or []:
        side = hand["side"]
        for d in hand["digits"]:
            key = "%s.%s" % (side, d["name"])
            for label, pose in (("hand.fist", fist), ("hand.open", opened)):
                if pose is None:
                    out["failures"].append("%s pose is absent" % label)
                    continue
                if d["name"] not in (pose.get("digits_driven") or []):
                    out["failures"].append("%s does not drive %s" % (label, d["name"]))
                if key not in (pose.get("digits") or {}):
                    out["failures"].append("%s records no measurement for %s" % (label, key))
            for label, pose in (("hand.fist", fist), ("hand.open", opened)):
                rec = ((pose or {}).get("digits") or {}).get(key)
                if rec is not None and (rec.get("complete") is False
                                        or "null" in str(rec.get("joint_deg", ""))):
                    out["failures"].append("%s records an INCOMPLETE chain for %s (joints %s)"
                                           % (label, key, rec.get("joint_deg")))
            ocurl = ((opened or {}).get("digits") or {}).get(key, {}).get("curl_deg")
            curl = ((fist or {}).get("digits") or {}).get(key, {}).get("curl_deg")
            if ocurl is None or not ocurl >= th["min_open_from_rest_deg"]:
                out["failures"].append("%s stays at rest in an open hand (%s deg, floor %.0f)"
                                       % (key, ocurl, th["min_open_from_rest_deg"]))
            else:
                sep = _head_distance_mm(fist, opened, key)
                if sep is None:
                    out["failures"].append("%s has no Distal head recorded in fist and open" % key)
                elif not sep >= th["min_open_fist_separation_mm"]:
                    out["failures"].append("%s opens only %.1f mm away from its fist (floor %.0f)"
                                           % (key, sep, th["min_open_fist_separation_mm"]))
            if curl is None or not curl >= th["min_fist_curl_deg"]:
                out["failures"].append("%s curls %s deg in a fist (floor %.0f)" % (key, curl, th["min_fist_curl_deg"]))
            iso = _pose(report, "hand.curl.%s" % d["name"])
            icurl = ((iso or {}).get("digits") or {}).get(key, {}).get("curl_deg")
            if iso is None:
                out["failures"].append("no isolated curl step for %s" % d["name"])
            elif icurl is None or not icurl >= th["min_isolated_curl_deg"]:
                out["failures"].append("%s curls %s deg when driven alone (floor %.0f)"
                                       % (key, icurl, th["min_isolated_curl_deg"]))
            else:
                others = [v.get("curl_deg", 0.0) for k, v in (iso.get("digits") or {}).items()
                          if k.startswith(side + ".") and k != key]
                if others and max(others) > 0.5 * icurl:
                    out["failures"].append("driving %s alone also curls another %s digit %.1f deg"
                                           % (d["name"], side, max(others)))
    out["checked"].append("every required digit driven, measured and moving in fist/open/isolated curl")

    # --- pinch on the surface ----------------------------------------------
    pin = plan.get("pinch") or {}
    if pin.get("enabled"):
        facts = report.get("pinch") or {}
        for hand in plan.get("hands") or []:
            side = hand["side"]
            s = (facts.get("sides") or {}).get(side) or {}
            best = s.get("best") or {}
            gap, pen = best.get("gap_mm"), best.get("penetration_mm")
            frame = [x.get(k) for x in (best, s.get("rest") or {})
                     for k in ("thumb_pad_to_distal_head_mm", "partner_pad_to_distal_head_mm")]
            if gap is None or pen is None:
                out["failures"].append("%s pinch was not measured on the surface" % side)
            elif s.get("validated") is not True:
                out["failures"].append("%s pinch contact measure is UNVALIDATED: its known contact/separation "
                                       "controls did not all read back (%s)" % (side, (s.get("controls") or {})))
            elif any(f is None or not f <= th["pad_to_bone_max_mm"] for f in frame):
                out["failures"].append("%s pinch surface is not in the bones' frame: pad centroids %s mm from their "
                                       "Distal bones (max %.0f); its gaps mean nothing"
                                       % (side, frame, th["pad_to_bone_max_mm"]))
            elif not (gap <= th["pinch_contact_mm"] and pen <= th["pinch_max_penetration_mm"]):
                out["failures"].append("%s pinch: pads come within %.2f mm (contact %.1f) with %.2f mm penetration (max %.1f)"
                                       % (side, gap, th["pinch_contact_mm"], pen, th["pinch_max_penetration_mm"]))
            # the whole chains, and whether the selection was the cleanest contact
            sel = pinch_selection(s, th)
            out.setdefault("pinch", {})[side] = sel["facts"]
            out["failures"].extend("%s %s" % (side, f) for f in sel["failures"])
        out["checked"].append("pinch surface contact")
        out["checked"].append("pinch whole-chain cross-check and selection")
    # --- the limb steps were swept and the runtime surface recorded ---------
    # (limb-runtime-1). A plan that carries limb steps and a report that does
    # not sweep them, or a probe that posed the rig and wrote no runtime
    # surface, is a run whose limb half never happened: absence is a failure,
    # never a pass.
    steps = plan.get("limb_steps") or []
    if steps:
        for st in steps:
            pose = _pose(report, st.get("sweep"))
            if pose is None:
                out["failures"].append("limb step %s is absent from the sweep" % st.get("sweep"))
                continue
            driven = pose.get("muscles_driven")
            if not isinstance(driven, int) or driven < len(st.get("muscles") or []):
                out["failures"].append("limb step %s drove %s muscles, planned %d"
                                       % (st.get("sweep"), driven, len(st.get("muscles") or [])))
        rm = report.get("runtime_mesh") or {}
        if rm.get("recorded") is not True:
            out["failures"].append("the runtime surface was not recorded (%s)"
                                   % (rm.get("reason") or "no runtime_mesh in the report"))
        else:
            swept = len((report.get("sweep") or {}).get("poses") or [])
            if not isinstance(rm.get("pose_count"), int) or rm["pose_count"] < swept:
                out["failures"].append("the runtime surface holds %s poses for %d swept"
                                       % (rm.get("pose_count"), swept))
        out["checked"].append("limb steps swept and the runtime surface recorded")
    out["acceptance"] = "ACCEPTED" if executed and not out["failures"] else "REJECTED"
    return out


# --------------------------------------------------------------------------
# the rest matrix (limb-runtime-2)
# --------------------------------------------------------------------------
#
# Gary's review of limb-runtime-1: "Do not call the existing bodyRotation-reset
# sweep untouched neutral. Separate: imported bind; Get/SetHumanPose with
# muscles, bodyPosition and bodyRotation preserved; zero-muscle neutral;
# deliberately driven poses." The probe now applies the four cases below, each
# restored to the imported bind before the next, and records them in the
# pose-transforms dump as rows with `source == "rest_matrix"` and a `case`
# field; case 1 IS the dump's existing `rest` row (recorded before any
# HumanPoseHandler existed) and is referenced, not duplicated.

POSE_TRANSFORMS_SCHEMA = "af-unity-pose-transforms/1"
REST_MATRIX_CASES = ("bind.imported", "roundtrip.preserved", "roundtrip.bodyrotation_reset",
                     "neutral.zero_muscles")
#: the sweep step that is, ingredient for ingredient, case 3
UNITY_REST_SWEEP = "unity.rest"
ARM_CHAIN_SLOTS = tuple(side + seg for side in ("Left", "Right") for seg in LIMB_SEGMENTS)
ARM_MUSCLE_SUFFIXES = ("Arm Down-Up", "Arm Front-Back", "Arm Twist In-Out", "Forearm Stretch",
                       "Forearm Twist In-Out", "Hand Down-Up", "Hand In-Out")
#: the bone whose head gives each arm slot its own axis (head -> child head);
#: the Hand takes the first present of its candidates, else its parent segment
_ARM_AXIS_CHILD = {"UpperArm": ("LowerArm",), "LowerArm": ("Hand",),
                   "Hand": ("MiddleProximal", "IndexProximal", "RingProximal", "LittleProximal",
                            "ThumbProximal")}


def _q_conj(q):
    x, y, z, w = q
    return (-x, -y, -z, w)


def _q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by + ay * bw + az * bx - ax * bz,
            aw * bz + az * bw + ax * by - ay * bx,
            aw * bw - ax * bx - ay * by - az * bz)


def rotation_delta(q_bind, q_now):
    """The WORLD-space rotation d with q_now = d * q_bind, as (degrees in
    [0, 180], unit axis or None when the angle is ~0). Quaternions are Unity's
    x, y, z, w."""
    x, y, z, w = _q_mul(tuple(map(float, q_now)), _q_conj(tuple(map(float, q_bind))))
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    n = (x * x + y * y + z * z) ** 0.5
    deg = 2.0 * __import__("math").degrees(__import__("math").atan2(n, w))
    axis = (x / n, y / n, z / n) if n > 1e-9 else None
    return deg, axis


def _unit(v):
    n = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else None


def _row_by_name(doc: dict) -> dict:
    """{transform name: index into poses[].transforms}; the first of a
    duplicated name wins and the duplicates are reported."""
    idx, dupes = {}, []
    for i, b in enumerate(doc.get("bones") or []):
        name = b.get("name") if isinstance(b, dict) else None
        if name is None:
            continue
        if name in idx:
            dupes.append(name)
        else:
            idx[name] = i
    return {"index": idx, "duplicates": dupes}


def _slot_names(doc: dict, rows: list) -> dict:
    """{arm slot: transform name}: the probe records the mapping on every
    rest_matrix row (`arm_chain_slots`); without one, the slot name itself."""
    for r in rows:
        m = r.get("arm_chain_slots")
        if isinstance(m, dict) and m:
            return {s: m.get(s) for s in ARM_CHAIN_SLOTS}
    return {s: s for s in ARM_CHAIN_SLOTS}


def _bone_axes(bind_row, names: dict, index: dict) -> dict:
    """{slot: (unit axis, source)} in the bind, head -> child head."""
    T = bind_row.get("transforms") or []

    def head(name):
        i = index.get(name) if name else None
        return tuple(map(float, T[i][:3])) if i is not None and i < len(T) else None

    axes = {}
    for slot in ARM_CHAIN_SLOTS:
        side = "Left" if slot.startswith("Left") else "Right"
        seg = slot[len(side):]
        h = head(names.get(slot))
        if h is None:
            axes[slot] = (None, "slot not in the dump")
            continue
        found = None
        for child in _ARM_AXIS_CHILD.get(seg, ()):
            child_slot = side + child
            c = head(names.get(child_slot) or child_slot)
            if c is not None:
                d = _unit((c[0] - h[0], c[1] - h[1], c[2] - h[2]))
                if d is not None:
                    found = (d, "head -> %s head" % child_slot)
                    break
        if found is None and seg == "Hand":
            p = head(names.get(side + "LowerArm"))
            d = _unit((h[0] - p[0], h[1] - p[1], h[2] - p[2])) if p is not None else None
            if d is not None:
                found = (d, "%sLowerArm head -> Hand head (no digit child in the dump)" % side)
        axes[slot] = found if found is not None else (None, "no child head in the dump")
    return axes


def _case_bones(bind_row, case_row, names: dict, index: dict, axes: dict) -> dict:
    Tb, Tc = bind_row.get("transforms") or [], case_row.get("transforms") or []
    out = {}
    for slot in ARM_CHAIN_SLOTS:
        name = names.get(slot)
        i = index.get(name) if name else None
        if i is None or i >= len(Tb) or i >= len(Tc):
            out[slot] = {"bone": name, "status": "UNMEASURED", "why": "not a bone of the dump"}
            continue
        b, c = [float(v) for v in Tb[i]], [float(v) for v in Tc[i]]
        deg, axis = rotation_delta(b[3:7], c[3:7])
        bone_axis, axis_source = axes.get(slot, (None, "no axis"))
        dot = (None if axis is None or bone_axis is None
               else axis[0] * bone_axis[0] + axis[1] * bone_axis[1] + axis[2] * bone_axis[2])
        moved = 1000.0 * ((c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2 + (c[2] - b[2]) ** 2) ** 0.5
        out[slot] = {"bone": name, "status": "MEASURED",
                     "delta_deg": round(deg, 4),
                     "axis": None if axis is None else [round(a, 6) for a in axis],
                     "bone_axis": None if bone_axis is None else [round(a, 6) for a in bone_axis],
                     "bone_axis_source": axis_source,
                     # |axis . bone|: 1 is a pure roll about the bone's own axis, 0 a pure bend
                     "axis_dot_bone": None if dot is None else round(dot, 6),
                     "roll_fraction": None if dot is None else round(abs(dot), 6),
                     "head_moved_mm": round(moved, 4)}
    return out


def _max_case_gap(a: dict, b: dict):
    """The largest per-bone rotation between two case rows' arm chains (deg)."""
    worst = None
    for slot in ARM_CHAIN_SLOTS:
        ra, rb = a.get(slot) or {}, b.get(slot) or {}
        if ra.get("status") != "MEASURED" or rb.get("status") != "MEASURED":
            continue
        worst = max(worst or 0.0, abs(ra["delta_deg"] - rb["delta_deg"]))
    return worst


def rest_matrix(transforms_doc: dict) -> dict:
    """Per arm-chain bone, per rest-matrix case: the world rotation from
    `bind.imported` (degrees), its axis against the bone's own bind axis
    (`roll_fraction`, 1 = pure roll), the head displacement, and the HumanPose
    the probe applied (bodyPosition, bodyRotation, the seven arm muscles per
    side). The sweep's `unity.rest` row is read the same way as
    `sweep.unity.rest`, so it can be CHECKED against case 3 rather than
    assumed to be it. A case the dump lacks is listed in `missing_cases`,
    never inferred; a bone the dump lacks is UNMEASURED."""
    if not isinstance(transforms_doc, dict) or transforms_doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        raise HandPlanError("not a %s dump (schema %r)"
                            % (POSE_TRANSFORMS_SCHEMA, (transforms_doc or {}).get("schema")
                               if isinstance(transforms_doc, dict) else None))
    poses = [p for p in transforms_doc.get("poses") or [] if isinstance(p, dict)]
    bind_rows = [p for p in poses if p.get("source") == "rest"]
    if len(bind_rows) != 1:
        raise HandPlanError("the dump holds %d `rest` rows; bind.imported needs exactly one" % len(bind_rows))
    bind_row = bind_rows[0]
    matrix_rows = [p for p in poses if p.get("source") == "rest_matrix"]
    names = _slot_names(transforms_doc, matrix_rows)
    by_name = _row_by_name(transforms_doc)
    index = by_name["index"]
    axes = _bone_axes(bind_row, names, index)

    cases = {"bind.imported": {
        "order": 1, "row": "rest", "handler_calls": 0,
        "what": bind_row.get("what"),
        "human_pose": None,
        "human_pose_note": "no HumanPoseHandler existed; what the handler READS the bind as is the report's "
                           "rest_matrix.handler_reads_bind_as",
        "bones": _case_bones(bind_row, bind_row, names, index, axes)}}
    for r in matrix_rows:
        name = r.get("case")
        if not isinstance(name, str):
            continue
        cases[name] = {"order": r.get("order"), "row": "rest_matrix", "what": r.get("what"),
                       "human_pose": r.get("human_pose_applied"),
                       "bones": _case_bones(bind_row, r, names, index, axes)}
    unity_rest = [p for p in poses if p.get("source") == "sweep" and p.get("sweep") == UNITY_REST_SWEEP]
    if unity_rest:
        cases["sweep." + UNITY_REST_SWEEP] = {
            "order": None, "row": "sweep", "what": "the sweep's %s step as recorded" % UNITY_REST_SWEEP,
            "labelled_case": unity_rest[0].get("case"),
            "human_pose": None,
            "bones": _case_bones(bind_row, unity_rest[0], names, index, axes)}
    missing = [c for c in REST_MATRIX_CASES if c not in cases]
    gap = (_max_case_gap(cases["roundtrip.bodyrotation_reset"]["bones"], cases["sweep." + UNITY_REST_SWEEP]["bones"])
           if "roundtrip.bodyrotation_reset" in cases and "sweep." + UNITY_REST_SWEEP in cases else None)
    return {"schema": "af-rest-matrix/1",
            "probe_version": transforms_doc.get("probe_version"),
            "cases_in_order": list(REST_MATRIX_CASES),
            "arm_chain_slots": names,
            "duplicate_bone_names": by_name["duplicates"],
            "cases": cases,
            "missing_cases": missing,
            "unity_rest_vs_bodyrotation_reset_max_deg": None if gap is None else round(gap, 4),
            "meaning": "delta_deg is each bone's world rotation from the imported bind; roll_fraction is "
                       "|rotation axis . bone axis| (1 = about its own axis); a missing case is UNMEASURED, "
                       "and nothing here says which case is 'neutral' -- that is the reader's finding"}


def limit_change_scope(before: dict, after: dict, authored_muscles) -> dict:
    """What an authored Humanoid range changed, from two probe reports of the
    SAME candidate. Every sweep row whose muscle census never selected an
    authored muscle must be identical (digit rotations and every endpoint);
    those rows, and the rest pose above all, are the proof the change stayed
    where it was put. Rows that do drive an authored muscle are reported with
    their thumb/index figures, before and after."""
    authored = set(authored_muscles)
    census = {s["sweep"]: set(s.get("matched") or [])
              for s in ((after.get("muscles") or {}).get("steps") or [])}
    rows_b = {p["sweep"]: p for p in (before.get("sweep") or {}).get("poses") or []}
    rows_a = {p["sweep"]: p for p in (after.get("sweep") or {}).get("poses") or []}
    out = {"authored_muscles": sorted(authored), "unchanged_rows": [], "changed_unexpectedly": [],
           "rows_driving_authored": {}}

    def numbers(row):
        vals = {}
        for k, v in row.items():
            if isinstance(v, str) and v.count(",") == 2:
                try:
                    vals[k] = [float(x) for x in v.split(",")]
                except ValueError:
                    pass
        for k, d in (row.get("digits") or {}).items():
            if d.get("curl_deg") is not None:
                vals["digit:" + k] = [float(d["curl_deg"])]
        return vals

    for name, a in rows_a.items():
        b = rows_b.get(name)
        if b is None:
            continue
        if census.get(name, set()) & authored:
            out["rows_driving_authored"][name] = {
                k: {"before": b.get(k), "after": a.get(k)}
                for k in ("thumb_index_tip_left_m", "thumb_index_tip_right_m")}
            continue
        nb, na = numbers(b), numbers(a)
        worst = max((abs(x - y) for k in nb.keys() & na.keys() for x, y in zip(nb[k], na[k])), default=0.0)
        (out["unchanged_rows"] if worst <= 1e-4 else out["changed_unexpectedly"]).append(
            {"sweep": name, "worst_abs_change": round(worst, 6)})
    out["rest_unchanged"] = any(r["sweep"] == "unity.rest" for r in out["unchanged_rows"])
    out["contained"] = out["rest_unchanged"] and not out["changed_unexpectedly"]
    return out
