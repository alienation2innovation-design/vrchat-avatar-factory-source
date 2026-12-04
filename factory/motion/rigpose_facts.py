"""The rest-state facts Unity measured, filed where the gates already read.

    python -m factory.motion.rigpose_facts write \\
        --assemble-report <assemble-report.json> --export-sha <fbx sha256> \\
        --candidate-sha <candidate sha256> --avatar <avatar id> \\
        [--manifest <lineage manifest.json>] [--lineage <manifest id>] \\
        [--repo-root .]

TWO REQUIRED GATES HAD NO PRODUCER ON THE VERIFY CHAIN.
`contracts/motion/vrchat-humanoid-hand-5.json` requires `rest_is_t_pose`
(fact `arms.rest_worst_from_horizontal_deg`, `gates.py`) and
`twist_consumed_at_rest` (fact `arms.rest_twist_consumed_fraction`). The
Blender rig sweep (`arm_sweep.py`) and `sweep.analyse_arm_sweep` produce
both and neither runs in `tools/af/lord_z_replay_verify.py`; Unity measures
the same quantities on the assembled avatar and writes them to
`assemble-report.json`. This module files them for ONE candidate.

THIS MODULE ADDS NO GATE AND CHANGES NO THRESHOLD. It gives each rest-state
fact an explicit SUBJECT (which pose), FRAME and DERIVATION, and files it
in the candidate's own evidence directory (`certify.candidate_evidence_dir`)
where `certify-motion --candidate` evaluates the existing gates.

THE SUBJECT IS THE SUPPLIED HUMANOID REFERENCE, NOT THE IMPORTED BIND
(R3 2026-09-29, section 3/6). Unity builds the Humanoid Avatar from the
`HumanDescription.skeleton` it is handed. In `modelled` mode that skeleton
IS the live imported bind, so reading the bind reads the reference -- and
that was the only mode when these gates were wired. With
`rig.humanoid_reference` computed_tpose / computed_tpose_swing the skeleton
is a DIFFERENT pose (verified in Python by
`humanoid_reference.verify_tpose_geometry` / `check`), and the A-pose bind
angle is no longer a measurement of it: 365a8304 kept failing
`rest_is_t_pose` at the bind's 46.7 degrees beside a reference verified at
0.000. So, per fact:

  arms.rest_worst_from_horizontal_deg     GATED (rest_is_t_pose)
      subject  the supplied reference skeleton's four arm bones
      frame    avatar root, Unity axes, +Y up; signed degrees of each
               bone's segment (UpperArm->LowerArm, LowerArm->Hand) from the
               horizontal plane; the fact is max |angle|
      modelled   = the live bind (`rig_pose.rest_arm_from_horizontal_deg`),
                   because the reference IS the bind
      computed_* = `humanoid_reference.reference_arms_from_horizontal` over
                   `solver.tpose_world_positions_m`, only when `check()` is
                   MATCH (applied, scene unchanged, geometry verified)

  arms.rest_twist_consumed_fraction       GATED (twist_consumed_at_rest)
      subject  Unity's twist muscles read WITH THE SCENE POSED TO THE
               SUPPLIED REFERENCE: the twist range the Avatar's own rest
               definition has already spent before anything is animated.
               NOT the bind's twist against a T-pose reference -- an A-pose
               bind's palm roll is a pose, not spent range -- and NOT the
               zero-muscle neutral, which is Unity's relaxed pose.
      frame    Unity muscle units (fraction of the muscle's range); the
               fact is max |value| over Left/Right Arm and Forearm Twist
      modelled   = `rig_pose.rest_arm_muscles` (the bind IS the reference),
                   or the reference readback when the report carries it
      computed_* = `humanoid_reference.reference_muscle_readback`
                   (TPoseReference.cs ReferenceMuscleReadback, restore proved
                   bit-exact). Reports before that measurement: ABSENT.

  arms.bind_worst_from_horizontal_deg     DIAGNOSTIC, gated by nothing
  arms.bind_twist_readback_fraction       DIAGNOSTIC, gated by nothing
      the imported bind's own readings (`rig_pose.*`), in every mode, so
      the A-pose angle and its readback stay on record under names no one
      can mistake for the reference.

WHICH SKELETON IS NEVER ASSUMED. A report without a humanoid_reference
block (every report before 2026-09-28) does not say what the Avatar was
built from: both gated facts are ABSENT, never the bind silently. A block
that does not MATCH (the manifest's declaration, when one is given, or the
report's own mode otherwise -- recorded as `declaration_joined: false`)
leaves them ABSENT with the reasons. An ABSENT fact is UNMEASURED to its
gate and the certificate refuses; nothing here is ever a zero.

WHAT THE rig_pose NUMBERS MEAN, read off `RigPose.cs`:
`rest_arm_from_horizontal_deg` is `BoneFromHorizontal` for Left/Right
UpperArm AND LowerArm as imported; its summary `rest_upper_arm_worst_deg`
is the max over the SAME four bones (so on 2026-09-26 its 46.718 is the
RightLowerArm) and is only a cross-check. `rest_arm_muscles` holds the
bind's Arm/Forearm/Hand muscle readback; `rest_twist_worst` is the max
|value| over the four Twist muscles and is only a cross-check. A value
above 1.0 is past the muscle's declared range and is carried as measured.

A FACT NOTHING MEASURED IS ABSENT. `checked` not literally `true`, a
missing bone, a missing twist muscle, or a summary that disagrees with its
own per-bone table leave the fact OUT, with the reason under
`provenance.rigpose.absent`.

A REPORT FOR ANOTHER EXPORT OR AVATAR IS REFUSED. The report's
`import.digests` must contain the FBX sha256 the caller exported, and a
report naming a different `avatar_id` than the lineage it is filed under is
refused. Filing one FBX's measurement under a candidate that produced
another is how a person ends up in a headset wearing something older than
the fix. And when the report says a computed reference was built, a gated
rest fact an EARLIER filing left in `facts.json` is WITHDRAWN (kept under
`provenance.rigpose.withdrawn`) rather than left standing for a reference
this report could not establish.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from factory.motion import runs as runs_mod
from factory.avatar import humanoid_reference as HR

#: Where the numbers come from, as `certificate.issue` names sweeps.
MEASURED_BY = "unity/bridge/RigPose.cs"
REFERENCE_MEASURED_BY = "unity/bridge/TPoseReference.cs"
SOURCE = "assemble-report.json#/rig_pose"
#: `RigPose.ArmBones`, the bones both rest measurements cover.
ARM_BONES = HR.REFERENCE_ARM_BONES
#: The twist muscles, Unity's own `HumanTrait.MuscleName` spellings.
TWIST_MUSCLES = HR.TWIST_MUSCLES
#: The two GATED fact names (existing; subject: the supplied reference).
REST_FACT = "rest_worst_from_horizontal_deg"
TWIST_FACT = "rest_twist_consumed_fraction"
GATED_FACTS = (REST_FACT, TWIST_FACT)
#: The two DIAGNOSTIC fact names (subject: the imported bind). No gate may
#: read them; tests/unit/motion/test_rigpose_facts.py asserts that.
BIND_REST_FACT = "bind_worst_from_horizontal_deg"
BIND_TWIST_FACT = "bind_twist_readback_fraction"
DIAGNOSTIC_FACTS = (BIND_REST_FACT, BIND_TWIST_FACT)
#: How far the C# summary may sit from the per-bone maximum before the
#: two are treated as disagreeing: both are rounded (3 dp / 4 dp), so
#: half a unit in the last place each, and no more.
REST_SUMMARY_TOLERANCE_DEG = 0.002
TWIST_SUMMARY_TOLERANCE = 0.0002

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RigPoseRefused(Exception):
    """The report cannot be filed for this candidate/export at all."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _imported_fbx_digests(report: dict) -> dict:
    digests = ((report.get("import") or {}).get("digests") or {})
    if not isinstance(digests, dict):
        return {}
    return {k: v for k, v in digests.items()
            if isinstance(k, str) and k.lower().endswith(".fbx")}


def reference_state(report: dict, manifest: dict | None) -> dict:
    """Which skeleton the Avatar was built from, joined, or why not.

    `result` is MATCH / MISMATCH / UNMEASURED from `humanoid_reference.check`.
    With no manifest the report is joined against its OWN recorded mode:
    the applied / unchanged-scene / Python-geometry checks all still run,
    and `declaration_joined` says the manifest side was not."""
    summary = HR.read_block(report)
    joined = isinstance(manifest, dict)
    if joined:
        against = manifest
    elif summary["present"] and summary["mode"] in HR.MODES:
        against = {"rig": {"humanoid_reference": summary["mode"]}}
    else:
        against = {}
    verdict = HR.check(report, against)
    if not joined and summary["present"] and summary["mode"] not in HR.MODES:
        verdict["result"] = "MISMATCH"
        verdict["reasons"] = [f"the report's humanoid_reference mode "
                              f"{summary['mode']!r} is not one of {HR.MODES}"]
    return {"mode": summary["mode"], "result": verdict["result"],
            "reasons": list(verdict.get("reasons") or []),
            "declaration_joined": joined,
            "manifest_mode": verdict.get("manifest_mode") if joined else None}


def facts_from_assemble_report(report: dict, *, export_sha256: str,
                               report_sha256: str | None = None,
                               manifest: dict | None = None,
                               avatar_id: str | None = None) -> dict:
    """Map the report onto the gated `arms.*` facts and the bind diagnostics.

    Returns a facts dict ready to deep-merge into `facts.json`:
    `{"arms": {<present facts only>}, "provenance": {"rigpose": {...}}}`.
    The `arms` section is never zero-filled; `provenance.rigpose.absent`
    names each missing fact with its reason.

    Raises `RigPoseRefused` when `export_sha256` is not among the FBX
    digests Unity recorded importing, or when `avatar_id` is given and the
    report names another: that report describes another subject.
    """
    if not isinstance(report, dict):
        raise RigPoseRefused("the assemble report is not a JSON object")
    if not export_sha256 or not _SHA256.match(str(export_sha256)):
        raise RigPoseRefused(
            f"an export sha256 is required to bind the report to the FBX "
            f"it measured; got {export_sha256!r}")
    imported = _imported_fbx_digests(report)
    if not imported:
        raise RigPoseRefused(
            "the assemble report records no imported FBX digest under "
            "import.digests, so it cannot be shown to describe this export")
    if export_sha256 not in imported.values():
        raise RigPoseRefused(
            f"the assemble report imported {sorted(set(imported.values()))}, "
            f"not the export {export_sha256}; a measurement of another "
            f"FBX is not filed for this one")
    reported_avatar = report.get("avatar_id")
    if avatar_id and reported_avatar is not None and reported_avatar != avatar_id:
        raise RigPoseRefused(
            f"the assemble report was built for avatar {reported_avatar!r}, "
            f"not {avatar_id!r}; it is not filed under another subject")

    rig_pose = report.get("rig_pose")
    arms: dict = {}
    absent: dict = {}
    derived: dict = {}
    ref = reference_state(report, manifest)

    if not isinstance(rig_pose, dict):
        reason = "the assemble report carries no rig_pose block"
        for fact in GATED_FACTS + DIAGNOSTIC_FACTS:
            absent[fact] = reason
    elif rig_pose.get("checked") is not True:
        reason = ("rig_pose.checked is %r, not true: %s"
                  % (rig_pose.get("checked"),
                     rig_pose.get("reason") or "no reason recorded"))
        for fact in GATED_FACTS + DIAGNOSTIC_FACTS:
            absent[fact] = reason
    else:
        bind_rest = _bind_rest(rig_pose)
        bind_twist = _bind_twist(rig_pose)
        _file(BIND_REST_FACT, bind_rest, arms, absent, derived)
        _file(BIND_TWIST_FACT, bind_twist, arms, absent, derived)
        _file(REST_FACT, _reference_rest(report, ref, bind_rest), arms, absent, derived)
        _file(TWIST_FACT, _reference_twist(report, ref, bind_twist), arms, absent, derived)

    unity = report.get("unity") if isinstance(report.get("unity"), dict) else {}
    measured_on = (rig_pose.get("measured_on") if isinstance(rig_pose, dict)
                   else None)
    provenance = {
        "source": SOURCE,
        "measured_by": MEASURED_BY,
        "measured_on": measured_on or (
            "UNRECORDED by this report; RigPose.cs has always read the live "
            "scene transforms as imported"),
        "humanoid_reference": HR.provenance(report),
        "reference_join": ref,
        "report_sha256": report_sha256,
        "report_generated_utc": report.get("generated_utc"),
        "report_avatar_id": reported_avatar,
        "imported_fbx_sha256": export_sha256,
        "imported_fbx": sorted(k for k, v in imported.items()
                               if v == export_sha256),
        "unity_version": unity.get("version") or unity.get("unity_version"),
        "gated_facts": list(GATED_FACTS),
        "diagnostic_facts": list(DIAGNOSTIC_FACTS),
        "facts": derived,
        "absent": absent,
        "note": ("rest-state facts measured by Unity; the gated two read the "
                 "SUPPLIED HUMANOID REFERENCE, the bind_* two the imported "
                 "bind. No gate added, no threshold changed. An absent fact "
                 "is UNMEASURED to the gate, never zero."),
    }
    return {"arms": arms, "provenance": {"rigpose": provenance}}


def _file(fact, outcome, arms, absent, derived):
    value, detail = outcome
    if value is None:
        absent[fact] = detail
    else:
        arms[fact] = value
        derived[fact] = detail


def _bind_rest(rig_pose):
    """(value, derivation) or (None, reason): the imported bind's worst arm
    bone from horizontal, from RigPose's per-bone table."""
    table = rig_pose.get("rest_arm_from_horizontal_deg")
    if not isinstance(table, dict):
        return None, "rig_pose.rest_arm_from_horizontal_deg is missing"
    missing = [b for b in ARM_BONES if not _number(table.get(b))]
    if missing:
        return None, ("rest_arm_from_horizontal_deg lacks a numeric angle for "
                      f"{missing}; the fact covers all four arm bones or none")
    per_bone = {b: float(table[b]) for b in ARM_BONES}
    worst_bone = max(ARM_BONES, key=lambda b: abs(per_bone[b]))
    worst = abs(per_bone[worst_bone])
    summary = rig_pose.get("rest_upper_arm_worst_deg")
    if _number(summary) and abs(float(summary) - worst) > REST_SUMMARY_TOLERANCE_DEG:
        return None, (
            f"rig_pose.rest_upper_arm_worst_deg ({summary}) disagrees with "
            f"the per-bone table's maximum ({worst:.3f} at {worst_bone}); "
            "the report contradicts itself and neither number is filed")
    return round(worst, 3), {
        "subject": "imported bind (live scene transforms as imported)",
        "frame": "avatar root, Unity axes, +Y up; signed degrees from the horizontal plane",
        "from": "rig_pose.rest_arm_from_horizontal_deg",
        "measured_by": MEASURED_BY,
        "bones": list(ARM_BONES),
        "per_bone_deg": per_bone,
        "worst_bone": worst_bone,
        "cross_checked_against": "rig_pose.rest_upper_arm_worst_deg",
        "summary_value": summary if _number(summary) else None,
        "derivation": ("max |signed degrees from horizontal| of the vector "
                       "from each arm bone to its first child, as imported; "
                       "the C# summary name says 'upper' but RigPose.cs takes "
                       "it over the lower arms too"),
    }


def _bind_twist(rig_pose):
    """(value, derivation) or (None, reason): the twist muscles Unity read
    on the imported bind (GetHumanPose of the live transforms)."""
    muscles = rig_pose.get("rest_arm_muscles")
    if not isinstance(muscles, dict):
        return None, "rig_pose.rest_arm_muscles is missing"
    missing = [m for m in TWIST_MUSCLES if not _number(muscles.get(m))]
    if missing:
        return None, (
            f"rest_arm_muscles lacks a numeric value for {missing}; a "
            "rest_twist_worst published without the muscles behind it "
            "is not a measurement of them (RigPose.cs, 2026-09-15)")
    per_muscle = {m: float(muscles[m]) for m in TWIST_MUSCLES}
    worst_muscle = max(TWIST_MUSCLES, key=lambda m: abs(per_muscle[m]))
    worst = abs(per_muscle[worst_muscle])
    summary = rig_pose.get("rest_twist_worst")
    if _number(summary) and abs(float(summary) - worst) > TWIST_SUMMARY_TOLERANCE:
        return None, (
            f"rig_pose.rest_twist_worst ({summary}) disagrees with the "
            f"twist muscles' maximum ({worst:.4f} at {worst_muscle!r}); "
            "the report contradicts itself and neither number is filed")
    return round(worst, 4), {
        "subject": "imported bind: GetHumanPose of the live transforms",
        "frame": "Unity muscle units, fraction of each muscle's range",
        "from": "rig_pose.rest_arm_muscles",
        "measured_by": MEASURED_BY,
        "muscles": list(TWIST_MUSCLES),
        "per_muscle": per_muscle,
        "worst_muscle": worst_muscle,
        "cross_checked_against": "rig_pose.rest_twist_worst",
        "summary_value": summary if _number(summary) else None,
        "derivation": "max |muscle value| over the four arm/forearm twist muscles",
    }


def _no_reference(ref):
    if ref["result"] == "UNMEASURED":
        return ("the report does not record which skeleton the Humanoid "
                "Avatar was built from (no humanoid_reference block); the "
                "imported bind is not assumed to be the reference")
    return ("the humanoid reference does not MATCH: "
            + (" | ".join(ref["reasons"]) or "no reason recorded"))


def _reference_rest(report, ref, bind_rest):
    """The gated rest fact: the SUPPLIED REFERENCE's worst arm bone from
    horizontal, or (None, reason)."""
    if ref["result"] != "MATCH":
        return None, _no_reference(ref)
    if ref["mode"] == HR.MODELLED:
        value, detail = bind_rest
        if value is None:
            return None, "modelled reference (= the imported bind), and the bind reading is absent: " + detail
        return value, dict(detail, **{
            "subject": "supplied humanoid reference skeleton = the imported bind (modelled mode)",
            "reference_mode": ref["mode"],
            "reference_join": ref["result"],
            "why_the_bind": ("in modelled mode HumanDescription.skeleton is every "
                             "transform's live local pose, so the bind IS the reference"),
        })
    try:
        per_bone = HR.reference_arms_from_horizontal(report[HR.REPORT_KEY])
    except HR.HumanoidReferenceError as exc:
        return None, f"the verified reference skeleton cannot be measured: {exc}"
    worst_bone = max(ARM_BONES, key=lambda b: abs(per_bone[b]))
    return round(abs(per_bone[worst_bone]), 3), {
        "subject": f"supplied humanoid reference skeleton ({ref['mode']})",
        "frame": ("avatar root, Unity axes, +Y up (solver.frame); signed degrees "
                  "of each bone's segment from the horizontal plane"),
        "from": "humanoid_reference.solver.tpose_world_positions_m",
        "measured_by": REFERENCE_MEASURED_BY + " (TPoseSolver positions), recomputed in Python",
        "verified_by": "factory.avatar.humanoid_reference.check (MATCH)",
        "reference_mode": ref["mode"],
        "reference_join": ref["result"],
        "declaration_joined": ref["declaration_joined"],
        "bones": list(ARM_BONES),
        "segments": {"UpperArm": "UpperArm->LowerArm", "LowerArm": "LowerArm->Hand"},
        "per_bone_deg": {b: round(v, 6) for b, v in per_bone.items()},
        "worst_bone": worst_bone,
        "derivation": "max |signed degrees from horizontal| over the four arm segments",
        "not_the_bind": ("the imported bind's own angle is "
                         f"arms.{BIND_REST_FACT}, a diagnostic no gate reads"),
    }


def _reference_twist(report, ref, bind_twist):
    """The gated twist fact: the twist muscles read AT the supplied
    reference skeleton, or (None, reason)."""
    if ref["result"] != "MATCH":
        return None, _no_reference(ref)
    readback = HR.reference_muscle_readback(report)
    if readback["ok"]:
        per_muscle = readback["twist"]
        worst_muscle = max(TWIST_MUSCLES, key=lambda m: abs(per_muscle[m]))
        return round(abs(per_muscle[worst_muscle]), 4), {
            "subject": (f"Unity twist muscles with the live transforms posed to the "
                        f"supplied reference skeleton ({ref['mode']})"),
            "frame": "Unity muscle units, fraction of each muscle's range",
            "from": f"humanoid_reference.{HR.READBACK_KEY}.muscles",
            "measured_by": REFERENCE_MEASURED_BY + " ReferenceMuscleReadback",
            "restore_bit_exact": True,
            "reference_mode": ref["mode"],
            "reference_join": ref["result"],
            "muscles": list(TWIST_MUSCLES),
            "per_muscle": per_muscle,
            "worst_muscle": worst_muscle,
            "derivation": "max |muscle value| over the four arm/forearm twist muscles",
        }
    if ref["mode"] == HR.MODELLED:
        value, detail = bind_twist
        if value is None:
            return None, "modelled reference (= the imported bind), and the bind readback is absent: " + detail
        return value, dict(detail, **{
            "subject": ("Unity twist muscles at the supplied reference skeleton = "
                        "the imported bind (modelled mode)"),
            "reference_mode": ref["mode"],
            "reference_join": ref["result"],
            "why_the_bind": ("in modelled mode the scene at bind IS posed to the "
                             "reference, so the bind readback is the reference readback"),
        })
    return None, ("the supplied reference is " + str(ref["mode"]) + ", a different pose "
                  "from the imported bind, and " + readback["why"]
                  + "; the bind readback (arms." + BIND_TWIST_FACT + ") is the bind's "
                  "twist AGAINST that reference, not twist spent by it, and is not "
                  "substituted")


# --------------------------------------------------------------------
# Filing
# --------------------------------------------------------------------

def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def merge_facts(existing: dict, incoming: dict) -> dict:
    """Deep-merge one level, the way `certify.load_facts` merges sweeps:
    a section's keys are updated, other sections are untouched. Nothing
    is deleted -- an earlier instrument's fact stays with its own
    provenance when this one has nothing to say about it."""
    merged = dict(existing) if isinstance(existing, dict) else {}
    for section, values in incoming.items():
        if isinstance(values, dict):
            current = merged.get(section)
            current = dict(current) if isinstance(current, dict) else {}
            current.update(values)
            merged[section] = current
        else:
            merged[section] = values
    return merged


def write_facts(repo_root, *, avatar_id: str, candidate_sha256: str,
                assemble_report, export_sha256: str, lineage=None,
                artifact="master", manifest=None) -> dict:
    """File the Unity rest facts for ONE candidate, by its sha256.

    Writes `facts.json` in `certify.candidate_evidence_dir(repo_root,
    avatar_id, candidate_sha256, artifact)` -- the directory
    `certify-motion --candidate` reads -- merging into an existing file
    without dropping other sections. Never writes anywhere else.

    `manifest` (a dict, or a path to the lineage manifest JSON) joins the
    report's humanoid_reference against what the lineage DECLARED; without
    it the report is joined against its own recorded mode and the
    provenance says so (`reference_join.declaration_joined: false`).

    WITHDRAWAL. When the report says the Avatar was built from a COMPUTED
    reference, the gated rest facts' subject is that reference; a gated
    fact already in `facts.json` that this filing could not establish (an
    earlier filing's, or a Blender rest-rig reading of the bind) is removed
    and kept, with its value and the reason, under
    `provenance.rigpose.withdrawn` -- never left standing as a reading of a
    reference nobody measured.
    """
    from factory.avatar import certify as certify_mod

    if not _SHA256.match(str(candidate_sha256 or "")):
        raise RigPoseRefused(
            f"a candidate is named by its full sha256; got {candidate_sha256!r}")
    report_path = Path(assemble_report)
    if not report_path.is_file():
        raise RigPoseRefused(f"no assemble report at {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RigPoseRefused(f"{report_path} is not JSON: {exc}") from exc
    report_sha = sha256_file(report_path)

    if manifest is not None and not isinstance(manifest, dict):
        manifest_path = Path(manifest)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RigPoseRefused(f"the manifest {manifest_path} cannot be read: {exc}") from exc
        if not isinstance(manifest, dict):
            raise RigPoseRefused(f"the manifest {manifest_path} is not a JSON object")

    incoming = facts_from_assemble_report(
        report, export_sha256=export_sha256, report_sha256=report_sha,
        manifest=manifest, avatar_id=avatar_id)
    prov = incoming["provenance"]["rigpose"]
    prov["report_path"] = report_path.resolve().as_posix()
    prov["candidate_sha256"] = candidate_sha256
    prov["generation"] = candidate_sha256[:12]
    prov["avatar_id"] = avatar_id
    prov["lineage"] = lineage

    directory = certify_mod.candidate_evidence_dir(
        repo_root, avatar_id, candidate_sha256, artifact)
    # The facts to merge INTO are the CURRENT Unity filing's (verified and
    # bound to this candidate), else a legacy flat file; never a run that
    # no longer verifies. Nothing is written until the new run is closed.
    target = runs_mod.current_unity_file(directory, "facts.json",
                                         candidate_sha256)
    existing = {}
    had_existing = target is not None
    if had_existing:
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise RigPoseRefused(
                f"{target} exists and is not JSON; it is not overwritten: "
                f"{exc}") from exc
        if not isinstance(existing, dict):
            raise RigPoseRefused(f"{target} is not a JSON object; not overwritten")
    withdrawn = {}
    if prov["reference_join"]["mode"] in HR.COMPUTED:
        arms_now = existing.get("arms") if isinstance(existing.get("arms"), dict) else {}
        for fact in GATED_FACTS:
            if fact in arms_now and fact not in incoming["arms"]:
                withdrawn[fact] = {
                    "value": arms_now[fact],
                    "why": ("this report built the Avatar from a "
                            f"{prov['reference_join']['mode']} reference, so the gated "
                            "fact's subject is that reference; this filing could not "
                            "establish it (" + prov["absent"].get(fact, "absent") + "), "
                            "and a value filed earlier -- possibly a reading of the "
                            "imported bind -- is not left standing for it")}
        if withdrawn:
            existing = dict(existing)
            existing["arms"] = {k: v for k, v in arms_now.items() if k not in withdrawn}
    prov["withdrawn"] = withdrawn
    merged = merge_facts(existing, incoming)
    # A FRESH IMMUTABLE RUN, bound to the candidate, the FBX Unity imported
    # and the assemble report it was read from (`runs.file_unity_run`).
    try:
        filed = runs_mod.file_unity_run(
            directory, repo_root, {"facts.json": merged},
            candidate_sha256=candidate_sha256,
            imported_fbx_sha256=export_sha256,
            assemble_report_sha256=report_sha,
            avatar_id=avatar_id, artifact=artifact)
    except runs_mod.RunRefused as exc:
        raise RigPoseRefused(str(exc)) from exc
    return {
        "written": (filed["run_dir"] / "facts.json").resolve().as_posix(),
        "run_id": filed["run_id"],
        "run_dir": filed["run_dir"].resolve().as_posix(),
        "run_manifest_sha256": filed["manifest_sha256"],
        "carried_from": filed["filing"]["carried_from"],
        "merged_into_existing": had_existing,
        "facts": {f"arms.{k}": v for k, v in incoming["arms"].items()},
        "absent": dict(prov["absent"]),
        "withdrawn": {f"arms.{k}": v["value"] for k, v in withdrawn.items()},
        "reference_join": prov["reference_join"]["result"],
        "report_sha256": report_sha,
        "imported_fbx_sha256": export_sha256,
        "candidate_sha256": candidate_sha256,
        "evidence_dir": directory.resolve().as_posix(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m factory.motion.rigpose_facts",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write", help="file the Unity rest facts for one candidate")
    w.add_argument("--assemble-report", required=True)
    w.add_argument("--export-sha", required=True,
                   help="sha256 of the FBX that was exported; must be the one "
                        "the report says Unity imported")
    w.add_argument("--candidate-sha", required=True,
                   help="sha256 of the candidate the facts are filed for")
    w.add_argument("--avatar", required=True,
                   help="the avatar id whose evidence tree receives the facts "
                        "(the manifest's avatar.id, so certify-motion finds them)")
    w.add_argument("--lineage", help="the manifest id, recorded in provenance")
    w.add_argument("--manifest",
                   help="the lineage manifest JSON; joins the report's "
                        "humanoid_reference against what it DECLARED")
    w.add_argument("--artifact", default="master")
    w.add_argument("--repo-root", default=".")
    a = ap.parse_args(argv)
    try:
        result = write_facts(Path(a.repo_root).resolve(), avatar_id=a.avatar,
                             candidate_sha256=a.candidate_sha,
                             assemble_report=a.assemble_report,
                             export_sha256=a.export_sha, lineage=a.lineage,
                             artifact=a.artifact, manifest=a.manifest)
    except RigPoseRefused as exc:
        print(json.dumps({"result": "REFUSED", "why": str(exc)}, indent=2))
        return 2
    gated = [f"arms.{f}" for f in GATED_FACTS]
    result["result"] = ("WRITTEN" if any(g in result["facts"] for g in gated)
                        else "WRITTEN_NO_FACTS")
    print(json.dumps(result, indent=2, sort_keys=True))
    # exit 1 when no GATED fact was filed (bind diagnostics alone do not
    # count): the gates will read UNMEASURED, and the caller should see
    # that here, not later
    return 0 if result["result"] == "WRITTEN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
