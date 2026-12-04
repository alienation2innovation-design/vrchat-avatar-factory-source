"""Z17 -- a candidate that cannot prove what it is does not get built from.

`blender_scripts/authoring/lb_unity/u0_export.py` is the first step on the
road from a `.blend` to a local PC test avatar. It can build a CANDIDATE
instead of the promoted master through `LB_CANDIDATE_MASTER`, and it refuses
unless the candidate proves what it is. The refusal is implemented in
`blender_scripts/authoring/lb_unity/common.py::candidate_master`, and it is
the ONLY component in that chain that stopped on missing evidence. Nothing
here relaxes it.

The gap is upstream. Measured at this lane's base commit:

    builds/_work/lord-beeruz/8.4.0-pc-thumb-flesh/f2-tight.blend   28,280,561 B
    sha256 (measured here, fresh, in full)
        6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1
    stage report beside it                                          ABSENT
    builds/_agents/z12-thumb-flesh/evidence/f2-tight.report.json    output: null
    builds/_agents/z12-thumb-flesh/evidence/f2-tight.record.json    output: null

The producing lane recorded the path it wrote and never hashed what it wrote.
Nobody downstream can supply that hash honestly: a report written by anything
other than the producer is a session vouching for a candidate it did not
produce. So this module moves the discovery to the producer.

It carries four things.

1.  `write_stage_report` -- the producer-side helper. A Blender writer calls
    it on the line after `save_as_mainfile`, from the file it already has
    open. It costs the producer one hash of a file it just wrote.

2.  `verify_candidate` -- the guard. Every violation the export path would
    raise, reported all at once instead of one at a time, and with
    TRUNCATION separated from MISMATCH. `test_the_guard_agrees_with_the_real
    _export_path` drives the REAL `candidate_master()` beside it, case for
    case, so this is a mirror that is checked rather than a copy that drifts.

3.  A census of every module in `blender_scripts/` that writes a `.blend`,
    classified by whether it emits a stage report the export path accepts.
    Measured at base: 6 ACCEPTED, 2 OUTPUT_IS_A_STRING, 1 HASHED_UNDER_
    ANOTHER_KEY, 23 SILENT. The census is pinned by equality: a new writer
    that does not emit fails this test, and a writer that is FIXED also fails
    it, so the list can only be edited downward.

4.  A sweep for truncated digests presented as IDENTITY, and a quarantine
    that can only shrink.

TWO THINGS MEASURED HERE THAT ARE NOT IN ANY BRIEF.

`"output": str(out)` -- which `blender_scripts/authoring/palm/palmshell.py`
and `blender_scripts/authoring/thumb/thumbaxis.py` both write -- does not
produce the export path's authored refusal. `(report.get("output") or {})`
leaves the string intact because a non-empty string is truthy, and `.get`
then raises `AttributeError: 'str' object has no attribute 'get'`. It still
fails closed, which is what matters, but the operator gets a traceback
instead of the sentence that says what is wrong. Recorded, not worked around:
the export path is not this lane's to edit.

And the truncated-hash problem bites the diagnostic itself. The mismatch
message prints `declared[:12]` and `actual[:12]`, so a declaration that is a
16-character PREFIX of the true digest renders as

    PROVENANCE MISMATCH: cand.blend hashes to 09ecb6ebc8bc
    but cand.json declares 09ecb6ebc8bc

-- the same twelve characters on both sides of the word "but". That is
measured, not hypothetical: `test_a_truncated_declaration_is_refused_but_
reads_as_identical` asserts it. It is the strongest argument in the tree for
never using a prefix as identity.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: The component this module mirrors. Read, never edited.
EXPORT_PATH_SOURCE = (REPO_ROOT / "blender_scripts" / "authoring"
                      / "lb_unity" / "common.py")

#: Same chunk size as `common._sha256`, so a large file is streamed and the
#: two implementations cannot differ on how they read.
_CHUNK = 1 << 22


# --------------------------------------------------------------------------
# 1. THE PRODUCER SIDE
# --------------------------------------------------------------------------

def sha256_of(path) -> str:
    """The full 64-character digest. There is no short form of this."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_report_path(blend) -> Path:
    """Where the export path looks: `named.with_suffix(".json")`.

    BESIDE the blend, not in the producing lane's evidence namespace. The
    two z12 evidence files exist and are perfectly good records; they are
    simply not where anything looks, and `builds/_agents/` does not travel
    with the artefact.
    """
    return Path(blend).with_suffix(".json")


def output_record(blend) -> dict:
    """The `output` block, in the shape the export path reads.

    Deliberately the same shape `blender_scripts/authoring/lb_correct/
    common.py::source_record` already produces, minus its
    `is_frozen_original` flag, which is a lb_correct concept. Six modules
    in that family already emit this and their sidecars validate; nothing
    new is being invented here.
    """
    blend = Path(blend)
    return {"path": str(blend),
            "sha256": sha256_of(blend),
            "bytes": blend.stat().st_size}


#: A producer hashes the file seconds after saving it. Anything older is
#: not a producer -- it is a later session writing a report for a candidate
#: it did not make, which is the one move this whole mechanism exists to
#: refuse. Generous by two orders of magnitude on purpose: this is an
#: interlock against a category of action, not a performance budget.
MAX_OUTPUT_AGE_SECONDS = 3600


def write_stage_report(blend, stage: str, extra: dict | None = None) -> Path:
    """Hash what was just written, beside what was just written.

    Call this on the line after `bpy.ops.wm.save_as_mainfile`. It is the
    one thing in this chain that only the producer can do honestly.

    IT REFUSES TO VOUCH FOR A FILE IT DID NOT JUST SEE WRITTEN. Without
    that, this helper is precisely the tool for hand-writing a report for
    `f2-tight.blend` and unblocking Critical Path E with a sanction the
    session minted for itself. The rule against doing that was written
    down in `docs/r14/LEAD-NOTE-THE-CANDIDATE-CANNOT-VOUCH-FOR-ITSELF.md`
    and depended on everyone remembering it. Now it is mechanical.
    """
    import time

    blend = Path(blend)
    if not blend.is_file():
        raise SystemExit(
            f"write_stage_report called for {blend}, which is not on "
            f"disk. A stage report is a hash of a file that exists; "
            f"there is nothing to vouch for.")
    age = time.time() - blend.stat().st_mtime
    if age > MAX_OUTPUT_AGE_SECONDS:
        raise SystemExit(
            f"REFUSED: {blend.name} was last written {age / 3600.0:.1f} "
            f"hours ago. A stage report is the PRODUCER hashing what it "
            f"just saved. Writing one now would vouch for a candidate "
            f"this process did not produce. Re-run the stage that makes "
            f"the file; do not describe a file you found.")
    report = dict(extra or {})
    report["stage"] = stage
    report["output"] = output_record(blend)
    target = stage_report_path(blend)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return target


# --------------------------------------------------------------------------
# 2. THE GUARD
# --------------------------------------------------------------------------

CANDIDATE_ABSENT = "CANDIDATE_ABSENT"
STAGE_REPORT_ABSENT = "STAGE_REPORT_ABSENT"
STAGE_REPORT_UNREADABLE = "STAGE_REPORT_UNREADABLE"
OUTPUT_NOT_AN_OBJECT = "OUTPUT_NOT_AN_OBJECT"
OUTPUT_SHA256_ABSENT = "OUTPUT_SHA256_ABSENT"
OUTPUT_SHA256_TRUNCATED = "OUTPUT_SHA256_TRUNCATED"
OUTPUT_SHA256_MISMATCH = "OUTPUT_SHA256_MISMATCH"

_HEX = re.compile(r"^[0-9a-fA-F]+$")


def verify_candidate(blend) -> list[str]:
    """Every reason this candidate cannot vouch for itself.

    Empty means `candidate_master()` will accept it. Non-empty means it
    will not, and the codes say why -- all of them, rather than the first
    one, because a producer wants to fix the report in one pass.

    STRICTLY NO WIDER THAN THE EXPORT PATH. Every code here corresponds to
    a refusal `candidate_master` already makes; the only addition is that
    `OUTPUT_SHA256_TRUNCATED` is named separately from
    `OUTPUT_SHA256_MISMATCH`, because the export path's own message cannot
    tell an operator which of the two happened.
    """
    blend = Path(blend)
    problems: list[str] = []
    if not blend.is_file():
        return [CANDIDATE_ABSENT]

    report_path = stage_report_path(blend)
    if not report_path.is_file():
        return [STAGE_REPORT_ABSENT]

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [STAGE_REPORT_UNREADABLE]

    output = report.get("output")
    if output is None:
        return [OUTPUT_SHA256_ABSENT]
    if not isinstance(output, dict):
        # The export path raises AttributeError here rather than its
        # authored SystemExit. Fails closed either way; see the module
        # docstring.
        return [OUTPUT_NOT_AN_OBJECT]

    declared = str(output.get("sha256") or "")
    if not declared:
        return [OUTPUT_SHA256_ABSENT]

    actual = sha256_of(blend)
    if declared != actual:
        if (len(declared) < 64 and _HEX.fullmatch(declared)
                and actual.startswith(declared.lower())):
            problems.append(OUTPUT_SHA256_TRUNCATED)
        else:
            problems.append(OUTPUT_SHA256_MISMATCH)
    return problems


def _real_candidate_master():
    """The live `candidate_master`, or a reason it could not be reached.

    Importing the module resolves the current master and hashes it, so an
    ambient tree with a broken `CURRENT-PC-MASTER.json` makes it
    unimportable. That is somebody else's defect and must not be reported
    as this guard failing -- but it must not read as green either, so the
    caller skips with the exact exception text.
    """
    try:
        from blender_scripts.authoring.lb_unity import common
    except BaseException as exc:  # SystemExit included, deliberately
        return None, f"{type(exc).__name__}: {exc}"
    return common, None


# --------------------------------------------------------------------------
# 3. THE PRODUCER CENSUS
# --------------------------------------------------------------------------

ACCEPTED = "ACCEPTED"
OUTPUT_IS_A_STRING = "OUTPUT_IS_A_STRING"
HASHED_UNDER_ANOTHER_KEY = "HASHED_UNDER_ANOTHER_KEY"
SILENT = "SILENT"

#: `BlendWriter.save` is ACCEPTED because it is STRICTLY STRONGER than
#: calling `write_stage_report` by hand: it takes the capacity-1 Blender
#: lease first, then saves, then files the report, and refuses if the
#: lease is not held. Without this alternative the two safety mechanisms
#: fight -- a module that adopts the sanctioned writer hides
#: `write_stage_report` behind it and this census reads the upgrade as a
#: regression to SILENT.
_ACCEPTS = re.compile(
    r"""\[["']output["']\]\s*=\s*[\w.]*source_record\("""
    r"""|["']output["']\s*:\s*\{"""
    r"""|write_stage_report\("""
    r"""|BlendWriter\(|sanctioned_save\(""")
_STRINGY = re.compile(r"""["']output["']\s*:\s*str\(""")
_HASHED_ELSEWHERE = re.compile(r"output\w*_sha256|sha256\w*_output")


def classify_writer(source: str) -> str:
    if _ACCEPTS.search(source):
        return ACCEPTED
    if _STRINGY.search(source):
        return OUTPUT_IS_A_STRING
    if _HASHED_ELSEWHERE.search(source):
        return HASHED_UNDER_ANOTHER_KEY
    return SILENT


def _tracked(pattern: str) -> list[str]:
    """Committed files only, so the census is the same in every worktree."""
    done = subprocess.run(["git", "ls-files", pattern],
                          cwd=REPO_ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise AssertionError(
            f"git ls-files {pattern} exited {done.returncode}: "
            f"{done.stderr.strip()}")
    return sorted(p for p in done.stdout.split() if p)


#: A module is a blend WRITER when it CALLS `save_as_mainfile`, not when
#: it mentions it. The first version of this scan matched the bare name
#: anywhere in the file, and the very first module added to fix the
#: problem -- `blender_scripts/authoring/stage_report.py`, which names
#: the call once in its module docstring while calling nothing -- was
#: counted as one of the writers it exists to repair.
#:
#: Requiring the open parenthesis is crude and it is enough: a call has
#: one, a sentence about a call does not.
_WRITES_A_BLEND = "save_as_mainfile("


def blend_writer_census() -> dict[str, str]:
    census: dict[str, str] = {}
    for rel in _tracked("blender_scripts/*.py"):
        source = (REPO_ROOT / rel).read_text(encoding="utf-8",
                                             errors="replace")
        if _WRITES_A_BLEND not in source:
            continue
        census[rel] = classify_writer(source)
    return census


#: CORRECTED 2026-09-04: this census was built by matching the bare name
#: `save_as_mainfile` anywhere in a file, which counted THREE modules that
#: only mention it in prose -- stage_report.py (the helper written to fix
#: the problem), limb_silhouette_probe.py (whose docstring says it does NOT
#: call it) and skin_classifier.py. The scan now requires the open
#: parenthesis of an actual call. THE HEADLINE FIGURE MOVES: 30 real blend
#: writers, not 32, of which 19 are SILENT and 1 hashes under another key.
#:
#: MEASURED at 75e0ea811ce6e3fc3eb9b20fd188f73052b3ce6c. This is a ratchet,
#: not an allowance: `test_no_blend_writer_starts_or_stops_vouching` asserts
#: EQUALITY, so a new silent writer fails, and a writer that is repaired also
#: fails until its line is deleted here. The list can only get shorter.
#:
#: REPAIRED 2026-09-04: the four R14 writers below moved to ACCEPTED when
#: the Lead applied this lane's proposal. They now call write_stage_report
#: after save_as_mainfile, so a candidate they produce can vouch for
#: itself and u0_export will build from it. 23 of 32 writers were SILENT
#: when this census was taken; the other 19 are untouched and still are.
#: `blender_scripts/authoring/thumbflesh/thumbshell.py` is the module that
#: wrote the current candidate. It is SILENT, and that is the whole blocker.
BLEND_WRITER_CENSUS = {
    # ADDED 2026-10-20 (v5g H4): writers that arrived uncensused; each now calls write_stage_report beside save_as_mainfile (tools/silent_writer_fix.py)
    "blender_scripts/authoring/base_v1_build.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_c3_final.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_c3_geom.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_c3_uv.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_c4_clean.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_c4_rebuild.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_interface_prep.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_refine.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_region_retopo.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_retarget_probe.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_scene.py": ACCEPTED,
    "blender_scripts/authoring/base_v1_torso_package.py": ACCEPTED,
    "blender_scripts/authoring/clothing_ready_package.py": ACCEPTED,
    "blender_scripts/authoring/lordz_belt_ornaments.py": ACCEPTED,
    "blender_scripts/authoring/lordz_body_behind_ring.py": ACCEPTED,
    "blender_scripts/authoring/lordz_body_under_garments.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_assembly.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_construct.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_feasibility_scene.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_fit_envelope.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_placement_choice.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_proto_scene.py": ACCEPTED,
    "blender_scripts/authoring/lordz_cuff_reference_proxy.py": ACCEPTED,
    "blender_scripts/authoring/lordz_garment_materials.py": ACCEPTED,
    "blender_scripts/authoring/lordz_garment_residual_fit.py": ACCEPTED,
    "blender_scripts/authoring/lordz_garment_shells.py": ACCEPTED,
    "blender_scripts/authoring/lordz_garment_tubes.py": ACCEPTED,
    "blender_scripts/authoring/lordz_garment_uv_weights.py": ACCEPTED,
    "blender_scripts/authoring/lordz_join_parts.py": ACCEPTED,
    "blender_scripts/authoring/lordz_resolidify.py": ACCEPTED,
    "blender_scripts/authoring/mv_scene.py": ACCEPTED,
    "blender_scripts/authoring/relay_face_prepare.py": ACCEPTED,
    "blender_scripts/authoring/relay_hand_integrate.py": ACCEPTED,
    "blender_scripts/authoring/relay_rig.py": ACCEPTED,
    "blender_scripts/authoring/relay_scene_assembly.py": ACCEPTED,
    "blender_scripts/authoring/relay_source_import.py": ACCEPTED,
    "blender_scripts/qa/lordz_compose_combined.py": ACCEPTED,
    "blender_scripts/qa/lordz_cuff_placement_overlay.py": ACCEPTED,
    "blender_scripts/qa/lordz_wrist_boundary_overlay.py": ACCEPTED,
    # ADDED 2026-09-30 (arm-v4 lanes): 13 writers that arrived uncensused.
    # Three already vouched (report "output" block); the ten below were SILENT
    # and now call write_stage_report beside save_as_mainfile. Review scenes
    # and synthetic controls are recorded with kind review_scene /
    # synthetic_control and approval NOT_A_CANDIDATE. Nothing added SILENT.
    "blender_scripts/authoring/arm/elbow_crease_subdivide.py": ACCEPTED,
    "blender_scripts/authoring/arm/elbow_fix_build.py": ACCEPTED,
    "blender_scripts/authoring/eyes/eye_rest_fix.py": ACCEPTED,
    "blender_scripts/authoring/arm/hinge_opt1_build.py": ACCEPTED,
    "blender_scripts/authoring/arm/hinge_opt2_build.py": ACCEPTED,
    "blender_scripts/authoring/hand/hr2_roll.py": ACCEPTED,
    "blender_scripts/authoring/hand/hr2_thumbfix.py": ACCEPTED,
    "blender_scripts/authoring/hand/hr2_weights.py": ACCEPTED,
    "blender_scripts/authoring/hand/hr_weights.py": ACCEPTED,
    "blender_scripts/authoring/hand/th3_reseat.py": ACCEPTED,
    # ADDED 2026-09-30: the hand-geometry candidate library (geom3_a/b/c call it to save; it writes the stage report)
    "blender_scripts/authoring/hand/geom3_lib.py": ACCEPTED,
    "blender_scripts/authoring/hand/webbing_control.py": ACCEPTED,
    "blender_scripts/qa/review_pair_checkpoint.py": ACCEPTED,
    "blender_scripts/qa/review_pair_checkpoint_v2.py": ACCEPTED,
    # ADDED 2026-09-25 with the Lord Z project package
    # (avatar-projects/lord-z/PROJECT.json). The SILENT wrist/cuff writers
    # below are REFUSED or never registered there, so the launch gate will not
    # schedule them; they stay SILENT here as history, not as an allowance.
    # cuff_source_pilot is the one schedulable writer and vouches for its
    # output. hand_integration already calls write_stage_report.
    "blender_scripts/authoring/lord_z/hand_integration.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/cuff_source_pilot.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/meshy_cuff_transfer.py": SILENT,
    "blender_scripts/authoring/lord_z/wrist_clay_silhouette.py": SILENT,
    "blender_scripts/authoring/lord_z/wrist_corrected_candidate.py": SILENT,
    "blender_scripts/authoring/lord_z/wrist_cuff_rebuild.py": SILENT,
    "blender_scripts/authoring/lord_z/wrist_geometry_diagnostic.py": SILENT,
    "blender_scripts/authoring/lord_z/wrist_material_diagnostic.py": SILENT,
    "blender_scripts/authoring/lord_z/wrist_separate_cuff.py": SILENT,
    "blender_scripts/authoring/beeruz_prerig_audit.py": SILENT,
    # ADDED 2026-09-08 when the Lead integrated z28, z29, z30 and z37.
    # A merge can enlarge this census, and three of these four arrived
    # already vouching. The fourth did not: `handform.py` was SILENT,
    # and the ratchet's rule is that a new silent writer is REPAIRED
    # rather than admitted -- so it now calls `write_stage_report`
    # after `save_as_mainfile`, like its siblings, and is listed
    # ACCEPTED. Nothing was added here in the SILENT state.
    "blender_scripts/authoring/hand/handcollar.py": ACCEPTED,
    "blender_scripts/authoring/hand/handform.py": ACCEPTED,
    "blender_scripts/authoring/hand/handshell.py": ACCEPTED,
    "blender_scripts/authoring/hand/handweb.py": ACCEPTED,
    "blender_scripts/authoring/hand/handweight.py": ACCEPTED,
    "blender_scripts/authoring/lb_correct/c12_arm_structure.py": ACCEPTED,
    "blender_scripts/authoring/lb_correct/c13_arm_length.py": ACCEPTED,
    "blender_scripts/authoring/lb_correct/c15_hand_opposition.py": ACCEPTED,
    "blender_scripts/authoring/lb_correct/c16_arm_silhouette.py": ACCEPTED,
    # c24_arm_elbow_form.py LEFT THIS CENSUS ENTIRELY on 2026-09-05.
    # It no longer calls save_as_mainfile( at all: it goes through
    # factory.supervisor.blendwriter.BlendWriter, which takes the
    # capacity-1 lease, saves, and files the stage report -- or
    # refuses. A module that stops writing blends directly stops
    # being a blend writer, which is the point of the ratchet.
    "blender_scripts/authoring/lb_correct/c19_thumb_solver.py": ACCEPTED,
    "blender_scripts/authoring/lb_correct/c1_tpose.py": SILENT,
    "blender_scripts/authoring/lb_correct/c5_hand_repair.py": SILENT,
    "blender_scripts/authoring/lb_correct/c7_eye_rest.py": SILENT,
    "blender_scripts/authoring/lb_correct/c8_reach.py": SILENT,
    "blender_scripts/authoring/lb_face/common.py": SILENT,
    "blender_scripts/authoring/lb_quest/q1_reduce.py": SILENT,
    "blender_scripts/authoring/lb_quest/q2_merge.py": SILENT,
    "blender_scripts/authoring/lb_quest/q3_textures.py": SILENT,
    "blender_scripts/authoring/lb_quest/q6_good.py": SILENT,
    "blender_scripts/authoring/lb_retopo/common.py": SILENT,
    "blender_scripts/authoring/lb_rig/common.py": SILENT,
    "blender_scripts/authoring/limb/limbjob.py": HASHED_UNDER_ANOTHER_KEY,
    # ADDED 2026-09-28 with replay-r1-assembly (Gary's c1-c4). Each arrived
    # ACCEPTED: `write_stage_report` runs beside `save_as_mainfile`, and each
    # asserts an inherited transaction (launched only by the family's leased
    # stage runner). rest_form_restore (palm restore, 2026-09-27) also
    # vouches and was never recorded.
    "blender_scripts/authoring/limb/garment_component.py": ACCEPTED,
    "blender_scripts/authoring/limb/hidden_skin.py": ACCEPTED,
    "blender_scripts/authoring/limb/garment_bind.py": ACCEPTED,
    "blender_scripts/authoring/limb/joint_relocate.py": ACCEPTED,
    "blender_scripts/authoring/limb/rest_form_restore.py": ACCEPTED,
    # ADDED 2026-09-29 with the runtime twist helpers (factory/limbs/twist.py).
    # ACCEPTED: write_stage_report beside save_as_mainfile; asserts an
    # inherited transaction.
    "blender_scripts/authoring/limb/twist_helpers.py": ACCEPTED,
    # RECORDED 2026-09-28, not repaired: committed SILENT on 2026-09-26
    # (ec4f2c23) without a census line, so this test was already red. It
    # saves diagnostic/material-only blends and emits no stage report.
    "blender_scripts/authoring/lord_z/cuff_target_diagnostic.py": SILENT,
    # ADDED 2026-09-11 with the Lord Z source importer. It arrived
    # ACCEPTED: `write_stage_report` runs beside `save_as_mainfile`, and
    # the module is reached only through the closed dispatcher inside
    # the launcher's held lease (tests/unit/supervisor/
    # test_lord_z_blender_writer.py). Nothing was added SILENT.
    "blender_scripts/authoring/lord_z/import_sources.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hands_digits.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/torso_back_pelvis.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/neck_shoulders.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/upper_arms_elbows.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/forearms_wrists.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/thighs_knees.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/lower_legs_ankles_feet.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/tail.py": ACCEPTED,
    # ADDED 2026-09-21 (D13): the medallion field writer, leased by its own
    # direct assert_inherited_transaction import; it writes a stage report.
    "blender_scripts/authoring/lord_z/medallion_field.py": ACCEPTED,
    # ADDED 2026-10-01: the face finish stage (mouth-bag oral material; eyelid closure). Experimental / NOT_APPROVED: it saves one fresh candidate after a freeze proof,
    # reopens it, and `write_stage_report` hashes the file beside it (candidate.json). Never SILENT.
    "blender_scripts/authoring/face_finish/stage.py": ACCEPTED,
    # ADDED 2026-10-01: the face REVIEW checkpoint producer. It writes a review-only blend (NOT a candidate: kind FACE_REVIEW_CHECKPOINT_NOT_A_CANDIDATE) and a sidecar whose
    # `output` block binds the file hash for open_interactive's check; it is never exported/built/promoted. Not SILENT.
    "blender_scripts/qa/face_checkpoint.py": ACCEPTED,
    # ADDED 2026-09-22 (D15): the autonomous pendant untangle; leased by its own import; writes a stage report.
    "blender_scripts/authoring/lord_z/pendant_untangle.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/pendant_reconstruct.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/rig_bind.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/rig_correct_hands.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/rig_correct_body.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hand_sculpt.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hand_correctives.py": ACCEPTED,
    # ADDED 2026-09-13 with the expedited Lord Z digit weighting.
    # It arrived ACCEPTED and was never here in the SILENT state:
    # `write_stage_report` runs immediately after
    # `save_as_mainfile`, on the file that call just wrote. The
    # ratchet is not widened by it. Six SILENT writers are missing
    # from this census entirely, every one of them predating this
    # entry; they are a standing red this line neither hides nor
    # inherits.
    "blender_scripts/authoring/lord_z_digit_weight_smooth.py": ACCEPTED,
    # ADDED 2026-09-13 with the hand texture binding stage, which
    # gives the hand's baked normal map a filepath so the FBX
    # exporter can see it at all. It arrived ACCEPTED on the same
    # terms as the two below: `write_stage_report` runs immediately
    # after `save_as_mainfile`, on the file that call just wrote.
    "blender_scripts/authoring/lord_z_hand_texture_bind.py": ACCEPTED,
    # ADDED 2026-09-13 with the same campaign, on the same terms. Both
    # call `write_stage_report` immediately after `save_as_mainfile`, on
    # the file that call just wrote, so neither arrives SILENT and the
    # ratchet is not widened by either.
    "blender_scripts/authoring/lord_z_weight_region_repair.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_wrist_seam_blend.py": ACCEPTED,
    "blender_scripts/authoring/motion/basis_repair.py": ACCEPTED,
    "blender_scripts/authoring/motion/clavicle_weights.py": SILENT,
    "blender_scripts/authoring/motion/rescued/s3_armvolume.py": SILENT,
    "blender_scripts/authoring/motion/rescued/s4_hand_bones.py": SILENT,
    "blender_scripts/authoring/motion/rescued/s5_digitshell.py": SILENT,
    "blender_scripts/authoring/motion/shoulder_candidates.py": SILENT,
    "blender_scripts/authoring/palm/palmshell.py": ACCEPTED,
    "blender_scripts/authoring/qa_deform.py": SILENT,
    "blender_scripts/authoring/thumb/thumbaxis.py": ACCEPTED,
    "blender_scripts/authoring/thumbflesh/thumbshell.py": ACCEPTED,
    "blender_scripts/entry.py": SILENT,
    # RECONCILED 2026-09-22 at 6a9fce9d. The live scan reported 39
    # writers this census had never recorded. 25 of them arrived
    # ACCEPTED on the ratchet's own terms -- each calls
    # `stage_report.write_stage_report` on the line after
    # `save_as_mainfile`, on the file that call just wrote (verified by
    # reading every call site, not by the regex alone). 14 were SILENT.
    # 13 of those 14 were REPAIRED in the same commit, not admitted: each
    # now hashes what it saved, beside what it saved. The 14th,
    # `connector/assemble_region.py`, is recorded as the SILENT writer
    # its committed code is; it could not be edited in this lane (the
    # main checkout holds an uncommitted change to it) and the ratchet
    # rule is that its line goes away when it is repaired, not before.
    #
    # -- the 25 that arrived vouching --
    "blender_scripts/authoring/lord_z/fast_preview.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hybrid_clean.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hybrid_feature.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hybrid_replace.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/hybrid_retopo.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/interactive_handoff.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/local_repair.py": ACCEPTED,
    "blender_scripts/authoring/lord_z/micro_patch.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_assemble.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_bake.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_correctives.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_deformation.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_extract.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_joint_correction.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_region_cut.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_retopo.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_texture_rebind.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_arm_topology.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_budget_reclaim.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_cuff_placement.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_deltoid_weights.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_garment_rims.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_hand_weight_scope.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_shoulder_joint_correction.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_wrist_texture_repair.py": ACCEPTED,
    # -- the 13 SILENT writers repaired 2026-09-22 --
    "blender_scripts/authoring/connector/extract_connector.py": ACCEPTED,
    "blender_scripts/authoring/hand/h1_wrist_adapter.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_digit_rig.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_hand_bake.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_hand_retopo.py": ACCEPTED,
    "blender_scripts/authoring/lord_z_wrist_correction.py": ACCEPTED,
    "blender_scripts/authoring/preserve_assemble_stage.py": ACCEPTED,
    "blender_scripts/qa/forearm_garment_build.py": ACCEPTED,
    "blender_scripts/qa/forearm_simple_assembly.py": ACCEPTED,
    "blender_scripts/qa/forearm_skin_atlas.py": ACCEPTED,
    "blender_scripts/qa/forearm_skin_collar.py": ACCEPTED,
    "blender_scripts/qa/forearm_skin_micropatch.py": ACCEPTED,
    "blender_scripts/qa/forearm_skin_rebuild.py": ACCEPTED,
    # -- Replay R1 hand stages (2026-09-26); they reported their outputs in
    # their own JSON and were SILENT until they called write_stage_report --
    "blender_scripts/authoring/hand/hand_attach.py": ACCEPTED,
    "blender_scripts/authoring/hand/hand_rest_form.py": ACCEPTED,
    "blender_scripts/authoring/hand/prune_material_slots.py": ACCEPTED,
    # -- Replay R1 corrections (2026-09-26/27); committed without an entry here
    # until the junction finish found them missing --
    "blender_scripts/authoring/arm/elbow_weight_smooth.py": ACCEPTED,
    "blender_scripts/authoring/hand/hand_colour_match.py": ACCEPTED,
    "blender_scripts/authoring/hand/hand_sliver_flip.py": ACCEPTED,
    "blender_scripts/authoring/hand/hand_junction_texture.py": ACCEPTED,
    "blender_scripts/authoring/hand/hand_skin_match.py": ACCEPTED,
    "blender_scripts/authoring/arm/elbow_weight_resplit.py": ACCEPTED,
    "blender_scripts/authoring/arm/joint_weight_resplit.py": ACCEPTED,
    "blender_scripts/qa/source_frame_scenes.py": ACCEPTED,
    # -- arm-v4 chain/elbow relocation writers and checkpoints (2026-09-29);
    # committed without an entry here. Each was READ, not classified by the
    # regex alone: every one calls write_stage_report immediately after its
    # save_as_mainfile, on the same path it saved. None arrived SILENT, so
    # the ratchet is not widened by them. --
    "blender_scripts/authoring/limb/arm_chain_relocate.py": ACCEPTED,
    "blender_scripts/authoring/limb/elbow_relocate.py": ACCEPTED,
    "blender_scripts/qa/arm_chain_shoulder_checkpoint.py": ACCEPTED,
    "blender_scripts/qa/elbow_landmark_checkpoint.py": ACCEPTED,
    "blender_scripts/qa/interactive_checkpoint.py": ACCEPTED,
    # -- the one SILENT writer this lane could not edit --
    "blender_scripts/authoring/connector/assemble_region.py": SILENT,
}

#: The R14 limb/hand families. These are the writers the next candidate will
#: come from, and the ones the proposal in
#: `docs/r14/ZYVRAX-CANDIDATE-PROVENANCE.md` repairs.
R14_WRITERS = (
    "blender_scripts/authoring/thumbflesh/thumbshell.py",
    "blender_scripts/authoring/palm/palmshell.py",
    "blender_scripts/authoring/thumb/thumbaxis.py",
    "blender_scripts/authoring/hand/handshell.py",
)


# --------------------------------------------------------------------------
# 4. TRUNCATED DIGESTS PRESENTED AS IDENTITY
# --------------------------------------------------------------------------

#: A digest's width is a property of its ALGORITHM, and the algorithm is
#: named by the key. This is the whole reason a naive "shorter than 64 is
#: truncated" rule is wrong here: it reports every one of the 195
#: `agents/tasks/*.json` `base_sha` fields, and a 40-character git object
#: name is not a truncated sha256, it is a complete SHA-1.
FULL_WIDTH = {"sha256": 64, "sha1": 40, "md5": 32, "git": 40}

#: Widths that some named algorithm produces in full. Used only where the
#: key does not declare an algorithm at all.
CANONICAL_WIDTHS = frozenset({64, 40, 32})

#: A key that says, in its own name, that the value is an abbreviation.
_DISPLAY_MARKER = re.compile(r"(_short|_prefix|_abbrev|_display|_label)$"
                             r"|^short_|_short_", re.I)
#: The algorithm names have to come OUT of the key before a trailing number
#: can mean anything. `candidate_sha256` ends in the digits `256`, and a
#: naive "ends with a number" rule read that as a key announcing a
#: 256-character width and classified the two real hits in this tree as
#: harmless labels. Measured: it turned the whole sweep green.
_ALGORITHM_IN_KEY = re.compile(r"sha256|sha-256|sha1|sha-1|md5", re.I)
_DIGEST_KEY = re.compile(r"sha256|sha1|md5|digest|checksum|_sha$|^sha$",
                         re.I)
_GIT_KEY = re.compile(r"(^|_)(sha|commit)$|^git_sha$|^merge_sha$"
                      r"|^head_sha$|^base_sha$", re.I)
_FULL_TOKEN = re.compile(r"\b[0-9a-fA-F]{32,64}\b")

IDENTITY = "IDENTITY"
LABEL = "LABEL"


def _announces_its_own_width(key: str, value: str) -> bool:
    """`params_digest8` holding eight characters is a label, not identity.

    The key has to say the width, and the width has to be right. Anything
    less is a key that merely happens to end in a digit.
    """
    if _DISPLAY_MARKER.search(key):
        return True
    stem = _ALGORITHM_IN_KEY.sub("", key)
    trailing = re.search(r"(\d+)$", stem)
    return bool(trailing) and int(trailing.group(1)) == len(value)


def _declared_width(key: str) -> int | None:
    low = key.lower()
    if "sha256" in low:
        return FULL_WIDTH["sha256"]
    if "md5" in low:
        return FULL_WIDTH["md5"]
    if "sha1" in low:
        return FULL_WIDTH["sha1"]
    if _GIT_KEY.search(low):
        return FULL_WIDTH["git"]
    return None


def digest_findings(rel_paths: list[str] | None = None) -> list[dict]:
    """Every short digest-valued field in committed JSON, classified.

    A hit is LABEL when the same document also carries a full-width digest
    that this value is a prefix of -- a display convenience beside its own
    truth -- or when the key announces its own width. Otherwise it is
    IDENTITY: the only record of what the thing is, in a form that cannot
    be compared with a fresh hash.

    SCOPE IS DELIBERATE. Committed JSON only, and only string values under
    a digest-named key. Prose was swept separately by hand and is NOT
    gated: 25 short hex tokens sit next to the word "sha256" in `docs/**`,
    and every one of them is a display label -- this repo's own build
    directories are named `<UTC-ts>-<hash8>`, so an eight-character hash
    in a sentence is the house convention, not an identity claim. A gate
    that fired on those would be noise, and noise is how a gate stops
    being read.
    """
    findings: list[dict] = []
    for rel in (rel_paths if rel_paths is not None
                else _tracked("*.json")):
        path = REPO_ROOT / rel
        try:
            text = path.read_text(encoding="utf-8")
            document = json.loads(text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        fulls = {t.lower() for t in _FULL_TOKEN.findall(text)}

        def walk(node, pointer: str) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    here = f"{pointer}/{key}"
                    if (isinstance(value, str)
                            and _DIGEST_KEY.search(key)
                            and _HEX.fullmatch(value)):
                        width = _declared_width(key)
                        # a git-named key (`base_sha`) holding 64 hex is a COMPLETE
                        # sha256 (the carrier-control ledgers bind a GLB that way),
                        # never a truncated SHA-1: 64 is a full width, so only a
                        # width no algorithm produces is short here
                        if width == FULL_WIDTH["git"] and len(value) == 64:
                            width = None
                        short = (len(value) != width if width
                                 else len(value) not in CANONICAL_WIDTHS)
                        if short:
                            low = value.lower()
                            beside = any(full.startswith(low)
                                         for full in fulls
                                         if full != low)
                            kind = (
                                LABEL
                                if beside or _announces_its_own_width(
                                    key, value)
                                else IDENTITY)
                            findings.append({
                                "file": rel, "pointer": here,
                                "key": key, "value": value,
                                "length": len(value),
                                "declared_full_width": width,
                                "classification": kind})
                    walk(value, here)
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, f"{pointer}/{index}")

        walk(document, "")
    return findings


#: MEASURED at the base commit, over all 476 committed JSON files. Two hits,
#: both in one file, both IDENTITY. A ratchet, asserted by equality: nothing
#: new may appear and nothing here may linger once it is repaired.
#:
#: THE BRIEF FOR THIS LANE IS WRONG ABOUT THE SECOND FILE. It states that
#: `tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json` also
#: carries `candidate_sha256: "6071c3ee54837bc4"`. It does not. That file
#: carries `provenance.source_blend_sha256` with the COMPLETE 64-character
#: digest and needs no repair. So does
#: `contracts/hand-reference/thumb-axis-seed.json`. The truncation is in one
#: file, twice.
#: EMPTIED 2026-09-04 when the Lead applied this lane's proposal. Both
#: entries were `6071c3ee54837bc4` -- sixteen characters standing as the
#: identity of `f2-tight.blend` -- and both now carry the full digest,
#: with the prefix beside it as a label rather than instead of it.
#:
#: The dict stays, empty, rather than being deleted with its test. An
#: empty quarantine asserts that NO truncated digest is used as identity
#: anywhere in the tree; deleting it would assert nothing at all, and the
#: next one would arrive unremarked.
TRUNCATED_IDENTITY_QUARANTINE = {}

#: The full digest of the candidate those two fields identify, measured on
#: the live file by this lane. 28,280,561 bytes.
F2_TIGHT_FULL_SHA256 = (
    "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")


# --------------------------------------------------------------------------
# FIXTURES
# --------------------------------------------------------------------------

@pytest.fixture()
def candidate(tmp_path: Path) -> Path:
    blend = tmp_path / "cand.blend"
    blend.write_bytes(b"not really a blend, but it hashes like one" * 64)
    return blend


def _write_report(blend: Path, payload) -> None:
    with open(stage_report_path(blend), "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(json.dumps(payload, indent=1, sort_keys=True) + "\n")


# --------------------------------------------------------------------------
# THE GUARD, DRIVEN TO FAILURE
# --------------------------------------------------------------------------

def test_the_producer_helper_writes_a_report_the_guard_accepts(candidate):
    """The whole point: one call, on the line after the save."""
    written = write_stage_report(candidate, stage="z17-demonstration",
                                 extra={"subject": "synthetic"})
    assert written == stage_report_path(candidate)
    assert verify_candidate(candidate) == []

    report = json.loads(written.read_text(encoding="utf-8"))
    assert report["output"]["sha256"] == sha256_of(candidate)
    assert len(report["output"]["sha256"]) == 64
    assert report["output"]["bytes"] == candidate.stat().st_size
    assert report["stage"] == "z17-demonstration"
    assert report["subject"] == "synthetic"


def test_a_candidate_with_no_stage_report_beside_it_is_refused(candidate):
    """f2-tight.blend, exactly. This is the measured blocker."""
    assert not stage_report_path(candidate).exists()
    assert verify_candidate(candidate) == [STAGE_REPORT_ABSENT]


def test_a_candidate_that_is_not_on_disk_is_refused(tmp_path):
    assert verify_candidate(tmp_path / "gone.blend") == [CANDIDATE_ABSENT]


def test_a_report_that_is_not_json_is_refused(candidate):
    stage_report_path(candidate).write_text("{oh dear", encoding="utf-8")
    assert verify_candidate(candidate) == [STAGE_REPORT_UNREADABLE]


def test_a_report_that_records_the_path_but_not_the_hash_is_refused(
        candidate):
    """The z12 evidence shape: `out` recorded, `output` null.

    This is not a hypothetical. `builds/_agents/z12-thumb-flesh/evidence/
    f2-tight.report.json` has 27 keys, one of which is `out`, and no
    `output` at all.
    """
    _write_report(candidate, {"out": str(candidate), "subject": "p1"})
    assert verify_candidate(candidate) == [OUTPUT_SHA256_ABSENT]


def test_output_as_a_bare_string_is_refused(candidate):
    """What palmshell.py and thumbaxis.py write today.

    The guard names it. The export path raises AttributeError on it --
    asserted in `test_the_guard_agrees_with_the_real_export_path`.
    """
    _write_report(candidate, {"output": str(candidate)})
    assert verify_candidate(candidate) == [OUTPUT_NOT_AN_OBJECT]


def test_an_empty_declared_hash_is_refused(candidate):
    _write_report(candidate, {"output": {"path": str(candidate),
                                         "sha256": ""}})
    assert verify_candidate(candidate) == [OUTPUT_SHA256_ABSENT]


def test_a_hash_of_a_different_file_is_refused(candidate):
    _write_report(candidate, {"output": {"sha256": "0" * 64}})
    assert verify_candidate(candidate) == [OUTPUT_SHA256_MISMATCH]


def test_a_truncated_declaration_is_refused_and_named_as_truncation(
        candidate):
    """Sixteen correct characters is still not identity.

    Separating this from MISMATCH is the guard's one addition over the
    export path, and the next test says why it is needed.
    """
    full = sha256_of(candidate)
    _write_report(candidate, {"output": {"sha256": full[:16]}})
    assert verify_candidate(candidate) == [OUTPUT_SHA256_TRUNCATED]


def test_the_stage_report_helper_refuses_to_vouch_for_a_missing_file(
        tmp_path):
    """A hash of nothing is the one thing this must never mint."""
    with pytest.raises(SystemExit) as caught:
        write_stage_report(tmp_path / "never-written.blend", stage="x")
    assert "nothing to vouch for" in str(caught.value)


def test_the_helper_refuses_to_vouch_for_a_file_it_did_not_just_write(
        candidate):
    """The rule that was policy becomes an interlock.

    This helper is exactly the tool for hand-writing a stage report for
    `f2-tight.blend` and declaring Critical Path E unblocked. That move is
    a session minting its own sanction, and the whole candidate mechanism
    exists to refuse it. Now the helper refuses it too, rather than a
    document asking people not to.
    """
    stale = MAX_OUTPUT_AGE_SECONDS + 600
    os.utime(candidate, (candidate.stat().st_atime,
                         candidate.stat().st_mtime - stale))
    with pytest.raises(SystemExit) as caught:
        write_stage_report(candidate, stage="minting-my-own-sanction")
    message = str(caught.value)
    assert "did not produce" in message
    assert not stage_report_path(candidate).exists()


def test_the_current_candidate_cannot_be_rescued_by_this_helper():
    """Named outright: f2-tight.blend is not recoverable from here.

    It was written on 2026-09-04 and nothing in this lane produced it.
    The helper refuses, and that refusal is the correct outcome -- the
    road is built for the NEXT candidate.
    """
    blend = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
             / "8.4.0-pc-thumb-flesh" / "f2-tight.blend")
    if not blend.is_file():
        pytest.skip("UNMEASURED: builds/ is not in this checkout")
    with pytest.raises(SystemExit) as caught:
        write_stage_report(blend, stage="f2-tight")
    assert "did not produce" in str(caught.value)
    assert not stage_report_path(blend).exists()


# --------------------------------------------------------------------------
# THE MIRROR IS CHECKED AGAINST THE REAL COMPONENT
# --------------------------------------------------------------------------

def _drive_real(common, blend: Path):
    """Run the real `candidate_master()` and say how it ended."""
    previous = os.environ.get(common.CANDIDATE_ENV)
    os.environ[common.CANDIDATE_ENV] = str(blend)
    try:
        common.candidate_master()
        return "ACCEPTED", ""
    except SystemExit as exc:
        return "SystemExit", str(exc)
    except Exception as exc:                       # noqa: BLE001
        return type(exc).__name__, str(exc)
    finally:
        if previous is None:
            os.environ.pop(common.CANDIDATE_ENV, None)
        else:
            os.environ[common.CANDIDATE_ENV] = previous


def test_the_guard_agrees_with_the_real_export_path(candidate):
    """Case for case, refusal for refusal, against the live component.

    This is what makes `verify_candidate` a mirror rather than a copy. If
    `candidate_master` ever accepts something this guard refuses -- or the
    reverse -- this fails, and the guard is the side that is wrong.
    """
    common, why = _real_candidate_master()
    if common is None:
        pytest.skip(f"lb_unity.common could not be imported here: {why}")

    full = sha256_of(candidate)
    cases = [
        ("no stage report", None),
        ("output null", {"out": str(candidate)}),
        ("output empty", {"output": {"sha256": ""}}),
        ("hash of another file", {"output": {"sha256": "0" * 64}}),
        ("truncated to 16", {"output": {"sha256": full[:16]}}),
        ("full and correct", {"output": {"sha256": full},
                              "stage": "z17"}),
    ]
    for label, payload in cases:
        report = stage_report_path(candidate)
        if payload is None:
            report.unlink(missing_ok=True)
        else:
            _write_report(candidate, payload)
        mine = verify_candidate(candidate)
        outcome, _message = _drive_real(common, candidate)
        if mine:
            assert outcome != "ACCEPTED", (
                f"{label}: the guard refuses {mine} but the export path "
                f"built from it. The guard may never be STRICTER than the "
                f"component it mirrors without that being deliberate.")
        else:
            assert outcome == "ACCEPTED", (
                f"{label}: the guard accepts but the export path refused "
                f"with {outcome}. The guard is the side that is wrong.")


def test_output_as_a_bare_string_crashes_the_real_export_path(candidate):
    """Measured, and recorded rather than worked around.

    `(report.get("output") or {}).get("sha256")` leaves a non-empty string
    intact, so `.get` lands on `str`. The refusal is correct -- it fails
    closed -- but the operator gets a traceback instead of the sentence the
    module took the trouble to write. Two R14 producers emit exactly this.
    Fixing it means editing the export path, which this lane does not own.
    """
    common, why = _real_candidate_master()
    if common is None:
        pytest.skip(f"lb_unity.common could not be imported here: {why}")
    _write_report(candidate, {"output": str(candidate)})
    outcome, message = _drive_real(common, candidate)
    assert outcome == "AttributeError", outcome
    assert "'str' object has no attribute 'get'" in message
    assert verify_candidate(candidate) == [OUTPUT_NOT_AN_OBJECT]


def test_a_truncated_declaration_reads_as_identical_in_the_refusal(
        candidate):
    """The strongest argument in this tree against prefix-as-identity.

    The mismatch message prints twelve characters of each side. A
    declaration that is a sixteen-character PREFIX of the true digest
    therefore prints the SAME twelve characters on both sides of the word
    "but", and the operator is told that a thing does not equal itself.
    """
    common, why = _real_candidate_master()
    if common is None:
        pytest.skip(f"lb_unity.common could not be imported here: {why}")
    full = sha256_of(candidate)
    _write_report(candidate, {"output": {"sha256": full[:16]}})
    outcome, message = _drive_real(common, candidate)
    assert outcome == "SystemExit"
    assert "PROVENANCE MISMATCH" in message
    assert f"hashes to {full[:12]}" in message
    assert f"declares {full[:12]}" in message


def test_the_export_path_still_says_what_this_guard_mirrors():
    """Contract drift. If the export path is rewritten, this must be read.

    Text, not a digest: a whole-file digest of a live module fails on a
    typo fix and teaches everyone to re-bless it. These five clauses ARE
    the contract.
    """
    source = EXPORT_PATH_SOURCE.read_text(encoding="utf-8")
    for clause in (
            'CANDIDATE_ENV = "LB_CANDIDATE_MASTER"',
            'report_path = named.with_suffix(".json")',
            '(report.get("output") or {}).get("sha256")',
            "actual = _sha256(named)",
            "if declared != actual:"):
        assert clause in source, (
            f"{EXPORT_PATH_SOURCE.name} no longer contains {clause!r}. "
            f"The stage-report contract moved; re-read it and update "
            f"verify_candidate, which mirrors it.")


# --------------------------------------------------------------------------
# THE CENSUS RATCHET
# --------------------------------------------------------------------------

def test_no_blend_writer_starts_or_stops_vouching():
    """Equality, both directions, on purpose.

    A new writer that does not emit a stage report fails this. A writer
    that is REPAIRED also fails this, until its line is deleted from
    `BLEND_WRITER_CENSUS`. That is the point: a quarantine that is allowed
    to keep entries it no longer needs stops being read.
    """
    measured = blend_writer_census()
    assert measured == BLEND_WRITER_CENSUS, {
        "newly_silent": {k: v for k, v in measured.items()
                         if BLEND_WRITER_CENSUS.get(k) != v},
        "recorded_but_changed_or_gone": {
            k: v for k, v in BLEND_WRITER_CENSUS.items()
            if measured.get(k) != v},
        "what_to_do": ("a repaired writer must be deleted from "
                       "BLEND_WRITER_CENSUS; a new silent writer must "
                       "call write_stage_report after save_as_mainfile"),
    }


def test_every_recorded_writer_is_still_a_file():
    """A census that names deleted modules is a census nobody has run."""
    missing = [rel for rel in BLEND_WRITER_CENSUS
               if not (REPO_ROOT / rel).is_file()]
    assert missing == []


def test_the_module_that_wrote_the_current_candidate_now_vouches():
    """REPAIRED 2026-09-04, and the test said so out loud.

    It was written asserting `SILENT` -- "thumbshell.py wrote
    f2-tight.blend and hashed nothing" -- and pinned so that the day it
    was repaired it would fail rather than let the fix land unremarked.
    The Lead applied this lane's proposal and it failed, exactly there.

    **The current candidate is still not rescued.** `f2-tight.blend` was
    written BEFORE the repair, so no stage report sits beside it and
    `u0_export` still refuses it. What changed is that the NEXT candidate
    these four modules write can vouch for itself.
    """
    assert (BLEND_WRITER_CENSUS[
        "blender_scripts/authoring/thumbflesh/thumbshell.py"] == ACCEPTED)
    assert all(BLEND_WRITER_CENSUS[rel] == ACCEPTED for rel in R14_WRITERS)

    # The repair is in the source, not only in this census.
    src = (REPO_ROOT / "blender_scripts" / "authoring" / "thumbflesh"
           / "thumbshell.py").read_text(encoding="utf-8")
    assert "write_stage_report" in src

    # And it did not rescue the file already on disk.
    candidate = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
                 / "8.4.0-pc-thumb-flesh" / "f2-tight.blend")
    if candidate.exists():
        assert not candidate.with_suffix(".json").exists(), (
            "f2-tight.blend has gained a stage report. If a writer "
            "regenerated it, say so; if one was hand-written, that is a "
            "session vouching for a candidate it did not produce")


def test_the_classifier_recognises_each_shape():
    """Drive the census classifier itself, so it is not a rubber stamp."""
    assert classify_writer(
        'bpy.ops.wm.save_as_mainfile(f)\nreport["output"] = '
        'common.source_record(out)') == ACCEPTED
    assert classify_writer(
        'save_as_mainfile\nwrite_stage_report(out, stage="s")') == ACCEPTED
    assert classify_writer(
        'save_as_mainfile\nrec = {"output": str(out)}') == OUTPUT_IS_A_STRING
    assert classify_writer(
        'save_as_mainfile\nd = {"output_blend_sha256": _sha256(o)}'
    ) == HASHED_UNDER_ANOTHER_KEY
    assert classify_writer(
        'save_as_mainfile\nreport["out"] = str(out)') == SILENT


# --------------------------------------------------------------------------
# THE TRUNCATED-DIGEST RATCHET
# --------------------------------------------------------------------------

def test_no_new_truncated_digest_is_used_as_identity():
    """The sweep, over every committed JSON file. Equality again."""
    measured = {(f["file"], f["pointer"]): f["value"]
                for f in digest_findings()
                if f["classification"] == IDENTITY}
    assert measured == TRUNCATED_IDENTITY_QUARANTINE, {
        "new": {k: v for k, v in measured.items()
                if TRUNCATED_IDENTITY_QUARANTINE.get(k) != v},
        "repaired_but_still_quarantined": {
            k: v for k, v in TRUNCATED_IDENTITY_QUARANTINE.items()
            if measured.get(k) != v},
        "rule": ("a digest used as identity carries its algorithm's full "
                 "width; a prefix is a display label and belongs beside "
                 "its full form, never instead of it"),
    }


def test_the_quarantined_fields_identify_the_candidate_this_lane_measured():
    """The two 16-character fields are a PREFIX of the real digest.

    So the repair is a widening, not a correction: the candidate they name
    is the candidate that is on disk. Nothing about the measurement was
    wrong; only the way it was written down.
    """
    for value in TRUNCATED_IDENTITY_QUARANTINE.values():
        assert F2_TIGHT_FULL_SHA256.startswith(value)
        assert len(value) == 16
    assert len(F2_TIGHT_FULL_SHA256) == 64


def test_a_full_git_object_name_is_not_reported_as_truncated():
    """The negative control the naive rule fails.

    195 `agents/tasks/*.json` carry a 40-character `base_sha`. A rule that
    reads "shorter than 64" reports every one of them, and a sweep that
    reports 195 harmless fields alongside 2 real ones has hidden the 2.
    """
    findings = digest_findings(["agents/tasks/z17-candidate-provenance.json"])
    assert findings == []


def test_a_short_digest_beside_its_full_form_is_a_label_not_identity(
        tmp_path, monkeypatch):
    """The distinction the brief asks for, driven both ways."""
    full = "a" * 63 + "b"
    beside = {"artifact": {"sha256": full, "sha256_short": full[:12]}}
    alone = {"artifact": {"candidate_sha256": full[:12]}}

    rel_beside = "z17-beside.json"
    rel_alone = "z17-alone.json"
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    (tmp_path / rel_beside).write_text(json.dumps(beside), encoding="utf-8")
    (tmp_path / rel_alone).write_text(json.dumps(alone), encoding="utf-8")

    labels = digest_findings([rel_beside])
    assert [f["classification"] for f in labels] == [LABEL]

    identities = digest_findings([rel_alone])
    assert [f["classification"] for f in identities] == [IDENTITY]
    assert identities[0]["declared_full_width"] == 64


def test_a_key_ending_in_digits_is_not_a_width_announcement():
    """The trap that made this sweep report zero hits on its first run.

    `candidate_sha256` ends with the digits `256`. A rule that reads
    "the key ends in a number, so the number is the intended width"
    classified BOTH real hits in this tree as harmless labels and the
    ratchet went green with nothing in it. The width has to survive
    having the algorithm name removed, and it has to be the RIGHT width.
    """
    assert not _announces_its_own_width("candidate_sha256",
                                        "6071c3ee54837bc4")
    assert _announces_its_own_width("params_digest8", "AB407C84")
    assert not _announces_its_own_width("params_digest8", "AB407C8412")
    assert _announces_its_own_width("sha256_short", "6071c3ee")
    assert not _announces_its_own_width("source_blend_sha256", "6071c3ee")


def test_the_sweep_catches_a_new_truncated_identity(tmp_path, monkeypatch):
    """Drive the ratchet itself to failure, not just the classifier."""
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    (tmp_path / "fresh.json").write_text(
        json.dumps({"provenance": {"candidate_sha256": "6071c3ee54837bc4"}}),
        encoding="utf-8")
    found = digest_findings(["fresh.json"])
    assert len(found) == 1
    assert found[0]["classification"] == IDENTITY
    assert found[0]["length"] == 16
    assert found[0]["pointer"] == "/provenance/candidate_sha256"


def test_the_fixture_the_brief_accuses_is_actually_correct():
    """The brief is wrong about this file, and the record should say so.

    `docs/r14/z17-candidate-provenance.md` and the lane manifest both name
    `tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json` as
    carrying `candidate_sha256: "6071c3ee54837bc4"`. It does not. It
    carries `provenance.source_blend_sha256` at the full 64 characters, and
    so does `contracts/hand-reference/thumb-axis-seed.json`. A proposal
    that rewrote either would have changed a correct file.
    """
    fixture = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "motion"
         / "zyvrax-thumb-pinch-geometry-8.4.0.json")
        .read_text(encoding="utf-8"))
    declared = fixture["provenance"]["source_blend_sha256"]
    assert declared == F2_TIGHT_FULL_SHA256
    assert "candidate_sha256" not in fixture["provenance"]

    seed = json.loads(
        (REPO_ROOT / "contracts" / "hand-reference" / "thumb-axis-seed.json")
        .read_text(encoding="utf-8"))
    assert F2_TIGHT_FULL_SHA256 in json.dumps(seed)


# --------------------------------------------------------------------------
# THE LIVE TREE, WHEN IT IS VISIBLE
# --------------------------------------------------------------------------

def test_the_current_candidate_still_cannot_vouch_for_itself():
    """The blocker, re-measured wherever `builds/` actually exists.

    A worktree has no `builds/`, so this is UNMEASURED there and says so
    rather than passing quietly. In the main checkout it runs, and it
    asserts the blocker is STILL PRESENT -- because this lane deliberately
    did not write a stage report for `f2-tight.blend`. Writing one would
    be a session vouching for a candidate it did not produce, which is the
    exact shape the mechanism exists to refuse. When the next candidate is
    produced with a report, this test is what says the road is open, by
    failing here first.
    """
    blend = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
             / "8.4.0-pc-thumb-flesh" / "f2-tight.blend")
    if not blend.is_file():
        pytest.skip(
            f"UNMEASURED: {blend} is not in this checkout. builds/ is "
            f"gitignored and no worktree carries it.")
    assert verify_candidate(blend) == [STAGE_REPORT_ABSENT]
    assert sha256_of(blend) == F2_TIGHT_FULL_SHA256


def test_no_blend_under_work_declares_a_truncated_hash_of_itself():
    """Sweep the real work tree where it exists.

    82 of 121 blends carry a sidecar and 41 declare an `output.sha256`;
    the rest predate the contract. This does not gate the 80 -- that would
    be re-litigating history from a lane that owns none of it. It gates
    the narrower and strictly true claim: no sidecar that DOES declare a
    hash may declare a truncated one.
    """
    work = REPO_ROOT / "builds" / "_work"
    if not work.is_dir():
        pytest.skip("UNMEASURED: builds/_work is not in this checkout")
    truncated = []
    for sidecar in sorted(work.rglob("*.json")):
        if not sidecar.with_suffix(".blend").is_file():
            continue
        try:
            report = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        output = report.get("output")
        if not isinstance(output, dict):
            continue
        declared = str(output.get("sha256") or "")
        if declared and len(declared) != 64:
            truncated.append({"sidecar": str(sidecar),
                              "declared": declared,
                              "length": len(declared)})
    assert truncated == []
